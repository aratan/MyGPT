//! Estado y optimizador para entrenamiento CUDA.
//!
//! Mantiene el orden canónico de parámetros compartido con `GPT::parameter()`.
//! `CudaOptimizerState` opera sobre `CudaGPT`: gradientes, pesos y momentos
//! AdamW permanecen en VRAM durante backward y actualización. Las transferencias
//! a CPU se reservan para importar/exportar parámetros y checkpoints.
//!
//! `CudaTrainingState` conserva además una representación independiente de los
//! parámetros para interoperabilidad; la ruta integrada de entrenamiento debe
//! preferir `CudaGPT` + `CudaOptimizerState` para evitar duplicar pesos.

use super::gpt::CudaGPT;
use super::tensor::{CudaBackend, CudaTensor};
use crate::adamw::{AdamW, AdamWConfig};
use crate::error::{Error, Result};
use crate::gpt::GPT;
use crate::tensor::Tensor;

/// Un parámetro y su estado de optimización residente en GPU.
pub struct CudaParameterState {
    name: String,
    weight_decay: bool,
    value: CudaTensor,
    gradient: CudaTensor,
    first_moment: CudaTensor,
    second_moment: CudaTensor,
}

impl CudaParameterState {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn weight_decay(&self) -> bool {
        self.weight_decay
    }

    pub fn shape(&self) -> &[usize] {
        self.value.shape()
    }

    pub fn len(&self) -> usize {
        self.value.len()
    }

    pub fn is_empty(&self) -> bool {
        self.value.is_empty()
    }

    pub fn gradient(&self) -> &CudaTensor {
        &self.gradient
    }

    pub fn first_moment(&self) -> &CudaTensor {
        &self.first_moment
    }

    pub fn second_moment(&self) -> &CudaTensor {
        &self.second_moment
    }
}

/// Conjunto ordenado de parámetros, gradientes y momentos AdamW en VRAM.
///
/// El orden es idéntico al de `GPT::parameter(index)`; no se usa un HashMap
/// porque el orden forma parte del contrato de serialización y sincronización.
pub struct CudaTrainingState {
    parameters: Vec<CudaParameterState>,
    step_count: usize,
}

impl CudaTrainingState {
    /// Sube todos los parámetros y gradientes actuales del GPT a VRAM.
    /// Los momentos AdamW empiezan en cero (paso inicial).
    pub fn from_cpu(backend: &CudaBackend, model: &GPT) -> Result<Self> {
        let count = model.parameter_count_refs();
        let mut parameters = Vec::with_capacity(count);

        for index in 0..count {
            let (parameter, gradient) = model.parameter(index).ok_or_else(|| {
                Error::new(format!(
                    "GPT no expone el parámetro CUDA con índice {index}"
                ))
            })?;
            let (name, weight_decay) = model.parameter_spec(index).ok_or_else(|| {
                Error::new(format!("GPT no expone metadatos del parámetro {index}"))
            })?;

            if parameter.shape() != gradient.shape() {
                return Err(Error::new(format!(
                    "Shape de gradiente incompatible para {name}: {:?} frente a {:?}",
                    gradient.shape(),
                    parameter.shape()
                )));
            }

            let value = backend.upload(parameter)?;
            let gradient = backend.upload(gradient)?;
            let first_moment = backend.zeros(parameter.shape().to_vec())?;
            let second_moment = backend.zeros(parameter.shape().to_vec())?;

            parameters.push(CudaParameterState {
                name,
                weight_decay,
                value,
                gradient,
                first_moment,
                second_moment,
            });
        }

        Ok(Self {
            parameters,
            step_count: 0,
        })
    }

    /// Número de pasos AdamW CUDA completados desde la creación del estado.
    pub fn step_count(&self) -> usize {
        self.step_count
    }

    /// Ejecuta un paso AdamW completo en GPU para todos los parámetros.
    ///
    /// Esta operación actualiza valores y momentos directamente en VRAM.
    /// El gradiente debe haber sido escrito previamente en cada buffer CUDA;
    /// no se realiza backward ni se importa gradiente desde CPU.
    pub fn adamw_step(&mut self, backend: &CudaBackend, config: AdamWConfig) -> Result<()> {
        validate_adamw_config(config)?;
        let next_step = self
            .step_count
            .checked_add(1)
            .ok_or_else(|| Error::new("AdamW CUDA step counter overflow"))?;
        let step = next_step as f64;
        let first_correction = (1.0 - f64::from(config.beta1).powf(step)) as f32;
        let second_correction = (1.0 - f64::from(config.beta2).powf(step)) as f32;
        if !first_correction.is_finite()
            || first_correction <= 0.0
            || !second_correction.is_finite()
            || second_correction <= 0.0
        {
            return Err(Error::new("Bias correction inválida en AdamW CUDA"));
        }

        for parameter in &mut self.parameters {
            backend.adamw_update(
                &mut parameter.value,
                &parameter.gradient,
                &mut parameter.first_moment,
                &mut parameter.second_moment,
                config.learning_rate,
                config.beta1,
                config.beta2,
                config.epsilon,
                config.weight_decay,
                first_correction,
                second_correction,
                parameter.weight_decay,
            )?;
        }
        self.step_count = next_step;
        Ok(())
    }

    pub fn parameters(&self) -> &[CudaParameterState] {
        &self.parameters
    }

    pub fn len(&self) -> usize {
        self.parameters.len()
    }

    pub fn is_empty(&self) -> bool {
        self.parameters.is_empty()
    }

    pub fn total_elements(&self) -> usize {
        self.parameters.iter().map(CudaParameterState::len).sum()
    }

    /// Reemplaza los gradientes GPU con los gradientes host actuales.
    ///
    /// Es un puente temporal para validar el layout; el entrenamiento CUDA
    /// real deberá escribir directamente en estos buffers desde backward.
    pub fn refresh_gradients_from_cpu(&mut self, backend: &CudaBackend, model: &GPT) -> Result<()> {
        if model.parameter_count_refs() != self.parameters.len() {
            return Err(Error::new(
                "El número de parámetros del GPT cambió después de crear CudaTrainingState",
            ));
        }

        for (index, state) in self.parameters.iter_mut().enumerate() {
            let (_, gradient) = model.parameter(index).ok_or_else(|| {
                Error::new(format!("Falta el gradiente host del parámetro {index}"))
            })?;
            validate_shape(&state.name, state.shape(), gradient.shape())?;
            state.gradient = backend.upload(gradient)?;
        }
        Ok(())
    }

    /// Copia explícitamente los parámetros GPU al modelo host.
    ///
    /// Útil para checkpointing/interoperabilidad; no se debe llamar dentro de
    /// cada paso de entrenamiento porque provoca transferencias D2H.
    pub fn copy_parameters_to_cpu(&self, backend: &CudaBackend, model: &mut GPT) -> Result<()> {
        if model.parameter_count_refs() != self.parameters.len() {
            return Err(Error::new(
                "El número de parámetros del GPT no coincide con el estado CUDA",
            ));
        }

        for (index, state) in self.parameters.iter().enumerate() {
            let (host_parameter, _) = model
                .parameter_mut(index)
                .ok_or_else(|| Error::new(format!("Falta el parámetro host con índice {index}")))?;
            validate_shape(&state.name, state.shape(), host_parameter.shape())?;
            let restored = backend.to_host(&state.value)?;
            *host_parameter = restored;
        }
        Ok(())
    }

    /// Calcula el tamaño FP32 de los cuatro grupos de buffers en bytes.
    pub fn state_bytes(&self) -> Option<usize> {
        self.total_elements()
            .checked_mul(4 * std::mem::size_of::<f32>())
    }
}

/// Estado AdamW ligado a un `CudaGPT` residente.
///
/// A diferencia de `CudaTrainingState`, no duplica los valores del modelo:
/// solo mantiene los dos momentos por parámetro en VRAM y actualiza los
/// buffers del modelo in situ, de modo que forward y backward usan siempre
/// los pesos ya actualizados.
pub struct CudaOptimizerState {
    first_moments: Vec<CudaTensor>,
    second_moments: Vec<CudaTensor>,
    step_count: usize,
}

impl CudaOptimizerState {
    /// Reserva momentos a cero con el orden canónico de parámetros del GPT.
    pub fn new(backend: &CudaBackend, model: &CudaGPT) -> Result<Self> {
        let parameter_count = model.parameter_count_refs();
        let mut first_moments = Vec::with_capacity(parameter_count);
        let mut second_moments = Vec::with_capacity(parameter_count);
        for index in 0..parameter_count {
            let (parameter, _) = model
                .parameter(index)
                .ok_or_else(|| Error::new(format!("Parámetro CUDA {index} inexistente")))?;
            first_moments.push(backend.zeros(parameter.shape().to_vec())?);
            second_moments.push(backend.zeros(parameter.shape().to_vec())?);
        }
        Ok(Self {
            first_moments,
            second_moments,
            step_count: 0,
        })
    }

    /// Sube los momentos AdamW de un optimizador host y restaura su contador
    /// de pasos, para reanudar entrenamiento CUDA sin reiniciar Adam.
    pub fn from_adamw(backend: &CudaBackend, model: &CudaGPT, optimizer: &AdamW) -> Result<Self> {
        if optimizer.parameter_count() != model.parameter_count_refs() {
            return Err(Error::new(
                "El estado AdamW host no coincide con el número de parámetros CUDA",
            ));
        }
        let mut first_moments = Vec::with_capacity(optimizer.parameter_count());
        let mut second_moments = Vec::with_capacity(optimizer.parameter_count());
        for index in 0..optimizer.parameter_count() {
            let (parameter, _) = model
                .parameter(index)
                .ok_or_else(|| Error::new(format!("Parámetro CUDA {index} inexistente")))?;
            let (first, second) = optimizer
                .moments(index)
                .ok_or_else(|| Error::new(format!("Momentos AdamW {index} inexistentes")))?;
            let shape = parameter.shape().to_vec();
            if first.len() != parameter.len() || second.len() != parameter.len() {
                return Err(Error::new(format!(
                    "Los momentos AdamW {index} no coinciden con el parámetro"
                )));
            }
            first_moments.push(backend.upload(&Tensor::new(shape.clone(), first.to_vec())?)?);
            second_moments.push(backend.upload(&Tensor::new(shape, second.to_vec())?)?);
        }
        Ok(Self {
            first_moments,
            second_moments,
            step_count: optimizer.step_count(),
        })
    }

    /// Exporta los momentos residentes y el contador de pasos a un AdamW host
    /// para guardar un checkpoint compatible con la ruta CPU.
    pub fn export_to_adamw(&self, backend: &CudaBackend, optimizer: &mut AdamW) -> Result<()> {
        if optimizer.parameter_count() != self.first_moments.len() {
            return Err(Error::new(
                "El estado AdamW host no coincide con el número de parámetros CUDA",
            ));
        }
        for index in 0..self.first_moments.len() {
            let first = backend.to_host(&self.first_moments[index])?;
            let second = backend.to_host(&self.second_moments[index])?;
            let (host_first, host_second) = optimizer
                .moments_mut(index)
                .ok_or_else(|| Error::new(format!("Momentos AdamW {index} inexistentes")))?;
            if host_first.len() != first.size() || host_second.len() != second.size() {
                return Err(Error::new(format!(
                    "Los momentos AdamW {index} no coinciden con el estado CUDA"
                )));
            }
            host_first.copy_from_slice(first.data());
            host_second.copy_from_slice(second.data());
        }
        optimizer.set_step_count(self.step_count);
        Ok(())
    }

    /// Ejecuta un paso AdamW completo en GPU sobre los parámetros del modelo.
    /// Los gradientes deben haberse acumulado con `CudaGPT::backward`.
    pub fn step(
        &mut self,
        backend: &CudaBackend,
        model: &mut CudaGPT,
        config: AdamWConfig,
    ) -> Result<()> {
        validate_adamw_config(config)?;
        if self.first_moments.len() != model.parameter_count_refs() {
            return Err(Error::new("El estado AdamW CUDA no coincide con el modelo"));
        }
        let next_step = self
            .step_count
            .checked_add(1)
            .ok_or_else(|| Error::new("AdamW CUDA step counter overflow"))?;
        let step = next_step as f64;
        let first_correction = (1.0 - f64::from(config.beta1).powf(step)) as f32;
        let second_correction = (1.0 - f64::from(config.beta2).powf(step)) as f32;
        if !first_correction.is_finite()
            || first_correction <= 0.0
            || !second_correction.is_finite()
            || second_correction <= 0.0
        {
            return Err(Error::new("Bias correction inválida en AdamW CUDA"));
        }
        for index in 0..self.first_moments.len() {
            let decay = model
                .parameter_spec(index)
                .ok_or_else(|| Error::new(format!("Parámetro CUDA {index} sin metadatos")))?
                .1;
            let (parameter, gradient) = model
                .parameter_mut(index)
                .ok_or_else(|| Error::new(format!("Parámetro CUDA {index} inexistente")))?;
            backend.adamw_update(
                parameter,
                gradient,
                &mut self.first_moments[index],
                &mut self.second_moments[index],
                config.learning_rate,
                config.beta1,
                config.beta2,
                config.epsilon,
                config.weight_decay,
                first_correction,
                second_correction,
                decay,
            )?;
        }
        model.refresh_bf16_weights(backend)?;
        self.step_count = next_step;
        Ok(())
    }

    pub fn step_count(&self) -> usize {
        self.step_count
    }

    pub fn len(&self) -> usize {
        self.first_moments.len()
    }

    pub fn is_empty(&self) -> bool {
        self.first_moments.is_empty()
    }

    /// Norma L2 global de los gradientes residentes, sin descargarlos.
    pub fn gradient_global_norm(&self, backend: &CudaBackend, model: &CudaGPT) -> Result<f64> {
        let mut total = backend.zeros(vec![1])?;
        for index in 0..model.parameter_count_refs() {
            let (_, gradient) = model
                .parameter(index)
                .ok_or_else(|| Error::new(format!("Gradiente CUDA {index} inexistente")))?;
            backend.sum_squares_into(&mut total, gradient, index != 0)?;
        }
        let norm = f64::from(backend.to_host(&total)?.data()[0]).sqrt();
        if !norm.is_finite() {
            return Err(Error::new("Norma global de gradientes no finita"));
        }
        Ok(norm)
    }

    /// Recorta los gradientes residentes por norma global y devuelve la norma
    /// previa. Si no excede `max_norm`, no escala nada.
    pub fn clip_gradients(
        &self,
        backend: &CudaBackend,
        model: &mut CudaGPT,
        max_norm: f64,
    ) -> Result<f64> {
        if !max_norm.is_finite() || max_norm <= 0.0 {
            return Err(Error::new(
                "La norma máxima de recorte debe ser finita y positiva",
            ));
        }
        let norm = self.gradient_global_norm(backend, model)?;
        if norm > max_norm {
            let factor = (max_norm / norm) as f32;
            for index in 0..model.parameter_count_refs() {
                let gradient = model
                    .gradient_mut(index)
                    .ok_or_else(|| Error::new(format!("Gradiente CUDA {index} inexistente")))?;
                backend.scale_in_place(gradient, factor)?;
            }
        }
        Ok(norm)
    }

    /// Bytes FP32 de los momentos AdamW residentes.
    pub fn state_bytes(&self) -> Option<usize> {
        let values: usize = self
            .first_moments
            .iter()
            .chain(self.second_moments.iter())
            .map(CudaTensor::len)
            .sum();
        values.checked_mul(std::mem::size_of::<f32>())
    }
}

fn validate_adamw_config(config: AdamWConfig) -> Result<()> {
    if !config.learning_rate.is_finite() || config.learning_rate <= 0.0 {
        return Err(Error::new(
            "AdamW CUDA learning_rate debe ser finito y mayor que cero",
        ));
    }
    if !config.beta1.is_finite()
        || !(0.0..1.0).contains(&config.beta1)
        || !config.beta2.is_finite()
        || !(0.0..1.0).contains(&config.beta2)
    {
        return Err(Error::new("AdamW CUDA beta1 y beta2 deben estar en [0, 1)"));
    }
    if !config.epsilon.is_finite() || config.epsilon <= 0.0 {
        return Err(Error::new(
            "AdamW CUDA epsilon debe ser finito y mayor que cero",
        ));
    }
    if !config.weight_decay.is_finite() || config.weight_decay < 0.0 {
        return Err(Error::new(
            "AdamW CUDA weight_decay debe ser finito y no negativo",
        ));
    }
    Ok(())
}

fn validate_shape(name: &str, expected: &[usize], actual: &[usize]) -> Result<()> {
    if expected != actual {
        return Err(Error::new(format!(
            "Shape incompatible para {name}: esperado {expected:?}, recibido {actual:?}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{validate_shape, CudaOptimizerState};
    use crate::adamw::{AdamW, AdamWConfig};
    use crate::cuda::gpt::CudaGPT;
    use crate::cuda::tensor::CudaBackend;
    use crate::cuda::CudaRuntime;
    use crate::gpt::GPT;

    #[test]
    fn accepts_matching_parameter_shapes() {
        assert!(validate_shape("embedding.token", &[8, 4], &[8, 4]).is_ok());
    }

    #[test]
    fn rejects_mismatched_parameter_shapes() {
        let error = validate_shape("embedding.token", &[8, 4], &[4, 8])
            .expect_err("un shape distinto debe rechazarse");
        assert!(error.to_string().contains("embedding.token"));
    }

    #[test]
    fn cuda_adamw_step_matches_cpu_optimizer_when_cuda_is_available() {
        let runtime = match CudaRuntime::discover() {
            Ok(runtime) => runtime,
            Err(_) => return,
        };
        let backend = CudaBackend::new(&runtime, 0).expect("CUDA backend");
        let pristine = GPT::new(32, 8, 2, 1, 16, 8, 11, 1.0e-5).unwrap();
        let mut cpu_model = pristine.clone();
        let mut gpu_model = CudaGPT::from_cpu(&backend, &pristine).unwrap();
        let config = AdamWConfig {
            learning_rate: 0.001,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1.0e-8,
            weight_decay: 0.01,
        };
        let tokens = [1u32, 4, 7, 2, 9, 3];
        let inputs = &tokens[..tokens.len() - 1];
        let targets = &tokens[1..];

        cpu_model
            .backward(inputs, 1, inputs.len(), targets, &[])
            .unwrap();
        let mut cpu_optimizer = AdamW::new(&pristine, config).unwrap();
        cpu_optimizer.step(&mut cpu_model).unwrap();

        gpu_model
            .backward(&backend, inputs, 1, inputs.len(), targets, None)
            .unwrap();
        let mut optimizer = CudaOptimizerState::new(&backend, &gpu_model).unwrap();
        optimizer.step(&backend, &mut gpu_model, config).unwrap();
        backend.synchronize().unwrap();

        assert_eq!(optimizer.step_count(), 1);
        assert_eq!(optimizer.len(), gpu_model.parameter_count_refs());
        let mut worst = (String::new(), 0.0f32);
        for index in 0..pristine.parameter_count_refs() {
            let (name, _) = pristine.parameter_spec(index).unwrap();
            let expected = cpu_model.parameter(index).unwrap().0;
            let actual = backend
                .to_host(gpu_model.parameter(index).unwrap().0)
                .unwrap();
            for (got, want) in actual.data().iter().zip(expected.data()) {
                let difference = (got - want).abs();
                if difference > worst.1 {
                    worst = (name.clone(), difference);
                }
            }
        }
        assert!(
            worst.1 < 2.0e-5,
            "parámetro {} difiere en {}",
            worst.0,
            worst.1
        );
    }

    #[test]
    fn cuda_bf16_optimizer_refreshes_weight_copies_after_adamw_when_cuda_is_available() {
        let runtime = match CudaRuntime::discover() {
            Ok(runtime) => runtime,
            Err(error) => {
                eprintln!("SKIP CUDA BF16 AdamW refresh test: no usable CUDA runtime/device: {error}");
                return;
            }
        };
        let backend = CudaBackend::new(&runtime, 0).expect("CUDA backend");
        eprintln!("RUN CUDA BF16 AdamW refresh test on device 0");
        let pristine = GPT::new(32, 8, 2, 1, 16, 8, 11, 1.0e-5).unwrap();
        let mut gpu_model =
            CudaGPT::from_cpu_with_precision(&backend, &pristine, true).unwrap();
        let mut optimizer = CudaOptimizerState::new(&backend, &gpu_model).unwrap();
        let config = AdamWConfig {
            learning_rate: 0.001,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1.0e-8,
            weight_decay: 0.01,
        };
        let tokens = [1u32, 4, 7, 2, 9];
        gpu_model.zero_grad(&backend).unwrap();
        gpu_model
            .backward(&backend, &tokens, 1, tokens.len(), &tokens, None)
            .unwrap();
        optimizer.step(&backend, &mut gpu_model, config).unwrap();
        assert_eq!(optimizer.step_count(), 1);

        let mut updated_host = pristine;
        gpu_model
            .copy_parameters_to_cpu(&backend, &mut updated_host)
            .unwrap();
        let rebuilt = CudaGPT::from_cpu_with_precision(&backend, &updated_host, true).unwrap();
        let actual = gpu_model
            .forward(&backend, &tokens, 1, tokens.len())
            .unwrap();
        let expected = rebuilt
            .forward(&backend, &tokens, 1, tokens.len())
            .unwrap();
        let actual = backend.to_host(&actual).unwrap();
        let expected = backend.to_host(&expected).unwrap();
        let maximum_difference = actual
            .data()
            .iter()
            .zip(expected.data())
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(
            maximum_difference < 1.0e-5,
            "las copias BF16 quedaron obsoletas tras AdamW: {maximum_difference}"
        );
    }

    #[test]
    fn cuda_training_reduces_loss_when_cuda_is_available() {
        let runtime = match CudaRuntime::discover() {
            Ok(runtime) => runtime,
            Err(_) => return,
        };
        let backend = CudaBackend::new(&runtime, 0).expect("CUDA backend");
        let model = GPT::new(24, 8, 1, 1, 16, 8, 7, 1.0e-5).unwrap();
        let mut gpu_model = CudaGPT::from_cpu(&backend, &model).unwrap();
        let mut optimizer = CudaOptimizerState::new(&backend, &gpu_model).unwrap();
        let config = AdamWConfig {
            learning_rate: 0.01,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1.0e-8,
            weight_decay: 0.0,
        };
        let tokens = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let inputs = &tokens[..tokens.len() - 1];
        let targets = &tokens[1..];

        let mut first_loss = f32::NAN;
        let mut last_loss = f32::NAN;
        for step in 0..30 {
            gpu_model.zero_grad(&backend).unwrap();
            let loss = gpu_model
                .backward(&backend, inputs, 1, inputs.len(), targets, None)
                .unwrap();
            if step == 0 {
                first_loss = loss;
            }
            last_loss = loss;
            if step != 29 {
                optimizer
                    .clip_gradients(&backend, &mut gpu_model, 1.0)
                    .unwrap();
                optimizer.step(&backend, &mut gpu_model, config).unwrap();
            }
        }
        backend.synchronize().unwrap();
        assert!(first_loss.is_finite() && last_loss.is_finite());
        assert!(
            last_loss < first_loss * 0.9,
            "la pérdida no bajó: {first_loss} -> {last_loss}"
        );
        assert_eq!(optimizer.step_count(), 29);
    }
}
