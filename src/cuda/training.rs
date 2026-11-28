//! Estado residente para la futura ruta de entrenamiento CUDA.
//!
//! Esta capa establece el contrato de almacenamiento y el orden estable de
//! parámetros compartido con `GPT::parameter()`. No implementa backward ni
//! actualizaciones AdamW: esas operaciones deben añadirse como kernels CUDA
//! antes de anunciar entrenamiento GPU.
//!
//! Cada parámetro mantiene cuatro buffers FP32 en VRAM: valor, gradiente,
//! primer momento y segundo momento. Las copias CPU/GPU son explícitas.

use super::tensor::{CudaBackend, CudaTensor};
use crate::error::{Error, Result};
use crate::gpt::GPT;
use crate::adamw::AdamWConfig;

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
                Error::new(format!("GPT no expone el parámetro CUDA con índice {index}"))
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

        Ok(Self { parameters, step_count: 0 })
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
        let next_step = self.step_count.checked_add(1)
            .ok_or_else(|| Error::new("AdamW CUDA step counter overflow"))?;
        let step = next_step as f64;
        let first_correction = (1.0 - f64::from(config.beta1).powf(step)) as f32;
        let second_correction = (1.0 - f64::from(config.beta2).powf(step)) as f32;
        if !first_correction.is_finite() || first_correction <= 0.0
            || !second_correction.is_finite() || second_correction <= 0.0 {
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
    pub fn refresh_gradients_from_cpu(
        &mut self,
        backend: &CudaBackend,
        model: &GPT,
    ) -> Result<()> {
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
    pub fn copy_parameters_to_cpu(
        &self,
        backend: &CudaBackend,
        model: &mut GPT,
    ) -> Result<()> {
        if model.parameter_count_refs() != self.parameters.len() {
            return Err(Error::new(
                "El número de parámetros del GPT no coincide con el estado CUDA",
            ));
        }

        for (index, state) in self.parameters.iter().enumerate() {
            let (host_parameter, _) = model.parameter_mut(index).ok_or_else(|| {
                Error::new(format!("Falta el parámetro host con índice {index}"))
            })?;
            validate_shape(&state.name, state.shape(), host_parameter.shape())?;
            let restored = backend.to_host(&state.value)?;
            *host_parameter = restored;
        }
        Ok(())
    }

    /// Calcula el tamaño FP32 de los cuatro grupos de buffers en bytes.
    pub fn state_bytes(&self) -> Option<usize> {
        self.total_elements().checked_mul(4 * std::mem::size_of::<f32>())
    }
}

fn validate_adamw_config(config: AdamWConfig) -> Result<()> {
    if !config.learning_rate.is_finite() || config.learning_rate <= 0.0 {
        return Err(Error::new("AdamW CUDA learning_rate debe ser finito y mayor que cero"));
    }
    if !config.beta1.is_finite() || !(0.0..1.0).contains(&config.beta1)
        || !config.beta2.is_finite() || !(0.0..1.0).contains(&config.beta2) {
        return Err(Error::new("AdamW CUDA beta1 y beta2 deben estar en [0, 1)"));
    }
    if !config.epsilon.is_finite() || config.epsilon <= 0.0 {
        return Err(Error::new("AdamW CUDA epsilon debe ser finito y mayor que cero"));
    }
    if !config.weight_decay.is_finite() || config.weight_decay < 0.0 {
        return Err(Error::new("AdamW CUDA weight_decay debe ser finito y no negativo"));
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
    use super::validate_shape;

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
}
