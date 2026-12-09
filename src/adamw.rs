//! Optimizador AdamW con recorte de norma global.

use crate::error::{Error, Result};
use crate::gpt::GPT;
use crate::serialize::{read_file, write_atomic, BytesReader, BytesWriter};
use std::path::Path;

const FILE_MAGIC: &[u8; 8] = b"MINIADAM";
const FILE_VERSION: u32 = 3;

#[derive(Clone, Copy, Debug)]
pub struct AdamWConfig {
    pub learning_rate: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub epsilon: f32,
    pub weight_decay: f32,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            learning_rate: 0.0003,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1.0e-8,
            weight_decay: 0.0,
        }
    }
}

#[derive(Clone, Debug)]
struct OptimizerState {
    first_moment: Vec<f32>,
    second_moment: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct AdamW {
    config: AdamWConfig,
    states: Vec<OptimizerState>,
    weight_decay_flags: Vec<bool>,
    active_parameters: Vec<bool>,
    parameter_signature: Vec<(String, Vec<usize>)>,
    step_count: usize,
}

impl AdamW {
    pub fn new(model: &GPT, config: AdamWConfig) -> Result<Self> {
        let parameter_count = model.parameter_count_refs();
        Self::new_with_parameter_mask(model, config, vec![true; parameter_count])
    }

    /// Construye AdamW para un subconjunto del inventario canónico. Los índices
    /// inactivos conservan estado de tamaño cero y nunca reciben actualizaciones.
    pub fn new_with_parameter_mask(model: &GPT, config: AdamWConfig, active_parameters: Vec<bool>) -> Result<Self> {
        let config = validate_config(config)?;
        let parameter_count = model.parameter_count_refs();
        if active_parameters.len() != parameter_count {
            return Err(Error::new("AdamW parameter mask does not match model"));
        }
        if parameter_count == 0 {
            return Err(Error::new("AdamW requires at least one parameter tensor"));
        }
        let mut states = Vec::with_capacity(parameter_count);
        let mut weight_decay_flags = Vec::with_capacity(parameter_count);
        let mut parameter_signature = Vec::with_capacity(parameter_count);
        for index in 0..parameter_count {
            let (parameter, gradient) = model
                .parameter(index)
                .ok_or_else(|| Error::new("Invalid parameter index in AdamW"))?;
            if parameter.shape() != gradient.shape() {
                return Err(Error::new("Invalid parameter/gradient binding in AdamW"));
            }
            let (name, decay) = model
                .parameter_spec(index)
                .ok_or_else(|| Error::new("Invalid parameter index in AdamW"))?;
            parameter_signature.push((name, parameter.shape().to_vec()));
            let active = active_parameters[states.len()];
            states.push(OptimizerState {
                first_moment: if active { vec![0.0; parameter.size()] } else { Vec::new() },
                second_moment: if active { vec![0.0; parameter.size()] } else { Vec::new() },
            });
            weight_decay_flags.push(decay);
        }
        Ok(Self {
            config,
            states,
            weight_decay_flags,
            active_parameters,
            parameter_signature,
            step_count: 0,
        })
    }

    pub fn step(&mut self, model: &mut GPT) -> Result<()> {
        self.validate_before_step(model)?;
        if self.step_count == usize::MAX {
            return Err(Error::new("AdamW step counter overflow"));
        }

        // Prepare the complete update before mutating parameters or moments.
        // This makes AdamW safe to compose with the Muon half of a hybrid step.
        let beta1 = f64::from(self.config.beta1);
        let beta2 = f64::from(self.config.beta2);
        let learning_rate = f64::from(self.config.learning_rate);
        let epsilon = f64::from(self.config.epsilon);
        let weight_decay = f64::from(self.config.weight_decay);
        let step = (self.step_count + 1) as f64;
        let first_correction = 1.0 - beta1.powf(step);
        let second_correction = 1.0 - beta2.powf(step);
        if !first_correction.is_finite() || first_correction <= 0.0
            || !second_correction.is_finite() || second_correction <= 0.0 {
            return Err(Error::new("AdamW bias correction is invalid"));
        }

        let mut prepared: Vec<Option<(Vec<f32>, Vec<f32>, Vec<f32>)>> =
            Vec::with_capacity(self.states.len());
        for index in 0..self.states.len() {
            if !self.active_parameters[index] {
                prepared.push(None);
                continue;
            }
            let (parameter, gradient) = model.parameter(index)
                .ok_or_else(|| Error::new("Invalid parameter index in AdamW"))?;
            let state = &self.states[index];
            if parameter.size() != gradient.size()
                || parameter.size() != state.first_moment.len()
                || parameter.size() != state.second_moment.len() {
                return Err(Error::new("AdamW parameter, gradient and state dimensions differ"));
            }
            let mut next_parameter = Vec::with_capacity(parameter.size());
            let mut next_first = Vec::with_capacity(parameter.size());
            let mut next_second = Vec::with_capacity(parameter.size());
            for i in 0..parameter.size() {
                let p = f64::from(parameter.data()[i]);
                let g = f64::from(gradient.data()[i]);
                let old_first = f64::from(state.first_moment[i]);
                let old_second = f64::from(state.second_moment[i]);
                if !p.is_finite() || !g.is_finite() || !old_first.is_finite()
                    || !old_second.is_finite() || old_second < 0.0 {
                    return Err(Error::new("AdamW encountered non-finite parameter, gradient or state"));
                }
                let first = beta1 * old_first + (1.0 - beta1) * g;
                let second = beta2 * old_second + (1.0 - beta2) * g * g;
                let corrected_first = first / first_correction;
                let corrected_second = second / second_correction;
                let adam_update = learning_rate * corrected_first
                    / (corrected_second.sqrt() + epsilon);
                let decay_update = if self.weight_decay_flags[index] {
                    learning_rate * weight_decay * p
                } else { 0.0 };
                let next = p - adam_update - decay_update;
                let first32 = first as f32;
                let second32 = second as f32;
                let next32 = next as f32;
                if !first.is_finite() || !second.is_finite() || second < 0.0
                    || !next.is_finite() || !first32.is_finite()
                    || !second32.is_finite() || !next32.is_finite() {
                    return Err(Error::new("AdamW update overflowed; optimizer step was not applied"));
                }
                next_first.push(first32);
                next_second.push(second32);
                next_parameter.push(next32);
            }
            prepared.push(Some((next_parameter, next_first, next_second)));
        }

        // Commit phase: all fallible arithmetic and validation has completed.
        for (index, update) in prepared.into_iter().enumerate() {
            if let Some((parameters, first, second)) = update {
                let (parameter, _) = model.parameter_mut(index)
                    .expect("AdamW parameter validated during preparation");
                parameter.data_mut().copy_from_slice(&parameters);
                self.states[index].first_moment = first;
                self.states[index].second_moment = second;
            }
        }
        self.step_count += 1;
        Ok(())
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut writer = BytesWriter::new();
        writer.bytes(FILE_MAGIC);
        writer.u32(FILE_VERSION);
        writer.f32(self.config.learning_rate);
        writer.f32(self.config.beta1);
        writer.f32(self.config.beta2);
        writer.f32(self.config.epsilon);
        writer.f32(self.config.weight_decay);
        writer.u64(self.step_count as u64);
        writer.u64(self.states.len() as u64);
        for (index, (state, &decay)) in self.states.iter().zip(&self.weight_decay_flags).enumerate() {
            writer.u8(u8::from(decay));
            writer.u8(u8::from(self.active_parameters[index]));
            let (name, shape) = &self.parameter_signature[index];
            writer.u64(name.len() as u64);
            writer.bytes(name.as_bytes());
            writer.u64(shape.len() as u64);
            for &dimension in shape { writer.u64(dimension as u64); }
            writer.u64(state.first_moment.len() as u64);
            for &value in &state.first_moment {
                if !value.is_finite() {
                    return Err(Error::new("Cannot save non-finite AdamW state"));
                }
                writer.f32(value);
            }
            for &value in &state.second_moment {
                if !value.is_finite() {
                    return Err(Error::new("Cannot save non-finite AdamW state"));
                }
                writer.f32(value);
            }
        }
        Ok(writer.into_bytes())
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        write_atomic(path, &self.to_bytes()?)
    }

    pub fn load(path: &Path, model: &GPT) -> Result<Self> {
        Self::from_reader(read_file(path)?, model)
    }

    pub fn from_bytes(data: &[u8], model: &GPT) -> Result<Self> {
        Self::from_reader(BytesReader::from_bytes(data.to_vec()), model)
    }

    fn from_reader(mut reader: BytesReader, model: &GPT) -> Result<Self> {
        reader.magic(FILE_MAGIC)?;
        let version = reader.u32()?;
        if version != 1 && version != 2 && version != FILE_VERSION {
            return Err(Error::new("Unsupported AdamW file version"));
        }
        let config = AdamWConfig {
            learning_rate: reader.f32()?,
            beta1: reader.f32()?,
            beta2: reader.f32()?,
            epsilon: reader.f32()?,
            weight_decay: reader.f32()?,
        };
        let step_count = reader.u64()? as usize;
        let parameter_count = reader.u64()? as usize;
        if parameter_count != model.parameter_count_refs() {
            return Err(Error::new("AdamW parameter count does not match the model"));
        }

        let mut optimizer = Self::new(model, config)?;
        optimizer.step_count = step_count;
        for index in 0..parameter_count {
            let decay = reader.u8()?;
            if decay > 1 {
                return Err(Error::new("Invalid AdamW weight decay flag"));
            }
            optimizer.weight_decay_flags[index] = decay != 0;
            let active = if version >= 2 { reader.u8()? } else { 1 };
            if active > 1 { return Err(Error::new("Invalid AdamW active parameter flag")); }
            optimizer.active_parameters[index] = active != 0;
            let (parameter, _) = model
                .parameter(index)
                .ok_or_else(|| Error::new("Invalid parameter index in AdamW"))?;
            if version >= 3 {
                let name_len = usize::try_from(reader.u64()?)
                    .map_err(|_| Error::new("AdamW parameter name length exceeds usize"))?;
                if name_len == 0 || name_len > 1024 {
                    return Err(Error::new("Invalid AdamW parameter name length"));
                }
                let name = std::str::from_utf8(reader.bytes(name_len)?)
                    .map_err(|_| Error::new("AdamW parameter name is not UTF-8"))?
                    .to_owned();
                let rank = usize::try_from(reader.u64()?)
                    .map_err(|_| Error::new("AdamW parameter rank exceeds usize"))?;
                if rank == 0 || rank > 8 {
                    return Err(Error::new("Invalid AdamW parameter rank"));
                }
                let mut shape = Vec::with_capacity(rank);
                for _ in 0..rank {
                    shape.push(usize::try_from(reader.u64()?)
                        .map_err(|_| Error::new("AdamW parameter dimension exceeds usize"))?);
                }
                let (expected_name, _) = model.parameter_spec(index)
                    .ok_or_else(|| Error::new("Invalid parameter specification in AdamW"))?;
                if name != expected_name || shape.as_slice() != parameter.shape() {
                    return Err(Error::new(format!(
                        "AdamW parameter identity mismatch at index {index}: checkpoint {name} {shape:?}, model {expected_name} {:?}",
                        parameter.shape()
                    )));
                }
            }
            let value_count = reader.u64()? as usize;
            let expected_count = if optimizer.active_parameters[index] { parameter.size() } else { 0 };
            if value_count != expected_count {
                return Err(Error::new("AdamW state dimensions do not match the model"));
            }
            optimizer.states[index].first_moment = reader.values(value_count)?;
            optimizer.states[index].second_moment = reader.values(value_count)?;
        }
        reader.expect_end()?;
        Ok(optimizer)
    }

    pub fn config(&self) -> &AdamWConfig {
        &self.config
    }

    /// Cambia el learning rate conservando momentos y contador de pasos.
    /// Se usa tras un rollback del monitor de entrenamiento.
    pub fn set_learning_rate(&mut self, learning_rate: f32) -> Result<()> {
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(Error::new(
                "El learning rate de AdamW debe ser finito y positivo",
            ));
        }
        self.config.learning_rate = learning_rate;
        Ok(())
    }

    pub fn step_count(&self) -> usize {
        self.step_count
    }

    pub fn parameter_count(&self) -> usize {
        self.states.len()
    }

    pub fn state_count(&self) -> usize {
        self.active_parameters.iter().filter(|&&active| active).count()
    }

    pub fn is_active(&self, index: usize) -> bool {
        self.active_parameters.get(index).copied().unwrap_or(false)
    }

    /// Momentos del parámetro indicado, para sincronizar con un backend GPU.
    pub fn moments(&self, index: usize) -> Option<(&[f32], &[f32])> {
        let state = self.states.get(index)?;
        Some((&state.first_moment, &state.second_moment))
    }

    /// Momentos mutables del parámetro indicado (importación desde GPU).
    pub fn moments_mut(&mut self, index: usize) -> Option<(&mut [f32], &mut [f32])> {
        let state = self.states.get_mut(index)?;
        Some((&mut state.first_moment, &mut state.second_moment))
    }

    /// Fija el contador de pasos (restauración de un estado externo).
    pub fn set_step_count(&mut self, step_count: usize) {
        self.step_count = step_count;
    }

    fn validate_before_step(&self, model: &GPT) -> Result<()> {
        if self.states.len() != model.parameter_count_refs() {
            return Err(Error::new("AdamW state does not match parameter count"));
        }
        for index in 0..self.states.len() {
            let (parameter, gradient) = model
                .parameter(index)
                .ok_or_else(|| Error::new("Invalid parameter index in AdamW"))?;
            let (name, _) = model
                .parameter_spec(index)
                .ok_or_else(|| Error::new("Invalid parameter index in AdamW"))?;
            let Some((expected_name, expected_shape)) = self.parameter_signature.get(index) else {
                return Err(Error::new("AdamW parameter signature is incomplete"));
            };
            if expected_name != &name || expected_shape.as_slice() != parameter.shape() {
                return Err(Error::new("AdamW parameter identity or shape changed after optimizer construction"));
            }
            if parameter.shape() != gradient.shape() {
                return Err(Error::new("Invalid parameter/gradient binding in AdamW"));
            }
            let expected = if self.active_parameters[index] { parameter.size() } else { 0 };
            if self.states[index].first_moment.len() != expected {
                return Err(Error::new("AdamW state dimensions do not match parameters"));
            }
            if parameter.data().iter().any(|value| !value.is_finite()) {
                return Err(Error::new(format!("Non-finite parameter in {name}")));
            }
            if gradient.data().iter().any(|value| !value.is_finite()) {
                return Err(Error::new(format!("Non-finite gradient in {name}")));
            }
        }
        Ok(())
    }
}

fn validate_config(config: AdamWConfig) -> Result<AdamWConfig> {
    if !config.learning_rate.is_finite()
        || config.learning_rate < 0.0
        || !config.beta1.is_finite()
        || config.beta1 < 0.0
        || config.beta1 >= 1.0
        || !config.beta2.is_finite()
        || config.beta2 < 0.0
        || config.beta2 >= 1.0
        || !config.epsilon.is_finite()
        || config.epsilon <= 0.0
        || !config.weight_decay.is_finite()
        || config.weight_decay < 0.0
    {
        return Err(Error::new("Invalid AdamW configuration"));
    }
    Ok(config)
}

pub fn gradient_global_norm(model: &GPT) -> Result<f64> {
    let mut squared_sum = 0.0f64;
    for index in 0..model.parameter_count_refs() {
        let (parameter, gradient) = model
            .parameter(index)
            .ok_or_else(|| Error::new("Invalid parameter index in AdamW"))?;
        let (name, _) = model
            .parameter_spec(index)
            .ok_or_else(|| Error::new("Invalid parameter index in AdamW"))?;
        if parameter.shape() != gradient.shape() {
            return Err(Error::new("Invalid parameter/gradient binding in AdamW"));
        }
        for &value in gradient.data() {
            if !value.is_finite() {
                return Err(Error::new(format!("Non-finite gradient in {name}")));
            }
            squared_sum += f64::from(value) * f64::from(value);
        }
    }
    let norm = squared_sum.sqrt();
    if !norm.is_finite() {
        return Err(Error::new("Non-finite global gradient norm"));
    }
    Ok(norm)
}

/// Multiplica todos los gradientes por un factor (para promediar
/// micro-batches con acumulación de gradientes).
pub fn scale_gradients(model: &mut GPT, factor: f32) -> Result<()> {
    if !factor.is_finite() || factor <= 0.0 {
        return Err(Error::new(
            "El factor de escala de gradientes debe ser finito y positivo",
        ));
    }
    for gradient in model.gradients_mut().tensors_mut() {
        for value in gradient.data_mut() {
            *value *= factor;
        }
    }
    Ok(())
}

pub fn clip_gradients(model: &mut GPT, max_norm: f64) -> Result<f64> {
    if !max_norm.is_finite() || max_norm <= 0.0 {
        return Err(Error::new(
            "Gradient clipping norm must be finite and positive",
        ));
    }
    let norm = gradient_global_norm(model)?;
    if norm > max_norm {
        let scale = (max_norm / norm) as f32;
        for gradient in model.gradients_mut().tensors_mut() {
            for value in gradient.data_mut() {
                *value *= scale;
            }
        }
    }
    Ok(norm)
}


#[cfg(test)]
mod atomic_step_tests {
    use super::*;
    use crate::gpt::GPT;

    #[test]
    fn version_three_checkpoint_binds_state_to_parameter_names_and_shapes() {
        let model = GPT::new(16, 8, 2, 1, 12, 8, 41, 1.0e-5).unwrap();
        let optimizer = AdamW::new(&model, AdamWConfig::default()).unwrap();
        let bytes = optimizer.to_bytes().unwrap();

        let restored = AdamW::from_bytes(&bytes, &model).unwrap();
        assert_eq!(restored.to_bytes().unwrap(), bytes);

        // Same tensor count and parameter names, but a different MLP shape:
        // positional-only checkpoint restoration would silently accept it.
        let incompatible = GPT::new(16, 8, 2, 1, 16, 8, 41, 1.0e-5).unwrap();
        assert!(AdamW::from_bytes(&bytes, &incompatible).is_err());
    }

    #[test]
    fn overflow_rejects_adamw_step_without_mutating_parameters_or_moments() {
        let mut model = GPT::new(16, 8, 2, 1, 12, 8, 41, 1.0e-5).unwrap();
        model.backward(&[1, 2, 3], 1, 3, &[2, 3, 4], &[1, 1, 1]).unwrap();
        let config = AdamWConfig {
            learning_rate: f32::MAX,
            weight_decay: f32::MAX,
            ..AdamWConfig::default()
        };
        let mut optimizer = AdamW::new(&model, config).unwrap();
        let before_state = optimizer.to_bytes().unwrap();
        let before_parameters: Vec<Vec<f32>> = (0..model.parameter_count_refs())
            .map(|index| model.parameter(index).unwrap().0.data().to_vec())
            .collect();

        assert!(optimizer.step(&mut model).is_err());
        assert_eq!(optimizer.step_count(), 0);
        assert_eq!(optimizer.to_bytes().unwrap(), before_state);
        for (index, previous) in before_parameters.iter().enumerate() {
            assert_eq!(model.parameter(index).unwrap().0.data(), previous.as_slice());
        }
    }
}
