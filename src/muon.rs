//! Optimizador híbrido Muon + AdamW para entrenamiento Transformer.
//!
//! Muon se reserva a matrices internas 2D; embeddings, normalizaciones,
//! Q/K/V, salida de vocabulario y parámetros restantes usan AdamW.

use crate::adamw::{AdamW, AdamWConfig};
use crate::error::{Error, Result};
use crate::gpt::GPT;
use crate::serialize::{BytesReader, BytesWriter, write_atomic};
use std::path::Path;

const MAGIC: &[u8; 8] = b"MINIMUON";
const VERSION: u32 = 1;
const NS_COEFFICIENTS: (f32, f32, f32) = (3.4445, -4.7750, 2.0315);

#[derive(Clone, Copy, Debug)]
pub struct MuonAdamWConfig {
    pub adamw: AdamWConfig,
    pub muon_learning_rate: f32,
    pub momentum: f32,
    pub nesterov: bool,
    pub ns_steps: usize,
    pub epsilon: f32,
}

impl Default for MuonAdamWConfig {
    fn default() -> Self {
        Self { adamw: AdamWConfig::default(), muon_learning_rate: 0.02,
            momentum: 0.95, nesterov: true, ns_steps: 5, epsilon: 1.0e-7 }
    }
}

#[derive(Clone, Debug)]
struct MuonState { momentum: Vec<f32>, rows: usize, cols: usize, decay: bool }

#[derive(Clone, Debug)]
pub struct MuonAdamW {
    config: MuonAdamWConfig,
    adamw: AdamW,
    states: Vec<Option<MuonState>>,
    step_count: usize,
}

impl MuonAdamW {
    pub fn new(model: &GPT, config: MuonAdamWConfig) -> Result<Self> {
        validate_config(config)?;
        let mut active = Vec::with_capacity(model.parameter_count_refs());
        let mut states = Vec::with_capacity(model.parameter_count_refs());
        for index in 0..model.parameter_count_refs() {
            let (parameter, gradient) = model.parameter(index).ok_or_else(|| Error::new("Invalid parameter index in Muon"))?;
            let (name, decay) = model.parameter_spec(index).ok_or_else(|| Error::new("Missing parameter spec in Muon"))?;
            if parameter.shape() != gradient.shape() { return Err(Error::new("Muon parameter/gradient shape mismatch")); }
            let selected = is_muon_matrix(&name, parameter.shape());
            active.push(!selected);
            states.push(if selected { Some(MuonState { momentum: vec![0.0; parameter.size()],
                rows: parameter.shape()[0], cols: parameter.shape()[1], decay }) } else { None });
        }
        if !states.iter().any(Option::is_some) { return Err(Error::new("Muon found no eligible 2D Transformer matrices")); }
        let adamw = AdamW::new_with_parameter_mask(model, config.adamw, active)?;
        Ok(Self { config, adamw, states, step_count: 0 })
    }

    pub fn step(&mut self, model: &mut GPT) -> Result<()> {
        if self.step_count == usize::MAX { return Err(Error::new("Muon step counter overflow")); }
        if self.states.len() != model.parameter_count_refs() { return Err(Error::new("Muon state does not match model")); }

        // Fase 1: preparar todos los updates Muon sin mutar modelo ni optimizer.
        // Si hay dimensiones inválidas, NaN/Inf u overflow, el paso se aborta limpio.
        let mut prepared: Vec<Option<(Vec<f32>, Vec<f32>)>> = Vec::with_capacity(self.states.len());
        for index in 0..self.states.len() {
            let Some(state) = self.states[index].as_ref() else { prepared.push(None); continue; };
            let (parameter, gradient) = model.parameter(index).ok_or_else(|| Error::new("Invalid Muon parameter index"))?;
            if parameter.shape() != [state.rows, state.cols] || gradient.shape() != parameter.shape()
                || state.momentum.len() != parameter.size() {
                return Err(Error::new("Muon matrix shape changed after optimizer construction"));
            }
            if parameter.data().iter().chain(gradient.data()).any(|v| !v.is_finite())
                || state.momentum.iter().any(|v| !v.is_finite()) {
                return Err(Error::new("Muon encountered non-finite parameter, gradient or momentum"));
            }
            let mut next_momentum = vec![0.0f32; gradient.size()];
            let mut update = vec![0.0f32; gradient.size()];
            for i in 0..update.len() {
                next_momentum[i] = self.config.momentum * state.momentum[i] + gradient.data()[i];
                update[i] = if self.config.nesterov {
                    gradient.data()[i] + self.config.momentum * next_momentum[i]
                } else { next_momentum[i] };
            }
            if next_momentum.iter().chain(update.iter()).any(|v| !v.is_finite()) {
                return Err(Error::new("Muon momentum/update overflowed; optimizer step was not applied"));
            }
            let ortho = orthogonalize(&update, state.rows, state.cols, self.config.ns_steps, self.config.epsilon)?;
            let scale = self.config.muon_learning_rate * 0.2 * (state.rows.max(state.cols) as f32).sqrt();
            let decay = self.config.adamw.weight_decay;
            let mut next_parameter = Vec::with_capacity(parameter.size());
            for i in 0..parameter.size() {
                let value = parameter.data()[i];
                let wd = if state.decay { decay * value } else { 0.0 };
                let next = value - scale * ortho[i] - self.config.muon_learning_rate * wd;
                if !next.is_finite() { return Err(Error::new("Muon parameter update is non-finite; optimizer step was not applied")); }
                next_parameter.push(next);
            }
            prepared.push(Some((next_momentum, next_parameter)));
        }

        // AdamW valida todo el inventario antes de mutar y solo toca su máscara.
        // A partir de aquí no quedan operaciones fallables: ambos grupos se confirman juntos.
        self.adamw.step(model)?;
        for (index, update) in prepared.into_iter().enumerate() {
            if let Some((momentum, values)) = update {
                let state = self.states[index].as_mut().expect("prepared Muon state");
                state.momentum = momentum;
                let (parameter, _) = model.parameter_mut(index).expect("validated Muon parameter");
                parameter.data_mut().copy_from_slice(&values);
            }
        }
        self.step_count += 1;
        Ok(())
    }

    pub fn config(&self) -> &MuonAdamWConfig { &self.config }
    pub fn step_count(&self) -> usize { self.step_count }
    pub fn adamw(&self) -> &AdamW { &self.adamw }
    pub fn adamw_mut(&mut self) -> &mut AdamW { &mut self.adamw }
    pub fn is_muon_parameter(&self, index: usize) -> bool {
        self.states.get(index).is_some_and(Option::is_some)
    }
    pub fn muon_momentum(&self, index: usize) -> Option<&[f32]> {
        self.states.get(index)?.as_ref().map(|state| state.momentum.as_slice())
    }
    pub fn muon_momentum_mut(&mut self, index: usize) -> Option<&mut [f32]> {
        self.states.get_mut(index)?.as_mut().map(|state| state.momentum.as_mut_slice())
    }
    pub fn set_step_count(&mut self, step_count: usize) {
        self.step_count = step_count;
        self.adamw.set_step_count(step_count);
    }
    pub fn set_learning_rates(&mut self, muon_lr: f32, adamw_lr: f32) -> Result<()> {
        if !muon_lr.is_finite() || muon_lr <= 0.0 { return Err(Error::new("Muon learning rate must be finite and positive")); }
        self.adamw.set_learning_rate(adamw_lr)?;
        self.config.muon_learning_rate = muon_lr;
        Ok(())
    }
    pub fn muon_parameter_count(&self) -> usize { self.states.iter().filter(|s| s.is_some()).count() }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let adam = self.adamw.to_bytes()?;
        let mut w = BytesWriter::new(); w.bytes(MAGIC); w.u32(VERSION);
        w.f32(self.config.muon_learning_rate); w.f32(self.config.momentum);
        w.u8(u8::from(self.config.nesterov)); w.u64(self.config.ns_steps as u64); w.f32(self.config.epsilon);
        w.u64(self.step_count as u64); w.u64(adam.len() as u64); w.bytes(&adam);
        w.u64(self.states.len() as u64);
        for state in &self.states {
            if let Some(s) = state { w.u8(1); w.u64(s.rows as u64); w.u64(s.cols as u64); w.u8(u8::from(s.decay));
                for &v in &s.momentum { if !v.is_finite() { return Err(Error::new("Cannot save non-finite Muon momentum")); } w.f32(v); }
            } else { w.u8(0); }
        }
        Ok(w.into_bytes())
    }
    pub fn from_bytes(data: &[u8], model: &GPT) -> Result<Self> {
        let mut r = BytesReader::from_bytes(data.to_vec()); r.magic(MAGIC)?;
        if r.u32()? != VERSION { return Err(Error::new("Unsupported Muon checkpoint version")); }
        let muon_learning_rate=r.f32()?; let momentum=r.f32()?; let nesterov=r.u8()?;
        if nesterov>1 { return Err(Error::new("Invalid Muon nesterov flag")); }
        let ns_steps=r.u64()? as usize; let epsilon=r.f32()?; let step_count=r.u64()? as usize;
        let adam_len=r.u64()? as usize; let adam_bytes=r.bytes(adam_len)?.to_vec();
        let mut optimizer=Self::new(model, MuonAdamWConfig { adamw: AdamWConfig::default(), muon_learning_rate, momentum, nesterov:nesterov!=0, ns_steps, epsilon })?;
        optimizer.adamw=AdamW::from_bytes(&adam_bytes,model)?;
        optimizer.config.adamw = *optimizer.adamw.config();
        optimizer.step_count=step_count;
        let count=r.u64()? as usize; if count!=optimizer.states.len() { return Err(Error::new("Muon checkpoint parameter count mismatch")); }
        for i in 0..count {
            let present=r.u8()?; if present>1 { return Err(Error::new("Invalid Muon state marker")); }
            match (present, optimizer.states[i].as_mut()) {
                (0,None)=>{}, (1,Some(s))=>{ let rows=r.u64()? as usize; let cols=r.u64()? as usize; let decay=r.u8()?;
                    if rows!=s.rows || cols!=s.cols || decay>1 { return Err(Error::new("Muon checkpoint matrix metadata mismatch")); }
                    s.decay=decay!=0; s.momentum=r.values(rows.checked_mul(cols).ok_or_else(||Error::new("Muon matrix size overflow"))?)?;
                }, _=>return Err(Error::new("Muon checkpoint optimizer assignment mismatch")),
            }
        }
        r.expect_end()?; Ok(optimizer)
    }
    pub fn save(&self,path:&Path)->Result<()> { write_atomic(path,&self.to_bytes()?) }
    pub fn load(path:&Path,model:&GPT)->Result<Self> { let data=std::fs::read(path).map_err(|e|Error::new(format!("Cannot open {}: {e}",path.display())))?; Self::from_bytes(&data,model) }
}

fn is_muon_matrix(name:&str, shape:&[usize])->bool {
    if shape.len()!=2 || !name.starts_with("block") { return false; }
    name.ends_with("attention.output") || name.ends_with("mlp.gate") || name.ends_with("mlp.up")
        || name.ends_with("mlp.down") || name.ends_with("mlp.fc1") || name.ends_with("mlp.fc2")
}

pub(crate) fn orthogonalize(input:&[f32],rows:usize,cols:usize,steps:usize,epsilon:f32)->Result<Vec<f32>> {
    if rows==0 || cols==0 || input.len()!=rows.checked_mul(cols).ok_or_else(||Error::new("Muon matrix size overflow"))? {
        return Err(Error::new("Invalid Muon matrix dimensions"));
    }
    let transposed=rows>cols; let (m,n)=if transposed {(cols,rows)} else {(rows,cols)};
    let mut x=if transposed { let mut t=vec![0.0;input.len()]; for i in 0..rows { for j in 0..cols { t[j*n+i]=input[i*cols+j]; }} t } else { input.to_vec() };
    let norm=x.iter().map(|v|f64::from(*v)*f64::from(*v)).sum::<f64>().sqrt() as f32;
    if !norm.is_finite() { return Err(Error::new("Muon matrix norm is non-finite")); }
    if norm<=epsilon { return Ok(vec![0.0;input.len()]); }
    for v in &mut x { *v/=norm; }
    let (a,b,c)=NS_COEFFICIENTS;
    for _ in 0..steps {
        let mut gram=vec![0.0f32;m*m];
        for i in 0..m { for j in 0..m { let mut sum=0.0f64; for k in 0..n { sum+=f64::from(x[i*n+k])*f64::from(x[j*n+k]); } gram[i*m+j]=sum as f32; }}
        let mut gram2=vec![0.0f32;m*m];
        for i in 0..m { for j in 0..m { let mut sum=0.0f64; for k in 0..m { sum+=f64::from(gram[i*m+k])*f64::from(gram[k*m+j]); } gram2[i*m+j]=sum as f32; }}
        let mut next=vec![0.0f32;x.len()];
        for i in 0..m { for j in 0..n { let mut bx=0.0f64; for k in 0..m { bx+=(f64::from(b*gram[i*m+k]+c*gram2[i*m+k]))*f64::from(x[k*n+j]); } next[i*n+j]=a*x[i*n+j]+bx as f32; }}
        x=next;
    }
    if transposed { let mut out=vec![0.0;input.len()]; for i in 0..rows { for j in 0..cols { out[i*cols+j]=x[j*n+i]; }} Ok(out) } else { Ok(x) }
}

fn validate_config(c:MuonAdamWConfig)->Result<()> {
    if !c.muon_learning_rate.is_finite() || c.muon_learning_rate<=0.0 || !c.momentum.is_finite() || !(0.0..1.0).contains(&c.momentum)
        || c.ns_steps==0 || c.ns_steps>20 || !c.epsilon.is_finite() || c.epsilon<=0.0 {
        return Err(Error::new("Invalid Muon configuration"));
    } Ok(())
}

#[cfg(test)] mod tests {
    use super::*;
    use crate::gpt::GPT;
    #[test] fn hybrid_routes_transformer_matrices_and_keeps_embeddings_on_adamw() {
        let model=GPT::new_gqa_swiglu(16,8,4,2,1,12,8,7,1.0e-5).unwrap();
        let opt=MuonAdamW::new(&model,MuonAdamWConfig::default()).unwrap();
        assert_eq!(opt.muon_parameter_count(),4); // o_proj + gate/up/down; Q/K/V stay AdamW.
        assert!(opt.adamw().is_active(0)); // token embeddings
        assert!(opt.adamw().is_active(1)); // positional embeddings
    }
    #[test] fn newton_schulz_is_finite_for_rectangular_matrices() {
        for (r,c) in [(3,5),(5,3),(4,4)] {
            let input=(0..r*c).map(|i|(i as f32-3.0)*0.07).collect::<Vec<_>>();
            let output=orthogonalize(&input,r,c,5,1.0e-7).unwrap();
            assert_eq!(output.len(),input.len()); assert!(output.iter().all(|v|v.is_finite()));
        }
    }
    #[test] fn hybrid_step_and_checkpoint_round_trip() {
        let mut model=GPT::new_gqa_swiglu(16,8,4,2,1,12,8,11,1.0e-5).unwrap();
        let _=model.backward(&[1,2,3],1,3,&[2,3,4],&[1,1,1]).unwrap();
        let mut opt=MuonAdamW::new(&model,MuonAdamWConfig::default()).unwrap();
        opt.step(&mut model).unwrap(); assert_eq!(opt.step_count(),1);
        let bytes=opt.to_bytes().unwrap(); let restored=MuonAdamW::from_bytes(&bytes,&model).unwrap();
        assert_eq!(restored.step_count(),1); assert_eq!(restored.muon_parameter_count(),4);
    }
    #[test] fn rejected_muon_step_leaves_adamw_and_model_unchanged() {
        let mut model=GPT::new_gqa_swiglu(16,8,4,2,1,12,8,17,1.0e-5).unwrap();
        let _=model.backward(&[1,2,3],1,3,&[2,3,4],&[1,1,1]).unwrap();
        let mut opt=MuonAdamW::new(&model,MuonAdamWConfig::default()).unwrap();
        let before_state=opt.to_bytes().unwrap();
        let before_parameters:Vec<Vec<f32>>=(0..model.parameter_count_refs())
            .map(|i|model.parameter(i).unwrap().0.data().to_vec()).collect();
        model.parameter_mut(8).unwrap().0.data_mut()[0]=f32::NAN;
        let rejected=opt.step(&mut model);
        assert!(rejected.is_err());
        assert_eq!(opt.to_bytes().unwrap(),before_state);
        for i in 0..model.parameter_count_refs() {
            if i==8 { assert!(model.parameter(i).unwrap().0.data()[0].is_nan()); }
            else { assert_eq!(model.parameter(i).unwrap().0.data(),before_parameters[i].as_slice()); }
        }
    }
}
