//! SwiGLU feed-forward network: down(silu(gate(x)) * up(x)).
use crate::backprop::linear_backward;
use crate::error::{Error,Result};
use crate::ops::linear;
use crate::tensor::Tensor;
const INIT:f32=0.02;
#[derive(Clone,Debug)]
pub struct SwiGluForward { pub output:Tensor,pub gate:Tensor,pub up:Tensor,pub activated_gate:Tensor,pub product:Tensor }
#[derive(Clone,Debug)]
pub struct SwiGluGradients { pub gate_weights:Tensor,pub up_weights:Tensor,pub down_weights:Tensor }
#[derive(Clone,Debug)]
pub struct SwiGluBackward { pub input_gradient:Tensor,pub parameters:SwiGluGradients }
#[derive(Clone,Debug)]
pub struct SwiGlu { input_dim:usize,hidden_dim:usize,gate_weights:Tensor,up_weights:Tensor,down_weights:Tensor }
impl SwiGlu {
 pub fn new(input_dim:usize,hidden_dim:usize,seed:u32)->Result<Self>{
  if input_dim==0||hidden_dim==0{return Err(Error::new("SwiGLU dimensions must be positive"));}
  Ok(Self{input_dim,hidden_dim,
   gate_weights:Tensor::random([input_dim,hidden_dim],seed,-INIT,INIT)?,
   up_weights:Tensor::random([input_dim,hidden_dim],seed.wrapping_add(1),-INIT,INIT)?,
   down_weights:Tensor::random([hidden_dim,input_dim],seed.wrapping_add(2),-INIT,INIT)?})
 }
 pub fn input_dim(&self)->usize{self.input_dim}
 pub fn hidden_dim(&self)->usize{self.hidden_dim}
 pub fn gate_weights(&self)->&Tensor{&self.gate_weights}
 pub fn up_weights(&self)->&Tensor{&self.up_weights}
 pub fn down_weights(&self)->&Tensor{&self.down_weights}
 pub fn gate_weights_mut(&mut self)->&mut Tensor{&mut self.gate_weights}
 pub fn up_weights_mut(&mut self)->&mut Tensor{&mut self.up_weights}
 pub fn down_weights_mut(&mut self)->&mut Tensor{&mut self.down_weights}
 pub fn forward(&self,input:&Tensor)->Result<SwiGluForward>{
  if input.rank()!=3||input.shape()[2]!=self.input_dim{return Err(Error::new("SwiGLU input must have shape [batch, seq, input_dim]"));}
  let gate=linear(input,&self.gate_weights)?;let up=linear(input,&self.up_weights)?;
  let activated_gate=gate.map(|x|x/(1.0+(-x).exp()));
  let product=Tensor::new(gate.shape().to_vec(),activated_gate.data().iter().zip(up.data()).map(|(a,b)|a*b).collect())?;
  let output=linear(&product,&self.down_weights)?;
  Ok(SwiGluForward{output,gate,up,activated_gate,product})
 }
 pub fn backward(&self,input:&Tensor,forward:&SwiGluForward,output_gradient:&Tensor)->Result<SwiGluBackward>{
  if output_gradient.shape()!=forward.output.shape()||input.rank()!=3||input.shape()[2]!=self.input_dim||forward.gate.shape()!=forward.up.shape(){
   return Err(Error::new("SwiGLU backward shape mismatch"));
  }
  let down=linear_backward(&forward.product,&self.down_weights,output_gradient)?;
  let mut gg=vec![0.0;forward.gate.size()];let mut ug=vec![0.0;forward.up.size()];
  for i in 0..gg.len(){let g=forward.gate.data()[i];let s=1.0/(1.0+(-g).exp());
   let ds=s*(1.0+g*(1.0-s));let pg=down.input_gradient.data()[i];
   gg[i]=pg*forward.up.data()[i]*ds;ug[i]=pg*forward.activated_gate.data()[i];
  }
  let gate_gradient=Tensor::new(forward.gate.shape().to_vec(),gg)?;
  let up_gradient=Tensor::new(forward.up.shape().to_vec(),ug)?;
  let gate=linear_backward(input,&self.gate_weights,&gate_gradient)?;
  let up=linear_backward(input,&self.up_weights,&up_gradient)?;
  Ok(SwiGluBackward{input_gradient:gate.input_gradient.add(&up.input_gradient)?,
   parameters:SwiGluGradients{gate_weights:gate.weight_gradient,up_weights:up.weight_gradient,down_weights:down.weight_gradient}})
 }
}
#[cfg(test)]mod tests{use super::*;
 #[test]fn forward_and_backward_are_finite(){let m=SwiGlu::new(8,12,5).unwrap();let x=Tensor::random([2,3,8],7,-0.5,0.5).unwrap();
 let f=m.forward(&x).unwrap();assert_eq!(f.output.shape(),[2,3,8]);let g=Tensor::random([2,3,8],9,-0.2,0.2).unwrap();
 let b=m.backward(&x,&f,&g).unwrap();assert!(b.input_gradient.data().iter().all(|v|v.is_finite()));
 assert!(b.parameters.gate_weights.data().iter().any(|v|*v!=0.0));assert!(b.parameters.up_weights.data().iter().any(|v|*v!=0.0));}
 #[test]fn input_gradient_matches_finite_difference(){
  let m=SwiGlu::new(4,6,13).unwrap();
  let x=Tensor::new([1,2,4],vec![0.2,-0.1,0.3,0.4,-0.2,0.15,0.05,-0.3]).unwrap();
  let grad=Tensor::new([1,2,4],vec![0.3,-0.2,0.1,0.4,-0.1,0.25,-0.3,0.2]).unwrap();
  let forward=m.forward(&x).unwrap();
  let backward=m.backward(&x,&forward,&grad).unwrap();
  let objective=|values:Vec<f32>|{
   let output=m.forward(&Tensor::new([1,2,4],values).unwrap()).unwrap().output;
   output.data().iter().zip(grad.data()).map(|(a,b)|a*b).sum::<f32>()
  };
  let mut plus=x.data().to_vec(); let mut minus=plus.clone();
  let epsilon=1.0e-3; plus[2]+=epsilon; minus[2]-=epsilon;
  let numeric=(objective(plus)-objective(minus))/(2.0*epsilon);
  let analytic=backward.input_gradient.data()[2];
  assert!((numeric-analytic).abs()<2.0e-4,"numeric {numeric}, analytic {analytic}");
 }
 #[test]fn parameter_gradients_match_finite_difference(){
  let m=SwiGlu::new(4,5,23).unwrap();
  let x=Tensor::new([1,2,4],vec![0.2,-0.1,0.3,0.4,-0.2,0.15,0.05,-0.3]).unwrap();
  let grad=Tensor::new([1,2,4],vec![0.3,-0.2,0.1,0.4,-0.1,0.25,-0.3,0.2]).unwrap();
  let f=m.forward(&x).unwrap(); let b=m.backward(&x,&f,&grad).unwrap();
  let objective=|model:&SwiGlu|{let y=model.forward(&x).unwrap().output;
   y.data().iter().zip(grad.data()).map(|(a,b)|a*b).sum::<f32>()};
  let eps=1.0e-3;
  let mut plus=m.clone();plus.gate_weights_mut().data_mut()[3]+=eps;
  let mut minus=m.clone();minus.gate_weights_mut().data_mut()[3]-=eps;
  let numeric=(objective(&plus)-objective(&minus))/(2.0*eps);
  assert!((numeric-b.parameters.gate_weights.data()[3]).abs()<3.0e-4);
  let mut plus=m.clone();plus.up_weights_mut().data_mut()[5]+=eps;
  let mut minus=m.clone();minus.up_weights_mut().data_mut()[5]-=eps;
  let numeric=(objective(&plus)-objective(&minus))/(2.0*eps);
  assert!((numeric-b.parameters.up_weights.data()[5]).abs()<3.0e-4);
  let mut plus=m.clone();plus.down_weights_mut().data_mut()[7]+=eps;
  let mut minus=m.clone();minus.down_weights_mut().data_mut()[7]-=eps;
  let numeric=(objective(&plus)-objective(&minus))/(2.0*eps);
  assert!((numeric-b.parameters.down_weights.data()[7]).abs()<3.0e-4);
 }
 #[test]fn rejects_zero_dimensions(){assert!(SwiGlu::new(0,8,1).is_err());assert!(SwiGlu::new(8,0,1).is_err());}
}
