//! Grouped-Query Attention (GQA) and Multi-Query Attention (MQA).
//! Query heads share key/value heads in contiguous groups.

use crate::backprop::linear_backward;
use crate::error::{Error, Result};
use crate::ops::linear;
use crate::tensor::Tensor;

const INIT: f32 = 0.02;

#[derive(Clone, Debug)]
pub struct GqaAttentionForward {
    pub output: Tensor, pub context: Tensor, pub queries: Tensor,
    pub keys: Tensor, pub values: Tensor, pub probabilities: Tensor,
}
#[derive(Clone, Debug)]
pub struct GqaAttentionGradients {
    pub q_weights: Tensor, pub k_weights: Tensor, pub v_weights: Tensor, pub output_weights: Tensor,
}
#[derive(Clone, Debug)]
pub struct GqaAttentionBackward {
    pub input_gradient: Tensor, pub parameters: GqaAttentionGradients,
}
#[derive(Clone, Debug)]
pub struct GqaKvCache {
    batch: usize, kv_heads: usize, head_dim: usize, capacity: usize, len: usize,
    keys: Vec<f32>, values: Vec<f32>,
}
impl GqaKvCache {
    pub fn new(batch: usize, kv_heads: usize, head_dim: usize, capacity: usize) -> Result<Self> {
        if batch == 0 || kv_heads == 0 || head_dim == 0 || capacity == 0 {
            return Err(Error::new("GQA KV cache dimensions must be positive"));
        }
        let count = batch.checked_mul(kv_heads).and_then(|v| v.checked_mul(head_dim))
            .and_then(|v| v.checked_mul(capacity))
            .ok_or_else(|| Error::new("GQA KV cache size overflows usize"))?;
        Ok(Self { batch, kv_heads, head_dim, capacity, len: 0,
            keys: vec![0.0; count], values: vec![0.0; count] })
    }
    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }
    pub fn capacity(&self) -> usize { self.capacity }
    pub fn num_kv_heads(&self) -> usize { self.kv_heads }
    pub fn clear(&mut self) { self.len = 0; }
    fn append(&mut self, keys: &Tensor, values: &Tensor) -> Result<usize> {
        if keys.rank() != 4 || values.shape() != keys.shape() || keys.shape()[0] != self.batch
            || keys.shape()[1] != self.kv_heads || keys.shape()[3] != self.head_dim {
            return Err(Error::new("GQA cache expects [batch, kv_heads, tokens, head_dim]"));
        }
        let tokens = keys.shape()[2];
        let end = self.len.checked_add(tokens).ok_or_else(|| Error::new("GQA cache length overflow"))?;
        if tokens == 0 || end > self.capacity { return Err(Error::new("GQA KV cache capacity exceeded")); }
        let offset = self.len;
        for b in 0..self.batch { for h in 0..self.kv_heads {
            let dst = ((b * self.kv_heads + h) * self.capacity + offset) * self.head_dim;
            let src = ((b * self.kv_heads + h) * tokens) * self.head_dim;
            let count = tokens * self.head_dim;
            self.keys[dst..dst+count].copy_from_slice(&keys.data()[src..src+count]);
            self.values[dst..dst+count].copy_from_slice(&values.data()[src..src+count]);
        }}
        self.len = end; Ok(offset)
    }
}

#[derive(Clone, Debug)]
pub struct GqaAttention {
    embedding_dim: usize, num_query_heads: usize, num_kv_heads: usize, head_dim: usize,
    q_weights: Tensor, k_weights: Tensor, v_weights: Tensor, output_weights: Tensor,
}
impl GqaAttention {
    pub fn new(embedding_dim: usize, num_query_heads: usize, num_kv_heads: usize, seed: u32) -> Result<Self> {
        validate_config(embedding_dim, num_query_heads, num_kv_heads)?;
        let head_dim = embedding_dim / num_query_heads;
        let kv_dim = num_kv_heads * head_dim;
        Ok(Self {
            embedding_dim, num_query_heads, num_kv_heads, head_dim,
            q_weights: Tensor::random([embedding_dim, embedding_dim], seed, -INIT, INIT)?,
            k_weights: Tensor::random([embedding_dim, kv_dim], seed.wrapping_add(1), -INIT, INIT)?,
            v_weights: Tensor::random([embedding_dim, kv_dim], seed.wrapping_add(2), -INIT, INIT)?,
            output_weights: Tensor::random([embedding_dim, embedding_dim], seed.wrapping_add(3), -INIT, INIT)?,
        })
    }
    pub fn embedding_dim(&self) -> usize { self.embedding_dim }
    pub fn num_query_heads(&self) -> usize { self.num_query_heads }
    pub fn num_kv_heads(&self) -> usize { self.num_kv_heads }
    pub fn head_dim(&self) -> usize { self.head_dim }
    pub fn q_weights(&self) -> &Tensor { &self.q_weights }
    pub fn k_weights(&self) -> &Tensor { &self.k_weights }
    pub fn v_weights(&self) -> &Tensor { &self.v_weights }
    pub fn output_weights(&self) -> &Tensor { &self.output_weights }
    pub fn q_weights_mut(&mut self) -> &mut Tensor { &mut self.q_weights }
    pub fn k_weights_mut(&mut self) -> &mut Tensor { &mut self.k_weights }
    pub fn v_weights_mut(&mut self) -> &mut Tensor { &mut self.v_weights }
    pub fn output_weights_mut(&mut self) -> &mut Tensor { &mut self.output_weights }

    pub fn forward(&self, input: &Tensor) -> Result<GqaAttentionForward> {
        self.validate_input(input)?;
        let q = split_heads(&linear(input, &self.q_weights)?, self.num_query_heads, self.head_dim)?;
        let k = split_heads(&linear(input, &self.k_weights)?, self.num_kv_heads, self.head_dim)?;
        let v = split_heads(&linear(input, &self.v_weights)?, self.num_kv_heads, self.head_dim)?;
        self.attend(input.shape()[0], input.shape()[1], q, k, v)
    }
    pub fn new_kv_cache(&self, batch: usize, capacity: usize) -> Result<GqaKvCache> {
        GqaKvCache::new(batch, self.num_kv_heads, self.head_dim, capacity)
    }
    pub fn forward_cached(&self, input: &Tensor, cache: &mut GqaKvCache) -> Result<Tensor> {
        self.validate_input(input)?;
        if cache.batch != input.shape()[0] || cache.kv_heads != self.num_kv_heads || cache.head_dim != self.head_dim {
            return Err(Error::new("GQA cache configuration does not match attention"));
        }
        let q = split_heads(&linear(input, &self.q_weights)?, self.num_query_heads, self.head_dim)?;
        let k = split_heads(&linear(input, &self.k_weights)?, self.num_kv_heads, self.head_dim)?;
        let v = split_heads(&linear(input, &self.v_weights)?, self.num_kv_heads, self.head_dim)?;
        let offset = cache.append(&k, &v)?;
        let batch = input.shape()[0]; let q_len = input.shape()[1];
        let group = self.num_query_heads / self.num_kv_heads;
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let mut context = vec![0.0; batch * q_len * self.embedding_dim];
        let mut scores = vec![0.0f32; offset + q_len];
        for b in 0..batch { for qh in 0..self.num_query_heads {
            let kvh = qh / group;
            let qbase = ((b * self.num_query_heads + qh) * q_len) * self.head_dim;
            let kvbase = (b * self.num_kv_heads + kvh) * cache.capacity;
            for qi in 0..q_len {
                let visible = offset + qi;
                for ki in 0..=visible {
                    let mut dot = 0.0; let qo = qbase + qi * self.head_dim;
                    let ko = (kvbase + ki) * self.head_dim;
                    for d in 0..self.head_dim { dot += q.data()[qo+d] * cache.keys[ko+d]; }
                    scores[ki] = dot * scale;
                }
                let max = scores[..=visible].iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                for score in &mut scores[..=visible] { *score = (*score-max).exp(); sum += *score; }
                let out = (b*q_len+qi)*self.embedding_dim+qh*self.head_dim;
                for ki in 0..=visible {
                    let weight = scores[ki]/sum; let vo = (kvbase+ki)*self.head_dim;
                    for d in 0..self.head_dim { context[out+d] += weight*cache.values[vo+d]; }
                }
            }
        }}
        linear(&Tensor::new([batch,q_len,self.embedding_dim],context)?, &self.output_weights)
    }
    pub fn backward(&self, input: &Tensor, output_gradient: &Tensor) -> Result<GqaAttentionBackward> {
        let f = self.forward(input)?;
        if output_gradient.shape() != f.output.shape() { return Err(Error::new("GQA backward gradient shape mismatch")); }
        let out_back = linear_backward(&f.context, &self.output_weights, output_gradient)?;
        let batch=input.shape()[0]; let seq=input.shape()[1];
        let group=self.num_query_heads/self.num_kv_heads;
        let mut qg=vec![0.0;f.queries.size()]; let mut kg=vec![0.0;f.keys.size()];
        let mut vg=vec![0.0;f.values.size()]; let mut dp=vec![0.0f64;seq];
        let scale=1.0/(self.head_dim as f32).sqrt();
        for b in 0..batch { for qh in 0..self.num_query_heads {
            let kvh=qh/group; let qb=(b*self.num_query_heads+qh)*seq; let kb=(b*self.num_kv_heads+kvh)*seq;
            for qi in 0..seq {
                dp.fill(0.0); let qo=(qb+qi)*self.head_dim; let po=(qb+qi)*seq;
                let co=(b*seq+qi)*self.embedding_dim+qh*self.head_dim;
                for ki in 0..=qi {
                    let vo=(kb+ki)*self.head_dim; let p=f.probabilities.data()[po+ki];
                    for d in 0..self.head_dim {
                        let grad=out_back.input_gradient.data()[co+d];
                        vg[vo+d]+=p*grad; dp[ki]+=f64::from(grad)*f64::from(f.values.data()[vo+d]);
                    }
                }
                let weighted:f64=(0..=qi).map(|ki|dp[ki]*f64::from(f.probabilities.data()[po+ki])).sum();
                for ki in 0..=qi {
                    let p=f64::from(f.probabilities.data()[po+ki]);
                    let ds=p*(dp[ki]-weighted)*f64::from(scale); let ko=(kb+ki)*self.head_dim;
                    for d in 0..self.head_dim {
                        qg[qo+d]+=(ds*f64::from(f.keys.data()[ko+d])) as f32;
                        kg[ko+d]+=(ds*f64::from(f.queries.data()[qo+d])) as f32;
                    }
                }
            }
        }}
        let qflat=flatten_heads(&Tensor::new(f.queries.shape().to_vec(),qg)?,self.num_query_heads,self.head_dim)?;
        let kflat=flatten_heads(&Tensor::new(f.keys.shape().to_vec(),kg)?,self.num_kv_heads,self.head_dim)?;
        let vflat=flatten_heads(&Tensor::new(f.values.shape().to_vec(),vg)?,self.num_kv_heads,self.head_dim)?;
        let qb=linear_backward(input,&self.q_weights,&qflat)?;
        let kb=linear_backward(input,&self.k_weights,&kflat)?;
        let vb=linear_backward(input,&self.v_weights,&vflat)?;
        Ok(GqaAttentionBackward {
            input_gradient:qb.input_gradient.add(&kb.input_gradient)?.add(&vb.input_gradient)?,
            parameters:GqaAttentionGradients { q_weights:qb.weight_gradient,k_weights:kb.weight_gradient,
                v_weights:vb.weight_gradient,output_weights:out_back.weight_gradient }
        })
    }
    fn attend(&self,batch:usize,seq:usize,queries:Tensor,keys:Tensor,values:Tensor)->Result<GqaAttentionForward>{
        let group=self.num_query_heads/self.num_kv_heads;
        let mut probs=vec![0.0;batch*self.num_query_heads*seq*seq];
        let mut context=vec![0.0;batch*seq*self.embedding_dim];
        let scale=1.0/(self.head_dim as f32).sqrt(); let mut scores=vec![0.0;seq];
        for b in 0..batch { for qh in 0..self.num_query_heads {
            let kvh=qh/group; let qb=(b*self.num_query_heads+qh)*seq; let kb=(b*self.num_kv_heads+kvh)*seq;
            for qi in 0..seq {
                let qo=(qb+qi)*self.head_dim; let po=(qb+qi)*seq;
                for ki in 0..=qi { let ko=(kb+ki)*self.head_dim; let mut dot=0.0;
                    for d in 0..self.head_dim { dot+=queries.data()[qo+d]*keys.data()[ko+d]; }
                    scores[ki]=dot*scale;
                }
                let max=scores[..=qi].iter().copied().fold(f32::NEG_INFINITY,f32::max); let mut sum=0.0;
                for ki in 0..=qi { scores[ki]=(scores[ki]-max).exp(); sum+=scores[ki]; }
                let co=(b*seq+qi)*self.embedding_dim+qh*self.head_dim;
                for ki in 0..=qi { let p=scores[ki]/sum; probs[po+ki]=p; let vo=(kb+ki)*self.head_dim;
                    for d in 0..self.head_dim { context[co+d]+=p*values.data()[vo+d]; }
                }
            }
        }}
        let context=Tensor::new([batch,seq,self.embedding_dim],context)?;
        let output=linear(&context,&self.output_weights)?;
        Ok(GqaAttentionForward { output,context,queries,keys,values,
            probabilities:Tensor::new([batch,self.num_query_heads,seq,seq],probs)? })
    }
    fn validate_input(&self,input:&Tensor)->Result<()> {
        if input.rank()!=3 || input.shape()[2]!=self.embedding_dim {
            return Err(Error::new("GQA input must have shape [batch, seq, embedding_dim]"));
        } Ok(())
    }
}
fn validate_config(embedding:usize,query:usize,kv:usize)->Result<()> {
    if embedding==0||query==0||kv==0 { return Err(Error::new("GQA dimensions and head counts must be positive")); }
    if embedding%query!=0 { return Err(Error::new("embedding_dim must be divisible by num_query_heads")); }
    if query%kv!=0 { return Err(Error::new("num_query_heads must be divisible by num_kv_heads")); }
    Ok(())
}
fn split_heads(input:&Tensor,heads:usize,dim:usize)->Result<Tensor>{
    let (batch,seq)=(input.shape()[0],input.shape()[1]); let mut out=vec![0.0;batch*heads*seq*dim];
    for b in 0..batch { for h in 0..heads { for s in 0..seq {
        let src=(b*seq+s)*heads*dim+h*dim; let dst=((b*heads+h)*seq+s)*dim;
        out[dst..dst+dim].copy_from_slice(&input.data()[src..src+dim]);
    }}}
    Tensor::new([batch,heads,seq,dim],out)
}
fn flatten_heads(input:&Tensor,heads:usize,dim:usize)->Result<Tensor>{
    let (batch,seq)=(input.shape()[0],input.shape()[2]); let mut out=vec![0.0;batch*seq*heads*dim];
    for b in 0..batch { for h in 0..heads { for s in 0..seq {
        let src=((b*heads+h)*seq+s)*dim; let dst=(b*seq+s)*heads*dim+h*dim;
        out[dst..dst+dim].copy_from_slice(&input.data()[src..src+dim]);
    }}}
    Tensor::new([batch,seq,heads*dim],out)
}
#[cfg(test)]
mod tests {
 use super::*;
 #[test] fn supports_gqa_mqa_and_mha_shapes(){
  assert_eq!(GqaAttention::new(16,4,2,7).unwrap().k_weights().shape(),[16,8]);
  assert_eq!(GqaAttention::new(16,4,1,7).unwrap().k_weights().shape(),[16,4]);
  assert_eq!(GqaAttention::new(16,4,4,7).unwrap().k_weights().shape(),[16,16]);
 }
 #[test] fn rejects_invalid_groupings(){
  assert!(GqaAttention::new(15,4,2,1).is_err());
  assert!(GqaAttention::new(16,4,3,1).is_err());
 }
 #[test] fn input_gradient_matches_finite_difference(){
  let m=GqaAttention::new(4,2,1,17).unwrap();
  let x=Tensor::new([1,2,4],vec![0.2,-0.1,0.3,0.4,-0.2,0.15,0.05,-0.3]).unwrap();
  let grad=Tensor::new([1,2,4],vec![0.3,-0.2,0.1,0.4,-0.1,0.25,-0.3,0.2]).unwrap();
  let forward=m.forward(&x).unwrap();
  let backward=m.backward(&x,&grad).unwrap();
  let objective=|values:Vec<f32>|{
   let output=m.forward(&Tensor::new([1,2,4],values).unwrap()).unwrap().output;
   output.data().iter().zip(grad.data()).map(|(a,b)|a*b).sum::<f32>()
  };
  let mut plus=x.data().to_vec(); let mut minus=plus.clone();
  let epsilon=1.0e-3; plus[2]+=epsilon; minus[2]-=epsilon;
  let numeric=(objective(plus)-objective(minus))/(2.0*epsilon);
  let analytic=backward.input_gradient.data()[2];
  assert!((numeric-analytic).abs()<2.0e-4,"numeric {numeric}, analytic {analytic}");
  assert!(forward.output.data().iter().all(|value|value.is_finite()));
 }
 #[test] fn parameter_gradients_match_finite_difference(){
  // 4 query heads share 2 KV heads: verify grouped K/V gradient accumulation.
  let m=GqaAttention::new(8,4,2,29).unwrap();
  let x=Tensor::new([1,2,8],vec![
   0.2,-0.1,0.3,0.4,-0.2,0.15,0.05,-0.3,
   -0.15,0.25,0.1,-0.35,0.3,0.2,-0.1,0.05
  ]).unwrap();
  let grad=Tensor::new([1,2,8],vec![
   0.3,-0.2,0.1,0.4,-0.1,0.25,-0.3,0.2,
   -0.2,0.15,0.35,-0.1,0.25,-0.3,0.2,0.1
  ]).unwrap();
  let f=m.forward(&x).unwrap();let b=m.backward(&x,&grad).unwrap();
  let objective=|model:&GqaAttention|{let y=model.forward(&x).unwrap().output;
   y.data().iter().zip(grad.data()).map(|(a,b)|a*b).sum::<f32>()};
  let eps=1.0e-3;
  let mut plus=m.clone();plus.q_weights_mut().data_mut()[3]+=eps;
  let mut minus=m.clone();minus.q_weights_mut().data_mut()[3]-=eps;
  let numeric=(objective(&plus)-objective(&minus))/(2.0*eps);
  assert!((numeric-b.parameters.q_weights.data()[3]).abs()<3.0e-4,"q {numeric} != {}",b.parameters.q_weights.data()[3]);
  let mut plus=m.clone();plus.k_weights_mut().data_mut()[5]+=eps;
  let mut minus=m.clone();minus.k_weights_mut().data_mut()[5]-=eps;
  let numeric=(objective(&plus)-objective(&minus))/(2.0*eps);
  assert!((numeric-b.parameters.k_weights.data()[5]).abs()<3.0e-4,"k {numeric} != {}",b.parameters.k_weights.data()[5]);
  let mut plus=m.clone();plus.v_weights_mut().data_mut()[2]+=eps;
  let mut minus=m.clone();minus.v_weights_mut().data_mut()[2]-=eps;
  let numeric=(objective(&plus)-objective(&minus))/(2.0*eps);
  assert!((numeric-b.parameters.v_weights.data()[2]).abs()<3.0e-4,"v {numeric} != {}",b.parameters.v_weights.data()[2]);
  let mut plus=m.clone();plus.output_weights_mut().data_mut()[6]+=eps;
  let mut minus=m.clone();minus.output_weights_mut().data_mut()[6]-=eps;
  let numeric=(objective(&plus)-objective(&minus))/(2.0*eps);
  assert!((numeric-b.parameters.output_weights.data()[6]).abs()<3.0e-4,"o {numeric} != {}",b.parameters.output_weights.data()[6]);
  assert!(f.output.data().iter().all(|v|v.is_finite()));
 }
 #[test] fn forward_backward_and_compact_cache_work(){
  let m=GqaAttention::new(16,4,2,3).unwrap(); let x=Tensor::random([1,5,16],9,-0.5,0.5).unwrap();
  let f=m.forward(&x).unwrap(); assert_eq!(f.output.shape(),[1,5,16]); assert_eq!(f.keys.shape(),[1,2,5,4]);
  let g=Tensor::random([1,5,16],11,-0.2,0.2).unwrap(); let b=m.backward(&x,&g).unwrap();
  assert!(b.input_gradient.data().iter().all(|v|v.is_finite()));
  let close = |left: &Tensor, right: &Tensor| {
   assert_eq!(left.shape(), right.shape());
   for (a, b) in left.data().iter().zip(right.data()) {
    assert!((a-b).abs() < 1.0e-5, "cached/full mismatch: {a} != {b}");
   }
  };
  let mut prefill = m.new_kv_cache(1,5).unwrap();
  let y = m.forward_cached(&x,&mut prefill).unwrap();
  close(&y, &f.output);
  assert_eq!(prefill.len(),5);

  let mut incremental = m.new_kv_cache(1,5).unwrap();
  let mut pieces = Vec::new();
  for position in 0..5 {
   let token = Tensor::new([1,1,16], x.data()[position*16..(position+1)*16].to_vec()).unwrap();
   let output = m.forward_cached(&token, &mut incremental).unwrap();
   pieces.extend_from_slice(output.data());
  }
  let incremental_output = Tensor::new([1,5,16], pieces).unwrap();
  close(&incremental_output, &f.output);
 }
}
