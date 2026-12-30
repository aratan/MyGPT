//! Mini GPT en Rust: tensor, BPE, transformer, entrenamiento e inferencia.
//!
//! Port del proyecto C++ homónimo, con los mismos formatos binarios de
//! checkpoint y dependencias de formato aisladas en adaptadores de borde.

pub mod attention;
pub mod backprop;
pub mod chat_mode;

// CUDA Driver API support is opt-in and currently targets Linux.
#[cfg(all(feature = "cuda", target_os = "linux"))]
pub mod cuda;

#[cfg(all(feature = "cuda", not(target_os = "linux")))]
compile_error!("the `cuda` feature currently supports Linux only");
pub mod cli;
pub mod data;
pub mod device;
pub mod embedding;
pub mod error;
pub mod gpt;
pub mod gqa;
pub mod inference;
pub mod layer_norm;
pub mod live_ui;
pub mod loss;
pub mod looped;
pub mod checkpoint;
pub mod monitor;
pub mod muon;
pub mod ops;
pub mod rng;
pub mod serialize;
pub mod sha256;
pub mod streaming;
pub mod swiglu;
pub mod import;
pub mod synthetic;
pub mod tensor;
pub mod tokenizer;
pub mod trace;
pub mod training_state;
pub mod transformer;

pub use attention::CausalSelfAttention;
pub use backprop::GPTGradients;
pub use checkpoint::CheckpointBundle;
pub use data::{CorpusSplit, DataLoaderState, SequenceBatch, TextDataLoader};
pub use streaming::{SequenceLoader, StreamingDataLoader};
pub use embedding::Embedding;
pub use error::{Error, Result};
pub use gpt::{
    BestOfNResult, GPTParameterCount, GenerationConfig, KvCache, SamplingStrategy, StopCondition,
    TestTimeConfig, GPT,
};
pub use layer_norm::LayerNorm;
pub use loss::{cross_entropy, cross_entropy_backward, perplexity, shift_tokens};
pub use tensor::Tensor;
pub use tokenizer::BpeTokenizer;
pub use training_state::{load_training_state, save_training_state, LoaderState, TrainingState};
pub use transformer::TransformerBlock;

pub mod optim {
    pub use crate::adamw::{clip_gradients, gradient_global_norm, AdamW, AdamWConfig};
    pub use crate::muon::{MuonAdamW, MuonAdamWConfig};
}

pub mod adamw;

pub use looped::LoopedTopology;
