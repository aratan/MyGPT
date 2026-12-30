use mini_gpt::adamw::{clip_gradients, scale_gradients, AdamW, AdamWConfig};
use mini_gpt::muon::{MuonAdamW, MuonAdamWConfig};
use mini_gpt::cli;
use mini_gpt::data::{
    deduplicate_corpus_lines, ensure_distinct_corpora, read_utf8_file, remove_validation_leakage,
    split_corpus_utf8, SequenceBatch, TextDataLoader,
};
use mini_gpt::streaming::{
    is_jsonl_source, SequenceLoader, StreamingDataLoader, DEFAULT_BLOCK_SIZE,
};
use mini_gpt::import::jsonl::DEFAULT_TEXT_POINTER;
use mini_gpt::device::{self, Device, DevicePreference};
use mini_gpt::loss::{cross_entropy, mean_softmax_entropy, perplexity};
use mini_gpt::monitor::{MonitorDecision, TrainingMonitor, TrainingMonitorConfig};
use mini_gpt::live_ui::{LiveUi, TrainMetrics};
use mini_gpt::rng::Rng;
use mini_gpt::checkpoint::CheckpointBundle;
use mini_gpt::serialize::write_bytes_atomic;
use mini_gpt::training_state::{
    load_training_state, LoaderState, MemoryFingerprint, TrainingState,
};
use mini_gpt::{Error, LoopedTopology, Result, Tensor, TestTimeConfig, GPT};
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(all(feature = "cuda", target_os = "linux"))]
use mini_gpt::cuda::tensor::CudaBackend;
#[cfg(all(feature = "cuda", target_os = "linux"))]
use mini_gpt::cuda::{CudaGPT, CudaMemorySnapshot, CudaOptimizerState, CudaRuntime};

struct CheckpointPaths {
    model: PathBuf,
    optimizer: PathBuf,
    state: PathBuf,
}

fn derived_paths(model: &Path) -> CheckpointPaths {
    let parent = model.parent().unwrap_or(Path::new(""));
    let stem = model
        .file_stem()
        .map(|value| value.to_string_lossy().to_string())
        .unwrap_or_default();
    let extension = model
        .extension()
        .map(|value| format!(".{}", value.to_string_lossy()))
        .unwrap_or_default();
    CheckpointPaths {
        model: model.to_path_buf(),
        optimizer: parent.join(format!("{stem}_adamw{extension}")),
        state: PathBuf::from(format!("{}.data", model.display())),
    }
}

fn next_paths(resume: &Path) -> CheckpointPaths {
    let parent = resume.parent().unwrap_or(Path::new(""));
    let stem = resume
        .file_stem()
        .map(|value| value.to_string_lossy().to_string())
        .unwrap_or_default();
    let extension = resume
        .extension()
        .map(|value| format!(".{}", value.to_string_lossy()))
        .unwrap_or_default();
    derived_paths(&parent.join(format!("{stem}_next{extension}")))
}

fn bundle_path(model: &Path) -> PathBuf {
    PathBuf::from(format!("{}.ckpt", model.display()))
}

/// Accept both the model path (model.bin) and the bundle path (model.bin.ckpt).
/// Internally all resume paths are normalized to the model path so that the
/// bundle, legacy sidecars, and default output names are derived consistently.
fn normalize_resume_path(resume: &Path) -> PathBuf {
    let Some(file_name) = resume.file_name().and_then(|name| name.to_str()) else {
        return resume.to_path_buf();
    };
    let Some(model_name) = file_name.strip_suffix(".ckpt") else {
        return resume.to_path_buf();
    };
    if model_name.is_empty() {
        return resume.to_path_buf();
    }
    resume.with_file_name(model_name)
}

/// Decides the epoch and token counters after trying to restore the loader.
/// A rejected loader state must reset progress even when the corpus and
/// tokenizer paths still match; otherwise the run reports tokens that were
/// never processed with the new cache.
fn progress_after_restore(
    previous: Option<(usize, usize)>,
    restored: std::result::Result<(), String>,
) -> (usize, usize) {
    match (restored, previous) {
        (Ok(()), Some(progress)) => progress,
        _ => (1, 0),
    }
}

fn normalized_path(path: &str) -> String {
    std::fs::canonicalize(path)
        .unwrap_or_else(|_| PathBuf::from(path))
        .to_string_lossy()
        .to_string()
}

fn validate_device_architecture(_device: Device, _model: &GPT) -> Result<()> {
    // GQA+SwiGLU is now supported on CUDA
    Ok(())
}

fn default_gqa_kv_heads(query_heads: usize) -> usize {
    if query_heads <= 1 {
        return 1;
    }
    (1..query_heads)
        .rev()
        .find(|kv_heads| query_heads % kv_heads == 0)
        .unwrap_or(1)
}

fn apply_looped_topology_args(model: &mut GPT, args: &[String]) -> Result<()> {
    let flags = ["--prelude-layers", "--core-layers", "--coda-layers"];
    let supplied = flags.iter().filter(|flag| cli::has(args, flag)).count();
    if supplied == 0 {
        return Ok(());
    }
    if supplied != flags.len() {
        return Err(Error::new(
            "Debes indicar juntos --prelude-layers, --core-layers y --coda-layers",
        ));
    }
    let topology = LoopedTopology::new(
        cli::size_value(args, "--prelude-layers", 0, 0)?,
        cli::size_value(args, "--core-layers", 0, 1)?,
        cli::size_value(args, "--coda-layers", 0, 0)?,
        model.blocks().len(),
    )?;
    model.set_looped_topology(topology)
}

fn print_help() {
    println!(
        r#"gpt_train - Entrena o reanuda un GPT

Desde cero:
  gpt_train --train-corpus <train> --validation-corpus <validation> --tokenizer <bpe> [opciones]
  Compatibilidad legacy: --corpus <archivo> (split interno 90/10)

Reanudar (acepta el modelo o su bundle .ckpt):
  gpt_train --resume <model.bin|model.bin.ckpt> --steps <N> [opciones]

Datos:
             --corpus <ruta>              Corpus único legacy; split interno 90/10
           --train-corpus <ruta>        Split oficial de entrenamiento
           --validation-corpus <ruta>   Split oficial de validación (junto a train)
           --cache-dir <ruta>           Caché tokenizada en disco y loader por bloques
           --block-size <N>             Registros por bloque en streaming (defecto: 4096)
           --jsonl-text-field <pointer> JSON Pointer del texto, obligatorio para JSONL
           --tokenizer <ruta>           Vocabulario BPE
  --resume <ruta>              Checkpoint a continuar
  --steps <N>                  Pasos adicionales (defecto: 20)
  --batch-size <N>             Tamaño de batch (defecto: 2)
  --grad-accum <N>             Micro-batches acumulados por paso (defecto: 1)
  --context-length <N>         Tokens por secuencia (defecto: 128)
  --seed <N>                   Semilla de datos (defecto: 42)
  --device <modo>              auto, cpu o cuda (defecto: cpu)

Arquitectura, solo desde cero:
  --architecture <modo>        gqa-swiglu (defecto en modelos nuevos) o legacy
  --num-kv-heads <N>           Cabezas KV GQA; defecto: mayor divisor propio de --num-heads
  --embedding-dim <N>          Defecto: 256
  --num-heads <N>              Defecto: 4
  --num-layers <N>             Defecto: 4
  --mlp-hidden-dim <N>         Defecto: 1024
  --max-seq-len <N>            Defecto: 128; máximo: 256

Topología recurrente (opcional; usar los tres flags juntos, también al reanudar):
  --prelude-layers <N>         Capas no recurrentes iniciales (defecto: 0)
  --core-layers <N>            Capas compartidas recurrentes (obligatorio si se configura)
  --coda-layers <N>            Capas no recurrentes finales (defecto: 0)

Optimización:
  --lr <x>                     Defecto: 0.0003; al reanudar solo se aplica si se indica
  --beta1 <x>                   Defecto: 0.9
  --beta2 <x>                   Defecto: 0.999
  --epsilon <x>                 Defecto: 1e-8
  --weight-decay <x>             Defecto: 0.01
  --clip <x>                     Norma global máxima (defecto: 1.0)

Monitor:
  --no-monitor                  Desactiva la monitorización
  --no-ui                       Desactiva el panel de métricas en terminal (ratatui)
  --loss-sigma <N>              Desviaciones para pico de pérdida (defecto: 4.0)
  --grad-limit <x>              Norma anómala de gradientes (defecto: 10.0)
  --min-entropy-ratio <x>       Entropía mínima / ln(vocab) (defecto: 0.05)
  --early-stop-patience <N>     Evaluaciones divergentes (defecto: 3)
  --max-rollbacks <N>           Rollbacks antes de abortar (defecto: 3)
  --train-ttc-cycles <N>        Profundidad recurrente máxima por paso (defecto: 1)

Registro y checkpoints:
  --save-every <N>              Guardar cada N pasos; 0 desactiva (defecto: 50)
  --eval-every <N>              Evaluar cada N pasos; 0 desactiva (defecto: 10)
  --validation-samples <N>      Secuencias por evaluación (defecto: 16)
  --log-every <N>               Registrar cada N pasos (defecto: 1)
  --output-model <ruta>         Modelo de salida
  --output-optimizer <ruta>     Estado serializado del optimizador
  --output-state <ruta>         Estado de datos de salida
  --optimizer <ruta>             Estado AdamW de entrada (solo checkpoint legacy)
  --optimizer-type <tipo>        adamw (defecto) o muon-adamw
  --muon-lr <x>                  Learning rate Muon (defecto: 0.02)
  --muon-momentum <x>            Momentum Muon (defecto: 0.95)
  --muon-ns-steps <N>            Iteraciones Newton-Schulz (defecto: 5)
  --overwrite                    Autoriza sobrescribir salidas
  --help                         Muestra esta ayuda

Los argumentos train/validation deben proporcionarse juntos y no combinarse con --corpus.
Los bundles guardan modelo, tipo/estado del optimizador y datos; los checkpoints separados legacy siguen siendo compatibles.
El checkpoint se publica como <model>.ckpt (modelo + AdamW + datos) y luego se
actualizan los ficheros separados como espejo; al reanudar se prefiere el bundle.
Los rollbacks restauran el último checkpoint escrito en disco.
Por defecto, al reanudar se crea *_next.bin."#
    );
}
fn evaluate_subset(loader: &mut SequenceLoader, model: &GPT, max_samples: usize) -> Result<f64> {
    loader.reset_validation();
    let mut loss_sum = 0.0f64;
    let mut tokens = 0usize;
    let mut samples = 0usize;
    while samples < max_samples {
        let Some(batch) = loader.next_validation_batch()? else {
            break;
        };
        let logits: Tensor = model.forward(&batch.inputs, batch.batch_size, batch.seq_len)?;
        let loss = cross_entropy(&logits, &batch.targets, &batch.mask)?;
        loss_sum += f64::from(loss) * batch.real_tokens as f64;
        tokens += batch.real_tokens;
        samples += batch.batch_size;
    }
    if tokens == 0 {
        return Err(Error::new("No hay muestras de validación disponibles"));
    }
    Ok(loss_sum / tokens as f64)
}

enum TrainOptimizer {
    AdamW(AdamW),
    Muon(MuonAdamW),
}

impl TrainOptimizer {
    fn is_muon(&self) -> bool { matches!(self, Self::Muon(_)) }
    fn step(&mut self, model: &mut GPT) -> Result<()> { match self { Self::AdamW(v) => v.step(model), Self::Muon(v) => v.step(model) } }
    fn step_count(&self) -> usize { match self { Self::AdamW(v) => v.step_count(), Self::Muon(v) => v.step_count() } }
    fn config(&self) -> AdamWConfig { match self { Self::AdamW(v) => *v.config(), Self::Muon(v) => v.config().adamw } }
    fn set_learning_rate(&mut self, lr: f32) -> Result<()> {
        match self {
            Self::AdamW(value) => value.set_learning_rate(lr),
            Self::Muon(value) => {
                let current_adamw_lr = value.config().adamw.learning_rate;
                let scaled_muon_lr = value.config().muon_learning_rate * (lr / current_adamw_lr);
                value.set_learning_rates(scaled_muon_lr, lr)
            }
        }
    }
    fn to_bytes(&self) -> Result<Vec<u8>> { match self { Self::AdamW(v) => v.to_bytes(), Self::Muon(v) => v.to_bytes() } }
    fn from_bytes(data: &[u8], model: &GPT) -> Result<Self> {
        if data.starts_with(b"MINIMUON") { Ok(Self::Muon(MuonAdamW::from_bytes(data, model)?)) }
        else if data.starts_with(b"MINIADAM") { Ok(Self::AdamW(AdamW::from_bytes(data, model)?)) }
        else { Err(Error::new("Tipo de optimizador desconocido en checkpoint")) }
    }
}

/// Entrenador con el mismo bucle para CPU y GPU. En CUDA conserva además el
/// modelo host y el AdamW host como destinos de checkpoint explícitos.
enum Trainer {
    Cpu {
        model: GPT,
        optimizer: TrainOptimizer,
    },
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    Cuda {
        _runtime: CudaRuntime,
        backend: CudaBackend,
        model: CudaGPT,
        optimizer: CudaOptimizerState,
        host_model: GPT,
        host_optimizer: TrainOptimizer,
    },
}

impl Trainer {
    fn parameter_count(&self) -> usize {
        match self {
            Self::Cpu { model, .. } => model.parameter_count().total(),
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            Self::Cuda { host_model, .. } => host_model.parameter_count().total(),
        }
    }

    fn is_muon(&self) -> bool {
        match self {
            Self::Cpu { optimizer, .. } => optimizer.is_muon(),
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            Self::Cuda { host_optimizer, .. } => host_optimizer.is_muon(),
        }
    }

    fn step_count(&self) -> usize {
        match self {
            Self::Cpu { optimizer, .. } => optimizer.step_count(),
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            Self::Cuda { optimizer, .. } => optimizer.step_count(),
        }
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn cuda_memory_snapshot(&self) -> Result<Option<CudaMemorySnapshot>> {
        match self {
            Self::Cpu { .. } => Ok(None),
            Self::Cuda { backend, .. } => Ok(Some(backend.memory_snapshot()?)),
        }
    }

    fn zero_grad(&mut self) -> Result<()> {
        match self {
            Self::Cpu { model, .. } => {
                model.zero_grad();
                Ok(())
            }
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            Self::Cuda { backend, model, .. } => model.zero_grad(backend),
        }
    }

    fn backward(&mut self, batch: &SequenceBatch, cycles: usize) -> Result<f32> {
        match self {
            Self::Cpu { model, .. } => model.backward_with_cycles(
                &batch.inputs,
                batch.batch_size,
                batch.seq_len,
                &batch.targets,
                &batch.mask,
                cycles,
            ),
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            Self::Cuda { backend, model, .. } => model.backward_with_cycles(
                backend,
                &batch.inputs,
                batch.batch_size,
                batch.seq_len,
                &batch.targets,
                Some(&batch.mask),
                cycles,
            ),
        }
    }

    fn scale_gradients(&mut self, factor: f32) -> Result<()> {
        match self {
            Self::Cpu { model, .. } => scale_gradients(model, factor),
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            Self::Cuda { backend, model, .. } => model.scale_gradients(backend, factor),
        }
    }

    fn clip_gradients(&mut self, max_norm: f64) -> Result<f64> {
        match self {
            Self::Cpu { model, .. } => clip_gradients(model, max_norm),
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            Self::Cuda {
                backend,
                model,
                optimizer,
                ..
            } => optimizer.clip_gradients(backend, model, max_norm),
        }
    }

    fn step(&mut self, config: AdamWConfig) -> Result<()> {
        match self {
            Self::Cpu { model, optimizer } => {
                let _ = config;
                optimizer.step(model)
            }
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            Self::Cuda {
                backend,
                model,
                optimizer,
                ..
            } => optimizer.step(backend, model, config),
        }
    }

    fn evaluate(&mut self, loader: &mut SequenceLoader, max_samples: usize) -> Result<f64> {
        match self {
            Self::Cpu { model, .. } => evaluate_subset(loader, model, max_samples),
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            Self::Cuda { backend, model, .. } => {
                evaluate_subset_cuda(loader, backend, model, max_samples)
            }
        }
    }

    fn softmax_entropy(&mut self, batch: &SequenceBatch) -> Result<f32> {
        match self {
            Self::Cpu { model, .. } => {
                let logits = model.forward(&batch.inputs, batch.batch_size, batch.seq_len)?;
                mean_softmax_entropy(&logits, &batch.mask)
            }
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            Self::Cuda { backend, model, .. } => model.softmax_entropy(
                backend,
                &batch.inputs,
                batch.batch_size,
                batch.seq_len,
                Some(&batch.mask),
            ),
        }
    }

    fn output_weight(&self) -> Result<f32> {
        match self {
            Self::Cpu { model, .. } => model.output_weights().at(&[0, 0]),
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            Self::Cuda { host_model, .. } => host_model.output_weights().at(&[0, 0]),
        }
    }

    /// Serializa pesos y momentos para el checkpoint. En CUDA sincroniza una
    /// sola vez, fuera del bucle de entrenamiento.
    fn serialized(&mut self) -> Result<(Vec<u8>, Vec<u8>)> {
        match self {
            Self::Cpu { model, optimizer } => {
                Ok((model.to_bytes()?, optimizer.to_bytes()?))
            }
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            Self::Cuda {
                backend,
                model,
                optimizer,
                host_model,
                host_optimizer,
                ..
            } => {
                model.copy_parameters_to_cpu(backend, host_model)?;
                match host_optimizer {
                    TrainOptimizer::AdamW(value) => optimizer.export_to_adamw(backend, value)?,
                    TrainOptimizer::Muon(value) => optimizer.export_to_muon(backend, value)?,
                }
                Ok((host_model.to_bytes()?, host_optimizer.to_bytes()?))
            }
        }
    }
}

/// Publica modelo, AdamW y estado en un único bundle atómico y, después,
/// actualiza los ficheros separados como espejo de compatibilidad.
fn write_checkpoint(
    trainer: &mut Trainer,
    output: &CheckpointPaths,
    state: &TrainingState,
) -> Result<()> {
    let (model_bytes, optimizer_bytes) = trainer.serialized()?;
    let bundle = CheckpointBundle::new(model_bytes, optimizer_bytes, state.to_bytes());
    let path = bundle_path(&output.model);
    bundle.save(&path)?;
    let mut mirror_error = None;
    for (mirror, bytes) in [
        (&output.model, bundle.model()),
        (&output.optimizer, bundle.optimizer()),
        (&output.state, bundle.state()),
    ] {
        if let Err(error) = write_bytes_atomic(mirror, bytes) {
            if mirror_error.is_none() {
                mirror_error = Some(error);
            }
        }
    }
    if let Some(error) = mirror_error {
        println!(
            "  Aviso: bundle {} confirmado, pero un espejo no se pudo escribir: {error}",
            path.display()
        );
    }
    Ok(())
}

fn build_trainer(device: Device, model: GPT, optimizer: TrainOptimizer) -> Result<Trainer> {
    match device {
        Device::Cpu => Ok(Trainer::Cpu { model, optimizer }),
        Device::Cuda => {
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            {
                let runtime = CudaRuntime::discover()?;
                let backend = CudaBackend::new(&runtime, 0)?;
                let gpu_model = CudaGPT::from_cpu(&backend, &model)?;
                let gpu_optimizer = match &optimizer {
                    TrainOptimizer::AdamW(value) => {
                        CudaOptimizerState::from_adamw(&backend, &gpu_model, value)?
                    }
                    TrainOptimizer::Muon(value) => {
                        CudaOptimizerState::from_muon(&backend, &gpu_model, value)?
                    }
                };
                Ok(Trainer::Cuda {
                    _runtime: runtime,
                    backend,
                    model: gpu_model,
                    optimizer: gpu_optimizer,
                    host_model: model,
                    host_optimizer: optimizer,
                })
            }
            #[cfg(not(all(feature = "cuda", target_os = "linux")))]
            {
                let _ = (model, optimizer);
                Err(Error::new(
                    "CUDA no está disponible en este binario; recompila con --features cuda",
                ))
            }
        }
    }
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
fn evaluate_subset_cuda(
    loader: &mut SequenceLoader,
    backend: &CudaBackend,
    model: &CudaGPT,
    max_samples: usize,
) -> Result<f64> {
    loader.reset_validation();
    let mut loss_sum = 0.0f64;
    let mut tokens = 0usize;
    let mut samples = 0usize;
    while samples < max_samples {
        let Some(batch) = loader.next_validation_batch()? else {
            break;
        };
        let loss = model.cross_entropy_loss(
            backend,
            &batch.inputs,
            batch.batch_size,
            batch.seq_len,
            &batch.targets,
            Some(&batch.mask),
        )?;
        loss_sum += f64::from(loss) * batch.real_tokens as f64;
        tokens += batch.real_tokens;
        samples += batch.batch_size;
    }
    if tokens == 0 {
        return Err(Error::new("No hay muestras de validación disponibles"));
    }
    Ok(loss_sum / tokens as f64)
}

fn main() {
    if let Err(error) = run() {
        eprintln!("Error: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args = cli::collect_arguments();
    if cli::has(&args, "--help") {
        print_help();
        return Ok(());
    }
    cli::validate(
        &args,
        &["--help", "--overwrite", "--no-monitor", "--no-ui"],
        &[
            "--device",
            "--architecture",
            "--optimizer-type",
            "--muon-lr",
            "--muon-momentum",
            "--muon-ns-steps",
            "--num-kv-heads",
            "--loss-sigma",
            "--grad-limit",
            "--min-entropy-ratio",
            "--early-stop-patience",
            "--max-rollbacks",
            "--train-ttc-cycles",
            "--prelude-layers",
            "--core-layers",
            "--coda-layers",
            "--corpus",
            "--train-corpus",
            "--validation-corpus",
            "--cache-dir",
            "--block-size",
            "--jsonl-text-field",
            "--tokenizer",
            "--resume",
            "--steps",
            "--batch-size",
            "--grad-accum",
            "--context-length",
            "--seed",
            "--embedding-dim",
            "--num-heads",
            "--num-layers",
            "--mlp-hidden-dim",
            "--max-seq-len",
            "--lr",
            "--beta1",
            "--beta2",
            "--epsilon",
            "--weight-decay",
            "--clip",
            "--save-every",
            "--eval-every",
            "--validation-samples",
            "--log-every",
            "--output-model",
            "--output-optimizer",
            "--output-state",
            "--optimizer",
        ],
    )?;

    let resume = cli::value(&args, "--resume", "")?;
    let resume_path = normalize_resume_path(Path::new(&resume));
    let is_resume = !resume.is_empty();
    let overwrite = cli::has(&args, "--overwrite");
    let additional_steps = cli::size_value(&args, "--steps", 20, 1)?;
    let batch_size = cli::size_value(&args, "--batch-size", 2, 1)?;
    let grad_accum = cli::size_value(&args, "--grad-accum", 1, 1)?;
    let context_length = cli::size_value(&args, "--context-length", 128, 1)?;
    let save_every = cli::size_value(&args, "--save-every", 50, 0)?;
    let eval_every = cli::size_value(&args, "--eval-every", 10, 0)?;
    let validation_samples = cli::size_value(&args, "--validation-samples", 16, 1)?;
    let log_every = cli::size_value(&args, "--log-every", 1, 1)?;
    let seed = cli::size_value(&args, "--seed", 42, 0)? as u32;
    let max_train_cycles = cli::size_value(&args, "--train-ttc-cycles", 1, 1)?;
    if max_train_cycles > TestTimeConfig::MAX_EXTRA_CYCLES + 1 {
        return Err(Error::new(format!(
            "--train-ttc-cycles no puede superar {}",
            TestTimeConfig::MAX_EXTRA_CYCLES + 1
        )));
    }
    let mut ttc_rng = Rng::new(seed ^ 0x9E37_79B9);
    let clipping = f64::from(cli::float_value(&args, "--clip", 1.0)?);
    if !clipping.is_finite() || clipping <= 0.0 {
        return Err(Error::new("--clip debe ser positivo"));
    }
    let device = device::resolve(DevicePreference::parse(&cli::value(
        &args, "--device", "cpu",
    )?)?)?;
    let monitor_enabled = !cli::has(&args, "--no-monitor");
    let monitor_config = TrainingMonitorConfig {
        loss_sigma_threshold: cli::float_value(&args, "--loss-sigma", 4.0)?,
        gradient_norm_limit: f64::from(cli::float_value(&args, "--grad-limit", 10.0)?),
        min_entropy_ratio: cli::float_value(&args, "--min-entropy-ratio", 0.05)?,
        early_stopping_patience: cli::size_value(&args, "--early-stop-patience", 3, 1)?,
        max_rollbacks: cli::size_value(&args, "--max-rollbacks", 3, 1)?,
        ..TrainingMonitorConfig::default()
    };

    let mut output = if is_resume {
        next_paths(&resume_path)
    } else {
        derived_paths(Path::new("gpt_checkpoint.bin"))
    };
    output.model = PathBuf::from(cli::value(
        &args,
        "--output-model",
        &output.model.to_string_lossy(),
    )?);
    output.optimizer = PathBuf::from(cli::value(
        &args,
        "--output-optimizer",
        &output.optimizer.to_string_lossy(),
    )?);
    output.state = PathBuf::from(cli::value(
        &args,
        "--output-state",
        &output.state.to_string_lossy(),
    )?);
    cli::require_output_file(&output.model, overwrite)?;
    cli::require_output_file(&output.optimizer, overwrite)?;
    cli::require_output_file(&output.state, overwrite)?;
    cli::require_output_file(&bundle_path(&output.model), overwrite)?;

    let resume_bundle = if is_resume {
        let path = bundle_path(&resume_path);
        if path.exists() {
            Some(CheckpointBundle::load(&path)?)
        } else {
            None
        }
    } else {
        None
    };
    let previous = if let Some(bundle) = &resume_bundle {
        Some(TrainingState::from_bytes(bundle.state())?)
    } else if is_resume && PathBuf::from(format!("{}.data", resume_path.display())).exists() {
        Some(load_training_state(&PathBuf::from(format!("{}.data", resume_path.display())))?)
    } else {
        if is_resume {
            println!(
                "Aviso: no existe {}.data; se reanudan pesos y el optimizador guardado, pero el muestreo empieza de cero.",
                resume_path.display()
            );
        }
        None
    };
    let corpus_argument = cli::value(&args, "--corpus", "")?;
    let train_argument = cli::value(&args, "--train-corpus", "")?;
    let validation_argument = cli::value(&args, "--validation-corpus", "")?;
    let explicit_splits = !train_argument.is_empty() || !validation_argument.is_empty();
    if explicit_splits && (!corpus_argument.is_empty() || train_argument.is_empty() || validation_argument.is_empty()) {
        return Err(Error::new(
            "Usa --train-corpus y --validation-corpus juntos, sin combinarlos con --corpus",
        ));
    }
    let (corpus_path, validation_corpus_path) = if explicit_splits {
        (train_argument, validation_argument)
    } else if !corpus_argument.is_empty() {
        (corpus_argument, String::new())
    } else if let Some(previous) = &previous {
        (previous.corpus_path.clone(), previous.validation_corpus_path.clone())
    } else {
        (String::new(), String::new())
    };
    let tokenizer_argument = cli::value(&args, "--tokenizer", "")?;

    let tokenizer_path = if !tokenizer_argument.is_empty() {
        tokenizer_argument
    } else if let Some(previous) = &previous {
        previous.tokenizer_path.clone()
    } else {
        String::new()
    };
    if corpus_path.is_empty() || tokenizer_path.is_empty() {
        return Err(Error::new(
            "Debes indicar --corpus o ambos splits oficiales, además de --tokenizer; o usar un checkpoint con metadatos",
        ));
    }
    cli::require_input_file(Path::new(&corpus_path))?;
    if !validation_corpus_path.is_empty() {
        cli::require_input_file(Path::new(&validation_corpus_path))?;
        ensure_distinct_corpora(Path::new(&corpus_path), Path::new(&validation_corpus_path))?;
    }
    cli::require_input_file(Path::new(&tokenizer_path))?;

    let optimizer_config = AdamWConfig {
        learning_rate: cli::float_value(&args, "--lr", 0.0003)?,
        beta1: cli::float_value(&args, "--beta1", 0.9)?,
        beta2: cli::float_value(&args, "--beta2", 0.999)?,
        epsilon: cli::float_value(&args, "--epsilon", 1.0e-8)?,
        weight_decay: cli::float_value(&args, "--weight-decay", 0.01)?,
    };

    let tokenizer = mini_gpt::BpeTokenizer::load(Path::new(&tokenizer_path))?;
    let architecture = cli::value(&args, "--architecture", "gqa-swiglu")?;
    if !matches!(architecture.as_str(), "legacy" | "gqa-swiglu") {
        return Err(Error::new("--architecture debe ser legacy o gqa-swiglu"));
    }
    if is_resume && (cli::has(&args, "--architecture") || cli::has(&args, "--num-kv-heads")) {
        return Err(Error::new("La arquitectura y num-kv-heads al reanudar proceden del checkpoint; no se pueden sobrescribir"));
    }
    let mut model = if is_resume {
        match &resume_bundle {
            Some(bundle) => GPT::from_bytes(bundle.model())?,
            None => GPT::load(&resume_path)?,
        }
    } else {
        let vocab = tokenizer.vocab_size();
        let embedding = cli::size_value(&args, "--embedding-dim", 256, 1)?;
        let heads = cli::size_value(&args, "--num-heads", 4, 1)?;
        let layers = cli::size_value(&args, "--num-layers", 4, 1)?;
        let mlp = cli::size_value(&args, "--mlp-hidden-dim", 1024, 1)?;
        let max_seq = cli::size_value(&args, "--max-seq-len", 128, 1)?;
        match architecture.as_str() {
            "legacy" => {
                if cli::has(&args, "--num-kv-heads") {
                    return Err(Error::new("--num-kv-heads solo se usa con --architecture gqa-swiglu"));
                }
                GPT::new(vocab, embedding, heads, layers, mlp, max_seq, seed, 1.0e-5)?
            }
            "gqa-swiglu" => {
                let kv_heads = cli::size_value(&args, "--num-kv-heads", default_gqa_kv_heads(heads), 1)?;
                GPT::new_gqa_swiglu(vocab, embedding, heads, kv_heads, layers, mlp, max_seq, seed, 1.0e-5)?
            }
            _ => unreachable!(),
        }
    };
    apply_looped_topology_args(&mut model, &args)?;
    validate_device_architecture(device, &model)?;
    if tokenizer.vocab_size() != model.vocab_size() {
        return Err(Error::new("El vocabulario no es compatible con el modelo"));
    }
    if context_length > model.max_seq_len() || model.max_seq_len() > 256 {
        return Err(Error::new(
            "El contexto excede max_seq_len del modelo o el máximo 256",
        ));
    }

    let optimizer_type = cli::value(&args, "--optimizer-type", "adamw")?;
    if is_resume && (cli::has(&args, "--muon-lr") || cli::has(&args, "--muon-momentum") || cli::has(&args, "--muon-ns-steps")) {
        return Err(Error::new("Los hiperparámetros Muon se fijan al crear el checkpoint; inicia una nueva sesión para cambiarlos"));
    }
    if !matches!(optimizer_type.as_str(), "adamw" | "muon-adamw") { return Err(Error::new("--optimizer-type debe ser adamw o muon-adamw")); }
    if optimizer_type == "adamw" && (cli::has(&args, "--muon-lr") || cli::has(&args, "--muon-momentum") || cli::has(&args, "--muon-ns-steps")) {
        return Err(Error::new("Los parámetros --muon-* requieren --optimizer-type muon-adamw"));
    }
    let mut optimizer = if is_resume {
        if let Some(bundle) = &resume_bundle {
            let restored = TrainOptimizer::from_bytes(bundle.optimizer(), &model)?;
            let stored_type = match &restored { TrainOptimizer::AdamW(_) => "adamw", TrainOptimizer::Muon(_) => "muon-adamw" };
            if cli::has(&args, "--optimizer-type") && stored_type != optimizer_type { return Err(Error::new("--optimizer-type no coincide con el optimizador guardado en el bundle")); }
            restored
        } else {
            let optimizer_path = cli::value(
                &args,
                "--optimizer",
                &derived_paths(&resume_path)
                    .optimizer
                    .to_string_lossy(),
            )?;
            cli::require_input_file(Path::new(&optimizer_path))?;
            if optimizer_type != "adamw" { return Err(Error::new("MuonAdamW requiere un bundle transaccional; no puede reanudarse desde un espejo AdamW")); }
            TrainOptimizer::AdamW(AdamW::load(Path::new(&optimizer_path), &model)?)
        }
    } else if optimizer_type == "muon-adamw" {
        TrainOptimizer::Muon(MuonAdamW::new(&model, MuonAdamWConfig {
            adamw: optimizer_config,
            muon_learning_rate: cli::float_value(&args, "--muon-lr", 0.02)?,
            momentum: cli::float_value(&args, "--muon-momentum", 0.95)?,
            ns_steps: cli::size_value(&args, "--muon-ns-steps", 5, 1)?,
            ..MuonAdamWConfig::default()
        })?)
    } else { TrainOptimizer::AdamW(AdamW::new(&model, optimizer_config)?) };
    // Al reanudar, el checkpoint aporta el learning rate guardado. Un --lr
    // explícito debe poder cambiarlo para reproducir schedules por tramos.
    if is_resume && cli::has(&args, "--lr") {
        optimizer.set_learning_rate(optimizer_config.learning_rate)?;
    }

    let cache_dir = cli::value(&args, "--cache-dir", "")?;
    let block_size = cli::size_value(&args, "--block-size", DEFAULT_BLOCK_SIZE, 1)?;
    let jsonl_text_pointer = cli::value(&args, "--jsonl-text-field", "")?;
    let uses_jsonl = is_jsonl_source(Path::new(&corpus_path))
        || is_jsonl_source(Path::new(&validation_corpus_path));
    if uses_jsonl && jsonl_text_pointer.is_empty() {
        return Err(Error::new(
            "Las fuentes JSONL requieren --jsonl-text-field con un JSON Pointer, por ejemplo /text o /message/content",
        ));
    }
    if !uses_jsonl && !jsonl_text_pointer.is_empty() {
        return Err(Error::new(
            "--jsonl-text-field solo se puede usar con fuentes .jsonl o .json",
        ));
    }
    let jsonl_text_pointer = if jsonl_text_pointer.is_empty() {
        DEFAULT_TEXT_POINTER
    } else {
        jsonl_text_pointer.as_str()
    };
    let mut loader = if !cache_dir.is_empty() {
        if validation_corpus_path.is_empty() {
            return Err(Error::new(
                "--cache-dir requiere --train-corpus y --validation-corpus; --corpus legacy se divide en memoria",
            ));
        }
        SequenceLoader::Streaming(StreamingDataLoader::open_or_build_with_jsonl_selector(
            Path::new(&cache_dir),
            Path::new(&corpus_path),
            Path::new(&validation_corpus_path),
            Path::new(&tokenizer_path),
            &tokenizer,
            context_length,
            batch_size,
            block_size,
            seed,
            jsonl_text_pointer,
        )?)
    } else {
        if is_jsonl_source(Path::new(&corpus_path))
            || is_jsonl_source(Path::new(&validation_corpus_path))
        {
            return Err(Error::new(
                "Las fuentes JSONL requieren --cache-dir: se codifican una vez a caché y se leen por bloques",
            ));
        }
        let training_corpus = read_utf8_file(Path::new(&corpus_path))?;
        let (training_text, validation_text) = if validation_corpus_path.is_empty() {
            let (deduplicated, removed_duplicates) = deduplicate_corpus_lines(&training_corpus);
            println!(
                "Deduplicación del corpus: líneas duplicadas eliminadas={removed_duplicates}"
            );
            let split = split_corpus_utf8(&deduplicated, 0.1)?;
            (split.training, split.validation)
        } else {
            (
                training_corpus,
                read_utf8_file(Path::new(&validation_corpus_path))?,
            )
        };
        let (validation_text, leakage) =
            remove_validation_leakage(&training_text, &validation_text)?;
        println!(
            "Datos: train={} registros ({} únicos), validation={} registros ({} únicos), duplicados eliminados de validation={}",
            leakage.training_records,
            leakage.training_unique_records,
            leakage.validation_records,
            leakage.validation_unique_records,
            leakage.removed_validation_records
        );
        SequenceLoader::Memory(TextDataLoader::new(
            &tokenizer,
            &training_text,
            &validation_text,
            context_length,
            batch_size,
            seed,
            true,
        )?)
    };
    if loader.training_sample_count() == 0 {
        return Err(Error::new(
            "El split train no contiene suficientes tokens para entrenar",
        ));
    }
    if loader.validation_sample_count() == 0 {
        return Err(Error::new(
            "El split validation no contiene suficientes tokens para evaluar",
        ));
    }

    let current_memory_fingerprint = if matches!(&loader, SequenceLoader::Memory(_)) {
        Some(MemoryFingerprint::from_files(
            Path::new(&corpus_path),
            Path::new(&validation_corpus_path),
            Path::new(&tokenizer_path),
        )?)
    } else {
        None
    };
    let same_dataset = previous.as_ref().is_some_and(|previous| {
        let same_paths = normalized_path(&previous.corpus_path) == normalized_path(&corpus_path)
            && (previous.validation_corpus_path.is_empty() && validation_corpus_path.is_empty()
                || !previous.validation_corpus_path.is_empty()
                    && !validation_corpus_path.is_empty()
                    && normalized_path(&previous.validation_corpus_path)
                        == normalized_path(&validation_corpus_path))
            && normalized_path(&previous.tokenizer_path) == normalized_path(&tokenizer_path);
        same_paths
            && match (&previous.loaders, &loader) {
                (LoaderState::Memory(_), SequenceLoader::Memory(_)) => {
                    previous.memory_fingerprint.is_some()
                        && previous.memory_fingerprint == current_memory_fingerprint
                }
                (LoaderState::Streaming { .. }, SequenceLoader::Streaming(_)) => true,
                _ => false,
            }
    });
    // En memoria se exige identidad SHA-256 de train, validation y tokenizer.
    // Los estados v1-v3 no tienen fingerprint: se leen, pero no restauran cursores.
    // Streaming valida su propia CacheIdentity antes de restaurar.
    let restore_result = if same_dataset {
        match &previous {
            Some(previous) => loader
                .restore_state(&previous.loaders)
                .map_err(|error| error.to_string()),
            None => Err("no hay estado de datos previo".to_string()),
        }
    } else {
        if previous.is_some() {
            println!(
                "Las rutas o fingerprints del dataset/tokenizador no coinciden (o el estado legacy carece de fingerprints): se conservan pesos y el optimizador, pero se reinicia el muestreo."
            );
        }
        Err("corpus o vocabulario cambiado".to_string())
    };
    if same_dataset && previous.is_some() {
        if let Err(error) = &restore_result {
            println!("El estado de datos no es compatible ({error}); se inicia un nuevo muestreo.");
        }
    }
    // restore_state puede haber restaurado train antes de detectar un estado
    // inválido en validation. Si falla la restauración, reinicia ambos splits
    // para no mezclar un cursor parcial con contadores de progreso nuevos.
    if same_dataset && previous.is_some() && restore_result.is_err() {
        loader.reset_epoch();
        loader.reset_validation();
    }

    let (mut epoch, mut processed_tokens) = progress_after_restore(
        previous.as_ref().map(|value| (value.epoch, value.processed_tokens)),
        restore_result,
    );
    let mut session_tokens = 0usize;
    let mut completed = 0usize;
    let mut last_loss = 0.0f32;
    let mut training_config = optimizer.config();
    let mut monitor = if monitor_enabled {
        Some(TrainingMonitor::new(
            monitor_config,
            training_config.learning_rate,
        )?)
    } else {
        None
    };
    let mut trainer = build_trainer(device, model, optimizer)?;
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    if let Some(snapshot) = trainer.cuda_memory_snapshot()? {
        println!(
            "VRAM inicial: libre {:.1}/{:.1} MiB; buffers contexto activos {:.1} MiB; pool {:.1} MiB; pico activo {:.1} MiB",
            snapshot.free_bytes as f64 / (1024.0 * 1024.0),
            snapshot.total_bytes as f64 / (1024.0 * 1024.0),
            snapshot.active_bytes as f64 / (1024.0 * 1024.0),
            snapshot.pooled_bytes as f64 / (1024.0 * 1024.0),
            snapshot.peak_active_bytes as f64 / (1024.0 * 1024.0),
        );
    }
    let initial_parameter = trainer.output_weight()?;
    let start_time = Instant::now();

    println!(
        "Dispositivo: {}\nModo: {}\nVocabulario: {}\nParámetros: {}\nPasos adicionales: {}\nBatch: {}; acumulación: {}; contexto: {}\nLearning rate: {}\nPaso inicial del optimizador: {}",
        device.label(),
        if is_resume { "reanudación" } else { "desde cero" },
        tokenizer.vocab_size(),
        trainer.parameter_count(),
        additional_steps,
        batch_size,
        grad_accum,
        context_length,
        training_config.learning_rate,
        trainer.step_count()
    );
    if monitor.is_some() {
        println!(
            "Monitor activo: pico > EMA + {:.1}σ, grad_norm > {:.2}, entropía mínima {:.1}% de ln(V)",
            monitor_config.loss_sigma_threshold,
            monitor_config.gradient_norm_limit,
            monitor_config.min_entropy_ratio * 100.0
        );
    }
    let ui_enabled = !cli::has(&args, "--no-ui") && std::io::stdout().is_terminal();
    let mut metrics = TrainMetrics {
        device: device.label().to_string(),
        step: trainer.step_count(),
        total_steps: trainer.step_count() + additional_steps,
        learning_rate: training_config.learning_rate,
        ..TrainMetrics::default()
    };
    if eval_every != 0 {
        let initial_validation = trainer.evaluate(&mut loader, validation_samples)?;
        let initial_perplexity = perplexity(initial_validation as f32)?;
        println!("Validation Loss inicial: {initial_validation:.6}");
        println!("Perplexity inicial: {initial_perplexity:.6}");
        metrics.validation_loss = Some(initial_validation);
        metrics.validation_perplexity = Some(initial_perplexity);
        metrics.best_validation_loss = Some(initial_validation);
    }
    let mut ui = LiveUi::new(ui_enabled)?;
    let log = |ui: &mut LiveUi, message: String| {
        if ui.is_active() {
            ui.set_status(message.trim().to_string());
        } else {
            println!("{message}");
        }
    };

    let mut stop_reason: Option<String> = None;
    while completed < additional_steps && stop_reason.is_none() {
        if ui.cancellation_requested() {
            stop_reason = Some("cancelado por el usuario".to_string());
            break;
        }
        let step_start = Instant::now();
        trainer.zero_grad()?;
        let mut accumulated_loss = 0.0f64;
        let mut accumulated_tokens = 0usize;
        for _ in 0..grad_accum {
            let batch = match loader.next_batch()? {
                Some(batch) => batch,
                None => {
                    epoch += 1;
                    loader.reset_epoch();
                    loader
                        .next_batch()?
                        .ok_or_else(|| Error::new("No hay más batches de entrenamiento"))?
                }
            };
            let cycles = if max_train_cycles > 1 {
                1 + (ttc_rng.next_u64() as usize % max_train_cycles)
            } else {
                1
            };
            let loss = trainer.backward(&batch, cycles)?;
            accumulated_loss += f64::from(loss);
            accumulated_tokens += batch.real_tokens;
        }
        trainer.scale_gradients(1.0 / grad_accum as f32)?;
        let loss = (accumulated_loss / grad_accum as f64) as f32;
        let norm = match trainer.clip_gradients(clipping) {
            Ok(norm) => norm,
            Err(error) => {
                if let Some(monitor) = monitor.as_mut() {
                    match monitor.observe_step(loss, f64::INFINITY) {
                        MonitorDecision::SkipStep { reason } => {
                            log(&mut ui, format!("  Paso omitido sin actualizar pesos: {reason}"));
                            continue;
                        }
                        MonitorDecision::Abort { reason } => {
                            return Err(Error::new(format!(
                                "Entrenamiento abortado por el monitor: {reason}"
                            )));
                        }
                        _ => {}
                    }
                }
                return Err(error);
            }
        };
        if let Some(monitor) = monitor.as_mut() {
            match monitor.observe_step(loss, norm) {
                MonitorDecision::Continue => {}
                MonitorDecision::SkipStep { reason } => {
                    log(&mut ui, format!("  Paso omitido sin actualizar pesos: {reason}"));
                    continue;
                }
                MonitorDecision::Rollback {
                    reason,
                    learning_rate,
                } => {
                    log(&mut ui, format!("  ROLLBACK: {reason}. Nuevo learning rate: {learning_rate}"));
                    training_config.learning_rate = learning_rate;
                    metrics.learning_rate = learning_rate;
                    metrics.rollbacks = monitor.rollback_count();
                    let path = bundle_path(&output.model);
                    let restored_set = if path.exists() {
                        let bundle = CheckpointBundle::load(&path)?;
                        let restored = GPT::from_bytes(bundle.model())?;
                        let restored_optimizer = TrainOptimizer::from_bytes(bundle.optimizer(), &restored)?;
                        let saved = TrainingState::from_bytes(bundle.state())?;
                        Some((restored, restored_optimizer, Some(saved)))
                    } else if !trainer.is_muon() && output.model.exists() && output.optimizer.exists() {
                        let restored = GPT::load(&output.model)?;
                        let restored_optimizer = TrainOptimizer::AdamW(AdamW::load(&output.optimizer, &restored)?);
                        let saved = load_training_state(&output.state).ok();
                        Some((restored, restored_optimizer, saved))
                    } else {
                        None
                    };
                    if let Some((restored, mut restored_optimizer, saved)) = restored_set {
                        restored_optimizer.set_learning_rate(learning_rate)?;
                        // Suelta el estado CUDA anterior antes de construir el nuevo. Si se
                        // asigna directamente, el trainer viejo se libera después de reservar
                        // el nuevo y ambos conjuntos de pesos, gradientes y momentos AdamW
                        // coexisten en VRAM durante la restauración.
                        drop(trainer);
                        trainer = build_trainer(device, restored, restored_optimizer)?;
                        log(&mut ui, format!("  Restaurado checkpoint seguro: {}", path.display()));
                        match saved {
                            Some(saved)
                                if same_dataset
                                    && (matches!(&loader, SequenceLoader::Streaming(_))
                                        || (saved.memory_fingerprint.is_some()
                                            && saved.memory_fingerprint
                                                == current_memory_fingerprint)) =>
                            {
                                match loader.restore_state(&saved.loaders) {
                                    Ok(()) => {
                                        processed_tokens = saved.processed_tokens;
                                        epoch = saved.epoch;
                                        log(&mut ui, format!(
                                            "  Estado de datos restaurado: {} tokens procesados.",
                                            saved.processed_tokens
                                        ));
                                    }
                                    Err(error) => {
                                        // El checkpoint de pesos/optimizador sigue siendo válido aunque
                                        // la caché haya cambiado. Reinicia ambos splits para no
                                        // conservar un cursor parcialmente restaurado.
                                        loader.reset_epoch();
                                        loader.reset_validation();
                                        processed_tokens = 0;
                                        epoch = 1;
                                        log(&mut ui, format!(
                                            "  Aviso: checkpoint de modelo/optimizador recuperado, pero el estado de datos no es compatible ({error}); se reinicia el muestreo."
                                        ));
                                    }
                                }
                            }
                            Some(_) => {
                                loader.reset_epoch();
                                loader.reset_validation();
                                processed_tokens = 0;
                                epoch = 1;
                                log(&mut ui, "  Aviso: dataset/tokenizador distinto; se recuperan pesos y el optimizador, pero se reinicia el muestreo.".to_string());
                            }
                            None => log(&mut ui, "  Aviso: checkpoint sin estado de datos; el muestreo continúa desde el paso actual.".to_string()),
                        }
                    } else {
                        log(&mut ui, "  Sin checkpoint seguro en disco; se descarta el paso.".to_string());
                    }
                    continue;
                }
                MonitorDecision::EarlyStop { reason } => {
                    stop_reason = Some(reason);
                    break;
                }
                MonitorDecision::Abort { reason } => {
                    return Err(Error::new(format!(
                        "Entrenamiento abortado por el monitor: {reason}"
                    )));
                }
            }
        }
        trainer.step(training_config)?;
        completed += 1;
        processed_tokens += accumulated_tokens;
        session_tokens += accumulated_tokens;
        last_loss = loss;
        let step_seconds = step_start.elapsed().as_secs_f64();
        let elapsed = start_time.elapsed().as_secs_f64();

        let step_tokens_per_second = accumulated_tokens as f64 / step_seconds.max(1.0e-9);
        if completed % log_every == 0 || completed == additional_steps {
            let train_perplexity = perplexity(loss)?;
            if ui.is_active() {
                metrics.step = trainer.step_count();
                metrics.loss = loss;
                metrics.train_perplexity = train_perplexity;
                metrics.loss_ema = monitor.as_ref().and_then(|value| value.loss_ema());
                metrics.gradient_norm = norm;
                metrics.learning_rate = training_config.learning_rate;
                metrics.tokens_per_second = session_tokens as f64 / elapsed.max(1.0e-9);
                metrics.elapsed_seconds = elapsed;
                metrics.rollbacks = monitor.as_ref().map_or(0, |value| value.rollback_count());
                metrics.history.push((loss.max(0.0) * 1000.0) as u64);
                if metrics.history.len() > 240 {
                    metrics.history.remove(0);
                }
                ui.draw(&metrics, false);
            } else {
                println!(
                    "Paso {} (+{}): loss={:.6} perplexity={:.6} tokens/s={:.2} tiempo_paso={:.4}s total={:.2}s",
                    trainer.step_count(),
                    completed,
                    loss,
                    train_perplexity,
                    step_tokens_per_second,
                    step_seconds,
                    elapsed
                );
            }
        }
        if eval_every != 0 && completed % eval_every == 0 {
            let validation = trainer.evaluate(&mut loader, validation_samples)?;
            let validation_perplexity = perplexity(validation as f32)?;
            metrics.validation_loss = Some(validation);
            metrics.validation_perplexity = Some(validation_perplexity);
            metrics.best_validation_loss = Some(
                metrics.best_validation_loss.map_or(validation, |best| best.min(validation)),
            );
            log(&mut ui, format!("  Validation Loss: {validation:.6} perplexity={validation_perplexity:.6}"));
            if let Some(monitor) = monitor.as_mut() {
                match monitor.observe_validation(perplexity(loss)?, validation_perplexity) {
                    MonitorDecision::EarlyStop { reason } => {
                        log(&mut ui, format!("  EARLY STOP: {reason}"));
                        stop_reason = Some(reason);
                    }
                    MonitorDecision::Abort { reason } => {
                        return Err(Error::new(format!(
                            "Entrenamiento abortado por el monitor: {reason}"
                        )));
                    }
                    _ => {}
                }
                if stop_reason.is_none() {
                    loader.reset_validation();
                    if let Some(batch) = loader.next_validation_batch()? {
                        let entropy = trainer.softmax_entropy(&batch)?;
                        metrics.entropy = Some(entropy);
                        log(&mut ui, format!("  Entropía softmax final: {entropy:.4} nats"));
                        if let MonitorDecision::EarlyStop { reason } =
                            monitor.observe_entropy(entropy, tokenizer.vocab_size())
                        {
                            log(&mut ui, format!("  EARLY STOP: {reason}"));
                            stop_reason = Some(reason);
                        }
                    }
                }
            }
            if ui.is_active() {
                ui.draw(&metrics, true);
            }
        }
        if save_every != 0 && completed % save_every == 0 {
            write_checkpoint(
                &mut trainer,
                &output,
                &TrainingState {
                    corpus_path: normalized_path(&corpus_path),
                    validation_corpus_path: if validation_corpus_path.is_empty() { String::new() } else { normalized_path(&validation_corpus_path) },
                    tokenizer_path: normalized_path(&tokenizer_path),
                    epoch,
                    processed_tokens,
                    memory_fingerprint: current_memory_fingerprint.clone(),
                    loaders: loader.state(),
                },
            )?;
            log(&mut ui, format!(
                "  Checkpoint guardado en {} (bundle {})",
                output.model.display(),
                bundle_path(&output.model).display()
            ));
        }
    }

    if ui.is_active() {
        metrics.step = trainer.step_count();
        metrics.elapsed_seconds = start_time.elapsed().as_secs_f64();
        ui.draw(&metrics, true);
    }
    drop(ui);
    if let Some(reason) = &stop_reason {
        println!("Parada anticipada: {reason}");
    }
    write_checkpoint(
        &mut trainer,
        &output,
        &TrainingState {
            corpus_path: normalized_path(&corpus_path),
            validation_corpus_path: if validation_corpus_path.is_empty() { String::new() } else { normalized_path(&validation_corpus_path) },
            tokenizer_path: normalized_path(&tokenizer_path),
            epoch,
            processed_tokens,
            memory_fingerprint: current_memory_fingerprint.clone(),
            loaders: loader.state(),
        },
    )?;
    if initial_parameter == trainer.output_weight()? && completed != 0 {
        return Err(Error::new(
            "Los parámetros no cambiaron durante el entrenamiento",
        ));
    }
    if eval_every != 0 {
        let validation = trainer.evaluate(&mut loader, validation_samples)?;
        println!("Validation Loss final: {validation:.6}");
        println!("Perplexity final: {:.6}", perplexity(validation as f32)?);
    }
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    if let Some(snapshot) = trainer.cuda_memory_snapshot()? {
        println!(
            "VRAM final: libre {:.1}/{:.1} MiB; buffers contexto activos {:.1} MiB; pool {:.1} MiB; pico activo {:.1} MiB",
            snapshot.free_bytes as f64 / (1024.0 * 1024.0),
            snapshot.total_bytes as f64 / (1024.0 * 1024.0),
            snapshot.active_bytes as f64 / (1024.0 * 1024.0),
            snapshot.pooled_bytes as f64 / (1024.0 * 1024.0),
            snapshot.peak_active_bytes as f64 / (1024.0 * 1024.0),
        );
    }
    let elapsed = start_time.elapsed().as_secs_f64();
    println!("Última training loss: {last_loss:.6}");
    println!("Pasos adicionales completados: {completed}");
    println!("Paso total del optimizador: {}", trainer.step_count());
    if let Some(monitor) = &monitor {
        println!("Rollbacks del monitor: {}", monitor.rollback_count());
    }
    println!("Tiempo total: {elapsed:.2}s");
    println!(
        "Tokens/s medio: {:.2}",
        session_tokens as f64 / elapsed.max(1.0e-9)
    );
    println!("Checkpoint final: {}", output.model.display());
    println!("Bundle transaccional: {}", bundle_path(&output.model).display());
    println!("Estado del optimizador: {}", output.optimizer.display());
    println!("Datos: {}", output.state.display());
    if let Some(reason) = stop_reason {
        return Err(Error::new(format!("Entrenamiento detenido: {reason}")));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{apply_looped_topology_args, normalize_resume_path, progress_after_restore, validate_device_architecture, TrainOptimizer};
    use std::path::{Path, PathBuf};

    #[test]
    fn optimizer_payload_detects_adamw_and_muon_for_resume() {
        let model = super::GPT::new(16, 8, 2, 4, 16, 8, 7, 1.0e-5).unwrap();
        let adam = super::AdamW::new(&model, super::AdamWConfig::default()).unwrap();
        let adam_bytes = adam.to_bytes().unwrap();
        assert!(matches!(TrainOptimizer::from_bytes(&adam_bytes, &model).unwrap(), TrainOptimizer::AdamW(_)));

        let muon = super::MuonAdamW::new(&model, super::MuonAdamWConfig::default()).unwrap();
        let muon_bytes = muon.to_bytes().unwrap();
        assert!(matches!(TrainOptimizer::from_bytes(&muon_bytes, &model).unwrap(), TrainOptimizer::Muon(_)));
    }

    #[test]
    fn optimizer_payload_rejects_unknown_type() {
        let model = super::GPT::new(16, 8, 2, 4, 16, 8, 7, 1.0e-5).unwrap();
        assert!(TrainOptimizer::from_bytes(b"NOTANOPT", &model).is_err());
    }

    #[test]
    fn resume_accepts_bundle_path_and_normalizes_to_model_path() {
        assert_eq!(
            normalize_resume_path(Path::new("/tmp/model.bin.ckpt")),
            PathBuf::from("/tmp/model.bin")
        );
    }

    #[test]
    fn resume_model_path_without_bundle_suffix_is_unchanged() {
        assert_eq!(
            normalize_resume_path(Path::new("/tmp/model.bin")),
            PathBuf::from("/tmp/model.bin")
        );
    }

    #[test]
    fn new_gqa_models_default_to_a_valid_reduced_kv_head_count() {
        assert_eq!(super::default_gqa_kv_heads(1), 1);
        assert_eq!(super::default_gqa_kv_heads(2), 1);
        assert_eq!(super::default_gqa_kv_heads(3), 1);
        assert_eq!(super::default_gqa_kv_heads(4), 2);
        assert_eq!(super::default_gqa_kv_heads(6), 3);
        assert_eq!(super::default_gqa_kv_heads(8), 4);
    }

    #[test]
    fn cuda_accepts_gqa_swiglu_models() {
        let legacy = super::GPT::new(16, 8, 2, 1, 16, 8, 1, 1.0e-5).unwrap();
        assert!(validate_device_architecture(super::Device::Cuda, &legacy).is_ok());

        let advanced = super::GPT::new_gqa_swiglu(16, 8, 2, 1, 1, 12, 8, 1, 1.0e-5).unwrap();
        assert!(validate_device_architecture(super::Device::Cpu, &advanced).is_ok());
        assert!(validate_device_architecture(super::Device::Cuda, &advanced).is_ok());
    }

    #[test]
    fn topology_cli_requires_all_three_segments() {
        let mut model = super::GPT::new(16, 8, 2, 4, 16, 8, 1, 1.0e-5).unwrap();
        let args = vec![
            "gpt_train".to_string(),
            "--prelude-layers".to_string(),
            "1".to_string(),
        ];
        assert!(apply_looped_topology_args(&mut model, &args).is_err());
    }

    #[test]
    fn topology_cli_sets_explicit_partition_and_legacy_is_default() {
        use mini_gpt::LoopedTopology;

        let mut model = super::GPT::new(16, 8, 2, 4, 16, 8, 1, 1.0e-5).unwrap();
        apply_looped_topology_args(&mut model, &["gpt_train".to_string()]).unwrap();
        assert_eq!(model.looped_topology(), LoopedTopology::legacy(4).unwrap());

        let args = vec![
            "gpt_train".to_string(),
            "--prelude-layers".to_string(),
            "1".to_string(),
            "--core-layers".to_string(),
            "2".to_string(),
            "--coda-layers".to_string(),
            "1".to_string(),
        ];
        apply_looped_topology_args(&mut model, &args).unwrap();
        let configured = LoopedTopology::new(1, 2, 1, 4).unwrap();
        assert_eq!(model.looped_topology(), configured);

        // Al reanudar sin flags de topología se conserva la configuración del checkpoint.
        apply_looped_topology_args(&mut model, &["gpt_train".to_string()]).unwrap();
        assert_eq!(model.looped_topology(), configured);
    }

    #[test]
    fn accepted_restore_keeps_previous_progress() {
        assert_eq!(progress_after_restore(Some((4, 12_345)), Ok(())), (4, 12_345));
    }

    #[test]
    fn rejected_restore_resets_progress_even_with_previous_state() {
        // Una caché distinta con las mismas rutas de corpus y tokenizador debe
        // empezar en época 1 y 0 tokens, no heredar el progreso anterior.
        assert_eq!(
            progress_after_restore(Some((4, 12_345)), Err("cache cambiada".into())),
            (1, 0)
        );
    }

    #[test]
    fn restore_without_previous_state_starts_from_zero() {
        assert_eq!(progress_after_restore(None, Ok(())), (1, 0));
        assert_eq!(progress_after_restore(None, Err("sin estado".into())), (1, 0));
    }
}
