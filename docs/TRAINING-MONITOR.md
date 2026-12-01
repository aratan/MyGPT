# Monitor de entrenamiento y parada de emergencia

`mini_gpt::monitor::TrainingMonitor` es un motor de decisiones sin estado de
pesos. Recibe métricas por paso y devuelve qué hacer; no ejecuta el optimizador
ni escribe checkpoints. Así funciona igual con `GPT` (CPU) y `CudaGPT` (GPU) y
no añade asignaciones en el camino normal del bucle.

## API

```rust
pub struct TrainingMonitorConfig {
    pub ema_decay: f32,                    // 0.9
    pub warmup_steps: usize,               // 5
    pub loss_sigma_threshold: f32,         // 4.0
    pub loss_tolerance: f32,               // 0.0
    pub gradient_norm_limit: f64,          // 10.0 (pre-recorte)
    pub perplexity_divergence: f32,        // 0.05 (5 %)
    pub early_stopping_patience: usize,    // 3
    pub min_entropy_ratio: f32,            // 0.05 de ln(vocab)
    pub entropy_patience: usize,           // 3
    pub lr_reduction_factor: f32,          // 0.5
    pub min_learning_rate: f32,            // 1e-6
    pub max_rollbacks: usize,              // 3
    pub max_consecutive_anomalies: usize,  // 3
}

pub enum MonitorDecision {
    Continue,
    SkipStep { reason: String },
    Rollback { reason: String, learning_rate: f32 },
    EarlyStop { reason: String },
    Abort { reason: String },
}

impl TrainingMonitor {
    pub fn new(config: TrainingMonitorConfig, learning_rate: f32) -> Result<Self>;
    pub fn observe_step(&mut self, loss: f32, gradient_norm: f64) -> MonitorDecision;
    pub fn observe_entropy(&mut self, entropy: f32, vocab_size: usize) -> MonitorDecision;
    pub fn observe_validation(
        &mut self,
        train_perplexity: f32,
        validation_perplexity: f32,
    ) -> MonitorDecision;
    pub fn reset_baseline(&mut self);
    pub fn learning_rate(&self) -> f32;
    pub fn loss_ema(&self) -> Option<f32>;
    pub fn rollback_count(&self) -> usize;
}
```

`observe_step` usa una EMA de la pérdida y su varianza también EMA:
`σ ≈ sqrt((1-α)·var)`. Un pico es `loss > EMA + N·σ + tolerancia` tras
`warmup_steps`. La comprobación de NaN/Inf y la norma de gradientes se hace
antes, de modo que un paso con valores no finitos nunca llega al optimizador.

## Contramedidas

| Detección | Decisión | Efecto en `gpt_train` |
|---|---|---|
| Pérdida o norma no finitas | `SkipStep` (3 seguidas → `Abort`) | No se aplica el paso; se descarta el gradiente |
| Norma > `gradient_norm_limit` | `SkipStep` | Igual que arriba, aunque el recorte sea válido |
| Pico de pérdida | `Rollback` | Restaura el último checkpoint de disco y reduce el LR a la mitad |
| Rollbacks > `max_rollbacks` o LR < mínimo | `Abort` | Termina con error explícito |
| Perplejidad de validación sube K veces mientras la de train baja | `EarlyStop` | Guarda el checkpoint final y termina con código 0 |
| Entropía media < ratio·ln(vocab) durante K comprobaciones | `EarlyStop` | Igual que arriba |

La EMA **no se reinicia** tras un rollback: el paso anómalo no la contamina y,
si el checkpoint restaurado sigue divergiendo, se vuelve a detectar.

## Integración en el bucle

Este es el patrón que usa `src/bin/gpt_train.rs` (simplificado):

```rust
let mut monitor = TrainingMonitor::new(config, learning_rate)?;

loop {
    trainer.zero_grad()?;
    let loss = trainer.backward(&batch)?;
    trainer.scale_gradients(1.0 / grad_accum as f32)?;
    let norm = trainer.clip_gradients(max_norm)?;

    match monitor.observe_step(loss, norm) {
        MonitorDecision::Continue => {}
        MonitorDecision::SkipStep { reason } => {
            eprintln!("paso omitido: {reason}");
            continue; // no se toca el optimizador
        }
        MonitorDecision::Rollback { reason, learning_rate } => {
            eprintln!("rollback: {reason}");
            trainer = restore_last_checkpoint(learning_rate)?;
            continue;
        }
        MonitorDecision::EarlyStop { reason } => {
            eprintln!("early stop: {reason}");
            break;
        }
        MonitorDecision::Abort { reason } => {
            return Err(Error::new(format!("entrenamiento abortado: {reason}")));
        }
    }

    trainer.step(training_config)?;

    if step % eval_every == 0 {
        let validation = trainer.evaluate(&mut loader, samples)?;
        if let MonitorDecision::EarlyStop { reason } =
            monitor.observe_validation(perplexity(loss)?, perplexity(validation)?)
        {
            eprintln!("early stop: {reason}");
            break;
        }
        if let Some(batch) = loader.next_validation_batch() {
            let entropy = trainer.softmax_entropy(&batch)?;
            if let MonitorDecision::EarlyStop { reason } =
                monitor.observe_entropy(entropy, vocab_size)
            {
                eprintln!("early stop: {reason}");
                break;
            }
        }
    }
}
```

`Trainer` es el enum local de `gpt_train` que unifica CPU y CUDA; en CUDA,
`softmax_entropy` ejecuta el forward y el kernel `softmax_entropy_rows_f32` en
VRAM y solo descarga un vector de `batch·seq` entropías. La entropía no se
calcula en cada paso para no añadir un forward extra al camino caliente.

## Límites actuales

- El rollback necesita un checkpoint en disco (`--save-every > 0`). Con
  `--save-every 0` el paso se descarta y el LR no se reduce.
- El monitor no conserva un snapshot en memoria de pesos y momentos; el
  checkpoint es la fuente de verdad.
- La detección de entropía y la divergencia de validación dependen de
  `--eval-every`; con `0` no se ejecutan.
- La reducción del LR se aplica al optimizador en memoria y se persiste en el
  siguiente checkpoint; un cambio de LR no reescala los momentos AdamW.
