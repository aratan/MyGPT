//! Monitorización en tiempo real y parada de emergencia del entrenamiento.
//!
//! El monitor no posee pesos ni ejecuta el optimizador: recibe métricas por
//! paso y devuelve una decisión. Así el bucle caliente no asigna memoria en el
//! caso normal (solo se construyen mensajes cuando hay una anomalía) y la
//! política de rollback/parada queda separada del dispositivo (CPU o CUDA).
//!
//! Contramedidas:
//! - NaN/Inf en pérdida o norma de gradientes: se omite el paso; si persiste,
//!   se aborta el entrenamiento.
//! - Pico de pérdida (`loss > EMA + N·σ + tolerancia`): rollback al último
//!   checkpoint seguro y reducción del learning rate.
//! - Divergencia de validación (`perplejidad_val` sube mientras la de
//!   entrenamiento baja) durante K evaluaciones: early stopping.
//! - Colapso de entropía en la softmax final (entropía media por debajo de un
//!   porcentaje de `ln(vocab)`) durante K comprobaciones: early stopping.

use crate::error::{Error, Result};

#[derive(Clone, Copy, Debug)]
pub struct TrainingMonitorConfig {
    /// Factor de la EMA de pérdida (`0.9` da más peso al historial).
    pub ema_decay: f32,
    /// Pasos iniciales sin comprobación de picos (la EMA aún no es fiable).
    pub warmup_steps: usize,
    /// Sensibilidad del pico en desviaciones estándar.
    pub loss_sigma_threshold: f32,
    /// Margen absoluto añadido al umbral de pico.
    pub loss_tolerance: f32,
    /// Norma global de gradientes considerada anómala.
    pub gradient_norm_limit: f64,
    /// Subida relativa de perplejidad de validación que cuenta como empeorar.
    pub perplexity_divergence: f32,
    /// Evaluaciones consecutivas empeorando antes de early stopping.
    pub early_stopping_patience: usize,
    /// Entropía mínima como fracción de `ln(vocab_size)`.
    pub min_entropy_ratio: f32,
    /// Comprobaciones consecutivas con entropía baja antes de parar.
    pub entropy_patience: usize,
    /// Factor aplicado al learning rate tras un rollback.
    pub lr_reduction_factor: f32,
    /// Learning rate mínimo; por debajo se aborta.
    pub min_learning_rate: f32,
    /// Rollbacks permitidos antes de abortar.
    pub max_rollbacks: usize,
    /// Anomalías no finitas consecutivas antes de abortar.
    pub max_consecutive_anomalies: usize,
}

impl Default for TrainingMonitorConfig {
    fn default() -> Self {
        Self {
            ema_decay: 0.9,
            warmup_steps: 5,
            loss_sigma_threshold: 4.0,
            // Margen absoluto para no confundir la variación normal entre
            // batches pequeños con un pico anómalo.
            loss_tolerance: 1.0,
            gradient_norm_limit: 10.0,
            perplexity_divergence: 0.05,
            early_stopping_patience: 3,
            min_entropy_ratio: 0.05,
            entropy_patience: 3,
            lr_reduction_factor: 0.5,
            min_learning_rate: 1.0e-6,
            max_rollbacks: 3,
            max_consecutive_anomalies: 3,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum MonitorDecision {
    Continue,
    /// No aplicar el paso de optimización (NaN/Inf o norma desmedida).
    SkipStep {
        reason: String,
    },
    /// Restaurar el último checkpoint seguro y continuar con menos LR.
    Rollback {
        reason: String,
        learning_rate: f32,
    },
    /// Detener el entrenamiento conservando el mejor estado.
    EarlyStop {
        reason: String,
    },
    /// Detener por fallo irrecuperable.
    Abort {
        reason: String,
    },
}

#[derive(Clone, Debug)]
pub struct TrainingMonitor {
    config: TrainingMonitorConfig,
    loss_ema: Option<f32>,
    loss_variance: f32,
    ema_samples: usize,
    previous_train_perplexity: Option<f32>,
    previous_validation_perplexity: Option<f32>,
    best_validation_perplexity: Option<f32>,
    validation_increases: usize,
    entropy_streak: usize,
    anomaly_streak: usize,
    rollback_count: usize,
    steps_observed: usize,
    learning_rate: f32,
}

impl TrainingMonitor {
    pub fn new(config: TrainingMonitorConfig, learning_rate: f32) -> Result<Self> {
        validate_config(config)?;
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(Error::new(
                "El learning rate inicial del monitor debe ser finito y positivo",
            ));
        }
        Ok(Self {
            config,
            loss_ema: None,
            loss_variance: 0.0,
            ema_samples: 0,
            previous_train_perplexity: None,
            previous_validation_perplexity: None,
            best_validation_perplexity: None,
            validation_increases: 0,
            entropy_streak: 0,
            anomaly_streak: 0,
            rollback_count: 0,
            steps_observed: 0,
            learning_rate,
        })
    }

    pub fn config(&self) -> &TrainingMonitorConfig {
        &self.config
    }

    pub fn learning_rate(&self) -> f32 {
        self.learning_rate
    }

    pub fn loss_ema(&self) -> Option<f32> {
        self.loss_ema
    }

    pub fn rollback_count(&self) -> usize {
        self.rollback_count
    }

    pub fn steps_observed(&self) -> usize {
        self.steps_observed
    }

    /// Observa un paso ya calculado (pérdida media y norma global de
    /// gradientes) y decide si se puede aplicar el optimizador.
    pub fn observe_step(&mut self, loss: f32, gradient_norm: f64) -> MonitorDecision {
        if !loss.is_finite() || !gradient_norm.is_finite() {
            return self.non_finite_anomaly(loss, gradient_norm);
        }
        if gradient_norm > self.config.gradient_norm_limit {
            return self.skip_or_abort(format!(
                "norma de gradientes {gradient_norm:.4} > límite {:.4}",
                self.config.gradient_norm_limit
            ));
        }

        self.steps_observed += 1;
        let sigma_scale = (1.0 - self.config.ema_decay).sqrt();
        let spike = self.loss_ema.is_some_and(|ema| {
            self.ema_samples > self.config.warmup_steps
                && loss
                    > ema
                        + self.config.loss_sigma_threshold
                            * sigma_scale
                            * self.loss_variance.max(0.0).sqrt()
                        + self.config.loss_tolerance
        });
        if spike {
            self.anomaly_streak = 0;
            let reason = format!(
                "pico de pérdida {loss:.6} sobre EMA {:.6} + {:.1}σ",
                self.loss_ema.unwrap_or(loss),
                self.config.loss_sigma_threshold
            );
            return self.rollback(reason);
        }

        self.update_loss_statistics(loss);
        self.anomaly_streak = 0;
        MonitorDecision::Continue
    }

    /// Registra la entropía media de la softmax final en tokens válidos.
    pub fn observe_entropy(&mut self, entropy: f32, vocab_size: usize) -> MonitorDecision {
        if vocab_size < 2 || !entropy.is_finite() || entropy < 0.0 {
            return self.skip_or_abort(format!(
                "entropía inválida ({entropy}) para vocabulario {vocab_size}"
            ));
        }
        let maximum = (vocab_size as f32).ln();
        let ratio = entropy / maximum;
        if ratio < self.config.min_entropy_ratio {
            self.entropy_streak += 1;
            if self.entropy_streak >= self.config.entropy_patience {
                return MonitorDecision::EarlyStop {
                    reason: format!(
                        "colapso de entropía: {:.4} bits naturales ({:.2}% de ln(V)) durante {} comprobaciones",
                        entropy,
                        ratio * 100.0,
                        self.entropy_streak
                    ),
                };
            }
        } else {
            self.entropy_streak = 0;
        }
        MonitorDecision::Continue
    }

    /// Detecta sobreajuste: si la perplejidad de validación no supera su
    /// mejor valor durante `early_stopping_patience` evaluaciones seguidas,
    /// se detiene el entrenamiento aunque la pérdida de train siga bajando.
    pub fn observe_validation(
        &mut self,
        train_perplexity: f32,
        validation_perplexity: f32,
    ) -> MonitorDecision {
        if !train_perplexity.is_finite()
            || train_perplexity <= 0.0
            || !validation_perplexity.is_finite()
            || validation_perplexity <= 0.0
        {
            return self.skip_or_abort(format!(
                "perplejidades inválidas: train={train_perplexity} validation={validation_perplexity}"
            ));
        }
        let best = self.best_validation_perplexity;
        let improved = best.map_or(true, |best| validation_perplexity < best);
        if improved {
            self.best_validation_perplexity = Some(validation_perplexity);
            self.validation_increases = 0;
        } else {
            let reference = best.unwrap_or(validation_perplexity);
            let worsened = validation_perplexity
                > reference * (1.0 + self.config.perplexity_divergence);
            if worsened {
                self.validation_increases += 1;
            } else {
                self.validation_increases = 0;
            }
        }
        self.previous_train_perplexity = Some(train_perplexity);
        self.previous_validation_perplexity = Some(validation_perplexity);
        if self.validation_increases >= self.config.early_stopping_patience {
            let best = self.best_validation_perplexity.unwrap_or(validation_perplexity);
            return MonitorDecision::EarlyStop {
                reason: format!(
                    "sobreajuste detectado: la perplejidad de validación empeora más de {:.0}% sobre su mejor valor durante {} evaluaciones (mejor {:.4}, actual {validation_perplexity:.4}, train {train_perplexity:.4})",
                    self.config.perplexity_divergence * 100.0,
                    self.validation_increases,
                    best
                ),
            };
        }
        MonitorDecision::Continue
    }

    /// Reinicia la línea base de pérdida tras restaurar un checkpoint o
    /// descartar un paso anómalo. No toca el contador de rollbacks.
    pub fn reset_baseline(&mut self) {
        self.loss_ema = None;
        self.loss_variance = 0.0;
        self.ema_samples = 0;
        self.anomaly_streak = 0;
    }

    fn update_loss_statistics(&mut self, loss: f32) {
        match self.loss_ema {
            None => {
                self.loss_ema = Some(loss);
                self.loss_variance = 0.0;
                self.ema_samples = 1;
            }
            Some(previous) => {
                let decay = self.config.ema_decay;
                let difference = loss - previous;
                self.loss_ema = Some(previous + (1.0 - decay) * difference);
                self.loss_variance =
                    decay * self.loss_variance + (1.0 - decay) * difference * difference;
                self.ema_samples += 1;
            }
        }
    }

    fn non_finite_anomaly(&mut self, loss: f32, gradient_norm: f64) -> MonitorDecision {
        self.skip_or_abort(format!(
            "valores no finitos (loss={loss}, grad_norm={gradient_norm})"
        ))
    }

    fn skip_or_abort(&mut self, reason: String) -> MonitorDecision {
        self.anomaly_streak += 1;
        if self.anomaly_streak >= self.config.max_consecutive_anomalies {
            return MonitorDecision::Abort {
                reason: format!(
                    "{reason}; alcanzadas {} anomalías consecutivas",
                    self.anomaly_streak
                ),
            };
        }
        MonitorDecision::SkipStep { reason }
    }

    fn rollback(&mut self, reason: String) -> MonitorDecision {
        if self.rollback_count >= self.config.max_rollbacks {
            return MonitorDecision::Abort {
                reason: format!(
                    "{reason}; superado el máximo de {} rollbacks",
                    self.config.max_rollbacks
                ),
            };
        }
        let reduced = self.learning_rate * self.config.lr_reduction_factor;
        if reduced < self.config.min_learning_rate {
            return MonitorDecision::Abort {
                reason: format!(
                    "{reason}; learning rate {reduced} por debajo del mínimo {}",
                    self.config.min_learning_rate
                ),
            };
        }
        self.learning_rate = reduced;
        self.rollback_count += 1;
        // La EMA conserva la referencia sana: el paso anómalo no la contamina
        // y, si el checkpoint restaurado sigue divergiendo, se detectará de
        // nuevo en lugar de aceptar la nueva escala como normal.
        self.anomaly_streak = 0;
        MonitorDecision::Rollback {
            reason,
            learning_rate: reduced,
        }
    }
}

fn validate_config(config: TrainingMonitorConfig) -> Result<()> {
    if !config.ema_decay.is_finite() || !(0.0..1.0).contains(&config.ema_decay) {
        return Err(Error::new("monitor.ema_decay debe estar en (0, 1)"));
    }
    if !config.loss_sigma_threshold.is_finite() || config.loss_sigma_threshold <= 0.0 {
        return Err(Error::new(
            "monitor.loss_sigma_threshold debe ser finito y positivo",
        ));
    }
    if !config.loss_tolerance.is_finite() || config.loss_tolerance < 0.0 {
        return Err(Error::new("monitor.loss_tolerance no puede ser negativo"));
    }
    if !config.gradient_norm_limit.is_finite() || config.gradient_norm_limit <= 0.0 {
        return Err(Error::new(
            "monitor.gradient_norm_limit debe ser finito y positivo",
        ));
    }
    if !config.perplexity_divergence.is_finite() || config.perplexity_divergence < 0.0 {
        return Err(Error::new(
            "monitor.perplexity_divergence no puede ser negativo",
        ));
    }
    if config.early_stopping_patience == 0 || config.entropy_patience == 0 {
        return Err(Error::new(
            "las paciencias del monitor deben ser mayores que cero",
        ));
    }
    if !config.min_entropy_ratio.is_finite()
        || config.min_entropy_ratio <= 0.0
        || config.min_entropy_ratio > 1.0
    {
        return Err(Error::new("monitor.min_entropy_ratio debe estar en (0, 1]"));
    }
    if !config.lr_reduction_factor.is_finite() || !(0.0..1.0).contains(&config.lr_reduction_factor)
    {
        return Err(Error::new(
            "monitor.lr_reduction_factor debe estar en (0, 1)",
        ));
    }
    if !config.min_learning_rate.is_finite() || config.min_learning_rate <= 0.0 {
        return Err(Error::new(
            "monitor.min_learning_rate debe ser finito y positivo",
        ));
    }
    if config.max_rollbacks == 0 || config.max_consecutive_anomalies == 0 {
        return Err(Error::new(
            "los límites de rollback y anomalías deben ser mayores que cero",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{MonitorDecision, TrainingMonitor, TrainingMonitorConfig};

    fn monitor() -> TrainingMonitor {
        TrainingMonitor::new(
            TrainingMonitorConfig {
                warmup_steps: 2,
                loss_sigma_threshold: 3.0,
                ..TrainingMonitorConfig::default()
            },
            0.001,
        )
        .unwrap()
    }

    #[test]
    fn finite_losses_continue() {
        let mut monitor = monitor();
        for loss in [4.0f32, 3.9, 3.8, 3.7, 3.6] {
            assert_eq!(monitor.observe_step(loss, 1.0), MonitorDecision::Continue);
        }
        assert!(monitor.loss_ema().unwrap() < 4.0);
    }

    #[test]
    fn nan_skips_then_aborts() {
        let mut monitor = monitor();
        assert!(matches!(
            monitor.observe_step(f32::NAN, 1.0),
            MonitorDecision::SkipStep { .. }
        ));
        assert!(matches!(
            monitor.observe_step(1.0, f64::INFINITY),
            MonitorDecision::SkipStep { .. }
        ));
        assert!(matches!(
            monitor.observe_step(1.0, f64::NAN),
            MonitorDecision::Abort { .. }
        ));
    }

    #[test]
    fn loss_spike_halves_learning_rate_and_caps_rollbacks() {
        let mut monitor = monitor();
        for _ in 0..6 {
            assert_eq!(monitor.observe_step(1.0, 1.0), MonitorDecision::Continue);
        }
        let decision = monitor.observe_step(50.0, 1.0);
        match decision {
            MonitorDecision::Rollback { learning_rate, .. } => {
                assert!((learning_rate - 0.0005).abs() < 1.0e-9);
            }
            other => panic!("se esperaba rollback: {other:?}"),
        }
        assert_eq!(monitor.rollback_count(), 1);
        for _ in 0..2 {
            for _ in 0..4 {
                let _ = monitor.observe_step(1.0, 1.0);
            }
            assert!(matches!(
                monitor.observe_step(50.0, 1.0),
                MonitorDecision::Rollback { .. }
            ));
        }
        for _ in 0..4 {
            let _ = monitor.observe_step(1.0, 1.0);
        }
        assert!(matches!(
            monitor.observe_step(50.0, 1.0),
            MonitorDecision::Abort { .. }
        ));
    }

    #[test]
    fn gradient_limit_skips_step() {
        let mut monitor = monitor();
        assert!(matches!(
            monitor.observe_step(1.0, 11.0),
            MonitorDecision::SkipStep { .. }
        ));
    }

    #[test]
    fn entropy_collapse_triggers_early_stop() {
        let mut monitor = monitor();
        let vocab = 1000;
        assert_eq!(
            monitor.observe_entropy(6.0, vocab),
            MonitorDecision::Continue
        );
        assert_eq!(
            monitor.observe_entropy(0.01, vocab),
            MonitorDecision::Continue
        );
        assert_eq!(
            monitor.observe_entropy(0.01, vocab),
            MonitorDecision::Continue
        );
        assert!(matches!(
            monitor.observe_entropy(0.01, vocab),
            MonitorDecision::EarlyStop { .. }
        ));
    }

    #[test]
    fn validation_divergence_triggers_early_stop() {
        let mut monitor = monitor();
        assert_eq!(
            monitor.observe_validation(10.0, 12.0),
            MonitorDecision::Continue
        );
        assert_eq!(
            monitor.observe_validation(9.0, 13.0),
            MonitorDecision::Continue
        );
        assert_eq!(
            monitor.observe_validation(8.0, 14.0),
            MonitorDecision::Continue
        );
        assert!(matches!(
            monitor.observe_validation(7.0, 15.0),
            MonitorDecision::EarlyStop { .. }
        ));
    }

    #[test]
    fn improving_validation_resets_patience() {
        let mut monitor = monitor();
        let _ = monitor.observe_validation(10.0, 12.0);
        let _ = monitor.observe_validation(9.0, 13.0);
        assert_eq!(
            monitor.observe_validation(8.0, 11.0),
            MonitorDecision::Continue
        );
        assert_eq!(
            monitor.observe_validation(7.0, 12.0),
            MonitorDecision::Continue
        );
    }
}
