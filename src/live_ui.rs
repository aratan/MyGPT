//! Panel de métricas de entrenamiento en tiempo real con ratatui.
//!
//! Solo se activa cuando la salida es una terminal interactiva. Si la salida
//! está redirigida, el binario conserva el registro de texto plano.

use crate::error::{Error, Result};
use ratatui::backend::CrosstermBackend;
use ratatui::crossterm::cursor::{Hide, Show};
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use ratatui::crossterm::execute;
use ratatui::crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Gauge, Paragraph, Sparkline, Wrap};
use ratatui::{Frame, Terminal};
use std::io::{self, Stdout};
use std::time::{Duration, Instant};

/// Métricas mostradas por el panel y por el registro de texto.
#[derive(Clone, Debug, Default)]
pub struct TrainMetrics {
    pub device: String,
    pub step: usize,
    pub total_steps: usize,
    pub loss: f32,
    pub loss_ema: Option<f32>,
    pub train_perplexity: f32,
    pub gradient_norm: f64,
    pub learning_rate: f32,
    pub validation_loss: Option<f64>,
    pub validation_perplexity: Option<f32>,
    pub best_validation_loss: Option<f64>,
    pub entropy: Option<f32>,
    pub tokens_per_second: f64,
    pub elapsed_seconds: f64,
    pub rollbacks: usize,
    pub history: Vec<u64>,
}

pub struct LiveUi {
    terminal: Option<Terminal<CrosstermBackend<Stdout>>>,
    last_draw: Instant,
    status: String,
    cancel_requested: bool,
}

impl LiveUi {
    pub fn new(enabled: bool) -> Result<Self> {
        if !enabled {
            return Ok(Self {
                terminal: None,
                last_draw: Instant::now(),
                status: String::new(),
                cancel_requested: false,
            });
        }
        enable_raw_mode().map_err(|error| {
            Error::new(format!("No se pudo activar el modo terminal: {error}"))
        })?;
        let mut stdout = io::stdout();
        if let Err(error) = execute!(stdout, EnterAlternateScreen, Hide) {
            let _ = disable_raw_mode();
            return Err(Error::new(format!(
                "No se pudo preparar el panel de métricas: {error}"
            )));
        }
        let backend = CrosstermBackend::new(stdout);
        let terminal = match Terminal::new(backend) {
            Ok(terminal) => terminal,
            Err(error) => {
                let _ = execute!(io::stdout(), LeaveAlternateScreen, Show);
                let _ = disable_raw_mode();
                return Err(Error::new(format!(
                    "No se pudo inicializar ratatui: {error}"
                )));
            }
        };
        Ok(Self {
            terminal: Some(terminal),
            last_draw: Instant::now() - Duration::from_secs(1),
            status: "Entrenando".to_string(),
            cancel_requested: false,
        })
    }

    pub fn is_active(&self) -> bool {
        self.terminal.is_some()
    }

    pub fn set_status(&mut self, status: impl Into<String>) {
        self.status = status.into();
    }

    pub fn cancellation_requested(&self) -> bool {
        self.cancel_requested
    }

    /// Dibuja el panel como máximo cada 80 ms, salvo que `force` sea true.
    pub fn draw(&mut self, metrics: &TrainMetrics, force: bool) {
        if self.terminal.is_some() {
            while event::poll(Duration::ZERO).unwrap_or(false) {
                if let Ok(Event::Key(key)) = event::read() {
                    if key.kind == KeyEventKind::Press
                        && key.code == KeyCode::Char('c')
                        && key.modifiers.contains(KeyModifiers::CONTROL)
                    {
                        self.cancel_requested = true;
                        self.status = "Cancelando…".to_string();
                    }
                }
            }
        }
        if !force && self.last_draw.elapsed() < Duration::from_millis(80) {
            return;
        }
        let status = self.status.clone();
        let Some(terminal) = self.terminal.as_mut() else {
            return;
        };
        if terminal
            .draw(|frame| render(frame, metrics, &status))
            .is_ok()
        {
            self.last_draw = Instant::now();
        }
    }
}

impl Drop for LiveUi {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        if self.terminal.take().is_some() {
            let _ = execute!(io::stdout(), LeaveAlternateScreen, Show);
        }
    }
}

fn format_optional(value: Option<f64>, digits: usize) -> String {
    match value {
        Some(value) => format!("{value:.digits$}"),
        None => "-".to_string(),
    }
}

fn render(frame: &mut Frame, metrics: &TrainMetrics, status: &str) {
    let area = frame.area();
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Length(9),
            Constraint::Length(5),
            Constraint::Min(4),
            Constraint::Length(3),
        ])
        .split(area);

    let ratio = if metrics.total_steps == 0 {
        0.0
    } else {
        (metrics.step as f64 / metrics.total_steps as f64).clamp(0.0, 1.0)
    };
    let progress = Gauge::default()
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title(format!(
                    " MyGPT · {} · paso {} / {} ",
                    metrics.device, metrics.step, metrics.total_steps
                )),
        )
        .gauge_style(Style::default().fg(Color::Cyan).bg(Color::Black))
        .ratio(ratio)
        .label(format!("{:.1}%", ratio * 100.0));
    frame.render_widget(progress, chunks[0]);

    let label = Style::default().fg(Color::DarkGray);
    let value = Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD);
    let good = Style::default().fg(Color::Green).add_modifier(Modifier::BOLD);
    let stats = Paragraph::new(vec![
        Line::from(vec![
            Span::styled("Loss train : ", label),
            Span::styled(format!("{:.6}", metrics.loss), value),
            Span::styled("   EMA: ", label),
            Span::raw(format_optional(metrics.loss_ema.map(f64::from), 6)),
            Span::styled("   Perplejidad: ", label),
            Span::raw(format!("{:.4}", metrics.train_perplexity)),
        ]),
        Line::from(vec![
            Span::styled("Loss valid : ", label),
            Span::styled(
                format_optional(metrics.validation_loss, 6),
                value,
            ),
            Span::styled("   Mejor valid: ", label),
            Span::styled(format_optional(metrics.best_validation_loss, 6), good),
            Span::styled("   PPL valid: ", label),
            Span::raw(format_optional(metrics.validation_perplexity.map(f64::from), 4)),
        ]),
        Line::from(vec![
            Span::styled("Grad norm  : ", label),
            Span::raw(format!("{:.4}", metrics.gradient_norm)),
            Span::styled("   LR: ", label),
            Span::raw(format!("{:.8}", metrics.learning_rate)),
            Span::styled("   Entropía: ", label),
            Span::raw(format_optional(metrics.entropy.map(f64::from), 4)),
        ]),
        Line::from(vec![
            Span::styled("Velocidad  : ", label),
            Span::raw(format!("{:.1} tok/s", metrics.tokens_per_second)),
            Span::styled("   Tiempo: ", label),
            Span::raw(format!("{:.1} s", metrics.elapsed_seconds)),
            Span::styled("   Rollbacks: ", label),
            Span::raw(metrics.rollbacks.to_string()),
        ]),
        Line::from(vec![
            Span::styled("Estado     : ", label),
            Span::styled(status.to_string(), Style::default().fg(Color::Magenta)),
        ]),
    ])
    .block(Block::default().borders(Borders::ALL).title(" Métricas "))
    .wrap(Wrap { trim: true });
    frame.render_widget(stats, chunks[1]);

    let history = Sparkline::default()
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title(" Historial de loss (últimos pasos) "),
        )
        .data(metrics.history.clone())
        .style(Style::default().fg(Color::Green));
    frame.render_widget(history, chunks[2]);

    let help = Paragraph::new(Line::from(vec![
        Span::styled("Monitor activo: ", label),
        Span::raw("corta por sobreajuste, colapso de entropía, gradientes anómalos o valores no finitos."),
    ]))
    .block(Block::default().borders(Borders::ALL).title(" Monitor "))
    .wrap(Wrap { trim: true });
    frame.render_widget(help, chunks[3]);

    let footer = Paragraph::new(Line::from(vec![
        Span::styled("Quedan ", label),
        Span::raw(metrics.total_steps.saturating_sub(metrics.step).to_string()),
        Span::styled(" pasos · Ctrl+C para cancelar", label),
    ]))
    .block(Block::default().borders(Borders::ALL));
    frame.render_widget(footer, chunks[4]);
}
