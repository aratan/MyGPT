use mini_gpt::cli;
use mini_gpt::data::{
    ensure_distinct_corpora, read_utf8_file, sample_corpus_utf8, sample_utf8_reader,
    split_corpus_utf8, utf8_codepoint_count,
};
use mini_gpt::import::jsonl::{JsonlTextReader, JsonlTextSelector, DEFAULT_TEXT_POINTER};
use mini_gpt::streaming::is_jsonl_source;
use mini_gpt::BpeTokenizer;
use std::borrow::Cow;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

fn print_help() {
    println!(
        r#"tokenizer_train - Entrena Byte-Level BPE

Uso:
  tokenizer_train --train-corpus <train> --validation-corpus <validation> [opciones]
  Compatibilidad legacy: tokenizer_train --corpus <archivo> [opciones]

Datos:
  --train-corpus <ruta>        Split oficial train (junto a validation)
  --validation-corpus <ruta>   Split oficial validation
  --corpus <ruta>              Corpus único legacy con split interno
  --validation-ratio <x>       Fracción interna legacy reservada (defecto: 0.1; 0 desactiva)
  --vocab-size <N>             Vocabulario máximo (defecto: 2048)
  --max-train-bytes <N>        Muestra determinista de train para BPE (0 = corpus completo)
  --output <ruta>              Vocabulario de salida (defecto: tokenizer.bpe)
  --progress-every <N>         Mostrar progreso cada N merges (defecto: 25)
  --overwrite                  Autoriza sobrescribir la salida
  --help                       Muestra esta ayuda

Con splits explícitos, BPE aprende merges solo de train; validation se usa únicamente para comprobar encode/decode y métricas."#
    );
}
fn nonempty_lines(text: &str) -> usize {
    text.lines().filter(|line| !line.is_empty()).count()
}

fn open_jsonl_reader(
    path: &Path,
    split: &str,
    pointer: &str,
) -> std::io::Result<JsonlTextReader<BufReader<File>>> {
    let file = File::open(path)?;
    JsonlTextReader::new(BufReader::new(file), split, pointer)
}

fn read_source_text(path: &Path, split: &str, pointer: &str) -> mini_gpt::Result<String> {
    if is_jsonl_source(path) {
        let mut reader = open_jsonl_reader(path, split, pointer)
            .map_err(|error| mini_gpt::Error::new(format!("{}: {error}", path.display())))?;
        let mut text = String::new();
        reader
            .read_to_string(&mut text)
            .map_err(|error| mini_gpt::Error::new(format!("{}: {error}", path.display())))?;
        Ok(text)
    } else {
        read_utf8_file(path)
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("Error: {error}");
        std::process::exit(1);
    }
}

fn run() -> mini_gpt::Result<()> {
    let args = cli::collect_arguments();
    if cli::has(&args, "--help") {
        print_help();
        return Ok(());
    }
    cli::validate(
        &args,
        &["--help", "--overwrite"],
        &[
            "--corpus",
            "--train-corpus",
            "--validation-corpus",
            "--vocab-size",
            "--max-train-bytes",
            "--output",
            "--validation-ratio",
            "--progress-every",
            "--jsonl-text-field",
        ],
    )?;

    let corpus_argument = cli::value(&args, "--corpus", "")?;
    let train_argument = cli::value(&args, "--train-corpus", "")?;
    let validation_argument = cli::value(&args, "--validation-corpus", "")?;
    let explicit_splits = !train_argument.is_empty() || !validation_argument.is_empty();
    if explicit_splits && (!corpus_argument.is_empty() || train_argument.is_empty() || validation_argument.is_empty()) {
        return Err(mini_gpt::Error::new(
            "Usa --train-corpus y --validation-corpus juntos, sin combinarlos con --corpus",
        ));
    }
    if !explicit_splits && corpus_argument.is_empty() {
        return Err(mini_gpt::Error::new(
            "Debes indicar --corpus o ambos --train-corpus y --validation-corpus",
        ));
    }
    let train_path = if explicit_splits { train_argument } else { corpus_argument };
    let validation_path = validation_argument;
    let output_path = cli::value(&args, "--output", "tokenizer.bpe")?;
    let vocab_size = cli::size_value(&args, "--vocab-size", 2048, 260)?;
    let max_train_bytes = cli::size_value(&args, "--max-train-bytes", 0, 0)?;
    let jsonl_text_pointer = cli::value(&args, "--jsonl-text-field", "")?;
    let uses_jsonl = is_jsonl_source(Path::new(&train_path))
        || (explicit_splits && is_jsonl_source(Path::new(&validation_path)));
    if uses_jsonl && jsonl_text_pointer.is_empty() {
        return Err(mini_gpt::Error::new(
            "Las fuentes JSONL requieren --jsonl-text-field con un JSON Pointer, por ejemplo /text o /message/content",
        ));
    }
    if !uses_jsonl && !jsonl_text_pointer.is_empty() {
        return Err(mini_gpt::Error::new(
            "--jsonl-text-field solo se puede usar con fuentes .jsonl o .json",
        ));
    }
    let jsonl_text_pointer = if jsonl_text_pointer.is_empty() {
        DEFAULT_TEXT_POINTER
    } else {
        jsonl_text_pointer.as_str()
    };
    if uses_jsonl {
        JsonlTextSelector::new(jsonl_text_pointer)
            .map_err(|error| mini_gpt::Error::new(format!("Selector JSONL inválido: {error}")))?;
    }
    if max_train_bytes != 0 && max_train_bytes < 64 * 1024 {
        return Err(mini_gpt::Error::new(
            "--max-train-bytes debe ser 0 o al menos 65536 bytes",
        ));
    }
    if max_train_bytes != 0 && !explicit_splits {
        return Err(mini_gpt::Error::new(
            "--max-train-bytes requiere --train-corpus y --validation-corpus",
        ));
    }
    let validation_ratio = cli::float_value(&args, "--validation-ratio", 0.1)?;
    let progress_every = cli::size_value(&args, "--progress-every", 25, 1)?;
    let overwrite = cli::has(&args, "--overwrite");
    if validation_ratio < 0.0 || validation_ratio >= 1.0 {
        return Err(mini_gpt::Error::new(
            "--validation-ratio debe estar entre 0 y 1, sin incluir 1",
        ));
    }
    cli::require_input_file(Path::new(&train_path))?;
    if explicit_splits {
        cli::require_input_file(Path::new(&validation_path))?;
        ensure_distinct_corpora(Path::new(&train_path), Path::new(&validation_path))?;
    }
    cli::require_output_file(Path::new(&output_path), overwrite)?;

    let train_file_bytes = std::fs::metadata(Path::new(&train_path))
        .map_err(|error| mini_gpt::Error::new(format!("Cannot inspect corpus: {error}")))?
        .len();
    let train_source = Path::new(&train_path);
    let sample = if max_train_bytes != 0 && is_jsonl_source(train_source) {
        Some(sample_utf8_reader(
            || open_jsonl_reader(train_source, "train", jsonl_text_pointer),
            train_file_bytes,
            max_train_bytes,
            &train_path,
        )?)
    } else if max_train_bytes != 0 && train_file_bytes > max_train_bytes as u64 {
        Some(sample_corpus_utf8(train_source, max_train_bytes)?)
    } else {
        None
    };
    let mut training_text: Cow<'_, str> = match &sample {
        Some(sample) => Cow::Borrowed(&sample.text),
        None => Cow::Owned(read_source_text(train_source, "train", jsonl_text_pointer)?),
    };
    let validation_text = if explicit_splits {
        read_source_text(
            Path::new(&validation_path),
            "validation",
            jsonl_text_pointer,
        )?
    } else if validation_ratio == 0.0 {
        String::new()
    } else {
        let split = split_corpus_utf8(&training_text, f64::from(validation_ratio))?;
        training_text = Cow::Owned(split.training);
        split.validation
    };
    if training_text.is_empty() {
        return Err(mini_gpt::Error::new("El split train está vacío"));
    }
    if explicit_splits && validation_text.is_empty() {
        return Err(mini_gpt::Error::new("El split validation está vacío"));
    }
    let total_bytes = train_file_bytes as usize + validation_text.len();
    println!("Corpus de entrenamiento: {train_path}");
    if explicit_splits {
        println!("Corpus de validación: {validation_path}");
    } else {
        println!("Validación: split interno legacy ({validation_ratio:.3})");
    }
    println!("Bytes entrenamiento: {train_file_bytes} (total del archivo)");
    println!("Bytes muestra BPE: {}", training_text.len());
    println!("Bytes validación: {}", validation_text.len());
    if let Some(sample) = &sample {
        println!(
            "Muestra determinista: {} bloques de {} bytes, paso {}; sha256={}",
            sample.chunks,
            sample.chunk_bytes,
            sample.stride_bytes,
            mini_gpt::sha256::hex(&sample.sha256)
        );
        println!("Aviso: el vocabulario se aprende de la muestra, no del train completo");
    }
    println!("Puntos de código entrenamiento: {}", utf8_codepoint_count(&training_text));
    println!("Puntos de código validación: {}", utf8_codepoint_count(&validation_text));
    println!("Iniciando BPE con máximo {vocab_size} tokens...");

    let mut tokenizer = BpeTokenizer::new(vocab_size)?;
    tokenizer.train(training_text.as_bytes(), |learned, target| {
        if learned % progress_every == 0 || learned == target {
            let percent = if target == 0 {
                100.0
            } else {
                100.0 * learned as f64 / target as f64
            };
            println!("  merges={learned}/{target} ({percent:.2}%)");
        }
    });

    if tokenizer.decode(&tokenizer.encode(training_text.as_bytes()))? != training_text.as_bytes()
        || tokenizer.decode(&tokenizer.encode(validation_text.as_bytes()))?
            != validation_text.as_bytes()
    {
        return Err(mini_gpt::Error::new(
            "La comprobación encode/decode ha fallado",
        ));
    }
    tokenizer.save(Path::new(&output_path))?;

    let train_tokens = if sample.is_some() && is_jsonl_source(train_source) {
        let mut reader = open_jsonl_reader(train_source, "train", jsonl_text_pointer)
            .map_err(|error| mini_gpt::Error::new(format!("{}: {error}", train_path)))?;
        tokenizer.encode_reader(&mut reader, &mut std::io::sink())? as usize
    } else if sample.is_some() {
        let mut file = File::open(train_source)
            .map_err(|error| mini_gpt::Error::new(format!("Cannot open corpus: {error}")))?;
        tokenizer.encode_reader(&mut file, &mut std::io::sink())? as usize
    } else {
        tokenizer.encode(training_text.as_bytes()).len()
    };
    let validation_tokens = tokenizer.encode(validation_text.as_bytes()).len();
    let total_tokens = train_tokens + validation_tokens;
    let lines = (nonempty_lines(&training_text) + nonempty_lines(&validation_text)).max(1);
    println!("Entrenamiento BPE completado");
    println!("Vocabulario aprendido: {}", tokenizer.vocab_size());
    println!("Merges aprendidos: {}", tokenizer.merges().len());
    println!("Tokens entrenamiento: {train_tokens}");
    println!("Tokens validación: {validation_tokens}");
    println!("Tokens totales: {total_tokens}");
    println!(
        "Media aproximada por línea: {:.4}",
        total_tokens as f64 / lines as f64
    );
    println!(
        "Bytes por token: {:.4}",
        total_bytes as f64 / total_tokens as f64
    );
    println!("encode/decode: correcto");
    println!("Vocabulario guardado en: {output_path}");
    Ok(())
}
