use mini_gpt::data::ensure_distinct_corpora;
use std::fs;
use std::path::PathBuf;

fn temp_file(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "mygpt_split_guard_{}_{}_{}.txt",
        std::process::id(),
        name,
        std::thread::current().name().unwrap_or("test")
    ))
}

#[test]
fn rejects_the_same_file_for_train_and_validation() {
    let path = temp_file("same");
    fs::write(&path, "dataset").unwrap();

    let result = ensure_distinct_corpora(&path, &path);

    assert!(result.is_err());
    let _ = fs::remove_file(path);
}

#[test]
fn accepts_distinct_train_and_validation_files() {
    let train = temp_file("train");
    let validation = temp_file("validation");
    fs::write(&train, "train").unwrap();
    fs::write(&validation, "validation").unwrap();

    let result = ensure_distinct_corpora(&train, &validation);

    assert!(result.is_ok());
    let _ = fs::remove_file(train);
    let _ = fs::remove_file(validation);
}

#[cfg(unix)]
#[test]
fn rejects_symbolic_link_to_training_file() {
    use std::os::unix::fs::symlink;

    let train = temp_file("symlink_train");
    let validation_link = temp_file("symlink_validation");
    fs::write(&train, "dataset").unwrap();
    symlink(&train, &validation_link).unwrap();

    let result = ensure_distinct_corpora(&train, &validation_link);

    assert!(result.is_err());
    let _ = fs::remove_file(validation_link);
    let _ = fs::remove_file(train);
}

#[cfg(unix)]
#[test]
fn rejects_hard_link_to_training_file() {
    let train = temp_file("hardlink_train");
    let validation_link = temp_file("hardlink_validation");
    fs::write(&train, "dataset").unwrap();
    fs::hard_link(&train, &validation_link).unwrap();

    let result = ensure_distinct_corpora(&train, &validation_link);

    assert!(result.is_err());
    let _ = fs::remove_file(validation_link);
    let _ = fs::remove_file(train);
}
