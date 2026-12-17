use std::path::PathBuf;

/// Directory holding `models/`.
///
/// Checks next to the executable first (installed layout), then up through
/// `src-tauri/target/<profile>[/deps]/` in development, then the working
/// directory, then the project this binary was built from.
pub fn app_root() -> PathBuf {
    let is_root = |dir: &std::path::Path| dir.join("models").is_dir();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.ancestors().skip(1).take(5).find(|d| is_root(d)) {
            return dir.to_path_buf();
        }
    }
    let cwd = std::env::current_dir().unwrap_or_default();
    if is_root(&cwd) {
        return cwd;
    }
    let project = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    if is_root(&project) {
        return project;
    }
    cwd
}

pub fn models_dir() -> PathBuf {
    app_root().join("models")
}

/// `models/<name>` if that file exists.
pub fn model_file(name: &str) -> Option<PathBuf> {
    let path = models_dir().join(name);
    path.is_file().then_some(path)
}

/// Per-user app data dir (%APPDATA%/com.whisper.desktop), created on demand.
pub fn data_dir() -> PathBuf {
    let dir = dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("com.whisper.desktop");
    let _ = std::fs::create_dir_all(&dir);
    dir
}
