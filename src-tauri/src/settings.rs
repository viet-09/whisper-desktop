use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;

use crate::paths;

/// App settings — persisted to JSON
#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(default)]
pub struct Settings {
    /// Speech recognition: "local" (Kanaria, offline) | "gemini" (Live API).
    pub stt_engine: String,
    /// Gemini API key for translation and Gemini STT (Google AI Studio)
    pub gemini_api_key: String,
    /// Audio source: "system" | "microphone" | "both"
    pub audio_source: String,
    /// Overlay opacity: 0.0 - 1.0
    pub overlay_opacity: f64,
    /// Font size in px
    pub font_size: u32,
    /// Max transcript lines to display
    pub max_lines: u32,
    /// Names and terms (often katakana) to bias recognition toward.
    pub vocabulary: String,
    /// Label who is speaking.
    pub diarization: bool,
    /// "low" | "medium" | "high" — how readily a voice counts as a new speaker.
    pub speaker_sensitivity: String,
    /// Number of people who speak, when known (0 = estimate). Caps the labels.
    pub speaker_count: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            stt_engine: "local".to_string(),
            gemini_api_key: String::new(),
            audio_source: "system".to_string(),
            overlay_opacity: 0.85,
            font_size: 16,
            max_lines: 6,
            vocabulary: String::new(),
            diarization: true,
            speaker_sensitivity: "medium".to_string(),
            speaker_count: 0,
        }
    }
}

fn settings_path() -> PathBuf {
    paths::data_dir().join("settings.json")
}

impl Settings {
    /// Load settings from disk, or return defaults
    pub fn load() -> Self {
        fs::read_to_string(settings_path())
            .ok()
            .and_then(|content| serde_json::from_str(&content).ok())
            .unwrap_or_default()
    }

    /// Save settings to disk
    pub fn save(&self) -> Result<(), String> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Failed to serialize: {}", e))?;
        fs::write(settings_path(), json).map_err(|e| format!("Failed to write settings: {}", e))
    }
}

/// Thread-safe settings state managed by Tauri
pub struct SettingsState(pub Mutex<Settings>);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_file_without_new_fields_gets_defaults() {
        let s: Settings =
            serde_json::from_str(r#"{"whisper_model":"ggml-base.bin","font_size":20}"#).unwrap();
        assert_eq!(
            s.stt_engine, "local",
            "a Whisper-era file must move to the local engine"
        );
        assert_eq!(s.font_size, 20);
        assert!(s.diarization);
        assert_eq!(s.speaker_sensitivity, "medium");
        assert_eq!(s.speaker_count, 0, "unknown count must mean estimate");
        assert_eq!(s.vocabulary, "");
    }
}
