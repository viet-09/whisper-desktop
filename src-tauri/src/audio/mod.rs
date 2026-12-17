pub mod microphone;
pub mod mixer;
pub mod pipeline;
pub mod resample;
pub mod vad;

#[cfg(target_os = "macos")]
pub mod system_audio;

#[cfg(target_os = "windows")]
pub mod wasapi;

// Re-export SystemAudioCapture from the correct platform module
#[cfg(target_os = "macos")]
pub use system_audio::SystemAudioCapture;

#[cfg(target_os = "windows")]
pub use wasapi::SystemAudioCapture;

/// The speech models' input rate: everything is converted to 16 kHz mono.
pub const TARGET_SAMPLE_RATE: u32 = 16000;
