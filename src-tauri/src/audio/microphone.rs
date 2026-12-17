use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;

use super::resample::{downmix, AudioChunk};

/// Microphone capture using cpal.
/// Captures from the default input device as mono f32 at the device rate.
pub struct MicCapture {
    is_capturing: Arc<AtomicBool>,
    /// We store the stream here to keep it alive.
    /// cpal::Stream is !Send, so can't move to another thread.
    /// Using Box<dyn StreamTrait> to erase the concrete type.
    _stream: Option<cpal::Stream>,
}

// SAFETY: MicCapture is only accessed through Mutex in AudioState,
// so concurrent access is properly synchronized. The cpal::Stream
// is created and dropped on the same thread (main thread via Tauri command).
unsafe impl Send for MicCapture {}

impl MicCapture {
    pub fn new() -> Self {
        Self {
            is_capturing: Arc::new(AtomicBool::new(false)),
            _stream: None,
        }
    }

    /// Start capturing from the microphone.
    /// Returns a receiver that yields mono chunks at the device rate.
    pub fn start(&mut self) -> Result<mpsc::Receiver<AudioChunk>, String> {
        if self.is_capturing.load(Ordering::SeqCst) {
            return Err("Already capturing".to_string());
        }

        let host = cpal::default_host();

        // List available input devices for debugging
        let input_devices: Vec<String> = host
            .input_devices()
            .map(|devs| devs.filter_map(|d| d.name().ok()).collect())
            .unwrap_or_default();
        println!("[Mic] Available input devices: {:?}", input_devices);

        if input_devices.is_empty() {
            return Err(
                "No microphone found. Connect an external microphone or headset.".to_string(),
            );
        }

        let device = host
            .default_input_device()
            .ok_or("No default microphone found. Connect an external microphone or headset.")?;

        println!("[Mic] Device: {:?}", device.name().unwrap_or_default());

        // Try default config first, fallback to supported configs
        let default_config = device
            .default_input_config()
            .or_else(|e| {
                println!(
                    "[Mic] default_input_config failed: {}, trying supported configs",
                    e
                );
                // Fallback: find a supported config
                let mut configs = device
                    .supported_input_configs()
                    .map_err(|e2| format!("No supported input configs: {}", e2))?;
                // Prefer F32, then I16
                configs
                    .find(|c| c.sample_format() == cpal::SampleFormat::F32)
                    .or_else(|| {
                        device
                            .supported_input_configs()
                            .ok()
                            .and_then(|mut c| c.next())
                    })
                    .map(|c| {
                        // Pick sample rate: prefer 48kHz, else max
                        let rate =
                            if c.min_sample_rate().0 <= 48000 && c.max_sample_rate().0 >= 48000 {
                                cpal::SampleRate(48000)
                            } else {
                                c.max_sample_rate()
                            };
                        c.with_sample_rate(rate)
                    })
                    .ok_or_else(|| format!("No suitable input config found (original: {})", e))
            })
            .map_err(|e| format!("Failed to get default input config: {}", e))?;

        println!(
            "[Mic] Config: rate={}, channels={}, format={:?}",
            default_config.sample_rate().0,
            default_config.channels(),
            default_config.sample_format()
        );

        let source_sample_rate = default_config.sample_rate().0;
        let source_channels = default_config.channels() as usize;

        let (sender, receiver) = mpsc::channel::<AudioChunk>();
        self.is_capturing.store(true, Ordering::SeqCst);
        let is_capturing = self.is_capturing.clone();

        // Build the input config targeting our desired format
        let stream_config = cpal::StreamConfig {
            channels: default_config.channels(),
            sample_rate: default_config.sample_rate(),
            buffer_size: cpal::BufferSize::Default,
        };

        let err_fn = |err| eprintln!("Microphone input error: {}", err);

        let stream = match default_config.sample_format() {
            cpal::SampleFormat::F32 => device.build_input_stream(
                &stream_config,
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    if !is_capturing.load(Ordering::SeqCst) {
                        return;
                    }
                    let samples = downmix(data, source_channels);
                    let _ = sender.send(AudioChunk {
                        samples,
                        sample_rate: source_sample_rate,
                    });
                },
                err_fn,
                None,
            ),
            cpal::SampleFormat::I16 => {
                let is_capturing = self.is_capturing.clone();
                device.build_input_stream(
                    &stream_config,
                    move |data: &[i16], _: &cpal::InputCallbackInfo| {
                        if !is_capturing.load(Ordering::SeqCst) {
                            return;
                        }
                        let as_f32: Vec<f32> = data.iter().map(|&s| s as f32 / 32768.0).collect();
                        let samples = downmix(&as_f32, source_channels);
                        let _ = sender.send(AudioChunk {
                            samples,
                            sample_rate: source_sample_rate,
                        });
                    },
                    err_fn,
                    None,
                )
            }
            format => {
                return Err(format!("Unsupported sample format: {:?}", format));
            }
        }
        .map_err(|e| format!("Failed to build input stream: {}", e))?;

        stream
            .play()
            .map_err(|e| format!("Failed to start mic stream: {}", e))?;

        // Store stream to keep it alive
        self._stream = Some(stream);

        Ok(receiver)
    }

    pub fn stop(&mut self) {
        self.is_capturing.store(false, Ordering::SeqCst);
        // Drop the stream to stop capturing
        self._stream = None;
    }
}

impl Default for MicCapture {
    fn default() -> Self {
        Self::new()
    }
}
