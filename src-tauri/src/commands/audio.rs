use crate::audio::microphone::MicCapture;
use crate::audio::pipeline::FramePipeline;
use crate::audio::resample::AudioChunk;
use crate::audio::vad::{SpeechDetector, SILERO_MODEL};
use crate::audio::SystemAudioCapture;
use crate::paths;
use serde::Serialize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;
use tauri::{ipc::Channel, State};

/// State for tracking active audio captures
pub struct AudioState {
    pub system_audio: Mutex<SystemAudioCapture>,
    pub microphone: Mutex<MicCapture>,
    pub active_receiver: Mutex<Option<AudioForwarder>>,
}

/// Forwards processed frames to a Tauri IPC channel until stopped.
pub struct AudioForwarder {
    stop_flag: Arc<AtomicBool>,
}

impl AudioForwarder {
    fn stop(&self) {
        self.stop_flag.store(true, Ordering::SeqCst);
    }
}

#[derive(Serialize, Clone)]
pub struct PermissionStatus {
    pub screen_recording: String,
    pub microphone: String,
}

/// Re-send each source's chunks on one channel, tagged with its index.
fn relay(rx: mpsc::Receiver<AudioChunk>, tag: usize, tx: mpsc::Sender<(usize, AudioChunk)>) {
    std::thread::spawn(move || {
        while let Ok(chunk) = rx.recv() {
            if tx.send((tag, chunk)).is_err() {
                break;
            }
        }
    });
}

/// Start audio capture and stream 50ms VAD-tagged frames to the frontend.
/// Frame layout: see `audio::pipeline::encode_frame`.
#[tauri::command]
pub fn start_capture(
    source: String,
    channel: Channel<Vec<u8>>,
    state: State<'_, AudioState>,
) -> Result<(), String> {
    stop_capture_inner(&state);

    let mut sources: Vec<mpsc::Receiver<AudioChunk>> = Vec::new();
    if source == "system" || source == "both" {
        #[allow(unused_mut)] // start() takes &mut self on Windows only
        let mut sys = state.system_audio.lock().map_err(|e| e.to_string())?;
        sources.push(sys.start()?);
    }
    if source == "microphone" || source == "both" {
        let started = state
            .microphone
            .lock()
            .map_err(|e| e.to_string())
            .and_then(|mut mic| mic.start());
        match started {
            Ok(rx) => sources.push(rx),
            Err(e) => {
                // Don't leave system capture running on its own.
                stop_capture_inner(&state);
                return Err(e);
            }
        }
    }
    if sources.is_empty() {
        return Err(format!("Unknown source: {}", source));
    }

    let (tx, rx) = mpsc::channel::<(usize, AudioChunk)>();
    let num_sources = sources.len();
    for (tag, src) in sources.into_iter().enumerate() {
        relay(src, tag, tx.clone());
    }
    drop(tx); // rx disconnects once every capture has stopped

    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop = stop_flag.clone();

    std::thread::spawn(move || {
        // Built on this thread: model load is ~50ms and must not stall the IPC call.
        let vad = SpeechDetector::new(paths::model_file(SILERO_MODEL).as_deref());
        let mut pipeline = FramePipeline::new(num_sources, vad);

        while !stop.load(Ordering::SeqCst) {
            match rx.recv_timeout(Duration::from_millis(20)) {
                Ok((tag, chunk)) => pipeline.push(tag, &chunk),
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
            // Take whatever else is already queued before sending.
            while let Ok((tag, chunk)) = rx.try_recv() {
                pipeline.push(tag, &chunk);
            }
            for frame in pipeline.drain_frames() {
                if channel.send(frame).is_err() {
                    return; // frontend went away
                }
            }
        }
    });

    let mut active = state.active_receiver.lock().map_err(|e| e.to_string())?;
    *active = Some(AudioForwarder { stop_flag });
    Ok(())
}

/// Stop audio capture
#[tauri::command]
pub fn stop_capture(state: State<'_, AudioState>) -> Result<(), String> {
    stop_capture_inner(&state);
    Ok(())
}

fn stop_capture_inner(state: &AudioState) {
    if let Ok(mut active) = state.active_receiver.lock() {
        if let Some(forwarder) = active.take() {
            forwarder.stop();
        }
    }
    if let Ok(sys) = state.system_audio.lock() {
        sys.stop();
    }
    if let Ok(mut mic) = state.microphone.lock() {
        mic.stop();
    }
}

/// Check audio capture permissions
#[tauri::command]
pub fn check_permissions() -> PermissionStatus {
    // Note: Actual permission checking on macOS requires Objective-C interop
    // For now, we return "unknown" and permissions will be prompted on first use
    PermissionStatus {
        screen_recording: "unknown".to_string(),
        microphone: "unknown".to_string(),
    }
}
