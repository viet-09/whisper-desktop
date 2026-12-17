use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use windows::Win32::Media::Audio::{
    eConsole, eRender, IAudioCaptureClient, IAudioClient, IMMDeviceEnumerator, MMDeviceEnumerator,
    AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_LOOPBACK,
    WAVEFORMATEX, WAVEFORMATEXTENSIBLE,
};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, CLSCTX_ALL,
    COINIT_MULTITHREADED,
};

use super::resample::{downmix, AudioChunk};

/// With no packets for this long, loopback has gone idle (nothing is
/// playing) and the gap is emitted as silence so the segmenter sees the pause.
const IDLE_FILL_AFTER: Duration = Duration::from_millis(100);
/// Pause before reopening after the device went away (unplugged, default changed).
const REOPEN_DELAY: Duration = Duration::from_millis(500);
const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// System audio capture using WASAPI loopback on Windows.
/// Captures all system audio output as mono f32 at the mix format's rate.
///
/// Note: uses the "legacy" WASAPI loopback path (same as v0.5.1). This captures
/// ALL system audio including our own TTS output. Earlier attempts to use the
/// Application Loopback API (ALAC) for self-exclusion were reverted in v0.5.3
/// because the implementation caused runtime crashes on Windows. Self-exclusion
/// will be revisited once it can be properly tested on a real Windows machine.
pub struct SystemAudioCapture {
    /// Stop flag of the current capture thread. Each start gets its own, so a
    /// quick stop→start can't revive the previous thread.
    stop: Arc<AtomicBool>,
}

impl SystemAudioCapture {
    pub fn new() -> Self {
        Self {
            stop: Arc::new(AtomicBool::new(true)),
        }
    }

    /// Start capturing the default output device. Returns once the device is
    /// open (or with the reason it couldn't be), yielding mono chunks at the
    /// device rate.
    pub fn start(&mut self) -> Result<mpsc::Receiver<AudioChunk>, String> {
        self.stop.store(true, Ordering::SeqCst);
        let stop = Arc::new(AtomicBool::new(false));
        self.stop = stop.clone();

        let (sender, receiver) = mpsc::channel::<AudioChunk>();
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), String>>(1);
        std::thread::spawn(move || capture_thread(sender, stop, ready_tx));

        match ready_rx.recv_timeout(Duration::from_secs(5)) {
            Ok(Ok(())) => Ok(receiver),
            Ok(Err(e)) => Err(format!("System audio capture failed: {}", e)),
            Err(_) => Err("System audio capture did not start in time".to_string()),
        }
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
    }
}

impl Default for SystemAudioCapture {
    fn default() -> Self {
        Self::new()
    }
}

/// Owns COM for this thread; reopens the default device whenever it's lost.
fn capture_thread(
    sender: mpsc::Sender<AudioChunk>,
    stop: Arc<AtomicBool>,
    ready: mpsc::SyncSender<Result<(), String>>,
) {
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
    }
    let mut ready = Some(ready);
    while !stop.load(Ordering::SeqCst) {
        // Scoped so every COM object is released before CoUninitialize.
        let outcome = unsafe { LoopbackStream::open() }.map(|stream| {
            if let Some(r) = ready.take() {
                let _ = r.send(Ok(()));
            }
            unsafe { stream.pump(&sender, &stop) }
        });
        match outcome {
            Ok(Ok(())) => break, // stopped, or nobody is listening any more
            Ok(Err(e)) => eprintln!(
                "[wasapi] capture lost ({}), reopening the default device",
                e
            ),
            Err(e) => {
                if let Some(r) = ready.take() {
                    let _ = r.send(Err(e));
                    break;
                }
                eprintln!("[wasapi] reopen failed: {}", e);
            }
        }
        std::thread::sleep(REOPEN_DELAY);
    }
    unsafe { CoUninitialize() };
}

/// An open, started loopback stream on the default render device.
struct LoopbackStream {
    audio_client: IAudioClient,
    capture_client: IAudioCaptureClient,
    rate: u32,
    channels: usize,
}

impl LoopbackStream {
    unsafe fn open() -> Result<Self, String> {
        let enumerator: IMMDeviceEnumerator =
            CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
                .map_err(|e| format!("device enumerator: {}", e))?;
        let device = enumerator
            .GetDefaultAudioEndpoint(eRender, eConsole)
            .map_err(|e| format!("default output device: {}", e))?;
        let audio_client: IAudioClient = device
            .Activate(CLSCTX_ALL, None)
            .map_err(|e| format!("activate: {}", e))?;

        let format_ptr = audio_client
            .GetMixFormat()
            .map_err(|e| format!("mix format: {}", e))?;
        let format: WAVEFORMATEX = *format_ptr;
        let is_float = format.wBitsPerSample == 32
            && match format.wFormatTag {
                WAVE_FORMAT_IEEE_FLOAT => true,
                // The extensible subformat GUID's first field is the format tag.
                WAVE_FORMAT_EXTENSIBLE => {
                    (*(format_ptr as *const WAVEFORMATEXTENSIBLE))
                        .SubFormat
                        .data1
                        == WAVE_FORMAT_IEEE_FLOAT as u32
                }
                _ => false,
            };
        let init = audio_client.Initialize(
            AUDCLNT_SHAREMODE_SHARED,
            AUDCLNT_STREAMFLAGS_LOOPBACK,
            10_000_000, // 1 second buffer in 100ns units
            0,
            format_ptr,
            None,
        );
        CoTaskMemFree(Some(format_ptr as *const _));
        init.map_err(|e| format!("initialize loopback: {}", e))?;

        // Shared-mode mix formats are 32-bit float in practice; anything else
        // would need a decoder we don't have.
        let channels = format.nChannels as usize;
        if !is_float || channels == 0 {
            return Err(format!(
                "unsupported mix format (tag {:#x}, {} bits, {} channels)",
                { format.wFormatTag },
                { format.wBitsPerSample },
                channels
            ));
        }

        let capture_client: IAudioCaptureClient = audio_client
            .GetService()
            .map_err(|e| format!("capture client: {}", e))?;
        audio_client.Start().map_err(|e| format!("start: {}", e))?;
        Ok(Self {
            audio_client,
            capture_client,
            rate: format.nSamplesPerSec,
            channels,
        })
    }

    /// Forward audio until stopped (Ok) or the device fails (Err).
    unsafe fn pump(
        &self,
        sender: &mpsc::Sender<AudioChunk>,
        stop: &AtomicBool,
    ) -> Result<(), String> {
        let mut last_emit = Instant::now();
        while !stop.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(10));

            // Drain every queued packet: the engine produces one per ~10ms
            // period, and reading one per wake-up would fall behind forever.
            let mut delivered = false;
            loop {
                let packet = self
                    .capture_client
                    .GetNextPacketSize()
                    .map_err(|e| format!("packet size: {}", e))?;
                if packet == 0 {
                    break;
                }
                let mut data = std::ptr::null_mut();
                let mut frames = 0u32;
                let mut flags = 0u32;
                self.capture_client
                    .GetBuffer(&mut data, &mut frames, &mut flags, None, None)
                    .map_err(|e| format!("get buffer: {}", e))?;

                let silent = flags & (AUDCLNT_BUFFERFLAGS_SILENT.0 as u32) != 0;
                // A silent packet still spans real time: emit zeros rather
                // than dropping it, or pauses shrink to nothing.
                let samples = if silent || data.is_null() {
                    vec![0.0; frames as usize]
                } else {
                    // SAFETY: GetBuffer returned `frames` frames of `channels`
                    // interleaved f32 (checked at open) at `data`, valid until
                    // ReleaseBuffer; downmix copies them out before that.
                    let interleaved = std::slice::from_raw_parts(
                        data as *const f32,
                        frames as usize * self.channels,
                    );
                    downmix(interleaved, self.channels)
                };
                self.capture_client
                    .ReleaseBuffer(frames)
                    .map_err(|e| format!("release buffer: {}", e))?;

                if !samples.is_empty() {
                    delivered = true;
                    if sender
                        .send(AudioChunk {
                            samples,
                            sample_rate: self.rate,
                        })
                        .is_err()
                    {
                        return Ok(()); // receiver dropped
                    }
                }
            }

            if delivered {
                last_emit = Instant::now();
                continue;
            }
            // Loopback delivers nothing at all while no app is playing.
            // Without filling that gap the stream would simply stop, and the
            // last sentence before a pause would sit uncommitted until sound
            // resumed.
            let idle = last_emit.elapsed();
            if idle >= IDLE_FILL_AFTER {
                let n = (idle.as_secs_f64() * self.rate as f64) as usize;
                last_emit = Instant::now();
                if sender
                    .send(AudioChunk {
                        samples: vec![0.0; n],
                        sample_rate: self.rate,
                    })
                    .is_err()
                {
                    return Ok(());
                }
            }
        }
        Ok(())
    }
}

impl Drop for LoopbackStream {
    fn drop(&mut self) {
        unsafe {
            let _ = self.audio_client.Stop();
        }
    }
}
