//! Speaker diarization for a live session: one voice embedding per committed
//! utterance, re-clustered over the whole session after every utterance.
//!
//! Why not a fixed similarity threshold: how alike two utterances of the same
//! person look depends on the channel. On studio speech (JVNV) CAM++ gives
//! same-speaker cosine ≈ 0.75; through a phone or meeting codec (CALLHOME,
//! AMI) it drops to ≈ 0.44, so the old "new speaker below 0.6" rule founded a
//! new speaker for most long utterances — 8 speakers shown for 2–4 real ones
//! on every AMI meeting. Here a speaker is opened only when an utterance is
//! unusually far from everyone *relative to this session's own spread*
//! (median/MAD of each utterance's similarity to its speaker), confirmed by a
//! second utterance, and the whole session is re-clustered (duration-weighted
//! spherical k-means, warm-started so speaker N keeps its identity). Earlier
//! lines are relabelled when the picture improves.
//!
//! A speaker count from the user never caps the clustering itself — a
//! stranger heard first (a meeting's "this call is being recorded" notice, a
//! one-line host) would otherwise hold one of the seats for the whole session.
//! Instead the clusters are grouped into that many labels (Ward cost), and
//! automatic merging never goes below the count. Labels are numbered 1..N.
//!
//! Measured (frame-level accuracy / speakers shown, max): CALLHOME-ja 2-person
//! calls 65% / 6 → 71% / 2; AMI meetings 88% / 8 → 92% / 4; with the number of
//! speakers given, AMI 93% (92% with a stranger speaking first; capping
//! seats instead dropped that to 87%), and never more labels than the count.

mod diarizer;

use sherpa_onnx::{SpeakerEmbeddingExtractor, SpeakerEmbeddingExtractorConfig};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::audio::TARGET_SAMPLE_RATE;
use crate::paths;

pub use diarizer::{DiarizerParams, Sensitivity, SessionDiarizer, Update};

pub const EMBEDDING_MODEL: &str = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx";

/// Below this much audio the extractor's answer is mostly noise.
const MIN_EMBED_SEC: f32 = 0.8;

/// A voice embedding for one utterance, with how much audio it came from.
pub struct VoicePrint {
    embedding: Vec<f32>,
    duration: f32,
}

/// Lazily loaded embedding model.
#[derive(Default)]
struct ExtractorSlot {
    extractor: Option<SpeakerEmbeddingExtractor>,
    load_failed: bool,
}

impl ExtractorSlot {
    fn get(&mut self) -> Option<&SpeakerEmbeddingExtractor> {
        if self.extractor.is_none() && !self.load_failed {
            let config = SpeakerEmbeddingExtractorConfig {
                model: paths::model_file(EMBEDDING_MODEL).map(|p| p.to_string_lossy().into_owned()),
                num_threads: 2,
                ..Default::default()
            };
            self.extractor = config
                .model
                .as_ref()
                .and_then(|_| SpeakerEmbeddingExtractor::create(&config));
            if self.extractor.is_none() {
                self.load_failed = true;
                eprintln!(
                    "[speaker] {} unavailable — diarization disabled",
                    EMBEDDING_MODEL
                );
            }
        }
        self.extractor.as_ref()
    }
}

/// A poisoned lock only means an earlier holder panicked mid-update; the
/// data is still usable, and refusing it would disable diarization silently.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The embedding model and this session's clusters, locked separately: the
/// slow part (embedding, ~100–300ms on CPU) never blocks a reset or an assign.
pub struct SpeakerEngine {
    extractor: Mutex<ExtractorSlot>,
    diarizer: Mutex<SessionDiarizer>,
}

impl SpeakerEngine {
    fn new() -> Self {
        Self {
            extractor: Mutex::new(ExtractorSlot::default()),
            diarizer: Mutex::new(SessionDiarizer::new(DiarizerParams::default())),
        }
    }

    /// Embed one committed utterance (16 kHz mono). None if too short, no
    /// model, or the model produced a non-finite vector.
    pub fn embed(&self, samples: &[f32]) -> Option<VoicePrint> {
        let duration = samples.len() as f32 / TARGET_SAMPLE_RATE as f32;
        if duration < MIN_EMBED_SEC {
            return None;
        }
        let mut slot = lock(&self.extractor);
        let extractor = slot.get()?;
        let stream = extractor.create_stream()?;
        stream.accept_waveform(TARGET_SAMPLE_RATE as i32, samples);
        stream.input_finished();
        if !extractor.is_ready(&stream) {
            return None;
        }
        let embedding = extractor.compute(&stream)?;
        // One NaN centroid would win every later comparison.
        embedding
            .iter()
            .all(|v| v.is_finite())
            .then_some(VoicePrint {
                embedding,
                duration,
            })
    }

    /// Place an utterance among this session's speakers. Call only for
    /// utterances that are kept, so noise can't open or reshape speakers.
    pub fn assign(&self, print: &VoicePrint) -> Update {
        lock(&self.diarizer).add(&print.embedding, print.duration)
    }

    pub fn reset(&self, params: DiarizerParams) {
        *lock(&self.diarizer) = SessionDiarizer::new(params);
    }

    pub fn configure(&self, params: DiarizerParams) -> Vec<(u64, u32)> {
        lock(&self.diarizer).configure(params)
    }
}

/// Shared so a blocking task can run the extractor off the async runtime.
#[derive(Clone)]
pub struct SpeakerState(pub Arc<SpeakerEngine>);

impl Default for SpeakerState {
    fn default() -> Self {
        Self(Arc::new(SpeakerEngine::new()))
    }
}

/// `count` 0 or absent = estimate the number of speakers.
fn params_from(sensitivity: Option<Sensitivity>, count: Option<usize>) -> DiarizerParams {
    DiarizerParams::new(sensitivity.unwrap_or_default(), count.filter(|&k| k > 0))
}

/// Forget this session's speakers (new session). Async so it runs off the
/// main thread.
#[tauri::command]
pub async fn speaker_reset(
    sensitivity: Option<Sensitivity>,
    count: Option<usize>,
    state: tauri::State<'_, SpeakerState>,
) -> Result<(), String> {
    state.0.reset(params_from(sensitivity, count));
    Ok(())
}

/// Apply a new speaker count / sensitivity to the running session; returns
/// `[segment_id, speaker]` for every utterance whose label changed.
#[tauri::command]
pub async fn speaker_configure(
    sensitivity: Option<Sensitivity>,
    count: Option<usize>,
    state: tauri::State<'_, SpeakerState>,
) -> Result<Vec<(u64, u32)>, String> {
    let engine = state.inner().clone();
    let params = params_from(sensitivity, count);
    tauri::async_runtime::spawn_blocking(move || engine.0.configure(params))
        .await
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn params_map_count_and_sensitivity() {
        assert_eq!(params_from(None, Some(0)).speakers, None);
        assert_eq!(params_from(None, Some(2)).speakers, Some(2));
        assert_eq!(
            params_from(None, Some(40)).speakers,
            Some(diarizer::MAX_SPEAKERS)
        );
        let (l, m, h) = (
            DiarizerParams::new(Sensitivity::Low, None),
            DiarizerParams::new(Sensitivity::Medium, None),
            DiarizerParams::new(Sensitivity::High, None),
        );
        assert!(l.z_new > m.z_new && m.z_new > h.z_new);
    }

    #[test]
    fn real_model_embeds_and_labels_if_present() {
        if paths::model_file(EMBEDDING_MODEL).is_none() {
            eprintln!("skipping: {EMBEDDING_MODEL} not in models/");
            return;
        }
        let engine = SpeakerEngine::new();
        assert!(
            engine.embed(&vec![0.0; 4000]).is_none(),
            "0.25s must be too short"
        );
        // A harmonic "voice" — not speech, but enough to prove the extractor
        // loads and yields a usable embedding end to end.
        let voiced: Vec<f32> = (0..48000)
            .map(|i| {
                let t = i as f32 / 16000.0;
                (1..6)
                    .map(|h| (2.0 * std::f32::consts::PI * 110.0 * h as f32 * t).sin() / h as f32)
                    .sum::<f32>()
                    * 0.2
            })
            .collect();
        let print = engine.embed(&voiced).expect("embedding for 3s of audio");
        let first = engine.assign(&print);
        assert_eq!((first.segment_id, first.speaker), (1, 1));
        engine.reset(DiarizerParams::default());
        assert_eq!(
            engine.assign(&print).segment_id,
            1,
            "reset must start a new session"
        );
    }
}
