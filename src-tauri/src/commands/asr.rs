//! Japanese speech recognition in-process: Kanaria v1.0 (RNN-T, int8) through
//! sherpa-onnx on the CPU.
//!
//! Why not Whisper: measured on an i9-13900H + RTX 4060 over 66 clips holding
//! two sentences each, kotoba-whisper on the GPU lost a sentence in 50 of them
//! (CER 46.8%, ~226ms), Haas-ja-v1.0 in 16 (19.0%, ~640ms CPU), Kanaria in none
//! (9.4%, ~140ms CPU). On single clean sentences kotoba and Kanaria tie (~9%).

use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use serde::{Deserialize, Serialize};
use sherpa_onnx::{OfflineRecognizer, OfflineRecognizerConfig};
use std::collections::HashSet;
use std::sync::{Arc, Mutex, PoisonError};
use tauri::ipc::InvokeBody;
use tauri::State;

use crate::audio::TARGET_SAMPLE_RATE;
use crate::paths;
use crate::speaker::SpeakerState;

const MODEL_DIR: &str = "kanaria-v1.0";
/// Measured: 2 threads double the latency, 6 gain nothing.
const THREADS: i32 = 4;
const HOTWORDS_SCORE: f32 = 2.0;
/// 100ms of s16le audio; less than that holds no word.
const MIN_PCM_BYTES: usize = TARGET_SAMPLE_RATE as usize / 10 * 2;

/// What the model writes for chimes and noise. A real 「うん」 is mostly too short
/// to pass the segmenter's 400ms speech gate anyway.
const NOISE_TEXT: [&str; 4] = ["うん。", "うん", "あ。", "あ"];

struct Asr {
    recognizer: OfflineRecognizer,
    /// Every character the model can write.
    tokens: HashSet<String>,
}

impl Asr {
    fn load() -> Result<Self, String> {
        let file = |name: &str| {
            let relative = format!("{MODEL_DIR}/{name}");
            paths::model_file(&relative)
                .map(|p| p.to_string_lossy().into_owned())
                .ok_or_else(|| format!("Missing {} in {:?}", relative, paths::models_dir()))
        };
        let tokens_path = file("tokens.txt")?;
        let tokens = std::fs::read_to_string(&tokens_path)
            .map_err(|e| format!("Cannot read {tokens_path}: {e}"))?
            .lines()
            .filter_map(|line| line.rsplit_once(' ').map(|(token, _)| token.to_string()))
            .collect();

        let mut config = OfflineRecognizerConfig::default();
        let model = &mut config.model_config;
        model.transducer.encoder = Some(file("encoder.q8.onnx")?);
        model.transducer.decoder = Some(file("decoder.onnx")?);
        model.transducer.joiner = Some(file("joiner.onnx")?);
        model.tokens = Some(tokens_path);
        model.model_type = Some("transducer".into());
        model.modeling_unit = Some("cjkchar".into());
        model.num_threads = THREADS;
        // Beam search is what makes the user's vocabulary usable.
        config.decoding_method = Some("modified_beam_search".into());
        config.max_active_paths = 4;
        config.hotwords_score = HOTWORDS_SCORE;

        let recognizer = OfflineRecognizer::create(&config)
            .ok_or_else(|| format!("sherpa-onnx could not load {MODEL_DIR}"))?;
        Ok(Self { recognizer, tokens })
    }

    fn transcribe(&self, samples: &[f32], vocabulary: &[String]) -> String {
        let hotwords = encode_hotwords(vocabulary, &self.tokens);
        let stream = if hotwords.is_empty() {
            self.recognizer.create_stream()
        } else {
            self.recognizer.create_stream_with_hotwords(&hotwords)
        };
        stream.accept_waveform(TARGET_SAMPLE_RATE as i32, samples);
        self.recognizer.decode(&stream);
        stream
            .get_result()
            .map(|r| r.text.trim().to_string())
            .filter(|text| !NOISE_TEXT.contains(&text.as_str()))
            .unwrap_or_default()
    }
}

/// "/"-separated hotwords. One word with a character the model lacks makes
/// sherpa-onnx ignore the whole list, so such words are left out.
fn encode_hotwords(vocabulary: &[String], tokens: &HashSet<String>) -> String {
    vocabulary
        .iter()
        .map(|word| word.to_uppercase().replace('/', ""))
        .filter(|word| {
            !word.is_empty()
                && word
                    .chars()
                    .all(|c| tokens.contains(c.encode_utf8(&mut [0; 4]) as &str))
        })
        .collect::<Vec<_>>()
        .join("/")
}

/// Loaded on first use and kept, so later sessions start at once.
#[derive(Clone, Default)]
pub struct AsrState(Arc<Mutex<Option<Arc<Asr>>>>);

impl AsrState {
    fn get(&self) -> Result<Arc<Asr>, String> {
        let mut slot = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(asr) = slot.as_ref() {
            return Ok(asr.clone());
        }
        let asr = Arc::new(Asr::load()?);
        *slot = Some(asr.clone());
        Ok(asr)
    }
}

/// Load the model ahead of the first sentence.
#[tauri::command]
pub async fn asr_load(state: State<'_, AsrState>) -> Result<(), String> {
    let state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || state.get().map(|_| ()))
        .await
        .map_err(|e| e.to_string())?
}

#[derive(Deserialize)]
struct TranscribeRequest {
    /// Base64 of the 16kHz mono s16le PCM. A number array would work too, but
    /// Tauri JSON-serializes it into one element per byte, which stalls the
    /// webview main thread for ~70ms on every preview.
    pcm: String,
    /// Names and terms to favour.
    #[serde(default)]
    vocabulary: Vec<String>,
    /// Already-known transcript (from Gemini, or from the same audio a moment
    /// ago): skip recognition and only label the speaker.
    #[serde(default)]
    text: Option<String>,
    /// Label the speaker too (commits only).
    #[serde(default)]
    diarize: bool,
}

#[derive(Serialize, Debug, Default)]
pub struct TranscribeResult {
    pub text: String,
    /// Session-local speaker number, when diarization ran.
    pub speaker: Option<u32>,
    /// The diarizer's id for this utterance, which later relabels refer to.
    pub segment_id: Option<u64>,
    /// `[segment_id, speaker]` for earlier utterances whose label changed.
    pub relabel: Vec<(u64, u32)>,
}

#[tauri::command]
pub async fn asr_transcribe_pcm(
    request: tauri::ipc::Request<'_>,
    state: State<'_, AsrState>,
    speakers: State<'_, SpeakerState>,
) -> Result<TranscribeResult, String> {
    let args: TranscribeRequest = match request.body() {
        InvokeBody::Json(value) => serde_json::from_value(value.clone())
            .map_err(|e| format!("Invalid transcribe arguments: {}", e))?,
        InvokeBody::Raw(_) => return Err("asr_transcribe_pcm expects a JSON payload".to_string()),
    };

    let pcm = BASE64
        .decode(args.pcm.as_bytes())
        .map_err(|e| format!("Invalid base64 audio: {}", e))?;
    if pcm.len() < MIN_PCM_BYTES {
        return Ok(TranscribeResult::default());
    }
    let samples: Arc<[f32]> = pcm
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
        .collect();

    let embedding = args.diarize.then(|| {
        let engine = speakers.inner().clone();
        let samples = samples.clone();
        tauri::async_runtime::spawn_blocking(move || engine.0.embed(&samples))
    });
    let text = match args.text {
        Some(text) => Ok(text),
        None => {
            let asr = state.inner().clone();
            let vocabulary = args.vocabulary;
            tauri::async_runtime::spawn_blocking(move || {
                asr.get().map(|a| a.transcribe(&samples, &vocabulary))
            })
            .await
            .map_err(|e| e.to_string())?
        }
    };
    let print = match embedding {
        Some(task) => task.await.ok().flatten(),
        None => None,
    };
    let text = text?;
    // Only utterances the frontend keeps may found or merge speakers; a
    // cough that transcribes to nothing must not move the clusters.
    // Re-clustering the session costs milliseconds to tens of ms on long
    // sessions — keep it off the async runtime.
    let assignment = match print {
        Some(print) if !text.is_empty() => {
            let engine = speakers.inner().clone();
            tauri::async_runtime::spawn_blocking(move || engine.0.assign(&print))
                .await
                .ok()
        }
        _ => None,
    };
    Ok(match assignment {
        Some(up) => TranscribeResult {
            text,
            speaker: Some(up.speaker),
            segment_id: Some(up.segment_id),
            relabel: up.relabel,
        },
        None => TranscribeResult {
            text,
            ..Default::default()
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hotwords_with_unknown_characters_are_dropped_alone() {
        let tokens: HashSet<String> = ["カ", "ネ", "N", "E", "C"].map(String::from).into();
        let vocab = ["カネカ", "nec", "😀", "", "カ\0"].map(String::from);
        assert_eq!(encode_hotwords(&vocab, &tokens), "カネカ/NEC");
    }

    /// Set ASR_WAV to a 16kHz mono s16 file (and ASR_EXPECT to words it must
    /// contain) to check the real model through the Rust binding.
    #[test]
    fn real_model_transcribes_if_present() {
        if paths::model_file("kanaria-v1.0/encoder.q8.onnx").is_none() {
            eprintln!("skipping: {MODEL_DIR} not in models/");
            return;
        }
        let asr = Asr::load().expect("model loads");
        asr.transcribe(&vec![0.0; 16000], &["カネカ".into(), "😀".into()]);
        let Ok(path) = std::env::var("ASR_WAV") else {
            return;
        };
        let samples: Vec<f32> = std::fs::read(path).unwrap()[44..]
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
            .collect();
        let expect = std::env::var("ASR_EXPECT").unwrap_or_default();
        let started = std::time::Instant::now();
        let text = asr.transcribe(&samples, &[expect.clone()]);
        eprintln!("{:?}: {}", started.elapsed(), text);
        assert!(text.contains(&expect), "{text}");
    }
}
