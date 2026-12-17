use std::path::Path;

use sherpa_onnx::{SileroVadModelConfig, VadModelConfig, VoiceActivityDetector};

use super::TARGET_SAMPLE_RATE;

pub const SILERO_MODEL: &str = "silero_vad_v5.onnx";

/// Energy gate used when the Silero model is missing: the old int16 RMS
/// threshold of 300, on the [-1, 1] scale.
const FALLBACK_RMS: f32 = 300.0 / 32768.0;

/// Silero's usual 0.5 misses speech over background noise: on 200 TV clips it
/// rejected 13 outright, 0.3 rejects 8. Lower lets notification sounds through.
const SPEECH_THRESHOLD: f32 = 0.3;

/// Per-frame "is someone talking" for the segmenter.
///
/// Silero separates speech from music and noise, which an energy gate can't:
/// with a soundtrack under the dialogue, RMS never dropped below threshold, so
/// no pause was ever seen and utterances were cut at the 15s hard limit
/// mid-word. Silero's own hangover is kept short (100ms) because the segmenter
/// applies its own, text-aware pause lengths on top.
pub struct SpeechDetector {
    silero: Option<VoiceActivityDetector>,
}

impl SpeechDetector {
    pub fn new(model: Option<&Path>) -> Self {
        let silero = model.and_then(|path| {
            let config = VadModelConfig {
                silero_vad: SileroVadModelConfig {
                    model: Some(path.to_string_lossy().into_owned()),
                    threshold: SPEECH_THRESHOLD,
                    min_silence_duration: 0.1,
                    min_speech_duration: 0.1,
                    window_size: 512,
                    max_speech_duration: 60.0,
                },
                sample_rate: TARGET_SAMPLE_RATE as i32,
                num_threads: 1,
                provider: Some("cpu".into()),
                ..Default::default()
            };
            VoiceActivityDetector::create(&config, 30.0)
        });
        if silero.is_none() {
            eprintln!("[vad] Silero unavailable — falling back to an energy gate");
        }
        Self { silero }
    }

    #[cfg(test)]
    pub fn uses_silero(&self) -> bool {
        self.silero.is_some()
    }

    /// Feed one frame of 16 kHz audio; true if speech is active at its end.
    pub fn is_speech(&mut self, frame: &[f32]) -> bool {
        match &self.silero {
            Some(vad) => {
                vad.accept_waveform(frame);
                let speaking = vad.detected();
                // Only the live flag is used; drop the segments it collects.
                vad.clear();
                speaking
            }
            None => rms(frame) >= FALLBACK_RMS,
        }
    }
}

fn rms(x: &[f32]) -> f32 {
    if x.is_empty() {
        return 0.0;
    }
    (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn energy_fallback_gates_on_level() {
        let mut d = SpeechDetector::new(None);
        assert!(!d.uses_silero());
        assert!(!d.is_speech(&vec![0.0; 800]));
        assert!(d.is_speech(&vec![0.2; 800]));
    }

    #[test]
    fn silero_ignores_steady_tone_and_silence() {
        let Some(model) = crate::paths::model_file(SILERO_MODEL) else {
            eprintln!("skipping: {SILERO_MODEL} not in models/");
            return;
        };
        let mut d = SpeechDetector::new(Some(&model));
        assert!(d.uses_silero());
        // A loud steady tone passes an energy gate but is not speech.
        let tone: Vec<f32> = (0..16000)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin())
            .collect();
        let flagged = tone.chunks(800).filter(|f| d.is_speech(f)).count();
        assert!(
            flagged <= 2,
            "tone flagged as speech in {flagged}/20 frames"
        );
        let flagged = (0..20).filter(|_| d.is_speech(&[0.0; 800])).count();
        assert_eq!(flagged, 0);
    }
}
