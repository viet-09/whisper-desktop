use super::mixer::Mixer;
use super::resample::{AudioChunk, StreamResampler};
use super::vad::SpeechDetector;
use super::TARGET_SAMPLE_RATE;

/// 50ms at 16 kHz — the unit the frontend segmenter counts pauses in.
pub const FRAME_SAMPLES: usize = TARGET_SAMPLE_RATE as usize / 20;

/// Wire format sent to the frontend, one per 50ms:
/// byte 0 = 1 if speech is active, then FRAME_SAMPLES of s16le PCM.
pub fn encode_frame(speech: bool, samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + samples.len() * 2);
    out.push(speech as u8);
    for &s in samples {
        out.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    out
}

/// Capture sources in → 16 kHz, VAD-tagged 50ms frames out.
pub struct FramePipeline {
    resamplers: Vec<StreamResampler>,
    mixer: Option<Mixer>,
    vad: SpeechDetector,
    pending: Vec<f32>,
}

impl FramePipeline {
    pub fn new(num_sources: usize, vad: SpeechDetector) -> Self {
        Self {
            resamplers: (0..num_sources).map(|_| StreamResampler::new()).collect(),
            mixer: (num_sources > 1).then(Mixer::new),
            vad,
            pending: Vec::with_capacity(FRAME_SAMPLES * 4),
        }
    }

    pub fn push(&mut self, source: usize, chunk: &AudioChunk) {
        let Some(resampler) = self.resamplers.get_mut(source) else {
            return;
        };
        let samples = resampler.process(chunk);
        match &mut self.mixer {
            Some(mixer) => {
                mixer.push(source, &samples);
                self.pending.extend(mixer.pull());
            }
            None => self.pending.extend(samples),
        }
    }

    /// Every complete frame buffered so far, encoded for the wire.
    pub fn drain_frames(&mut self) -> Vec<Vec<u8>> {
        let whole = self.pending.len() / FRAME_SAMPLES * FRAME_SAMPLES;
        let frames = self.pending[..whole]
            .chunks_exact(FRAME_SAMPLES)
            .map(|frame| encode_frame(self.vad.is_speech(frame), frame))
            .collect();
        self.pending.drain(..whole);
        frames
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(value: f32, n: usize, rate: u32) -> AudioChunk {
        AudioChunk {
            samples: vec![value; n],
            sample_rate: rate,
        }
    }

    #[test]
    fn frames_are_50ms_with_flag_byte() {
        let mut p = FramePipeline::new(1, SpeechDetector::new(None));
        p.push(0, &chunk(0.3, FRAME_SAMPLES * 2 + 10, 16000));
        let frames = p.drain_frames();
        assert_eq!(frames.len(), 2);
        assert!(frames.iter().all(|f| f.len() == 1 + FRAME_SAMPLES * 2));
        assert_eq!(frames[0][0], 1, "loud frame should be flagged as speech");
        // The 10-sample remainder leads the next frame.
        p.push(0, &chunk(0.0, FRAME_SAMPLES - 10, 16000));
        let frames = p.drain_frames();
        assert_eq!(frames.len(), 1);
        let first = i16::from_le_bytes([frames[0][1], frames[0][2]]);
        let last = i16::from_le_bytes([
            frames[0][FRAME_SAMPLES * 2 - 1],
            frames[0][FRAME_SAMPLES * 2],
        ]);
        assert!(
            first > 9000 && last == 0,
            "remainder not carried over ({first}, {last})"
        );
    }

    #[test]
    fn two_sources_are_mixed_not_concatenated() {
        let mut p = FramePipeline::new(2, SpeechDetector::new(None));
        p.push(0, &chunk(0.1, FRAME_SAMPLES, 16000));
        p.push(1, &chunk(0.2, FRAME_SAMPLES, 16000));
        let frames = p.drain_frames();
        assert_eq!(frames.len(), 1, "two 50ms inputs must yield one 50ms frame");
        let s = i16::from_le_bytes([frames[0][1], frames[0][2]]);
        assert!(
            (s as f32 / 32767.0 - 0.3).abs() < 1e-3,
            "sample {s} is not the sum"
        );
    }

    #[test]
    fn encode_frame_clamps() {
        let f = encode_frame(false, &[2.0, -2.0]);
        assert_eq!(f[0], 0);
        assert_eq!(i16::from_le_bytes([f[1], f[2]]), 32767);
        assert_eq!(i16::from_le_bytes([f[3], f[4]]), -32767);
    }
}
