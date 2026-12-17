use sherpa_onnx::LinearResampler;

use super::TARGET_SAMPLE_RATE;

/// Mono audio at the capture device's native rate.
#[derive(Debug, Clone)]
pub struct AudioChunk {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

/// Streaming converter from a source's native rate to 16 kHz.
///
/// Uses sherpa-onnx's windowed-sinc resampler: it low-passes below the new
/// Nyquist before decimating, so content above 8 kHz (sibilants, cymbals, the
/// top of a music bed) can't fold back into the speech band as noise — which
/// is what picking every third sample did. Filter state carries across calls,
/// so chunk boundaries don't click.
pub struct StreamResampler {
    rate: u32,
    inner: Option<LinearResampler>,
}

impl StreamResampler {
    pub fn new() -> Self {
        Self {
            rate: 0,
            inner: None,
        }
    }

    pub fn process(&mut self, chunk: &AudioChunk) -> Vec<f32> {
        if chunk.sample_rate == 0 || chunk.samples.is_empty() {
            return Vec::new();
        }
        if chunk.sample_rate == TARGET_SAMPLE_RATE {
            return chunk.samples.clone();
        }
        if chunk.sample_rate != self.rate {
            // Device rate changed (or first chunk): start a fresh filter.
            self.rate = chunk.sample_rate;
            self.inner =
                LinearResampler::create(chunk.sample_rate as i32, TARGET_SAMPLE_RATE as i32);
            if self.inner.is_none() {
                eprintln!(
                    "[resample] cannot convert {} Hz to 16 kHz — this source is muted",
                    chunk.sample_rate
                );
            }
        }
        match &self.inner {
            Some(r) => r.resample(&chunk.samples, false),
            None => Vec::new(),
        }
    }
}

impl Default for StreamResampler {
    fn default() -> Self {
        Self::new()
    }
}

/// Average interleaved frames down to mono.
pub fn downmix(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    let scale = 1.0 / channels as f32;
    interleaved
        .chunks_exact(channels)
        .map(|frame| frame.iter().sum::<f32>() * scale)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    fn tone(freq: f32, rate: u32, secs: f32) -> Vec<f32> {
        let n = (rate as f32 * secs) as usize;
        (0..n)
            .map(|i| 0.5 * (2.0 * PI * freq * i as f32 / rate as f32).sin())
            .collect()
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt()
    }

    /// Feed `signal` in 10ms pieces, like WASAPI delivers it.
    fn resample_streaming(signal: &[f32], rate: u32) -> Vec<f32> {
        let mut r = StreamResampler::new();
        let step = (rate / 100) as usize;
        signal
            .chunks(step)
            .flat_map(|c| {
                r.process(&AudioChunk {
                    samples: c.to_vec(),
                    sample_rate: rate,
                })
            })
            .collect()
    }

    #[test]
    fn keeps_speech_band_and_length() {
        let out = resample_streaming(&tone(1000.0, 48000, 1.0), 48000);
        // ~16000 samples (the filter holds back a few at the tail).
        assert!((15900..=16000).contains(&out.len()), "len {}", out.len());
        let level = rms(&out[800..]);
        assert!(
            (level - 0.3536).abs() < 0.02,
            "1 kHz tone level changed: {level}"
        );
    }

    #[test]
    fn rejects_content_above_new_nyquist() {
        // A 10 kHz tone can't be represented at 16 kHz. Plain decimation
        // aliases it to 6 kHz at full strength; a proper resampler removes it.
        let out = resample_streaming(&tone(10_000.0, 48000, 1.0), 48000);
        let level = rms(&out[800..]);
        assert!(level < 0.01, "10 kHz tone leaked through as {level}");
    }

    #[test]
    fn handles_non_integer_ratio() {
        let out = resample_streaming(&tone(1000.0, 44100, 1.0), 44100);
        assert!((15900..=16000).contains(&out.len()), "len {}", out.len());
        assert!((rms(&out[800..]) - 0.3536).abs() < 0.02);
    }

    #[test]
    fn passes_16k_through_untouched() {
        let x = tone(440.0, 16000, 0.1);
        let out = StreamResampler::new().process(&AudioChunk {
            samples: x.clone(),
            sample_rate: 16000,
        });
        assert_eq!(out, x);
    }

    #[test]
    fn downmix_averages_channels() {
        assert_eq!(downmix(&[1.0, 0.0, 0.5, 0.5], 2), vec![0.5, 0.5]);
        assert_eq!(downmix(&[0.2, 0.4], 1), vec![0.2, 0.4]);
    }
}
