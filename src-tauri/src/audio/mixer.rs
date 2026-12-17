use std::collections::VecDeque;

use super::TARGET_SAMPLE_RATE;

/// If one input has this much queued while the other has nothing, the other
/// is treated as silent rather than waited for (loopback stops delivering
/// packets entirely when nothing is playing).
const STALL_SAMPLES: usize = TARGET_SAMPLE_RATE as usize * 15 / 100; // 150ms
/// Queues are capped so a drifting device clock can't build unbounded delay.
const MAX_QUEUE_SAMPLES: usize = TARGET_SAMPLE_RATE as usize; // 1s
/// Most late audio a stalled input may later have skipped (see `owed`).
const MAX_OWED_SAMPLES: usize = STALL_SAMPLES * 2;

/// Sums two 16 kHz mono streams sample-for-sample.
///
/// Replaces interleaving whole chunks from each source into one stream, which
/// played system audio and mic back to back — doubling the data rate and
/// chopping both into 10ms slivers the recognizer couldn't read.
pub struct Mixer {
    queues: [VecDeque<f32>; 2],
    /// Samples released as silence for an input that was late; when its
    /// audio for that span arrives it is skipped, so the two inputs stay
    /// aligned instead of drifting apart by every stall.
    owed: [usize; 2],
}

impl Mixer {
    pub fn new() -> Self {
        Self {
            queues: [VecDeque::new(), VecDeque::new()],
            owed: [0, 0],
        }
    }

    pub fn push(&mut self, source: usize, samples: &[f32]) {
        let skip = self.owed[source].min(samples.len());
        self.owed[source] -= skip;
        let q = &mut self.queues[source];
        q.extend(samples[skip..].iter().copied());
        if q.len() > MAX_QUEUE_SAMPLES {
            let excess = q.len() - MAX_QUEUE_SAMPLES;
            q.drain(..excess);
        }
    }

    /// Mix everything both inputs have in common; if one input has stalled,
    /// release the other on its own.
    pub fn pull(&mut self) -> Vec<f32> {
        let (a, b) = (self.queues[0].len(), self.queues[1].len());
        let n = if a.min(b) > 0 {
            a.min(b)
        } else if a.max(b) >= STALL_SAMPLES {
            let late = if a == 0 { 0 } else { 1 };
            self.owed[late] = (self.owed[late] + a.max(b)).min(MAX_OWED_SAMPLES);
            a.max(b)
        } else {
            0
        };
        (0..n)
            .map(|_| {
                let x = self.queues[0].pop_front().unwrap_or(0.0);
                let y = self.queues[1].pop_front().unwrap_or(0.0);
                (x + y).clamp(-1.0, 1.0)
            })
            .collect()
    }
}

impl Default for Mixer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_aligned_inputs() {
        let mut m = Mixer::new();
        m.push(0, &[0.1, 0.2, 0.3]);
        m.push(1, &[0.1, 0.1]);
        let out = m.pull();
        assert_eq!(out.len(), 2);
        assert!((out[0] - 0.2).abs() < 1e-6 && (out[1] - 0.3).abs() < 1e-6);
        // The unmatched sample waits for its partner.
        m.push(1, &[0.5]);
        assert!((m.pull()[0] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn waits_briefly_then_releases_a_lone_input() {
        let mut m = Mixer::new();
        m.push(0, &vec![0.1; 100]);
        assert!(m.pull().is_empty(), "should wait for the other input");
        m.push(0, &vec![0.1; STALL_SAMPLES]);
        assert_eq!(
            m.pull().len(),
            STALL_SAMPLES + 100,
            "stalled input should not block"
        );
    }

    #[test]
    fn late_input_is_realigned_after_a_stall() {
        let mut m = Mixer::new();
        m.push(0, &vec![0.1; STALL_SAMPLES]);
        assert_eq!(m.pull().len(), STALL_SAMPLES); // released alone; input 1 owes that span
                                                   // Input 1's audio for the stalled span arrives late, then both continue.
        m.push(1, &vec![0.5; STALL_SAMPLES]);
        m.push(0, &[0.1; 10]);
        m.push(1, &[0.2; 10]);
        let out = m.pull();
        assert_eq!(out.len(), 10);
        assert!(
            out.iter().all(|v| (v - 0.3).abs() < 1e-6),
            "late span was mixed in: {:?}",
            &out[..3]
        );
    }

    #[test]
    fn clamps_and_caps_queue() {
        let mut m = Mixer::new();
        m.push(0, &[0.9]);
        m.push(1, &[0.9]);
        assert_eq!(m.pull(), vec![1.0]);
        m.push(0, &vec![0.0; MAX_QUEUE_SAMPLES * 3]);
        assert_eq!(m.queues[0].len(), MAX_QUEUE_SAMPLES);
    }
}
