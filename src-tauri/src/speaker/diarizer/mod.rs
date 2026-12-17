//! Session clustering of utterance embeddings; see the module docs of
//! `speaker` for why it works this way and how it was measured.

use serde::{Deserialize, Serialize};

pub(super) const MAX_SPEAKERS: usize = 8;
const REFINE_ITERS: usize = 5;
/// Unmatched utterances kept waiting for a partner; older ones are dropped so
/// an hours-old outlier can't pair with a new line to open a speaker.
const MAX_PENDING: usize = 64;

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Sensitivity {
    /// Needs stronger evidence for a new speaker — fewer labels.
    Low,
    #[default]
    Medium,
    /// Opens a speaker on weaker evidence — for similar-sounding voices.
    High,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiarizerParams {
    /// Number of speakers, when the user knows it: clusters are grouped into
    /// this many labels and automatic merging stops there. None = estimate.
    pub speakers: Option<usize>,
    /// An utterance is "nobody known" when its best similarity is this many
    /// robust standard deviations below the session's same-speaker level.
    pub z_new: f32,
    /// ...and two such utterances must agree within this many to open a speaker.
    pub z_pair: f32,
    /// Estimating mode: fold speakers whose centroids are this close.
    pub z_merge: f32,
    /// Utterances shorter than this can't open a speaker.
    pub min_found_sec: f32,
    /// Utterances needed before the session statistics are trusted...
    pub min_stats: usize,
    /// ...and the absolute novelty threshold used until then.
    pub fallback_new: f32,
}

impl DiarizerParams {
    pub fn new(sensitivity: Sensitivity, speakers: Option<usize>) -> Self {
        let z_new = match sensitivity {
            Sensitivity::Low => 1.5,
            Sensitivity::Medium => 1.0,
            Sensitivity::High => 0.75,
        };
        Self {
            speakers: speakers.filter(|&k| k >= 1).map(|k| k.min(MAX_SPEAKERS)),
            z_new,
            z_pair: 0.5,
            z_merge: 0.25,
            min_found_sec: 1.5,
            min_stats: 6,
            fallback_new: 0.35,
        }
    }
}

impl Default for DiarizerParams {
    fn default() -> Self {
        Self::new(Sensitivity::default(), None)
    }
}

/// Label for one new utterance, plus earlier utterances whose label changed.
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct Update {
    pub segment_id: u64,
    pub speaker: u32,
    /// `[segment_id, speaker]` for earlier utterances that were relabelled.
    pub relabel: Vec<(u64, u32)>,
}

struct Segment {
    id: u64,
    unit: Vec<f32>,
    weight: f32,
    cluster: usize,
}

pub struct SessionDiarizer {
    params: DiarizerParams,
    segments: Vec<Segment>,
    centroids: Vec<Vec<f32>>,
    /// Speaker number shown for each centroid; stable across re-clustering.
    display: Vec<u32>,
    /// Utterances that matched nobody, waiting for a second one like them.
    pending: Vec<usize>,
    /// Label last reported for each segment (parallel to `segments`).
    reported: Vec<u32>,
    next_display: u32,
    next_segment: u64,
}

impl SessionDiarizer {
    pub fn new(params: DiarizerParams) -> Self {
        Self {
            params,
            segments: Vec::new(),
            centroids: Vec::new(),
            display: Vec::new(),
            pending: Vec::new(),
            reported: Vec::new(),
            next_display: 1,
            next_segment: 1,
        }
    }

    pub fn add(&mut self, embedding: &[f32], duration_sec: f32) -> Update {
        let unit = normalize(embedding);
        let idx = self.segments.len();
        let id = self.next_segment;
        self.next_segment += 1;
        let weight = duration_sec.max(0.1);

        if self.centroids.is_empty() {
            self.segments.push(Segment {
                id,
                unit,
                weight,
                cluster: 0,
            });
            self.open(&[idx]);
        } else {
            let (best, best_sim) = nearest(&self.centroids, &unit);
            self.segments.push(Segment {
                id,
                unit,
                weight,
                cluster: best,
            });
            self.consider_new_speaker(idx, best_sim, duration_sec);
        }
        self.refine();
        self.merge_close();

        let speaker = self.label_map()[self.segments[idx].cluster];
        let relabel = self.changes();
        Update {
            segment_id: id,
            speaker,
            relabel,
        }
    }

    /// Change the speaker count or sensitivity mid-session; returns relabels.
    pub fn configure(&mut self, params: DiarizerParams) -> Vec<(u64, u32)> {
        self.params = params;
        if !self.segments.is_empty() {
            self.refine();
            self.merge_close();
        }
        self.changes()
    }

    fn consider_new_speaker(&mut self, idx: usize, best_sim: f32, duration_sec: f32) {
        let p = self.params;
        if duration_sec < p.min_found_sec || self.centroids.len() >= MAX_SPEAKERS {
            return;
        }
        let (novel, pair_threshold) = match self.within_stats() {
            Some((median, sigma)) => (
                best_sim < median - p.z_new * sigma,
                median - p.z_pair * sigma,
            ),
            None => (best_sim < p.fallback_new, p.fallback_new),
        };
        if !novel {
            return;
        }
        let unit = &self.segments[idx].unit;
        let mut members: Vec<usize> = self
            .pending
            .iter()
            .copied()
            .filter(|&j| dot(&self.segments[j].unit, unit) >= pair_threshold)
            .collect();
        self.pending.push(idx);
        if self.pending.len() > MAX_PENDING {
            self.pending.remove(0);
        }
        if !members.is_empty() {
            members.push(idx);
            self.open(&members);
        }
    }

    fn open(&mut self, members: &[usize]) {
        let mut sum = vec![0.0; self.segments[members[0]].unit.len()];
        for &m in members {
            let s = &self.segments[m];
            for (acc, u) in sum.iter_mut().zip(&s.unit) {
                *acc += u * s.weight;
            }
        }
        self.centroids.push(normalize(&sum));
        self.display.push(self.next_display);
        self.next_display += 1;
        self.pending.retain(|p| !members.contains(p));
    }

    /// Duration-weighted spherical k-means over the whole session, starting
    /// from the current centroids.
    fn refine(&mut self) {
        for _ in 0..REFINE_ITERS {
            self.assign_all();
            let dim = self.centroids[0].len();
            let mut sums = vec![vec![0.0f32; dim]; self.centroids.len()];
            let mut used = vec![false; self.centroids.len()];
            for s in &self.segments {
                used[s.cluster] = true;
                for (acc, u) in sums[s.cluster].iter_mut().zip(&s.unit) {
                    *acc += u * s.weight;
                }
            }
            let mut moved = false;
            for (j, sum) in sums.into_iter().enumerate() {
                if !used[j] {
                    continue; // an empty speaker keeps its place
                }
                let next = normalize(&sum);
                moved |= next
                    .iter()
                    .zip(&self.centroids[j])
                    .any(|(a, b)| (a - b).abs() > 1e-5);
                self.centroids[j] = next;
            }
            if !moved {
                break;
            }
        }
        self.assign_all();
    }

    fn assign_all(&mut self) {
        for s in &mut self.segments {
            s.cluster = nearest(&self.centroids, &s.unit).0;
        }
    }

    /// Robust same-speaker similarity level of this session: median and
    /// MAD-based sigma of each utterance's similarity to its own centroid.
    fn within_stats(&self) -> Option<(f32, f32)> {
        if self.segments.len() < self.params.min_stats || self.centroids.is_empty() {
            return None;
        }
        let mut sims: Vec<f32> = self
            .segments
            .iter()
            .map(|s| dot(&s.unit, &self.centroids[s.cluster]))
            .collect();
        let median = median(&mut sims);
        let mut deviations: Vec<f32> = sims.iter().map(|v| (v - median).abs()).collect();
        let sigma = 1.4826 * self::median(&mut deviations) + 1e-3;
        Some((median, sigma))
    }

    /// Fold speakers whose centroids are as close as a typical utterance is
    /// to its own speaker — never below the user's count, if one is set.
    fn merge_close(&mut self) {
        let Some((median, sigma)) = self.within_stats() else {
            return;
        };
        let floor = self.params.speakers.unwrap_or(1).max(1);
        while self.centroids.len() > floor {
            let (i, j, sim) = self.closest_pair();
            if sim < median - self.params.z_merge * sigma {
                return;
            }
            self.merge(i, j);
            self.refine();
        }
    }

    /// Label shown for each centroid. With a known count, clusters are
    /// grouped into that many labels by Ward cost (cheap to join: small
    /// clusters, and close ones), so a stranger's lines fold into whoever
    /// they sound most like instead of costing a real speaker their label.
    /// Labels are numbered 1..N in order of each group's first appearance.
    fn label_map(&self) -> Vec<u32> {
        let n = self.centroids.len();
        let mut groups: Vec<Vec<usize>> = (0..n).map(|j| vec![j]).collect();
        if let Some(k) = self.params.speakers.map(|k| k.max(1)) {
            if n > k {
                let mut weight = vec![0.0f32; n];
                for s in &self.segments {
                    weight[s.cluster] += s.weight;
                }
                let mut vectors: Vec<Vec<f32>> = (0..n)
                    .map(|j| self.centroids[j].iter().map(|x| x * weight[j]).collect())
                    .collect();
                while groups.len() > k {
                    let mut best = (f32::INFINITY, 0, 1);
                    for a in 0..groups.len() {
                        for b in a + 1..groups.len() {
                            let similarity = dot(&normalize(&vectors[a]), &normalize(&vectors[b]));
                            let pair = weight[a] * weight[b] / (weight[a] + weight[b] + 1e-9);
                            let cost = pair * (1.0 - similarity);
                            if cost < best.0 {
                                best = (cost, a, b);
                            }
                        }
                    }
                    let (_, a, b) = best;
                    let moved = groups.remove(b);
                    groups[a].extend(moved);
                    weight[a] += weight.remove(b);
                    let v = vectors.remove(b);
                    for (acc, x) in vectors[a].iter_mut().zip(v) {
                        *acc += x;
                    }
                }
            }
        }
        let firsts: Vec<u32> = groups
            .iter()
            .map(|g| g.iter().map(|&j| self.display[j]).min().unwrap_or(0))
            .collect();
        let mut order = firsts.clone();
        order.sort_unstable();
        let mut map = vec![0u32; n];
        for (g, first) in groups.iter().zip(&firsts) {
            let label = 1 + order.iter().position(|x| x == first).unwrap_or(0) as u32;
            for &j in g {
                map[j] = label;
            }
        }
        map
    }

    #[cfg(test)]
    fn current_labels(&self) -> Vec<u32> {
        let map = self.label_map();
        self.segments.iter().map(|s| map[s.cluster]).collect()
    }

    fn closest_pair(&self) -> (usize, usize, f32) {
        let mut best = (0, 1, f32::NEG_INFINITY);
        for i in 0..self.centroids.len() {
            for j in i + 1..self.centroids.len() {
                let sim = dot(&self.centroids[i], &self.centroids[j]);
                if sim > best.2 {
                    best = (i, j, sim);
                }
            }
        }
        best
    }

    /// Fold centroid `a` and `b` together; the lower speaker number survives.
    fn merge(&mut self, a: usize, b: usize) {
        let (keep, drop) = if self.display[a] < self.display[b] {
            (a, b)
        } else {
            (b, a)
        };
        for s in &mut self.segments {
            if s.cluster == drop {
                s.cluster = keep;
            }
            if s.cluster > drop {
                s.cluster -= 1;
            }
        }
        self.centroids.remove(drop);
        self.display.remove(drop);
    }

    /// Labels that differ from what was last reported (the newest segment is
    /// reported through `Update::speaker`, not here).
    fn changes(&mut self) -> Vec<(u64, u32)> {
        let map = self.label_map();
        let mut out = Vec::new();
        for (i, s) in self.segments.iter().enumerate() {
            let now = map[s.cluster];
            match self.reported.get_mut(i) {
                Some(last) if *last != now => {
                    *last = now;
                    out.push((s.id, now));
                }
                Some(_) => {}
                None => self.reported.push(now),
            }
        }
        out
    }
}

fn nearest(centroids: &[Vec<f32>], unit: &[f32]) -> (usize, f32) {
    centroids
        .iter()
        .enumerate()
        .map(|(j, c)| (j, dot(c, unit)))
        .fold((0, f32::NEG_INFINITY), |best, cur| {
            if cur.1 > best.1 {
                cur
            } else {
                best
            }
        })
}

/// Median like numpy's: mean of the two middle values for an even count.
fn median(values: &mut [f32]) -> f32 {
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn normalize(a: &[f32]) -> Vec<f32> {
    let n = dot(a, a).sqrt().max(1e-9);
    a.iter().map(|x| x / n).collect()
}

#[cfg(test)]
mod tests;
