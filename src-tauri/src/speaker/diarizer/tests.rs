//! Tests for the session diarizer (synthetic voices, plus an optional
//! cross-check against the Python prototype on real sessions).

use super::*;
use std::collections::{HashMap, HashSet};

const DIM: usize = 16;

/// Deterministic noisy "utterances" around fixed voice directions. Noise
/// varies per utterance (clean and muddy lines, cos ≈ 0.6–0.95 to the
/// voice), which is what gives real sessions their spread.
struct Voices {
    seed: u64,
    bases: Vec<Vec<f32>>,
}

impl Voices {
    fn new(n: usize) -> Self {
        // Voice i leans on axis i, with a shared component so voices are
        // correlated (cos ≈ 0.2), as real speaker embeddings are.
        let bases = (0..n)
            .map(|i| {
                let mut v = vec![0.0; DIM];
                v[DIM - 1] = 0.45;
                v[i] = 1.0;
                normalize(&v)
            })
            .collect();
        Self {
            seed: 0x9E37_79B9_7F4A_7C15,
            bases,
        }
    }

    fn gaussian(&mut self) -> f32 {
        let mut uniform = || {
            self.seed ^= self.seed << 13;
            self.seed ^= self.seed >> 7;
            self.seed ^= self.seed << 17;
            ((self.seed >> 11) as f64 / (1u64 << 53) as f64).max(1e-12)
        };
        let (u1, u2) = (uniform(), uniform());
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }

    fn utterance(&mut self, voice: usize) -> Vec<f32> {
        let level = 0.08 + 0.22 * (self.gaussian().abs().min(2.0) / 2.0);
        let mut v = self.bases[voice].clone();
        for x in v.iter_mut() {
            *x += level * self.gaussian();
        }
        normalize(&v)
    }
}

/// Feed a script of voices; returns the final label per utterance.
fn run(d: &mut SessionDiarizer, voices: &mut Voices, script: &[usize]) -> Vec<u32> {
    let mut labels: HashMap<u64, u32> = HashMap::new();
    let mut order = Vec::new();
    for &v in script {
        let up = d.add(&voices.utterance(v), 3.0);
        labels.insert(up.segment_id, up.speaker);
        for (id, spk) in up.relabel {
            assert!(labels.contains_key(&id), "relabel for an unknown segment");
            labels.insert(id, spk);
        }
        order.push(up.segment_id);
    }
    order.iter().map(|id| labels[id]).collect()
}

/// Fraction of utterances labelled consistently with the truth, under a
/// greedy 1:1 mapping of labels to true voices (largest overlaps first).
fn agreement<T: Copy + Eq + std::hash::Hash>(truth: &[T], labels: &[u32]) -> f32 {
    let mut counts: HashMap<(T, u32), usize> = HashMap::new();
    for (&t, &l) in truth.iter().zip(labels) {
        *counts.entry((t, l)).or_default() += 1;
    }
    let mut pairs: Vec<_> = counts.into_iter().collect();
    pairs.sort_by_key(|p| std::cmp::Reverse(p.1));
    let (mut used_t, mut used_l, mut ok) = (HashSet::new(), HashSet::new(), 0);
    for ((t, l), n) in pairs {
        if !used_t.contains(&t) && !used_l.contains(&l) {
            used_t.insert(t);
            used_l.insert(l);
            ok += n;
        }
    }
    ok as f32 / truth.len() as f32
}

/// Turn-taking script: voices take turns of 1, 2, 3, 1, 2, 3… utterances.
fn alternating(n: usize, voices: usize) -> Vec<usize> {
    let (mut out, mut voice, mut run) = (Vec::new(), 0, 1);
    while out.len() < n {
        out.extend(std::iter::repeat_n(voice, run.min(n - out.len())));
        voice = (voice + 1) % voices;
        run = run % 3 + 1;
    }
    out
}

#[test]
fn two_people_talking_get_two_labels() {
    let mut d = SessionDiarizer::new(DiarizerParams::default());
    let script = alternating(40, 2);
    let labels = run(&mut d, &mut Voices::new(2), &script);
    let distinct: HashSet<_> = labels.iter().collect();
    assert_eq!(distinct.len(), 2, "labels {labels:?}");
    assert!(agreement(&script, &labels) >= 0.95, "labels {labels:?}");
}

#[test]
fn one_person_stays_one_speaker() {
    let mut d = SessionDiarizer::new(DiarizerParams::default());
    let labels = run(&mut d, &mut Voices::new(1), &[0; 40]);
    let distinct: HashSet<_> = labels.iter().collect();
    assert_eq!(distinct.len(), 1, "one voice split into {distinct:?}");
}

#[test]
fn known_count_is_never_exceeded() {
    let mut d = SessionDiarizer::new(DiarizerParams::new(Sensitivity::High, Some(2)));
    let labels = run(&mut d, &mut Voices::new(4), &alternating(60, 4));
    let distinct: HashSet<_> = labels.iter().collect();
    assert!(distinct.len() <= 2, "showed {distinct:?} with a count of 2");
}

#[test]
fn three_voices_found_without_a_count() {
    let mut d = SessionDiarizer::new(DiarizerParams::default());
    let script = alternating(60, 3);
    let labels = run(&mut d, &mut Voices::new(3), &script);
    assert_eq!(
        labels.iter().collect::<HashSet<_>>().len(),
        3,
        "labels {labels:?}"
    );
    assert!(agreement(&script, &labels) >= 0.9);
}

#[test]
fn early_lines_are_corrected_once_the_second_voice_is_known() {
    let mut d = SessionDiarizer::new(DiarizerParams::default());
    let mut voices = Voices::new(2);
    // The second voice's first lines can only be labelled speaker 1 (no
    // one else exists yet); once a later line confirms the new voice, the
    // earlier ones must be relabelled rather than left wrong. (If the
    // first voice had said just one line, the second would simply take
    // over speaker 1 — consistent labels, other numbering.)
    for _ in 0..3 {
        assert_eq!(d.add(&voices.utterance(0), 3.0).speaker, 1);
    }
    let mut labels: HashMap<u64, u32> = HashMap::new();
    let mut b_ids = Vec::new();
    let add =
        |d: &mut SessionDiarizer, voices: &mut Voices, v: usize, labels: &mut HashMap<u64, u32>| {
            let up = d.add(&voices.utterance(v), 3.0);
            labels.insert(up.segment_id, up.speaker);
            labels.extend(up.relabel);
            up.segment_id
        };
    for _ in 0..3 {
        b_ids.push(add(&mut d, &mut voices, 1, &mut labels));
    }
    let first_b = b_ids[0];
    assert_eq!(
        labels[&first_b], 1,
        "before the second voice exists its line reads as speaker 1"
    );
    // The conversation goes on; the early line must end up relabelled.
    for v in alternating(20, 2) {
        let id = add(&mut d, &mut voices, v, &mut labels);
        if v == 1 {
            b_ids.push(id);
        }
    }
    assert!(
        b_ids.iter().all(|id| labels[id] == 2),
        "lines of the second voice left on speaker 1: {labels:?}"
    );
}

#[test]
fn lowering_the_count_merges_speakers_and_reports_it() {
    let mut d = SessionDiarizer::new(DiarizerParams::default());
    let labels = run(&mut d, &mut Voices::new(3), &alternating(45, 3));
    assert_eq!(labels.iter().collect::<HashSet<_>>().len(), 3);
    let relabel = d.configure(DiarizerParams::new(Sensitivity::Medium, Some(2)));
    assert!(
        !relabel.is_empty(),
        "grouping must relabel the folded speaker's lines"
    );
    let shown: HashSet<u32> = d.current_labels().into_iter().collect();
    assert_eq!(
        shown,
        HashSet::from([1, 2]),
        "labels after count=2: {shown:?}"
    );
    assert!(
        relabel.iter().all(|(_, spk)| shown.contains(spk)),
        "relabel to a label no longer shown"
    );
    // Back to estimating: the three voices are three labels again.
    d.configure(DiarizerParams::default());
    assert_eq!(
        d.current_labels().into_iter().collect::<HashSet<_>>().len(),
        3
    );
}

#[test]
fn a_stranger_heard_first_does_not_take_a_seat() {
    // count = 2; a recording notice (someone else, 12s) opens the session,
    // then the two real people talk. The second real person must still
    // get a label of their own.
    let mut d = SessionDiarizer::new(DiarizerParams::new(Sensitivity::Medium, Some(2)));
    let mut voices = Voices::new(3);
    let stranger = d.add(&voices.utterance(2), 12.0);
    let mut script = vec![0, 0, 0];
    script.extend(alternating(40, 2));
    let labels = run(&mut d, &mut voices, &script);
    assert!(agreement(&script, &labels) >= 0.9, "labels {labels:?}");
    let shown: HashSet<u32> = d.current_labels().into_iter().collect();
    assert_eq!(
        shown,
        HashSet::from([1, 2]),
        "count=2 must show labels 1 and 2 only"
    );
    let _ = stranger;
}

#[test]
fn labels_are_numbered_without_gaps() {
    let mut d = SessionDiarizer::new(DiarizerParams::default());
    let labels = run(&mut d, &mut Voices::new(3), &alternating(45, 3));
    let mut shown: Vec<u32> = labels
        .into_iter()
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    shown.sort_unstable();
    assert_eq!(shown, vec![1, 2, 3]);
}

#[test]
fn stable_speakers_do_not_flicker() {
    let mut d = SessionDiarizer::new(DiarizerParams::default());
    let mut voices = Voices::new(2);
    run(&mut d, &mut voices, &alternating(30, 2));
    let mut flips = 0;
    for v in alternating(20, 2) {
        flips += d.add(&voices.utterance(v), 3.0).relabel.len();
    }
    assert!(
        flips <= 2,
        "{flips} old lines changed label on settled data"
    );
}

#[test]
fn short_lines_cannot_open_a_speaker() {
    let mut d = SessionDiarizer::new(DiarizerParams::default());
    let mut voices = Voices::new(2);
    for _ in 0..8 {
        d.add(&voices.utterance(0), 3.0);
    }
    for _ in 0..6 {
        assert_eq!(d.add(&voices.utterance(1), 1.0).speaker, 1);
    }
    assert_eq!(d.centroids.len(), 1);
}

#[test]
fn median_matches_numpy() {
    assert_eq!(median(&mut [3.0, 1.0, 2.0]), 2.0);
    assert_eq!(median(&mut [4.0, 1.0, 2.0, 3.0]), 2.5);
}

/// Cross-check against the Python prototype on real embeddings, when a
/// fixture directory is provided (DIAR_FIXTURES): each JSON file holds
/// `emb`, `dur` and the prototype's final `labels`.
#[test]
fn matches_prototype_on_real_sessions_if_fixtures_given() {
    let Ok(dir) = std::env::var("DIAR_FIXTURES") else {
        return;
    };
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .collect();
    files.sort();
    for path in files
        .into_iter()
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
    {
        let fx: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let k = fx["k"].as_u64().map(|k| k as usize);
        let mut d = SessionDiarizer::new(DiarizerParams::new(Sensitivity::Medium, k));
        let mut labels: HashMap<u64, u32> = HashMap::new();
        let mut ids = Vec::new();
        for (e, dur) in fx["emb"]
            .as_array()
            .unwrap()
            .iter()
            .zip(fx["dur"].as_array().unwrap())
        {
            let emb: Vec<f32> = e
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            let up = d.add(&emb, dur.as_f64().unwrap() as f32);
            labels.insert(up.segment_id, up.speaker);
            labels.extend(up.relabel);
            ids.push(up.segment_id);
        }
        let ours: Vec<u32> = ids.iter().map(|id| labels[id]).collect();
        let theirs: Vec<u64> = fx["labels"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap())
            .collect();
        let agree = agreement(&theirs, &ours);
        eprintln!(
            "{}: agreement with prototype {:.1}%",
            path.display(),
            agree * 100.0
        );
        assert!(
            agree >= 0.97,
            "{} diverges from the prototype ({agree})",
            path.display()
        );
    }
}
