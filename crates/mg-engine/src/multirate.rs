//! BG1: the deterministic fixtures at 44.1, 48 and 96 kHz. The thresholds are the 48 kHz ones, unchanged
//! (copied from the sim.rs / scene_map.rs tests); a rate that fails is an analyser or mapper finding, never
//! a reason to loosen a threshold. Synthetic input only: real-music validation stays with the owner.

use crate::scene_map::MapTuning;
use crate::sim::{Sim, Tick, fixture};
use mg_dsp::synth;
use mg_gfx::scene::SceneParams;

const RATES: [u32; 3] = [44_100, 48_000, 96_000];

fn run(sr: u32, x: &[f32]) -> Vec<Tick> {
    Sim::new(sr, 60.0, MapTuning::default()).run(x)
}

fn sec(sr: u32, s: f32) -> usize {
    (s * sr as f32) as usize
}

fn mean(p: &SceneParams, r: std::ops::Range<usize>) -> f32 {
    p.bars[r.clone()].iter().sum::<f32>() / r.len() as f32
}

fn peak_slot(p: &SceneParams) -> usize {
    (48..96)
        .fold(
            (48, 0.0),
            |m, i| if p.bars[i] > m.1 { (i, p.bars[i]) } else { m },
        )
        .0
}

/// Mean of a fluid emitter-0 strength (the leak-gated bass level) over the last 4 s.
fn bass_emit(sr: u32, x: &[f32]) -> f32 {
    let t = run(sr, x);
    let tail = &t[t.len() - 240..];
    tail.iter().map(|k| k.params.fluid.emit[0][2]).sum::<f32>() / tail.len() as f32
}

#[test]
fn tones_light_different_places_at_every_rate() {
    for sr in RATES {
        let at = |f: f32| {
            run(sr, &synth::sine(f, 0.5, sr, sec(sr, 2.0)))
                .last()
                .unwrap()
                .params
                .clone()
        };
        let (b, m, t) = (at(80.0), at(1000.0), at(9000.0));
        let centre = |p: &SceneParams| mean(p, 40..56);
        let edges = |p: &SceneParams| (mean(p, 0..16) + mean(p, 80..96)) / 2.0;
        eprintln!(
            "BG1 {sr} tones: bass c{:.2} e{:.2} | treble c{:.2} e{:.2} | peaks {} {} {}",
            centre(&b),
            edges(&b),
            centre(&t),
            edges(&t),
            peak_slot(&b),
            peak_slot(&m),
            peak_slot(&t)
        );
        assert!(centre(&b) > 0.5 && edges(&b) < 0.15, "{sr} bass");
        assert!(
            edges(&t) > centre(&t) + 0.04 && edges(&t) > 0.04,
            "{sr} treble"
        );
        assert!(
            peak_slot(&b) < peak_slot(&m) && peak_slot(&m) < peak_slot(&t),
            "{sr} order"
        );
    }
}

#[test]
fn the_sweep_moves_outward_at_every_rate() {
    for sr in RATES {
        let t = run(sr, &synth::sweep(50.0, 12_000.0, 0.5, sr, sec(sr, 6.0)));
        let (a, b, c) = (
            peak_slot(&t[60].params),
            peak_slot(&t[180].params),
            peak_slot(&t[340].params),
        );
        eprintln!("BG1 {sr} sweep peaks {a} {b} {c}");
        assert!(a + 8 < b && b + 8 < c, "{sr}: {a} {b} {c}");
    }
}

#[test]
fn kick_rings_match_real_onsets_at_every_rate() {
    for sr in RATES {
        let (x, kicks) = synth::kick_train(120.0, 10.0, 0.8, sr);
        let t = run(sr, &x);
        let spawns: Vec<f32> = t
            .windows(2)
            .filter(|w| {
                w[1].params.rings[0][0] < 0.001
                    && w[1].params.rings[0][1] > 0.0
                    && w[0].params.rings[0][0] > 0.01
            })
            .map(|w| w[1].t)
            .collect();
        let near = |s: f32| kicks.iter().any(|&k| s >= k && s <= k + 0.15);
        let matched = kicks
            .iter()
            .filter(|&&k| spawns.iter().any(|&s| s >= k && s <= k + 0.15))
            .count();
        let extra = spawns.iter().filter(|&&s| !near(s)).count();
        eprintln!(
            "BG1 {sr} kicks matched {matched}/{} extra {extra}",
            kicks.len()
        );
        assert!(matched * 100 >= kicks.len() * 85, "{sr} matched {matched}");
        assert!(extra <= 2, "{sr} false rings {extra}");
        assert!(spawns.windows(2).all(|w| w[1] - w[0] >= 0.11), "{sr}");
        assert!(
            t.iter()
                .all(|k| k.params.rings.iter().all(|r| r[1] <= 0.25))
        );
    }
}

/// Impulse (50 ms noise burst after 2 s of silence) -> first tick with a ring amplitude: the analyser + mapper
/// latency in render ticks (deterministic; CPU side only; no GPU, display or capture-buffer time).
fn impulse_ticks(sr: u32) -> (f32, usize) {
    let mut x = vec![0.0; sec(sr, 2.0)];
    let at = x.len();
    x.extend(synth::noise(8, 0.9, sec(sr, 0.05)));
    x.extend(vec![0.0; sec(sr, 1.0)]);
    let t = run(sr, &x);
    let t_event = at as f32 / sr as f32;
    let first = t
        .iter()
        .position(|k| k.params.rings[0][1] > 0.0)
        .expect("a ring appeared");
    assert!(
        t[..first].iter().all(|k| k.params.rings[0][1] == 0.0),
        "{sr}: nothing before the impulse"
    );
    (t[first].t - t_event, first - (t_event * 60.0) as usize)
}

#[test]
fn an_impulse_after_silence_is_seen_within_100ms_at_every_rate() {
    for sr in RATES {
        let (secs, ticks) = impulse_ticks(sr);
        eprintln!(
            "BG1 {sr} impulse -> ring: {:.1} ms = {ticks} ticks at 60 fps",
            secs * 1000.0
        );
        assert!((0.0..0.1).contains(&secs), "{sr}: latency {secs}");
    }
}

#[test]
fn loudness_is_ordered_and_silence_stays_flat_at_every_rate() {
    for sr in RATES {
        let m = |amp: f32| {
            let t = run(sr, &synth::noise(4, amp, sec(sr, 8.0)));
            mean(&t.last().unwrap().params, 0..96)
        };
        let (quiet, loud) = (m(0.02), m(0.6));
        eprintln!("BG1 {sr} noise mean bars quiet {quiet:.3} loud {loud:.3}");
        assert!(loud > quiet + 0.1 && quiet > 0.02, "{sr}");
        let s = run(sr, &vec![0.0; sec(sr, 6.0)]);
        assert!(
            s[240..]
                .iter()
                .all(|k| k.params.bars.iter().all(|&b| b == 0.0)
                    && k.params.rings.iter().all(|r| r[1] == 0.0)),
            "{sr} silence"
        );
    }
}

#[test]
fn stop_decays_and_resume_recovers_at_every_rate() {
    for sr in RATES {
        let mut x = synth::sine(200.0, 0.5, sr, sec(sr, 3.0));
        x.extend(vec![0.0; sec(sr, 10.0)]);
        x.extend(synth::sine(200.0, 0.5, sr, sec(sr, 2.0)));
        let t = run(sr, &x);
        let at = |s: f32| &t[(s * 60.0) as usize].params;
        let tallest = |p: &SceneParams| p.bars.iter().cloned().fold(0.0, f32::max);
        assert!(tallest(at(2.9)) > 0.4, "{sr}");
        assert!(at(4.8).bars.iter().all(|&b| b < 0.05), "{sr} gone");
        assert!(at(13.0).energy < 0.3 && at(13.0).glow < 0.3, "{sr} settled");
        assert!(tallest(&t.last().unwrap().params) > 0.4, "{sr} resumes");
    }
}

#[test]
fn music_features_keep_their_character_at_every_rate() {
    for sr in RATES {
        let tail = |name: &str, f: &dyn Fn(&mg_dsp::features::MusicFeatures) -> f32| {
            let x = fixture(name, sr).unwrap();
            let t = run(sr, &x[..sec(sr, 6.0).min(x.len())]);
            assert!(t.iter().all(|k| f(&k.music).is_finite()));
            t[t.len() - 60..].iter().map(|k| f(&k.music)).sum::<f32>() / 60.0
        };
        let (dk, dm) = (
            tail("kick", &|m| m.onset_density),
            tail("mid", &|m| m.onset_density),
        );
        let (ck, cm) = (tail("kick", &|m| m.crest_db), tail("mid", &|m| m.crest_db));
        let (ak, am) = (tail("kick", &|m| m.calm), tail("mid", &|m| m.calm));
        eprintln!(
            "BG1 {sr} features density {dk:.2}/{dm:.2} crest {ck:.1}/{cm:.1} calm {ak:.2}/{am:.2}"
        );
        assert!(dk > dm + 0.5 && ck > cm + 3.0 && am > ak + 0.3, "{sr}");
        assert!(tail("silence", &|m| m.calm) > 0.9 && tail("silence", &|m| m.level) == 0.0);
    }
}

/// The Fluid bass-leak gate (Hann skirt bound) needs the FFT bin width, which changes with the rate.
#[test]
fn the_bass_gate_holds_at_every_rate() {
    for sr in RATES {
        let tone = |f: f32, a: f32| synth::sine(f, a, sr, sec(sr, 8.0));
        let mix = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x + y).collect::<Vec<f32>>();
        let pad = bass_emit(sr, &fixture("pad", sr).unwrap()[..sec(sr, 8.0)]);
        assert!(pad <= 0.05, "{sr} pad {pad}");
        let mut row = format!("BG1 {sr} bass-gate pad {pad:.3}");
        for f in [262.0, 270.0, 280.0, 300.0] {
            let b = bass_emit(sr, &tone(f, 0.4));
            row += &format!(" lone{f} {b:.3}");
            assert!(b <= 0.05, "{sr} lone {f} Hz: {b}");
        }
        for f in [100.0, 150.0, 200.0] {
            let b = bass_emit(sr, &tone(f, 0.4));
            row += &format!(" bass{f} {b:.3}");
            assert!(b > 0.3, "{sr} {f} Hz is bass: {b}");
        }
        let alone = tone(80.0, 0.4 * 10f32.powf(-12.0 / 20.0));
        let (a, k) = (
            bass_emit(sr, &alone),
            bass_emit(sr, &mix(&alone, &tone(350.0, 0.4))),
        );
        row += &format!(" 80Hz-12dB alone {a:.3} under350 {k:.3}");
        eprintln!("{row}");
        assert!(a > 0.3 && k >= 0.5 * a, "{sr}: {a} {k}");
    }
}
