//! Music-reactivity maps (Spectrum, Aurora): deterministic fixtures through the real analyzer, plus hand-built
//! feature streams for the semantics that need exact inputs.

use super::fluid_tests::{SR, fx, hats, kick, pad, run};
use super::*;
use crate::sim::Tick;
use mg_dsp::synth;

const DT: f32 = 1.0 / 60.0;
const G: usize = mg_dsp::GROUPS;
/// Aurora front origin before any onset.
fn rest() -> f32 {
    fold_front(0.35)
}

struct Out {
    s: SpectrumOut,
    a: AuroraOut,
    event: bool,
}

/// Drives both maps from sim ticks as the mapper does: an event is a tick with an onset past the 0.12 s refractory.
fn drive(ticks: &[Tick]) -> Vec<Out> {
    let (mut s, mut a) = (SpectrumMap::new(), AuroraMap::new());
    let mut since = 10.0f32;
    let mut out = Vec::new();
    for t in ticks {
        since += DT;
        let ev = (t.onsets > 0 && since >= 0.12 && !t.frame.silent).then(|| {
            since = 0.0;
            t.onset_strength
        });
        let (g, gm) = (t.frame.group_fast, t.frame.group_medium);
        out.push(Out {
            s: s.update(&t.music, (&g, &gm), t.frame.silent, ev, DT),
            a: a.update(&t.music, (&g, &gm), t.frame.silent, ev, DT),
            event: ev.is_some(),
        });
    }
    out
}

fn flash_of(o: &SpectrumOut) -> f32 {
    o.layers.flash.iter().sum()
}

fn at_db(mut x: Vec<f32>, db: f32) -> Vec<f32> {
    let g = 10f32.powf(db / 20.0) / synth::rms(&x).max(1e-9);
    x.iter_mut().for_each(|v| *v *= g);
    x
}

fn env_sum(o: &SpectrumOut) -> f32 {
    o.layers.haze + o.layers.glow + o.layers.swell
}

fn tail_mean(o: &[Out], secs: f32, f: impl Fn(&SpectrumOut) -> f32) -> f32 {
    let n = (secs * 60.0) as usize;
    o[o.len() - n..].iter().map(|o| f(&o.s)).sum::<f32>() / n as f32
}

/// A steady, loud, song-relative-high feature set.
fn steady() -> MusicFeatures {
    MusicFeatures {
        agc: [0.8; G],
        level: 0.8,
        centroid: 0.5,
        calm: 0.5,
        ..MusicFeatures::default()
    }
}

fn feed(s: &mut SpectrumMap, m: &MusicFeatures, silent: bool, secs: f32) -> Vec<SpectrumOut> {
    (0..(secs * 60.0) as usize)
        .map(|_| s.update(m, &[0.5; G], silent, None, DT))
        .collect()
}

#[test]
fn a_sustained_energetic_pad_creates_zero_events_and_zero_transients() {
    let o = drive(&run(&pad(12.0), 60.0));
    assert_eq!(o.iter().filter(|o| o.event).count(), 0, "pad has no onsets");
    assert!(o.iter().all(|o| flash_of(&o.s) == 0.0));
    assert!(o.iter().all(|o| o.s.layers.ring_size == [0.0; 2]));
    assert!(
        tail_mean(&o, 2.0, env_sum) > 0.05,
        "the sustained layers carry the pad"
    );
    assert!(o.iter().all(|o| o.a.front_x0 == rest()));
}

#[test]
fn transients_exist_only_after_a_detected_onset() {
    let o = drive(&run(&kick(8.0), 60.0));
    assert!(o.iter().filter(|o| o.event).count() >= 8);
    let mut last_event = f32::NEG_INFINITY;
    for (i, o) in o.iter().enumerate() {
        let t = i as f32 * DT;
        if o.event {
            last_event = t;
        }
        if flash_of(&o.s) > 0.01 {
            assert!(t - last_event < 0.9, "flash at {t} without a recent onset");
        }
        assert!(flash_of(&o.s) <= 0.6 + 1e-6);
    }
    // the first onsets fall in the tracker's seed window and are blocked by design; judge the settled ones
    let peak = o[120..].iter().map(|o| flash_of(&o.s)).fold(0.0, f32::max);
    assert!(peak > 0.05, "a kick flashes: {peak}");
}

#[test]
fn the_pulse_has_a_15_ms_attack_and_a_180_ms_decay() {
    let mut p = Pulse::default();
    p.fire(0.6);
    let mut t = 0.0f32;
    while p.rising {
        p.step(0.001);
        t += 0.001;
    }
    assert!((t - 0.015).abs() < 0.002, "attack {t}");
    for _ in 0..180 {
        p.step(0.001);
    }
    assert!(
        (p.v / 0.6 - (-1.0f32).exp()).abs() < 0.01,
        "one tau: {}",
        p.v / 0.6
    );
}

#[test]
fn bass_hits_flash_bass_and_hats_flash_treble() {
    let k = drive(&run(&kick(8.0), 60.0));
    let h = drive(&run(&hats(8.0), 60.0));
    let peak = |o: &[Out], c: usize| o.iter().map(|o| o.s.layers.flash[c]).fold(0.0, f32::max);
    eprintln!(
        "REACT identity: kick flash b/m/t {:.2}/{:.2}/{:.2}  hats {:.2}/{:.2}/{:.2}",
        peak(&k, 0),
        peak(&k, 1),
        peak(&k, 2),
        peak(&h, 0),
        peak(&h, 1),
        peak(&h, 2)
    );
    assert!(peak(&k, 0) > 2.0 * peak(&k, 2), "kick is bass");
    assert!(peak(&h, 2) > 2.0 * peak(&h, 0), "hats are treble");
}

#[test]
fn steady_noise_has_no_periodic_transient_and_a_slow_noise_layer() {
    let x = at_db(synth::noise(5, 1.0, SR as usize * 40), -18.0);
    let o = drive(&run(&x, 60.0));
    let o = &o[600..]; // after the warm-up
    assert_eq!(
        o.iter().filter(|o| o.event).count(),
        0,
        "steady noise is not an onset"
    );
    let series: Vec<f32> = o.iter().map(|o| flash_of(&o.s)).collect();
    let mean = series.iter().sum::<f32>() / series.len() as f32;
    let var: f32 = series.iter().map(|v| (v - mean).powi(2)).sum();
    for lag in 6..120 {
        let ac: f32 = series
            .iter()
            .zip(&series[lag..])
            .map(|(a, b)| (a - mean) * (b - mean))
            .sum();
        let r = if var > 1e-9 { ac / var } else { 0.0 };
        assert!(r < 0.1, "autocorrelation {r} at lag {lag}");
    }
    // the sustained (noise) layers move far slower than the weakest visible onset pulse (0.05 / 15 ms = 3.3 per s; it is the bound asserted below)
    let max_slope = o
        .windows(2)
        .map(|w| (env_sum(&w[1].s) - env_sum(&w[0].s)).abs() / DT)
        .fold(0.0, f32::max);
    eprintln!(
        "REACT noise: layer max slope {max_slope:.3}/s, events {}",
        o.iter().filter(|o| o.event).count()
    );
    assert!(
        max_slope < 0.05 / PULSE_ATTACK_S,
        "noise layer slope {max_slope}"
    );
}

#[test]
fn absolute_loudness_orders_the_layers() {
    let mean_layers = |db: f32| {
        let x = at_db(synth::noise(5, 1.0, SR as usize * 12), db);
        tail_mean(&drive(&run(&x, 60.0)), 4.0, env_sum)
    };
    let (q, m, l) = (mean_layers(-30.0), mean_layers(-18.0), mean_layers(-6.0));
    eprintln!(
        "REACT loudness -30/-18/-6 dBFS: {q:.4} {m:.4} {l:.4} (ratio {:.2})",
        l / q
    );
    assert!(q < m && m < l, "strictly ordered: {q} {m} {l}");
    assert!(l >= 2.0 * q, "ratio {}", l / q);
}

#[test]
fn calm_scales_motion_only_and_build_lifts_after_the_ceiling() {
    let run_with = |calm: f32, build: f32| {
        let mut s = SpectrumMap::new();
        let m = MusicFeatures {
            calm,
            build,
            ..steady()
        };
        *feed(&mut s, &m, false, 30.0).last().unwrap()
    };
    let (calm, busy) = (run_with(1.0, 0.0), run_with(0.0, 0.0));
    assert!((calm.motion - 0.6).abs() < 0.01 && (busy.motion - 1.0).abs() < 0.01);
    assert_eq!(
        calm.layers.haze, busy.layers.haze,
        "calm never changes amplitude"
    );
    assert_eq!(calm.layers.glow, busy.layers.glow);
    assert_eq!(calm.layers.swell, busy.layers.swell);
    let built = run_with(0.0, 1.0);
    assert!(
        (built.layers.haze / busy.layers.haze - 1.15).abs() < 0.01,
        "build +15 %"
    );
    assert!((built.layers.glow / busy.layers.glow - 1.15).abs() < 0.01);
    assert_eq!(
        built.layers.swell, busy.layers.swell,
        "build lifts glow and haze only"
    );
}

#[test]
fn silence_fades_to_idle_and_resume_recovers_without_overshoot_or_flash() {
    let m = steady();
    let mut s = SpectrumMap::new();
    feed(&mut s, &m, false, 8.0);
    let steady_out = *feed(&mut s, &m, false, 1.0).last().unwrap();
    assert!(env_sum(&steady_out) > 0.1);
    // silence: idle (<= 20 % of steady) by 3 s
    let off = feed(&mut s, &MusicFeatures::default(), true, 4.0);
    assert!(
        env_sum(&off[179]) < 0.2 * env_sum(&steady_out),
        "3 s: {} vs {}",
        env_sum(&off[179]),
        env_sum(&steady_out)
    );
    // resume: the first onset after silence is at most half gain
    let first = s.update(&m, &[0.9, 0.9, 0.1, 0.1, 0.1, 0.1], false, Some(1.0), DT);
    assert!(
        flash_of(&first) <= 0.5 * 0.6 * level_ceil(m.level) + 1e-4,
        "first onset {}",
        flash_of(&first)
    );
    // steady again: within +-10 % by 1.5 s after the resume, never above the steady value
    let back = feed(&mut s, &m, false, 1.5);
    let r = |i: usize| env_sum(&back[i]) / env_sum(&steady_out);
    eprintln!("REACT recovery: 1.0 s {:.3}, 1.5 s {:.3}", r(59), r(88));
    assert!((r(88) - 1.0).abs() <= 0.10, "1.5 s after resume: {}", r(88));
    assert!(
        back.iter()
            .all(|o| env_sum(o) <= env_sum(&steady_out) * 1.0001),
        "no overshoot"
    );
}

#[test]
fn the_seed_window_blocks_every_transient() {
    let mut s = SpectrumMap::new();
    let m = MusicFeatures {
        seeding: true,
        accent: [0.5; G],
        ..steady()
    };
    for _ in 0..30 {
        let o = s.update(&m, &[0.9; G], false, Some(1.0), DT);
        assert_eq!(flash_of(&o), 0.0);
        assert_eq!(o.layers.ring_size, [0.0; 2]);
    }
    let mut a = AuroraMap::new();
    let x0 = a.update(&m, &[0.9; G], false, None, DT).front_x0;
    assert_eq!(a.update(&m, &[0.9; G], false, Some(1.0), DT).front_x0, x0);
}

#[test]
fn ring_size_follows_the_accent_between_015_and_045() {
    for (accent, want) in [(0.0, 0.15), (0.175, 0.30), (0.35, 0.45), (5.0, 0.45)] {
        let mut s = SpectrumMap::new();
        let m = MusicFeatures {
            accent: [accent; G],
            ..steady()
        };
        feed(&mut s, &m, false, 3.0);
        let o = s.update(&m, &[0.9, 0.9, 0.0, 0.0, 0.0, 0.0], false, Some(0.8), DT);
        assert!(
            (o.layers.ring_size[0] - want).abs() < 1e-4,
            "{accent}: {}",
            o.layers.ring_size[0]
        );
    }
}

#[test]
fn the_centroid_tint_is_slow_bounded_and_ignores_onsets() {
    let mut s = SpectrumMap::new();
    let mut prev = 0.0f32;
    let mut m = MusicFeatures {
        centroid: 1.0,
        ..steady()
    };
    let mut max_slew = 0.0f32;
    for i in 0..(60 * 60) {
        let ev = (i % 7 == 0).then_some(1.0);
        let o = s.update(&m, &[0.9; G], false, ev, DT);
        max_slew = max_slew.max(((o.layers.hue - prev) / DT).abs());
        assert!(
            o.layers.hue.abs() <= 10.0f32.to_radians() + 1e-6
                && o.layers.bright.abs() <= 0.06 + 1e-6
        );
        prev = o.layers.hue;
    }
    assert!(
        max_slew <= 1.0f32.to_radians() + 1e-4,
        "slew {max_slew} rad/s"
    );
    assert!(prev > 8.0f32.to_radians(), "tint reached {prev} after 60 s");
    m.centroid = 0.0;
    let o = s.update(&m, &[0.9; G], false, None, DT);
    assert!((o.layers.hue - prev).abs() <= 1.0f32.to_radians() * DT + 1e-6);
}

#[test]
fn the_maps_are_deterministic_and_finite_for_hostile_input() {
    let t = run(&fx("demo", 8.0), 60.0);
    let (a, b) = (drive(&t), drive(&t));
    assert!(a.iter().zip(&b).all(|(x, y)| x.s == y.s && x.a == y.a));
    let (mut s, mut au) = (SpectrumMap::new(), AuroraMap::new());
    let m = MusicFeatures {
        agc: [f32::NAN; G],
        accent: [f32::INFINITY; G],
        level: f32::NAN,
        centroid: f32::INFINITY,
        calm: -3.0,
        build: 9e9,
        ..MusicFeatures::default()
    };
    for dt in [0.0, 1e-9, 0.016, 0.25] {
        let g = [f32::NAN; G];
        let o = s.update(&m, &g, false, Some(f32::NAN), dt);
        let u = au.update(&m, &g, false, Some(f32::INFINITY), dt);
        let l = o.layers;
        let all = [
            l.haze, l.glow, l.swell, l.bar_lift, l.hue, l.bright, o.motion, u.rate, u.shimmer,
            u.front_x0,
        ]
        .into_iter()
        .chain(l.flash)
        .chain(l.ring_size);
        assert!(all.into_iter().all(f32::is_finite), "dt {dt}");
        assert!(l.haze <= 1.0 && l.glow <= 1.0 && l.swell <= 1.0);
        assert!((0.15..=0.85).contains(&u.front_x0));
    }
}

#[test]
fn aurora_front_moves_only_on_bass_onsets_by_at_most_008_eased_over_0_3_s() {
    let k = drive(&run(&kick(8.0), 60.0));
    let h = drive(&run(&hats(8.0), 60.0));
    assert!(
        h.iter().all(|o| o.a.front_x0 == rest()),
        "hats never move the front"
    );
    assert!(
        k.iter().filter(|o| o.a.front_x0 != rest()).count() > 60,
        "kicks do"
    );
    let step = |o: &[Out]| {
        o.windows(2)
            .map(|w| (w[1].a.front_x0 - w[0].a.front_x0).abs())
            .fold(0.0, f32::max)
    };
    // one 0.08 jump eased with tau 0.1 s: the first tick moves 0.08 x (1 - e^(-dt/tau)); jumps 0.12 s apart never stack
    assert!(
        step(&k) <= 0.08 * (1.0 - (-DT / AURORA_FRONT_TAU_S).exp()) * 1.5 + 1e-4,
        "step {}",
        step(&k)
    );
    let (mut a, m, g) = (AuroraMap::new(), steady(), [0.9, 0.9, 0.0, 0.0, 0.0, 0.0]);
    a.update(&m, &g, false, Some(1.0), DT);
    for _ in 0..17 {
        a.update(&m, &g, false, None, DT);
    }
    let x = a.update(&m, &g, false, None, DT).front_x0;
    assert!((x - rest() - 0.08).abs() < 0.08 * 0.06, "settled at {x}");
}

#[test]
fn aurora_flow_follows_level_and_calm_and_shimmer_follows_the_mid_band() {
    let flow = |level: f32, calm: f32| {
        let mut a = AuroraMap::new();
        let m = MusicFeatures {
            level,
            calm,
            ..steady()
        };
        let mut last = AuroraOut::default();
        for _ in 0..600 {
            last = a.update(&m, &[0.5; G], false, None, DT);
        }
        last
    };
    assert!(
        flow(0.9, 0.0).rate > flow(0.5, 0.0).rate,
        "louder flows faster"
    );
    assert!(
        (flow(0.8, 1.0).rate / flow(0.8, 0.0).rate - 0.6).abs() < 1e-4,
        "calm: 0.6x"
    );
    let sh = |agc: [f32; G]| {
        let mut a = AuroraMap::new();
        let m = MusicFeatures { agc, ..steady() };
        let mut last = AuroraOut::default();
        for _ in 0..300 {
            last = a.update(&m, &[0.5; G], false, None, DT);
        }
        last.shimmer
    };
    assert!(
        sh([0.0, 0.0, 0.9, 0.9, 0.0, 0.0]) > 0.1,
        "mid agc drives the shimmer"
    );
    assert_eq!(
        sh([0.9, 0.9, 0.0, 0.0, 0.9, 0.9]),
        0.0,
        "bass and treble do not"
    );
}

/// Finding (M3): the Orb mapping reads the AudioFrame's `group_medium`, `energy` and the onset rings only. It does not
/// read `MusicFeatures` (`SceneMapper::music` is read by Fluid and Focus). Orb is deliberately left unchanged.
#[test]
fn orb_output_does_not_depend_on_music_features() {
    let f = AudioFrame {
        silent: false,
        band_count: mg_dsp::MAX_BANDS,
        rms_db: -14.0,
        group_medium: [0.2, 0.6, 0.5, 0.4, 0.3, 0.2],
        energy: 0.6,
        ..AudioFrame::default()
    };
    let orb = |m: &MusicFeatures| {
        let mut map = SceneMapper::new(MapTuning::default());
        let mut last = SceneParams::default();
        for _ in 0..240 {
            map.observe_music(m, true);
            last = map.update(
                &Input {
                    frame: &f,
                    onsets: 0,
                    onset_strength: 0.0,
                    fresh: true,
                    mode: SceneMode::Live,
                },
                DT,
            );
        }
        (last.orb_band, last.orb_flow)
    };
    let loud = MusicFeatures {
        agc: [1.0; G],
        level: 1.0,
        calm: 0.0,
        build: 1.0,
        ..MusicFeatures::default()
    };
    assert_eq!(orb(&loud), orb(&MusicFeatures::default()));
}

fn run_mix(x: &[f32], mix: f32) -> Vec<Tick> {
    let tune = MapTuning {
        music_mix: mix,
        ..MapTuning::default()
    };
    crate::sim::Sim::new(SR, 60.0, tune).run(x)
}

/// music_mix scales Spectrum / Aurora only: Orb (bands, flow, ripples) is identical at every mix, mix 0 has no music
/// layer at all, and every packed value is finite at an intermediate mix.
#[test]
fn music_mix_never_touches_orb_and_zero_means_no_layers() {
    let x = fx("demo", 8.0);
    let (a, b, h) = (run_mix(&x, 0.0), run_mix(&x, 1.0), run_mix(&x, 0.5));
    for ((a, b), h) in a.iter().zip(&b).zip(&h) {
        assert_eq!(a.params.orb_band, b.params.orb_band);
        assert_eq!(a.params.orb_flow, b.params.orb_flow);
        assert_eq!(
            a.params.rings, b.params.rings,
            "the legacy rings are shared with Orb"
        );
        assert_eq!(
            a.params.react,
            mg_gfx::scene::React::default(),
            "mix 0: no music layer"
        );
        assert!(
            h.params
                .pack((64, 64))
                .chunks_exact(4)
                .all(|c| { f32::from_ne_bytes([c[0], c[1], c[2], c[3]]).is_finite() })
        );
    }
    let on = b
        .iter()
        .any(|t| t.params.react != mg_gfx::scene::React::default());
    assert!(on, "mix 1 produces music layers");
    // bar heights are driven by the raw bands only: identical at every mix
    assert!(
        a.iter()
            .zip(&b)
            .all(|(a, b)| a.params.bars == b.params.bars && a.params.peaks == b.params.peaks)
    );
}

/// CPU-side impulse-to-tick offset of the transient channel (analysis window + mapper; no capture buffer, GPU or
/// display): a kick on top of a steady pad, first tick whose flash exceeds 0.05, per sample rate.
#[test]
fn a_kick_flashes_within_three_ticks_at_every_rate() {
    for sr in [44_100u32, 48_000, 96_000] {
        let sec = |s: f32| (s * sr as f32) as usize;
        let mut x = crate::sim::fixture("pad", sr).unwrap();
        x.truncate(sec(6.0));
        let at = sec(4.0);
        for (i, v) in synth::kick_train(120.0, 1.0, 0.8, sr)
            .0
            .iter()
            .skip(sec(0.25))
            .enumerate()
        {
            if at + i < x.len() {
                x[at + i] += v; // a single kick (the train starts 0.25 s in; the second one is dropped by the 0.3 s window below)
            }
        }
        x.truncate(at + sec(0.4));
        let t = crate::sim::Sim::new(sr, 60.0, MapTuning::default()).run(&x);
        let impulse_tick = (at as f32 / sr as f32 * 60.0) as usize;
        assert!(
            t[..impulse_tick]
                .iter()
                .all(|k| k.params.react.flash == [0.0; 3]),
            "{sr}: nothing before the kick"
        );
        let first = t
            .iter()
            .position(|k| k.params.react.flash.iter().sum::<f32>() > 0.05)
            .expect("a flash");
        eprintln!(
            "REACT {sr} Hz kick -> flash: {} ticks ({:.1} ms of tick time), CPU only",
            first - impulse_tick,
            (first - impulse_tick) as f32 * 1000.0 / 60.0
        );
        assert!(
            first >= impulse_tick && first - impulse_tick <= 3,
            "{sr}: {} ticks",
            first - impulse_tick
        );
    }
}

/// After a silence the first flash is at most half gain and nothing flashes in the seed window.
#[test]
fn music_resumes_after_silence_without_a_flash() {
    let mut x = kick(5.0);
    x.extend(vec![0.0; SR as usize * 3]);
    let resume = x.len();
    x.extend(kick(5.0));
    let o = run(&x, 60.0);
    let r = resume * 60 / SR as usize;
    let steady = o[120..270]
        .iter()
        .map(|o| o.params.react.flash.iter().sum::<f32>())
        .fold(0.0, f32::max);
    assert!(steady > 0.2, "steady flash {steady}");
    // the seed window (0.5 s) plus the first onset at half gain
    let early = o[r..r + 100]
        .iter()
        .map(|o| o.params.react.flash.iter().sum::<f32>())
        .fold(0.0, f32::max);
    assert!(
        early > 0.02,
        "positive control: the first allowed onset after the seed window flashes ({early})"
    );
    assert!(
        early <= 0.5 * steady * 1.15,
        "resume flash {early} vs steady {steady}"
    );
    assert!(
        o[r..r + 27]
            .iter()
            .all(|o| o.params.react.flash.iter().sum::<f32>() == 0.0),
        "no flash in the seed window"
    );
}

/// Single kicks at jittered gaps (no common period) on top of silence.
fn jittered_kicks(shift_ticks: usize) -> Vec<f32> {
    let one: Vec<f32> = synth::kick_train(120.0, 0.6, 0.8, SR)
        .0
        .into_iter()
        .skip((0.25 * SR as f32) as usize)
        .take((0.3 * SR as f32) as usize)
        .collect();
    let tick = SR as usize / 60;
    let mut x = vec![0.0; shift_ticks * tick + SR as usize * 2];
    let mut t = 0.0f32;
    for gap in [
        0.0, 0.37, 0.61, 0.43, 0.89, 0.37, 0.61, 0.43, 0.89, 0.37, 0.61, 0.43,
    ] {
        t += gap;
        let at = shift_ticks * tick + SR as usize * 2 + (t * SR as f32) as usize;
        x.resize(at + one.len() + SR as usize / 2, 0.0);
        for (i, v) in one.iter().enumerate() {
            x[at + i] += v;
        }
    }
    x
}

fn flash_series(x: &[f32]) -> (Vec<f32>, Vec<usize>) {
    let t = run(x, 60.0);
    let spawns = (1..t.len())
        .filter(|&i| {
            t[i].params.rings[0][0] < 0.001
                && t[i].params.rings[0][1] > 0.0
                && t[i - 1].params.rings[0][0] > 0.01
        })
        .collect();
    (
        t.iter()
            .map(|k| k.params.react.flash.iter().sum::<f32>())
            .collect(),
        spawns,
    )
}

/// A hidden clock or tick counter would show as flash outside the onsets, as extra rising edges, or as a series that
/// changes when the same music starts later. The kick gaps are jittered, so nothing periodic can hide in the input.
#[test]
fn flash_has_no_hidden_clock_it_follows_the_onsets_and_is_shift_invariant() {
    let (f, spawns) = flash_series(&jittered_kicks(0));
    assert!(spawns.len() >= 8, "spawns {}", spawns.len());
    // (a) rising edges <-> onsets, and exactly 0 once an onset's decay is over
    let edges: Vec<usize> = (1..f.len()).filter(|&i| f[i] > f[i - 1] + 1e-6).collect();
    for &e in &edges {
        assert!(
            spawns.iter().any(|&s| e >= s && e <= s + 2),
            "rising edge at tick {e} without an onset"
        );
    }
    let mut clusters = 0;
    for w in edges.windows(2) {
        if w[1] > w[0] + 1 {
            clusters += 1;
        }
    }
    assert!(
        clusters < spawns.len(),
        "{clusters} edge clusters vs {} onsets",
        spawns.len()
    );
    for (i, v) in f.iter().enumerate() {
        let last = spawns
            .iter()
            .rev()
            .find(|&&s| s <= i)
            .map_or(f32::INFINITY, |&s| (i - s) as f32 * DT);
        if last > 1.7 {
            assert_eq!(
                *v, 0.0,
                "flash {v} at tick {i}, {last} s after the last onset"
            );
        }
    }
    // (b) the same music 16, 32, 48 ticks later (a multiple of the analysis hop pattern) gives the same series, shifted
    for k in [16usize, 32, 48] {
        let (g, _) = flash_series(&jittered_kicks(k));
        for i in 0..f.len().min(g.len() - k) {
            assert!(
                (g[i + k] - f[i]).abs() < 1e-4,
                "shift {k}: tick {i}: {} vs {}",
                g[i + k],
                f[i]
            );
        }
    }
}

fn steady_with(accent: [f32; G]) -> MusicFeatures {
    MusicFeatures { accent, ..steady() }
}

/// The class follows the onset's own rise, not the absolute level: a loud sustained bass under a hat is still treble.
#[test]
fn onsets_are_classed_by_their_own_rise() {
    let fire = |fast: [f32; G], medium: [f32; G]| {
        let mut s = SpectrumMap::new();
        let m = steady();
        feed(&mut s, &m, false, 3.0);
        s.update(&m, (&fast, &medium), false, Some(1.0), DT)
            .layers
            .flash
    };
    // a loud sustained bass (fast = medium) with a hat rising on top: treble, not bass
    let hat = fire(
        [0.9, 0.9, 0.2, 0.2, 0.8, 0.8],
        [0.9, 0.9, 0.2, 0.2, 0.1, 0.1],
    );
    assert!(
        hat[2] > 0.0 && hat[0] == 0.0,
        "hat over a loud bass: {hat:?}"
    );
    // the same sustained bass with a kick rising: bass
    let kick = fire(
        [0.97, 0.97, 0.2, 0.2, 0.1, 0.1],
        [0.4, 0.4, 0.2, 0.2, 0.1, 0.1],
    );
    assert!(
        kick[0] > 0.0 && kick[2] == 0.0,
        "kick over a loud bass: {kick:?}"
    );
    // nothing rising: the absolute levels decide (the previous behaviour)
    let flat = fire(
        [0.9, 0.9, 0.2, 0.2, 0.1, 0.1],
        [0.9, 0.9, 0.2, 0.2, 0.1, 0.1],
    );
    assert!(flat[0] > 0.0, "{flat:?}");
}

/// Cap flashes and the floor bloom start at most once per 0.34 s (rings keep the 0.12 s refractory).
#[test]
fn flash_starts_are_rate_limited() {
    let mut s = SpectrumMap::new();
    let m = steady_with([0.4; G]);
    feed(&mut s, &m, false, 3.0);
    let (mut starts, mut prev) = (0, 0.0f32);
    let mut rings = Vec::new();
    for i in 0..90 {
        let ev = (i % 9 == 0).then_some(1.0); // an onset every 0.15 s for 1.5 s
        let o = s.update(&m, &[0.9, 0.9, 0.0, 0.0, 0.0, 0.0], false, ev, DT);
        let f = flash_of(&o);
        starts += usize::from(f > prev + 1e-6 && prev < 0.5 * f);
        prev = f;
        rings.push(o.layers.ring_size[0]);
    }
    assert!(starts <= 5, "{starts} flash starts in 1.5 s");
    assert!(
        rings.iter().all(|r| *r > 0.0),
        "every ring still gets its size"
    );
}

/// Reduced motion: no flash, no floor bloom, no shimmer; the sustained layers stay.
#[test]
fn reduced_motion_turns_flash_bloom_and_shimmer_off() {
    let mut map = SceneMapper::new(MapTuning::default());
    let live = AudioFrame {
        silent: false,
        band_count: mg_dsp::MAX_BANDS,
        rms_db: -12.0,
        group_fast: [0.9, 0.9, 0.5, 0.5, 0.1, 0.1],
        group_medium: [0.5; G],
        energy: 0.7,
        ..AudioFrame::default()
    };
    let m = steady_with([0.4; G]);
    let run_map = |map: &mut SceneMapper| {
        let (mut flash, mut shimmer, mut haze) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..300 {
            map.observe_music(&m, true);
            let p = map.update(
                &Input {
                    frame: &live,
                    onsets: u32::from(i % 30 == 0 && i > 60),
                    onset_strength: 0.9,
                    fresh: true,
                    mode: SceneMode::Live,
                },
                DT,
            );
            flash = flash.max(p.react.flash.iter().sum());
            shimmer = shimmer.max(p.react.shimmer);
            haze = haze.max(p.react.haze);
        }
        (flash, shimmer, haze)
    };
    let (f, s, h) = run_map(&mut map);
    assert!(f > 0.1 && s > 0.05 && h > 0.05, "normal: {f} {s} {h}");
    let mut red = SceneMapper::new(MapTuning::default());
    red.set_reduced_motion(true);
    let (f, s, h) = run_map(&mut red);
    assert!(f == 0.0 && s == 0.0 && h > 0.05, "reduced: {f} {s} {h}");
}
