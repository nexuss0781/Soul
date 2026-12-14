use soul_model::meta_cognition::detector::{Detector, DetectorError::*, Windowed};
fn noise(s: &mut u64) -> f64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
    (*s >> 11) as f64 / (1u64 << 52) as f64 - 1.
}
fn oracle(p: &[f64], w: usize) -> f64 {
    let t = p.len() - 1;
    (t.saturating_sub(w)..t)
        .map(|i| {
            let d = p[t] - p[i];
            d * d / (2 * (t - i)) as f64
        })
        .fold(0., f64::max)
}
fn compare_oracle() -> (usize, f64) {
    let mut decisions = 0;
    let mut worst = 0_f64;
    for kind in 0..9 {
        for h in [0.25, 1., 8., 16.] {
            let mut d = Detector::new(h).unwrap();
            let mut s = 123;
            let mut p = vec![0.];
            for t in 1..=480 {
                let u = noise(&mut s);
                let x = match kind {
                    0 => u + 0.2,
                    1 => u,
                    2 => (u * std::f64::consts::FRAC_PI_2).tan(),
                    3 => 0.,
                    4 => {
                        if t > 240 {
                            1.
                        } else {
                            0.
                        }
                    }
                    5 => {
                        if t % 71 == 0 {
                            10.
                        } else {
                            0.
                        }
                    }
                    6 => (t % 7) as f64 - 3.,
                    7 => u - 0.2,
                    _ => u * 20.,
                };
                p.push(p[t - 1] + x);
                let want = oracle(&p, t);
                assert_eq!(d.push(x).unwrap(), want >= h, "{kind} {t} {h}");
                let b = exact(&mut d);
                decisions += 1;
                worst = worst.max((want - b.statistic).abs());
                assert!((want - b.statistic).abs() <= 1e-15);
                assert_eq!(want, (p[t] - p[b.tau]).powi(2) / (2 * (t - b.tau)) as f64);
            }
        }
    }
    (decisions, worst)
}
#[test]
fn g51_alarm() {
    let (n, _) = compare_oracle();
    assert_eq!(n, 17280);
    println!("G5.1: 0/{n} mismatches");
}
#[test]
fn g52_maximum() {
    let (n, worst) = compare_oracle();
    println!("G5.2: worst absolute error {worst} across {n} queries");
}
#[test]
fn g53_localiser() {
    let mut seed = 45;
    let mut hits = 0;
    for trial in 0..120 {
        let mut d = Detector::new(8.).unwrap();
        let change = 100 + trial;
        let mut p = 0.;
        let mut before = 0.;
        let mut fired = false;
        for t in 1..=change + 60 {
            let residual = if t <= change {
                0.
            } else {
                (if trial % 2 == 0 { 1. } else { -1. }) + noise(&mut seed) * 0.25
            };
            p += residual;
            if t == change {
                before = p;
            }
            if d.push(residual).unwrap() {
                assert!(t > change && (p - before).powi(2) >= 16. * (t - change) as f64);
                assert_eq!(exact(&mut d).tau, change);
                fired = true;
            }
        }
        hits += usize::from(fired);
    }
    println!("G5.3: {hits}/120");
    assert_eq!(hits, 120);
}
#[test]
fn g57_window() {
    let mut s = 42;
    let mut captures = 0;
    for _ in 0..200 {
        let mut w = Windowed::new(8., 400, 0.5).unwrap();
        let mut p = vec![0.];
        let mut captured = false;
        for t in 1..=440 {
            let x = if t <= 400 {
                0.
            } else {
                1. + noise(&mut s) * 0.2
            };
            p.push(x + p[t - 1]);
            let (alarm, b) = w.push(x).unwrap();
            assert_eq!(b.statistic, oracle(&p, 400));
            captured |= alarm;
        }
        captures += usize::from(captured);
    }
    println!("G5.7: {captures}/200 captured");
    assert!(captures >= 198);
}
#[test]
fn g54() {
    let mut s = 1;
    let mut d = Detector::new(12.).unwrap();
    let (mut a, mut b) = (0, 0);
    let mut base = (0, 0);
    for t in 1..=16000 {
        d.push(0.02 + noise(&mut s) * 1.73).unwrap();
        exact(&mut d);
        a += d.alarm_visits;
        b += d.maximum_visits;
        if t == 1000 {
            base = (a, b)
        }
        if [1000, 2000, 4000, 8000, 16000].contains(&t) {
            println!("{t}: {} {}", a as f64 / t as f64, b as f64 / t as f64);
        }
    }
    assert!(a <= 48 * base.0 && b <= 32 * base.1);
}
#[test]
fn g55_negative_only() {
    assert!(Detector::new(2.).unwrap().push(-2.).unwrap());
    println!("G5.5: branch B fires at equality, A empty");
}
#[test]
fn g56_unbounded() {
    let mut d = Detector::new(6.5).unwrap();
    for t in 1..=20000 {
        assert_eq!(d.push(if t > 1000 { 1. } else { 0. }).unwrap(), t >= 1013);
    }
    assert_eq!(exact(&mut d).tau, 1000);
    println!("G5.6: first alarm 1013, tau=1000 at 20000");
}
#[test]
fn g59_window_floor() {
    assert!(matches!(Windowed::new(8., 8, 0.1), Err(WindowTooSmall)));
    println!("G5.9: WindowTooSmall");
}
#[test]
fn g510_refusals() {
    assert!(matches!(Windowed::new(8., 8, 0.1), Err(WindowTooSmall)));
    for h in [0., -1., f64::NAN] {
        assert!(matches!(Detector::new(h), Err(ThresholdInvalid)));
    }
    let mut d = Detector::new(8.).unwrap();
    assert_eq!(d.maximum(), Err(EmptySeries));
    assert_eq!(d.push(f64::NAN), Err(NotMonotonePrefix));
    d.push(f64::MAX).unwrap();
    assert_eq!(d.push(f64::MAX), Err(NotMonotonePrefix));
    println!("G5.10: 4/4 errors");
}

use soul_model::meta_cognition::detector::{ExactMaximum, Peak};
fn exact(d: &mut Detector) -> Peak {
    match d.maximum().unwrap() {
        ExactMaximum::Exact(p) => p,
        result => panic!("unexpected {result:?}"),
    }
}
fn family(n: usize) -> Vec<f64> {
    (0..=n)
        .map(|i| (n as f64).sqrt() - ((n - i) as f64).sqrt())
        .collect()
}
#[test]
fn g512_budget() {
    for n in [16384usize, 262144] {
        let mut d = Detector::new(0.25).unwrap();
        let p = family(n);
        for w in p.windows(2) {
            d.push(w[1] - w[0]).unwrap();
        }
        let ExactMaximum::Capped { bound, ops } = d.maximum().unwrap() else {
            panic!("expected budget exhaustion")
        };
        let cap = (64 * n.ilog2() as usize * n.ilog2() as usize).max(n / 8);
        let truth = oracle(&p, n);
        assert_eq!(ops, cap);
        assert_eq!(ops, d.maximum_visits);
        assert!(bound <= truth);
        assert!(
            p[..n]
                .iter()
                .enumerate()
                .any(|(i, &v)| (p[n] - v).powi(2) / (2 * (n - i)) as f64 == bound)
        );
        println!("G5.12 T={n} ops={ops} cap={cap} bound={bound} true={truth}");
    }
}
#[test]
fn g513_alarm_independent() {
    let n = 16384;
    let p = family(n);
    for h in [0.25, 0.75] {
        let mut d = Detector::new(h).unwrap();
        // On this convex prefix curve the oldest suffix maximises the score:
        // S_t(i)=(t-i)/(2*(sqrt(n-i)+sqrt(n-t))^2) increases with t-i.
        for (i, w) in p.windows(2).enumerate() {
            let alarm = d.push(w[1] - w[0]).unwrap();
            assert_eq!(alarm, w[1] * w[1] / (2 * (i + 1)) as f64 >= h);
        }
        assert!(matches!(d.maximum(), Ok(ExactMaximum::Capped { .. })));
        assert_eq!(d.push(0.).unwrap(), h < 0.5);
        println!(
            "G5.13 h={h} {} exact alarm decisions including post-cap",
            n + 1
        );
    }
}
