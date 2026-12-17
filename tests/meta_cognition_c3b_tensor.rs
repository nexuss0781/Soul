//! Executable conformance gates for the C3b tensor extension.

use soul_model::meta_cognition::{
    MetaError,
    tensor::{
        ChannelSample, Promote,
        gain::{ActiveBound, AdmittedGain, admit_gain},
        kernel::{contract_site_reference, kernel_invocations},
        mps::{MEMORY_BUDGET_BYTES, Mps, SiteTensor},
        should_promote,
    },
};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 53) as f64
    }
    fn signed(&mut self) -> f64 {
        2.0 * self.unit() - 1.0
    }
    fn normal(&mut self) -> f64 {
        (-2.0 * (1.0 - self.unit()).ln()).sqrt() * (std::f64::consts::TAU * self.unit()).cos()
    }
}

fn samples(rho: f64) -> Vec<ChannelSample> {
    let (same, different) = if rho == 0.2 {
        (3000, 2000)
    } else if rho == 0.4 {
        (3500, 1500)
    } else {
        (4000, 1000)
    };
    let mut out = Vec::with_capacity(10_000);
    out.extend((0..same).map(|_| ChannelSample {
        state: 0,
        outcomes: [0, 0],
    }));
    out.extend((0..same).map(|_| ChannelSample {
        state: 0,
        outcomes: [1, 1],
    }));
    out.extend((0..different).map(|_| ChannelSample {
        state: 0,
        outcomes: [0, 1],
    }));
    out.extend((0..different).map(|_| ChannelSample {
        state: 0,
        outcomes: [1, 0],
    }));
    out
}
fn independent_mi(s: &[ChannelSample]) -> f64 {
    let mut j = [[0.0_f64; 2]; 2];
    for x in s {
        j[x.outcomes[0] as usize][x.outcomes[1] as usize] += 1.0;
    }
    let n = s.len() as f64;
    let mut a = [0.0; 2];
    let mut b = [0.0; 2];
    for i in 0..2 {
        for k in 0..2 {
            a[i] += j[i][k] / n;
            b[k] += j[i][k] / n;
        }
    }
    let h = |p: &[f64]| {
        p.iter()
            .filter(|&&x| x > 0.0)
            .map(|&x| -x * x.ln())
            .sum::<f64>()
    };
    let both: Vec<f64> = j.iter().flatten().map(|x| x / n).collect();
    h(&a) + h(&b) - h(&both)
}
fn core(l: usize, p: usize, r: usize, rng: &mut Rng) -> SiteTensor {
    SiteTensor::new(l, p, r, (0..l * p * r).map(|_| rng.signed()).collect()).unwrap()
}
fn chain(bonds: &[usize], chi: usize, seed: u64) -> Mps {
    let mut rng = Rng(seed);
    let sites = (0..bonds.len() - 1)
        .map(|i| core(bonds[i], 2, bonds[i + 1], &mut rng))
        .collect();
    Mps::from_sites(sites, chi).unwrap()
}
fn collect_rust_sources(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            collect_rust_sources(&path, out)
        } else if path.extension().is_some_and(|x| x == "rs") {
            out.push(path)
        }
    }
}
fn equal_rows(k: usize, rng: &mut Rng, scale: f64) -> Vec<Vec<f64>> {
    (0..k)
        .map(|_| {
            let mut row: Vec<f64> = (0..k).map(|_| rng.normal() * scale).collect();
            let mean = row.iter().sum::<f64>() / k as f64;
            for x in &mut row {
                *x = *x - mean + 1.0 / k as f64;
            }
            row
        })
        .collect()
}

#[test]
fn g4_1_joint_kl_equals_conditional_mutual_information_and_is_positive() {
    let mut max_error = 0.0_f64;
    let mut min_kl = f64::INFINITY;
    for rho in [0.2, 0.4, 0.6] {
        let s = samples(rho);
        let result = should_promote(&s, 0.0);
        let kl = result.kl().unwrap();
        let mi = independent_mi(&s);
        let error = (kl - mi).abs();
        max_error = max_error.max(error);
        min_kl = min_kl.min(kl);
        println!("G4.1 rho={rho:.1}: KL={kl:.12}, I={mi:.12}, abs residual={error:.3e}");
        assert!(error <= 1e-6 && kl > 0.0);
        assert!(result.is_tensor());
    }
    println!("G4.1 maximum residual={max_error:.3e}, minimum positive value={min_kl:.12}");
}

#[test]
fn g4_2_recomputed_mps_schmidt_ranks_are_bounded_at_every_cut_n6() {
    let fixtures: [(usize, &[usize]); 3] = [
        (1, &[1, 1, 1, 1, 1, 1, 1]),
        (2, &[1, 2, 2, 2, 2, 2, 1]),
        (3, &[1, 2, 3, 3, 3, 2, 1]),
    ];
    for (chi, bonds) in fixtures {
        let m = chain(bonds, chi, 0xB00000 + chi as u64);
        assert_eq!(m.len(), 6);
        assert_eq!(m.rank_k().len(), 5);
        assert!(m.rank_k().iter().all(|&r| r <= chi));
        println!("G4.2 n=6 chi={chi}: ranks={:?}", m.rank_k());
    }
}

fn lp_vertices(a: &[Vec<f64>]) -> f64 {
    let k = a.len();
    let mut best = 0.0_f64;
    for i in 0..k {
        for j in 0..k {
            let row: Vec<f64> = (0..k).map(|c| a[i][c] - a[j][c]).collect();
            for mask in 0..(1usize << k) {
                let value = (0..k)
                    .filter(|c| (mask >> c) & 1 == 1)
                    .map(|c| row[c])
                    .sum::<f64>();
                best = best.max(value);
            }
        }
    }
    best
}
#[test]
fn g4_3_rho_matches_lp_and_positive_gain_uses_the_tighter_active_bound() {
    let mut rng = Rng(0xA43003);
    let mut worst = 0.0_f64;
    for _ in 0..20 {
        let k = 2 + (rng.next() as usize % 4);
        let a = equal_rows(k, &mut rng, 1.0);
        let rho = AdmittedGain::rho_star(&a).unwrap();
        let lp = lp_vertices(&a);
        worst = worst.max((rho - lp).abs());
        assert!((rho - lp).abs() <= 1e-15);
    }
    let mut p = vec![
        vec![0.79691806, 0.61176926, 0.63627581],
        vec![0.40577193, 0.98807274, 0.65111846],
        vec![0.78893051, 0.46178806, 0.79424456],
    ];
    let target = p
        .iter()
        .map(|r| r.iter().sum::<f64>())
        .fold(0.0_f64, f64::max);
    for row in &mut p {
        let correction = (target - row.iter().sum::<f64>()) / 3.0;
        for x in row {
            *x += correction;
        }
    }
    let admitted = admit_gain(p, true).unwrap();
    println!(
        "G4.3 LP max abs error={worst:.3e}; positive gain rho*={:.12}, Birkhoff={:.12}, active={:?}",
        admitted.rho_star,
        admitted.rho_birkhoff.unwrap(),
        admitted.active_bound
    );
    assert!(worst <= 1e-15);
    assert!(admitted.rho_birkhoff.unwrap() < admitted.rho_star);
    assert_eq!(admitted.active_bound, ActiveBound::Birkhoff);
}

#[derive(Clone, Copy)]
struct Rat {
    i: i128,
    d: i128,
}
impl Rat {
    fn new(mut i: i128, mut d: i128) -> Self {
        if d < 0 {
            i = -i;
            d = -d
        }
        let g = gcd(i.abs(), d);
        Self { i: i / g, d: d / g }
    }
    fn add(self, b: Self) -> Self {
        Self::new(self.i * b.d + b.i * self.d, self.d * b.d)
    }
    fn sub(self, b: Self) -> Self {
        Self::new(self.i * b.d - b.i * self.d, self.d * b.d)
    }
    fn mul(self, b: Self) -> Self {
        Self::new(self.i * b.i, self.d * b.d)
    }
    fn div2(self) -> Self {
        Self::new(self.i, self.d * 2)
    }
    fn abs(self) -> Self {
        Self::new(self.i.abs(), self.d)
    }
    fn le(self, b: Self) -> bool {
        self.i * b.d <= b.i * self.d
    }
    fn f(self) -> f64 {
        self.i as f64 / self.d as f64
    }
}
fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r
    }
    a.max(1)
}
fn rho_rat(a: &[[Rat; 2]; 2]) -> Rat {
    a[0][0]
        .sub(a[1][0])
        .abs()
        .add(a[0][1].sub(a[1][1]).abs())
        .div2()
}
fn mul_rat(a: [[Rat; 2]; 2], b: [[Rat; 2]; 2]) -> [[Rat; 2]; 2] {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][0].mul(b[0][j]).add(a[i][1].mul(b[1][j]))))
}
fn exact_submultiplicativity() -> f64 {
    let mut rng = Rng(0xE84404);
    let mut worst = 0.0_f64;
    for _ in 0..60 {
        let x = Rat::new((rng.next() % 17) as i128 - 8, 7);
        let y = Rat::new((rng.next() % 17) as i128 - 8, 7);
        let a = [[x, y], [y, x]];
        let r = rho_rat(&a);
        if r.i == 0 {
            continue;
        }
        let mut power = a;
        let mut bound = Rat::new(1, 1);
        for n in 1..=8 {
            if n > 1 {
                power = mul_rat(power, a)
            }
            bound = bound.mul(r);
            let actual = rho_rat(&power);
            assert!(actual.le(bound));
            worst = worst.max(actual.f() / bound.f());
        }
    }
    worst
}
#[test]
fn g4_4_diagonal_modulus_and_exact_rational_submultiplicativity() {
    let mut error = 0.0_f64;
    for l in [0.0_f64, 0.0951, 0.3, 0.5, 0.9, 1.0] {
        let a = vec![vec![1.0 - l, 0.0], vec![0.0, 1.0 - l]];
        error = error.max((AdmittedGain::rho_star(&a).unwrap() - (1.0 - l)).abs());
    }
    let ratio = exact_submultiplicativity();
    println!(
        "G4.4 diagonal max error={error:.3e}; exact rational worst ratio={ratio:.12} over 60 gains, n<=8"
    );
    assert!(error <= 1e-12);
    assert!(ratio <= 1.0 + 1e-15);
}

#[test]
fn g4_5_unsafe_operations_are_confined_to_the_kernel() {
    let kernel = include_str!("../src/meta_cognition/tensor/kernel.rs");
    let root = include_str!("../src/meta_cognition/mod.rs");
    assert!(root.contains("#![deny(unsafe_code)]"));
    assert!(kernel.contains("#[allow(unsafe_code)]"));
    let mut files = Vec::new();
    collect_rust_sources(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/meta_cognition"),
        &mut files,
    );
    let mut total = 0;
    for path in files {
        let src = std::fs::read_to_string(&path).unwrap();
        let hits = src.matches("unsafe {").count() + src.matches("unsafe fn").count();
        total += hits;
        if !path.ends_with("tensor/kernel.rs") {
            assert_eq!(hits, 0, "operation outside kernel: {}", path.display());
        }
    }
    assert_eq!(total, 1);
    println!(
        "G4.5 exactly {total} unsafe operation, confined to tensor/kernel.rs; root deny and kernel-local allow checked"
    );
}

#[test]
fn g4_6_kernel_matches_safe_reference_for_random_bonds_and_all_cuts() {
    let mut rng = Rng(0xB04606);
    let mut worst = 0.0_f64;
    let mut n = 0;
    for chi in 1..=5 {
        let bonds = if chi == 1 {
            vec![1, 1, 1, 1, 1, 1]
        } else {
            vec![1, chi, chi, chi, chi, 1]
        };
        let a = chain(&bonds, chi, rng.next());
        let b = chain(&bonds, chi, rng.next());
        let c = a.contract(&b).unwrap();
        for (i, (x, y)) in a.sites().iter().zip(b.sites()).enumerate() {
            let reference = contract_site_reference(x, y).unwrap();
            for (&u, &v) in c.sites()[i].values().iter().zip(reference.values()) {
                worst = worst.max((u - v).abs() / v.abs().max(1e-300));
                n += 1;
            }
        }
    }
    println!("G4.6 max relative error={worst:.3e}; comparisons={n}, chi=1..5, all sites");
    assert!(worst <= 1e-12);
}

#[test]
fn g4_7_bond_too_small_precedes_kernel_entry() {
    let sites = vec![
        core(1, 2, 3, &mut Rng(1)),
        core(3, 2, 3, &mut Rng(2)),
        core(3, 2, 3, &mut Rng(3)),
        core(3, 2, 1, &mut Rng(4)),
    ];
    let measured = Mps::from_sites(sites.clone(), 3).unwrap();
    assert_eq!(measured.rank_k().iter().copied().max(), Some(3));
    let before = kernel_invocations();
    assert_eq!(
        Mps::from_sites(sites, 2).unwrap_err(),
        MetaError::BondTooSmall
    );
    assert_eq!(kernel_invocations(), before);
    println!("G4.7 measured maximum rank=3, chi=2: BondTooSmall; kernel entries unchanged");
}
#[test]
fn g4_8_row_sum_spread_gate_is_refusal_grade() {
    assert_eq!(
        admit_gain(vec![vec![1.0, 0.0], vec![1e-9, 1.0]], true).unwrap_err(),
        MetaError::RowSumMismatch
    );
    let g = admit_gain(vec![vec![1.0, 0.0], vec![1e-13, 1.0]], true).unwrap();
    println!(
        "G4.8 spread 1e-9 refused; spread 1e-13 accepted (measured {:.3e})",
        g.row_sum_spread
    );
    assert!(g.row_sum_spread <= 1e-12);
}
#[test]
fn g4_9_expansion_is_declared_and_reported_at_reference_scale() {
    let mut rng = Rng(0xE94909);
    let mut count = 0;
    let total = 20_000;
    for _ in 0..total {
        let k = 2 + (rng.next() as usize % 4);
        let g = admit_gain(equal_rows(k, &mut rng, 1.5), true).unwrap();
        count += usize::from(g.gain_expanding);
        assert_eq!(g.gain_expanding, g.rho_star > 1.0);
    }
    let fraction = count as f64 / total as f64;
    println!("G4.9 expanding={count}/{total} ({fraction:.4}); reference=17426/20000 (0.8713)");
    assert!((0.75..=0.95).contains(&fraction));
}
#[test]
fn g4_10_birkhoff_is_not_a_general_modulus_for_nonpositive_gains() {
    let mut rng = Rng(0xB14010);
    let total = 400;
    let mut invalid = 0;
    for _ in 0..total {
        let k = 2 + (rng.next() as usize % 4);
        let mut g = equal_rows(k, &mut rng, 1.5);
        g[0][0] = -g[0][0].abs() - 0.1;
        let delta = (g[0].iter().sum::<f64>() - 1.0) / k as f64;
        for x in &mut g[0] {
            *x -= delta;
        }
        let a = admit_gain(g, true).unwrap();
        if a.rho_birkhoff.is_none() {
            invalid += 1;
            assert_eq!(a.active_bound, ActiveBound::Oscillation);
        }
    }
    let fraction = invalid as f64 / total as f64;
    println!(
        "G4.10 non-positive gains where Birkhoff is inadmissible={invalid}/{total} ({fraction:.3}), required>3%"
    );
    assert!(fraction > 0.03);
}
#[test]
fn g4_11_all_six_refusal_variants_are_reachable() {
    assert_eq!(
        Mps::from_sites(
            vec![
                core(1, 2, 3, &mut Rng(11)),
                core(3, 2, 3, &mut Rng(12)),
                core(3, 2, 3, &mut Rng(13)),
                core(3, 2, 1, &mut Rng(14))
            ],
            2
        )
        .unwrap_err(),
        MetaError::BondTooSmall
    );
    assert_eq!(
        SiteTensor::new(usize::MAX, 2, usize::MAX, vec![]).unwrap_err(),
        MetaError::MemoryBudget
    );
    assert_eq!(
        admit_gain(vec![vec![1.0, 0.0], vec![1e-8, 1.0]], true).unwrap_err(),
        MetaError::RowSumMismatch
    );
    let expanding = vec![vec![1.5, -0.5], vec![-0.5, 1.5]];
    assert_eq!(
        admit_gain(expanding, false).unwrap_err(),
        MetaError::ExpandingUndeclared
    );
    assert_eq!(
        admit_gain(vec![vec![f64::NAN, 0.0], vec![0.0, 1.0]], true).unwrap_err(),
        MetaError::NonFinite
    );
    assert_eq!(
        admit_gain(vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0]], true).unwrap_err(),
        MetaError::ReparameterisationFailure
    );
    let a = chain(&[1, 2, 1], 2, 77);
    let b = chain(&[1, 3, 1], 3, 78);
    assert_eq!(
        a.contract(&b).unwrap_err(),
        MetaError::ReparameterisationFailure
    );
    println!(
        "G4.11 triggered BondTooSmall, MemoryBudget, RowSumMismatch, ExpandingUndeclared, NonFinite, ReparameterisationFailure"
    );
}
#[test]
fn promotion_is_measured_and_unavailable_data_never_claims_vector_adequacy() {
    let independent = vec![
        ChannelSample {
            state: 0,
            outcomes: [0, 0],
        },
        ChannelSample {
            state: 0,
            outcomes: [0, 1],
        },
        ChannelSample {
            state: 0,
            outcomes: [1, 0],
        },
        ChannelSample {
            state: 0,
            outcomes: [1, 1],
        },
    ];
    let v = should_promote(&independent, 1e-8);
    assert!(matches!(v, Promote::Vector { .. }));
    assert_eq!(v.kl(), Some(0.0));
    let t = should_promote(&samples(0.6), 1e-8);
    assert!(matches!(t, Promote::Tensor { .. }));
    assert_eq!(should_promote(&[], 1e-8), Promote::Unavailable);
    println!(
        "promotion diagnostic independent KL={:.3e}; dependent KL={:.6}",
        v.kl().unwrap(),
        t.kl().unwrap()
    );
}
#[test]
fn tensor_memory_cap_is_one_gigabyte() {
    assert_eq!(MEMORY_BUDGET_BYTES, 1_000_000_000);
    assert_eq!(
        SiteTensor::new(usize::MAX, 2, 2, vec![]).unwrap_err(),
        MetaError::MemoryBudget
    );
    println!("MPS budget={MEMORY_BUDGET_BYTES} bytes; overflow-sized request refused");
}

#[test]
fn g4_12_tensor_use_graph_is_a_dag_and_rejects_a_synthetic_cycle() {
    use std::{
        collections::{BTreeSet, HashSet},
        path::Path,
    };

    fn split_use_tree(input: &str) -> Vec<String> {
        fn split_top_level(input: &str) -> Vec<&str> {
            let mut result = Vec::new();
            let mut depth = 0usize;
            let mut start = 0usize;
            for (index, ch) in input.char_indices() {
                match ch {
                    '{' => depth += 1,
                    '}' => depth -= 1,
                    ',' if depth == 0 => {
                        result.push(input[start..index].trim());
                        start = index + ch.len_utf8();
                    }
                    _ => {}
                }
            }
            let last = input[start..].trim();
            if !last.is_empty() {
                result.push(last);
            }
            result
        }

        fn expand(tree: &str, prefix: &str, result: &mut Vec<String>) {
            let tree = tree.trim();
            if let Some(open) = tree.find('{') {
                let close = tree.rfind('}').expect("balanced import tree");
                let mut next_prefix = tree[..open].trim().trim_end_matches(':').to_owned();
                if !prefix.is_empty() {
                    next_prefix = format!("{prefix}::{next_prefix}");
                }
                for child in split_top_level(&tree[open + 1..close]) {
                    expand(child, &next_prefix, result);
                }
            } else {
                let leaf = tree.split(" as ").next().unwrap_or(tree).trim();
                if leaf != "*" && !leaf.is_empty() {
                    result.push(if prefix.is_empty() {
                        leaf.to_owned()
                    } else {
                        format!("{prefix}::{leaf}")
                    });
                }
            }
        }

        let mut paths = Vec::new();
        expand(input.trim().trim_end_matches(';'), "", &mut paths);
        paths
    }

    fn has_cycle(edges: &[(String, String)]) -> bool {
        fn visit(
            node: &str,
            edges: &[(String, String)],
            active: &mut HashSet<String>,
            done: &mut HashSet<String>,
        ) -> bool {
            if done.contains(node) {
                return false;
            }
            if !active.insert(node.to_owned()) {
                return true;
            }
            for (_, target) in edges.iter().filter(|(source, _)| source == node) {
                if visit(target, edges, active, done) {
                    return true;
                }
            }
            active.remove(node);
            done.insert(node.to_owned());
            false
        }

        let nodes: HashSet<String> = edges
            .iter()
            .flat_map(|(source, target)| [source.clone(), target.clone()])
            .collect();
        let mut active = HashSet::new();
        let mut done = HashSet::new();
        nodes
            .iter()
            .any(|node| visit(node, edges, &mut active, &mut done))
    }

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/meta_cognition/tensor");
    let mut modules = BTreeSet::new();
    let mut files = Vec::new();
    fn walk(
        dir: &Path,
        root: &Path,
        modules: &mut BTreeSet<String>,
        files: &mut Vec<(String, String)>,
    ) {
        for entry in std::fs::read_dir(dir).expect("read tensor source directory") {
            let path = entry.expect("read tensor directory entry").path();
            if path.is_dir() {
                walk(&path, root, modules, files);
                continue;
            }
            if path.extension().and_then(|ext| ext.to_str()) != Some("rs") {
                continue;
            }
            let relative = path.strip_prefix(root).expect("file below tensor root");
            let mut parts: Vec<String> = relative
                .with_extension("")
                .components()
                .map(|part| part.as_os_str().to_string_lossy().into_owned())
                .collect();
            if parts.last().is_some_and(|part| part == "mod") {
                parts.pop();
            }
            let module = parts.join("::");
            modules.insert(module.clone());
            files.push((
                module,
                std::fs::read_to_string(path).expect("read tensor source"),
            ));
        }
    }
    walk(&root, &root, &mut modules, &mut files);
    // `types` is the only non-tensor module directly imported by tensor sources;
    // retain it as a sink so the extracted layout module's dependency is visible.
    modules.insert("types".to_owned());

    let mut edges = Vec::<(String, String)>::new();
    for (module, source) in files {
        let mut pending = String::new();
        for line in source.lines().map(str::trim) {
            let code = line.split("//").next().unwrap_or("").trim();
            if pending.is_empty() {
                if code.starts_with("use ") || code.starts_with("pub use ") {
                    pending.push_str(code);
                }
            } else {
                pending.push(' ');
                pending.push_str(code);
            }
            if !pending.is_empty() && pending.contains(';') {
                let statement = std::mem::take(&mut pending);
                let tree = statement
                    .strip_prefix("pub use ")
                    .or_else(|| statement.strip_prefix("use "))
                    .expect("recognized import declaration");
                for path in split_use_tree(tree) {
                    let mut segments: Vec<&str> = path.split("::").collect();
                    let mut resolved = if segments.first() == Some(&"super") {
                        segments.remove(0);
                        let mut parent: Vec<&str> = module.split("::").collect();
                        parent.pop();
                        while path.split("::").take_while(|s| *s == "super").count() > 1 {
                            if !parent.is_empty() {
                                parent.pop();
                            }
                            segments.remove(0);
                        }
                        parent.extend(segments);
                        parent.join("::")
                    } else if segments.starts_with(&["crate", "meta_cognition"]) {
                        segments.drain(..2);
                        if segments.first() == Some(&"tensor") {
                            segments.remove(0);
                        }
                        segments.join("::")
                    } else if segments.first() == Some(&"self") {
                        segments.remove(0);
                        if segments.is_empty() {
                            module.clone()
                        } else {
                            format!("{module}::{}", segments.join("::"))
                        }
                    } else {
                        continue;
                    };
                    // Imported item names are not modules; keep the longest actual
                    // module prefix, and ignore type imports outside this sub-tree.
                    while !resolved.is_empty() && !modules.contains(&resolved) {
                        if let Some((parent, _)) = resolved.rsplit_once("::") {
                            resolved = parent.to_owned();
                        } else {
                            break;
                        }
                    }
                    if modules.contains(&resolved) && resolved != module {
                        edges.push((module.clone(), resolved));
                    }
                }
            }
        }
        assert!(pending.is_empty(), "unterminated import in module {module}");
    }

    edges.sort();
    edges.dedup();
    assert!(
        !has_cycle(&edges),
        "tensor module dependency cycle: {edges:?}"
    );
    assert!(
        edges
            .iter()
            .any(|edge| edge == &("mps".to_owned(), "layout".to_owned())),
        "the `pub use` edge mps -> layout must be included: {edges:?}"
    );
    let synthetic = vec![
        ("a".to_owned(), "b".to_owned()),
        ("b".to_owned(), "a".to_owned()),
    ];
    assert!(
        has_cycle(&synthetic),
        "synthetic two-node cycle must be detected"
    );
    println!("G4.12 parsed use/pub use graph edges={edges:?}; acyclic; synthetic cycle rejected");
}
