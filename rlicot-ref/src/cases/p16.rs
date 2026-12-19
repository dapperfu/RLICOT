//! Comparison cases for port group p16 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use faer::linalg::solvers::Solve;
use rlicot::a::ag08::Equil;
use rlicot::t::tc01::Leri;
use rlicot::t::td03::{td03ad, RowCol};
use rlicot::t::td04::td04ad;

pub const CASES: &[Case] = &[
    Case { name: "td03ad", sizes: SIZES, tol_k: 2000.0, make: td03ad_make, rust: td03ad_rust, fortran: td03ad_fortran, clean: td03ad_clean, illegal: &[td03ad_bad], ..Case::DEFAULT },
    Case { name: "td04ad", sizes: SIZES, tol_k: 2000.0, make: td04ad_make, rust: td04ad_rust, fortran: td04ad_fortran, clean: td04ad_clean, illegal: &[td04ad_bad], ..Case::DEFAULT },
];

/// Bound on max(m, p); index entries stay in 2..=3 so N >= 2*porm and the
/// TB03AD staircase has at least two blocks (one block reads uninitialized data in the Fortran).
const SIZES: &[usize] = &[2, 4, 8];
/// Rank tolerance: the default N*EPS bound decides near-zero entries differently in the two
/// implementations (see the tb03ad case in p08.rs).
const TOL: f64 = 1e-10;
const ROWCOL: [(RowCol, u8); 2] = [(RowCol::Rows, b'R'), (RowCol::Columns, b'C')];
const LERI: [(Leri, u8); 2] = [(Leri::Left, b'L'), (Leri::Right, b'R')];
const EQUIL: [(Equil, u8); 2] = [(Equil::NoScale, b'N'), (Equil::Scale, b'S')];

/// Purpose: Replace the state-space outputs at `mats[base..]` (A, B, C) by the basis-free
/// Markov parameters C A^k B, k = 0..=nr, in the A slot, and empty B, C and `extra` more slots.
/// Rationale: TD03AY builds a companion form with exact zeros and ones; inside TB01UD/TB03AD
/// the Householder reflectors then act on columns whose subdiagonal part is pure rounding
/// noise, so Rust and Fortran pick state bases that differ by signs and permutations within
/// a staircase block. The realization is unique only up to similarity; nr, D, the Markov
/// parameters, INDEXP, P(s) and Q(s) are not, and are compared exactly as computed.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
fn markov_clean(pr: &mut Problem, base: usize, extra: usize) {
    let (a, b, c) = (pr.mats[base].clone(), pr.mats[base + 1].clone(), pr.mats[base + 2].clone());
    let nr = a.nrows();
    let mut ak_b = b.clone();
    let mut blocks = Vec::new();
    for _ in 0..=nr {
        blocks.push(&c * &ak_b);
        ak_b = &a * &ak_b;
    }
    pr.mats[base] = hstack(&blocks, c.nrows(), b.ncols());
    for k in 1..3 + extra {
        pr.mats[base + k] = Mat::zeros(0, 0);
    }
}

/// Purpose: Replace the P(s), Q(s) coefficient blocks by the transfer matrix they represent,
/// evaluated at two fixed points, and drop V(s).
/// Rationale: Rows of P(s) of equal degree are determined only up to a constant nonsingular
/// combination (TB03AD takes it from a QR of C1 and the staircase basis, see markov_clean), so
/// Rust and Fortran may return P and Q that differ by row signs and permutations while
/// inv(P) Q (or Q inv(P)) agree. The degree scaling diag(s^-indexp) cancels in that product.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
fn td03ad_clean(pr: &mut Problem) {
    let base = pr.mats.len() - 7;
    markov_clean(pr, base, 0);
    let (left, m, p) = (pr.ints[1] == 0, pr.ints[3] as usize, pr.ints[4] as usize);
    let porm = if left { p } else { m };
    let (pc, qc) = (pr.mats[base + 4].clone(), pr.mats[base + 5].clone());
    let kp = if porm == 0 { 0 } else { pc.ncols() / porm };
    let mut vals = Vec::new();
    for s in [1.37, -0.61] {
        let ph = Mat::from_fn(porm, porm, |i, j| (0..kp).map(|k| pc[(i, k * porm + j)] * f64::powi(s, -(k as i32))).sum::<f64>());
        let qh = Mat::from_fn(p, m, |i, j| (0..kp).map(|k| qc[(i, k * m + j)] * f64::powi(s, -(k as i32))).sum::<f64>());
        vals.push(if left { ph.partial_piv_lu().solve(&qh) } else { ph.transpose().partial_piv_lu().solve(qh.transpose()).transpose().to_owned() });
    }
    pr.mats[base + 4] = hstack(&vals, p, m);
    pr.mats[base + 5] = Mat::zeros(0, 0);
    pr.mats[base + 6] = Mat::zeros(0, 0);
}

fn td04ad_clean(pr: &mut Problem) {
    let base = pr.mats.len() - 4;
    markov_clean(pr, base, 0);
}

fn hstack(ms: &[Mat<f64>], r: usize, c: usize) -> Mat<f64> {
    Mat::from_fn(r, c * ms.len(), |i, j| ms[j / c][(i, j % c)])
}

/// Fortran (ld1, ld2, K) array holding `mats`.
fn pack3(mats: &[Mat<f64>], ld1: usize, ld2: usize, depth: usize) -> Vec<f64> {
    let mut buf = vec![0.0; ld1 * ld2 * depth];
    for (k, x) in mats.iter().enumerate() {
        for j in 0..x.ncols() {
            for i in 0..x.nrows() {
                buf[i + j * ld1 + k * ld1 * ld2] = x[(i, j)];
            }
        }
    }
    buf
}

fn unpack3(buf: &[f64], ld1: usize, ld2: usize, k: usize, r: usize, c: usize) -> Mat<f64> {
    Mat::from_fn(r, c, |i, j| buf[i + j * ld1 + k * ld1 * ld2])
}

fn lead(buf: &[f64], ld: usize, r: usize, c: usize) -> Mat<f64> {
    Mat::from_fn(r, c, |i, j| buf[i + j * ld])
}

/// Random T(s) over common denominators. ints[ni..] = index; mats = [DCOEFF, U(0..kdcoef)].
fn tf_make(n: usize, rng: &mut SmallRng, rows: bool, mut ints: Vec<i32>) -> Problem {
    let (m, p) = (rng.random_range(1..=n.clamp(1, 3)), rng.random_range(1..=n.clamp(1, 3)));
    let porm = if rows { p } else { m };
    let index: Vec<i32> = (0..porm).map(|_| rng.random_range(2..=3)).collect();
    let kd = *index.iter().max().unwrap() as usize + 1;
    let mut dc = random_mat(rng, porm, kd);
    // Leading coefficients bounded away from zero: no TD03AY overflow exit.
    for i in 0..porm {
        let v: f64 = rng.random_range(0.5..2.0);
        dc[(i, 0)] = if rng.random_bool(0.5) { v } else { -v };
    }
    let mut mats = vec![dc];
    mats.extend((0..kd).map(|_| random_mat(rng, p, m)));
    ints.extend([m as i32, p as i32]);
    ints.extend(index);
    Problem { mats, ints, ..Default::default() }
}

/// Fortran call buffers shared by both routines: (index, ucoeff, ldu, a, b, c, d, ld*, n, mx).
struct Bufs {
    index: Vec<i32>,
    uc: Vec<f64>,
    n: usize,
    mx: usize,
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    d: Vec<f64>,
}

fn bufs(pr: &Problem, off: usize) -> Bufs {
    let (m, p) = (pr.ints[off] as usize, pr.ints[off + 1] as usize);
    let index = pr.ints[off + 2..].to_vec();
    let n = index.iter().sum::<i32>() as usize;
    let mx = m.max(p).max(1);
    let ln = n.max(1);
    Bufs { uc: pack3(&pr.mats[1..], mx, mx, pr.mats.len() - 1), index, n, mx, a: vec![0.0; ln * ln], b: vec![0.0; ln * mx], c: vec![0.0; mx * ln], d: vec![0.0; mx * mx] }
}

// ---- TD03AD. ints = [rowcol, leri, equil, m, p, index..]; outputs: ints += [nr, indexp..], mats += [A, B, C, D, P, Q, V] ----

fn td03ad_make(n: usize, rng: &mut SmallRng) -> Problem {
    let rc = rng.random_range(0..2);
    let ints = vec![rc, rng.random_range(0..2), rng.random_range(0..2)];
    tf_make(n, rng, rc == 0, ints)
}

fn td03ad_rust(pr: &mut Problem) -> Status {
    let (rowcol, leri, equil) = (pick(&ROWCOL, pr.ints[0]).0, pick(&LERI, pr.ints[1]).0, pick(&EQUIL, pr.ints[2]).0);
    let (m, p) = (pr.ints[3] as usize, pr.ints[4] as usize);
    let index: Vec<usize> = pr.ints[5..].iter().map(|&x| x as usize).collect();
    let r = td03ad(rowcol, leri, equil, m, p, &index, pr.mats[0].as_ref(), &pr.mats[1..], TOL);
    if let Ok(r) = &r {
        let porm = if leri == Leri::Left { p } else { m };
        pr.ints.push(r.nr as i32);
        pr.ints.extend(r.indexp.iter().map(|&x| x as i32));
        let kp = r.pcoeff.len();
        pr.mats.extend([r.a.clone(), r.b.clone(), r.c.clone(), r.d.clone()]);
        pr.mats.push(hstack(&r.pcoeff, porm, porm));
        pr.mats.push(hstack(&r.qcoeff, p, m));
        pr.mats.push(hstack(&r.vcoeff[..kp], porm, r.nr));
    }
    Status::from_result(&r)
}

fn td03ad_fortran(pr: &mut Problem) -> Status {
    let (rowcol, leri, equil) = (pick(&ROWCOL, pr.ints[0]).1, pick(&LERI, pr.ints[1]).1, pick(&EQUIL, pr.ints[2]).1);
    let (mu, pu) = (pr.ints[3] as usize, pr.ints[4] as usize);
    let mut bf = bufs(pr, 3);
    let (nn, mx) = (bf.n, bf.mx);
    let ln = nn.max(1);
    let depth = nn + 1;
    let (mut m, mut p) = (pr.ints[3], pr.ints[4]);
    // Contiguous copy so LDDCOE is the true row count (faer may pad the column stride).
    let mut lddc = dim(pr.mats[0].nrows().max(1));
    let mut dcp = pack3(&pr.mats[..1], pr.mats[0].nrows().max(1), pr.mats[0].ncols().max(1), 1);
    let (mut u1, mut u2) = (dim(mx), dim(mx));
    let (mut lda, mut ldb, mut ldc, mut ldd) = (dim(ln), dim(ln), dim(mx), dim(mx));
    let (mut nr, mut tol, mut info) = (0, TOL, 0);
    let mut indexp = vec![0i32; mx];
    let (mut l1, mut l2, mut q1, mut q2, mut v1, mut v2) = (dim(mx), dim(mx), dim(mx), dim(mx), dim(mx), dim(ln));
    let mut pc = vec![0.0; mx * mx * depth];
    let mut qc = vec![0.0; mx * mx * depth];
    let mut vc = vec![0.0; mx * ln * depth];
    let mut iwork = vec![0i32; nn + mx];
    let mut ldwork = dim(1 + nn + nn.max(3 * mx) + mx * (mx + 2) + 64 * (nn + mx));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::td03ad_(
            &rowcol, &leri, &equil, &mut m, &mut p, bf.index.as_mut_ptr(), dcp.as_mut_ptr(), &mut lddc, bf.uc.as_mut_ptr(), &mut u1, &mut u2, &mut nr,
            bf.a.as_mut_ptr(), &mut lda, bf.b.as_mut_ptr(), &mut ldb, bf.c.as_mut_ptr(), &mut ldc, bf.d.as_mut_ptr(), &mut ldd, indexp.as_mut_ptr(),
            pc.as_mut_ptr(), &mut l1, &mut l2, qc.as_mut_ptr(), &mut q1, &mut q2, vc.as_mut_ptr(), &mut v1, &mut v2, &mut tol,
            iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1,
        );
    }
    if info != 0 {
        return Status::from_info(info);
    }
    let porm = if leri == b'L' { pu } else { mu };
    let nru = nr as usize;
    let kp = indexp[..porm].iter().copied().max().unwrap_or(0) as usize + 1;
    pr.ints.push(nr);
    pr.ints.extend_from_slice(&indexp[..porm]);
    pr.mats.extend([lead(&bf.a, ln, nru, nru), lead(&bf.b, ln, nru, mu), lead(&bf.c, mx, pu, nru), lead(&bf.d, mx, pu, mu)]);
    let pm: Vec<Mat<f64>> = (0..kp).map(|k| unpack3(&pc, mx, mx, k, porm, porm)).collect();
    let qm: Vec<Mat<f64>> = (0..kp).map(|k| unpack3(&qc, mx, mx, k, pu, mu)).collect();
    let vm: Vec<Mat<f64>> = (0..kp).map(|k| unpack3(&vc, mx, ln, k, porm, nru)).collect();
    pr.mats.push(hstack(&pm, porm, porm));
    pr.mats.push(hstack(&qm, pu, mu));
    pr.mats.push(hstack(&vm, porm, nru));
    Status::Ok
}

/// DCOEFF with 1 row for P = 2 rows: Rust "DCOEFF", Fortran LDDCOE < P (INFO = -8).
fn td03ad_bad() -> Problem {
    Problem { mats: vec![Mat::zeros(1, 2), Mat::zeros(2, 1), Mat::zeros(2, 1)], ints: vec![0, 0, 0, 1, 2, 1, 1], ..Default::default() }
}

// ---- TD04AD. ints = [rowcol, m, p, index..]; outputs: ints += [nr], mats += [A, B, C, D] ----

fn td04ad_make(n: usize, rng: &mut SmallRng) -> Problem {
    let rc = rng.random_range(0..2);
    tf_make(n, rng, rc == 0, vec![rc])
}

fn td04ad_rust(pr: &mut Problem) -> Status {
    let rowcol = pick(&ROWCOL, pr.ints[0]).0;
    let (m, p) = (pr.ints[1] as usize, pr.ints[2] as usize);
    let index: Vec<usize> = pr.ints[3..].iter().map(|&x| x as usize).collect();
    let r = td04ad(rowcol, m, p, &index, pr.mats[0].as_ref(), &pr.mats[1..], TOL);
    if let Ok(r) = &r {
        pr.ints.push(r.nr as i32);
        pr.mats.extend([r.a.clone(), r.b.clone(), r.c.clone(), r.d.clone()]);
    }
    Status::from_result(&r)
}

fn td04ad_fortran(pr: &mut Problem) -> Status {
    let rowcol = pick(&ROWCOL, pr.ints[0]).1;
    let (mu, pu) = (pr.ints[1] as usize, pr.ints[2] as usize);
    let mut bf = bufs(pr, 1);
    let (nn, mx) = (bf.n, bf.mx);
    let ln = nn.max(1);
    let (mut m, mut p) = (pr.ints[1], pr.ints[2]);
    // Contiguous copy so LDDCOE is the true row count (faer may pad the column stride).
    let mut lddc = dim(pr.mats[0].nrows().max(1));
    let mut dcp = pack3(&pr.mats[..1], pr.mats[0].nrows().max(1), pr.mats[0].ncols().max(1), 1);
    let (mut u1, mut u2) = (dim(mx), dim(mx));
    let (mut lda, mut ldb, mut ldc, mut ldd) = (dim(ln), dim(ln), dim(mx), dim(mx));
    let (mut nr, mut tol, mut info) = (0, TOL, 0);
    let mut iwork = vec![0i32; nn + mx];
    let mut ldwork = dim(1 + nn + nn.max(3 * mx) + 64 * (nn + mx));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::td04ad_(
            &rowcol, &mut m, &mut p, bf.index.as_mut_ptr(), dcp.as_mut_ptr(), &mut lddc, bf.uc.as_mut_ptr(), &mut u1, &mut u2, &mut nr,
            bf.a.as_mut_ptr(), &mut lda, bf.b.as_mut_ptr(), &mut ldb, bf.c.as_mut_ptr(), &mut ldc, bf.d.as_mut_ptr(), &mut ldd, &mut tol,
            iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1,
        );
    }
    if info != 0 {
        return Status::from_info(info);
    }
    let nru = nr as usize;
    pr.ints.push(nr);
    pr.mats.extend([lead(&bf.a, ln, nru, nru), lead(&bf.b, ln, nru, mu), lead(&bf.c, mx, pu, nru), lead(&bf.d, mx, pu, mu)]);
    Status::Ok
}

/// DCOEFF with 1 row for P = 2 rows: Rust "DCOEFF", Fortran LDDCOE < P (INFO = -6).
fn td04ad_bad() -> Problem {
    Problem { mats: vec![Mat::zeros(1, 2), Mat::zeros(2, 1), Mat::zeros(2, 1)], ints: vec![0, 1, 2, 1, 1], ..Default::default() }
}
