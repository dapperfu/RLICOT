//! Comparison cases for group g01: ab01md ab01nd ab01od ab04md ab05md ab05nd ab05od ab05pd ab05qd ab05rd ab05sd.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use rlicot::a::ab01::{self, Ab01mdJobz, Ab01odStages};
use rlicot::a::{ab04, ab05};

/// Staircase reductions are O(n^3) with rank decisions; keep the benchmark short.
const STAIR_SIZES: &[usize] = &[4, 16, 64, 128];

/// Purpose: Rust-vs-Fortran cases for the AB01, AB04 and AB05 routines.
/// Reference: Req: SRS-VERIF-001, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
/// Reference: Req: SRS-VERIF-002, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
pub const CASES: &[Case] = &[
    Case { name: "ab01md", sizes: STAIR_SIZES, tol_k: 64.0, illegal: &[ab01md_bad_a as fn() -> Problem], make: ab01md_make, rust: ab01md_rust, fortran: ab01md_fortran, clean: ab01_clean_z, ..Case::DEFAULT },
    Case { name: "ab01nd", sizes: STAIR_SIZES, tol_k: 64.0, illegal: &[ab01nd_bad_b as fn() -> Problem], make: ab01nd_make, rust: ab01nd_rust, fortran: ab01nd_fortran, clean: ab01_clean_z, ..Case::DEFAULT },
    Case { name: "ab01od", sizes: STAIR_SIZES, tol_k: 64.0, illegal: &[ab01od_bad_b as fn() -> Problem], make: ab01od_make, rust: ab01od_rust, fortran: ab01od_fortran, ..Case::DEFAULT },
    Case { name: "ab04md", tol_k: 16.0, sizes: &[8, 64, 256, 512], illegal: &[ab04md_bad_alpha as fn() -> Problem], make: ab04md_make, rust: ab04md_rust, fortran: ab04md_fortran, ..Case::DEFAULT },
    Case { name: "ab05md", illegal: &[two_bad_b1 as fn() -> Problem], make: ab05md_make, rust: ab05md_rust, fortran: ab05md_fortran, ..Case::DEFAULT },
    Case { name: "ab05nd", tol_k: 16.0, illegal: &[two_bad_b1 as fn() -> Problem], make: ab05nd_make, rust: ab05nd_rust, fortran: ab05nd_fortran, ..Case::DEFAULT },
    Case { name: "ab05od", illegal: &[two_bad_b1 as fn() -> Problem], make: ab05od_make, rust: ab05od_rust, fortran: ab05od_fortran, ..Case::DEFAULT },
    Case { name: "ab05pd", illegal: &[two_bad_b1 as fn() -> Problem], make: ab05pd_make, rust: ab05pd_rust, fortran: ab05pd_fortran, ..Case::DEFAULT },
    Case { name: "ab05qd", bitwise: true, illegal: &[two_bad_b1 as fn() -> Problem], make: ab05qd_make, rust: ab05qd_rust, fortran: ab05qd_fortran, ..Case::DEFAULT },
    Case { name: "ab05rd", tol_k: 16.0, illegal: &[ab05rd_bad_g as fn() -> Problem], make: ab05rd_make, rust: ab05rd_rust, fortran: ab05rd_fortran, ..Case::DEFAULT },
    Case { name: "ab05sd", tol_k: 16.0, illegal: &[ab05sd_bad_b as fn() -> Problem], make: ab05sd_make, rust: ab05sd_rust, fortran: ab05sd_fortran, ..Case::DEFAULT },
];

// ---- shared ----

const JOBZ: [(Ab01mdJobz, u8); 3] = [(Ab01mdJobz::None, b'N'), (Ab01mdJobz::Factored, b'F'), (Ab01mdJobz::Identity, b'I')];

/// Random (A, B); about a third of the time with an exactly uncontrollable
/// trailing part (A21 = 0, B2 = 0), so NCONT < N is decided by exact zeros.
fn pair(n: usize, m: usize, rng: &mut SmallRng) -> (Mat<f64>, Mat<f64>) {
    let mut a = random_mat(rng, n, n);
    let mut b = random_mat(rng, n, m);
    if n >= 2 && rng.random_bool(0.35) {
        let k = rng.random_range(1..n);
        for i in k..n {
            for j in 0..k {
                a[(i, j)] = 0.0;
            }
            for j in 0..m {
                b[(i, j)] = 0.0;
            }
        }
    }
    (a, b)
}

/// Rank tolerance: mostly the default (0), sometimes a small explicit one.
fn stair_tol(rng: &mut SmallRng) -> f64 {
    if rng.random_bool(0.25) { 1e-10 } else { 0.0 }
}

/// JOBZ = 'F' (ints[0] == 1) defines Z only strictly below its diagonal (mats[2]).
fn ab01_clean_z(p: &mut Problem) {
    if p.ints[0] == 1 {
        let z = &mut p.mats[2];
        for j in 0..z.ncols() {
            for i in 0..=j.min(z.nrows().saturating_sub(1)) {
                if i < z.nrows() {
                    z[(i, j)] = 0.0;
                }
            }
        }
    }
}

fn nonneg(n: usize) -> i32 {
    dim(n.max(1))
}

// ---- AB01MD: single-input staircase. mats = [A, b (n x 1), Z, tau (n x 1)]; scalars = [tol]; ints = [jobz, ncont] ----

fn ab01md_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (a, b) = pair(n, 1, rng);
    Problem {
        mats: vec![a, b, Mat::zeros(n, n), Mat::zeros(n, 1)],
        scalars: vec![stair_tol(rng)],
        ints: vec![rng.random_range(0..3), -1],
    }
}

fn ab01md_rust(p: &mut Problem) -> Status {
    let (jobz, tol) = (pick(&JOBZ, p.ints[0]).0, p.scalars[0]);
    let [a, b, z, tau] = mats_of(p) else { unreachable!() };
    let r = ab01::ab01md(jobz, a.as_mut(), b.col_mut(0), tol);
    if let Ok(o) = &r {
        if o.z.nrows() == z.nrows() && o.z.ncols() == z.ncols() {
            z.copy_from(&o.z);
        }
        tau.col_mut(0).copy_from(&o.tau);
        p.ints[1] = o.ncont as i32;
    }
    Status::from_result(&r)
}

fn ab01md_fortran(p: &mut Problem) -> Status {
    let (jobz, mut tol) = (pick(&JOBZ, p.ints[0]).1, p.scalars[0]);
    let mut ncont = 0;
    let [a, b, z, tau] = mats_of(p) else { unreachable!() };
    let (mut n, mut lda, mut ldz, mut info) = (dim(a.ncols()), ld(a), ld(z), 0);
    let mut ldwork = nonneg(64 * a.ncols());
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::ab01md_(&jobz, &mut n, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ncont, z.as_ptr_mut(), &mut ldz, tau.as_ptr_mut(), &mut tol, dwork.as_mut_ptr(), &mut ldwork, &mut info, 1);
    }
    p.ints[1] = ncont;
    Status::from_info(info)
}

/// A is 8 x 9: Rust "A" (not square), Fortran LDA = 8 < N = 9 (INFO = -4).
fn ab01md_bad_a() -> Problem {
    Problem { mats: vec![ones(SHORT, BAD_N), ones(BAD_N, 1), Mat::zeros(BAD_N, BAD_N), Mat::zeros(BAD_N, 1)], scalars: vec![0.0], ints: vec![0, -1] }
}

// ---- AB01ND: multi-input staircase. mats = [A, B, Z, tau]; scalars = [tol]; ints = [jobz, ncont, indcon, nblk (n entries)] ----

fn inputs(n: usize, rng: &mut SmallRng) -> usize {
    [1, 2, n / 3 + 1, n + 2][rng.random_range(0..4)]
}

fn ab01nd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = inputs(n, rng);
    let (a, b) = pair(n, m, rng);
    let mut ints = vec![rng.random_range(0..3), -1, -1];
    ints.extend(std::iter::repeat_n(0, n));
    Problem { mats: vec![a, b, Mat::zeros(n, n), Mat::zeros(n, 1)], scalars: vec![stair_tol(rng)], ints }
}

fn ab01nd_rust(p: &mut Problem) -> Status {
    let (jobz, tol) = (pick(&JOBZ, p.ints[0]).0, p.scalars[0]);
    let [a, b, z, tau] = mats_of(p) else { unreachable!() };
    let r = ab01::ab01nd(jobz, a.as_mut(), b.as_mut(), tol);
    if let Ok(o) = &r {
        if o.z.nrows() == z.nrows() && o.z.ncols() == z.ncols() {
            z.copy_from(&o.z);
        }
        tau.col_mut(0).copy_from(&o.tau);
        p.ints[1] = o.ncont as i32;
        p.ints[2] = o.indcon as i32;
        for (k, &s) in o.nblk.iter().enumerate() {
            p.ints[3 + k] = s as i32;
        }
    }
    Status::from_result(&r)
}

fn ab01nd_fortran(p: &mut Problem) -> Status {
    let (jobz, mut tol) = (pick(&JOBZ, p.ints[0]).1, p.scalars[0]);
    let (mut ncont, mut indcon) = (0, 0);
    let [a, b, z, tau] = mats_of(p) else { unreachable!() };
    let (n, m) = (a.ncols(), b.ncols());
    let mut nblk = vec![0i32; n.max(1)];
    let (mut nn, mut mm, mut lda, mut ldb, mut ldz, mut info) = (dim(n), dim(m), ld(a), ld(b), ld(z), 0);
    let mut iwork = vec![0i32; m.max(1)];
    let mut ldwork = nonneg(n.max(3 * m) + 64 * n);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::ab01nd_(&jobz, &mut nn, &mut mm, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, &mut ncont, &mut indcon, nblk.as_mut_ptr(), z.as_ptr_mut(), &mut ldz, tau.as_ptr_mut(), &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1);
    }
    if info == 0 {
        p.ints[1] = ncont;
        p.ints[2] = indcon;
        for k in 0..indcon as usize {
            p.ints[3 + k] = nblk[k];
        }
    }
    Status::from_info(info)
}

/// B has 8 rows where N = 9: Rust "B", Fortran LDB = 8 < N (INFO = -7).
fn ab01nd_bad_b() -> Problem {
    let mut ints = vec![0, -1, -1];
    ints.extend(std::iter::repeat_n(0, BAD_N));
    Problem { mats: vec![ones(BAD_N, BAD_N), ones(SHORT, 2), Mat::zeros(BAD_N, BAD_N), Mat::zeros(BAD_N, 1)], scalars: vec![0.0], ints }
}

// ---- AB01OD: staircase with triangular stairs.
// mats = [A, B, U, V (m x m)]; scalars = [tol]; ints = [stages, jobu, jobv, ncont, indcon, kstair (n entries)] ----

const STAGES: [(Ab01odStages, u8); 3] = [(Ab01odStages::Forward, b'F'), (Ab01odStages::Backward, b'B'), (Ab01odStages::All, b'A')];

fn ab01od_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = inputs(n, rng);
    let (mut a, mut b) = pair(n, m, rng);
    let mut ints = modes(rng, &[3, 2, 2]);
    let tol = stair_tol(rng);
    let mut u = Mat::zeros(n, n);
    let (mut ncont, mut kstair) = (0usize, Vec::new());
    if ints[0] == 1 {
        // STAGES = 'B' needs the forward-stage (AB01ND) output as input.
        let r = ab01::ab01nd(Ab01mdJobz::Identity, a.as_mut(), b.as_mut(), tol).expect("forward stage");
        u = r.z;
        ncont = r.ncont;
        kstair = r.nblk;
    }
    ints.extend([ncont as i32, kstair.len() as i32]);
    ints.extend((0..n).map(|k| kstair.get(k).map_or(0, |&s| s as i32)));
    Problem { mats: vec![a, b, u, Mat::zeros(m, m)], scalars: vec![tol], ints }
}

fn ab01od_rust(p: &mut Problem) -> Status {
    let (stages, jobu, jobv, tol) = (pick(&STAGES, p.ints[0]).0, p.ints[1] == 1, p.ints[2] == 1, p.scalars[0]);
    let mut ncont = p.ints[3] as usize;
    let mut kstair: Vec<usize> = p.ints[5..5 + p.ints[4] as usize].iter().map(|&s| s as usize).collect();
    let [a, b, u, v] = mats_of(p) else { unreachable!() };
    let r = ab01::ab01od(stages, jobu, jobv, a.as_mut(), b.as_mut(), u.as_mut(), &mut ncont, &mut kstair, tol);
    if let Ok(vo) = &r {
        if vo.nrows() == v.nrows() && vo.ncols() == v.ncols() && vo.nrows() > 0 {
            v.copy_from(vo);
        }
        p.ints[3] = ncont as i32;
        p.ints[4] = kstair.len() as i32;
        for (k, &s) in kstair.iter().enumerate() {
            p.ints[5 + k] = s as i32;
        }
    }
    Status::from_result(&r)
}

fn ab01od_fortran(p: &mut Problem) -> Status {
    let stages = pick(&STAGES, p.ints[0]).1;
    let jobu = if p.ints[1] == 1 { b'I' } else { b'N' };
    let jobv = if p.ints[2] == 1 { b'I' } else { b'N' };
    let mut tol = p.scalars[0];
    let (mut ncont, mut indcon) = (p.ints[3], p.ints[4]);
    let mut kstair = vec![0i32; p.mats[0].ncols().max(1)];
    kstair[..indcon as usize].copy_from_slice(&p.ints[5..5 + indcon as usize]);
    let [a, b, u, v] = mats_of(p) else { unreachable!() };
    let (n, m) = (a.ncols(), b.ncols());
    let (mut nn, mut mm, mut lda, mut ldb, mut ldu, mut ldv, mut info) = (dim(n), dim(m), ld(a), ld(b), ld(u), ld(v), 0);
    let mut iwork = vec![0i32; m.max(1)];
    let mut ldwork = nonneg(m + n.max(3 * m) + n + 64 * (n + m));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::ab01od_(&stages, &jobu, &jobv, &mut nn, &mut mm, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, u.as_ptr_mut(), &mut ldu, v.as_ptr_mut(), &mut ldv, &mut ncont, &mut indcon, kstair.as_mut_ptr(), &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1);
    }
    if info == 0 {
        p.ints[3] = ncont;
        p.ints[4] = indcon;
        for k in 0..indcon as usize {
            p.ints[5 + k] = kstair[k];
        }
    }
    Status::from_info(info)
}

/// Forward stage, B has 8 rows where N = 9: Rust "B", Fortran LDB < N (INFO = -9).
fn ab01od_bad_b() -> Problem {
    let mut ints = vec![0, 0, 0, 0, 0];
    ints.extend(std::iter::repeat_n(0, BAD_N));
    Problem { mats: vec![ones(BAD_N, BAD_N), ones(SHORT, 2), Mat::zeros(BAD_N, BAD_N), Mat::zeros(2, 2)], scalars: vec![0.0], ints }
}

// ---- AB04MD: bilinear transformation. mats = [A, B, C, D]; scalars = [alpha, beta]; ints = [type] ----

fn ab04md_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = (n / 2 + 1, n / 3 + 1);
    // Spectral radius of A about 0.5, |alpha|, |beta| >= 1: alpha*I + A and beta*I - A are well conditioned.
    let s = 0.5 / (n.max(1) as f64).sqrt();
    let a = random_mat(rng, n, n) * faer::Scale(s);
    let par = |rng: &mut SmallRng| {
        let v: f64 = rng.random_range(1.0..2.0);
        if rng.random_bool(0.5) { v } else { -v }
    };
    let (alpha, beta) = (par(rng), par(rng));
    Problem {
        mats: vec![a, random_mat(rng, n, m), random_mat(rng, p, n), random_mat(rng, p, m)],
        scalars: vec![alpha, beta],
        ints: vec![rng.random_range(0..2)],
    }
}

fn ab04md_rust(p: &mut Problem) -> Status {
    let (ty, alpha, beta) = (pick(&DICO, p.ints[0]).0, p.scalars[0], p.scalars[1]);
    let [a, b, c, d] = mats_of(p) else { unreachable!() };
    Status::from_result(&ab04::ab04md(ty, alpha, beta, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut()))
}

fn ab04md_fortran(p: &mut Problem) -> Status {
    let ty = pick(&DICO, p.ints[0]).1;
    let (mut alpha, mut beta) = (p.scalars[0], p.scalars[1]);
    let [a, b, c, d] = mats_of(p) else { unreachable!() };
    let (mut n, mut m, mut pp) = (dim(a.ncols()), dim(b.ncols()), dim(c.nrows()));
    let (mut lda, mut ldb, mut ldc, mut ldd, mut info) = (ld(a), ld(b), ld(c), ld(d), 0);
    let mut iwork = vec![0i32; a.ncols().max(1)];
    let mut ldwork = nonneg(64 * a.ncols());
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::ab04md_(&ty, &mut n, &mut m, &mut pp, &mut alpha, &mut beta, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1);
    }
    Status::from_info(info)
}

/// ALPHA = 0: Rust "ALPHA", Fortran INFO = -5.
fn ab04md_bad_alpha() -> Problem {
    Problem { mats: vec![ones(BAD_N, BAD_N), ones(BAD_N, 2), ones(3, BAD_N), ones(3, 2)], scalars: vec![0.0, 1.0], ints: vec![0] }
}

// ---- AB05MD..QD: two systems. mats = [A1, B1, C1, D1, A2, B2, C2, D2] then outputs [A, B, C, D]; scalars = [alpha]; ints = [uplo] ----

/// Random system with n states, m inputs, p outputs; D scaled by `ds`.
fn system(rng: &mut SmallRng, n: usize, m: usize, p: usize, ds: f64) -> Vec<Mat<f64>> {
    vec![random_mat(rng, n, n), random_mat(rng, n, m), random_mat(rng, p, n), random_mat(rng, p, m) * faer::Scale(ds)]
}

fn two(n: usize, rng: &mut SmallRng, s1: (usize, usize), s2: (usize, usize), n2: usize, ds: f64) -> Problem {
    let mut mats = system(rng, n, s1.0, s1.1, ds);
    mats.extend(system(rng, n2, s2.0, s2.1, ds));
    Problem { mats, scalars: vec![coef(rng)], ints: vec![rng.random_range(0..2)] }
}

type Abcd = (Mat<f64>, Mat<f64>, Mat<f64>, Mat<f64>);

fn push_result(p: &mut Problem, r: Result<Abcd, rlicot::Error>) -> Status {
    let s = Status::from_result(&r);
    if let Ok((a, b, c, d)) = r {
        p.mats.extend([a, b, c, d]);
    }
    s
}

/// Fortran output arrays for an (n, m, p) system, each with at least one row.
fn outs(n: usize, m: usize, p: usize) -> [Mat<f64>; 4] {
    [Mat::zeros(n, n), Mat::zeros(n, m), Mat::zeros(p, n), Mat::zeros(p, m)]
}

/// System 1 with A1 9 x 9 but B1 8 rows: Rust "B1", Fortran LDB1 < N1. Fits every AB05MD..QD layout (all dims 2 or 9).
fn two_bad_b1() -> Problem {
    let mut mats = vec![ones(BAD_N, BAD_N), ones(SHORT, 2), ones(2, BAD_N), ones(2, 2)];
    mats.extend([ones(2, 2), ones(2, 2), ones(2, 2), ones(2, 2)]);
    Problem { mats, scalars: vec![0.5], ints: vec![0] }
}

// AB05MD: cascade. System 2 has p1 inputs.
fn ab05md_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m1, p1, p2, n2) = (n / 3 + 1, n / 2 + 1, n / 4 + 1, n / 2 + 1);
    two(n, rng, (m1, p1), (p1, p2), n2, 1.0)
}

fn ab05md_rust(p: &mut Problem) -> Status {
    let uplo = pick(&UPLO, p.ints[0]).0;
    let m = &p.mats;
    let r = ab05::ab05md(uplo, m[0].as_ref(), m[1].as_ref(), m[2].as_ref(), m[3].as_ref(), m[4].as_ref(), m[5].as_ref(), m[6].as_ref(), m[7].as_ref());
    push_result(p, r)
}

fn ab05md_fortran(p: &mut Problem) -> Status {
    let uplo = pick(&UPLO, p.ints[0]).1;
    let [a1, b1, c1, d1, a2, b2, c2, d2] = mats_of(p) else { unreachable!() };
    let (mut n1, mut m1, mut p1, mut n2, mut p2) = (dim(a1.nrows()), dim(b1.ncols()), dim(c1.nrows()), dim(a2.nrows()), dim(c2.nrows()));
    let mut o = outs(a1.nrows() + a2.nrows(), b1.ncols(), c2.nrows());
    let [a, b, c, d] = &mut o;
    let mut n = 0;
    let (mut lda1, mut ldb1, mut ldc1, mut ldd1, mut lda2, mut ldb2, mut ldc2, mut ldd2) = (ld(a1), ld(b1), ld(c1), ld(d1), ld(a2), ld(b2), ld(c2), ld(d2));
    let (mut lda, mut ldb, mut ldc, mut ldd, mut ldwork, mut info) = (ld(a), ld(b), ld(c), ld(d), 1, 0);
    let mut dwork = [0.0];
    unsafe {
        ffi::ab05md_(&uplo, &b'N', &mut n1, &mut m1, &mut p1, &mut n2, &mut p2, a1.as_ptr_mut(), &mut lda1, b1.as_ptr_mut(), &mut ldb1, c1.as_ptr_mut(), &mut ldc1, d1.as_ptr_mut(), &mut ldd1, a2.as_ptr_mut(), &mut lda2, b2.as_ptr_mut(), &mut ldb2, c2.as_ptr_mut(), &mut ldc2, d2.as_ptr_mut(), &mut ldd2, &mut n, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1);
    }
    p.mats.extend(o);
    Status::from_info(info)
}

// AB05ND: feedback. System 2 has p1 inputs and m1 outputs; small D keeps I + alpha*D1*D2 well conditioned.
fn ab05nd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m1, p1, n2) = (n / 3 + 1, n / 2 + 1, n / 2 + 1);
    two(n, rng, (m1, p1), (p1, m1), n2, 0.5 / (m1 + p1) as f64)
}

fn ab05nd_rust(p: &mut Problem) -> Status {
    let alpha = p.scalars[0];
    let m = &p.mats;
    let r = ab05::ab05nd(alpha, m[0].as_ref(), m[1].as_ref(), m[2].as_ref(), m[3].as_ref(), m[4].as_ref(), m[5].as_ref(), m[6].as_ref(), m[7].as_ref());
    push_result(p, r)
}

fn ab05nd_fortran(p: &mut Problem) -> Status {
    let mut alpha = p.scalars[0];
    let [a1, b1, c1, d1, a2, b2, c2, d2] = mats_of(p) else { unreachable!() };
    let (n1u, m1u, p1u) = (a1.nrows(), b1.ncols(), c1.nrows());
    let (mut n1, mut m1, mut p1, mut n2) = (dim(n1u), dim(m1u), dim(p1u), dim(a2.nrows()));
    let mut o = outs(n1u + a2.nrows(), m1u, p1u);
    let [a, b, c, d] = &mut o;
    let mut n = 0;
    let (mut lda1, mut ldb1, mut ldc1, mut ldd1, mut lda2, mut ldb2, mut ldc2, mut ldd2) = (ld(a1), ld(b1), ld(c1), ld(d1), ld(a2), ld(b2), ld(c2), ld(d2));
    let (mut lda, mut ldb, mut ldc, mut ldd, mut info) = (ld(a), ld(b), ld(c), ld(d), 0);
    let big = n1u.max(m1u + 1).max(p1u) + 1;
    let mut ldwork = dim(2 * big * big);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut iwork = vec![0i32; p1u.max(1)];
    unsafe {
        ffi::ab05nd_(&b'N', &mut n1, &mut m1, &mut p1, &mut n2, &mut alpha, a1.as_ptr_mut(), &mut lda1, b1.as_ptr_mut(), &mut ldb1, c1.as_ptr_mut(), &mut ldc1, d1.as_ptr_mut(), &mut ldd1, a2.as_ptr_mut(), &mut lda2, b2.as_ptr_mut(), &mut ldb2, c2.as_ptr_mut(), &mut ldc2, d2.as_ptr_mut(), &mut ldd2, &mut n, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1);
    }
    p.mats.extend(o);
    Status::from_info(info)
}

// AB05OD: rowwise concatenation, both systems have p1 outputs.
fn ab05od_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m1, m2, p1, n2) = (n / 3 + 1, n / 4 + 2, n / 2 + 1, n / 2 + 1);
    two(n, rng, (m1, p1), (m2, p1), n2, 1.0)
}

fn ab05od_rust(p: &mut Problem) -> Status {
    let alpha = p.scalars[0];
    let m = &p.mats;
    let r = ab05::ab05od(alpha, m[0].as_ref(), m[1].as_ref(), m[2].as_ref(), m[3].as_ref(), m[4].as_ref(), m[5].as_ref(), m[6].as_ref(), m[7].as_ref());
    push_result(p, r)
}

fn ab05od_fortran(p: &mut Problem) -> Status {
    let mut alpha = p.scalars[0];
    let [a1, b1, c1, d1, a2, b2, c2, d2] = mats_of(p) else { unreachable!() };
    let (n1u, m1u, p1u, n2u, m2u) = (a1.nrows(), b1.ncols(), c1.nrows(), a2.nrows(), b2.ncols());
    let (mut n1, mut m1, mut p1, mut n2, mut m2) = (dim(n1u), dim(m1u), dim(p1u), dim(n2u), dim(m2u));
    let mut o = outs(n1u + n2u, m1u + m2u, p1u);
    let [a, b, c, d] = &mut o;
    let (mut n, mut m) = (0, 0);
    let (mut lda1, mut ldb1, mut ldc1, mut ldd1, mut lda2, mut ldb2, mut ldc2, mut ldd2) = (ld(a1), ld(b1), ld(c1), ld(d1), ld(a2), ld(b2), ld(c2), ld(d2));
    let (mut lda, mut ldb, mut ldc, mut ldd, mut info) = (ld(a), ld(b), ld(c), ld(d), 0);
    unsafe {
        ffi::ab05od_(&b'N', &mut n1, &mut m1, &mut p1, &mut n2, &mut m2, &mut alpha, a1.as_ptr_mut(), &mut lda1, b1.as_ptr_mut(), &mut ldb1, c1.as_ptr_mut(), &mut ldc1, d1.as_ptr_mut(), &mut ldd1, a2.as_ptr_mut(), &mut lda2, b2.as_ptr_mut(), &mut ldb2, c2.as_ptr_mut(), &mut ldc2, d2.as_ptr_mut(), &mut ldd2, &mut n, &mut m, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, &mut info, 1);
    }
    p.mats.extend(o);
    Status::from_info(info)
}

// AB05PD: parallel connection, common m inputs and p outputs.
fn ab05pd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, pp, n2) = (n / 3 + 1, n / 2 + 1, n / 2 + 1);
    two(n, rng, (m, pp), (m, pp), n2, 1.0)
}

fn ab05pd_rust(p: &mut Problem) -> Status {
    let alpha = p.scalars[0];
    let m = &p.mats;
    let r = ab05::ab05pd(alpha, m[0].as_ref(), m[1].as_ref(), m[2].as_ref(), m[3].as_ref(), m[4].as_ref(), m[5].as_ref(), m[6].as_ref(), m[7].as_ref());
    push_result(p, r)
}

fn ab05pd_fortran(p: &mut Problem) -> Status {
    let mut alpha = p.scalars[0];
    let [a1, b1, c1, d1, a2, b2, c2, d2] = mats_of(p) else { unreachable!() };
    let (n1u, mu, pu, n2u) = (a1.nrows(), b1.ncols(), c1.nrows(), a2.nrows());
    let (mut n1, mut m, mut pp, mut n2) = (dim(n1u), dim(mu), dim(pu), dim(n2u));
    let mut o = outs(n1u + n2u, mu, pu);
    let [a, b, c, d] = &mut o;
    let mut n = 0;
    let (mut lda1, mut ldb1, mut ldc1, mut ldd1, mut lda2, mut ldb2, mut ldc2, mut ldd2) = (ld(a1), ld(b1), ld(c1), ld(d1), ld(a2), ld(b2), ld(c2), ld(d2));
    let (mut lda, mut ldb, mut ldc, mut ldd, mut info) = (ld(a), ld(b), ld(c), ld(d), 0);
    unsafe {
        ffi::ab05pd_(&b'N', &mut n1, &mut m, &mut pp, &mut n2, &mut alpha, a1.as_ptr_mut(), &mut lda1, b1.as_ptr_mut(), &mut ldb1, c1.as_ptr_mut(), &mut ldc1, d1.as_ptr_mut(), &mut ldd1, a2.as_ptr_mut(), &mut lda2, b2.as_ptr_mut(), &mut ldb2, c2.as_ptr_mut(), &mut ldc2, d2.as_ptr_mut(), &mut ldd2, &mut n, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, &mut info, 1);
    }
    p.mats.extend(o);
    Status::from_info(info)
}

// AB05QD: append (block diagonal), independent dimensions.
fn ab05qd_make(n: usize, rng: &mut SmallRng) -> Problem {
    two(n, rng, (n / 3 + 1, n / 2 + 1), (n / 4 + 2, n / 5 + 1), n / 2 + 1, 1.0)
}

fn ab05qd_rust(p: &mut Problem) -> Status {
    let m = &p.mats;
    let r = ab05::ab05qd(m[0].as_ref(), m[1].as_ref(), m[2].as_ref(), m[3].as_ref(), m[4].as_ref(), m[5].as_ref(), m[6].as_ref(), m[7].as_ref());
    push_result(p, r)
}

fn ab05qd_fortran(p: &mut Problem) -> Status {
    let [a1, b1, c1, d1, a2, b2, c2, d2] = mats_of(p) else { unreachable!() };
    let (n1u, m1u, p1u, n2u, m2u, p2u) = (a1.nrows(), b1.ncols(), c1.nrows(), a2.nrows(), b2.ncols(), c2.nrows());
    let (mut n1, mut m1, mut p1, mut n2, mut m2, mut p2) = (dim(n1u), dim(m1u), dim(p1u), dim(n2u), dim(m2u), dim(p2u));
    let mut o = outs(n1u + n2u, m1u + m2u, p1u + p2u);
    let [a, b, c, d] = &mut o;
    let (mut n, mut m, mut pp) = (0, 0, 0);
    let (mut lda1, mut ldb1, mut ldc1, mut ldd1, mut lda2, mut ldb2, mut ldc2, mut ldd2) = (ld(a1), ld(b1), ld(c1), ld(d1), ld(a2), ld(b2), ld(c2), ld(d2));
    let (mut lda, mut ldb, mut ldc, mut ldd, mut info) = (ld(a), ld(b), ld(c), ld(d), 0);
    unsafe {
        ffi::ab05qd_(&b'N', &mut n1, &mut m1, &mut p1, &mut n2, &mut m2, &mut p2, a1.as_ptr_mut(), &mut lda1, b1.as_ptr_mut(), &mut ldb1, c1.as_ptr_mut(), &mut ldc1, d1.as_ptr_mut(), &mut ldd1, a2.as_ptr_mut(), &mut lda2, b2.as_ptr_mut(), &mut ldb2, c2.as_ptr_mut(), &mut ldc2, d2.as_ptr_mut(), &mut ldd2, &mut n, &mut m, &mut pp, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, &mut info, 1);
    }
    p.mats.extend(o);
    Status::from_info(info)
}

// ---- AB05SD: output feedback. mats = [A, B, C, D, F]; scalars = [alpha, rcond]; ints = [fbtype (0 = I, 1 = O), jobd (0 = D, 1 = Z)] ----

/// System with small D, so I - alpha*D*F stays well conditioned; F is m x p.
fn feedback_system(n: usize, rng: &mut SmallRng, ints: &[i32]) -> (usize, usize, Vec<Mat<f64>>) {
    let m = n / 2 + 1;
    let p = if ints[0] == 0 { m } else { n / 3 + 1 };
    let mut mats = system(rng, n, m, p, 0.5 / (m + p) as f64);
    mats.push(random_mat(rng, m, p));
    (m, p, mats)
}

fn ab05sd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ints = modes(rng, &[2, 2]);
    let (_, _, mats) = feedback_system(n, rng, &ints);
    Problem { mats, scalars: vec![coef(rng), 0.0], ints }
}

fn ab05sd_rust(p: &mut Problem) -> Status {
    let (unit, jobd, alpha) = (p.ints[0] == 0, p.ints[1] == 0, p.scalars[0]);
    let [a, b, c, d, f] = mats_of(p) else { unreachable!() };
    let r = ab05::ab05sd(alpha, a.as_mut(), b.as_mut(), c.as_mut(), jobd.then(|| d.as_mut()), (!unit).then(|| f.as_ref()));
    if let Ok(rc) = r {
        p.scalars[1] = rc;
    }
    Status::from_result(&r)
}

fn ab05sd_fortran(p: &mut Problem) -> Status {
    let fbtype = if p.ints[0] == 0 { b'I' } else { b'O' };
    let jobd = if p.ints[1] == 0 { b'D' } else { b'Z' };
    let (mut alpha, mut rcond) = (p.scalars[0], 0.0);
    let [a, b, c, d, f] = mats_of(p) else { unreachable!() };
    let (nu, mu, pu) = (a.nrows(), b.ncols(), c.nrows());
    let (mut n, mut m, mut pp) = (dim(nu), dim(mu), dim(pu));
    let (mut lda, mut ldb, mut ldc, mut ldd, mut ldf, mut info) = (ld(a), ld(b), ld(c), ld(d), ld(f), 0);
    let mut iwork = vec![0i32; (2 * pu).max(1)];
    let mut ldwork = nonneg(mu.max(pu * pu + 4 * pu).max(nu * mu).max(nu * pu));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::ab05sd_(&fbtype, &jobd, &mut n, &mut m, &mut pp, &mut alpha, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, f.as_ptr_mut(), &mut ldf, &mut rcond, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1);
    }
    p.scalars[1] = rcond;
    Status::from_info(info)
}

/// B has 8 rows where N = 9: Rust "B", Fortran LDB < N (INFO = -9).
fn ab05sd_bad_b() -> Problem {
    Problem { mats: vec![ones(BAD_N, BAD_N), ones(SHORT, 2), ones(3, BAD_N), Mat::zeros(3, 2), ones(2, 3)], scalars: vec![0.5, 0.0], ints: vec![1, 0] }
}

// ---- AB05RD: output and state feedback with conversions.
// mats = [A, B, C, D, F, K (m x n), G (m x mv), H (pz x p)] then outputs [Bc, Cc, Dc]; scalars = [alpha, beta, rcond]; ints = [fbtype, jobd] ----

fn ab05rd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ints = modes(rng, &[2, 2]);
    let (m, p, mut mats) = feedback_system(n, rng, &ints);
    let (mv, pz) = (n / 4 + 1, n / 5 + 1);
    mats.extend([random_mat(rng, m, n), random_mat(rng, m, mv), random_mat(rng, pz, p)]);
    Problem { mats, scalars: vec![coef(rng), coef(rng), 0.0], ints }
}

fn ab05rd_rust(p: &mut Problem) -> Status {
    let (unit, jobd, alpha, beta) = (p.ints[0] == 0, p.ints[1] == 0, p.scalars[0], p.scalars[1]);
    let [a, b, c, d, f, k, g, h] = mats_of(p) else { unreachable!() };
    let (pz, mv) = (h.nrows(), g.ncols());
    let r = ab05::ab05rd(alpha, beta, a.as_mut(), b.as_mut(), c.as_mut(), jobd.then(|| d.as_mut()), (!unit).then(|| f.as_ref()), k.as_ref(), g.as_ref(), h.as_ref());
    let s = Status::from_result(&r);
    if let Ok(o) = r {
        p.scalars[2] = o.rcond;
        let dc = o.dc.unwrap_or_else(|| Mat::zeros(pz, mv));
        p.mats.extend([o.bc, o.cc, dc]);
    }
    s
}

fn ab05rd_fortran(p: &mut Problem) -> Status {
    let fbtype = if p.ints[0] == 0 { b'I' } else { b'O' };
    let jobd = if p.ints[1] == 0 { b'D' } else { b'Z' };
    let (mut alpha, mut beta, mut rcond) = (p.scalars[0], p.scalars[1], 0.0);
    let [a, b, c, d, f, k, g, h] = mats_of(p) else { unreachable!() };
    let (nu, mu, pu, mvu, pzu) = (a.nrows(), b.ncols(), c.nrows(), g.ncols(), h.nrows());
    let (mut n, mut m, mut pp, mut mv, mut pz) = (dim(nu), dim(mu), dim(pu), dim(mvu), dim(pzu));
    let (mut bc, mut cc, mut dc) = (Mat::<f64>::zeros(nu, mvu), Mat::<f64>::zeros(pzu, nu), Mat::<f64>::zeros(pzu, mvu));
    let (mut lda, mut ldb, mut ldc, mut ldd, mut ldf, mut ldk, mut ldg, mut ldh) = (ld(a), ld(b), ld(c), ld(d), ld(f), ld(k), ld(g), ld(h));
    let (mut ldbc, mut ldcc, mut lddc, mut info) = (ld(&bc), ld(&cc), ld(&dc), 0);
    let mut iwork = vec![0i32; (2 * pu).max(1)];
    let mut ldwork = nonneg(mu.max(pu * mvu).max(pu * pu + 4 * pu).max(nu * mu).max(nu * pu));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::ab05rd_(&fbtype, &jobd, &mut n, &mut m, &mut pp, &mut mv, &mut pz, &mut alpha, &mut beta, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, f.as_ptr_mut(), &mut ldf, k.as_ptr_mut(), &mut ldk, g.as_ptr_mut(), &mut ldg, h.as_ptr_mut(), &mut ldh, &mut rcond, bc.as_ptr_mut(), &mut ldbc, cc.as_ptr_mut(), &mut ldcc, dc.as_ptr_mut(), &mut lddc, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1);
    }
    p.scalars[2] = rcond;
    p.mats.extend([bc, cc, dc]);
    Status::from_info(info)
}

/// m = 9 inputs but G has 8 rows: Rust "G", Fortran LDG < M (INFO = -23).
fn ab05rd_bad_g() -> Problem {
    Problem {
        mats: vec![ones(3, 3), ones(3, BAD_N), ones(2, 3), Mat::zeros(2, BAD_N), ones(BAD_N, 2), ones(BAD_N, 3), ones(SHORT, 2), ones(2, 2)],
        scalars: vec![0.5, 0.5, 0.0],
        ints: vec![1, 0],
    }
}
