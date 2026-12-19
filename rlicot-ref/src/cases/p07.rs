//! Comparison cases for port group p07 (routines ported in the 112-routine follow-up):
//! SB10KD, SB10ZD, SG03AD, SG03BU, SG03BV.
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::s::{sb10, sg03};

pub const CASES: &[Case] = &[
    Case { name: "sg03bv", illegal: &[sg03b_bad_a as fn() -> Problem], make: sg03bv_make, rust: sg03bv_rust, fortran: sg03bv_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "sg03bu", illegal: &[sg03b_bad_a as fn() -> Problem], make: sg03bu_make, rust: sg03bu_rust, fortran: sg03bu_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "sg03ad", illegal: &[sg03ad_bad_a as fn() -> Problem], make: sg03ad_make, rust: sg03ad_rust, fortran: sg03ad_fortran, clean: sg03ad_clean, tol_k: 1024.0, ..Case::DEFAULT },
    Case { name: "sb10kd", illegal: &[sb10kd_bad_factor as fn() -> Problem], make: sb10kd_make, rust: sb10kd_rust, fortran: sb10kd_fortran, tol_k: 4096.0, ..Case::DEFAULT },
    Case { name: "sb10zd", illegal: &[sb10zd_bad_tol as fn() -> Problem], make: sb10zd_make, rust: sb10zd_rust, fortran: sb10zd_fortran, tol_k: 4096.0, ..Case::DEFAULT },
];

/// Purpose: A random pencil `A - lambda E` in generalized Schur form whose
/// eigenvalues are c-stable (`discrete = false`) or d-stable, with 1x1 and
/// 2x2 (complex pair) diagonal blocks, as SG03BU/SG03BV require.
/// Reference: plans/20261218_173616_complete-slicot-port.md
fn stable_schur(n: usize, rng: &mut SmallRng, discrete: bool) -> (Mat<f64>, Mat<f64>) {
    let mut a = Mat::<f64>::zeros(n, n);
    let mut e = Mat::<f64>::zeros(n, n);
    let mut i = 0;
    while i < n {
        let ee: f64 = rng.random_range(0.5..1.5);
        if i + 1 < n && rng.random_bool(0.4) {
            e[(i, i)] = ee;
            e[(i + 1, i + 1)] = ee;
            let blk = if discrete {
                let (r, t): (f64, f64) = (rng.random_range(0.1..0.9), rng.random_range(0.3..2.5));
                [[r * t.cos(), r * t.sin()], [-r * t.sin(), r * t.cos()]]
            } else {
                let (al, be, ga): (f64, f64, f64) =
                    (rng.random_range(0.2..1.2), rng.random_range(0.5..1.5), rng.random_range(0.5..1.5));
                [[-al, be], [-ga, -al]]
            };
            for p in 0..2 {
                for q in 0..2 {
                    a[(i + p, i + q)] = ee * blk[p][q];
                }
            }
            i += 2;
        } else {
            e[(i, i)] = ee;
            a[(i, i)] = ee * if discrete { rng.random_range(-0.9..0.9) } else { -rng.random_range(0.1..1.1) };
            i += 1;
        }
    }
    for j in 0..n {
        for r in 0..j {
            if r + 1 == j && a[(j, r)] != 0.0 {
                continue; // inside a 2x2 block
            }
            a[(r, j)] = 0.5 * rng.random_range(-1.0..1.0);
            e[(r, j)] = 0.5 * rng.random_range(-1.0..1.0);
        }
    }
    (a, e)
}

fn upper_b(n: usize, rng: &mut SmallRng) -> Mat<f64> {
    Mat::from_fn(n, n, |i, j| if i < j { rng.random_range(-1.0..1.0) } else if i == j { rng.random_range(0.1..1.0) } else { 0.0 })
}

// ---- SG03BV / SG03BU: mats = [A, E, B -> U]; scalars = [scale]; ints = [trans, perturbed] ----

fn sg03b_make(n: usize, rng: &mut SmallRng, discrete: bool) -> Problem {
    let trans = rng.random_range(0..2);
    let (a, e) = stable_schur(n, rng, discrete);
    Problem { mats: vec![a, e, upper_b(n, rng)], scalars: vec![0.0], ints: vec![trans, 0] }
}

fn sg03bv_make(n: usize, rng: &mut SmallRng) -> Problem {
    sg03b_make(n, rng, false)
}

fn sg03bu_make(n: usize, rng: &mut SmallRng) -> Problem {
    sg03b_make(n, rng, true)
}

type Sg03bFn = fn(Trans, faer::MatRef<'_, f64>, faer::MatRef<'_, f64>, faer::MatMut<'_, f64>) -> Result<sg03::Sg03bvOut, rlicot::Error>;

fn sg03b_rust(p: &mut Problem, f: Sg03bFn) -> Status {
    let trans = pick(&TRANS, p.ints[0]).0;
    let [a, e, b] = mats_of(p) else { unreachable!() };
    let r = f(trans, a.as_ref(), e.as_ref(), b.as_mut());
    if let Ok(o) = &r {
        p.scalars[0] = o.scale;
        p.ints[1] = o.perturbed as i32;
    }
    Status::from_result(&r)
}

fn sg03bv_rust(p: &mut Problem) -> Status {
    sg03b_rust(p, sg03::sg03bv)
}

fn sg03bu_rust(p: &mut Problem) -> Status {
    sg03b_rust(p, sg03::sg03bu)
}

type Sg03bFfi = unsafe extern "C" fn(*const u8, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32, *mut f64, *mut f64, *mut i32, usize);

fn sg03b_fortran(p: &mut Problem, f: Sg03bFfi) -> Status {
    let trans = pick(&TRANS, p.ints[0]).1;
    let mut scale = 0.0;
    let [a, e, b] = mats_of(p) else { unreachable!() };
    let mut n = dim(b.nrows());
    let (mut lda, mut lde, mut ldb, mut info) = (ld(a), ld(e), ld(b), 0);
    let mut dwork = vec![0.0; 6 * b.nrows() + 1];
    unsafe {
        f(&trans, &mut n, a.as_ptr_mut(), &mut lda, e.as_ptr_mut(), &mut lde, b.as_ptr_mut(), &mut ldb, &mut scale, dwork.as_mut_ptr(), &mut info, 1);
    }
    // INFO = 1 is a warning (perturbed Sylvester equation); the solution is still returned.
    if info == 1 {
        p.ints[1] = 1;
        info = 0;
    }
    p.scalars[0] = scale;
    Status::from_info(info)
}

fn sg03bv_fortran(p: &mut Problem) -> Status {
    sg03b_fortran(p, ffi::sg03bv_)
}

fn sg03bu_fortran(p: &mut Problem) -> Status {
    sg03b_fortran(p, ffi::sg03bu_)
}

/// A is 8 x 8 for N = 9: Rust "A"/"E", Fortran LDA < N (INFO = -4).
fn sg03b_bad_a() -> Problem {
    let b = Mat::from_fn(9, 9, |i, j| if i <= j { 1.0 } else { 0.0 });
    Problem { mats: vec![Mat::<f64>::identity(8, 8) * -1.0, Mat::identity(9, 9), b], scalars: vec![0.0], ints: vec![0, 0] }
}

// ---- SG03AD: mats = [A, E, Q, Z, X]; scalars = [scale, sep, ferr];
//      ints = [dico, job, fact, trans, uplo, perturbed] ----

const SG03AD_JOB: [(sg03::Sg03adJob, u8); 3] =
    [(sg03::Sg03adJob::Solution, b'X'), (sg03::Sg03adJob::Separation, b'S'), (sg03::Sg03adJob::Both, b'B')];
const DICO: [(Dico, u8); 2] = [(Dico::Continuous, b'C'), (Dico::Discrete, b'D')];

fn orthogonal(n: usize, rng: &mut SmallRng) -> Mat<f64> {
    if n == 0 {
        return Mat::zeros(0, 0);
    }
    random_mat(rng, n, n).qr().compute_Q()
}

fn sg03ad_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut ints = modes(rng, &[2, 3, 2, 2, 2]);
    ints.push(0);
    let (a, e, q, z) = if ints[2] == 1 {
        let (a, e) = stable_schur(n, rng, ints[0] == 1);
        (a, e, orthogonal(n, rng), orthogonal(n, rng))
    } else {
        let e = random_mat(rng, n, n) + Mat::<f64>::identity(n, n) * 2.0;
        (random_mat(rng, n, n), e, Mat::zeros(n, n), Mat::zeros(n, n))
    };
    let y = random_mat(rng, n, n);
    let x = Mat::from_fn(n, n, |i, j| y[(i, j)] + y[(j, i)]);
    Problem { mats: vec![a, e, q, z, x], scalars: vec![1.0, 0.0, 0.0], ints }
}

fn sg03ad_rust(p: &mut Problem) -> Status {
    let (dico, job, trans, uplo) = (pick(&DICO, p.ints[0]).0, pick(&SG03AD_JOB, p.ints[1]).0, pick(&TRANS, p.ints[3]).0, pick(&UPLO, p.ints[4]).0);
    let fact = p.ints[2] == 1;
    let [a, e, q, z, x] = mats_of(p) else { unreachable!() };
    let qz = if fact { Some((q.as_ref(), z.as_ref())) } else { None };
    let r = sg03::sg03ad(dico, job, trans, uplo, a.as_mut(), e.as_mut(), qz, x.as_mut());
    if let Ok(o) = &r {
        if !fact {
            q.copy_from(&o.q);
            z.copy_from(&o.z);
        }
        p.scalars = vec![o.scale, o.sep.unwrap_or(0.0), o.ferr.unwrap_or(0.0)];
        p.ints[5] = o.perturbed as i32;
    }
    Status::from_result(&r)
}

fn sg03ad_fortran(p: &mut Problem) -> Status {
    let (dico, job, trans, uplo) = (pick(&DICO, p.ints[0]).1, pick(&SG03AD_JOB, p.ints[1]).1, pick(&TRANS, p.ints[3]).1, pick(&UPLO, p.ints[4]).1);
    let fact = if p.ints[2] == 1 { b'F' } else { b'N' };
    let (mut scale, mut sep, mut ferr) = (1.0, 0.0, 0.0);
    let [a, e, q, z, x] = mats_of(p) else { unreachable!() };
    let nn = e.ncols();
    let mut n = dim(nn);
    let (mut lda, mut lde, mut ldq, mut ldz, mut ldx, mut info) = (ld(a), ld(e), ld(q), ld(z), ld(x), 0);
    let (mut ar, mut ai, mut be) = (vec![0.0; nn + 1], vec![0.0; nn + 1], vec![0.0; nn + 1]);
    let mut iwork = vec![0i32; nn * nn + 1];
    let mut ldwork = dim((2 * nn * nn).max(4 * nn).max(1));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::sg03ad_(&dico, &job, &fact, &trans, &uplo, &mut n, a.as_ptr_mut(), &mut lda, e.as_ptr_mut(), &mut lde,
            q.as_ptr_mut(), &mut ldq, z.as_ptr_mut(), &mut ldz, x.as_ptr_mut(), &mut ldx, &mut scale, &mut sep, &mut ferr,
            ar.as_mut_ptr(), ai.as_mut_ptr(), be.as_mut_ptr(), iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info,
            1, 1, 1, 1, 1);
    }
    // INFO = 3 / 4 are warnings (perturbed reduced equation); outputs are still valid.
    if info == 3 || info == 4 {
        p.ints[5] = 1;
        info = 0;
    }
    let jb = p.ints[1];
    p.scalars = vec![if jb == 1 { 1.0 } else { scale }, if jb == 0 { 0.0 } else { sep }, if jb == 2 { ferr } else { 0.0 }];
    Status::from_info(info)
}

/// For FACT = 'N' the generalized Schur form is not unique (faer's QZ versus
/// DGEGS with balancing): A, E, Q, Z and the basis-dependent SEP/FERR
/// estimates are masked; X and SCALE are basis-independent and compared.
fn sg03ad_clean(p: &mut Problem) {
    if p.ints[2] == 0 {
        for k in 0..4 {
            p.mats[k].fill(0.0);
        }
        p.scalars[1] = 0.0;
        p.scalars[2] = 0.0;
    }
}

/// A is 8 x 8 while X is 9 x 9 with N = 9 on the Fortran side: Rust "E", Fortran LDA < N (INFO = -8).
fn sg03ad_bad_a() -> Problem {
    Problem {
        mats: vec![Mat::identity(8, 8), Mat::identity(9, 9), Mat::identity(9, 9), Mat::identity(9, 9), Mat::identity(9, 9)],
        scalars: vec![1.0, 0.0, 0.0],
        ints: vec![0, 0, 0, 0, 0, 0],
    }
}

// ---- SB10KD: mats = [A, B, C, AK, BK, CK, DK]; scalars = [factor, rcond(4)] ----

fn sb10_dims(n: usize) -> (usize, usize) {
    (n / 2 + 1, n / 3 + 1)
}

fn sb10kd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, np) = sb10_dims(n);
    let a = random_mat(rng, n, n) * (0.9 / (n.max(1) as f64).sqrt());
    let mats = vec![a, random_mat(rng, n, m), random_mat(rng, np, n), Mat::zeros(n, n), Mat::zeros(n, np), Mat::zeros(m, n), Mat::zeros(m, np)];
    Problem { mats, scalars: vec![1.1, 0.0], ints: vec![] }
}

fn sb10kd_rust(p: &mut Problem) -> Status {
    let factor = p.scalars[0];
    let [a, b, c, ak, bk, ck, dk] = mats_of(p) else { unreachable!() };
    let r = sb10::sb10kd(a.as_ref(), b.as_ref(), c.as_ref(), factor);
    if let Ok(o) = &r {
        ak.copy_from(&o.ak);
        bk.copy_from(&o.bk);
        ck.copy_from(&o.ck);
        dk.copy_from(&o.dk);
        p.scalars[1] = o.rcond[3];
    }
    Status::from_result(&r)
}

fn sb10kd_fortran(p: &mut Problem) -> Status {
    let mut factor = p.scalars[0];
    let [a, b, c, ak, bk, ck, dk] = mats_of(p) else { unreachable!() };
    let (nn, mm, pp) = (a.nrows(), b.ncols(), c.nrows());
    let (mut n, mut m, mut np) = (dim(nn), dim(mm), dim(pp));
    let minwrk = 15 * nn * nn + 6 * nn + (14 * nn + 23).max(16 * nn).max(2 * nn + pp + mm).max(3 * (pp + mm))
        + (nn * nn).max(11 * nn * pp + 2 * mm * mm + 8 * pp * pp + 8 * mm * nn + 4 * mm * pp + pp);
    let mut ldwork = dim(minwrk);
    let mut dwork = vec![0.0; minwrk];
    let mut iwork = vec![0i32; 2 * nn.max(pp + mm) + 1];
    let mut bwork = vec![0i32; 2 * nn + 1];
    let mut rcond = [0.0; 4];
    let (mut lda, mut ldb, mut ldc, mut ldak, mut ldbk, mut ldck, mut lddk, mut info) =
        (ld(a), ld(b), ld(c), ld(ak), ld(bk), ld(ck), ld(dk), 0);
    unsafe {
        ffi::sb10kd_(&mut n, &mut m, &mut np, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc,
            &mut factor, ak.as_ptr_mut(), &mut ldak, bk.as_ptr_mut(), &mut ldbk, ck.as_ptr_mut(), &mut ldck,
            dk.as_ptr_mut(), &mut lddk, rcond.as_mut_ptr(), iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork,
            bwork.as_mut_ptr(), &mut info);
    }
    if info == 0 {
        p.scalars[1] = if nn == 0 || mm == 0 || pp == 0 { 1.0 } else { rcond[3] };
    }
    Status::from_info(info)
}

fn sb10kd_bad_factor() -> Problem {
    let mut p = sb10kd_make(3, &mut crate::rng(1));
    p.scalars[0] = 0.5;
    p
}

// ---- SB10ZD: mats = [A, B, C, D, AK, BK, CK, DK]; scalars = [factor, tol, rcond(3..6)] ----

fn sb10zd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, np) = sb10_dims(n);
    let a = random_mat(rng, n, n) * (0.9 / (n.max(1) as f64).sqrt());
    let mats = vec![a, random_mat(rng, n, m), random_mat(rng, np, n), random_mat(rng, np, m) * 0.5, Mat::zeros(n, n), Mat::zeros(n, np), Mat::zeros(m, n), Mat::zeros(m, np)];
    Problem { mats, scalars: vec![1.1, 0.0, 0.0, 0.0, 0.0, 0.0], ints: vec![] }
}

fn sb10zd_rust(p: &mut Problem) -> Status {
    let (factor, tol) = (p.scalars[0], p.scalars[1]);
    let [a, b, c, d, ak, bk, ck, dk] = mats_of(p) else { unreachable!() };
    let r = sb10::sb10zd(a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), factor, tol);
    if let Ok(o) = &r {
        ak.copy_from(&o.ak);
        bk.copy_from(&o.bk);
        ck.copy_from(&o.ck);
        dk.copy_from(&o.dk);
        p.scalars[2..6].copy_from_slice(&o.rcond[2..6]);
    }
    Status::from_result(&r)
}

fn sb10zd_fortran(p: &mut Problem) -> Status {
    let (mut factor, mut tol) = (p.scalars[0], p.scalars[1]);
    let [a, b, c, d, ak, bk, ck, dk] = mats_of(p) else { unreachable!() };
    let (nn, mm, pp) = (a.nrows(), b.ncols(), c.nrows());
    let (mut n, mut m, mut np) = (dim(nn), dim(mm), dim(pp));
    let minwrk = 16 * nn * nn + 5 * mm * mm + 7 * pp * pp + 6 * mm * nn + 7 * mm * pp + 7 * nn * pp + 6 * nn + 2 * (mm + pp)
        + (14 * nn + 23).max(16 * nn).max(2 * mm).max(2 * pp);
    let mut ldwork = dim(minwrk);
    let mut dwork = vec![0.0; minwrk];
    let mut iwork = vec![0i32; 2 * nn.max(pp + mm) + 1];
    let mut bwork = vec![0i32; 2 * nn + 1];
    let mut rcond = [0.0; 6];
    let (mut lda, mut ldb, mut ldc, mut ldd, mut ldak, mut ldbk, mut ldck, mut lddk, mut info) =
        (ld(a), ld(b), ld(c), ld(d), ld(ak), ld(bk), ld(ck), ld(dk), 0);
    unsafe {
        ffi::sb10zd_(&mut n, &mut m, &mut np, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc,
            d.as_ptr_mut(), &mut ldd, &mut factor, ak.as_ptr_mut(), &mut ldak, bk.as_ptr_mut(), &mut ldbk,
            ck.as_ptr_mut(), &mut ldck, dk.as_ptr_mut(), &mut lddk, rcond.as_mut_ptr(), &mut tol, iwork.as_mut_ptr(),
            dwork.as_mut_ptr(), &mut ldwork, bwork.as_mut_ptr(), &mut info);
    }
    if info == 0 {
        if nn == 0 || mm == 0 || pp == 0 {
            rcond = [1.0; 6];
        }
        p.scalars[2..6].copy_from_slice(&rcond[2..6]);
    }
    Status::from_info(info)
}

fn sb10zd_bad_tol() -> Problem {
    let mut p = sb10zd_make(3, &mut crate::rng(1));
    p.scalars[1] = 1.5;
    p
}
