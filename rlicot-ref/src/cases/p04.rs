//! Comparison cases for port group p04 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::s::sb02::{sb02mt, Sb02mtFact};
use rlicot::s::sb03::{sb03md, sb03ot, sb03pd, Sb03mdFact, Sb03mdJob};

const SB03_SIZES: &[usize] = &[8, 32, 64];
const DICOS: [(Dico, u8); 2] = [(Dico::Continuous, b'C'), (Dico::Discrete, b'D')];
const JOBS: [(Sb03mdJob, u8); 3] = [(Sb03mdJob::Solution, b'X'), (Sb03mdJob::Separation, b'S'), (Sb03mdJob::Both, b'B')];
const TRANS: [(Trans, u8); 2] = [(Trans::No, b'N'), (Trans::Yes, b'T')];
const UPLOS: [(Uplo, u8); 2] = [(Uplo::Upper, b'U'), (Uplo::Lower, b'L')];

/// Purpose: Registry entries for SB02MT, SB03MD, SB03OT and SB03PD.
/// Rationale: Inputs are well conditioned (stable or convergent A, separated eigenvalues) so the
/// Schur-based results agree to rounding; the Schur factors themselves are masked in `clean`
/// because they are determined only up to signs of the Schur vectors.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
pub const CASES: &[Case] = &[
    Case { name: "sb03md", sizes: SB03_SIZES, tol_k: 2000.0, make: sb03md_make, illegal: &[sb03md_bad_c], rust: sb03md_rust, fortran: sb03md_fortran, clean: clean_schur, ..Case::DEFAULT },
    Case { name: "sb03pd", sizes: SB03_SIZES, tol_k: 2000.0, make: sb03pd_make, illegal: &[sb03pd_bad_c], rust: sb03pd_rust, fortran: sb03pd_fortran, clean: clean_schur, ..Case::DEFAULT },
    Case { name: "sb03ot", sizes: SB03_SIZES, tol_k: 2000.0, make: sb03ot_make, illegal: &[sb03ot_bad_r], rust: sb03ot_rust, fortran: sb03ot_fortran, clean: sb03ot_clean, ..Case::DEFAULT },
    Case { name: "sb02mt", tol_k: 500.0, make: sb02mt_make, illegal: &[sb02mt_bad_r], rust: sb02mt_rust, fortran: sb02mt_fortran, ..Case::DEFAULT },
];

// ---- SB03MD / SB03PD. mats = [A, U, C]; scalars = [scale, sep, ferr]; ints = [dico, job, trana, info-flag, fact] ----
/// Fortran leading dimension that reproduces a Rust shape error: a matrix with
/// fewer rows than `need` is passed with LD = its row count.
fn ld_or_short(a: &Mat<f64>, need: usize) -> i32 {
    if a.nrows() < need { dim(a.nrows().max(1)) } else { ld(a) }
}
fn lyap_make(n: usize, rng: &mut SmallRng, dico: i32) -> Problem {
    let s = 0.5 / (n.max(1) as f64).sqrt();
    let mut a = random_mat(rng, n, n);
    for j in 0..n {
        for i in 0..n {
            a[(i, j)] *= s;
        }
        if dico == 0 {
            a[(j, j)] -= 1.5;
        }
    }
    let r = random_mat(rng, n, n);
    let c: Mat<f64> = &r + r.transpose();
    let fact = rng.random_range(0..2);
    let mut u = Mat::zeros(n, n);
    if fact == 1 {
        let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
        rlicot::la::dgees::dgees(a.as_mut(), u.as_mut(), &mut wr, &mut wi).expect("Schur form of the test matrix");
    }
    Problem {
        mats: vec![a, u, c],
        scalars: vec![0.0; 3],
        ints: vec![dico, rng.random_range(0..3), rng.random_range(0..2), 0, fact],
    }
}
fn sb03md_make(n: usize, rng: &mut SmallRng) -> Problem {
    let d = rng.random_range(0..2);
    lyap_make(n, rng, d)
}
fn sb03pd_make(n: usize, rng: &mut SmallRng) -> Problem {
    lyap_make(n, rng, 1)
}
fn store_md(p: &mut Problem, r: &Result<rlicot::s::sb03::Sb03md, rlicot::Error>) -> Status {
    if let Ok(o) = r {
        p.scalars = vec![o.scale, o.sep.unwrap_or(0.0), o.ferr.unwrap_or(0.0)];
        p.ints[3] = o.perturbed as i32;
    }
    Status::from_result(r)
}
fn fact_of(p: &Problem) -> (Sb03mdFact, u8) {
    if p.ints[4] == 1 { (Sb03mdFact::Factored, b'F') } else { (Sb03mdFact::NotFactored, b'N') }
}
fn sb03md_rust(p: &mut Problem) -> Status {
    let (dico, job, tr) = (DICOS[p.ints[0] as usize].0, JOBS[p.ints[1] as usize].0, TRANS[p.ints[2] as usize].0);
    let fact = fact_of(p).0;
    let [a, u, c] = &mut p.mats[..] else { unreachable!() };
    let r = sb03md(dico, job, fact, tr, a.as_mut(), u.as_mut(), c.as_mut());
    store_md(p, &r)
}
fn sb03pd_rust(p: &mut Problem) -> Status {
    let (job, tr) = (JOBS[p.ints[1] as usize].0, TRANS[p.ints[2] as usize].0);
    let fact = fact_of(p).0;
    let [a, u, c] = &mut p.mats[..] else { unreachable!() };
    let r = sb03pd(job, fact, tr, a.as_mut(), u.as_mut(), c.as_mut());
    store_md(p, &r)
}
fn lyap_fortran(p: &mut Problem, pd: bool) -> Status {
    let (dico, job, tr) = (DICOS[p.ints[0] as usize].1, JOBS[p.ints[1] as usize].1, TRANS[p.ints[2] as usize].1);
    let f = fact_of(p).1;
    let [a, u, c] = &mut p.mats[..] else { unreachable!() };
    let nn = a.nrows();
    let (mut n, mut lda, mut ldu, mut ldc) = (dim(nn), ld(a), ld(u), ld_or_short(c, nn));
    let (mut scale, mut sep, mut ferr) = (0.0, 0.0, 0.0);
    let mut wr = vec![0.0; nn.max(1)];
    let mut wi = vec![0.0; nn.max(1)];
    let mut iwork = vec![0i32; (nn * nn).max(1)];
    let mut ldwork = dim(4 * nn * nn + 8 * nn + 8);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut info = 0;
    unsafe {
        if pd {
            ffi::sb03pd_(&job, &f, &tr, &mut n, a.as_ptr_mut(), &mut lda, u.as_ptr_mut(), &mut ldu, c.as_ptr_mut(), &mut ldc, &mut scale, &mut sep, &mut ferr, wr.as_mut_ptr(), wi.as_mut_ptr(), iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1);
        } else {
            ffi::sb03md_(&dico, &job, &f, &tr, &mut n, a.as_ptr_mut(), &mut lda, u.as_ptr_mut(), &mut ldu, c.as_ptr_mut(), &mut ldc, &mut scale, &mut sep, &mut ferr, wr.as_mut_ptr(), wi.as_mut_ptr(), iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1, 1);
        }
    }
    if info < 0 {
        return Status::IllegalArgument;
    }
    if info == nn as i32 + 1 {
        p.ints[3] = 1;
        info = 0;
    }
    if info == 0 {
        let wantx = job == b'X';
        let wantb = job == b'B';
        p.scalars = vec![if job == b'S' { 0.0 } else { scale }, if wantx { 0.0 } else { sep }, if wantb { ferr } else { 0.0 }];
    }
    Status::from_info(info)
}
fn sb03md_fortran(p: &mut Problem) -> Status {
    lyap_fortran(p, false)
}
fn sb03pd_fortran(p: &mut Problem) -> Status {
    lyap_fortran(p, true)
}
/// Purpose: Mask the Schur factors A and U, SCALE for JOB = 'S', and SEP/FERR for FACT = 'N'.
/// Rationale: Schur vectors are unique only up to sign, and the port's DGEES can pick other signs than
/// LAPACK's. X is invariant, but the DLACON estimate of SEP depends on the Schur basis (diagnosed:
/// with the same Schur form supplied, FACT = 'F', SEP agrees to the last bit), so SEP/FERR are compared for FACT = 'F' only.
/// Constraints: SB03PD's Fortran overwrites INFO = N+1 with the second MB01RD's INFO, so the discrete flag is masked for both.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
fn clean_schur(p: &mut Problem) {
    let n = p.mats[0].nrows();
    p.mats[0] = Mat::zeros(n, n);
    p.mats[1] = Mat::zeros(n, n);
    if p.ints[1] == 1 {
        p.scalars[0] = 0.0;
    }
    if p.ints[4] == 0 {
        p.scalars[1] = 0.0;
        p.scalars[2] = 0.0;
    }
    if p.ints[0] == 1 {
        p.ints[3] = 0;
    }
}
fn sb03md_bad_c() -> Problem {
    let mut p = lyap_make(3, &mut crate::rng(1), 0);
    p.ints[1] = 0;
    p.mats[2] = Mat::zeros(2, 3);
    p
}
fn sb03pd_bad_c() -> Problem {
    let mut p = sb03md_bad_c();
    p.ints[0] = 1;
    p
}

// ---- SB03OT. mats = [S, R]; scalars = [scale]; ints = [discr, ltrans, perturbed] ----
fn sb03ot_make(n: usize, rng: &mut SmallRng) -> Problem {
    let discr = rng.random_range(0..2);
    let mut s = Mat::<f64>::zeros(n, n);
    let off = 0.3 / (n.max(1) as f64).sqrt();
    for j in 0..n {
        for i in 0..j {
            s[(i, j)] = off * rng.random_range(-1.0..1.0);
        }
    }
    let mut i = 0;
    while i < n {
        let (re, im): (f64, f64) = if discr == 1 {
            (rng.random_range(-0.6..0.6), rng.random_range(0.1..0.5))
        } else {
            (rng.random_range(-2.0..-0.5), rng.random_range(0.2..1.5))
        };
        if i + 1 < n && rng.random_range(0..2) == 1 {
            // Standardized block [re b; c re] with b*c = -im^2.
            let b = im * rng.random_range(0.5..2.0);
            s[(i, i)] = re;
            s[(i + 1, i + 1)] = re;
            s[(i, i + 1)] = b;
            s[(i + 1, i)] = -im * im / b;
            i += 2;
        } else {
            s[(i, i)] = re;
            i += 1;
        }
    }
    let mut r = random_mat(rng, n, n);
    keep_triangle(&mut r, true);
    Problem { mats: vec![s, r], scalars: vec![0.0], ints: vec![discr, rng.random_range(0..2), 0] }
}
fn sb03ot_rust(p: &mut Problem) -> Status {
    let (discr, lt) = (p.ints[0] == 1, p.ints[1] == 1);
    let [s, r] = &mut p.mats[..] else { unreachable!() };
    let res = sb03ot(discr, lt, s.as_ref(), r.as_mut());
    if let Ok((sc, pert)) = res {
        p.scalars[0] = sc;
        p.ints[2] = pert as i32;
    }
    Status::from_result(&res)
}
fn sb03ot_fortran(p: &mut Problem) -> Status {
    let (mut discr, mut lt) = (p.ints[0], p.ints[1]);
    let [s, r] = &mut p.mats[..] else { unreachable!() };
    let nn = s.nrows();
    let (mut n, mut lds, mut ldr) = (dim(nn), ld(s), ld_or_short(r, nn));
    let mut scale = 0.0;
    let mut dwork = vec![0.0; 4 * nn + 4];
    let mut info = 0;
    unsafe { ffi::sb03ot_(&mut discr, &mut lt, &mut n, s.as_ptr_mut(), &mut lds, r.as_ptr_mut(), &mut ldr, &mut scale, dwork.as_mut_ptr(), &mut info) };
    if info == 1 {
        p.ints[2] = 1;
        info = 0;
    }
    if info == 0 {
        p.scalars[0] = scale;
    }
    Status::from_info(info)
}
/// Purpose: Compare only the upper triangle of the factor U.
/// Rationale: The strict lower part of R is not referenced and holds leftovers.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
fn sb03ot_clean(p: &mut Problem) {
    keep_triangle(&mut p.mats[1], true);
}
fn sb03ot_bad_r() -> Problem {
    let mut p = sb03ot_make(3, &mut crate::rng(2));
    p.mats[1] = Mat::zeros(2, 3);
    p
}

// ---- SB02MT. mats = [A, B, Q, R, L, G]; ints = [jobg, jobl, uplo, indefinite, oufact, ipiv...] ----
fn sb02mt_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = (n / 2).max(1);
    let indef = rng.random_range(0..2);
    let x = random_mat(rng, m, m);
    let mut r: Mat<f64> = &x * x.transpose();
    for i in 0..m {
        r[(i, i)] += if indef == 1 && i % 2 == 1 { -(m as f64) - 1.0 } else { 1.0 };
    }
    let mut ints = vec![rng.random_range(0..2), rng.random_range(0..2), rng.random_range(0..2), indef, 0];
    ints.extend(std::iter::repeat_n(0, m));
    Problem {
        mats: vec![random_mat(rng, n, n), random_mat(rng, n, m), random_mat(rng, n, n), r, random_mat(rng, n, m), Mat::zeros(n, n)],
        scalars: vec![],
        ints,
    }
}
fn sb02mt_rust(p: &mut Problem) -> Status {
    let (jobg, jobl, uplo) = (p.ints[0] == 1, p.ints[1] == 1, UPLOS[p.ints[2] as usize].0);
    let [a, b, q, r, l, g] = &mut p.mats[..] else { unreachable!() };
    let mut ipiv = vec![];
    let res = sb02mt(jobg, jobl, Sb02mtFact::NotFactored, uplo, a.as_mut(), b.as_mut(), q.as_mut(), r.as_mut(), l.as_mut(), &mut ipiv, g.as_mut());
    if let Ok(o) = &res {
        p.ints[4] = o.oufact;
        if o.oufact == 2 {
            for (k, v) in ipiv.iter().enumerate() {
                p.ints[5 + k] = *v as i32;
            }
        }
    }
    Status::from_result(&res)
}
fn sb02mt_fortran(p: &mut Problem) -> Status {
    let jobg = if p.ints[0] == 1 { b'G' } else { b'N' };
    let jobl = if p.ints[1] == 1 { b'N' } else { b'Z' };
    let uplo = UPLOS[p.ints[2] as usize].1;
    let [a, b, q, r, l, g] = &mut p.mats[..] else { unreachable!() };
    let (nn, mm) = (b.nrows(), b.ncols());
    let (mut n, mut m) = (dim(nn), dim(mm));
    let (mut lda, mut ldb, mut ldq, mut ldr, mut ldl, mut ldg) = (ld(a), ld(b), ld(q), ld_or_short(r, mm), ld(l), ld(g));
    let mut ipiv = vec![0i32; mm.max(1)];
    let mut iwork = vec![0i32; mm.max(1)];
    let mut ldwork = dim((nn * mm).max(3 * mm).max(2) + 64 * mm);
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut oufact, mut info) = (0, 0);
    let fact = b'N';
    unsafe {
        ffi::sb02mt_(&jobg, &jobl, &fact, &uplo, &mut n, &mut m, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, q.as_ptr_mut(), &mut ldq, r.as_ptr_mut(), &mut ldr, l.as_ptr_mut(), &mut ldl, ipiv.as_mut_ptr(), &mut oufact, g.as_ptr_mut(), &mut ldg, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1, 1);
    }
    if info == 0 {
        // OUFACT is not set when nothing is computed (N = 0, M = 0, or JOBG = 'N' and JOBL = 'Z').
        p.ints[4] = if nn == 0 || mm == 0 || (jobg == b'N' && jobl == b'Z') { 0 } else { oufact };
        if oufact == 2 {
            for k in 0..mm {
                p.ints[5 + k] = ipiv[k];
            }
        }
    }
    Status::from_info(info)
}
fn sb02mt_bad_r() -> Problem {
    let mut p = sb02mt_make(4, &mut crate::rng(3));
    p.mats[3] = Mat::zeros(1, 2);
    p
}
