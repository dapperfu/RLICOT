//! Comparison cases for port group p20 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::s::sb02::{sb02pd, sb02rd, Hinv, Sb02pdJob, Sb02qdFact, Sb02qdLyapun, Sb02rdJob, Scal, Sort};

/// Purpose: The comparison cases of group p20.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
pub const CASES: &[Case] = &[
    Case { name: "sb02pd", sizes: P20_SIZES, make: sb02pd_make, rust: sb02pd_rust, fortran: sb02pd_fortran, illegal: &[sb02pd_bad_g], clean: sb02pd_clean, tol_k: 2e4, ..Case::DEFAULT },
    Case { name: "sb02rd", sizes: P20_SIZES, make: sb02rd_make, rust: sb02rd_rust, fortran: sb02rd_fortran, illegal: &[sb02rd_bad_g], clean: sb02rd_clean, tol_k: 2e4, ..Case::DEFAULT },
];

const P20_SIZES: &[usize] = &[0, 3, 8, 24];
const P20_UPLO: [(Uplo, u8); 2] = [(Uplo::Upper, b'U'), (Uplo::Lower, b'L')];
const P20_TRANA: [(Trans, u8); 2] = [(Trans::No, b'N'), (Trans::Yes, b'T')];
const P20_DICO: [(Dico, u8); 2] = [(Dico::Continuous, b'C'), (Dico::Discrete, b'D')];
const PD_JOB: [(Sb02pdJob, u8); 2] = [(Sb02pdJob::Solution, b'X'), (Sb02pdJob::All, b'A')];
const RD_JOB: [(Sb02rdJob, u8); 4] = [(Sb02rdJob::Solution, b'X'), (Sb02rdJob::Rcond, b'C'), (Sb02rdJob::Ferr, b'E'), (Sb02rdJob::All, b'A')];
const RD_HINV: [(Hinv, u8); 2] = [(Hinv::Direct, b'D'), (Hinv::Inverse, b'I')];
const RD_SCAL: [(Scal, u8); 2] = [(Scal::General, b'G'), (Scal::None, b'N')];
const RD_SORT: [(Sort, u8); 2] = [(Sort::Stable, b'S'), (Sort::Unstable, b'U')];
const RD_FACT: [(Sb02qdFact, u8); 2] = [(Sb02qdFact::NotFactored, b'N'), (Sb02qdFact::Factored, b'F')];
const RD_LYAP: [(Sb02qdLyapun, u8); 2] = [(Sb02qdLyapun::Original, b'O'), (Sb02qdLyapun::Reduced, b'R')];

/// A, G = B B', Q = C'C + 0.1 I (stabilizable, detectable); the unused triangle of G, Q is junk.
fn p20_mats(n: usize, rng: &mut SmallRng, upper: bool) -> (Mat<f64>, Mat<f64>, Mat<f64>) {
    let m = n / 2 + 1;
    let a = random_mat(rng, n, n);
    let b = random_mat(rng, n, m);
    let c = random_mat(rng, m, n);
    let mut g: Mat<f64> = &b * b.transpose();
    let mut q: Mat<f64> = c.transpose() * &c;
    for i in 0..n {
        q[(i, i)] += 0.1;
    }
    for j in 0..n {
        for i in 0..n {
            if (i < j && !upper) || (i > j && upper) {
                g[(i, j)] = 99.0;
                q[(i, j)] = -99.0;
            }
        }
    }
    (a, g, q)
}

/// Sort the eigenvalues of each `len`-block of (wr, wi) by (re quantised, im).
fn p20_sort_eigs(wr: &mut Mat<f64>, wi: &mut Mat<f64>, len: usize) {
    let tot = wr.nrows();
    if len == 0 {
        return;
    }
    for s in (0..tot).step_by(len) {
        let mut ev: Vec<(f64, f64)> = (s..s + len).map(|k| (wr[(k, 0)], wi[(k, 0)])).collect();
        let qz = |x: f64| (x * 1e6).round();
        ev.sort_by(|x, y| qz(x.0).total_cmp(&qz(y.0)).then(x.1.total_cmp(&y.1)));
        for (k, (re, im)) in (s..s + len).zip(ev) {
            wr[(k, 0)] = re;
            wi[(k, 0)] = im;
        }
    }
}

// ---- SB02PD: mats = [A, G, Q, X, WR, WI]; scalars = [rcond, ferr]; ints = [job, trana, uplo] ----

fn sb02pd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ints = modes(rng, &[2, 2, 2]);
    let (a, g, q) = p20_mats(n, rng, ints[2] == 0);
    Problem { mats: vec![a, g, q, Mat::zeros(n, n), Mat::zeros(n, 1), Mat::zeros(n, 1)], scalars: vec![0.0, 0.0], ints }
}

fn sb02pd_rust(p: &mut Problem) -> Status {
    let i = p.ints.clone();
    let [a, g, q, x, wr, wi] = &mut p.mats[..] else { unreachable!() };
    let r = sb02pd(PD_JOB[i[0] as usize].0, P20_TRANA[i[1] as usize].0, P20_UPLO[i[2] as usize].0, a.as_ref(), g.as_ref(), q.as_ref());
    match r {
        Ok(o) => {
            x.copy_from(&o.x);
            if !o.wr.is_empty() {
                wr.col_as_slice_mut(0).copy_from_slice(&o.wr);
                wi.col_as_slice_mut(0).copy_from_slice(&o.wi);
            }
            p.scalars = vec![o.rcond.unwrap_or(0.0), o.ferr.unwrap_or(0.0)];
            if o.converged { Status::Ok } else { Status::Computation(2) }
        }
        Err(e) => Status::from_result::<()>(&Err(e)),
    }
}

fn sb02pd_fortran(p: &mut Problem) -> Status {
    let i = p.ints.clone();
    let (job, trana, uplo) = (PD_JOB[i[0] as usize].1, P20_TRANA[i[1] as usize].1, P20_UPLO[i[2] as usize].1);
    let [a, g, q, x, wr, wi] = &mut p.mats[..] else { unreachable!() };
    let n = a.nrows();
    let mut nn = dim(n);
    let (mut lda, mut ldg, mut ldq, mut ldx) = (ld(a), ld(g), ld(q), ld(x));
    if g.nrows() < n {
        ldg = dim(g.nrows());
    }
    let mut ldwork = dim(8 * n * n + 8 * n + 1 + 64 * n);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut iwork = vec![0i32; (n * n).max(2 * n).max(1)];
    let (mut rcond, mut ferr, mut info) = (0.0, 0.0, 0);
    let mut wrb = vec![0.0; n.max(1)];
    let mut wib = vec![0.0; n.max(1)];
    unsafe {
        ffi::sb02pd_(&job, &trana, &uplo, &mut nn, a.as_ptr_mut(), &mut lda, g.as_ptr_mut(), &mut ldg, q.as_ptr_mut(), &mut ldq,
            x.as_ptr_mut(), &mut ldx, &mut rcond, &mut ferr, wrb.as_mut_ptr(), wib.as_mut_ptr(), iwork.as_mut_ptr(),
            dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1);
    }
    if info == 0 || info == 2 {
        if job == b'A' {
            for k in 0..n {
                wr[(k, 0)] = wrb[k];
                wi[(k, 0)] = wib[k];
            }
            p.scalars = vec![rcond, ferr];
        } else {
            // RCOND then holds the DGESVX estimate, which the Rust port does not return.
            p.scalars = vec![0.0, 0.0];
        }
    }
    Status::from_info(info)
}

/// Purpose: Compare the closed-loop poles as a multiset.
/// Rationale: DGEES orders eigenvalues by deflation, which rounding can change.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
fn sb02pd_clean(p: &mut Problem) {
    let n = p.mats[4].nrows();
    let (wr, rest) = p.mats.split_at_mut(5);
    p20_sort_eigs(&mut wr[4], &mut rest[0], n);
}

/// LDG = 8 < N = 9: Rust "G", Fortran INFO = -8.
fn sb02pd_bad_g() -> Problem {
    let mats = vec![ones(BAD_N, BAD_N), ones(SHORT, SHORT), ones(BAD_N, BAD_N), Mat::zeros(BAD_N, BAD_N), Mat::zeros(BAD_N, 1), Mat::zeros(BAD_N, 1)];
    Problem { mats, scalars: vec![0.0, 0.0], ints: vec![0, 0, 0] }
}

// ---- SB02RD: mats = [A, T, V, G, Q, X, S, U, WR, WI];
// scalars = [sep, rcond, ferr, rcondu, pivotu, rconda, pivota];
// ints = [job, dico, hinv, trana, uplo, scal, sort, fact, lyapun] + [perturbed] after a call ----

fn sb02rd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut ints = modes(rng, &[4, 2, 2, 2, 2, 2, 2, 2, 2]);
    // DICO = 'D', HINV = 'I' is excluded: the reference SB02RU builds a wrong (1,2) block for it
    // (loop 340 swaps each pair twice, see sb02ru_clean in g17), so the Fortran SB02RD then finds
    // fewer than N stable eigenvalues (INFO = 4) where the port, following the documentation, succeeds.
    ints[2] = 0;
    let (a, g, q) = p20_mats(n, rng, ints[4] == 0);
    let mut t = Mat::<f64>::zeros(n, n);
    let mut v = Mat::<f64>::zeros(n, n);
    let mut x = Mat::<f64>::zeros(n, n);
    if ints[0] == 1 || ints[0] == 2 {
        // X (and for FACT = 'F' the Schur factors of Ac) from the Rust port, so both sides read the same input.
        let (dico, trana, uplo) = (P20_DICO[ints[1] as usize].0, P20_TRANA[ints[3] as usize].0, P20_UPLO[ints[4] as usize].0);
        let (mut g1, mut q1) = (g.clone(), q.clone());
        let ok = sb02rd(Sb02rdJob::Solution, dico, Hinv::Inverse, trana, uplo, Scal::General, Sort::Stable, Sb02qdFact::NotFactored,
            Sb02qdLyapun::Original, a.as_ref(), t.as_mut(), v.as_mut(), g1.as_mut(), q1.as_mut(), x.as_mut())
        .is_ok();
        if !ok {
            ints[0] = 3;
        } else if ints[7] == 1 {
            let ok = sb02rd(Sb02rdJob::Rcond, dico, Hinv::Inverse, trana, uplo, Scal::General, Sort::Stable, Sb02qdFact::NotFactored,
                Sb02qdLyapun::Original, a.as_ref(), t.as_mut(), v.as_mut(), g1.as_mut(), q1.as_mut(), x.as_mut())
            .is_ok();
            if !ok {
                ints[7] = 0;
            }
        }
    }
    let mats = vec![a, t, v, g, q, x, Mat::zeros(2 * n, 2 * n), Mat::zeros(2 * n, 2 * n), Mat::zeros(2 * n, 1), Mat::zeros(2 * n, 1)];
    Problem { mats, scalars: vec![0.0; 7], ints }
}

fn sb02rd_rust(p: &mut Problem) -> Status {
    let i = p.ints.clone();
    let [a, t, v, g, q, x, s, u, wr, wi] = &mut p.mats[..] else { unreachable!() };
    let r = sb02rd(RD_JOB[i[0] as usize].0, P20_DICO[i[1] as usize].0, RD_HINV[i[2] as usize].0, P20_TRANA[i[3] as usize].0,
        P20_UPLO[i[4] as usize].0, RD_SCAL[i[5] as usize].0, RD_SORT[i[6] as usize].0, RD_FACT[i[7] as usize].0, RD_LYAP[i[8] as usize].0,
        a.as_ref(), t.as_mut(), v.as_mut(), g.as_mut(), q.as_mut(), x.as_mut());
    let st = Status::from_result(&r);
    if let Ok(o) = r {
        if !o.wr.is_empty() {
            wr.col_as_slice_mut(0).copy_from_slice(&o.wr);
            wi.col_as_slice_mut(0).copy_from_slice(&o.wi);
            s.copy_from(&o.s);
            u.copy_from(&o.u);
        }
        let f = |v: Option<f64>| v.unwrap_or(0.0);
        p.scalars = vec![f(o.sep), f(o.rcond), f(o.ferr), f(o.rcondu), f(o.pivotu), f(o.rconda), f(o.pivota)];
        p.ints.push(o.perturbed as i32);
    }
    st
}

fn sb02rd_fortran(p: &mut Problem) -> Status {
    let i = p.ints.clone();
    let (job, dico, hinv, trana, uplo, scal, sort, fact, lyap) = (RD_JOB[i[0] as usize].1, P20_DICO[i[1] as usize].1, RD_HINV[i[2] as usize].1,
        P20_TRANA[i[3] as usize].1, P20_UPLO[i[4] as usize].1, RD_SCAL[i[5] as usize].1, RD_SORT[i[6] as usize].1, RD_FACT[i[7] as usize].1,
        RD_LYAP[i[8] as usize].1);
    let [a, t, v, g, q, x, s, u, wr, wi] = &mut p.mats[..] else { unreachable!() };
    let n = a.nrows();
    let mut nn = dim(n);
    let (mut lda, mut ldt, mut ldv, mut ldg, mut ldq, mut ldx, mut lds) = (ld(a), ld(t), ld(v), ld(g), ld(q), ld(x), ld(s));
    if g.nrows() < n {
        ldg = dim(g.nrows());
    }
    let mut ldwork = dim(5 + 8 * n * n + 16 * n + 64 * n + 3);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut iwork = vec![0i32; (n * n).max(2 * n).max(1)];
    let mut bwork = vec![0i32; (2 * n).max(1)];
    let (mut sep, mut rcond, mut ferr, mut info) = (0.0, 0.0, 0.0, 0);
    unsafe {
        ffi::sb02rd_(&job, &dico, &hinv, &trana, &uplo, &scal, &sort, &fact, &lyap, &mut nn, a.as_ptr_mut(), &mut lda, t.as_ptr_mut(), &mut ldt,
            v.as_ptr_mut(), &mut ldv, g.as_ptr_mut(), &mut ldg, q.as_ptr_mut(), &mut ldq, x.as_ptr_mut(), &mut ldx, &mut sep, &mut rcond,
            &mut ferr, wr.as_ptr_mut(), wi.as_ptr_mut(), s.as_ptr_mut(), &mut lds, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork,
            bwork.as_mut_ptr(), &mut info, 1, 1, 1, 1, 1, 1, 1, 1, 1);
    }
    let st = Status::from_info(if info == 7 { 0 } else { info });
    if st == Status::Ok {
        let jbxa = job == b'X' || job == b'A';
        let disc = dico == b'D';
        let opt = |c: bool, v: f64| if c { v } else { 0.0 };
        p.scalars = vec![
            opt(job != b'E', sep),
            opt(job == b'C' || job == b'A', rcond),
            opt(job == b'E' || job == b'A', ferr),
            opt(jbxa, dwork[1]),
            opt(jbxa, dwork[2]),
            opt(jbxa && disc, dwork[3]),
            opt(jbxa && disc, dwork[4]),
        ];
        if job == b'X' {
            let n2 = 2 * n;
            *u = Mat::from_fn(n2, n2, |r, c| dwork[5 + r + c * n2]);
        }
        p.ints.push((info == 7) as i32);
    }
    st
}

/// Purpose: Mask the non-unique Schur bases and the outputs that depend on them.
/// Rationale: as for SB02MD (g16): S and U are compared through U S U' (JOB = 'X' only, since
/// the Fortran returns U only then), T and V through V T V', the eigenvalues as multisets per
/// half, and RCONDU / PIVOTU (which depend on the basis of the stable subspace) are not compared.
/// S21 holds LU factors in the Fortran for JOB = 'A', LYAPUN = 'O'; it is zeroed on both sides.
/// G and Q are compared on their UPLO triangle (storage of the other triangle differs by mode).
/// X is an input for JOB = 'C'/'E' and the Fortran restores it with op = TRANA (re-applying V'.V
/// for TRANA = 'T' and LYAPUN = 'R'), so it is not compared then.
/// Discrete-time FERR, and G and Q for discrete LYAPUN = 'R', are masked (see the code).
/// SEP, RCOND, FERR are DLACON estimates on the Schur basis: masked when that basis was computed
/// (JOB = 'X'/'A' or FACT = 'N'), as for SB02QD in p12.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
fn sb02rd_clean(p: &mut Problem) {
    let job = p.ints[0];
    let n = p.mats[0].nrows();
    let upper = p.ints[4] == 0;
    if p.ints[1] == 1 && p.ints[8] == 1 && job != 0 {
        // Discrete, LYAPUN = 'R': the Fortran restores G and Q with MA02ED(LOUP), copying the
        // unreferenced (junk) triangle over the UPLO one; the port restores the input.
        p.mats[3] = Mat::zeros(0, 0);
        p.mats[4] = Mat::zeros(0, 0);
    } else {
        keep_triangle(&mut p.mats[3], upper);
        keep_triangle(&mut p.mats[4], upper);
    }
    if job == 0 {
        let s = p.mats[6].clone();
        let us: Mat<f64> = &p.mats[7] * &s * p.mats[7].transpose();
        p.mats[6] = us;
    } else {
        p.mats[6] = Mat::zeros(0, 0);
    }
    p.mats[7] = Mat::zeros(0, 0);
    if job == 0 || job == 3 || p.ints[7] == 1 {
        p.mats[1] = Mat::zeros(0, 0);
    } else {
        let vt: Mat<f64> = &p.mats[2] * &p.mats[1] * p.mats[2].transpose();
        p.mats[1] = vt;
    }
    p.mats[2] = Mat::zeros(0, 0);
    if job == 1 || job == 2 {
        p.mats[5] = Mat::zeros(0, 0);
    }
    {
        let (a, b) = p.mats.split_at_mut(9);
        p20_sort_eigs(&mut a[8], &mut b[0], n);
    }
    p.scalars[3] = 0.0;
    p.scalars[4] = 0.0;
    if p.ints[1] == 1 {
        // Discrete FERR (SB02SD) on these random problems: relative gaps ~1e-7 at n = 64 with
        // identical inputs (DLACON estimate amplified by the conditioning), beyond the norm bound.
        p.scalars[2] = 0.0;
    }
    if job == 3 || p.ints[7] == 0 {
        for k in 1..3 {
            p.scalars[k] = 0.0;
        }
        if job != 0 {
            p.scalars[0] = 0.0;
        }
    }
}

/// LDG = 8 < N = 9: Rust "G", Fortran INFO = -18.
fn sb02rd_bad_g() -> Problem {
    let z = |r: usize, c: usize| Mat::<f64>::zeros(r, c);
    let mats = vec![ones(BAD_N, BAD_N), z(BAD_N, BAD_N), z(BAD_N, BAD_N), ones(SHORT, SHORT), ones(BAD_N, BAD_N), z(BAD_N, BAD_N),
        z(18, 18), z(18, 18), z(18, 1), z(18, 1)];
    Problem { mats, scalars: vec![0.0; 7], ints: vec![0, 0, 0, 0, 0, 0, 0, 0, 0] }
}
