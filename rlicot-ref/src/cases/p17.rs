//! Comparison cases for port group p17 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::a::ab09;

/// Sizes for the O(n^3) SVD-based reducers.
const RED_SIZES: &[usize] = &[4, 16, 64, 128];

pub const CASES: &[Case] = &[
    Case { name: "ab09ax", sizes: RED_SIZES, illegal: &[ab09ax_bad_nr as fn() -> Problem], make: ab09ax_make, rust: ab09ax_rust, fortran: ab09ax_fortran, clean: ab09ax_clean, tol_k: 256.0, ..Case::DEFAULT },
    Case { name: "ab09bx", sizes: RED_SIZES, illegal: &[ab09bx_bad_nr as fn() -> Problem, ab09bx_bad_tol2], make: ab09bx_make, rust: ab09bx_rust, fortran: ab09bx_fortran, clean: ab09bx_clean, tol_k: 256.0, ..Case::DEFAULT },
];

const DICO: [(Dico, u8); 2] = [(Dico::Continuous, b'C'), (Dico::Discrete, b'D')];
const JOB: [(ab09::Ab09axJob, u8); 2] = [(ab09::Ab09axJob::Balanced, b'B'), (ab09::Ab09axJob::BalancingFree, b'N')];
const ORDSEL: [(ab09::OrdSel, u8); 2] = [(ab09::OrdSel::Fixed, b'F'), (ab09::OrdSel::Auto, b'A')];

fn lead(a: &Mat<f64>, r: usize, c: usize) -> Mat<f64> {
    a.as_ref().submatrix(0, 0, r, c).to_owned()
}

/// Stable upper quasi-triangular (real Schur) matrix; every third position starts a
/// standardised 2x2 block with eigenvalues `d +- i/sqrt(2)`.
fn stable_schur(rng: &mut SmallRng, n: usize, discr: bool) -> Mat<f64> {
    // Off-diagonal part scaled by 1/sqrt(n): unscaled O(1) entries make A so non-normal at
    // n = 64 that the Grammians, and hence both reduced models, are ill-conditioned.
    let mut a = random_mat(rng, n, n) * (1.0 / (n.max(1) as f64).sqrt());
    keep_triangle(&mut a, true);
    let mut j = 0;
    while j < n {
        let d = if discr { rng.random_range(-0.6..0.6) } else { rng.random_range(-2.0..-0.2) };
        if j + 1 < n && j % 3 == 0 {
            a[(j, j)] = d;
            a[(j + 1, j + 1)] = d;
            a[(j, j + 1)] = 1.0;
            a[(j + 1, j)] = -0.5;
            j += 2;
        } else {
            a[(j, j)] = d;
            j += 1;
        }
    }
    a
}

/// mats = [A, B, C, D]; ints = [dico, job, ordsel, nr]; scalars = [tol1, tol2].
fn red_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = (rng.random_range(0..=n / 2 + 2), rng.random_range(0..=n / 2 + 2));
    let [dico, job, ordsel] = modes(rng, &[2, 2, 2])[..] else { unreachable!() };
    let a = stable_schur(rng, n, dico == 1);
    // The kept states are scaled by 1/sqrt(HSV): with HSV near the n*eps*HSV(1) floor the
    // reduced A is ill-conditioned and both sides differ far beyond rounding. Keep NR small
    // (fixed order) or the threshold well above the floor (automatic order).
    let tol1 = if rng.random_bool(0.5) { 1e-2 } else { 1e-1 };
    // TOL2 well above the rounding floor: the states between NR and NMINR are scaled by the
    // inverse of their small HSV in the SPA residualisation.
    let tol2 = if rng.random_bool(0.5) { 1e-4 } else { 1e-3 };
    Problem {
        mats: vec![a, random_mat(rng, n, m), random_mat(rng, p, n), random_mat(rng, p, m)],
        scalars: vec![tol1, tol2],
        ints: vec![dico, job, ordsel, rng.random_range(0..=n.min(4) as i32)],
    }
}

/// Reduced states come from SVD vectors, fixed only up to sign. Flip state k so that
/// the largest-magnitude entry of row k of TI is positive (row k of TI, column k of T,
/// row/column k of Ar, row k of Br, column k of Cr).
fn normalise_signs(p: &mut Problem, nr: usize, k: usize, ti: usize, t: usize) {
    for kk in 0..k {
        let row = p.mats[ti].as_ref().row(kk);
        let big = row.iter().fold(0.0f64, |acc, &x| if x.abs() > acc.abs() { x } else { acc });
        if big < 0.0 {
            p.mats[ti].as_mut().row_mut(kk).iter_mut().for_each(|x| *x = -*x);
            p.mats[t].as_mut().col_mut(kk).iter_mut().for_each(|x| *x = -*x);
            if kk < nr {
                p.mats[0].as_mut().row_mut(kk).iter_mut().for_each(|x| *x = -*x);
                p.mats[0].as_mut().col_mut(kk).iter_mut().for_each(|x| *x = -*x);
                p.mats[1].as_mut().row_mut(kk).iter_mut().for_each(|x| *x = -*x);
                p.mats[2].as_mut().col_mut(kk).iter_mut().for_each(|x| *x = -*x);
            }
        }
    }
}

// ---- AB09AX: B&T. mats = [A, B, C] + [T, TI, HSV]; ints = [dico, job, ordsel, nr] + [nr, iwarn]; scalars = [tol] ----

fn ab09ax_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut p = red_make(n, rng);
    p.mats.truncate(3);
    p.scalars.truncate(1);
    p
}

fn ab09ax_rust(p: &mut Problem) -> Status {
    let [dico, job, ordsel, nr] = p.ints[..4] else { unreachable!() };
    let n = p.mats[0].nrows();
    let (mut t, mut ti) = (Mat::zeros(n, n), Mat::zeros(n, n));
    let [a, b, c] = &mut p.mats[..] else { unreachable!() };
    let r = ab09::ab09ax(
        pick(&DICO, dico).0, pick(&JOB, job).0, pick(&ORDSEL, ordsel).0, nr as usize,
        a.as_mut(), b.as_mut(), c.as_mut(), t.as_mut(), ti.as_mut(), p.scalars[0],
    );
    if let Ok(x) = &r {
        p.ints.extend([x.nr as i32, x.iwarn]);
        p.mats.extend([t, ti, Mat::from_fn(n, 1, |i, _| x.hsv[i])]);
    }
    Status::from_result(&r)
}

fn ab09ax_fortran(p: &mut Problem) -> Status {
    let [dico, job, ordsel, mut nr] = p.ints[..4] else { unreachable!() };
    let (dico, job, ordsel) = (pick(&DICO, dico).1, pick(&JOB, job).1, pick(&ORDSEL, ordsel).1);
    let mut tol = p.scalars[0];
    let nn = p.mats[0].nrows();
    let (mut t, mut ti) = (Mat::<f64>::zeros(nn.max(1), nn.max(1)), Mat::<f64>::zeros(nn.max(1), nn.max(1)));
    let [a, b, c] = &mut p.mats[..] else { unreachable!() };
    let (mm, pp) = (b.ncols(), c.nrows());
    let (mut n, mut m, mut p_, mut iwarn, mut info) = (dim(nn), dim(mm), dim(pp), 0, 0);
    let (mut lda, mut ldb, mut ldc, mut ldt, mut ldti) = (ld(a), ld(b).max(dim(nn.max(1))), ld(c), ld(&t), ld(&ti));
    let mut hsv = vec![0.0; nn.max(1)];
    let mut iwork = vec![0i32; nn + 1];
    let s = nn.max(mm).max(pp);
    let mut ldwork = dim((nn * (s + 5) + nn * (nn + 1) / 2).max(1) + 8 * nn * nn + 64 * (nn + 1));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::ab09ax_(
            &dico, &job, &ordsel, &mut n, &mut m, &mut p_, &mut nr, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb,
            c.as_ptr_mut(), &mut ldc, hsv.as_mut_ptr(), t.as_ptr_mut(), &mut ldt, ti.as_ptr_mut(), &mut ldti, &mut tol,
            iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1, 1, 1,
        );
    }
    if info == 0 {
        p.ints.extend([nr, iwarn]);
        p.mats.extend([lead(&t, nn, nn), lead(&ti, nn, nn), Mat::from_fn(nn, 1, |i, _| hsv[i])]);
    }
    Status::from_info(info)
}

/// Reduced model: leading NR parts of A, B, C; TI/T leading NR rows/columns.
fn ab09ax_clean(p: &mut Problem) {
    let nr = p.ints[4] as usize;
    let (n, m, pp) = (p.mats[0].nrows(), p.mats[1].ncols(), p.mats[2].nrows());
    p.mats[0] = lead(&p.mats[0], nr, nr);
    p.mats[1] = lead(&p.mats[1], nr, m);
    p.mats[2] = lead(&p.mats[2], pp, nr);
    p.mats[3] = lead(&p.mats[3], n, nr);
    p.mats[4] = lead(&p.mats[4], nr, n);
    normalise_signs(p, nr, nr, 4, 3);
}

/// Fixed NR = 4 > N = 3: Rust "NR", Fortran INFO = -7.
fn ab09ax_bad_nr() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 2), ones(2, 3)], scalars: vec![0.0], ints: vec![0, 0, 0, 4] }
}

// ---- AB09BX: SPA. mats = [A, B, C, D] + [T, TI, HSV]; ints = [dico, job, ordsel, nr] + [nr, nminr, iwarn]; scalars = [tol1, tol2] ----

fn ab09bx_make(n: usize, rng: &mut SmallRng) -> Problem {
    red_make(n, rng)
}

fn ab09bx_rust(p: &mut Problem) -> Status {
    let [dico, job, ordsel, nr] = p.ints[..4] else { unreachable!() };
    let n = p.mats[0].nrows();
    let (mut t, mut ti) = (Mat::zeros(n, n), Mat::zeros(n, n));
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let r = ab09::ab09bx(
        pick(&DICO, dico).0, pick(&JOB, job).0, pick(&ORDSEL, ordsel).0, nr as usize,
        a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), t.as_mut(), ti.as_mut(), p.scalars[0], p.scalars[1],
    );
    if let Ok(x) = &r {
        p.ints.extend([x.nr as i32, x.nminr as i32, x.iwarn]);
        p.mats.extend([t, ti, Mat::from_fn(n, 1, |i, _| x.hsv[i])]);
    }
    Status::from_result(&r)
}

fn ab09bx_fortran(p: &mut Problem) -> Status {
    let [dico, job, ordsel, mut nr] = p.ints[..4] else { unreachable!() };
    let (dico, job, ordsel) = (pick(&DICO, dico).1, pick(&JOB, job).1, pick(&ORDSEL, ordsel).1);
    let (mut tol1, mut tol2) = (p.scalars[0], p.scalars[1]);
    let nn = p.mats[0].nrows();
    let (mut t, mut ti) = (Mat::<f64>::zeros(nn.max(1), nn.max(1)), Mat::<f64>::zeros(nn.max(1), nn.max(1)));
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let (mm, pp) = (b.ncols(), c.nrows());
    let (mut n, mut m, mut p_, mut iwarn, mut info) = (dim(nn), dim(mm), dim(pp), 0, 0);
    let (mut lda, mut ldb, mut ldc, mut ldd, mut ldt, mut ldti) =
        (ld(a), ld(b).max(dim(nn.max(1))), ld(c), ld(d), ld(&t), ld(&ti));
    let mut hsv = vec![0.0; nn.max(1)];
    let mut iwork = vec![0i32; 2 * nn + 2];
    let s = nn.max(mm).max(pp);
    let mut ldwork = dim((nn * (s + 5) + nn * (nn + 1) / 2).max(1) + 8 * nn * nn + 64 * (nn + 1));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::ab09bx_(
            &dico, &job, &ordsel, &mut n, &mut m, &mut p_, &mut nr, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb,
            c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, hsv.as_mut_ptr(), t.as_ptr_mut(), &mut ldt, ti.as_ptr_mut(),
            &mut ldti, &mut tol1, &mut tol2, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1, 1, 1,
        );
    }
    if info == 0 {
        p.ints.extend([nr, iwork[0], iwarn]);
        p.mats.extend([lead(&t, nn, nn), lead(&ti, nn, nn), Mat::from_fn(nn, 1, |i, _| hsv[i])]);
    }
    Status::from_info(info)
}

/// Reduced model: leading NR parts of A, B, C and all of D; TI/T leading NR rows/columns.
fn ab09bx_clean(p: &mut Problem) {
    let nr = p.ints[4] as usize;
    let (n, m, pp) = (p.mats[0].nrows(), p.mats[1].ncols(), p.mats[2].nrows());
    p.mats[0] = lead(&p.mats[0], nr, nr);
    p.mats[1] = lead(&p.mats[1], nr, m);
    p.mats[2] = lead(&p.mats[2], pp, nr);
    // Only the leading NR rows/columns of TI/T are compared: the NS = NMINR - NR block is a
    // basis of the subspace of the small HSV, whose individual SVD vectors are ill-determined;
    // Ar, Br, Cr, Dr depend only on that subspace and are compared in full.
    p.mats[4] = lead(&p.mats[4], n, nr);
    p.mats[5] = lead(&p.mats[5], nr, n);
    normalise_signs(p, nr, nr, 5, 4);
}

/// Fixed NR = 4 > N = 3: Rust "NR", Fortran INFO = -7.
fn ab09bx_bad_nr() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 2), ones(2, 3), ones(2, 2)], scalars: vec![0.0, 0.0], ints: vec![0, 0, 0, 4] }
}

/// TOL2 = 0.2 > TOL1 = 0.1: Rust "TOL2", Fortran INFO = -22.
fn ab09bx_bad_tol2() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 2), ones(2, 3), ones(2, 2)], scalars: vec![0.1, 0.2], ints: vec![0, 0, 1, 0] }
}
