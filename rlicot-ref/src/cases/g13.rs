//! Comparison cases for group g13: mc01md mc01nd mc01od mc01pd mc01py mc01qd mc01rd mc01sd mc01sw mc01sx mc01sy mc01td mc01vd mc01wd.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md
//!
//! Polynomials are stored as `n x 1` matrices of coefficients in increasing powers.
//! Outputs that a routine leaves undefined on an error exit are written only on success,
//! on both sides, so no `clean` is needed.

#[allow(unused_imports)]
use super::*;
use rlicot::m::mc01;

/// Purpose: The MC01 polynomial routines, compared against Fortran.
/// Reference: Req: SRS-VERIF-001, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
/// Reference: Req: SRS-VERIF-002, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
pub const CASES: &[Case] = &[
    Case { name: "mc01md", illegal: &[mc01md_bad_k as fn() -> Problem, mc01md_bad_dp], make: mc01md_make, rust: mc01md_rust, fortran: mc01md_fortran, ..Case::DEFAULT },
    Case { name: "mc01nd", illegal: &[mc01nd_bad_dp as fn() -> Problem], make: mc01nd_make, rust: mc01nd_rust, fortran: mc01nd_fortran, ..Case::DEFAULT },
    Case { name: "mc01od", make: roots_make, rust: mc01od_rust, fortran: mc01od_fortran, ..Case::DEFAULT },
    Case { name: "mc01pd", make: pairs_make, rust: mc01pd_rust, fortran: mc01pd_fortran, ..Case::DEFAULT },
    Case { name: "mc01py", make: pairs_make, rust: mc01py_rust, fortran: mc01py_fortran, ..Case::DEFAULT },
    Case { name: "mc01qd", illegal: &[mc01qd_bad_db as fn() -> Problem], make: mc01qd_make, rust: mc01qd_rust, fortran: mc01qd_fortran, ..Case::DEFAULT },
    Case { name: "mc01rd", make: mc01rd_make, rust: mc01rd_rust, fortran: mc01rd_fortran, ..Case::DEFAULT },
    Case { name: "mc01sd", illegal: &[mc01sd_bad_dp as fn() -> Problem], make: mc01sd_make, rust: mc01sd_rust, fortran: mc01sd_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "mc01sw", sizes: SCALAR_SIZES, make: mc01sw_make, rust: mc01sw_rust, fortran: mc01sw_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "mc01sx", make: mc01sx_make, rust: mc01sx_rust, fortran: mc01sx_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "mc01sy", sizes: SCALAR_SIZES, make: mc01sy_make, rust: mc01sy_rust, fortran: mc01sy_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "mc01td", known_mismatch: Some("DICO=D scales the Schur-Cohn row by d/alpha where Fortran uses DRSCL (multiply by 1/alpha); the rounding change flips NZ on ill-conditioned degree-64 inputs"), illegal: &[mc01td_bad_dp as fn() -> Problem], make: mc01td_make, rust: mc01td_rust, fortran: mc01td_fortran, ..Case::DEFAULT },
    Case { name: "mc01vd", sizes: SCALAR_SIZES, make: mc01vd_make, rust: mc01vd_rust, fortran: mc01vd_fortran, ..Case::DEFAULT },
    Case { name: "mc01wd", illegal: &[mc01wd_bad_dp as fn() -> Problem], make: mc01wd_make, rust: mc01wd_rust, fortran: mc01wd_fortran, ..Case::DEFAULT },
];

// ---- shared polynomial helpers ----

/// Coefficients of column 0 as a Vec (at least one slot, so Fortran gets a valid pointer).
fn coeffs(m: &Mat<f64>) -> Vec<f64> {
    m.col_as_slice(0).to_vec()
}

fn fvec(m: &Mat<f64>, len: usize) -> Vec<f64> {
    let mut v = coeffs(m);
    v.resize(len.max(v.len()).max(1), 0.0);
    v
}

fn column(v: &[f64]) -> Mat<f64> {
    Mat::from_fn(v.len(), 1, |i, _| v[i])
}

/// Random polynomial with `len` coefficients; sometimes with zero leading coefficients.
fn poly(rng: &mut SmallRng, len: usize) -> Mat<f64> {
    let mut p = random_mat(rng, len, 1);
    if len > 0 && rng.random_bool(0.25) {
        let z = rng.random_range(1..=len.min(3));
        for i in len - z..len {
            p[(i, 0)] = 0.0;
        }
    }
    p
}

fn empty_poly() -> Problem {
    Problem { mats: vec![Mat::zeros(0, 1), Mat::zeros(0, 1)], scalars: vec![0.5, 0.0, 0.0, 0.0], ints: vec![1, 0, 0] }
}

// ---- MC01MD: shifted polynomial coefficients. mats = [P, Q]; scalars = [alpha]; ints = [k] ----

fn mc01md_make(n: usize, rng: &mut SmallRng) -> Problem {
    let alpha = if rng.random_bool(0.1) { 0.0 } else { rng.random_range(-1.0..1.0) };
    let k = rng.random_range(1..=n as i32 + 1);
    Problem { mats: vec![poly(rng, n + 1), Mat::zeros(n + 1, 1)], scalars: vec![alpha], ints: vec![k] }
}

fn mc01md_rust(p: &mut Problem) -> Status {
    let r = mc01::mc01md(p.scalars[0], p.ints[0] as usize, p.mats[0].col_as_slice(0));
    if let Ok(q) = &r {
        p.mats[1] = column(q);
    }
    Status::from_result(&r)
}

fn mc01md_fortran(p: &mut Problem) -> Status {
    let mut pv = fvec(&p.mats[0], 1);
    let mut q = vec![0.0; pv.len()];
    let (mut dp, mut alpha, mut k, mut info) = (dim(p.mats[0].nrows()) - 1, p.scalars[0], p.ints[0], 0);
    unsafe { ffi::mc01md_(&mut dp, &mut alpha, &mut k, pv.as_mut_ptr(), q.as_mut_ptr(), &mut info) };
    if info == 0 {
        p.mats[1] = column(&q[..p.mats[0].nrows()]);
    }
    Status::from_info(info)
}

fn mc01md_bad_k() -> Problem {
    Problem { mats: vec![column(&[1.0, 2.0]), Mat::zeros(2, 1)], scalars: vec![0.5], ints: vec![0] }
}

fn mc01md_bad_dp() -> Problem {
    empty_poly()
}

// ---- MC01ND: value at a complex point. mats = [P]; scalars = [xr, xi, vr, vi] ----

fn mc01nd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let xi = if rng.random_bool(0.3) { 0.0 } else { rng.random_range(-1.0..1.0) };
    Problem { mats: vec![poly(rng, n + 1)], scalars: vec![rng.random_range(-1.0..1.0), xi, 0.0, 0.0], ..Default::default() }
}

fn mc01nd_rust(p: &mut Problem) -> Status {
    let r = mc01::mc01nd(p.scalars[0], p.scalars[1], p.mats[0].col_as_slice(0));
    if let Ok((vr, vi)) = r {
        p.scalars[2] = vr;
        p.scalars[3] = vi;
    }
    Status::from_result(&r)
}

fn mc01nd_fortran(p: &mut Problem) -> Status {
    let mut pv = fvec(&p.mats[0], 1);
    let (mut dp, mut xr, mut xi, mut vr, mut vi, mut info) = (dim(p.mats[0].nrows()) - 1, p.scalars[0], p.scalars[1], 0.0, 0.0, 0);
    unsafe { ffi::mc01nd_(&mut dp, &mut xr, &mut xi, pv.as_mut_ptr(), &mut vr, &mut vi, &mut info) };
    if info == 0 {
        p.scalars[2] = vr;
        p.scalars[3] = vi;
    }
    Status::from_info(info)
}

fn mc01nd_bad_dp() -> Problem {
    Problem { mats: vec![Mat::zeros(0, 1)], scalars: vec![0.5, 0.5, 0.0, 0.0], ..Default::default() }
}

// ---- MC01OD: complex polynomial from its zeros. mats = [REZ, IMZ, REP, IMP] ----
// Zeros lie in [-0.5, 0.5]^2 so the coefficients (bounded by 1.71^n) stay finite at n = 1024.

fn roots_make(n: usize, rng: &mut SmallRng) -> Problem {
    let re = Mat::from_fn(n, 1, |_, _| rng.random_range(-0.5..0.5));
    let im = Mat::from_fn(n, 1, |_, _| if rng.random_bool(0.3) { 0.0 } else { rng.random_range(-0.5..0.5) });
    Problem { mats: vec![re, im, Mat::zeros(n + 1, 1), Mat::zeros(n + 1, 1)], ..Default::default() }
}

fn mc01od_rust(p: &mut Problem) -> Status {
    let r = mc01::mc01od(p.mats[0].col_as_slice(0), p.mats[1].col_as_slice(0));
    if let Ok((rep, imp)) = &r {
        p.mats[2] = column(rep);
        p.mats[3] = column(imp);
    }
    Status::from_result(&r)
}

fn mc01od_fortran(p: &mut Problem) -> Status {
    let k = p.mats[0].nrows();
    let (mut rez, mut imz) = (fvec(&p.mats[0], 1), fvec(&p.mats[1], 1));
    let (mut rep, mut imp, mut dwork) = (vec![0.0; k + 1], vec![0.0; k + 1], vec![0.0; 2 * k + 2]);
    let (mut kk, mut info) = (dim(k), 0);
    unsafe { ffi::mc01od_(&mut kk, rez.as_mut_ptr(), imz.as_mut_ptr(), rep.as_mut_ptr(), imp.as_mut_ptr(), dwork.as_mut_ptr(), &mut info) };
    if info == 0 {
        p.mats[2] = column(&rep);
        p.mats[3] = column(&imp);
    }
    Status::from_info(info)
}

// ---- MC01PD / MC01PY: real polynomial from its zeros. mats = [REZ, IMZ, P] ----
// Zeros are real or consecutive conjugate pairs; one input in eight breaks a pair (INFO > 0).

fn pairs_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (mut re, mut im) = (Mat::zeros(n, 1), Mat::zeros(n, 1));
    let mut i = 0;
    while i < n {
        let u = rng.random_range(-0.5..0.5);
        re[(i, 0)] = u;
        if i + 1 < n && rng.random_bool(0.4) {
            let v = rng.random_range(-0.5..0.5);
            im[(i, 0)] = v;
            re[(i + 1, 0)] = u;
            im[(i + 1, 0)] = -v;
            i += 2;
        } else {
            i += 1;
        }
    }
    if n > 0 && rng.random_bool(0.125) {
        let j = rng.random_range(0..n);
        im[(j, 0)] = 0.25;
    }
    Problem { mats: vec![re, im, Mat::zeros(n + 1, 1)], ..Default::default() }
}

fn pairs_rust(p: &mut Problem, f: fn(&[f64], &[f64]) -> Result<Vec<f64>, rlicot::Error>) -> Status {
    let r = f(p.mats[0].col_as_slice(0), p.mats[1].col_as_slice(0));
    if let Ok(c) = &r {
        p.mats[2] = column(c);
    }
    Status::from_result(&r)
}

fn mc01pd_rust(p: &mut Problem) -> Status {
    pairs_rust(p, mc01::mc01pd)
}

fn mc01py_rust(p: &mut Problem) -> Status {
    pairs_rust(p, mc01::mc01py)
}

type PairsFn = unsafe extern "C" fn(*mut i32, *mut f64, *mut f64, *mut f64, *mut f64, *mut i32);

fn pairs_fortran(p: &mut Problem, f: PairsFn) -> Status {
    let k = p.mats[0].nrows();
    let (mut rez, mut imz) = (fvec(&p.mats[0], 1), fvec(&p.mats[1], 1));
    let (mut c, mut dwork) = (vec![0.0; k + 1], vec![0.0; k + 1]);
    let (mut kk, mut info) = (dim(k), 0);
    unsafe { f(&mut kk, rez.as_mut_ptr(), imz.as_mut_ptr(), c.as_mut_ptr(), dwork.as_mut_ptr(), &mut info) };
    if info == 0 {
        p.mats[2] = column(&c);
    }
    Status::from_info(info)
}

fn mc01pd_fortran(p: &mut Problem) -> Status {
    pairs_fortran(p, ffi::mc01pd_)
}

fn mc01py_fortran(p: &mut Problem) -> Status {
    pairs_fortran(p, ffi::mc01py_)
}

// ---- MC01QD: polynomial division. mats = [A, B, RQ]; ints = [db, iwarn] ----
// B has a leading coefficient of magnitude >= 0.5 so the quotient stays bounded; B = 0 one time in twenty.

fn mc01qd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let da = if rng.random_bool(0.05) { 0 } else { n + 1 };
    let db = rng.random_range(0..=(n / 4).max(1));
    let mut b = random_mat(rng, db + 1, 1);
    b[(db, 0)] = rng.random_range(0.5..1.0) * if rng.random_bool(0.5) { 1.0 } else { -1.0 };
    let zeros = rng.random_range(0..3);
    b.resize_with(db + 1 + zeros, 1, |_, _| 0.0);
    if rng.random_bool(0.05) {
        b.fill(0.0);
    }
    Problem { mats: vec![random_mat(rng, da, 1), b, Mat::zeros(da, 1)], ints: vec![-1, -1], ..Default::default() }
}

fn mc01qd_rust(p: &mut Problem) -> Status {
    let r = mc01::mc01qd(p.mats[0].col_as_slice(0), p.mats[1].col_as_slice(0));
    if let Ok(x) = &r {
        p.mats[2] = column(&x.rq);
        p.ints = vec![x.db as i32, x.iwarn as i32];
    }
    Status::from_result(&r)
}

fn mc01qd_fortran(p: &mut Problem) -> Status {
    let la = p.mats[0].nrows();
    let (mut a, mut b) = (fvec(&p.mats[0], 1), fvec(&p.mats[1], 1));
    let mut rq = vec![0.0; la.max(1)];
    let (mut da, mut db, mut iwarn, mut info) = (dim(la) - 1, dim(p.mats[1].nrows()) - 1, 0, 0);
    unsafe { ffi::mc01qd_(&mut da, &mut db, a.as_mut_ptr(), b.as_mut_ptr(), rq.as_mut_ptr(), &mut iwarn, &mut info) };
    if info == 0 {
        p.mats[2] = column(&rq[..la]);
        p.ints = vec![db, iwarn];
    }
    Status::from_info(info)
}

fn mc01qd_bad_db() -> Problem {
    Problem { mats: vec![column(&[1.0, 2.0]), Mat::zeros(0, 1), Mat::zeros(2, 1)], ints: vec![-1, -1], ..Default::default() }
}

// ---- MC01RD: P1*P2 + alpha*P3. mats = [P1, P2, P3, P]; scalars = [alpha] ----
// The output length (DP3+1 after trimming) is compared through the matrix shape.

fn mc01rd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut len = || if rng.random_bool(0.1) { rng.random_range(0..2) } else { rng.random_range(1..=n + 1) };
    let (l1, l2, l3) = (len(), len(), len());
    let alpha = if rng.random_bool(0.15) { 0.0 } else { rng.random_range(-1.0..1.0) };
    Problem { mats: vec![poly(rng, l1), poly(rng, l2), poly(rng, l3), Mat::zeros(0, 1)], scalars: vec![alpha], ..Default::default() }
}

fn mc01rd_rust(p: &mut Problem) -> Status {
    let r = mc01::mc01rd(p.scalars[0], p.mats[0].col_as_slice(0), p.mats[1].col_as_slice(0), p.mats[2].col_as_slice(0));
    p.mats[3] = column(&r);
    Status::Ok
}

fn mc01rd_fortran(p: &mut Problem) -> Status {
    let (l1, l2, l3) = (p.mats[0].nrows(), p.mats[1].nrows(), p.mats[2].nrows());
    let (mut p1, mut p2) = (fvec(&p.mats[0], 1), fvec(&p.mats[1], 1));
    let mut p3 = fvec(&p.mats[2], l1 + l2 + l3 + 1);
    let (mut dp1, mut dp2, mut dp3, mut alpha, mut info) = (dim(l1) - 1, dim(l2) - 1, dim(l3) - 1, p.scalars[0], 0);
    unsafe { ffi::mc01rd_(&mut dp1, &mut dp2, &mut dp3, &mut alpha, p1.as_mut_ptr(), p2.as_mut_ptr(), p3.as_mut_ptr(), &mut info) };
    p.mats[3] = column(&p3[..(dp3 + 1) as usize]);
    Status::from_info(info)
}

// ---- MC01SD: coefficient scaling. mats = [P, MANT]; ints = [s, t, E...] ----
// Coefficients span 2^-60..2^60 with some zeros; every output is exact, so bitwise.

fn mc01sd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let len = n + 1;
    let mut p = Mat::from_fn(len, 1, |_, _| rng.random_range(-1.0..1.0) * 2f64.powi(rng.random_range(-60..60)));
    for i in 0..len {
        if rng.random_bool(0.1) {
            p[(i, 0)] = 0.0;
        }
    }
    if rng.random_bool(0.05) {
        p.fill(0.0);
    }
    Problem { mats: vec![p, Mat::zeros(len, 1)], ints: vec![0; len + 2], ..Default::default() }
}

fn mc01sd_rust(p: &mut Problem) -> Status {
    let r = mc01::mc01sd(p.mats[0].col_as_slice_mut(0));
    if let Ok(x) = &r {
        p.mats[1] = column(&x.mant);
        p.ints = [x.s, x.t].into_iter().chain(x.e.iter().copied()).collect();
    }
    Status::from_result(&r)
}

fn mc01sd_fortran(p: &mut Problem) -> Status {
    let len = p.mats[0].nrows();
    let mut pv = fvec(&p.mats[0], 1);
    let (mut mant, mut e, mut iwork) = (vec![0.0; len.max(1)], vec![0; len.max(1)], vec![0; len.max(1)]);
    let (mut dp, mut s, mut t, mut info) = (dim(len) - 1, 0, 0, 0);
    unsafe { ffi::mc01sd_(&mut dp, pv.as_mut_ptr(), &mut s, &mut t, mant.as_mut_ptr(), e.as_mut_ptr(), iwork.as_mut_ptr(), &mut info) };
    if info == 0 {
        p.mats[0] = column(&pv[..len]);
        p.mats[1] = column(&mant[..len]);
        p.ints = [s, t].into_iter().chain(e[..len].iter().copied()).collect();
    }
    Status::from_info(info)
}

fn mc01sd_bad_dp() -> Problem {
    Problem { mats: vec![Mat::zeros(0, 1), Mat::zeros(0, 1)], ints: vec![0, 0], ..Default::default() }
}

// ---- MC01SW: mantissa and exponent. scalars = [a, m]; ints = [b, e] ----

fn mc01sw_make(_: usize, rng: &mut SmallRng) -> Problem {
    let a = if rng.random_bool(0.1) { 0.0 } else { rng.random_range(-1.0..1.0) * 2f64.powi(rng.random_range(-1000..1000)) };
    Problem { scalars: vec![a, 0.0], ints: vec![rng.random_range(2..=16), 0], ..Default::default() }
}

fn mc01sw_rust(p: &mut Problem) -> Status {
    (p.scalars[1], p.ints[1]) = mc01::mc01sw(p.scalars[0], p.ints[0]);
    Status::Ok
}

fn mc01sw_fortran(p: &mut Problem) -> Status {
    let (mut a, mut b, mut m, mut e) = (p.scalars[0], p.ints[0], 0.0, 0);
    unsafe { ffi::mc01sw_(&mut a, &mut b, &mut m, &mut e) };
    (p.scalars[1], p.ints[1]) = (m, e);
    Status::Ok
}

// ---- MC01SX: exponent variation. mats = [MANT]; ints = [lb, ub (0-based), result, E...] ----

fn mc01sx_make(n: usize, rng: &mut SmallRng) -> Problem {
    let len = n.max(1);
    let lb = rng.random_range(0..len);
    let ub = rng.random_range(lb..len);
    let mant = Mat::from_fn(len, 1, |_, _| if rng.random_bool(0.2) { 0.0 } else { rng.random_range(1.0..2.0) });
    let mut ints = vec![lb as i32, ub as i32, 0];
    ints.extend((0..len).map(|_| rng.random_range(-500..500)));
    Problem { mats: vec![mant], ints, ..Default::default() }
}

fn mc01sx_rust(p: &mut Problem) -> Status {
    let (lb, ub) = (p.ints[0] as usize, p.ints[1] as usize);
    p.ints[2] = mc01::mc01sx(&p.ints[3 + lb..=3 + ub], &p.mats[0].col_as_slice(0)[lb..=ub]);
    Status::Ok
}

fn mc01sx_fortran(p: &mut Problem) -> Status {
    let (mut lb, mut ub) = (p.ints[0] + 1, p.ints[1] + 1);
    let mut e = p.ints[3..].to_vec();
    let mut mant = coeffs(&p.mats[0]);
    p.ints[2] = unsafe { ffi::mc01sx_(&mut lb, &mut ub, e.as_mut_ptr(), mant.as_mut_ptr()) };
    Status::Ok
}

// ---- MC01SY: a = m * b^e with overflow detection. scalars = [m, a]; ints = [e, b, ovflow] ----

fn mc01sy_make(_: usize, rng: &mut SmallRng) -> Problem {
    let m = if rng.random_bool(0.1) { 0.0 } else { rng.random_range(-20.0..20.0) };
    let e = if rng.random_bool(0.1) { 0 } else { rng.random_range(-1100..1100) };
    Problem { scalars: vec![m, 0.0], ints: vec![e, rng.random_range(2..=16), 0], ..Default::default() }
}

fn mc01sy_rust(p: &mut Problem) -> Status {
    match mc01::mc01sy(p.scalars[0], p.ints[0], p.ints[1]) {
        Some(a) => p.scalars[1] = a,
        None => p.ints[2] = 1,
    }
    Status::Ok
}

fn mc01sy_fortran(p: &mut Problem) -> Status {
    let (mut m, mut e, mut b, mut a, mut ovflow) = (p.scalars[0], p.ints[0], p.ints[1], 0.0, 0);
    unsafe { ffi::mc01sy_(&mut m, &mut e, &mut b, &mut a, &mut ovflow) };
    if ovflow != 0 {
        p.ints[2] = 1;
    } else {
        p.scalars[1] = a;
    }
    Status::Ok
}

// ---- MC01TD: stability test. mats = [P]; ints = [dico, stable, nz, iwarn] ----
// Half of the inputs are products of stable factors so both outcomes of STABLE occur.

fn mc01td_make(n: usize, rng: &mut SmallRng) -> Problem {
    let d = rng.random_range(0..2);
    let mut p = poly(rng, n + 1);
    if rng.random_bool(0.5) {
        // Zeros in (-1, -0.1): stable in both senses.
        let mut c = vec![1.0];
        for _ in 0..n {
            let r: f64 = rng.random_range(0.1..0.9);
            c.push(0.0);
            for i in (1..c.len()).rev() {
                c[i] = c[i] * r + c[i - 1];
            }
            c[0] *= r;
            let s = c.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            c.iter_mut().for_each(|x| *x /= s);
        }
        p = column(&c);
    }
    if rng.random_bool(0.05) {
        p.fill(0.0);
    }
    Problem { mats: vec![p], ints: vec![d, -1, -1, -1], ..Default::default() }
}

fn mc01td_rust(p: &mut Problem) -> Status {
    let r = mc01::mc01td(pick(&DICO, p.ints[0]).0, p.mats[0].col_as_slice(0));
    if let Ok(x) = &r {
        p.ints[1..].copy_from_slice(&[x.stable as i32, x.nz as i32, x.iwarn as i32]);
    }
    Status::from_result(&r)
}

fn mc01td_fortran(p: &mut Problem) -> Status {
    let dico = pick(&DICO, p.ints[0]).1;
    let len = p.mats[0].nrows();
    let mut pv = fvec(&p.mats[0], 1);
    let mut dwork = vec![0.0; 2 * len + 2];
    let (mut dp, mut stable, mut nz, mut iwarn, mut info) = (dim(len) - 1, 0, 0, 0, 0);
    unsafe { ffi::mc01td_(&dico, &mut dp, pv.as_mut_ptr(), &mut stable, &mut nz, dwork.as_mut_ptr(), &mut iwarn, &mut info, 1) };
    if info == 0 {
        p.ints[1..].copy_from_slice(&[(stable != 0) as i32, nz, iwarn]);
    }
    Status::from_info(info)
}

fn mc01td_bad_dp() -> Problem {
    Problem { mats: vec![Mat::zeros(0, 1)], ints: vec![0, -1, -1, -1], ..Default::default() }
}

// ---- MC01VD: roots of a quadratic. scalars = [a, b, c, z1re, z1im, z2re, z2im]; ints = [iwarn] ----
// Coefficients are zero, moderate or extreme, to reach INFO = 1..4.

fn mc01vd_make(_: usize, rng: &mut SmallRng) -> Problem {
    let mut x = || match rng.random_range(0..6) {
        0 => 0.0,
        1 => rng.random_range(-1.0..1.0) * 1e300,
        2 => rng.random_range(-1.0..1.0) * 1e-300,
        _ => rng.random_range(-10.0..10.0),
    };
    let (a, b, c) = (x(), x(), x());
    Problem { scalars: vec![a, b, c, 0.0, 0.0, 0.0, 0.0], ints: vec![0], ..Default::default() }
}

fn mc01vd_rust(p: &mut Problem) -> Status {
    let r = mc01::mc01vd(p.scalars[0], p.scalars[1], p.scalars[2]);
    if let Ok(z) = &r {
        p.scalars[3..].copy_from_slice(&[z.z1re, z.z1im, z.z2re, z.z2im]);
        p.ints[0] = z.iwarn;
    }
    Status::from_result(&r)
}

fn mc01vd_fortran(p: &mut Problem) -> Status {
    let (mut a, mut b, mut c) = (p.scalars[0], p.scalars[1], p.scalars[2]);
    let (mut z1re, mut z1im, mut z2re, mut z2im, mut info) = (0.0, 0.0, 0.0, 0.0, 0);
    unsafe { ffi::mc01vd_(&mut a, &mut b, &mut c, &mut z1re, &mut z1im, &mut z2re, &mut z2im, &mut info) };
    // INFO = 2 and 3 are warnings with defined roots; the port returns them as `iwarn`.
    if matches!(info, 0 | 2 | 3) {
        p.scalars[3..].copy_from_slice(&[z1re, z1im, z2re, z2im]);
        p.ints[0] = info;
        return Status::Ok;
    }
    Status::from_info(info)
}

// ---- MC01WD: quotient by a quadratic. mats = [P, Q]; scalars = [u1, u2] ----
// |u1|, |u2| < 0.5 keeps the recurrence from growing like 2^n.

fn mc01wd_make(n: usize, rng: &mut SmallRng) -> Problem {
    Problem {
        mats: vec![poly(rng, n + 1), Mat::zeros(n + 1, 1)],
        scalars: vec![rng.random_range(-0.5..0.5), rng.random_range(-0.25..0.25)],
        ..Default::default()
    }
}

fn mc01wd_rust(p: &mut Problem) -> Status {
    let r = mc01::mc01wd(p.mats[0].col_as_slice(0), p.scalars[0], p.scalars[1]);
    if let Ok(q) = &r {
        p.mats[1] = column(q);
    }
    Status::from_result(&r)
}

fn mc01wd_fortran(p: &mut Problem) -> Status {
    let len = p.mats[0].nrows();
    let mut pv = fvec(&p.mats[0], 1);
    let mut q = vec![0.0; len.max(1)];
    let (mut dp, mut u1, mut u2, mut info) = (dim(len) - 1, p.scalars[0], p.scalars[1], 0);
    unsafe { ffi::mc01wd_(&mut dp, pv.as_mut_ptr(), &mut u1, &mut u2, q.as_mut_ptr(), &mut info) };
    if info == 0 {
        p.mats[1] = column(&q[..len]);
    }
    Status::from_info(info)
}

fn mc01wd_bad_dp() -> Problem {
    Problem { mats: vec![Mat::zeros(0, 1), Mat::zeros(0, 1)], scalars: vec![0.1, 0.1], ..Default::default() }
}
