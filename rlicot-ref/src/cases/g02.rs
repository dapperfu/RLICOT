//! Comparison cases for group g02: ab07md ab07nd ab08md ab08nd ab08nx ab09dd ab09ix ab09jv ab09jw ab09jx ab09kx.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use rlicot::a::{ab07, ab08, ab09};

/// Sizes for the O(n^3) rank-reduction routines, whose many reflector sweeps dominate.
const ZERO_SIZES: &[usize] = &[4, 16, 64, 128];

pub const CASES: &[Case] = &[
    Case { name: "ab07md", illegal: &[ab07md_bad_b as fn() -> Problem], make: ab07md_make, rust: ab07md_rust, fortran: ab07md_fortran, clean: ab07md_clean, bitwise: true, ..Case::DEFAULT },
    Case { name: "ab07nd", illegal: &[ab07nd_bad_b as fn() -> Problem], make: ab07nd_make, rust: ab07nd_rust, fortran: ab07nd_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "ab08md", sizes: ZERO_SIZES, illegal: &[ab08md_bad_b as fn() -> Problem], make: ab08md_make, rust: ab08md_rust, fortran: ab08md_fortran, ..Case::DEFAULT },
    Case { name: "ab08nd", sizes: ZERO_SIZES, illegal: &[ab08md_bad_b as fn() -> Problem], make: ab08md_make, rust: ab08nd_rust, fortran: ab08nd_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "ab08nx", sizes: ZERO_SIZES, illegal: &[ab08nx_bad_svlmax as fn() -> Problem], make: ab08nx_make, rust: ab08nx_rust, fortran: ab08nx_fortran, clean: ab08nx_clean, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "ab09dd", illegal: &[ab09dd_bad_nr as fn() -> Problem], make: ab09dd_make, rust: ab09dd_rust, fortran: ab09dd_fortran, clean: ab09dd_clean, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "ab09ix", sizes: ZERO_SIZES, illegal: &[ab09ix_bad_scalec as fn() -> Problem], make: ab09ix_make, rust: ab09ix_rust, fortran: ab09ix_fortran, clean: ab09ix_clean, tol_k: 256.0, ..Case::DEFAULT },
    Case { name: "ab09jv", sizes: ZERO_SIZES, illegal: &[ab09jv_bad_b as fn() -> Problem], make: ab09jv_make, rust: ab09jv_rust, fortran: ab09jv_fortran, clean: ab09jv_clean, tol_k: 256.0, ..Case::DEFAULT },
    Case { name: "ab09jw", sizes: ZERO_SIZES, illegal: &[ab09jw_bad_b as fn() -> Problem], make: ab09jw_make, rust: ab09jw_rust, fortran: ab09jw_fortran, clean: ab09jw_clean, tol_k: 256.0, ..Case::DEFAULT },
    Case { name: "ab09jx", illegal: &[ab09jx_bad_tolinf as fn() -> Problem], make: ab09jx_make, rust: ab09jx_rust, fortran: ab09jx_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "ab09kx", sizes: ZERO_SIZES, illegal: &[ab09kx_bad_b as fn() -> Problem], make: ab09kx_make, rust: ab09kx_rust, fortran: ab09kx_fortran, clean: ab09kx_clean, tol_k: 256.0, ..Case::DEFAULT },
];

/// Leading `r x c` block of `a`, as a new matrix.
fn lead(a: &Mat<f64>, r: usize, c: usize) -> Mat<f64> {
    a.as_ref().submatrix(0, 0, r, c).to_owned()
}

/// Generous Fortran DWORK length for problems of total dimension `s`.
fn big_work(s: usize) -> usize {
    8 * (s + 1) * (s + 1) + 64 * (s + 1)
}

const JOBD: [(bool, u8); 2] = [(true, b'D'), (false, b'Z')];

// ---- AB07MD: dual system. mats = [A n x n, B n x s, C s x n, D s x s] (s = max(m,p)); ints = [jobd, m, p] ----

fn ab07md_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = (rng.random_range(0..=n + 2), rng.random_range(0..=n + 2));
    let s = m.max(p);
    Problem {
        mats: vec![random_mat(rng, n, n), random_mat(rng, n, s), random_mat(rng, s, n), random_mat(rng, s, s)],
        ints: vec![rng.random_range(0..2), m as i32, p as i32],
        ..Default::default()
    }
}

fn ab07md_rust(p: &mut Problem) -> Status {
    let (jobd, m, pp) = (JOBD[p.ints[0] as usize].0, p.ints[1] as usize, p.ints[2] as usize);
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let (b0, c0, d0) = (lead(b, b.nrows(), m), lead(c, pp, c.ncols()), lead(d, pp, m));
    let r = ab07::ab07md(a.as_mut(), b0.as_ref(), c0.as_ref(), jobd.then(|| d0.as_ref()));
    if let Ok(r) = &r {
        b.as_mut().submatrix_mut(0, 0, r.b.nrows(), pp).copy_from(&r.b);
        c.as_mut().submatrix_mut(0, 0, m, r.c.ncols()).copy_from(&r.c);
        if let Some(rd) = &r.d {
            d.as_mut().submatrix_mut(0, 0, m, pp).copy_from(rd);
        }
    }
    Status::from_result(&r)
}

fn ab07md_fortran(p: &mut Problem) -> Status {
    let (job, mut m, mut pp) = (JOBD[p.ints[0] as usize].1, p.ints[1], p.ints[2]);
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut lda, mut ldb, mut ldc, mut ldd, mut info) = (dim(a.nrows()), ld(a), ld(b), ld(c), ld(d), 0);
    unsafe {
        ffi::ab07md_(&job, &mut n, &mut m, &mut pp, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, &mut info, 1);
    }
    Status::from_info(info)
}

/// Only B' (n x p), C' (m x n) and, for JOBD = 'D', D' (m x p) are defined.
fn ab07md_clean(p: &mut Problem) {
    let (jobd, m, pp) = (JOBD[p.ints[0] as usize].0, p.ints[1] as usize, p.ints[2] as usize);
    let n = p.mats[0].nrows();
    p.mats[1] = lead(&p.mats[1], n, pp);
    p.mats[2] = lead(&p.mats[2], m, n);
    p.mats[3] = if jobd { lead(&p.mats[3], m, pp) } else { Mat::zeros(0, 0) };
}

/// B must have 9 rows but has 8: Rust "B", Fortran LDB < N (INFO = -8).
fn ab07md_bad_b() -> Problem {
    Problem { mats: vec![ones(BAD_N, BAD_N), ones(SHORT, 2), ones(2, BAD_N), ones(2, 2)], ints: vec![0, 2, 2], ..Default::default() }
}

// ---- AB07ND: inverse system. mats = [A n x n, B n x m, C m x n, D m x m]; scalars = [rcond]; ints = [warning] ----

fn ab07nd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = rng.random_range(0..=n / 2 + 2);
    let mut d = random_mat(rng, m, m);
    for i in 0..m {
        d[(i, i)] += 2.0 * if rng.random_bool(0.5) { 1.0 } else { -1.0 };
    }
    // About 1 in 10 inputs has an exactly singular D (a zero column), giving INFO = j.
    if m > 0 && rng.random_bool(0.1) {
        let j = rng.random_range(0..m);
        for i in 0..m {
            d[(i, j)] = 0.0;
        }
    }
    Problem {
        mats: vec![random_mat(rng, n, n), random_mat(rng, n, m), random_mat(rng, m, n), d],
        scalars: vec![0.0],
        ints: vec![0],
    }
}

fn ab07nd_rust(p: &mut Problem) -> Status {
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let r = ab07::ab07nd(a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut());
    if let Ok((rcond, warn)) = r {
        p.scalars[0] = rcond;
        p.ints[0] = warn as i32;
    }
    Status::from_result(&r)
}

fn ab07nd_fortran(p: &mut Problem) -> Status {
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut info, mut rcond) = (dim(a.nrows()), dim(d.nrows()), 0, 0.0);
    let (mut lda, mut ldb, mut ldc, mut ldd) = (ld(a), ld(b), ld(c), ld(d));
    let mut iwork = vec![0i32; 2 * d.nrows() + 1];
    let mut ldwork = dim(big_work(d.nrows()));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::ab07nd_(&mut n, &mut m, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, &mut rcond, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info);
    }
    if info == m + 1 && m > 0 {
        p.ints[0] = 1;
        info = 0;
    }
    if info == 0 {
        p.scalars[0] = rcond;
    }
    Status::from_info(info)
}

/// B must be 9 x 2 but has 8 rows: Rust "B", Fortran LDB < N (INFO = -6).
fn ab07nd_bad_b() -> Problem {
    Problem { mats: vec![ones(BAD_N, BAD_N), ones(SHORT, 2), ones(2, BAD_N), ones(2, 2)], scalars: vec![0.0], ints: vec![0] }
}

// ---- AB08MD / AB08ND: mats = [A n x n, B n x m, C p x n, D p x m]; scalars = [tol]; ints = [equil] + outputs ----

/// Random system; about a third of the inputs get a rank-deficient transfer
/// function (B = B1 R, D = D1 R with r < m inner columns) so the rank and
/// zero structure are non-generic.
fn ab08md_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = (rng.random_range(0..=n / 2 + 2), rng.random_range(0..=n / 2 + 2));
    let (mut b, c, mut d) = (random_mat(rng, n, m), random_mat(rng, p, n), random_mat(rng, p, m));
    if m > 1 && rng.random_bool(0.35) {
        let r = rng.random_range(0..m);
        let rm = random_mat(rng, r, m);
        b = random_mat(rng, n, r) * &rm;
        d = random_mat(rng, p, r) * &rm;
    }
    Problem {
        mats: vec![random_mat(rng, n, n), b, c, d],
        scalars: vec![if rng.random_bool(0.5) { 0.0 } else { 1e-10 }],
        ints: vec![rng.random_range(0..2)],
    }
}

fn equil_of(p: &Problem) -> (bool, u8) {
    if p.ints[0] == 0 { (true, b'S') } else { (false, b'N') }
}

fn ab08md_rust(p: &mut Problem) -> Status {
    let equil = equil_of(p).0;
    let [a, b, c, d] = &p.mats[..] else { unreachable!() };
    let r = ab08::ab08md(equil, a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), p.scalars[0]);
    if let Ok(rank) = r {
        p.ints.push(rank as i32);
    }
    Status::from_result(&r)
}

fn ab08md_fortran(p: &mut Problem) -> Status {
    let equil = equil_of(p).1;
    let mut tol = p.scalars[0];
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let (nn, mm, pp) = (a.nrows(), b.ncols(), c.nrows());
    let (mut n, mut m, mut pi, mut rank, mut info) = (dim(nn), dim(mm), dim(pp), 0, 0);
    let (mut lda, mut ldb, mut ldc, mut ldd) = (ld(a), ld(b), ld(c), ld(d));
    let mut iwork = vec![0i32; 2 * nn + mm.max(pp + 1) + 1];
    let mut ldwork = dim(big_work(nn + mm + pp));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::ab08md_(&equil, &mut n, &mut m, &mut pi, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, &mut rank, &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1);
    }
    if info == 0 {
        p.ints.push(rank);
    }
    Status::from_info(info)
}

/// B must be 9 x 2 but has 8 rows: Rust "B", Fortran LDB < N (INFO = -8).
fn ab08md_bad_b() -> Problem {
    Problem { mats: vec![ones(BAD_N, BAD_N), ones(SHORT, 2), ones(2, BAD_N), ones(2, 2)], scalars: vec![0.0], ints: vec![0] }
}

fn ab08nd_rust(p: &mut Problem) -> Status {
    let equil = equil_of(p).0;
    let [a, b, c, d] = &p.mats[..] else { unreachable!() };
    let r = ab08::ab08nd(equil, a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), p.scalars[0]);
    if let Ok(z) = &r {
        p.ints.extend([z.nu, z.rank, z.dinfz, z.kronr.len(), z.kronl.len()].map(|x| x as i32));
        p.ints.extend(z.infz.iter().take(z.dinfz).map(|&x| x as i32));
        p.ints.extend(z.kronr.iter().chain(&z.kronl).map(|&x| x as i32));
        p.mats = vec![z.af.clone(), z.bf.clone()];
    }
    Status::from_result(&r)
}

fn ab08nd_fortran(p: &mut Problem) -> Status {
    let equil = equil_of(p).1;
    let mut tol = p.scalars[0];
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let (nn, mm, pp) = (a.nrows(), b.ncols(), c.nrows());
    let s = mm.max(pp);
    let (mut n, mut m, mut pi, mut info) = (dim(nn), dim(mm), dim(pp), 0);
    let (mut nu, mut rank, mut dinfz, mut nkror, mut nkrol) = (0, 0, 0, 0, 0);
    let (mut lda, mut ldb, mut ldc, mut ldd) = (ld(a), ld(b), ld(c), ld(d));
    let mut infz = vec![0i32; nn + 1];
    let mut kronr = vec![0i32; nn.max(mm) + 1];
    let mut kronl = vec![0i32; nn.max(pp) + 1];
    let mut af = Mat::<f64>::zeros(nn + s, nn + s);
    let mut bf = Mat::<f64>::zeros(nn + pp, nn + mm);
    let (mut ldaf, mut ldbf) = (ld(&af), ld(&bf));
    let mut iwork = vec![0i32; s + 1];
    let mut ldwork = dim(big_work(nn + s));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::ab08nd_(
            &equil, &mut n, &mut m, &mut pi, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc,
            d.as_ptr_mut(), &mut ldd, &mut nu, &mut rank, &mut dinfz, &mut nkror, &mut nkrol, infz.as_mut_ptr(),
            kronr.as_mut_ptr(), kronl.as_mut_ptr(), af.as_ptr_mut(), &mut ldaf, bf.as_ptr_mut(), &mut ldbf, &mut tol,
            iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1,
        );
    }
    if info == 0 {
        p.ints.extend([nu, rank, dinfz, nkror, nkrol]);
        p.ints.extend(&infz[..dinfz as usize]);
        p.ints.extend(&kronr[..nkror as usize]);
        p.ints.extend(&kronl[..nkrol as usize]);
        let k = nu as usize;
        p.mats = vec![lead(&af, k, k), lead(&bf, k, k)];
    }
    Status::from_info(info)
}

// ---- AB08NX: one rank-reduction step. mats = [ABCD (n+p) x (m+n)]; scalars = [svlmax, tol];
// ints = [n, m, p, pertransposed] + outputs [ro, sigma, ninfz, mu, nu, nkrol, infz.., kronl..] ----

fn ab08nx_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = (rng.random_range(0..=n / 2 + 2), rng.random_range(0..=n / 2 + 2));
    let mut abcd = random_mat(rng, n + p, m + n);
    // Rank-deficient D part in some inputs, so the reduction takes several steps.
    let deficient = p > 0 && m > 0 && rng.random_bool(0.4);
    if deficient {
        let r = rng.random_range(0..p.min(m));
        let d = random_mat(rng, p, r) * random_mat(rng, r, m);
        abcd.as_mut().submatrix_mut(n, 0, p, m).copy_from(&d);
    }
    let svlmax = if rng.random_bool(0.5) { 0.0 } else { abcd.norm_l2() };
    Problem {
        mats: vec![abcd],
        /* Purpose: Use TOL = 1e-10 whenever D is rank deficient.
         * Rationale: gdb on n = 17 seed = 2 showed TOL = 0 letting MB03OY accept a rank-5 pivot
         * whose partial column norms were all 2e-18..2e-16 (D has rank 4); which noise column won
         * differed between Rust and Fortran, permuting the inputs of the reduced system.
         * Reference: plans/20261219_221701_debug-ab08nx-mb03wd-sg02ad-ab13cd-ab13dd.md */
        scalars: vec![svlmax, if rng.random_bool(0.5) && !deficient { 0.0 } else { 1e-10 }],
        // Original-system mode only (RO = P, SIGMA = 0): the pertransposed mode reads rows past N+P
        // and is only meaningful on the intermediate matrix AB08ND builds; ab08nd covers it.
        ints: vec![n as i32, m as i32, p as i32, 0],
    }
}

fn ab08nx_start(p: &Problem) -> (usize, usize, usize, usize, usize) {
    let [n, m, pp, pert] = p.ints[..4] else { unreachable!() };
    let (n, m, pp) = (n as usize, m as usize, pp as usize);
    if pert == 1 { (n, m, pp, pp.saturating_sub(m), m) } else { (n, m, pp, pp, 0) }
}

fn ab08nx_rust(p: &mut Problem) -> Status {
    let (n, m, pp, mut ro, mut sigma) = ab08nx_start(p);
    let (mut ninfz, mut infz, mut kronl) = (0usize, vec![0usize; n], vec![0usize; n + 1]);
    let r = ab08::ab08nx(n, m, pp, &mut ro, &mut sigma, p.scalars[0], p.mats[0].as_mut(), &mut ninfz, &mut infz, &mut kronl, p.scalars[1]);
    if let Ok(s) = &r {
        p.ints.extend([ro, sigma, ninfz, s.mu, s.nu, s.nkrol].map(|x| x as i32));
        p.ints.extend(infz.iter().chain(&kronl).map(|&x| x as i32));
    }
    Status::from_result(&r)
}

fn ab08nx_fortran(p: &mut Problem) -> Status {
    let (n, m, pp, ro, sigma) = ab08nx_start(p);
    let (mut ni, mut mi, mut pi, mut ro, mut sigma) = (dim(n), dim(m), dim(pp), dim(ro), dim(sigma));
    let (mut svlmax, mut tol) = (p.scalars[0], p.scalars[1]);
    let (mut ninfz, mut infz, mut kronl) = (0, vec![0i32; n.max(1)], vec![0i32; n + 1]);
    let (mut mu, mut nu, mut nkrol, mut info) = (0, 0, 0, 0);
    let abcd = &mut p.mats[0];
    let mut ldabcd = ld(abcd);
    let mut iwork = vec![0i32; m.max(pp + 1)];
    let mut ldwork = dim(big_work(n + m + pp));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::ab08nx_(
            &mut ni, &mut mi, &mut pi, &mut ro, &mut sigma, &mut svlmax, abcd.as_ptr_mut(), &mut ldabcd, &mut ninfz,
            infz.as_mut_ptr(), kronl.as_mut_ptr(), &mut mu, &mut nu, &mut nkrol, &mut tol, iwork.as_mut_ptr(),
            dwork.as_mut_ptr(), &mut ldwork, &mut info,
        );
    }
    if info == 0 {
        p.ints.extend([ro, sigma, ninfz, mu, nu, nkrol]);
        p.ints.extend(&infz[..n]);
        p.ints.extend(&kronl);
    }
    Status::from_info(info)
}

/// Only the leading (nu+mu) x (m+nu) part of ABCD is defined on exit.
fn ab08nx_clean(p: &mut Problem) {
    let m = p.ints[1] as usize;
    let (mu, nu) = (p.ints[7] as usize, p.ints[8] as usize);
    p.mats[0] = lead(&p.mats[0], nu + mu, m + nu);
}

/// SVLMAX < 0: Rust "SVLMAX", Fortran INFO = -6.
fn ab08nx_bad_svlmax() -> Problem {
    Problem { mats: vec![ones(5, 5)], scalars: vec![-1.0, 0.0], ints: vec![3, 2, 2, 0] }
}

// ---- shared generators for the AB09 projections ----

/// Upper quasi-triangular (real Schur) matrix whose eigenvalues are stable
/// (`anti` false) or antistable (`anti` true) for `discr`; every third
/// position starts a standardised 2x2 block with eigenvalues `a +- i/sqrt(2)`.
fn schur_in_domain(rng: &mut SmallRng, n: usize, discr: bool, anti: bool) -> Mat<f64> {
    let mut a = random_mat(rng, n, n);
    keep_triangle(&mut a, true);
    let diag = |rng: &mut SmallRng| -> f64 {
        let sign = if rng.random_bool(0.5) { 1.0 } else { -1.0 };
        match (discr, anti) {
            (false, false) => rng.random_range(-2.0..-0.2),
            (false, true) => rng.random_range(0.2..2.0),
            (true, false) => sign * rng.random_range(0.0..0.6),
            (true, true) => sign * rng.random_range(1.3..2.5),
        }
    };
    let mut j = 0;
    while j < n {
        let d = diag(rng);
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

/// A general matrix with the eigenvalues of `schur_in_domain`, by random
/// orthogonal (Givens) similarities, so the weight's Schur reduction is exercised.
fn general_in_domain(rng: &mut SmallRng, n: usize, discr: bool, anti: bool) -> Mat<f64> {
    let mut a = schur_in_domain(rng, n, discr, anti);
    if n < 2 {
        return a;
    }
    for _ in 0..2 * n {
        let (i, k) = (rng.random_range(0..n), rng.random_range(0..n));
        if i == k {
            continue;
        }
        let t: f64 = rng.random_range(0.0..std::f64::consts::TAU);
        let (c, s) = (t.cos(), t.sin());
        for j in 0..n {
            let (x, y) = (a[(i, j)], a[(k, j)]);
            a[(i, j)] = c * x + s * y;
            a[(k, j)] = -s * x + c * y;
        }
        for j in 0..n {
            let (x, y) = (a[(j, i)], a[(j, k)]);
            a[(j, i)] = c * x + s * y;
            a[(j, k)] = -s * x + c * y;
        }
    }
    a
}

/// Well-conditioned E = I + 0.3 R / sqrt(n).
fn well_conditioned(rng: &mut SmallRng, n: usize) -> Mat<f64> {
    let mut e = random_mat(rng, n, n) * (0.3 / (n.max(1) as f64).sqrt());
    for i in 0..n {
        e[(i, i)] += 1.0;
    }
    e
}

const KXJOB: [(ab09::KxJob, u8); 2] = [(ab09::KxJob::Normal, b'N'), (ab09::KxJob::Conjugate, b'C')];
const YN: [(bool, u8); 2] = [(true, b'C'), (false, b'N')];

// ---- AB09DD: singular perturbation. mats = [A, B, C, D]; ints = [dico, nr]; scalars = [rcond] ----

fn ab09dd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = (rng.random_range(0..=n / 2 + 2), rng.random_range(0..=n / 2 + 2));
    let dico = rng.random_range(0..2);
    // T = g*I - A22 stays well conditioned: small A plus a -1 shift (continuous).
    let mut a = random_mat(rng, n, n) * (0.5 / (n.max(1) as f64).sqrt());
    if dico == 0 {
        for i in 0..n {
            a[(i, i)] -= 1.0;
        }
    }
    Problem {
        mats: vec![a, random_mat(rng, n, m), random_mat(rng, p, n), random_mat(rng, p, m)],
        scalars: vec![0.0],
        ints: vec![dico, rng.random_range(0..=n as i32)],
    }
}

fn ab09dd_rust(p: &mut Problem) -> Status {
    let (dico, nr) = (pick(&DICO, p.ints[0]).0, p.ints[1] as usize);
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let r = ab09::ab09dd(dico, nr, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut());
    if let Ok(rc) = r {
        p.scalars[0] = rc;
    }
    Status::from_result(&r)
}

fn ab09dd_fortran(p: &mut Problem) -> Status {
    let (dico, mut nr) = (pick(&DICO, p.ints[0]).1, p.ints[1]);
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut pp, mut info, mut rcond) = (dim(a.nrows()), dim(b.ncols()), dim(c.nrows()), 0, 0.0);
    let (mut lda, mut ldb, mut ldc, mut ldd) = (ld(a), ld(b), ld(c), ld(d));
    let k = a.nrows() + 1;
    let (mut iwork, mut dwork) = (vec![0i32; 2 * k], vec![0.0; 4 * k]);
    unsafe {
        ffi::ab09dd_(&dico, &mut n, &mut m, &mut pp, &mut nr, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, &mut rcond, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut info, 1);
    }
    if info == 0 {
        p.scalars[0] = rcond;
    }
    Status::from_info(info)
}

/// Only the leading NR parts of A, B, C (and all of D) hold the reduced model.
fn ab09dd_clean(p: &mut Problem) {
    let nr = p.ints[1] as usize;
    let (m, pp) = (p.mats[1].ncols(), p.mats[2].nrows());
    p.mats[0] = lead(&p.mats[0], nr, nr);
    p.mats[1] = lead(&p.mats[1], nr, m);
    p.mats[2] = lead(&p.mats[2], pp, nr);
}

/// NR > N: Rust "NR", Fortran INFO = -5.
fn ab09dd_bad_nr() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 2), ones(2, 3), ones(2, 2)], scalars: vec![0.0], ints: vec![0, 4] }
}

// ---- AB09IX: B&T / SPA truncation. mats = [A, B, C, D, TI (S), T (R)] + [HSV];
// ints = [dico, job, fact, ordsel, nr] + [nr, nminr, iwarn]; scalars = [scalec, scaleo, tol1, tol2] ----

const RJOB: [(ab09::ReductionJob, u8); 4] = [
    (ab09::ReductionJob::Bta, b'B'),
    (ab09::ReductionJob::BtaFree, b'F'),
    (ab09::ReductionJob::Spa, b'S'),
    (ab09::ReductionJob::SpaFree, b'P'),
];
const ORDSEL: [(ab09::OrdSel, u8); 2] = [(ab09::OrdSel::Fixed, b'F'), (ab09::OrdSel::Auto, b'A')];

/// Upper triangular Cholesky-like factor with a graded positive diagonal, so the
/// Hankel singular values are spread out and the truncation order is well defined.
fn graded_factor(rng: &mut SmallRng, n: usize) -> Mat<f64> {
    let mut s = random_mat(rng, n, n) * 0.1;
    keep_triangle(&mut s, true);
    for i in 0..n {
        s[(i, i)] = 0.97f64.powi(i as i32) * rng.random_range(1.0..2.0);
    }
    s
}

fn ab09ix_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = (rng.random_range(1..=n / 2 + 2), rng.random_range(1..=n / 2 + 2));
    let [dico, job, fact, ordsel] = modes(rng, &[2, 4, 2, 2])[..] else { unreachable!() };
    let discr = dico == 1;
    let a = if fact == 0 { schur_in_domain(rng, n, discr, false) } else { general_in_domain(rng, n, discr, false) };
    let tol1 = if rng.random_bool(0.5) { 0.0 } else { 1e-3 };
    let tol2 = if rng.random_bool(0.5) { 0.0 } else { 1e-12 };
    Problem {
        mats: vec![a, random_mat(rng, n, m), random_mat(rng, p, n), random_mat(rng, p, m), graded_factor(rng, n), graded_factor(rng, n)],
        scalars: vec![rng.random_range(0.5..2.0), rng.random_range(0.5..2.0), tol1, tol2],
        ints: vec![dico, job, fact, ordsel, rng.random_range(0..=n as i32)],
    }
}

fn ab09ix_rust(p: &mut Problem) -> Status {
    let [dico, job, fact, ordsel, nr] = p.ints[..5] else { unreachable!() };
    let [scalec, scaleo, tol1, tol2] = p.scalars[..] else { unreachable!() };
    let [a, b, c, d, ti, t] = &mut p.mats[..] else { unreachable!() };
    let r = ab09::ab09ix(
        pick(&DICO, dico).0, pick(&RJOB, job).0, fact == 0, pick(&ORDSEL, ordsel).0, nr as usize, scalec, scaleo,
        a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), ti.as_mut(), t.as_mut(), tol1, tol2,
    );
    if let Ok(x) = &r {
        p.ints.extend([x.nr as i32, x.nminr as i32, x.iwarn]);
        p.mats.push(Mat::from_fn(x.hsv.len(), 1, |i, _| x.hsv[i]));
    }
    Status::from_result(&r)
}

fn ab09ix_fortran(p: &mut Problem) -> Status {
    let [dico, job, fact, ordsel, mut nr] = p.ints[..5] else { unreachable!() };
    let [mut scalec, mut scaleo, mut tol1, mut tol2] = p.scalars[..] else { unreachable!() };
    let (dico, job, fact, ordsel) = (pick(&DICO, dico).1, pick(&RJOB, job).1, if fact == 0 { b'S' } else { b'N' }, pick(&ORDSEL, ordsel).1);
    let [a, b, c, d, ti, t] = &mut p.mats[..] else { unreachable!() };
    let nn = a.nrows();
    let (mut n, mut m, mut pp, mut nminr, mut iwarn, mut info) = (dim(nn), dim(b.ncols()), dim(c.nrows()), 0, 0, 0);
    let (mut lda, mut ldb, mut ldc, mut ldd, mut ldti, mut ldt) = (ld(a), ld(b), ld(c), ld(d), ld(ti), ld(t));
    let mut hsv = vec![0.0; nn.max(1)];
    let mut iwork = vec![0i32; 2 * nn + 1];
    let mut ldwork = dim(big_work(nn + b.ncols() + c.nrows()));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::ab09ix_(
            &dico, &job, &fact, &ordsel, &mut n, &mut m, &mut pp, &mut nr, &mut scalec, &mut scaleo, a.as_ptr_mut(), &mut lda,
            b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, ti.as_ptr_mut(), &mut ldti,
            t.as_ptr_mut(), &mut ldt, &mut nminr, hsv.as_mut_ptr(), &mut tol1, &mut tol2, iwork.as_mut_ptr(),
            dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1, 1, 1, 1,
        );
    }
    if info == 0 {
        p.ints.extend([nr, nminr, iwarn]);
        p.mats.push(Mat::from_fn(nn, 1, |i, _| hsv[i]));
    }
    Status::from_info(info)
}

/// Reduced model: leading NR parts of A, B, C; D only for SPA; TI/T leading NMINR rows/columns when NR > 0.
fn ab09ix_clean(p: &mut Problem) {
    let spa = p.ints[1] >= 2;
    let (nr, nminr) = (p.ints[5] as usize, p.ints[6] as usize);
    let (n, m, pp) = (p.mats[0].nrows(), p.mats[1].ncols(), p.mats[2].nrows());
    p.mats[0] = lead(&p.mats[0], nr, nr);
    p.mats[1] = lead(&p.mats[1], nr, m);
    p.mats[2] = lead(&p.mats[2], pp, nr);
    if !spa {
        p.mats[3] = Mat::zeros(0, 0);
    }
    let k = if nr > 0 { nminr } else { 0 };
    p.mats[4] = lead(&p.mats[4], k, n);
    p.mats[5] = lead(&p.mats[5], n, k);
    // The truncation matrices come from SVD vectors, fixed only up to sign:
    // state k of the reduced model may be flipped (row k of TI, column k of T,
    // row/column k of Ar, row k of Br, column k of Cr). Normalise TI(k,0) >= 0.
    for kk in 0..k {
        if p.mats[4][(kk, 0)] < 0.0 {
            p.mats[4].as_mut().row_mut(kk).iter_mut().for_each(|x| *x = -*x);
            p.mats[5].as_mut().col_mut(kk).iter_mut().for_each(|x| *x = -*x);
            if kk < nr {
                p.mats[0].as_mut().row_mut(kk).iter_mut().for_each(|x| *x = -*x);
                p.mats[0].as_mut().col_mut(kk).iter_mut().for_each(|x| *x = -*x);
                p.mats[1].as_mut().row_mut(kk).iter_mut().for_each(|x| *x = -*x);
                p.mats[2].as_mut().col_mut(kk).iter_mut().for_each(|x| *x = -*x);
            }
        }
    }
}

/// SCALEC = 0: Rust "SCALEC", Fortran INFO = -9.
fn ab09ix_bad_scalec() -> Problem {
    Problem {
        mats: vec![ones(3, 3), ones(3, 2), ones(2, 3), ones(2, 2), ones(3, 3), ones(3, 3)],
        scalars: vec![0.0, 1.0, 0.0, 0.0],
        ints: vec![0, 0, 1, 0, 1],
    }
}

// ---- AB09JV: projection of V*G or conj(V)*G. mats = [A, B, C s x n, D s x m, AV, EV, BV, CV, DV] (s = max(p, pv));
// ints = [job, dico, jobev, stbchk, p, pv] ----

const PROJ: [(ab09::ProjJob, u8); 2] = [(ab09::ProjJob::V, b'V'), (ab09::ProjJob::ConjV, b'C')];
const EVF: [(ab09::EvForm, u8); 2] = [(ab09::EvForm::General, b'G'), (ab09::EvForm::Identity, b'I')];

/// Weight pencil (AW, EW) whose generalized eigenvalues are those of a matrix in
/// the required domain: AW = EW * M, so eig(EW^-1 AW) = eig(M) exactly.
fn weight_pencil(rng: &mut SmallRng, nv: usize, discr: bool, anti: bool, general: bool) -> (Mat<f64>, Mat<f64>) {
    let mm = general_in_domain(rng, nv, discr, anti);
    if general {
        let e = well_conditioned(rng, nv);
        (&e * &mm, e)
    } else {
        (mm, Mat::zeros(nv, nv))
    }
}

fn ab09jv_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = (rng.random_range(0..=n / 2 + 2), rng.random_range(0..=n / 2 + 2));
    let (mut nv, pv) = (rng.random_range(0..=n / 2 + 2), rng.random_range(0..=n / 2 + 2));
    let [job, dico, jobev, stbchk] = modes(rng, &[2, 2, 2, 2])[..] else { unreachable!() };
    // NV = 0 with JOBEV = 'G' makes the Fortran call DTGSYL with M = 0, which
    // reference LAPACK rejects (INFO = -3), so it reports INFO = 2; keep NV >= 1 there.
    if jobev == 0 {
        nv = nv.max(1);
    }
    let discr = dico == 1;
    let s = p.max(pv);
    // G stable in Schur form; V antistable for job V, stable for conj(V) (INFO = 4 otherwise).
    let a = schur_in_domain(rng, n, discr, false);
    let (av, ev) = weight_pencil(rng, nv, discr, job == 0, jobev == 0);
    let (bvc, cvr) = if job == 0 { (p, pv) } else { (pv, p) };
    Problem {
        mats: vec![
            a, random_mat(rng, n, m), random_mat(rng, s, n), random_mat(rng, s, m), av, ev,
            random_mat(rng, nv, bvc), random_mat(rng, cvr, nv), random_mat(rng, cvr, bvc),
        ],
        ints: vec![job, dico, jobev, stbchk, p as i32, pv as i32],
        ..Default::default()
    }
}

fn ab09jv_rust(p: &mut Problem) -> Status {
    let [job, dico, jobev, stbchk, pp, pv] = p.ints[..] else { unreachable!() };
    let (pp, pv) = (pp as usize, pv as usize);
    let [a, b, c, d, av, ev, bv, cv, dv] = &mut p.mats[..] else { unreachable!() };
    let (c0, d0) = (lead(c, pp, a.nrows()), lead(d, pp, b.ncols()));
    let ev = (jobev == 0).then(|| ev.as_mut());
    let r = ab09::ab09jv(
        pick(&PROJ, job).0, pick(&DICO, dico).0, pick(&EVF, jobev).0, stbchk == 0, a.as_ref(), b.as_ref(), c0.as_ref(),
        d0.as_ref(), av.as_mut(), ev, bv.as_mut(), cv.as_mut(), dv.as_ref(),
    );
    if let Ok(x) = &r {
        c.as_mut().submatrix_mut(0, 0, pv, x.cs.ncols()).copy_from(&x.cs);
        d.as_mut().submatrix_mut(0, 0, pv, x.ds.ncols()).copy_from(&x.ds);
    }
    Status::from_result(&r)
}

fn ab09jv_fortran(p: &mut Problem) -> Status {
    let [job, dico, jobev, stbchk, mut pp, mut pv] = p.ints[..] else { unreachable!() };
    let (job, dico, jobevc, stb) = (pick(&PROJ, job).1, pick(&DICO, dico).1, pick(&EVF, jobev).1, pick(&YN, stbchk).1);
    let [a, b, c, d, av, ev, bv, cv, dv] = &mut p.mats[..] else { unreachable!() };
    let (nn, nvv) = (a.nrows(), av.nrows());
    let (mut n, mut m, mut nv, mut info) = (dim(nn), dim(b.ncols()), dim(nvv), 0);
    let (mut lda, mut ldb, mut ldc, mut ldd) = (ld(a), ld(b), ld(c), ld(d));
    let (mut ldav, mut ldev, mut ldbv, mut ldcv, mut lddv) = (ld(av), ld(ev), ld(bv), ld(cv), ld(dv));
    let mut iwork = vec![0i32; nvv + nn + 6];
    let mut ldwork = dim(big_work(nn + nvv + b.ncols() + c.nrows()));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::ab09jv_(
            &job, &dico, &jobevc, &stb, &mut n, &mut m, &mut pp, &mut nv, &mut pv, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(),
            &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, av.as_ptr_mut(), &mut ldav, ev.as_ptr_mut(),
            &mut ldev, bv.as_ptr_mut(), &mut ldbv, cv.as_ptr_mut(), &mut ldcv, dv.as_ptr_mut(), &mut lddv,
            iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1, 1,
        );
    }
    Status::from_info(info)
}

/// CS / DS are the leading PV rows of C / D; EV is unreferenced for JOBEV = 'I'.
fn ab09jv_clean(p: &mut Problem) {
    let (pp, pv) = (p.ints[4] as usize, p.ints[5] as usize);
    let (n, m) = (p.mats[0].nrows(), p.mats[1].ncols());
    p.mats[2] = lead(&p.mats[2], pv, n);
    p.mats[3] = lead(&p.mats[3], pv, m);
    // P = 0 or PV = 0: the Fortran quick-returns leaving C, D as they were, the
    // port returns the zero projection; neither is a computed result.
    if pp == 0 || pv == 0 {
        p.mats[2].fill(0.0);
        p.mats[3].fill(0.0);
    }
    if p.ints[2] == 1 {
        p.mats[5] = Mat::zeros(0, 0);
    }
    weight_invariants(p);
}

/// The weight is left in (generalized) real Schur coordinates, which are fixed
/// only up to the orthogonal bases Q, Z (block order, signs). AV, EV, BV, CV
/// (mats 4..7) are replaced by their Frobenius norms, which Q and Z preserve.
fn weight_invariants(p: &mut Problem) {
    for k in 4..8 {
        let nrm = p.mats[k].norm_l2();
        p.mats[k] = Mat::from_fn(1, 1, |_, _| nrm);
    }
}

/// B must have 9 rows but has 8: Rust "B", Fortran LDB < N.
fn ab09jv_bad_b() -> Problem {
    Problem {
        mats: vec![ones(BAD_N, BAD_N), ones(SHORT, 2), ones(2, BAD_N), ones(2, 2), ones(2, 2), ones(2, 2), ones(2, 2), ones(2, 2), ones(2, 2)],
        ints: vec![0, 0, 1, 1, 2, 2],
        ..Default::default()
    }
}

// ---- AB09JW: projection of G*W or G*conj(W). mats = [A, B n x s, C, D p x s, AW, EW, BW, CW, DW] (s = max(m, mw));
// ints = [job, dico, jobew, stbchk, m, mw] ----

fn ab09jw_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = (rng.random_range(0..=n / 2 + 2), rng.random_range(0..=n / 2 + 2));
    let (mut nw, mw) = (rng.random_range(0..=n / 2 + 2), rng.random_range(0..=n / 2 + 2));
    let [job, dico, jobew, stbchk] = modes(rng, &[2, 2, 2, 2])[..] else { unreachable!() };
    // As in ab09jv_make: NW = 0 with JOBEW = 'G' hits DTGSYL's M >= 1 check in the Fortran.
    if jobew == 0 {
        nw = nw.max(1);
    }
    let discr = dico == 1;
    let s = m.max(mw);
    // W antistable for job N, stable for job C (INFO = 4 otherwise).
    let a = schur_in_domain(rng, n, discr, false);
    let (aw, ew) = weight_pencil(rng, nw, discr, job == 0, jobew == 0);
    let (bwc, cwr) = if job == 0 { (mw, m) } else { (m, mw) };
    Problem {
        mats: vec![
            a, random_mat(rng, n, s), random_mat(rng, p, n), random_mat(rng, p, s), aw, ew,
            random_mat(rng, nw, bwc), random_mat(rng, cwr, nw), random_mat(rng, cwr, bwc),
        ],
        ints: vec![job, dico, jobew, stbchk, m as i32, mw as i32],
        ..Default::default()
    }
}

fn ab09jw_rust(p: &mut Problem) -> Status {
    let [job, dico, jobew, stbchk, m, mw] = p.ints[..] else { unreachable!() };
    let (m, mw) = (m as usize, mw as usize);
    let [a, b, c, d, aw, ew, bw, cw, dw] = &mut p.mats[..] else { unreachable!() };
    let (mut b0, mut d0) = (lead(b, b.nrows(), m), lead(d, d.nrows(), m));
    let ew = (jobew == 0).then(|| ew.as_mut());
    let r = ab09::ab09jw(
        pick(&KXJOB, job).0, pick(&DICO, dico).0, stbchk == 0, a.as_ref(), &mut b0, c.as_ref(), &mut d0, aw.as_mut(), ew,
        bw.as_mut(), cw.as_mut(), dw.as_ref(),
    );
    if r.is_ok() {
        b.as_mut().submatrix_mut(0, 0, b0.nrows(), mw).copy_from(&b0);
        d.as_mut().submatrix_mut(0, 0, d0.nrows(), mw).copy_from(&d0);
    }
    Status::from_result(&r)
}

fn ab09jw_fortran(p: &mut Problem) -> Status {
    let [job, dico, jobew, stbchk, mut m, mut mw] = p.ints[..] else { unreachable!() };
    let (job, dico, jobewc, stb) = ([b'W', b'C'][job as usize], pick(&DICO, dico).1, pick(&EVF, jobew).1, pick(&YN, stbchk).1);
    let [a, b, c, d, aw, ew, bw, cw, dw] = &mut p.mats[..] else { unreachable!() };
    let (nn, nww) = (a.nrows(), aw.nrows());
    let (mut n, mut pp, mut nw, mut info) = (dim(nn), dim(c.nrows()), dim(nww), 0);
    let (mut lda, mut ldb, mut ldc, mut ldd) = (ld(a), ld(b), ld(c), ld(d));
    let (mut ldaw, mut ldew, mut ldbw, mut ldcw, mut lddw) = (ld(aw), ld(ew), ld(bw), ld(cw), ld(dw));
    let mut iwork = vec![0i32; nww + nn + 6];
    let mut ldwork = dim(big_work(nn + nww + b.ncols() + c.nrows()));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::ab09jw_(
            &job, &dico, &jobewc, &stb, &mut n, &mut m, &mut pp, &mut nw, &mut mw, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(),
            &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, aw.as_ptr_mut(), &mut ldaw, ew.as_ptr_mut(),
            &mut ldew, bw.as_ptr_mut(), &mut ldbw, cw.as_ptr_mut(), &mut ldcw, dw.as_ptr_mut(), &mut lddw,
            iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1, 1,
        );
    }
    Status::from_info(info)
}

/// BS / DS are the leading MW columns of B / D; EW is unreferenced for JOBEW = 'I'.
fn ab09jw_clean(p: &mut Problem) {
    let mw = p.ints[5] as usize;
    let (n, pp) = (p.mats[0].nrows(), p.mats[2].nrows());
    p.mats[1] = lead(&p.mats[1], n, mw);
    p.mats[3] = lead(&p.mats[3], pp, mw);
    if p.ints[2] == 1 {
        p.mats[5] = Mat::zeros(0, 0);
    }
    weight_invariants(p);
}

/// B must have 9 rows but has 8: Rust "A/B/C/D", Fortran LDB < N.
fn ab09jw_bad_b() -> Problem {
    ab09jv_bad_b()
}

// ---- AB09JX: eigenvalue domain check. mats = [ER, EI, ED] (n x 1); scalars = [alpha, tolinf]; ints = [dico, stdom, evtype] ----

const STDOM: [(ab09::Stdom, u8); 2] = [(ab09::Stdom::Stable, b'S'), (ab09::Stdom::Unstable, b'U')];
const EVTYPE: [(ab09::EvType, u8); 3] = [(ab09::EvType::Standard, b'S'), (ab09::EvType::Generalized, b'G'), (ab09::EvType::Reciprocal, b'R')];

/// Half of the inputs keep only eigenvalues that pass on their own (decided
/// element by element with the Rust check), so both the INFO = 0 and INFO = 1 paths run.
fn ab09jx_make(n: usize, rng: &mut SmallRng) -> Problem {
    let [dico, stdom, mut evtype] = modes(rng, &[2, 2, 3])[..] else { unreachable!() };
    // STDOM = 'U' with EVTYPE = 'S' is skipped: the Fortran never sets SCALE on that path
    // (AB09JX.f sets SCALE = ONE only in the stable branch), so its result is undefined.
    if stdom == 1 && evtype == 0 {
        evtype = 1;
    }
    let alpha = if dico == 1 { rng.random_range(0.0..1.5) } else { rng.random_range(-0.5..0.5) };
    let tolinf = if rng.random_bool(0.5) { 0.0 } else { 1e-3 };
    let filter = rng.random_bool(0.5);
    let (mut er, mut ei, mut ed) = (Mat::zeros(n, 1), Mat::zeros(n, 1), Mat::zeros(n, 1));
    for i in 0..n {
        for _ in 0..20 {
            let x: [f64; 3] = [
                rng.random_range(-2.0..2.0),
                if rng.random_bool(0.3) { 0.0 } else { rng.random_range(-2.0..2.0) },
                if rng.random_bool(0.1) { 0.0 } else { rng.random_range(-2.0..2.0) },
            ];
            (er[(i, 0)], ei[(i, 0)], ed[(i, 0)]) = (x[0], x[1], x[2]);
            let ok = ab09::ab09jx(pick(&DICO, dico).0, pick(&STDOM, stdom).0, pick(&EVTYPE, evtype).0, alpha, &x[..1], &x[1..2], Some(&x[2..]), tolinf).is_ok();
            if ok || !filter {
                break;
            }
        }
    }
    Problem { mats: vec![er, ei, ed], scalars: vec![alpha, tolinf], ints: vec![dico, stdom, evtype] }
}

fn ab09jx_rust(p: &mut Problem) -> Status {
    let [dico, stdom, evtype] = p.ints[..] else { unreachable!() };
    let [er, ei, ed] = &p.mats[..] else { unreachable!() };
    Status::from_result(&ab09::ab09jx(
        pick(&DICO, dico).0, pick(&STDOM, stdom).0, pick(&EVTYPE, evtype).0, p.scalars[0], er.col_as_slice(0),
        ei.col_as_slice(0), Some(ed.col_as_slice(0)), p.scalars[1],
    ))
}

fn ab09jx_fortran(p: &mut Problem) -> Status {
    let [dico, stdom, evtype] = p.ints[..] else { unreachable!() };
    let (dico, stdom, evtype) = (pick(&DICO, dico).1, pick(&STDOM, stdom).1, pick(&EVTYPE, evtype).1);
    let [mut alpha, mut tolinf] = p.scalars[..] else { unreachable!() };
    let [er, ei, ed] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut info) = (dim(er.nrows()), 0);
    unsafe {
        ffi::ab09jx_(&dico, &stdom, &evtype, &mut n, &mut alpha, er.as_ptr_mut(), ei.as_ptr_mut(), ed.as_ptr_mut(), &mut tolinf, &mut info, 1, 1, 1);
    }
    Status::from_info(info)
}

/// TOLINF = 1.5 is outside [0, 1): Rust "TOLINF", Fortran INFO < 0.
fn ab09jx_bad_tolinf() -> Problem {
    Problem { mats: vec![ones(3, 1), ones(3, 1), ones(3, 1)], scalars: vec![0.0, 1.5], ints: vec![0, 0, 1] }
}

// ---- AB09KX: projection of V*G*W or conj(V)*G*conj(W). mats = [A, B, C, D, AV, BV, CV, DV, AW, BW, CW, DW];
// ints = [job, dico, weight] + [iwarn] ----

const WEIGHT: [u8; 4] = [b'N', b'L', b'R', b'B'];

fn ab09kx_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = (rng.random_range(0..=n / 2 + 2), rng.random_range(0..=n / 2 + 2));
    let (nv, nw) = (rng.random_range(0..=n / 2 + 2), rng.random_range(0..=n / 2 + 2));
    let [job, dico, weight] = modes(rng, &[2, 2, 4])[..] else { unreachable!() };
    let discr = dico == 1;
    // Weights antistable for job N, stable for job C; about 1 in 8 is in the
    // wrong domain on purpose, which sets IWARN without failing.
    let anti = |rng: &mut SmallRng| (job == 0) != rng.random_bool(0.125);
    let a = schur_in_domain(rng, n, discr, false);
    let (av_anti, aw_anti) = (anti(rng), anti(rng));
    Problem {
        mats: vec![
            a, random_mat(rng, n, m), random_mat(rng, p, n), random_mat(rng, p, m),
            general_in_domain(rng, nv, discr, av_anti), random_mat(rng, nv, p), random_mat(rng, p, nv), random_mat(rng, p, p),
            general_in_domain(rng, nw, discr, aw_anti), random_mat(rng, nw, m), random_mat(rng, m, nw), random_mat(rng, m, m),
        ],
        ints: vec![job, dico, weight],
        ..Default::default()
    }
}

fn ab09kx_rust(p: &mut Problem) -> Status {
    let [job, dico, weight] = p.ints[..3] else { unreachable!() };
    let [a, b, c, d, av, bv, cv, dv, aw, bw, cw, dw] = &mut p.mats[..] else { unreachable!() };
    let v = (weight & 1 == 1).then(|| ab09::WeightSys { a: av.as_mut(), b: bv.as_mut(), c: cv.as_mut(), d: dv.as_ref() });
    let w = (weight & 2 == 2).then(|| ab09::WeightSys { a: aw.as_mut(), b: bw.as_mut(), c: cw.as_mut(), d: dw.as_ref() });
    let r = ab09::ab09kx(pick(&KXJOB, job).0, pick(&DICO, dico).0, a.as_ref(), b.as_mut(), c.as_mut(), d.as_mut(), v, w);
    if let Ok(iwarn) = r {
        p.ints.push(iwarn);
    }
    Status::from_result(&r)
}

fn ab09kx_fortran(p: &mut Problem) -> Status {
    let [job, dico, weight] = p.ints[..3] else { unreachable!() };
    let (job, dico, wt) = (pick(&KXJOB, job).1, pick(&DICO, dico).1, WEIGHT[weight as usize]);
    let [a, b, c, d, av, bv, cv, dv, aw, bw, cw, dw] = &mut p.mats[..] else { unreachable!() };
    let (nn, nvv, nww) = (a.nrows(), av.nrows(), aw.nrows());
    let (mut n, mut nv, mut nw, mut m, mut pp) = (dim(nn), dim(nvv), dim(nww), dim(b.ncols()), dim(c.nrows()));
    let (mut lda, mut ldb, mut ldc, mut ldd) = (ld(a), ld(b), ld(c), ld(d));
    let (mut ldav, mut ldbv, mut ldcv, mut lddv) = (ld(av), ld(bv), ld(cv), ld(dv));
    let (mut ldaw, mut ldbw, mut ldcw, mut lddw) = (ld(aw), ld(bw), ld(cw), ld(dw));
    let mut ldwork = dim(big_work(nn + nvv + nww + b.ncols() + c.nrows()));
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut iwarn, mut info) = (0, 0);
    unsafe {
        ffi::ab09kx_(
            &job, &dico, &wt, &mut n, &mut nv, &mut nw, &mut m, &mut pp, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb,
            c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, av.as_ptr_mut(), &mut ldav, bv.as_ptr_mut(), &mut ldbv,
            cv.as_ptr_mut(), &mut ldcv, dv.as_ptr_mut(), &mut lddv, aw.as_ptr_mut(), &mut ldaw, bw.as_ptr_mut(), &mut ldbw,
            cw.as_ptr_mut(), &mut ldcw, dw.as_ptr_mut(), &mut lddw, dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1, 1, 1,
        );
    }
    if info == 0 {
        p.ints.push(iwarn);
    }
    Status::from_info(info)
}

/// The weights' real Schur forms (AV, BV, CV / AW, BW, CW) are determined only
/// up to the orthogonal Schur basis (block order and signs), so they are replaced
/// by orthogonally invariant Frobenius norms; BS, CS, DS are compared in full.
fn ab09kx_clean(p: &mut Problem) {
    for k in [4, 5, 6, 8, 9, 10] {
        let nrm = p.mats[k].norm_l2();
        p.mats[k] = Mat::from_fn(1, 1, |_, _| nrm);
    }
}

/// B must have 9 rows but has 8: Rust "A/B", Fortran LDB < N.
fn ab09kx_bad_b() -> Problem {
    Problem {
        mats: vec![
            ones(BAD_N, BAD_N), ones(SHORT, 2), ones(2, BAD_N), ones(2, 2),
            ones(1, 1), ones(1, 2), ones(2, 1), ones(2, 2), ones(1, 1), ones(1, 2), ones(2, 1), ones(2, 2),
        ],
        ints: vec![0, 0, 0],
        ..Default::default()
    }
}
