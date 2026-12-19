//! Comparison cases for group g02: ab07md ab07nd ab08md ab08nd ab08nx ab09dd ab09ix ab09jv ab09jw ab09jx ab09kx.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use rlicot::a::{ab07, ab08};

/// Sizes for the O(n^3) rank-reduction routines, whose many reflector sweeps dominate.
const ZERO_SIZES: &[usize] = &[4, 16, 64, 128];

pub const CASES: &[Case] = &[
    Case { name: "ab07md", illegal: &[ab07md_bad_b as fn() -> Problem], make: ab07md_make, rust: ab07md_rust, fortran: ab07md_fortran, clean: ab07md_clean, bitwise: true, ..Case::DEFAULT },
    Case { name: "ab07nd", illegal: &[ab07nd_bad_b as fn() -> Problem], make: ab07nd_make, rust: ab07nd_rust, fortran: ab07nd_fortran, tol_k: 64.0, known_mismatch: Some("RCOND: the Fortran takes DNORM = DLANGE of the LU factors (after DGETRF, AB07ND.f:207); the port takes the 1-norm of D before factoring, so RCOND and the INFO = M+1 warning differ"), ..Case::DEFAULT },
    Case { name: "ab08md", sizes: ZERO_SIZES, illegal: &[ab08md_bad_b as fn() -> Problem], make: ab08md_make, rust: ab08md_rust, fortran: ab08md_fortran, ..Case::DEFAULT },
    Case { name: "ab08nd", sizes: ZERO_SIZES, illegal: &[ab08md_bad_b as fn() -> Problem], make: ab08md_make, rust: ab08nd_rust, fortran: ab08nd_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "ab08nx", sizes: ZERO_SIZES, illegal: &[ab08nx_bad_svlmax as fn() -> Problem], make: ab08nx_make, rust: ab08nx_rust, fortran: ab08nx_fortran, clean: ab08nx_clean, tol_k: 64.0, ..Case::DEFAULT },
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
    if p > 0 && m > 0 && rng.random_bool(0.4) {
        let r = rng.random_range(0..p.min(m));
        let d = random_mat(rng, p, r) * random_mat(rng, r, m);
        abcd.as_mut().submatrix_mut(n, 0, p, m).copy_from(&d);
    }
    let svlmax = if rng.random_bool(0.5) { 0.0 } else { abcd.norm_l2() };
    Problem {
        mats: vec![abcd],
        scalars: vec![svlmax, if rng.random_bool(0.5) { 0.0 } else { 1e-10 }],
        ints: vec![n as i32, m as i32, p as i32, rng.random_range(0..2)],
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
