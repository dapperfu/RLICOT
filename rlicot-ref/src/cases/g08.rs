//! Comparison cases for group g08: mb02pd mb02qd mb02qy mb02rd mb02rz mb02sd mb02sz mb02td mb02tz mb02ud mb02uu mb02uv mb02vd mb02wd mb02xd mb02yd.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use crate::keep_band;
use faer::c64;
use rlicot::m::mb02;

/// Purpose: Comparison cases for the MB02 solvers and factorizations of group g08.
/// Reference: Req: SRS-VERIF-001, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
/// Reference: Req: SRS-VERIF-002, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
pub const CASES: &[Case] = &[
    Case { name: "mb02sd", illegal: &[mb02sd_bad_h as fn() -> Problem], make: hess_make, rust: mb02sd_rust, fortran: mb02sd_fortran, ..Case::DEFAULT },
    Case { name: "mb02rd", illegal: &[mb02rd_bad_b as fn() -> Problem], make: mb02rd_make, rust: mb02rd_rust, fortran: mb02rd_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb02td", illegal: &[mb02td_bad_hnorm as fn() -> Problem], make: mb02td_make, rust: mb02td_rust, fortran: mb02td_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb02sz", illegal: &[mb02sz_bad_h as fn() -> Problem], make: chess_make, rust: mb02sz_rust, fortran: mb02sz_fortran, ..Case::DEFAULT },
    Case { name: "mb02rz", illegal: &[mb02rz_bad_b as fn() -> Problem], make: mb02rz_make, rust: mb02rz_rust, fortran: mb02rz_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb02tz", illegal: &[mb02tz_bad_hnorm as fn() -> Problem], make: mb02tz_make, rust: mb02tz_rust, fortran: mb02tz_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb02uv", sizes: CUBIC_SIZES, make: mb02uv_make, rust: mb02uv_rust, fortran: mb02uv_fortran, clean: mb02uv_clean, ..Case::DEFAULT },
    Case { name: "mb02uu", make: mb02uu_make, rust: mb02uu_rust, fortran: mb02uu_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb02vd", sizes: CUBIC_SIZES, illegal: &[mb02vd_bad_a as fn() -> Problem], make: mb02vd_make, rust: mb02vd_rust, fortran: mb02vd_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb02qy", sizes: CUBIC_SIZES, illegal: &[mb02qy_bad_rank as fn() -> Problem], make: mb02qy_make, rust: mb02qy_rust, fortran: mb02qy_fortran, clean: mb02qy_clean, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb02qd", sizes: CUBIC_SIZES, illegal: &[mb02qd_bad_rcond as fn() -> Problem], make: mb02qd_make, rust: mb02qd_rust, fortran: mb02qd_fortran, clean: mb02qd_clean, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb02pd", sizes: CUBIC_SIZES, illegal: &[mb02pd_bad_b as fn() -> Problem], make: mb02pd_make, rust: mb02pd_rust, fortran: mb02pd_fortran, clean: mb02pd_clean, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb02ud", sizes: SVD_SIZES, illegal: &[mb02ud_bad_rcond as fn() -> Problem], make: mb02ud_make, rust: mb02ud_rust, fortran: mb02ud_fortran, clean: mb02ud_clean, tol_k: 256.0, ..Case::DEFAULT },
    Case { name: "mb02wd", sizes: CUBIC_SIZES, illegal: &[mb02wd_bad_a as fn() -> Problem], make: mb02wd_make, rust: mb02wd_rust, fortran: mb02wd_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb02xd", sizes: CUBIC_SIZES, illegal: &[mb02xd_bad_b as fn() -> Problem], make: mb02xd_make, rust: mb02xd_rust, fortran: mb02xd_fortran, clean: mb02xd_clean, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "mb02yd", sizes: CUBIC_SIZES, illegal: &[mb02yd_bad_rank as fn() -> Problem], make: mb02yd_make, rust: mb02yd_rust, fortran: mb02yd_fortran, tol_k: 64.0, ..Case::DEFAULT },
];

/// O(n^3) unblocked factorizations: keep the largest benchmark well under a second.
const CUBIC_SIZES: &[usize] = &[8, 64, 256];
/// SVD-based MB02UD.
const SVD_SIZES: &[usize] = &[4, 16, 64, 128];

/// Fortran leading dimension that stays legal for matrices without columns.
fn ldn(a: &Mat<f64>, need: usize) -> i32 {
    if a.ncols() == 0 { dim(need.max(1)) } else { ld(a) }
}

/// Contiguous column-major copy of `a` (leading dimension nrows, one pad entry).
fn flat(a: &Mat<f64>) -> Vec<f64> {
    let mut v: Vec<f64> = (0..a.ncols()).flat_map(|j| (0..a.nrows()).map(move |i| (i, j))).map(|(i, j)| a[(i, j)]).collect();
    v.push(0.0);
    v
}

fn col(v: &[f64]) -> Mat<f64> {
    Mat::from_fn(v.len(), 1, |i, _| v[i])
}

/// Full rank half the time, else about a third of the columns exactly zero.
/// Exact zeros (not a low-rank product) keep the trailing block after
/// elimination exactly zero, so pivot choices are not decided by rounding noise.
fn maybe_deficient(rng: &mut SmallRng, m: usize, n: usize) -> Mat<f64> {
    let mut a = random_mat(rng, m, n);
    if rng.random_bool(0.5) {
        for _ in 0..n.div_ceil(3) {
            let j = rng.random_range(0..n);
            a.col_mut(j).fill(0.0);
        }
    }
    a
}

/// Row count m around n, for rectangular routines.
fn rows_near(rng: &mut SmallRng, n: usize) -> usize {
    [n, n + 2, n.saturating_sub(2)][rng.random_range(0..3)]
}

// ---- shared helpers ----

/// 0-based pivots stored after `skip` leading ints.
fn piv_of(p: &Problem, skip: usize) -> Vec<usize> {
    p.ints[skip..].iter().map(|&i| i as usize).collect()
}

/// 1-based Fortran pivots (plus one pad entry) from the 0-based ones after `skip` leading ints.
fn fpiv_of(p: &Problem, skip: usize) -> Vec<i32> {
    let mut v: Vec<i32> = p.ints[skip..].iter().map(|&i| i + 1).collect();
    v.push(0);
    v
}

fn hessenberg(rng: &mut SmallRng, n: usize) -> Mat<f64> {
    let mut h = random_mat(rng, n, n);
    keep_band(&mut h, 1, n);
    h
}

/// Complex matrix from a (real, imaginary) pair.
fn cmat(re: &Mat<f64>, im: &Mat<f64>) -> Mat<c64> {
    Mat::from_fn(re.nrows(), re.ncols(), |i, j| c64::new(re[(i, j)], im[(i, j)]))
}

fn split(z: &Mat<c64>) -> (Mat<f64>, Mat<f64>) {
    (Mat::from_fn(z.nrows(), z.ncols(), |i, j| z[(i, j)].re), Mat::from_fn(z.nrows(), z.ncols(), |i, j| z[(i, j)].im))
}

/// Column-major Fortran COMPLEX*16 array with leading dimension `re.nrows()` (plus one pad entry).
fn fcplx(re: &Mat<f64>, im: &Mat<f64>) -> Vec<[f64; 2]> {
    let mut v = Vec::with_capacity(re.nrows() * re.ncols() + 1);
    for j in 0..re.ncols() {
        for i in 0..re.nrows() {
            v.push([re[(i, j)], im[(i, j)]]);
        }
    }
    v.push([0.0, 0.0]);
    v
}

fn unfcplx(v: &[[f64; 2]], re: &mut Mat<f64>, im: &mut Mat<f64>) {
    let m = re.nrows();
    for j in 0..re.ncols() {
        for i in 0..m {
            re[(i, j)] = v[i + j * m][0];
            im[(i, j)] = v[i + j * m][1];
        }
    }
}

/// Matrix 1-norm (`one`) or infinity-norm of entries with magnitude `abs`.
fn gnorm<T>(a: &Mat<T>, one: bool, abs: impl Fn(&T) -> f64) -> f64 {
    let (r, c) = if one { (a.nrows(), a.ncols()) } else { (a.ncols(), a.nrows()) };
    (0..c).map(|j| (0..r).map(|i| if one { abs(&a[(i, j)]) } else { abs(&a[(j, i)]) }).sum::<f64>()).fold(0.0, f64::max)
}

const CNORM: [(mb02::CondNorm, u8); 2] = [(mb02::CondNorm::One, b'O'), (mb02::CondNorm::Infinity, b'I')];
const TRANSC: [(mb02::TransC, u8); 3] = [(mb02::TransC::No, b'N'), (mb02::TransC::Trans, b'T'), (mb02::TransC::ConjTrans, b'C')];

// ---- MB02SD: Hessenberg LU. mats = [H]; ints = pivots (0-based) after the call ----

fn hess_make(n: usize, rng: &mut SmallRng) -> Problem {
    Problem { mats: vec![hessenberg(rng, n)], ..Default::default() }
}

fn mb02sd_rust(p: &mut Problem) -> Status {
    let r = mb02::mb02sd(p.mats[0].as_mut());
    if let Ok(ipiv) = &r {
        p.ints = ipiv.iter().map(|&i| i as i32).collect();
    }
    Status::from_result(&r)
}

fn mb02sd_fortran(p: &mut Problem) -> Status {
    let h = &mut p.mats[0];
    let nn = h.ncols();
    let (mut n, mut ldh, mut info) = (dim(nn), ld(h), 0);
    let mut ipiv = vec![0i32; nn + 1];
    unsafe { ffi::mb02sd_(&mut n, h.as_ptr_mut(), &mut ldh, ipiv.as_mut_ptr(), &mut info) };
    p.ints = ipiv[..nn].iter().map(|&i| i - 1).collect();
    Status::from_info(info)
}

/// H must be 9 x 9 but is 8 x 9: Rust "H", Fortran LDH < N (INFO = -3).
fn mb02sd_bad_h() -> Problem {
    Problem { mats: vec![ones(SHORT, BAD_N)], ..Default::default() }
}

/// Hessenberg H (original, factored by the Rust MB02SD, pivots), retried until nonsingular.
fn factored_hess(n: usize, rng: &mut SmallRng) -> (Mat<f64>, Mat<f64>, Vec<i32>) {
    loop {
        let h0 = hessenberg(rng, n);
        let mut h = h0.clone();
        if let Ok(ipiv) = mb02::mb02sd(h.as_mut()) {
            return (h0, h, ipiv.iter().map(|&i| i as i32).collect());
        }
    }
}

// ---- MB02RD: solve with MB02SD factors. mats = [H, B]; ints = [trans, ipiv...] ----

fn mb02rd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (_, h, ipiv) = factored_hess(n, rng);
    let mut ints = vec![rng.random_range(0..2)];
    ints.extend(ipiv);
    let nrhs = rng.random_range(0..4);
    Problem { mats: vec![h, random_mat(rng, n, nrhs)], ints, ..Default::default() }
}

fn mb02rd_rust(p: &mut Problem) -> Status {
    let (trans, ipiv) = (pick(&TRANS, p.ints[0]).0, piv_of(p, 1));
    let [h, b] = mats_of(p) else { unreachable!() };
    Status::from_result(&mb02::mb02rd(trans, h.as_ref(), &ipiv, b.as_mut()))
}

fn mb02rd_fortran(p: &mut Problem) -> Status {
    let (trans, mut ipiv) = (pick(&TRANS, p.ints[0]).1, fpiv_of(p, 1));
    let [h, b] = mats_of(p) else { unreachable!() };
    let (mut n, mut nrhs, mut ldh, mut ldb, mut info) = (dim(h.ncols()), dim(b.ncols()), ld(h), ld(b), 0);
    unsafe { ffi::mb02rd_(&trans, &mut n, &mut nrhs, h.as_ptr_mut(), &mut ldh, ipiv.as_mut_ptr(), b.as_ptr_mut(), &mut ldb, &mut info, 1) };
    Status::from_info(info)
}

/// B must have 9 rows but has 8: Rust "B", Fortran LDB < N (INFO = -8).
fn mb02rd_bad_b() -> Problem {
    let mut h = ones(BAD_N, BAD_N);
    keep_band(&mut h, 0, BAD_N);
    let mut ints = vec![0];
    ints.extend(0..BAD_N as i32);
    Problem { mats: vec![h, ones(SHORT, 2)], ints, ..Default::default() }
}

// ---- MB02TD: condition estimate from MB02SD factors. mats = [H]; scalars = [hnorm, rcond]; ints = [norm, ipiv...] ----

fn mb02td_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (h0, h, ipiv) = factored_hess(n, rng);
    let k = rng.random_range(0..2);
    let mut ints = vec![k];
    ints.extend(ipiv);
    Problem { mats: vec![h], scalars: vec![gnorm(&h0, k == 0, |x| x.abs()), 0.0], ints }
}

fn mb02td_rust(p: &mut Problem) -> Status {
    let (nrm, ipiv) = (pick(&CNORM, p.ints[0]).0, piv_of(p, 1));
    let r = mb02::mb02td(nrm, p.scalars[0], p.mats[0].as_ref(), &ipiv);
    if let Ok(rc) = r {
        p.scalars[1] = rc;
    }
    Status::from_result(&r)
}

fn mb02td_fortran(p: &mut Problem) -> Status {
    let (nrm, mut ipiv) = (pick(&CNORM, p.ints[0]).1, fpiv_of(p, 1));
    let (mut hnorm, mut rcond, mut info) = (p.scalars[0], 0.0, 0);
    let h = &mut p.mats[0];
    let (mut n, mut ldh) = (dim(h.ncols()), ld(h));
    let mut iwork = vec![0i32; h.ncols() + 1];
    let mut dwork = vec![0.0; 3 * h.ncols() + 1];
    unsafe {
        ffi::mb02td_(&nrm, &mut n, &mut hnorm, h.as_ptr_mut(), &mut ldh, ipiv.as_mut_ptr(), &mut rcond, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut info, 1)
    };
    p.scalars[1] = rcond;
    Status::from_info(info)
}

/// Negative HNORM: Rust "HNORM", Fortran INFO = -3.
fn mb02td_bad_hnorm() -> Problem {
    Problem { mats: vec![ones(2, 2)], scalars: vec![-1.0, 0.0], ints: vec![0, 0, 1] }
}

// ---- MB02SZ: complex Hessenberg LU. mats = [Hre, Him]; ints = pivots ----

fn chess_make(n: usize, rng: &mut SmallRng) -> Problem {
    Problem { mats: vec![hessenberg(rng, n), hessenberg(rng, n)], ..Default::default() }
}

fn mb02sz_rust(p: &mut Problem) -> Status {
    let mut h = cmat(&p.mats[0], &p.mats[1]);
    let r = mb02::mb02sz(h.as_mut());
    let (re, im) = split(&h);
    p.mats = vec![re, im];
    if let Ok(ipiv) = &r {
        p.ints = ipiv.iter().map(|&i| i as i32).collect();
    }
    Status::from_result(&r)
}

fn mb02sz_fortran(p: &mut Problem) -> Status {
    let [re, im] = mats_of(p) else { unreachable!() };
    let nn = re.ncols();
    let mut h = fcplx(re, im);
    let (mut n, mut ldh, mut info) = (dim(nn), dim(re.nrows().max(1)), 0);
    let mut ipiv = vec![0i32; nn + 1];
    unsafe { ffi::mb02sz_(&mut n, h.as_mut_ptr(), &mut ldh, ipiv.as_mut_ptr(), &mut info) };
    unfcplx(&h, re, im);
    p.ints = ipiv[..nn].iter().map(|&i| i - 1).collect();
    Status::from_info(info)
}

/// H must be 9 x 9 but is 8 x 9: Rust "H", Fortran LDH < N (INFO = -3).
fn mb02sz_bad_h() -> Problem {
    Problem { mats: vec![ones(SHORT, BAD_N), ones(SHORT, BAD_N)], ..Default::default() }
}

fn factored_chess(n: usize, rng: &mut SmallRng) -> (Mat<c64>, Mat<c64>, Vec<i32>) {
    loop {
        let h0 = cmat(&hessenberg(rng, n), &hessenberg(rng, n));
        let mut h = h0.clone();
        if let Ok(ipiv) = mb02::mb02sz(h.as_mut()) {
            return (h0, h, ipiv.iter().map(|&i| i as i32).collect());
        }
    }
}

// ---- MB02RZ: complex solve. mats = [Hre, Him, Bre, Bim]; ints = [trans, ipiv...] ----

fn mb02rz_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (_, h, ipiv) = factored_chess(n, rng);
    let (hr, hi) = split(&h);
    let mut ints = vec![rng.random_range(0..3)];
    ints.extend(ipiv);
    let nrhs = rng.random_range(0..4);
    Problem { mats: vec![hr, hi, random_mat(rng, n, nrhs), random_mat(rng, n, nrhs)], ints, ..Default::default() }
}

fn mb02rz_rust(p: &mut Problem) -> Status {
    let (trans, ipiv) = (pick(&TRANSC, p.ints[0]).0, piv_of(p, 1));
    let h = cmat(&p.mats[0], &p.mats[1]);
    let mut b = cmat(&p.mats[2], &p.mats[3]);
    let r = mb02::mb02rz(trans, h.as_ref(), &ipiv, b.as_mut());
    (p.mats[2], p.mats[3]) = split(&b);
    Status::from_result(&r)
}

fn mb02rz_fortran(p: &mut Problem) -> Status {
    let (trans, mut ipiv) = (pick(&TRANSC, p.ints[0]).1, fpiv_of(p, 1));
    let [hr, hi, br, bi] = mats_of(p) else { unreachable!() };
    let (mut h, mut b) = (fcplx(hr, hi), fcplx(br, bi));
    let (mut n, mut nrhs, mut ldh, mut ldb, mut info) = (dim(hr.ncols()), dim(br.ncols()), dim(hr.nrows().max(1)), dim(br.nrows().max(1)), 0);
    unsafe { ffi::mb02rz_(&trans, &mut n, &mut nrhs, h.as_mut_ptr(), &mut ldh, ipiv.as_mut_ptr(), b.as_mut_ptr(), &mut ldb, &mut info, 1) };
    unfcplx(&b, br, bi);
    Status::from_info(info)
}

/// B must have 9 rows but has 8: Rust "B", Fortran LDB < N (INFO = -8).
fn mb02rz_bad_b() -> Problem {
    let mut h = ones(BAD_N, BAD_N);
    keep_band(&mut h, 0, BAD_N);
    let mut ints = vec![0];
    ints.extend(0..BAD_N as i32);
    Problem { mats: vec![h.clone(), h, ones(SHORT, 2), ones(SHORT, 2)], ints, ..Default::default() }
}

// ---- MB02TZ: complex condition estimate. mats = [Hre, Him]; scalars = [hnorm, rcond]; ints = [norm, ipiv...] ----

fn mb02tz_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (h0, h, ipiv) = factored_chess(n, rng);
    let k = rng.random_range(0..2);
    let mut ints = vec![k];
    ints.extend(ipiv);
    let (hr, hi) = split(&h);
    Problem { mats: vec![hr, hi], scalars: vec![gnorm(&h0, k == 0, |z| z.norm()), 0.0], ints }
}

fn mb02tz_rust(p: &mut Problem) -> Status {
    let (nrm, ipiv) = (pick(&CNORM, p.ints[0]).0, piv_of(p, 1));
    let h = cmat(&p.mats[0], &p.mats[1]);
    let r = mb02::mb02tz(nrm, p.scalars[0], h.as_ref(), &ipiv);
    if let Ok(rc) = r {
        p.scalars[1] = rc;
    }
    Status::from_result(&r)
}

fn mb02tz_fortran(p: &mut Problem) -> Status {
    let (nrm, mut ipiv) = (pick(&CNORM, p.ints[0]).1, fpiv_of(p, 1));
    let (mut hnorm, mut rcond, mut info) = (p.scalars[0], 0.0, 0);
    let [hr, hi] = mats_of(p) else { unreachable!() };
    let mut h = fcplx(hr, hi);
    let (mut n, mut ldh) = (dim(hr.ncols()), dim(hr.nrows().max(1)));
    let mut dwork = vec![0.0; hr.ncols() + 1];
    let mut zwork = vec![[0.0; 2]; 2 * hr.ncols() + 1];
    unsafe {
        ffi::mb02tz_(&nrm, &mut n, &mut hnorm, h.as_mut_ptr(), &mut ldh, ipiv.as_mut_ptr(), &mut rcond, dwork.as_mut_ptr(), zwork.as_mut_ptr(), &mut info, 1)
    };
    p.scalars[1] = rcond;
    Status::from_info(info)
}

/// Negative HNORM: Rust "HNORM", Fortran INFO = -3.
fn mb02tz_bad_hnorm() -> Problem {
    Problem { mats: vec![ones(2, 2), ones(2, 2)], scalars: vec![-1.0, 0.0], ints: vec![0, 0, 1] }
}

// ---- MB02UV: complete-pivoting LU. mats = [A]; ints = [info, ipiv (n)..., jpiv (n)...] after the call ----

/// The Fortran MB02UV/MB02UU touch A(1,1) even when N = 0 (N >= 1 is implied), so n = 0 becomes 1.
fn mb02uv_make(n: usize, rng: &mut SmallRng) -> Problem {
    let n = n.max(1);
    Problem { mats: vec![maybe_deficient(rng, n, n)], ..Default::default() }
}

/// The Fortran sets IPIV and JPIV only for indices 1..N-1; the last entries are dropped.
fn mb02uv_clean(p: &mut Problem) {
    let n = p.mats[0].nrows();
    let (ipiv, jpiv) = (p.ints[1..n].to_vec(), p.ints[n + 1..2 * n].to_vec());
    p.ints = std::iter::once(p.ints[0]).chain(ipiv).chain(jpiv).collect();
}

fn mb02uv_rust(p: &mut Problem) -> Status {
    let r = mb02::mb02uv(p.mats[0].as_mut());
    if let Ok(f) = &r {
        p.ints = std::iter::once(f.info as i32).chain(f.ipiv.iter().chain(&f.jpiv).map(|&i| i as i32)).collect();
    }
    Status::from_result(&r)
}

fn mb02uv_fortran(p: &mut Problem) -> Status {
    let a = &mut p.mats[0];
    let nn = a.ncols();
    let (mut n, mut lda, mut info) = (dim(nn), ld(a), 0);
    let (mut ipiv, mut jpiv) = (vec![0i32; nn + 1], vec![0i32; nn + 1]);
    unsafe { ffi::mb02uv_(&mut n, a.as_ptr_mut(), &mut lda, ipiv.as_mut_ptr(), jpiv.as_mut_ptr(), &mut info) };
    p.ints = std::iter::once(info).chain(ipiv[..nn].iter().chain(&jpiv[..nn]).map(|&i| i - 1)).collect();
    Status::Ok
}

// ---- MB02UU: solve with MB02UV factors. mats = [A, rhs (n x 1)]; scalars = [scale]; ints = [ipiv (n)..., jpiv (n)...] ----

fn mb02uu_make(n: usize, rng: &mut SmallRng) -> Problem {
    let n = n.max(1);
    let mut a = random_mat(rng, n, n);
    let f = mb02::mb02uv(a.as_mut()).expect("mb02uv");
    let ints = f.ipiv.iter().chain(&f.jpiv).map(|&i| i as i32).collect();
    Problem { mats: vec![a, random_mat(rng, n, 1)], scalars: vec![0.0], ints }
}

fn mb02uu_rust(p: &mut Problem) -> Status {
    let n = p.mats[0].nrows();
    let (ipiv, jpiv) = (piv_of(p, 0)[..n].to_vec(), piv_of(p, n));
    let [a, rhs] = mats_of(p) else { unreachable!() };
    let r = mb02::mb02uu(a.as_ref(), rhs.col_as_slice_mut(0), &ipiv, &jpiv);
    if let Ok(s) = r {
        p.scalars[0] = s;
    }
    Status::from_result(&r)
}

fn mb02uu_fortran(p: &mut Problem) -> Status {
    let nn = p.mats[0].nrows();
    let all = fpiv_of(p, 0);
    let (mut ipiv, mut jpiv) = (all[..nn].to_vec(), all[nn..].to_vec());
    ipiv.push(0);
    let mut scale = 0.0;
    let [a, rhs] = mats_of(p) else { unreachable!() };
    let (mut n, mut lda) = (dim(nn), ld(a));
    unsafe { ffi::mb02uu_(&mut n, a.as_ptr_mut(), &mut lda, rhs.as_ptr_mut(), ipiv.as_mut_ptr(), jpiv.as_mut_ptr(), &mut scale) };
    p.scalars[0] = scale;
    Status::Ok
}

// ---- MB02VD: X op(A) = B. mats = [A, B (m x n)]; ints = [trans, ipiv...] ----

fn mb02vd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = rows_near(rng, n);
    Problem { mats: vec![random_mat(rng, n, n), random_mat(rng, m, n)], ints: vec![rng.random_range(0..2)], ..Default::default() }
}

fn mb02vd_rust(p: &mut Problem) -> Status {
    let trans = pick(&TRANS, p.ints[0]).0;
    let [a, b] = mats_of(p) else { unreachable!() };
    let r = mb02::mb02vd(trans, a.as_mut(), b.as_mut());
    if let Ok(ipiv) = &r {
        p.ints.extend(ipiv.iter().map(|&i| i as i32));
    }
    Status::from_result(&r)
}

fn mb02vd_fortran(p: &mut Problem) -> Status {
    let trans = pick(&TRANS, p.ints[0]).1;
    let [a, b] = mats_of(p) else { unreachable!() };
    let nn = a.ncols();
    let (mut m, mut n, mut lda, mut ldb, mut info) = (dim(b.nrows()), dim(nn), ld(a), ldn(b, b.nrows()), 0);
    let mut ipiv = vec![0i32; nn + 1];
    unsafe { ffi::mb02vd_(&trans, &mut m, &mut n, a.as_ptr_mut(), &mut lda, ipiv.as_mut_ptr(), b.as_ptr_mut(), &mut ldb, &mut info, 1) };
    p.ints.extend(ipiv[..nn].iter().map(|&i| i - 1));
    Status::from_info(info)
}

/// A must be 9 x 9 but is 8 x 9: Rust "A", Fortran LDA < N (INFO = -5).
fn mb02vd_bad_a() -> Problem {
    Problem { mats: vec![ones(SHORT, BAD_N), ones(3, BAD_N)], ints: vec![0], ..Default::default() }
}

// ---- MB02QY: minimum norm solution from MB03OY factors. mats = [A, B, tau]; ints = [rank, jpvt...] ----

fn mb02qy_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = rows_near(rng, n);
    let mut a = maybe_deficient(rng, m, n);
    let qr = rlicot::m::mb03::mb03oy(a.as_mut(), 1e-10, 0.0).expect("mb03oy");
    let nrhs = rng.random_range(0..4);
    let mut ints = vec![qr.rank as i32];
    ints.extend(qr.jpvt.iter().map(|&i| i as i32));
    // MB03OY returns no permutation when min(m, n) = 0: use the identity.
    if ints.len() < n + 1 {
        ints.extend((ints.len() - 1) as i32..n as i32);
    }
    Problem { mats: vec![a, random_mat(rng, m.max(n), nrhs), Mat::zeros(m.min(n), 1)], ints, ..Default::default() }
}

fn mb02qy_rust(p: &mut Problem) -> Status {
    let (rank, jpvt) = (p.ints[0] as usize, piv_of(p, 1));
    let [a, b, tau] = mats_of(p) else { unreachable!() };
    let r = mb02::mb02qy(rank, a.as_mut(), &jpvt, b.as_mut());
    if let Ok(t) = &r {
        *tau = col(t);
    }
    Status::from_result(&r)
}

fn mb02qy_fortran(p: &mut Problem) -> Status {
    let (mut rank, mut jpvt) = (p.ints[0], fpiv_of(p, 1));
    let [a, b, tau] = mats_of(p) else { unreachable!() };
    let (mm, nn, nrhs) = (a.nrows(), a.ncols(), b.ncols());
    let (mut m, mut n, mut nr, mut lda, mut ldb, mut info) = (dim(mm), dim(nn), dim(nrhs), ldn(a, mm), ldn(b, mm.max(nn)), 0);
    let mut t = vec![0.0; mm.min(nn) + 1];
    let mut lwork = dim(64 * (mm + nn + nrhs + 1));
    let mut dwork = vec![0.0; lwork as usize];
    unsafe {
        ffi::mb02qy_(&mut m, &mut n, &mut nr, &mut rank, a.as_ptr_mut(), &mut lda, jpvt.as_mut_ptr(), b.as_ptr_mut(), &mut ldb, t.as_mut_ptr(), dwork.as_mut_ptr(), &mut lwork, &mut info)
    };
    *tau = col(&t[..mm.min(nn)]);
    Status::from_info(info)
}

/// Only the RZ factors (rows < rank, upper part), X (first n rows of B) and
/// the first rank entries of tau (none when rank = n) are defined.
fn mb02qy_clean(p: &mut Problem) {
    let rank = p.ints[0] as usize;
    let n = p.mats[0].ncols();
    let a = &mut p.mats[0];
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            if i >= rank || i > j {
                a[(i, j)] = 0.0;
            }
        }
    }
    let b = &mut p.mats[1];
    for j in 0..b.ncols() {
        for i in n..b.nrows() {
            b[(i, j)] = 0.0;
        }
    }
    let keep = if rank == n { 0 } else { rank };
    for i in keep..p.mats[2].nrows() {
        p.mats[2][(i, 0)] = 0.0;
    }
}

/// RANK = 10 > min(M, N) = 9: Rust "RANK", Fortran INFO = -4.
fn mb02qy_bad_rank() -> Problem {
    let mut ints = vec![10];
    ints.extend(0..BAD_N as i32);
    Problem { mats: vec![ones(BAD_N, BAD_N), ones(BAD_N, 1), Mat::zeros(BAD_N, 1)], ints, ..Default::default() }
}

// ---- MB02QD: complete orthogonal LS solve. mats = [A, B, Y]; scalars = [rcond, svlmax, sval x3];
//      ints = [job, iniper, rank, initial flags (in) / jpvt (out)...] ----

const QD_JOB: [(mb02::Mb02qdJob, u8); 2] = [(mb02::Mb02qdJob::LeastSquares, b'L'), (mb02::Mb02qdJob::FreeGiven, b'F')];

fn qd_initial(p: &Problem) -> Option<Vec<bool>> {
    (p.ints[1] == 1).then(|| p.ints[3..].iter().map(|&f| f != 0).collect())
}

fn mb02qd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = rows_near(rng, n);
    let a = maybe_deficient(rng, m, n);
    let nrhs = rng.random_range(0..4);
    let job = rng.random_range(0..2);
    let iniper = rng.random_range(0..2);
    let svlmax = if rng.random_bool(0.5) { 0.0 } else { 2.0 * m as f64 };
    let mut ints = vec![job, iniper, 0];
    ints.extend((0..n).map(|_| rng.random_bool(0.3) as i32));
    let mut p = Problem { mats: vec![a, random_mat(rng, m.max(n), nrhs), Mat::zeros(0, nrhs)], scalars: vec![1e-8, svlmax, 0.0, 0.0, 0.0], ints };
    // Y (the free part) has n - rank rows, packed with that leading dimension
    // in the Fortran; the rank comes from a least-squares trial run on a copy.
    let mut trial = p.clone();
    trial.ints[0] = 0;
    mb02qd_rust(&mut trial);
    let nr = n - trial.ints[2] as usize;
    p.mats[2] = random_mat(rng, nr, nrhs);
    p
}

fn mb02qd_rust(p: &mut Problem) -> Status {
    let (job, initial) = (pick(&QD_JOB, p.ints[0]).0, qd_initial(p));
    let (rcond, svlmax) = (p.scalars[0], p.scalars[1]);
    let [a, b, y] = mats_of(p) else { unreachable!() };
    let r = mb02::mb02qd(job, initial.as_deref(), rcond, svlmax, a.as_mut(), b.as_mut(), Some(y.as_ref()));
    if let Ok(res) = &r {
        p.scalars[2..].copy_from_slice(&res.sval);
        p.ints[2] = res.rank as i32;
        p.ints.truncate(3);
        p.ints.extend(res.jpvt.iter().map(|&i| i as i32));
    }
    Status::from_result(&r)
}

fn mb02qd_fortran(p: &mut Problem) -> Status {
    let (job, iniper) = (pick(&QD_JOB, p.ints[0]).1, if p.ints[1] == 1 { b'P' } else { b'N' });
    let mut jpvt: Vec<i32> = p.ints[3..].to_vec();
    jpvt.push(0);
    let (mut rcond, mut svlmax) = (p.scalars[0], p.scalars[1]);
    let (mut rank, mut info, mut sval) = (0, 0, [0.0; 3]);
    let [a, b, y] = mats_of(p) else { unreachable!() };
    let (mm, nn, nrhs) = (a.nrows(), a.ncols(), b.ncols());
    let mut yv = flat(y);
    let (mut m, mut n, mut nr, mut lda, mut ldb) = (dim(mm), dim(nn), dim(nrhs), ldn(a, mm), ldn(b, mm.max(nn)));
    let mn = mm.min(nn);
    let mut dwork = vec![0.0; (mn + 3 * nn).max(2 * mn + nrhs) + 1];
    unsafe {
        ffi::mb02qd_(
            &job, &iniper, &mut m, &mut n, &mut nr, &mut rcond, &mut svlmax, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, yv.as_mut_ptr(),
            jpvt.as_mut_ptr(), &mut rank, sval.as_mut_ptr(), dwork.as_mut_ptr(), &mut info, 1, 1,
        )
    };
    p.scalars[2..].copy_from_slice(&sval);
    p.ints[2] = rank;
    p.ints.truncate(3);
    p.ints.extend(jpvt[..nn].iter().map(|&i| i - 1));
    Status::from_info(info)
}

/// X occupies only the first n rows of B.
/// JPVT is left unset by the Fortran quick returns (min(m, n) = 0, or A = 0 giving rank 0).
fn mb02qd_clean(p: &mut Problem) {
    let n = p.mats[0].ncols();
    if p.mats[0].nrows().min(n) == 0 || p.ints[2] == 0 {
        p.ints.truncate(3);
    }
    let b = &mut p.mats[1];
    for j in 0..b.ncols() {
        for i in n..b.nrows() {
            b[(i, j)] = 0.0;
        }
    }
}

/// RCOND = 2 > 1: Rust "RCOND", Fortran INFO = -6.
fn mb02qd_bad_rcond() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 1), ones(3, 1)], scalars: vec![2.0, 0.0, 0.0, 0.0, 0.0], ints: vec![0, 0, 0, 0, 0, 0] }
}

// ---- MB02PD: expert LU driver. mats = [A, AF, B, X, R, C, FERR, BERR]; scalars = [rcond, rpvgrw];
//      ints = [fact, trans, equed, ill_conditioned, ipiv...] ----

const PD_FACT: [(mb02::Fact, u8); 3] = [(mb02::Fact::Factored, b'F'), (mb02::Fact::NotFactored, b'N'), (mb02::Fact::Equilibrate, b'E')];
const EQUED: [(mb02::Equed, u8); 4] = [(mb02::Equed::None, b'N'), (mb02::Equed::Row, b'R'), (mb02::Equed::Col, b'C'), (mb02::Equed::Both, b'B')];

fn mb02pd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut a = random_mat(rng, n, n);
    // Badly scaled rows and columns half the time, so equilibration happens.
    if rng.random_bool(0.5) {
        let r: Vec<f64> = (0..n).map(|_| 2f64.powi(rng.random_range(-8..8))).collect();
        let c: Vec<f64> = (0..n).map(|_| 2f64.powi(rng.random_range(-8..8))).collect();
        a = Mat::from_fn(n, n, |i, j| a[(i, j)] * r[i] * c[j]);
    }
    let nrhs = rng.random_range(0..4);
    let fact = rng.random_range(0..3);
    let mut p = Problem {
        mats: vec![a, Mat::zeros(n, n), random_mat(rng, n, nrhs), Mat::zeros(n, nrhs), Mat::zeros(n, 1), Mat::zeros(n, 1), Mat::zeros(nrhs, 1), Mat::zeros(nrhs, 1)],
        scalars: vec![0.0, 0.0],
        ints: vec![fact, rng.random_range(0..2), 0, 0],
    };
    p.ints.extend(std::iter::repeat_n(0, n));
    if fact == 0 {
        // Factored input: the factors, scalings and equilibrated A of an 'E' run on a copy.
        let mut f = p.clone();
        f.ints[0] = 2;
        mb02pd_rust(&mut f);
        f.mats[2] = p.mats[2].clone();
        f.ints[0] = 0;
        p = f;
    }
    p
}

fn mb02pd_rust(p: &mut Problem) -> Status {
    let (fact, trans) = (pick(&PD_FACT, p.ints[0]).0, pick(&TRANS, p.ints[1]).0);
    let mut equed = pick(&EQUED, p.ints[2]).0;
    let mut ipiv = piv_of(p, 4);
    let [a, af, b, x, r, c, ferr, berr] = mats_of(p) else { unreachable!() };
    let res = mb02::mb02pd(fact, trans, a.as_mut(), af.as_mut(), &mut ipiv, &mut equed, r.col_as_slice_mut(0), c.col_as_slice_mut(0), b.as_mut());
    if let Ok(o) = &res {
        x.copy_from(&o.x);
        *ferr = col(&o.ferr);
        *berr = col(&o.berr);
        p.scalars = vec![o.rcond.unwrap_or(0.0), o.rpvgrw.unwrap_or(0.0)];
        p.ints[2] = EQUED.iter().position(|e| e.0 == equed).unwrap() as i32;
        p.ints[3] = o.ill_conditioned as i32;
        p.ints.truncate(4);
        p.ints.extend(ipiv.iter().map(|&i| i as i32));
    }
    Status::from_result(&res)
}

fn mb02pd_fortran(p: &mut Problem) -> Status {
    let (fact, trans) = (pick(&PD_FACT, p.ints[0]).1, pick(&TRANS, p.ints[1]).1);
    let mut equed = pick(&EQUED, p.ints[2]).1;
    let factored = fact == b'F';
    let mut ipiv = fpiv_of(p, 4);
    let (mut rcond, mut info) = (0.0, 0);
    let [a, af, b, x, r, c, ferr, berr] = mats_of(p) else { unreachable!() };
    let (nn, nrhs) = (a.ncols(), b.ncols());
    let (mut n, mut nr, mut lda, mut ldaf, mut ldb, mut ldx) = (dim(nn), dim(nrhs), ld(a), ld(af), ldn(b, nn), ldn(x, nn));
    let mut iwork = vec![0i32; nn + 1];
    let mut dwork = vec![0.0; 4 * nn + 1];
    let (mut fe, mut be) = (vec![0.0; nrhs + 1], vec![0.0; nrhs + 1]);
    unsafe {
        ffi::mb02pd_(
            &fact, &trans, &mut n, &mut nr, a.as_ptr_mut(), &mut lda, af.as_ptr_mut(), &mut ldaf, ipiv.as_mut_ptr(), &mut equed, r.as_ptr_mut(), c.as_ptr_mut(), b.as_ptr_mut(), &mut ldb,
            x.as_ptr_mut(), &mut ldx, &mut rcond, fe.as_mut_ptr(), be.as_mut_ptr(), iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut info, 1, 1, 1,
        )
    };
    *ferr = col(&fe[..nrhs]);
    *berr = col(&be[..nrhs]);
    // INFO = N+1 (RCOND < EPS) still returns X and the bounds; Rust reports it as a flag.
    let ill = nn > 0 && info == dim(nn + 1);
    p.scalars = if factored { vec![0.0, 0.0] } else { vec![rcond, dwork[0]] };
    p.ints[2] = EQUED.iter().position(|e| e.1 == equed).unwrap() as i32;
    p.ints[3] = ill as i32;
    p.ints.truncate(4);
    p.ints.extend(ipiv[..nn].iter().map(|&i| i - 1));
    Status::from_info(if ill { 0 } else { info })
}

/// R (C) is used only when EQUED scales rows (columns).
/// FERR is dropped: it is a DLACN2 estimate built on the rounding-level
/// residual |B - A X|, so it carries no digits that both sides must share.
fn mb02pd_clean(p: &mut Problem) {
    p.mats[6].fill(0.0);
    let e = pick(&EQUED, p.ints[2]).0;
    if !e.rows() {
        p.mats[4].fill(0.0);
    }
    if !e.cols() {
        p.mats[5].fill(0.0);
    }
}

/// B must have 9 rows but has 8: Rust "B", Fortran LDB < N (INFO = -14).
fn mb02pd_bad_b() -> Problem {
    let mut ints = vec![1, 0, 0, 0];
    ints.extend(std::iter::repeat_n(0, BAD_N));
    let z = |r, c| Mat::zeros(r, c);
    Problem {
        mats: vec![ones(BAD_N, BAD_N), z(BAD_N, BAD_N), ones(SHORT, 1), z(BAD_N, 1), z(BAD_N, 1), z(BAD_N, 1), z(1, 1), z(1, 1)],
        scalars: vec![0.0, 0.0],
        ints,
    }
}

// ---- MB02UD: SVD-based minimum norm solve with triangular R. mats = [R, Q, SV, B, RP];
//      scalars = [alpha, rcond]; ints = [fact, side, trans, pinv, rank] ----

fn mb02ud_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = rows_near(rng, n);
    let side = rng.random_range(0..2);
    let l = if side == 0 { m } else { n };
    let mut r = random_mat(rng, l, l);
    keep_triangle(&mut r, true);
    // A dominant diagonal keeps R well conditioned: pinv(R) and inv(S)-scaled P' amplify rounding by cond(R).
    for i in 0..l {
        r[(i, i)] += 2.0f64.copysign(r[(i, i)]);
    }
    // Zero trailing rows half the time: an exactly rank deficient R.
    if rng.random_bool(0.5) {
        for i in l - l / 3..l {
            for j in 0..l {
                r[(i, j)] = 0.0;
            }
        }
    }
    let pinv = rng.random_range(0..2);
    let fact = rng.random_range(0..2);
    let alpha = coef(rng);
    let lp = if pinv == 1 { l } else { 0 };
    let mut p = Problem {
        mats: vec![r, Mat::zeros(l, l), Mat::zeros(l, 1), random_mat(rng, m, n), Mat::zeros(lp, lp)],
        scalars: vec![alpha, 1e-10],
        ints: vec![0, side, rng.random_range(0..2), pinv, 0],
    };
    if fact == 1 {
        // Factored input: the output of an unfactored run on a copy.
        let mut f = p.clone();
        mb02ud_rust(&mut f);
        f.mats[3] = p.mats[3].clone();
        f.ints[0] = 1;
        p = f;
    }
    p
}

fn mb02ud_rust(p: &mut Problem) -> Status {
    let (factored, side, trans, pinv) = (p.ints[0] == 1, pick(&SIDE2, p.ints[1]).0, pick(&TRANS, p.ints[2]).0, p.ints[3] == 1);
    let (alpha, rcond, rank) = (p.scalars[0], p.scalars[1], p.ints[4] as usize);
    let [r, q, sv, b, rp] = mats_of(p) else { unreachable!() };
    let res = mb02::mb02ud(factored, side, trans, pinv, alpha, rcond, rank, r.as_mut(), q.as_mut(), sv.col_as_slice_mut(0), b.as_mut(), rp.as_mut());
    if let Ok(k) = res {
        p.ints[4] = k as i32;
    }
    Status::from_result(&res)
}

fn mb02ud_fortran(p: &mut Problem) -> Status {
    let fact = if p.ints[0] == 1 { b'F' } else { b'N' };
    let (side, trans) = (pick(&SIDE2, p.ints[1]).1, pick(&TRANS, p.ints[2]).1);
    let jobp = if p.ints[3] == 1 { b'P' } else { b'N' };
    let (mut alpha, mut rcond, mut rank, mut info) = (p.scalars[0], p.scalars[1], p.ints[4], 0);
    let [r, q, sv, b, rp] = mats_of(p) else { unreachable!() };
    let (mm, nn, l) = (b.nrows(), b.ncols(), r.nrows());
    let (mut m, mut n, mut ldr, mut ldq, mut ldb) = (dim(mm), dim(nn), ld(r), ld(q), ldn(b, mm));
    let mut ldrp = if rp.nrows() == 0 { 1 } else { ld(rp) };
    let mut rpv = vec![0.0; 1];
    let rpp = if rp.nrows() == 0 { rpv.as_mut_ptr() } else { rp.as_ptr_mut() };
    let mut svv = vec![0.0; l + 1];
    svv[..l].copy_from_slice(&sv.col_as_slice(0)[..l]);
    let mut ldwork = dim((5 * l + 2 * l * l).max(mm * nn).max(1) + 64);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::mb02ud_(
            &fact, &side, &trans, &jobp, &mut m, &mut n, &mut alpha, &mut rcond, &mut rank, r.as_ptr_mut(), &mut ldr, q.as_ptr_mut(), &mut ldq, svv.as_mut_ptr(), b.as_ptr_mut(), &mut ldb,
            rpp, &mut ldrp, dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1, 1,
        )
    };
    *sv = col(&svv[..l]);
    p.ints[4] = rank;
    Status::from_info(info)
}

/// X is defined only when rank > 0.
/// The Rust MB03UD uses faer's SVD, so each singular pair (column k of Q,
/// row k of P') is fixed only up to a common sign: make the largest entry of
/// Q(:,k) positive. Pairs beyond the rank span a null space with no unique
/// basis and are dropped; X and pinv(R) are unique and compared as they are.
fn mb02ud_clean(p: &mut Problem) {
    let rank = p.ints[4] as usize;
    let l = p.mats[1].ncols();
    for k in 0..l {
        let q = &p.mats[1];
        let imax = (0..l).max_by(|&a, &b| q[(a, k)].abs().total_cmp(&q[(b, k)].abs())).unwrap();
        let s = if k >= rank { 0.0 } else if q[(imax, k)] < 0.0 { -1.0 } else { 1.0 };
        for i in 0..l {
            p.mats[1][(i, k)] *= s;
            p.mats[0][(k, i)] *= s;
        }
    }
    if p.ints[4] == 0 {
        p.mats[3].fill(0.0);
    }
}

/// RCOND = 2 > 1 with FACT = 'N': Rust "RCOND", Fortran INFO = -8.
fn mb02ud_bad_rcond() -> Problem {
    Problem { mats: vec![ones(3, 3), ones(3, 3), ones(3, 1), ones(3, 2), Mat::zeros(0, 0)], scalars: vec![1.0, 2.0], ints: vec![0, 0, 0, 0, 0] }
}

// ---- MB02WD: conjugate gradients, matrix form. mats = [A, B, X]; scalars = [tol, residual];
//      ints = [uplo, itmax, iterations, iwarn] ----

fn mb02wd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let g = random_mat(rng, n, n);
    // Well conditioned SPD: G G' / n + I.
    let a = Mat::from_fn(n, n, |i, j| (0..n).map(|t| g[(i, t)] * g[(j, t)]).sum::<f64>() / n.max(1) as f64 + if i == j { 1.0 } else { 0.0 });
    let itmax = [0, 3, 2 * n as i32 + 5][rng.random_range(0..3)];
    let tol = if rng.random_bool(0.5) { 0.0 } else { 1e-6 };
    Problem { mats: vec![a, random_mat(rng, n, 1), random_mat(rng, n, 1)], scalars: vec![tol, 0.0], ints: vec![rng.random_range(0..2), itmax, 0, 0] }
}

fn mb02wd_rust(p: &mut Problem) -> Status {
    let (uplo, itmax, tol) = (pick(&UPLO, p.ints[0]).0, p.ints[1] as usize, p.scalars[0]);
    let [a, b, x] = mats_of(p) else { unreachable!() };
    let r = mb02::mb02wd(mb02::Mb02wdForm::Matrix(uplo, a.as_ref()), itmax, b.col_as_slice(0), x.col_as_slice_mut(0), tol);
    if let Ok(o) = &r {
        p.scalars[1] = o.residual.unwrap_or(0.0);
        p.ints[2] = o.iterations as i32;
        p.ints[3] = o.iwarn;
    }
    Status::from_result(&r)
}

fn mb02wd_fortran(p: &mut Problem) -> Status {
    let form = pick(&UPLO, p.ints[0]).1;
    let (mut itmax, mut tol) = (p.ints[1], p.scalars[0]);
    let (mut iwarn, mut info) = (0, 0);
    let [a, b, x] = mats_of(p) else { unreachable!() };
    let nn = x.nrows();
    let (mut n, mut lda, mut incb, mut incx, mut lipar, mut ldpar) = (dim(nn), ld(a), 1, 1, 0, 0);
    let mut ldwork = dim((3 * nn).max(2));
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut ip, mut dp) = ([0i32], [0.0]);
    unsafe {
        ffi::mb02wd_(
            &form, std::ptr::null(), &mut n, ip.as_mut_ptr(), &mut lipar, dp.as_mut_ptr(), &mut ldpar, &mut itmax, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut incb, x.as_ptr_mut(), &mut incx,
            &mut tol, dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1,
        )
    };
    if info == 0 {
        // DWORK(2) is not set when ITMAX = 0 (IWARN = 2).
        p.scalars[1] = if iwarn == 2 { 0.0 } else { dwork[1] };
        p.ints[2] = dwork[0] as i32;
        p.ints[3] = iwarn;
    }
    Status::from_info(info)
}

/// A must be 9 x 9 but has 8 rows: Rust "A", Fortran LDA < N (INFO = -10).
fn mb02wd_bad_a() -> Problem {
    Problem { mats: vec![ones(SHORT, BAD_N), ones(BAD_N, 1), ones(BAD_N, 1)], scalars: vec![0.0, 0.0], ints: vec![0, 5, 0, 0] }
}

// ---- MB02XD: A'A X = B by Cholesky, standard form. mats = [A, B, ATA]; ints = [stor, uplo] ----

fn mb02xd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = n + 2;
    let nrhs = rng.random_range(0..4);
    let stor = rng.random_range(0..2);
    let ata = if stor == 0 { Mat::zeros(n, n) } else { Mat::zeros(n * (n + 1) / 2, 1) };
    Problem { mats: vec![random_mat(rng, m, n), random_mat(rng, n, nrhs), ata], ints: vec![stor, rng.random_range(0..2)], ..Default::default() }
}

fn mb02xd_rust(p: &mut Problem) -> Status {
    let stor = if p.ints[0] == 0 { mb02::Stor::Full } else { mb02::Stor::Packed };
    let uplo = pick(&UPLO, p.ints[1]).0;
    let [a, b, ata] = mats_of(p) else { unreachable!() };
    let r = mb02::mb02xd(mb02::Form::Standard(a.as_ref()), stor, uplo, b.as_mut());
    match &r {
        Ok(mb02::Ata::Full(f)) => ata.copy_from(f),
        Ok(mb02::Ata::Packed(v)) => *ata = col(v),
        Err(_) => {}
    }
    Status::from_result(&r)
}

fn mb02xd_fortran(p: &mut Problem) -> Status {
    let (stor, uplo) = (if p.ints[0] == 0 { b'F' } else { b'P' }, pick(&UPLO, p.ints[1]).1);
    let [a, b, ata] = mats_of(p) else { unreachable!() };
    let (mm, nn, nrhs) = (a.nrows(), a.ncols(), b.ncols());
    let (mut m, mut n, mut nr, mut lda, mut ldb, mut info) = (dim(mm), dim(nn), dim(nrhs), ldn(a, mm), ldn(b, nn), 0);
    let mut ldata = if stor == b'F' { ld(ata) } else { 1 };
    let (mut ip, mut dp, mut lipar, mut ldpar) = ([0i32], [0.0], 0, 0);
    let mut ldwork = dim(nn * nn + 1);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut packed = vec![0.0; ata.nrows() + 1];
    let atap = if stor == b'F' { ata.as_ptr_mut() } else { packed.as_mut_ptr() };
    unsafe {
        ffi::mb02xd_(
            &b'S', &stor, &uplo, std::ptr::null(), &mut m, &mut n, &mut nr, ip.as_mut_ptr(), &mut lipar, dp.as_mut_ptr(), &mut ldpar, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, atap,
            &mut ldata, dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1,
        )
    };
    if stor == b'P' {
        *ata = col(&packed[..ata.nrows()]);
    }
    Status::from_info(info)
}

/// A full ATA holds the factor only in its `uplo` triangle.
fn mb02xd_clean(p: &mut Problem) {
    if p.ints[0] == 0 {
        let upper = p.ints[1] == 0;
        keep_triangle(&mut p.mats[2], upper);
    }
}

/// B must have N = 9 rows but has 8: Rust "A" (A has 9 columns), Fortran LDB < N (INFO = -15).
fn mb02xd_bad_b() -> Problem {
    Problem { mats: vec![ones(11, BAD_N), ones(SHORT, 1), Mat::zeros(BAD_N, BAD_N)], ints: vec![0, 0], ..Default::default() }
}

// ---- MB02YD: LS solve of A x = b, D x = 0 from pivoted QR. mats = [R, DIAG, QTB, X, SDIAG, Z];
//      scalars = [tol]; ints = [cond, rank, ipvt...] ----

fn yd_cond(p: &Problem) -> (mb02::RankCond, u8) {
    match p.ints[0] {
        0 => (mb02::RankCond::Estimate, b'E'),
        1 => (mb02::RankCond::ZeroDiagonal, b'N'),
        _ => (mb02::RankCond::Use(p.ints[1] as usize), b'U'),
    }
}

fn mb02yd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let r = random_mat(rng, n, n);
    let diag = Mat::from_fn(n, 1, |_, _| if rng.random_bool(0.3) { 0.0 } else { rng.random_range(0.0..2.0) });
    let mut perm: Vec<i32> = (0..n as i32).collect();
    for i in (1..n).rev() {
        perm.swap(i, rng.random_range(0..=i));
    }
    let mut ints = vec![rng.random_range(0..3), rng.random_range(0..=n as i32)];
    ints.extend(perm);
    let tol = if rng.random_bool(0.5) { 0.0 } else { 1e-8 };
    let z = || Mat::zeros(n, 1);
    Problem { mats: vec![r, diag, random_mat(rng, n, 1), z(), z(), z()], scalars: vec![tol], ints }
}

fn mb02yd_rust(p: &mut Problem) -> Status {
    let (cond, ipvt, tol) = (yd_cond(p).0, piv_of(p, 2), p.scalars[0]);
    let [r, diag, qtb, x, sdiag, z] = mats_of(p) else { unreachable!() };
    let res = mb02::mb02yd(cond, r.as_mut(), &ipvt, diag.col_as_slice(0), qtb.col_as_slice(0), tol);
    if let Ok(o) = &res {
        *x = col(&o.x);
        *sdiag = col(&o.sdiag);
        *z = col(&o.z);
        p.ints[1] = o.rank as i32;
    }
    Status::from_result(&res)
}

fn mb02yd_fortran(p: &mut Problem) -> Status {
    let (cond, mut ipvt, mut tol) = (yd_cond(p).1, fpiv_of(p, 2), p.scalars[0]);
    let (mut rank, mut info) = (p.ints[1], 0);
    let [r, diag, qtb, x, sdiag, z] = mats_of(p) else { unreachable!() };
    let nn = r.ncols();
    let (mut n, mut ldr) = (dim(nn), ld(r));
    let mut xv = vec![0.0; nn + 1];
    let mut ldwork = dim(4 * nn + 1);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::mb02yd_(
            &cond, &mut n, r.as_ptr_mut(), &mut ldr, ipvt.as_mut_ptr(), diag.as_ptr_mut(), qtb.as_ptr_mut(), &mut rank, xv.as_mut_ptr(), &mut tol, dwork.as_mut_ptr(), &mut ldwork, &mut info, 1,
        )
    };
    *x = col(&xv[..nn]);
    *sdiag = col(&dwork[..nn]);
    *z = col(&dwork[nn..2 * nn]);
    p.ints[1] = rank;
    Status::from_info(info)
}

/// COND = 'U' with RANK = 10 > N = 9: Rust "RANK", Fortran INFO = -8.
fn mb02yd_bad_rank() -> Problem {
    let mut ints = vec![2, 10];
    ints.extend(0..BAD_N as i32);
    let z = || Mat::zeros(BAD_N, 1);
    Problem { mats: vec![ones(BAD_N, BAD_N), z(), z(), z(), z(), z()], scalars: vec![0.0], ints }
}
