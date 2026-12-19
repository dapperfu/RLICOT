//! Comparison cases for group g12: mb04oy mb04py mb04tt mb04tu mb04tv mb04tw mb04ty mb04ud mb04vx mb04xy mb04yw mb04zd mb05nd mb05od mb05oy.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use rlicot::m::{mb04, mb05};

/// Sizes for the O(n^3) routines (matrix exponential, square-reduced form).
const CUBIC_SIZES: &[usize] = &[4, 16, 64, 128];

/// Purpose: Every g12 case.
/// Reference: Req: SRS-VERIF-001, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
/// Reference: Req: SRS-VERIF-002, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
pub const CASES: &[Case] = &[
    Case { name: "mb04oy", make: mb04oy_make, rust: mb04oy_rust, fortran: mb04oy_fortran, ..Case::DEFAULT },
    Case { name: "mb04py", make: mb04py_make, rust: mb04py_rust, fortran: mb04py_fortran, ..Case::DEFAULT },
    Case { name: "mb04tu", make: mb04tu_make, rust: mb04tu_rust, fortran: mb04tu_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "mb04xy", illegal: &[mb04xy_bad_u as fn() -> Problem], make: mb04xy_make, rust: mb04xy_rust, fortran: mb04xy_fortran, ..Case::DEFAULT },
    Case { name: "mb04yw", make: mb04yw_make, rust: mb04yw_rust, fortran: mb04yw_fortran, tol_k: 16.0, ..Case::DEFAULT },
    Case { name: "mb04zd", sizes: CUBIC_SIZES, illegal: &[mb04zd_bad_qg as fn() -> Problem], make: mb04zd_make, rust: mb04zd_rust, fortran: mb04zd_fortran, tol_k: 32.0, ..Case::DEFAULT },
    Case { name: "mb05nd", sizes: CUBIC_SIZES, make: mb05nd_make, rust: mb05nd_rust, fortran: mb05nd_fortran, tol_k: 32.0, ..Case::DEFAULT },
    Case { name: "mb05od", sizes: CUBIC_SIZES, illegal: &[mb05od_bad_ndiag as fn() -> Problem], make: mb05od_make, rust: mb05od_rust, fortran: mb05od_fortran, tol_k: 32.0, ..Case::DEFAULT },
    Case { name: "mb05oy", illegal: &[mb05oy_bad_low as fn() -> Problem], make: mb05oy_make, rust: mb05oy_rust, fortran: mb05oy_fortran, ..Case::DEFAULT },
];

fn flag(b: bool) -> i32 {
    i32::from(b)
}

// ---- MB04OY: [a; B] := H [a; B]. mats = [v (m x 1), a (1 x n), B (m x n)]; scalars = [tau] ----

fn mb04oy_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = n / 2 + rng.random_range(0..3);
    let tau = if rng.random_bool(0.1) { 0.0 } else { rng.random_range(0.0..2.0) };
    Problem { mats: vec![random_mat(rng, m, 1), random_mat(rng, 1, n), random_mat(rng, m, n)], scalars: vec![tau], ..Default::default() }
}

fn mb04oy_rust(p: &mut Problem) -> Status {
    let tau = p.scalars[0];
    let [v, a, b] = mats_of(p) else { unreachable!() };
    Status::from_result(&mb04::mb04oy(v.col(0), tau, a.row_mut(0), b.as_mut()))
}

fn mb04oy_fortran(p: &mut Problem) -> Status {
    let mut tau = p.scalars[0];
    let [v, a, b] = mats_of(p) else { unreachable!() };
    let (mut m, mut n, mut lda, mut ldb) = (dim(b.nrows()), dim(b.ncols()), ld(a), ld(b));
    let mut dwork = vec![0.0; b.ncols().max(1)];
    unsafe { ffi::mb04oy_(&mut m, &mut n, v.as_ptr_mut(), &mut tau, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, dwork.as_mut_ptr()) };
    Status::Ok
}

// ---- MB04PY: C := H C or C H. mats = [C (m x n), v (order-1 x 1)]; scalars = [tau]; ints = [side] ----

fn mb04py_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ints = modes(rng, &[2]);
    // Mix tiny orders (the Fortran in-line code paths for order <= 10) with the general one.
    let m = if rng.random_bool(0.5) { rng.random_range(1..12) } else { n + 1 };
    let order = if ints[0] == 0 { m } else { n };
    let tau = if rng.random_bool(0.1) { 0.0 } else { rng.random_range(0.0..2.0) };
    Problem { mats: vec![random_mat(rng, m, n), random_mat(rng, order - 1, 1)], scalars: vec![tau], ints }
}

fn mb04py_rust(p: &mut Problem) -> Status {
    let (side, tau) = (pick(&SIDE2, p.ints[0]).0, p.scalars[0]);
    let [c, v] = mats_of(p) else { unreachable!() };
    let v: Vec<f64> = (0..v.nrows()).map(|i| v[(i, 0)]).collect();
    Status::from_result(&mb04::mb04py(side, &v, tau, c.as_mut()))
}

fn mb04py_fortran(p: &mut Problem) -> Status {
    let (side, mut tau) = (pick(&SIDE2, p.ints[0]).1, p.scalars[0]);
    let [c, v] = mats_of(p) else { unreachable!() };
    let (mut m, mut n, mut ldc) = (dim(c.nrows()), dim(c.ncols()), ld(c));
    let mut vv: Vec<f64> = (0..v.nrows()).map(|i| v[(i, 0)]).chain([0.0]).collect();
    let mut dwork = vec![0.0; c.nrows().max(c.ncols()).max(1)];
    unsafe { ffi::mb04py_(&side, &mut m, &mut n, vv.as_mut_ptr(), &mut tau, c.as_ptr_mut(), &mut ldc, dwork.as_mut_ptr(), 1) };
    Status::Ok
}

// ---- MB04TU: rotate and swap. mats = [x, y] (n x 1); scalars = [c, s]; ints = [x reversed, y reversed] ----

fn mb04tu_make(n: usize, rng: &mut SmallRng) -> Problem {
    let t: f64 = rng.random_range(0.0..std::f64::consts::TAU);
    Problem { mats: vec![random_mat(rng, n, 1), random_mat(rng, n, 1)], scalars: vec![t.cos(), t.sin()], ints: modes(rng, &[2, 2]) }
}

fn mb04tu_rust(p: &mut Problem) -> Status {
    let (c, s, rx, ry) = (p.scalars[0], p.scalars[1], p.ints[0] == 1, p.ints[1] == 1);
    let [x, y] = mats_of(p) else { unreachable!() };
    let (x, y) = (x.col_mut(0), y.col_mut(0));
    // A negative Fortran increment walks the vector backwards: the Rust side sees the reversed view.
    let x = if rx { x.reverse_rows_mut() } else { x };
    let y = if ry { y.reverse_rows_mut() } else { y };
    mb04::mb04tu(x, y, c, s);
    Status::Ok
}

fn mb04tu_fortran(p: &mut Problem) -> Status {
    let (mut c, mut s) = (p.scalars[0], p.scalars[1]);
    let (mut incx, mut incy) = (1 - 2 * p.ints[0], 1 - 2 * p.ints[1]);
    let [x, y] = mats_of(p) else { unreachable!() };
    let mut n = dim(x.nrows());
    unsafe { ffi::mb04tu_(&mut n, x.as_ptr_mut(), &mut incx, y.as_ptr_mut(), &mut incy, &mut c, &mut s) };
    Status::Ok
}

// ---- MB04XY: apply DGEBRD reflectors to selected columns of U and V.
// mats = [X (m x n), taup, tauq (p x 1), U (m x m), V (n x n)]; ints = [jobu, jobv, inul...] ----

const JOB_UV: [(mb04::JobUv, u8); 3] = [(mb04::JobUv::None, b'N'), (mb04::JobUv::All, b'A'), (mb04::JobUv::Some, b'S')];

fn mb04xy_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = if rng.random_bool(0.5) { n + rng.random_range(0..3) } else { n.saturating_sub(rng.random_range(0..3)).max(1) };
    let p = m.min(n);
    let mut ints = modes(rng, &[3, 3]);
    ints.extend((0..m.max(n)).map(|_| flag(rng.random_bool(0.7))));
    // Reflector data need not come from DGEBRD: the routine only applies the stored reflectors.
    let tau = |rng: &mut SmallRng| Mat::from_fn(p, 1, |_, _| if rng.random_bool(0.1) { 0.0 } else { rng.random_range(0.0..2.0) });
    let (taup, tauq) = (tau(rng), tau(rng));
    Problem { mats: vec![random_mat(rng, m, n), taup, tauq, random_mat(rng, m, m), random_mat(rng, n, n)], ints, ..Default::default() }
}

fn mb04xy_rust(p: &mut Problem) -> Status {
    let (jobu, jobv) = (pick(&JOB_UV, p.ints[0]).0, pick(&JOB_UV, p.ints[1]).0);
    let inul: Vec<bool> = p.ints[2..].iter().map(|&b| b != 0).collect();
    let [x, taup, tauq, u, v] = mats_of(p) else { unreachable!() };
    let taup: Vec<f64> = (0..taup.nrows()).map(|i| taup[(i, 0)]).collect();
    let tauq: Vec<f64> = (0..tauq.nrows()).map(|i| tauq[(i, 0)]).collect();
    Status::from_result(&mb04::mb04xy(jobu, jobv, x.as_ref(), &taup, &tauq, u.as_mut(), v.as_mut(), &inul))
}

fn mb04xy_fortran(p: &mut Problem) -> Status {
    let (jobu, jobv) = (pick(&JOB_UV, p.ints[0]).1, pick(&JOB_UV, p.ints[1]).1);
    let mut inul = p.ints[2..].to_vec();
    let [x, taup, tauq, u, v] = mats_of(p) else { unreachable!() };
    let (mut m, mut n, mut ldx, mut ldu, mut ldv, mut info) = (dim(x.nrows()), dim(x.ncols()), ld(x), ld(u), ld(v), 0);
    unsafe {
        ffi::mb04xy_(&jobu, &jobv, &mut m, &mut n, x.as_ptr_mut(), &mut ldx, taup.as_ptr_mut(), tauq.as_ptr_mut(), u.as_ptr_mut(), &mut ldu,
            v.as_ptr_mut(), &mut ldv, inul.as_mut_ptr(), &mut info, 1, 1);
    }
    Status::from_info(info)
}

// ---- MB04YW: one QR/QL sweep on a bidiagonal block.
// mats = [d (p x 1), e (p-1 x 1), U (m x p), V (n x p)]; scalars = [shift]; ints = [qrit, updatu, updatv, l, k] (0-based) ----

fn mb04yw_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = n + rng.random_range(0..3);
    let p = m.min(n);
    let l = rng.random_range(0..p - 1);
    let k = rng.random_range(l + 1..p);
    let mut ints = modes(rng, &[2, 2, 2]);
    ints.extend([l as i32, k as i32]);
    let shift = if rng.random_bool(0.3) { 0.0 } else { rng.random_range(0.0..0.5) };
    let d = Mat::from_fn(p, 1, |_, _| rng.random_range(1.0..2.0) * if rng.random_bool(0.5) { 1.0 } else { -1.0 });
    let mats = vec![d, random_mat(rng, p - 1, 1), random_mat(rng, m, p), random_mat(rng, n, p)];
    Problem { mats, scalars: vec![shift], ints }
}

fn mb04yw_rust(p: &mut Problem) -> Status {
    let [qrit, upu, upv, l, k] = p.ints[..] else { unreachable!() };
    let shift = p.scalars[0];
    let [d, e, u, v] = mats_of(p) else { unreachable!() };
    let (m, n) = (u.nrows(), v.nrows());
    let mut dv: Vec<f64> = (0..d.nrows()).map(|i| d[(i, 0)]).collect();
    let mut ev: Vec<f64> = (0..e.nrows()).map(|i| e[(i, 0)]).collect();
    let r = mb04::mb04yw(qrit != 0, upu != 0, upv != 0, m, n, l as usize, k as usize, shift, &mut dv, &mut ev, u.as_mut(), v.as_mut());
    for (i, x) in dv.iter().enumerate() {
        d[(i, 0)] = *x;
    }
    for (i, x) in ev.iter().enumerate() {
        e[(i, 0)] = *x;
    }
    Status::from_result(&r)
}

fn mb04yw_fortran(p: &mut Problem) -> Status {
    let [qrit, upu, upv, l, k] = p.ints[..] else { unreachable!() };
    let (mut qrit, mut upu, mut upv, mut l, mut k) = (qrit, upu, upv, l + 1, k + 1);
    let mut shift = p.scalars[0];
    let [d, e, u, v] = mats_of(p) else { unreachable!() };
    let (mut m, mut n, mut ldu, mut ldv) = (dim(u.nrows()), dim(v.nrows()), ld(u), ld(v));
    let mut dwork = vec![0.0; 4 * d.nrows().max(1)];
    unsafe {
        ffi::mb04yw_(&mut qrit, &mut upu, &mut upv, &mut m, &mut n, &mut l, &mut k, &mut shift, d.as_ptr_mut(), e.as_ptr_mut(),
            u.as_ptr_mut(), &mut ldu, v.as_ptr_mut(), &mut ldv, dwork.as_mut_ptr());
    }
    Status::Ok
}

// ---- MB04ZD: square-reduced Hamiltonian. mats = [A (n x n), QG (n x n+1), U (n x 2n)]; ints = [compu] ----
// QG's lower triangle of Q (columns 0..n) and upper triangle of G (columns 1..=n) together cover every entry.

const COMPU: [(mb04::Compu, u8); 3] = [(mb04::Compu::None, b'N'), (mb04::Compu::Form, b'F'), (mb04::Compu::Accumulate, b'A')];

fn mb04zd_make(n: usize, rng: &mut SmallRng) -> Problem {
    Problem { mats: vec![random_mat(rng, n, n), random_mat(rng, n, n + 1), random_mat(rng, n, 2 * n)], ints: modes(rng, &[3]), ..Default::default() }
}

fn mb04zd_rust(p: &mut Problem) -> Status {
    let compu = pick(&COMPU, p.ints[0]).0;
    let [a, qg, u] = mats_of(p) else { unreachable!() };
    Status::from_result(&mb04::mb04zd(compu, a.as_mut(), qg.as_mut(), u.as_mut()))
}

fn mb04zd_fortran(p: &mut Problem) -> Status {
    let compu = pick(&COMPU, p.ints[0]).1;
    let [a, qg, u] = mats_of(p) else { unreachable!() };
    let (mut n, mut lda, mut ldqg, mut ldu, mut info) = (dim(a.ncols()), ld(a), ld(qg), ld(u), 0);
    let mut dwork = vec![0.0; 2 * a.ncols().max(1)];
    unsafe {
        ffi::mb04zd_(&compu, &mut n, a.as_ptr_mut(), &mut lda, qg.as_ptr_mut(), &mut ldqg, u.as_ptr_mut(), &mut ldu, dwork.as_mut_ptr(), &mut info, 1);
    }
    Status::from_info(info)
}

// ---- MB05ND: exp(A delta) and its integral. mats = [A, EX, EXINT]; scalars = [delta, tol] ----

fn mb05nd_make(n: usize, rng: &mut SmallRng) -> Problem {
    // ||A||_F about 1, so delta * ||A|| stays well inside the scaling range.
    let a = random_mat(rng, n, n) * faer::Scale(1.0 / (n as f64).sqrt());
    let delta = if rng.random_bool(0.1) { 0.0 } else { rng.random_range(0.1..3.0) };
    Problem { mats: vec![a, Mat::zeros(n, n), Mat::zeros(n, n)], scalars: vec![delta, f64::EPSILON.sqrt()], ..Default::default() }
}

fn mb05nd_rust(p: &mut Problem) -> Status {
    let (delta, tol) = (p.scalars[0], p.scalars[1]);
    let r = mb05::mb05nd(delta, p.mats[0].as_ref(), tol);
    if let Ok((ex, exint)) = &r {
        p.mats[1] = ex.clone();
        p.mats[2] = exint.clone();
    }
    Status::from_result(&r)
}

fn mb05nd_fortran(p: &mut Problem) -> Status {
    let (mut delta, mut tol) = (p.scalars[0], p.scalars[1]);
    let [a, ex, exint] = mats_of(p) else { unreachable!() };
    let nn = a.nrows();
    let (mut n, mut lda, mut ldex, mut ldexin, mut info) = (dim(nn), ld(a), ld(ex), ld(exint), 0);
    let mut iwork = vec![0; nn.max(1)];
    let mut ldwork = dim((2 * nn * nn).max(1));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::mb05nd_(&mut n, &mut delta, a.as_ptr_mut(), &mut lda, ex.as_ptr_mut(), &mut ldex, exint.as_ptr_mut(), &mut ldexin, &mut tol,
            iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info);
    }
    if info != 0 {
        // Outputs are undefined on error; the Rust side returns none.
        *ex = Mat::zeros(nn, nn);
        *exint = Mat::zeros(nn, nn);
    }
    Status::from_info(info)
}

// ---- MB05OD: exp(A delta) by Pade with scaling and squaring. mats = [A]; scalars = [delta];
// ints = [balanc, ndiag, mdig, idig, iwarn] (last three outputs) ----

const BALANC: [(mb05::Mb05odBalance, u8); 2] = [(mb05::Mb05odBalance::None, b'N'), (mb05::Mb05odBalance::Scale, b'S')];

fn mb05od_make(n: usize, rng: &mut SmallRng) -> Problem {
    let a = random_mat(rng, n, n) * faer::Scale(1.0 / (n as f64).sqrt());
    let delta = rng.random_range(0.1..3.0);
    let ints = vec![rng.random_range(0..2), rng.random_range(1..10), 0, 0, 0];
    Problem { mats: vec![a], scalars: vec![delta], ints }
}

fn mb05od_rust(p: &mut Problem) -> Status {
    let (balanc, ndiag, delta) = (pick(&BALANC, p.ints[0]).0, p.ints[1] as usize, p.scalars[0]);
    let r = mb05::mb05od(balanc, ndiag, delta, p.mats[0].as_mut());
    match &r {
        Ok(o) => p.ints[2..].copy_from_slice(&[o.mdig, o.idig, o.iwarn]),
        Err(_) => p.mats[0].fill(0.0),
    }
    Status::from_result(&r)
}

fn mb05od_fortran(p: &mut Problem) -> Status {
    let (balanc, mut ndiag, mut delta) = (pick(&BALANC, p.ints[0]).1, p.ints[1], p.scalars[0]);
    let a = &mut p.mats[0];
    let nn = a.nrows();
    let (mut n, mut lda, mut info, mut mdig, mut idig, mut iwarn) = (dim(nn), ld(a), 0, 0, 0, 0);
    let mut iwork = vec![0; nn.max(1)];
    let mut ldwork = dim(nn * (2 * nn + ndiag.max(1) as usize + 1) + ndiag.max(1) as usize);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::mb05od_(&balanc, &mut n, &mut ndiag, &mut delta, a.as_ptr_mut(), &mut lda, &mut mdig, &mut idig, iwork.as_mut_ptr(),
            dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1);
    }
    if info == 0 {
        p.ints[2..].copy_from_slice(&[mdig, idig, iwarn]);
    } else if info > 0 {
        a.fill(0.0);
    }
    Status::from_info(info)
}

// ---- MB05OY: undo DGEBAL. mats = [A, scale (n x 1, 0-based permutation entries)]; ints = [job, low, igh] (0-based) ----

const BAL_JOB: [(mb05::BalanceJob, u8); 4] =
    [(mb05::BalanceJob::None, b'N'), (mb05::BalanceJob::Permute, b'P'), (mb05::BalanceJob::Scale, b'S'), (mb05::BalanceJob::Both, b'B')];

fn mb05oy_make(n: usize, rng: &mut SmallRng) -> Problem {
    let low = rng.random_range(0..n);
    let igh = rng.random_range(low..n);
    let scale = Mat::from_fn(n, 1, |i, _| {
        if i < low || i > igh { rng.random_range(0..n) as f64 } else { 2f64.powi(rng.random_range(-4..5)) * rng.random_range(0.5..1.0) }
    });
    Problem { mats: vec![random_mat(rng, n, n), scale], ints: vec![rng.random_range(0..4), low as i32, igh as i32], ..Default::default() }
}

fn mb05oy_rust(p: &mut Problem) -> Status {
    let (job, low, igh) = (pick(&BAL_JOB, p.ints[0]).0, p.ints[1] as usize, p.ints[2] as usize);
    let [a, s] = mats_of(p) else { unreachable!() };
    let scale: Vec<f64> = (0..s.nrows()).map(|i| s[(i, 0)]).collect();
    Status::from_result(&mb05::mb05oy(job, low, igh, a.as_mut(), &scale))
}

fn mb05oy_fortran(p: &mut Problem) -> Status {
    let (job, low, igh) = (pick(&BAL_JOB, p.ints[0]).1, p.ints[1], p.ints[2]);
    let [a, s] = mats_of(p) else { unreachable!() };
    let lo = low as usize;
    let hi = igh as usize;
    // Fortran permutation entries are 1-based.
    let mut scale: Vec<f64> = (0..s.nrows()).map(|i| if i < lo || i > hi { s[(i, 0)] + 1.0 } else { s[(i, 0)] }).collect();
    let (mut n, mut low, mut igh, mut lda, mut info) = (dim(a.nrows()), low + 1, igh + 1, ld(a), 0);
    unsafe { ffi::mb05oy_(&job, &mut n, &mut low, &mut igh, a.as_ptr_mut(), &mut lda, scale.as_mut_ptr(), &mut info, 1) };
    Status::from_info(info)
}

// ---- Illegal-argument inputs ----

/// JOBU = 'A' needs U with m = 9 rows, it has 8: Rust "U", Fortran LDU < M (INFO = -10).
fn mb04xy_bad_u() -> Problem {
    Problem {
        mats: vec![ones(BAD_N, 5), ones(5, 1), ones(5, 1), ones(SHORT, BAD_N), ones(5, 5)],
        ints: [vec![1, 0], vec![1; BAD_N]].concat(),
        ..Default::default()
    }
}

/// QG must be 9 x 10 but has 8 rows: Rust "QG", Fortran LDQG < N (INFO = -6).
fn mb04zd_bad_qg() -> Problem {
    Problem { mats: vec![ones(BAD_N, BAD_N), ones(SHORT, BAD_N + 1), ones(BAD_N, 2 * BAD_N)], ints: vec![0], ..Default::default() }
}

/// NDIAG = 0: Rust "NDIAG", Fortran INFO = -3.
fn mb05od_bad_ndiag() -> Problem {
    Problem { mats: vec![ones(BAD_N, BAD_N)], scalars: vec![1.0], ints: vec![0, 0, 0, 0, 0] }
}

/// LOW = n (0-based) is out of range: Rust "LOW", Fortran LOW > N (INFO = -3).
fn mb05oy_bad_low() -> Problem {
    Problem { mats: vec![ones(BAD_N, BAD_N), ones(BAD_N, 1)], ints: vec![3, BAD_N as i32, BAD_N as i32], ..Default::default() }
}
