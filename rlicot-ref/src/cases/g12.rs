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
    Case { name: "mb04tt", make: mb04tt_make, rust: mb04tt_rust, fortran: mb04tt_fortran, tol_k: 16.0, ..Case::DEFAULT },
    Case { name: "mb04tu", make: mb04tu_make, rust: mb04tu_rust, fortran: mb04tu_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "mb04tv", make: mb04tv_make, rust: mb04tv_rust, fortran: mb04tv_fortran, tol_k: 16.0, ..Case::DEFAULT },
    Case { name: "mb04tw", make: mb04tw_make, rust: mb04tw_rust, fortran: mb04tw_fortran, tol_k: 16.0, ..Case::DEFAULT },
    Case { name: "mb04ty", make: mb04ty_make, rust: mb04ty_rust, fortran: mb04ty_fortran, tol_k: 16.0, ..Case::DEFAULT },
    Case { name: "mb04ud", sizes: CUBIC_SIZES, illegal: &[mb04ud_bad_q as fn() -> Problem], make: mb04ud_make, rust: mb04ud_rust, fortran: mb04ud_fortran, tol_k: 32.0, ..Case::DEFAULT },
    Case { name: "mb04vx", make: mb04vx_make, rust: mb04vx_rust, fortran: mb04vx_fortran, tol_k: 16.0, ..Case::DEFAULT },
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
    // The Fortran has no quick return for an empty C and dereferences it, so n >= 1.
    let n = n.max(1);
    let ints = modes(rng, &[2]);
    // Mix tiny orders (the Fortran in-line code paths for order <= 10) with the general one.
    let m = if rng.random_bool(0.5) { rng.random_range(1..12) } else { n + 1 };
    let order = if ints[0] == 0 { m } else { n };
    let tau = if rng.random_bool(0.1) { 0.0 } else { rng.random_range(0.0..2.0) };
    Problem { mats: vec![random_mat(rng, m, n), random_mat(rng, order.saturating_sub(1), 1)], scalars: vec![tau], ints }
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
    // MB04YD calls MB04YW only for blocks of order >= 3 (2 x 2 blocks go to DLASV2); the nonzero-shift
    // sweep reads E(L+1) (1-based), past the block when K = L + 1.
    let n = n.max(3);
    let m = n + rng.random_range(0..3);
    let p = m.min(n);
    let l = rng.random_range(0..p - 2);
    let k = rng.random_range(l + 2..p);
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
    let n = n.max(1); // LOW and IGH need n >= 1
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

// ---- Staircase pencil steps (MB04UD, MB04TT, MB04TV, MB04TW, MB04TY, MB04VX).
// Common layout: mats = [A, E, Q (m x m), Z (n x n)]; ints start with [updatq, updatz].
// Q and Z are random: the routines only accumulate rotations into them. ----

fn pencil(rng: &mut SmallRng, m: usize, n: usize) -> Vec<Mat<f64>> {
    // E of rank about half its size, so the echelon form has non-trivial stairs.
    let r = m.min(n) / 2 + 1;
    let e = &random_mat(rng, m, r) * &random_mat(rng, r, n);
    vec![random_mat(rng, m, n), e, random_mat(rng, m, m), random_mat(rng, n, n)]
}

fn opt(on: bool, x: &mut Mat<f64>) -> Option<faer::MatMut<'_, f64>> {
    if on { Some(x.as_mut()) } else { None }
}

const JOB_QZ: [(mb04::JobQz, u8); 3] = [(mb04::JobQz::None, b'N'), (mb04::JobQz::Init, b'I'), (mb04::JobQz::Update, b'U')];

// MB04UD: ints = [jobq, jobz, ranke, istair...] (outputs after the jobs); scalars = [tol].
fn mb04ud_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = (n + rng.random_range(0..3)).saturating_sub(1);
    let mut ints = modes(rng, &[3, 3]);
    ints.extend(std::iter::repeat_n(0, m + 1));
    // The default tolerance (tol = 0: eps * max|E|) is at the rounding level of a product of
    // random factors, so the rank decision would be a coin toss: use it only with a full-rank E.
    let tol = if rng.random_bool(0.5) { 0.0 } else { 1e-10 };
    let mut mats = pencil(rng, m, n);
    if tol == 0.0 {
        mats[1] = random_mat(rng, m, n);
    }
    Problem { mats, scalars: vec![tol], ints }
}

fn mb04ud_rust(p: &mut Problem) -> Status {
    let (jobq, jobz, tol) = (pick(&JOB_QZ, p.ints[0]).0, pick(&JOB_QZ, p.ints[1]).0, p.scalars[0]);
    let [a, e, q, z] = &mut p.mats[..] else { unreachable!() };
    let r = mb04::mb04ud(jobq, jobz, a.as_mut(), e.as_mut(), q.as_mut(), z.as_mut(), tol);
    if let Ok((ranke, istair)) = &r {
        p.ints[2] = *ranke as i32;
        for (d, s) in p.ints[3..].iter_mut().zip(istair) {
            *d = *s as i32;
        }
    }
    Status::from_result(&r)
}

fn mb04ud_fortran(p: &mut Problem) -> Status {
    let (jobq, jobz, mut tol) = (pick(&JOB_QZ, p.ints[0]).1, pick(&JOB_QZ, p.ints[1]).1, p.scalars[0]);
    let [a, e, q, z] = &mut p.mats[..] else { unreachable!() };
    let (mut m, mut n, mut lda, mut lde, mut ldq, mut ldz) = (dim(a.nrows()), dim(a.ncols()), ld(a), ld(e), ld(q), ld(z));
    let (mut ranke, mut info) = (0, 0);
    let mut istair = vec![0; a.nrows().max(1)];
    let mut dwork = vec![0.0; a.nrows().max(a.ncols()).max(1)];
    unsafe {
        ffi::mb04ud_(&jobq, &jobz, &mut m, &mut n, a.as_ptr_mut(), &mut lda, e.as_ptr_mut(), &mut lde, q.as_ptr_mut(), &mut ldq,
            z.as_ptr_mut(), &mut ldz, &mut ranke, istair.as_mut_ptr(), &mut tol, dwork.as_mut_ptr(), &mut info, 1, 1);
    }
    if info == 0 {
        p.ints[2] = ranke;
        let len = p.ints.len() - 3;
        p.ints[3..].copy_from_slice(&istair[..len]);
    }
    Status::from_info(info)
}

// MB04TT: ints = [updatq, updatz, nca, rank, istair...]; scalars = [tol]. The input is the column
// echelon form from (Rust) MB04UD, and Aj is the first n - rank(E) columns, as in MB04VD's first step.
fn mb04tt_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = (n + rng.random_range(0..3)).saturating_sub(1);
    let mut mats = pencil(rng, m, n);
    let (ranke, istair) = {
        let [a, e, q, z] = &mut mats[..] else { unreachable!() };
        mb04::mb04ud(mb04::JobQz::Init, mb04::JobQz::Init, a.as_mut(), e.as_mut(), q.as_mut(), z.as_mut(), 0.0).unwrap()
    };
    mats[2] = random_mat(rng, m, m);
    mats[3] = random_mat(rng, n, n);
    let mut ints = modes(rng, &[2, 2]);
    ints.extend([(n - ranke) as i32, 0]);
    ints.extend(istair.iter().map(|&s| s as i32));
    Problem { mats, scalars: vec![1e-10], ints }
}

fn mb04tt_rust(p: &mut Problem) -> Status {
    let (uq, uz, nca, tol) = (p.ints[0] != 0, p.ints[1] != 0, p.ints[2] as usize, p.scalars[0]);
    let mut istair: Vec<isize> = p.ints[4..].iter().map(|&s| s as isize).collect();
    let [a, e, q, z] = &mut p.mats[..] else { unreachable!() };
    let r = mb04::mb04tt(0, 0, nca, a.as_mut(), e.as_mut(), opt(uq, q), opt(uz, z), &mut istair, tol);
    if let Ok(rank) = &r {
        p.ints[3] = *rank as i32;
    }
    for (d, s) in p.ints[4..].iter_mut().zip(&istair) {
        *d = *s as i32;
    }
    Status::from_result(&r)
}

fn mb04tt_fortran(p: &mut Problem) -> Status {
    let (mut uq, mut uz, mut nca, mut tol) = (p.ints[0], p.ints[1], p.ints[2], p.scalars[0]);
    let mut istair = p.ints[4..].to_vec();
    let [a, e, q, z] = &mut p.mats[..] else { unreachable!() };
    let (mut m, mut n, mut lda, mut lde, mut ldq, mut ldz) = (dim(a.nrows()), dim(a.ncols()), ld(a), ld(e), ld(q), ld(z));
    let (mut ifira, mut ifica, mut rank) = (1, 1, 0);
    let mut iwork = vec![0; a.ncols().max(1)];
    unsafe {
        ffi::mb04tt_(&mut uq, &mut uz, &mut m, &mut n, &mut ifira, &mut ifica, &mut nca, a.as_ptr_mut(), &mut lda, e.as_ptr_mut(), &mut lde,
            q.as_ptr_mut(), &mut ldq, z.as_ptr_mut(), &mut ldz, istair.as_mut_ptr(), &mut rank, &mut tol, iwork.as_mut_ptr());
    }
    p.ints[3] = rank;
    p.ints[4..].copy_from_slice(&istair);
    Status::Ok
}

// MB04TV: ints = [_, updatz, nra, nca, ifira, ifica] (0-based starts).
fn mb04tv_make(n: usize, rng: &mut SmallRng) -> Problem {
    let n = n.max(1);
    let m = n + rng.random_range(0..3);
    let ifira = rng.random_range(0..m / 2 + 1);
    let nra = rng.random_range(1..=(m - ifira).min(n));
    let nca = rng.random_range(nra..=n);
    let ifica = rng.random_range(0..=n - nca);
    let ints = vec![0, rng.random_range(0..2), nra as i32, nca as i32, ifira as i32, ifica as i32];
    Problem { mats: pencil(rng, m, n), ints, ..Default::default() }
}

fn mb04tv_rust(p: &mut Problem) -> Status {
    let [_, uz, nra, nca, ifira, ifica] = p.ints[..] else { unreachable!() };
    let [a, e, _, z] = &mut p.mats[..] else { unreachable!() };
    let r = mb04::mb04tv(nra as usize, nca as usize, ifira as usize, ifica as usize, a.as_mut(), e.as_mut(), opt(uz != 0, z));
    Status::from_result(&r)
}

fn mb04tv_fortran(p: &mut Problem) -> Status {
    let [_, uz, nra, nca, ifira, ifica] = p.ints[..] else { unreachable!() };
    let (mut uz, mut nra, mut nca, mut ifira, mut ifica) = (uz, nra, nca, ifira + 1, ifica + 1);
    let [a, e, _, z] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut lda, mut lde, mut ldz) = (dim(a.ncols()), ld(a), ld(e), ld(z));
    unsafe {
        ffi::mb04tv_(&mut uz, &mut n, &mut nra, &mut nca, &mut ifira, &mut ifica, a.as_ptr_mut(), &mut lda, e.as_ptr_mut(), &mut lde,
            z.as_ptr_mut(), &mut ldz);
    }
    Status::Ok
}

// MB04TW: ints = [updatq, _, nre, nce, ifire, ifice, ifica] (0-based starts); E(ifire.., ifice..) has full column rank.
fn mb04tw_make(n: usize, rng: &mut SmallRng) -> Problem {
    let n = n.max(1);
    let m = n + rng.random_range(0..3);
    let nce = rng.random_range(1..=n.min(m));
    let nre = rng.random_range(nce..=m);
    let ifire = rng.random_range(0..=m - nre);
    let ifice = rng.random_range(0..=n - nce);
    let ifica = rng.random_range(0..=n);
    let ints = vec![rng.random_range(0..2), 0, nre as i32, nce as i32, ifire as i32, ifice as i32, ifica as i32];
    let mut mats = pencil(rng, m, n);
    mats[1] = random_mat(rng, m, n);
    Problem { mats, ints, ..Default::default() }
}

fn mb04tw_rust(p: &mut Problem) -> Status {
    let [uq, _, nre, nce, ifire, ifice, ifica] = p.ints[..] else { unreachable!() };
    let [a, e, q, _] = &mut p.mats[..] else { unreachable!() };
    let r = mb04::mb04tw(nre as usize, nce as usize, ifire as usize, ifice as usize, ifica as usize, a.as_mut(), e.as_mut(), opt(uq != 0, q));
    Status::from_result(&r)
}

fn mb04tw_fortran(p: &mut Problem) -> Status {
    let [uq, _, nre, nce, ifire, ifice, ifica] = p.ints[..] else { unreachable!() };
    let (mut uq, mut nre, mut nce, mut ifire, mut ifice, mut ifica) = (uq, nre, nce, ifire + 1, ifice + 1, ifica + 1);
    let [a, e, q, _] = &mut p.mats[..] else { unreachable!() };
    let (mut m, mut n, mut lda, mut lde, mut ldq) = (dim(a.nrows()), dim(a.ncols()), ld(a), ld(e), ld(q));
    unsafe {
        ffi::mb04tw_(&mut uq, &mut m, &mut n, &mut nre, &mut nce, &mut ifire, &mut ifice, &mut ifica, a.as_ptr_mut(), &mut lda,
            e.as_ptr_mut(), &mut lde, q.as_ptr_mut(), &mut ldq);
    }
    Status::Ok
}

/// Block sizes with nu(k) in [mu(k+1), mu(k)], the staircase shape MB04TY and MB04VX expect.
/// Returns ints [nblcks, inuk..., imuk...] and the sums of inuk and imuk.
fn staircase(n: usize, rng: &mut SmallRng) -> (Vec<i32>, usize, usize) {
    let n = n.max(1);
    let nb = rng.random_range(1..=4usize.min(n));
    let mut mu = vec![0usize; nb + 1];
    let mut nu = vec![0usize; nb];
    for k in (0..nb).rev() {
        mu[k] = (mu[k + 1] + rng.random_range(0..=n / nb)).max(1);
        nu[k] = rng.random_range(mu[k + 1]..=mu[k]);
    }
    mu.truncate(nb);
    let (sn, sm): (usize, usize) = (nu.iter().sum(), mu.iter().sum());
    let mut ints = vec![nb as i32];
    ints.extend(nu.iter().chain(&mu).map(|&x| x as i32));
    (ints, sn, sm)
}

fn blocks(p: &Problem, off: usize) -> (Vec<usize>, Vec<usize>) {
    let nb = p.ints[off] as usize;
    let b = |s: usize| p.ints[off + 1 + s..off + 1 + s + nb].iter().map(|&x| x as usize).collect();
    (b(0), b(nb))
}

// MB04TY: ints = [updatq, updatz, nblcks, inuk..., imuk...]. Dense random A, E: the routine only
// applies Givens rotations block by block, so any entries in the blocks are valid input.
/// Purpose: Build MB04TY input with a full-rank E.
/// Rationale: gdb on n = 64 seed = 0 showed pencil()'s low-rank E (rank 9 against 16 rows to
/// triangularize) leaving pivots at the rounding level (~1e-15); Givens rotations built from that
/// noise are arbitrary, so Rust and Fortran A differed at order 1 while E agreed to 1e-15.
/// Assumptions: MB04TY's input is a pencil already in column echelon form, whose pivots are not noise.
/// Reference: Req: SRS-VERIF-001, plans/20261219_194558_debug-mb04vd-mb04ty-sb08cd.md
fn mb04ty_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (blk, sn, sm) = staircase(n, rng);
    let (m, nn) = (sn + rng.random_range(0..3), sm + rng.random_range(0..3));
    let mut ints = modes(rng, &[2, 2]);
    ints.extend(blk);
    let mut mats = pencil(rng, m, nn);
    mats[1] = random_mat(rng, m, nn);
    Problem { mats, ints, ..Default::default() }
}

fn mb04ty_rust(p: &mut Problem) -> Status {
    let (uq, uz) = (p.ints[0] != 0, p.ints[1] != 0);
    let (nu, mu) = blocks(p, 2);
    let [a, e, q, z] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&mb04::mb04ty(&nu, &mu, a.as_mut(), e.as_mut(), opt(uq, q), opt(uz, z)))
}

fn mb04ty_fortran(p: &mut Problem) -> Status {
    let (mut uq, mut uz, mut nb) = (p.ints[0], p.ints[1], p.ints[2]);
    let nbu = nb as usize;
    let mut nu = p.ints[3..3 + nbu].to_vec();
    let mut mu = p.ints[3 + nbu..3 + 2 * nbu].to_vec();
    let [a, e, q, z] = &mut p.mats[..] else { unreachable!() };
    let (mut m, mut n, mut lda, mut lde, mut ldq, mut ldz, mut info) = (dim(a.nrows()), dim(a.ncols()), ld(a), ld(e), ld(q), ld(z), 0);
    unsafe {
        ffi::mb04ty_(&mut uq, &mut uz, &mut m, &mut n, &mut nb, nu.as_mut_ptr(), mu.as_mut_ptr(), a.as_ptr_mut(), &mut lda, e.as_ptr_mut(),
            &mut lde, q.as_ptr_mut(), &mut ldq, z.as_ptr_mut(), &mut ldz, &mut info);
    }
    Status::from_info(info)
}

// MB04VX: ints = [updatq, updatz, meps, neps, minf, nblcks, inuk..., imuk...] (inuk/imuk updated, mnei output).
fn mb04vx_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (blk, sn, sm) = staircase(n, rng);
    let (m, nn) = (sn + rng.random_range(0..3), sm + rng.random_range(0..3));
    let mut ints = modes(rng, &[2, 2]);
    ints.extend([0, 0, 0]);
    ints.extend(blk);
    Problem { mats: pencil(rng, m, nn), ints, ..Default::default() }
}

fn mb04vx_rust(p: &mut Problem) -> Status {
    let (uq, uz) = (p.ints[0] != 0, p.ints[1] != 0);
    let (mut nu, mut mu) = blocks(p, 5);
    let [a, e, q, z] = &mut p.mats[..] else { unreachable!() };
    let r = mb04::mb04vx(&mut nu, &mut mu, a.as_mut(), e.as_mut(), opt(uq, q), opt(uz, z));
    if let Ok(mnei) = &r {
        for (i, x) in mnei.iter().enumerate() {
            p.ints[2 + i] = *x as i32;
        }
    }
    let nb = nu.len();
    for k in 0..nb {
        p.ints[6 + k] = nu[k] as i32;
        p.ints[6 + nb + k] = mu[k] as i32;
    }
    Status::from_result(&r)
}

fn mb04vx_fortran(p: &mut Problem) -> Status {
    let (mut uq, mut uz, mut nb) = (p.ints[0], p.ints[1], p.ints[5]);
    let nbu = nb as usize;
    let mut nu = p.ints[6..6 + nbu].to_vec();
    let mut mu = p.ints[6 + nbu..6 + 2 * nbu].to_vec();
    let mut mnei = [0i32; 3];
    let [a, e, q, z] = &mut p.mats[..] else { unreachable!() };
    let (mut m, mut n, mut lda, mut lde, mut ldq, mut ldz) = (dim(a.nrows()), dim(a.ncols()), ld(a), ld(e), ld(q), ld(z));
    unsafe {
        ffi::mb04vx_(&mut uq, &mut uz, &mut m, &mut n, &mut nb, nu.as_mut_ptr(), mu.as_mut_ptr(), a.as_ptr_mut(), &mut lda, e.as_ptr_mut(),
            &mut lde, q.as_ptr_mut(), &mut ldq, z.as_ptr_mut(), &mut ldz, mnei.as_mut_ptr());
    }
    p.ints[2..5].copy_from_slice(&mnei);
    p.ints[6..6 + nbu].copy_from_slice(&nu);
    p.ints[6 + nbu..6 + 2 * nbu].copy_from_slice(&mu);
    Status::Ok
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

/// JOBQ = 'I' needs Q 9 x 9, it is 8 x 8: Rust "Q", Fortran LDQ < M (INFO = -10).
fn mb04ud_bad_q() -> Problem {
    Problem {
        mats: vec![ones(BAD_N, 5), ones(BAD_N, 5), ones(SHORT, SHORT), ones(5, 5)],
        scalars: vec![0.0],
        ints: [vec![1, 0, 0], vec![0; BAD_N]].concat(),
    }
}
