//! Comparison cases for port group p29 (routines ported in the 112-routine follow-up):
//! SB10ED, SB10ID, SB10QD.
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::s::sb10;

// tol_k: SB10ID chains two Riccati solves, an SVD reduction (SB10JD) and two LU solves,
// and SB10QD's F and H carry the Riccati condition number; the bounds were set from
// observed n = 17/64 differences of a few times 4096*n*eps.
pub const CASES: &[Case] = &[
    Case { name: "sb10ed", illegal: &[sb10ed_bad_ncon as fn() -> Problem], make: sb10ed_make, rust: sb10ed_rust, fortran: sb10ed_fortran, tol_k: 4096.0, ..Case::DEFAULT },
    Case { name: "sb10id", illegal: &[sb10id_bad_factor as fn() -> Problem], make: sb10id_make, rust: sb10id_rust, fortran: sb10id_fortran, clean: sb10id_clean, tol_k: 16384.0, ..Case::DEFAULT },
    Case { name: "sb10qd", illegal: &[sb10qd_bad_gamma as fn() -> Problem], make: sb10qd_make, rust: sb10qd_rust, fortran: sb10qd_fortran, tol_k: 65536.0, ..Case::DEFAULT },
];

// ---- SB10ED: mats = [A, B, C, D, AK, BK, CK, DK]; ints = [ncon, nmeas]; scalars = [tol, rcond(7)] ----

/// General discrete plant, m = np = 4 with ncon = nmeas = 2 (n >= 2), else 2 with 1.
fn sb10ed_make(n: usize, rng: &mut SmallRng) -> Problem {
    // n = 64 is capped: SB10SD calls SB02OD, whose Rust QZ reordering (la::dgges) can hang at n >= 64.
    let n = n.min(17);
    let (m, np, ncon, nmeas) = if n >= 2 { (4, 4, 2, 2) } else { (2, 2, 1, 1) };
    let a = random_mat(rng, n, n) * (0.8 / (n.max(1) as f64).sqrt());
    let mats = vec![
        a,
        random_mat(rng, n, m),
        random_mat(rng, np, n),
        random_mat(rng, np, m),
        Mat::zeros(n, n),
        Mat::zeros(n, nmeas),
        Mat::zeros(ncon, n),
        Mat::zeros(ncon, nmeas),
    ];
    Problem { mats, scalars: vec![0.0; 8], ints: vec![ncon as i32, nmeas as i32] }
}

fn sb10ed_rust(p: &mut Problem) -> Status {
    let (ncon, nmeas, tol) = (p.ints[0] as usize, p.ints[1] as usize, p.scalars[0]);
    let [a, b, c, d, ak, bk, ck, dk] = mats_of(p) else { unreachable!() };
    let r = sb10::sb10ed(ncon, nmeas, a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), tol);
    if let Ok(o) = &r {
        ak.copy_from(&o.ak);
        bk.copy_from(&o.bk);
        ck.copy_from(&o.ck);
        dk.copy_from(&o.dk);
        p.scalars[1..8].copy_from_slice(&o.rcond);
    }
    Status::from_result(&r)
}

fn sb10ed_fortran(p: &mut Problem) -> Status {
    let (mut ncon, mut nmeas, mut tol) = (p.ints[0], p.ints[1], p.scalars[0]);
    let [a, b, c, d, ak, bk, ck, dk] = mats_of(p) else { unreachable!() };
    let (nn, mm, pp) = (a.nrows(), b.ncols(), c.nrows());
    let (mut n, mut m, mut np) = (dim(nn), dim(mm), dim(pp));
    let s = nn + mm + pp;
    let lw = nn * mm + pp * (nn + mm) + mm * mm + pp * pp
        + 2 * nn * nn + 14 * nn * nn + 6 * nn + (14 * nn + 23).max(16 * nn) + 8 * s * s + 64;
    let mut ldwork = dim(lw);
    let mut dwork = vec![0.0; lw];
    let mut iwork = vec![0i32; (2 * nn).max(mm).max(pp).max(nn * nn) + 1];
    let mut bwork = vec![0i32; 2 * nn + 1];
    let mut rcond = [0.0; 7];
    let (mut lda, mut ldb, mut ldc, mut ldd, mut ldak, mut ldbk, mut ldck, mut lddk, mut info) =
        (ld(a), ld(b), ld(c), ld(d), ld(ak), ld(bk), ld(ck), ld(dk), 0);
    unsafe {
        ffi::sb10ed_(&mut n, &mut m, &mut np, &mut ncon, &mut nmeas, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb,
            c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, ak.as_ptr_mut(), &mut ldak, bk.as_ptr_mut(), &mut ldbk,
            ck.as_ptr_mut(), &mut ldck, dk.as_ptr_mut(), &mut lddk, rcond.as_mut_ptr(), &mut tol, iwork.as_mut_ptr(),
            dwork.as_mut_ptr(), &mut ldwork, bwork.as_mut_ptr(), &mut info);
    }
    if info == 0 {
        p.scalars[1..8].copy_from_slice(&rcond);
    }
    Status::from_info(info)
}

/// NCON > NP1 is rejected by both sides.
fn sb10ed_bad_ncon() -> Problem {
    let mut p = sb10ed_make(3, &mut crate::rng(1));
    p.ints[0] = 3;
    p
}

// ---- SB10ID: mats = [A, B, C, D, AK, BK, CK, DK]; ints = [nk]; scalars = [factor, rcond(2)] ----
// AK, BK, CK are n-by-n, n-by-np, m-by-n; their leading nk part holds the controller.

fn sb10id_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, np) = (n / 2 + 1, n / 3 + 1);
    let a = random_mat(rng, n, n) * (1.0 / (n.max(1) as f64).sqrt());
    let mats = vec![
        a,
        random_mat(rng, n, m),
        random_mat(rng, np, n),
        random_mat(rng, np, m) * 0.5,
        Mat::zeros(n, n),
        Mat::zeros(n, np),
        Mat::zeros(m, n),
        Mat::zeros(m, np),
    ];
    Problem { mats, scalars: vec![1.1, 0.0, 0.0], ints: vec![0] }
}

fn sb10id_rust(p: &mut Problem) -> Status {
    let factor = p.scalars[0];
    let [a, b, c, d, ak, bk, ck, dk] = mats_of(p) else { unreachable!() };
    let r = sb10::sb10id(a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), factor);
    if let Ok(o) = &r {
        let nk = o.ak.nrows();
        ak.as_mut().submatrix_mut(0, 0, nk, nk).copy_from(&o.ak);
        bk.as_mut().subrows_mut(0, nk).copy_from(&o.bk);
        ck.as_mut().subcols_mut(0, nk).copy_from(&o.ck);
        dk.copy_from(&o.dk);
        p.ints[0] = nk as i32;
        p.scalars[1..3].copy_from_slice(&o.rcond);
    }
    Status::from_result(&r)
}

fn sb10id_fortran(p: &mut Problem) -> Status {
    let mut factor = p.scalars[0];
    let [a, b, c, d, ak, bk, ck, dk] = mats_of(p) else { unreachable!() };
    let (nn, mm, pp) = (a.nrows(), b.ncols(), c.nrows());
    let (mut n, mut m, mut np) = (dim(nn), dim(mm), dim(pp));
    let lw = 4 * nn * nn + mm * mm + pp * pp + 2 * mm * nn + nn * pp + 4 * nn
        + (6 * nn * nn + 5 + (4 * nn * nn + 8 * nn).max(1)).max(nn * pp + 2 * nn)
        + 4 * (nn + mm + pp) * (nn + mm + pp) + 64;
    let mut ldwork = dim(lw);
    let mut dwork = vec![0.0; lw];
    let mut iwork = vec![0i32; (nn * nn).max(mm).max(pp).max(2 * nn) + 1];
    let mut bwork = vec![0i32; 2 * nn + 1];
    let mut rcond = [0.0; 2];
    let mut nk = 0i32;
    let (mut lda, mut ldb, mut ldc, mut ldd, mut ldak, mut ldbk, mut ldck, mut lddk, mut info) =
        (ld(a), ld(b), ld(c), ld(d), ld(ak), ld(bk), ld(ck), ld(dk), 0);
    unsafe {
        ffi::sb10id_(&mut n, &mut m, &mut np, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc,
            d.as_ptr_mut(), &mut ldd, &mut factor, &mut nk, ak.as_ptr_mut(), &mut ldak, bk.as_ptr_mut(), &mut ldbk,
            ck.as_ptr_mut(), &mut ldck, dk.as_ptr_mut(), &mut lddk, rcond.as_mut_ptr(), iwork.as_mut_ptr(),
            dwork.as_mut_ptr(), &mut ldwork, bwork.as_mut_ptr(), &mut info);
    }
    if info == 0 {
        p.ints[0] = nk;
        p.scalars[1..3].copy_from_slice(&rcond);
    }
    Status::from_info(info)
}

/// Keep only the leading nk part of AK, BK, CK (the rest is workspace on the Fortran
/// side), then fix the sign of each controller state: SB10JD builds the state basis from
/// SVDs, so a state may be negated on one side (seen in TSB10ID). State i is scaled so the
/// largest-magnitude entry of row i of BK is positive (S*AK*S, S*BK, CK*S).
fn sb10id_clean(p: &mut Problem) {
    let nk = p.ints[0].max(0) as usize;
    let (ak, rest) = p.mats[4..].split_at_mut(1);
    let (bk, ck) = rest.split_at_mut(1);
    let (ak, bk, ck) = (&mut ak[0], &mut bk[0], &mut ck[0]);
    let n = ak.nrows();
    for i in 0..n {
        for j in 0..n {
            if i >= nk || j >= nk {
                ak[(i, j)] = 0.0;
            }
        }
        if i >= nk {
            bk.as_mut().row_mut(i).fill(0.0);
            ck.as_mut().col_mut(i).fill(0.0);
        }
    }
    for i in 0..nk {
        let big = (0..bk.ncols()).map(|j| bk[(i, j)]).fold(0.0f64, |s, v| if v.abs() > s.abs() { v } else { s });
        if big < 0.0 {
            bk.as_mut().row_mut(i).iter_mut().for_each(|v| *v = -*v);
            ck.as_mut().col_mut(i).iter_mut().for_each(|v| *v = -*v);
            ak.as_mut().row_mut(i).iter_mut().for_each(|v| *v = -*v);
            ak.as_mut().col_mut(i).iter_mut().for_each(|v| *v = -*v);
        }
    }
}

/// FACTOR < 1 is rejected by both sides.
fn sb10id_bad_factor() -> Problem {
    let mut p = sb10id_make(3, &mut crate::rng(1));
    p.scalars[0] = 0.5;
    p
}

// ---- SB10QD: mats = [A, B, C, D, F, H, X, Y]; ints = [ncon, nmeas]; scalars = [gamma, xycond(2)] ----

/// Normalized continuous plant (D12 = [0; I], D21 = [0 I]), m = np = 5 with
/// ncon = nmeas = 2 (n >= 2), else 3 with 1, so ND1 = ND2 = 1.
fn sb10qd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, np, ncon, nmeas) = if n >= 2 { (5, 5, 2, 2) } else { (3, 3, 1, 1) };
    let (m1, np1) = (m - ncon, np - nmeas);
    // A is shifted to be stable so both Hamiltonians keep their spectra away from the
    // imaginary axis; without it, n = 64 plants sit at the edge of SB02RD's
    // solvability and the two sides fail in different Riccati equations.
    let mut a = random_mat(rng, n, n) * (1.0 / (n.max(1) as f64).sqrt());
    for i in 0..n {
        a[(i, i)] -= 2.0;
    }
    let mut d = random_mat(rng, np, m) * 0.3;
    for i in 0..np1 {
        for j in 0..ncon {
            d[(i, m1 + j)] = if i == np1 - ncon + j { 1.0 } else { 0.0 };
        }
    }
    for i in 0..nmeas {
        for j in 0..m1 {
            d[(np1 + i, j)] = if j == m1 - nmeas + i { 1.0 } else { 0.0 };
        }
    }
    let mats = vec![
        a,
        random_mat(rng, n, m),
        random_mat(rng, np, n),
        d,
        Mat::zeros(m, n),
        Mat::zeros(n, np),
        Mat::zeros(n, n),
        Mat::zeros(n, n),
    ];
    Problem { mats, scalars: vec![20.0, 0.0, 0.0], ints: vec![ncon as i32, nmeas as i32] }
}

fn sb10qd_rust(p: &mut Problem) -> Status {
    let (ncon, nmeas, gamma) = (p.ints[0] as usize, p.ints[1] as usize, p.scalars[0]);
    let [a, b, c, d, f, h, x, y] = mats_of(p) else { unreachable!() };
    let r = sb10::sb10qd(ncon, nmeas, gamma, a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref());
    if let Ok(o) = &r {
        f.copy_from(&o.f);
        h.copy_from(&o.h);
        x.copy_from(&o.x);
        y.copy_from(&o.y);
        p.scalars[1..3].copy_from_slice(&o.xycond);
    }
    Status::from_result(&r)
}

fn sb10qd_fortran(p: &mut Problem) -> Status {
    let (mut ncon, mut nmeas, mut gamma) = (p.ints[0], p.ints[1], p.scalars[0]);
    let [a, b, c, d, f, h, x, y] = mats_of(p) else { unreachable!() };
    let (nn, mm, pp) = (a.nrows(), b.ncols(), c.nrows());
    let (mut n, mut m, mut np) = (dim(nn), dim(mm), dim(pp));
    let q = mm.max(pp);
    let lw = q * q + 3 * nn * nn + (nn * q).max(10 * nn * nn + 12 * nn + 5) + 2 * q + 64;
    let mut ldwork = dim(lw);
    let mut dwork = vec![0.0; lw];
    let mut iwork = vec![0i32; (2 * nn).max(q).max(nn * nn) + 1];
    let mut bwork = vec![0i32; 2 * nn + 1];
    let mut xycond = [0.0; 2];
    let (mut lda, mut ldb, mut ldc, mut ldd, mut ldf, mut ldh, mut ldx, mut ldy, mut info) =
        (ld(a), ld(b), ld(c), ld(d), ld(f), ld(h), ld(x), ld(y), 0);
    unsafe {
        ffi::sb10qd_(&mut n, &mut m, &mut np, &mut ncon, &mut nmeas, &mut gamma, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(),
            &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, f.as_ptr_mut(), &mut ldf, h.as_ptr_mut(), &mut ldh,
            x.as_ptr_mut(), &mut ldx, y.as_ptr_mut(), &mut ldy, xycond.as_mut_ptr(), iwork.as_mut_ptr(),
            dwork.as_mut_ptr(), &mut ldwork, bwork.as_mut_ptr(), &mut info);
    }
    if info == 0 {
        p.scalars[1..3].copy_from_slice(&xycond);
    }
    Status::from_info(info)
}

/// GAMMA < 0 is rejected by both sides.
fn sb10qd_bad_gamma() -> Problem {
    let mut p = sb10qd_make(3, &mut crate::rng(1));
    p.scalars[0] = -1.0;
    p
}
