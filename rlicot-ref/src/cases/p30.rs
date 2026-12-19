//! Comparison cases for port group p30 (routines ported in the 112-routine follow-up):
//! SB10VD, SB10YD.
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use faer::c64;
use faer::linalg::solvers::Solve;
use rlicot::s::sb10;

pub const CASES: &[Case] = &[
    Case {
        name: "sb10vd",
        sizes: &[4, 16, 64],
        illegal: &[sb10vd_bad_ncon as fn() -> Problem],
        make: sb10vd_make,
        rust: sb10vd_rust,
        fortran: sb10vd_fortran,
        tol_k: 4096.0,
        ..Case::DEFAULT
    },
    Case {
        name: "sb10yd",
        sizes: &[8, 64, 256],
        illegal: &[sb10yd_bad_omega as fn() -> Problem],
        make: sb10yd_make,
        rust: sb10yd_rust,
        fortran: sb10yd_fortran,
        clean: sb10yd_clean,
        tol_k: 65536.0,
        ..Case::DEFAULT
    },
];

// ---- SB10VD: mats = [A, B, C, F, H, X, Y]; ints = [ncon, nmeas]; scalars = [xycond1, xycond2] ----

fn sb10vd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m2, np2) = (rng.random_range(1..=3), rng.random_range(1..=3));
    let (nd1, nd2) = (rng.random_range(0..=2), rng.random_range(0..=2));
    let (m, np) = (np2 + nd2 + m2, m2 + nd1 + np2);
    let mut a = random_mat(rng, n, n) * (1.0 / (n.max(1) as f64).sqrt());
    for i in 0..n {
        a[(i, i)] -= 1.0;
    }
    Problem {
        mats: vec![
            a,
            random_mat(rng, n, m),
            random_mat(rng, np, n),
            Mat::zeros(m2, n),
            Mat::zeros(n, np2),
            Mat::zeros(n, n),
            Mat::zeros(n, n),
        ],
        ints: vec![m2 as i32, np2 as i32],
        scalars: vec![0.0, 0.0],
    }
}

fn sb10vd_rust(p: &mut Problem) -> Status {
    let (ncon, nmeas) = (p.ints[0] as usize, p.ints[1] as usize);
    let [a, b, c, f, h, x, y] = &mut p.mats[..] else { unreachable!() };
    let r = sb10::sb10vd(ncon, nmeas, a.as_ref(), b.as_ref(), c.as_ref());
    if let Ok(o) = &r {
        f.copy_from(&o.f);
        h.copy_from(&o.h);
        x.copy_from(&o.x);
        y.copy_from(&o.y);
        p.scalars.copy_from_slice(&o.xycond);
    }
    Status::from_result(&r)
}

fn sb10vd_fortran(p: &mut Problem) -> Status {
    let (mut ncon, mut nmeas) = (p.ints[0], p.ints[1]);
    let [a, b, c, f, h, x, y] = &mut p.mats[..] else { unreachable!() };
    let nn = a.nrows();
    let (mut n, mut m, mut np) = (dim(nn), dim(b.ncols()), dim(c.nrows()));
    let [mut la, mut lb, mut lc, mut lf, mut lh, mut lx, mut ly] = [&*a, &*b, &*c, &*f, &*h, &*x, &*y].map(ld);
    let lw = 30 * nn * nn + 40 * nn + 64;
    let mut ldwork = dim(lw);
    let mut dwork = vec![0.0; lw];
    let mut iwork = vec![0i32; 2 * nn * nn + 8 * nn + 8];
    let mut bwork = vec![0i32; 2 * nn + 2];
    let mut info = 0;
    unsafe {
        ffi::sb10vd_(
            &mut n, &mut m, &mut np, &mut ncon, &mut nmeas, a.as_ptr_mut(), &mut la, b.as_ptr_mut(), &mut lb,
            c.as_ptr_mut(), &mut lc, f.as_ptr_mut(), &mut lf, h.as_ptr_mut(), &mut lh, x.as_ptr_mut(), &mut lx,
            y.as_ptr_mut(), &mut ly, p.scalars.as_mut_ptr(), iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork,
            bwork.as_mut_ptr(), &mut info,
        )
    };
    Status::from_info(info)
}

/// NCON > NP1.
fn sb10vd_bad_ncon() -> Problem {
    let mut p = sb10vd_make(2, &mut crate::rng(0));
    p.ints[0] = 50;
    p
}

// ---- SB10YD: mats = [RFRDAT, IFRDAT, OMEGA (lendat x 1), A (n x n), B (n x 1), C (1 x n), D (1 x 1)];
// ints = [discfl, flag, n (output order)] ----

fn sb10yd_make(size: usize, rng: &mut SmallRng) -> Problem {
    // SB10YD reads OMEGA(1) before checking LENDAT >= 2, so LENDAT < 2 is never passed.
    let lendat = size.max(2);
    let discfl = rng.random_range(0..2);
    let flag = rng.random_range(0..2);
    // Low orders only: the fit goes through companion-form polynomial coefficients,
    // which are ill-conditioned for larger orders on both sides.
    let n = rng.random_range(0..=4usize.min(lendat - 1));
    let omega = Mat::from_fn(lendat, 1, |k, _| {
        let t = (k as f64 + 1.0) / (lendat as f64 + 1.0);
        if discfl == 1 { 3.0 * t } else { 10f64.powf(-2.0 + 4.0 * t) }
    });
    // Smooth magnitude data: a random first-order lag sampled at omega, plus a constant.
    let (g, p) = (1.0 + rng.random::<f64>(), 0.5 + rng.random::<f64>());
    let rfr = Mat::from_fn(lendat, 1, |k, _| 0.2 + g * p * p / (p * p + omega[(k, 0)].powi(2)));
    let ifr = Mat::from_fn(lendat, 1, |k, _| -g * p * omega[(k, 0)] / (p * p + omega[(k, 0)].powi(2)));
    Problem {
        mats: vec![rfr, ifr, omega, Mat::zeros(n, n), Mat::zeros(n, 1), Mat::zeros(1, n), Mat::zeros(1, 1)],
        ints: vec![discfl, flag, n as i32],
        scalars: vec![],
    }
}

fn col(m: &Mat<f64>) -> Vec<f64> {
    (0..m.nrows()).map(|i| m[(i, 0)]).collect()
}

fn sb10yd_rust(p: &mut Problem) -> Status {
    let dico = if p.ints[0] == 1 { Dico::Discrete } else { Dico::Continuous };
    let flag = p.ints[1] == 1;
    let [rfr, ifr, om, a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let r = sb10::sb10yd(dico, flag, &col(rfr), &col(ifr), &col(om), a.nrows(), 0.0);
    let mut nr = 0;
    if let Ok(o) = &r {
        nr = o.a.nrows();
        a.fill(0.0);
        b.fill(0.0);
        c.fill(0.0);
        a.as_mut().submatrix_mut(0, 0, nr, nr).copy_from(&o.a);
        b.as_mut().submatrix_mut(0, 0, nr, 1).copy_from(&o.b);
        c.as_mut().submatrix_mut(0, 0, 1, nr).copy_from(&o.c);
        d[(0, 0)] = o.d;
    }
    p.ints[2] = nr as i32;
    Status::from_result(&r)
}

fn sb10yd_fortran(p: &mut Problem) -> Status {
    let (mut discfl, mut flag) = (p.ints[0], p.ints[1]);
    let [rfr, ifr, om, a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let (l, nn) = (rfr.nrows(), a.nrows());
    let (mut rv, mut iv, mut ov) = (col(rfr), col(ifr), col(om));
    let mut bv = vec![0.0; nn.max(1)];
    let mut cv = vec![0.0; nn.max(1)];
    let mut dv = [0.0];
    let mut am = vec![0.0; nn.max(1) * nn.max(1)];
    let (mut lendat, mut n, mut lda) = (dim(l), dim(nn), dim(nn.max(1)));
    let n2 = 2 * nn + 1;
    let lw = 3 * l + 6 * 2048 + 2 * l * n2 + 2 * l + n2 + 2 * (2 * l).min(n2) + 6 * nn + 16 + nn * nn + 5 * nn + 64;
    let lzw = l * (n2 + 2);
    let mut dwork = vec![0.0; lw];
    let mut zwork = vec![[0.0f64; 2]; lzw];
    let mut iwork = vec![0i32; 4 * nn + 8];
    let (mut ldwork, mut lzwork, mut tol, mut info) = (dim(lw), dim(lzw), 0.0, 0);
    unsafe {
        ffi::sb10yd_(
            &mut discfl, &mut flag, &mut lendat, rv.as_mut_ptr(), iv.as_mut_ptr(), ov.as_mut_ptr(), &mut n,
            am.as_mut_ptr(), &mut lda, bv.as_mut_ptr(), cv.as_mut_ptr(), dv.as_mut_ptr(), &mut tol,
            iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, zwork.as_mut_ptr(), &mut lzwork, &mut info,
        )
    };
    let nr = if info == 0 { n as usize } else { 0 };
    let ldv = nn.max(1);
    a.fill(0.0);
    b.fill(0.0);
    c.fill(0.0);
    for j in 0..nr {
        for i in 0..nr {
            a[(i, j)] = am[i + j * ldv];
        }
        b[(j, 0)] = bv[j];
        c[(0, j)] = cv[j];
    }
    if info == 0 {
        d[(0, 0)] = dv[0];
    }
    p.ints[2] = nr as i32;
    Status::from_info(info)
}

/// The fit solves a least-squares problem in polynomial-coefficient (Vandermonde) form,
/// whose conditioning grows quickly with the order: the coefficients themselves differ
/// between the two sides by up to ~1e-5 relative from rounding in DGELSY alone (the Rust
/// DGELSY uses exact SVD rank tests and an LQ step instead of DLAIC1/DTZRZF). The
/// realization is therefore compared through its well-conditioned frequency response
/// G at the data frequencies (s = j*omega, or z = exp(j*omega) for discrete systems),
/// which replaces A, B, C, D (A gets Re G, B gets Im G in its first column).
fn sb10yd_clean(p: &mut Problem) {
    let nr = p.ints[2] as usize;
    let discrete = p.ints[0] == 1;
    let l = p.mats[2].nrows();
    let (a, b, c, d) = (&p.mats[3], &p.mats[4], &p.mats[5], p.mats[6][(0, 0)]);
    let mut g = Mat::<f64>::zeros(l, 2);
    for k in 0..l {
        let w = p.mats[2][(k, 0)];
        let s = if discrete { c64::new(w.cos(), w.sin()) } else { c64::new(0.0, w) };
        let m = Mat::<c64>::from_fn(nr, nr, |i, j| if i == j { s } else { c64::new(0.0, 0.0) } - c64::new(a[(i, j)], 0.0));
        let rhs = Mat::<c64>::from_fn(nr, 1, |i, _| c64::new(b[(i, 0)], 0.0));
        let x = if nr > 0 { m.partial_piv_lu().solve(&rhs) } else { rhs };
        let mut gk = c64::new(d, 0.0);
        for i in 0..nr {
            gk += x[(i, 0)] * c[(0, i)];
        }
        g[(k, 0)] = gk.re;
        g[(k, 1)] = gk.im;
    }
    p.mats.truncate(3);
    p.mats.push(g);
}

/// Decreasing OMEGA.
fn sb10yd_bad_omega() -> Problem {
    let mut p = sb10yd_make(8, &mut crate::rng(0));
    p.mats[2][(0, 0)] = 100.0;
    p
}
