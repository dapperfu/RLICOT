//! Comparison cases for port group p18 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::a::ab09::{self, Ab09iyGrammian, Ab09iySys, Ab09iyWeight};

const SIZES: &[usize] = &[4, 16, 64, 128];

// ab09hy: R also carries the rounding of the Riccati solution X, hence the larger tol_k.
pub const CASES: &[Case] = &[
    Case { name: "ab09hy", sizes: SIZES, illegal: &[ab09hy_bad_p as fn() -> Problem], make: ab09hy_make, rust: ab09hy_rust, fortran: ab09hy_fortran, clean: ab09hy_clean, tol_k: 4096.0, ..Case::DEFAULT },
    Case { name: "ab09iy", sizes: SIZES, illegal: &[ab09iy_bad_alphac as fn() -> Problem], make: ab09iy_make, rust: ab09iy_rust, fortran: ab09iy_fortran, clean: clean_sr, tol_k: 1024.0, ..Case::DEFAULT },
];

fn work(s: usize) -> usize {
    16 * (s + 1) * (s + 1) + 64 * (s + 1)
}

/// Stable real Schur matrix with some 2-by-2 blocks.
fn schur(rng: &mut SmallRng, n: usize, discr: bool) -> Mat<f64> {
    // Off-diagonal entries scaled by 1/n keep A far from normal-matrix trouble:
    // strongly non-normal A gives Grammians too ill-conditioned to compare.
    let mut a = random_mat(rng, n, n) * faer::Scale(1.0 / (n.max(1) as f64));
    keep_triangle(&mut a, true);
    let mut j = 0;
    while j < n {
        let d = if discr { rng.random_range(-0.6..0.6) } else { rng.random_range(-2.0..-0.2) };
        if j + 1 < n && j % 3 == 0 {
            a[(j, j)] = d;
            a[(j + 1, j + 1)] = d;
            a[(j, j + 1)] = if discr { 0.3 } else { 1.0 };
            a[(j + 1, j)] = if discr { -0.2 } else { -0.5 };
            j += 2;
        } else {
            a[(j, j)] = d;
            j += 1;
        }
    }
    a
}

/// S and R (the last two matrices): upper triangles only, compared as the
/// Grammians S*S' and R'*R. The factors of Grammians with fast-decaying
/// eigenvalues lose accuracy in their small trailing entries (errors grow like
/// 1/U(j,j)), so the factors themselves differ by far more than rounding at
/// n = 64 while the Grammians agree.
fn clean_sr(p: &mut Problem) {
    let k = p.mats.len();
    keep_triangle(&mut p.mats[k - 2], true);
    keep_triangle(&mut p.mats[k - 1], true);
    let s = &p.mats[k - 2];
    p.mats[k - 2] = s * s.transpose();
    let r = &p.mats[k - 1];
    p.mats[k - 1] = r.transpose() * r;
}

/// AB09HY also returns RCOND, a DGECON estimate on the U11 of a Schur basis
/// that DGEES/DTRSEN fix only up to rounding-level choices; the estimates
/// differ by a few percent, so RCOND is not compared.
fn ab09hy_clean(p: &mut Problem) {
    clean_sr(p);
    if p.scalars.len() == 3 {
        p.scalars[2] = 0.0;
    }
}

fn ab09hy_make(n: usize, rng: &mut SmallRng) -> Problem {
    let pp = rng.random_range(1..=n / 4 + 2);
    let m = pp + rng.random_range(0..=2);
    let mut d = random_mat(rng, pp, m);
    for i in 0..pp {
        d[(i, m - pp + i)] += 2.0;
    }
    Problem {
        mats: vec![schur(rng, n, false), random_mat(rng, n, m), random_mat(rng, pp, n), d, Mat::zeros(n, n), Mat::zeros(n, n)],
        ..Problem::default()
    }
}

fn ab09hy_rust(p: &mut Problem) -> Status {
    let [a, b, c, d, s, r] = &mut p.mats[..] else { unreachable!() };
    let res = ab09::ab09hy(a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), s.as_mut(), r.as_mut());
    match &res {
        Ok(x) => p.scalars = vec![x.scalec, x.scaleo, x.rcond],
        Err(_) => {
            s.fill(0.0);
            r.fill(0.0);
        }
    }
    Status::from_result(&res)
}

fn ab09hy_fortran(p: &mut Problem) -> Status {
    let [a, b, c, d, s, r] = &mut p.mats[..] else { unreachable!() };
    let nn = a.nrows();
    let (mut n, mut m, mut pp) = (dim(nn), dim(b.ncols()), dim(c.nrows()));
    let (mut lda, mut ldb, mut ldc, mut ldd, mut lds, mut ldr) = (ld(a), ld(b), ld(c), ld(d), ld(s), ld(r));
    let (mut scalec, mut scaleo, mut info) = (0.0, 0.0, 0);
    let mut iwork = vec![0i32; 2 * nn + 1];
    let mut bwork = vec![0i32; 2 * nn + 1];
    let mut ldwork = dim(work(nn + b.ncols() + c.nrows()));
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::ab09hy_(
            &mut n, &mut m, &mut pp, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc,
            d.as_ptr_mut(), &mut ldd, &mut scalec, &mut scaleo, s.as_ptr_mut(), &mut lds, r.as_ptr_mut(), &mut ldr,
            iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, bwork.as_mut_ptr(), &mut info,
        );
    }
    if info == 0 {
        p.scalars = vec![scalec, scaleo, dwork[1]];
    } else {
        s.fill(0.0);
        r.fill(0.0);
    }
    Status::from_info(info)
}

/// P > M: Rust "P", Fortran INFO = -3.
fn ab09hy_bad_p() -> Problem {
    Problem { mats: vec![ones(2, 2), ones(2, 1), ones(2, 2), ones(2, 1), ones(2, 2), ones(2, 2)], ..Problem::default() }
}

const GRAM: [(Ab09iyGrammian, u8); 2] = [(Ab09iyGrammian::Standard, b'S'), (Ab09iyGrammian::Enhanced, b'E')];
const WEIGHT: [(Ab09iyWeight, u8); 4] =
    [(Ab09iyWeight::None, b'N'), (Ab09iyWeight::Left, b'L'), (Ab09iyWeight::Right, b'R'), (Ab09iyWeight::Both, b'B')];

fn ab09iy_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut ints = modes(rng, &[2, 2, 2, 4]);
    // Fortran-reference quirk: for DICO = 'D', JOBO = 'E' with left weighting the
    // Fortran R does not satisfy A'QA - Q + t^2*Cbar'*Cbar = 0 (residual up to 1e-1
    // on 3-by-3 cases), while the port's R does to rounding; that mode is not compared.
    if ints[0] == 1 && (ints[3] == 1 || ints[3] == 3) {
        ints[2] = 0;
    }
    let discr = ints[0] == 1;
    let (m, pp) = (rng.random_range(1..=n / 4 + 2), rng.random_range(1..=n / 4 + 2));
    let (nv, pv) = (rng.random_range(0..=n / 2 + 1), rng.random_range(0..=3));
    let (nw, mw) = (rng.random_range(0..=n / 2 + 1), rng.random_range(0..=3));
    let alpha = |rng: &mut SmallRng| match rng.random_range(0..4) {
        0 => 0.0,
        1 => 1.0,
        _ => rng.random_range(-1.0..1.0),
    };
    let (alphac, alphao) = (alpha(rng), alpha(rng));
    Problem {
        mats: vec![
            schur(rng, n, discr), random_mat(rng, n, m), random_mat(rng, pp, n),
            schur(rng, nv, discr), random_mat(rng, nv, pp), random_mat(rng, pv, nv), random_mat(rng, pv, pp),
            schur(rng, nw, discr), random_mat(rng, nw, mw), random_mat(rng, m, nw), random_mat(rng, m, mw),
            Mat::zeros(n, n), Mat::zeros(n, n),
        ],
        scalars: vec![alphac, alphao],
        ints,
    }
}

fn ab09iy_rust(p: &mut Problem) -> Status {
    let [dico, jobc, jobo, weight] = p.ints[..4] else { unreachable!() };
    let [alphac, alphao] = p.scalars[..2] else { unreachable!() };
    let [a, b, c, av, bv, cv, dv, aw, bw, cw, dw, s, r] = &mut p.mats[..] else { unreachable!() };
    let v = Ab09iySys { a: av.as_ref(), b: bv.as_ref(), c: cv.as_ref(), d: dv.as_ref() };
    let w = Ab09iySys { a: aw.as_ref(), b: bw.as_ref(), c: cw.as_ref(), d: dw.as_ref() };
    let res = ab09::ab09iy(
        pick(&DICO, dico).0, pick(&GRAM, jobc).0, pick(&GRAM, jobo).0, pick(&WEIGHT, weight).0, alphac, alphao,
        a.as_ref(), b.as_ref(), c.as_ref(), v, w, s.as_mut(), r.as_mut(),
    );
    match &res {
        Ok(x) => p.scalars.extend([x.scalec, x.scaleo]),
        Err(_) => {
            s.fill(0.0);
            r.fill(0.0);
        }
    }
    Status::from_result(&res)
}

fn ab09iy_fortran(p: &mut Problem) -> Status {
    let [dico, jobc, jobo, weight] = p.ints[..4] else { unreachable!() };
    let [mut alphac, mut alphao] = p.scalars[..2] else { unreachable!() };
    let (dico, jobc, jobo, weight) = (pick(&DICO, dico).1, pick(&GRAM, jobc).1, pick(&GRAM, jobo).1, pick(&WEIGHT, weight).1);
    let [a, b, c, av, bv, cv, dv, aw, bw, cw, dw, s, r] = &mut p.mats[..] else { unreachable!() };
    let (nn, nv, nw) = (a.nrows(), av.nrows(), aw.nrows());
    let (mut n, mut m, mut pp, mut nvi, mut pv, mut nwi, mut mw) =
        (dim(nn), dim(b.ncols()), dim(c.nrows()), dim(nv), dim(cv.nrows()), dim(nw), dim(bw.ncols()));
    let (mut scalec, mut scaleo, mut info) = (0.0, 0.0, 0);
    let mut ldwork = dim(work(nn + nv.max(nw) + 3 + b.ncols() + c.nrows()));
    let mut dwork = vec![0.0; ldwork as usize];
    let mut l = [ld(a), ld(b), ld(c), ld(av), ld(bv), ld(cv), ld(dv), ld(aw), ld(bw), ld(cw), ld(dw), ld(s), ld(r)];
    let [lda, ldb, ldc, ldav, ldbv, ldcv, lddv, ldaw, ldbw, ldcw, lddw, lds, ldr] = &mut l;
    unsafe {
        ffi::ab09iy_(
            &dico, &jobc, &jobo, &weight, &mut n, &mut m, &mut pp, &mut nvi, &mut pv, &mut nwi, &mut mw, &mut alphac,
            &mut alphao, a.as_ptr_mut(), lda, b.as_ptr_mut(), ldb, c.as_ptr_mut(), ldc, av.as_ptr_mut(), ldav,
            bv.as_ptr_mut(), ldbv, cv.as_ptr_mut(), ldcv, dv.as_ptr_mut(), lddv, aw.as_ptr_mut(), ldaw, bw.as_ptr_mut(),
            ldbw, cw.as_ptr_mut(), ldcw, dw.as_ptr_mut(), lddw, &mut scalec, &mut scaleo, s.as_ptr_mut(), lds,
            r.as_ptr_mut(), ldr, dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1, 1,
        );
    }
    if info == 0 {
        p.scalars.extend([scalec, scaleo]);
    } else {
        s.fill(0.0);
        r.fill(0.0);
    }
    Status::from_info(info)
}

/// |ALPHAC| > 1: Rust "ALPHAC", Fortran INFO = -12.
fn ab09iy_bad_alphac() -> Problem {
    Problem {
        mats: vec![
            ones(2, 2), ones(2, 1), ones(1, 2), ones(1, 1), ones(1, 1), ones(1, 1), ones(1, 1),
            ones(1, 1), ones(1, 1), ones(1, 1), ones(1, 1), ones(2, 2), ones(2, 2),
        ],
        scalars: vec![2.0, 0.0],
        ints: vec![0, 0, 0, 3],
    }
}
