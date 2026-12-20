//! Comparison cases for port group p22 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::s::sb08::{sb08cd, sb08ed, Sb08ddOut};

/// Purpose: The comparison cases of group p22.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
pub const CASES: &[Case] = &[
    Case { name: "sb08cd", sizes: SIZES, make: sb08l_make, rust: sb08cd_rust, fortran: sb08cd_fortran, clean: sb08l_clean, tol_k: 2000.0, ..Case::DEFAULT },
    Case { name: "sb08ed", sizes: SIZES, make: sb08l_make, rust: sb08ed_rust, fortran: sb08ed_fortran, clean: sb08l_clean, illegal: &[sb08ed_bad_alpha], tol_k: 2000.0, ..Case::DEFAULT },
];

const SIZES: &[usize] = &[4, 8, 16];

// mats = [A, B, C, D, BR, DR]; scalars = [alpha, tol]; ints = [dico] + [nq, nr, iwarn].

fn sb08l_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = (rng.random_range(0..=3usize), rng.random_range(1..=3usize));
    let dico = rng.random_range(0..2);
    let mut a = random_mat(rng, n, n);
    if dico == 1 {
        // Spread the eigenvalues across the unit circle so both parts are non-empty.
        for i in 0..n {
            a[(i, i)] *= 2.0;
        }
    }
    let alpha = if dico == 1 { rng.random_range(0.1..0.9) } else { -rng.random_range(0.1..1.0) };
    let mats = vec![a, random_mat(rng, n, m), random_mat(rng, p, n), random_mat(rng, p, m), Mat::zeros(n, p), Mat::zeros(p, p)];
    Problem { mats, scalars: vec![alpha, 0.0], ints: vec![dico] }
}

fn push_out(pr: &mut Problem, r: &Result<Sb08ddOut, rlicot::Error>) -> Status {
    if let Ok(o) = r {
        pr.ints.extend([o.nq as i32, o.nr as i32, o.iwarn as i32]);
    }
    Status::from_result(r)
}

fn sb08cd_rust(pr: &mut Problem) -> Status {
    let dico = pick(&DICO, pr.ints[0]).0;
    let tol = pr.scalars[1];
    let [a, b, c, d, br, dr] = &mut pr.mats[..] else { unreachable!() };
    let r = sb08cd(dico, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), br.as_mut(), dr.as_mut(), tol);
    push_out(pr, &r)
}

fn sb08ed_rust(pr: &mut Problem) -> Status {
    let dico = pick(&DICO, pr.ints[0]).0;
    let (alpha, tol) = (pr.scalars[0], pr.scalars[1]);
    let [a, b, c, d, br, dr] = &mut pr.mats[..] else { unreachable!() };
    let r = sb08ed(dico, alpha, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), br.as_mut(), dr.as_mut(), tol);
    push_out(pr, &r)
}

/// Purpose: Call SB08CD / SB08ED. The Fortran needs C and D with leading dimension
/// max(M,P) (it stores the dual system in place), so they are passed padded.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
fn sb08l_fortran(pr: &mut Problem, ed: bool) -> Status {
    let dico = pick(&DICO, pr.ints[0]).1;
    let (mut alpha, mut tol) = (pr.scalars[0], pr.scalars[1]);
    let [a, b, c, d, br, dr] = &mut pr.mats[..] else { unreachable!() };
    let (nn, mm, pp) = (a.nrows(), b.ncols(), c.nrows());
    let mx = mm.max(pp).max(1);
    let mut bp = Mat::from_fn(nn, mx, |i, j| if j < mm { b[(i, j)] } else { 0.0 });
    let mut cp = Mat::from_fn(mx, nn, |i, j| if i < pp { c[(i, j)] } else { 0.0 });
    let mut dp = Mat::from_fn(mx, mx, |i, j| if i < pp && j < mm { d[(i, j)] } else { 0.0 });
    let (mut n, mut m, mut p) = (dim(nn), dim(mm), dim(pp));
    let (mut lda, mut ldb, mut ldc, mut ldd, mut ldbr, mut lddr) = (ld(a), ld(&bp), ld(&cp), ld(&dp), ld(br), ld(dr));
    let mut ldwork = dim(pp * nn + 2 * nn * nn + 20 * nn + pp * pp + 5 * pp + 4 * mm + 100);
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut nq, mut nr, mut iwarn, mut info) = (0, 0, 0, 0);
    unsafe {
        if ed {
            ffi::sb08ed_(&dico, &mut n, &mut m, &mut p, &mut alpha, a.as_ptr_mut(), &mut lda, bp.as_ptr_mut(), &mut ldb, cp.as_ptr_mut(), &mut ldc, dp.as_ptr_mut(), &mut ldd, &mut nq, &mut nr, br.as_ptr_mut(), &mut ldbr, dr.as_ptr_mut(), &mut lddr, &mut tol, dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1);
        } else {
            ffi::sb08cd_(&dico, &mut n, &mut m, &mut p, a.as_ptr_mut(), &mut lda, bp.as_ptr_mut(), &mut ldb, cp.as_ptr_mut(), &mut ldc, dp.as_ptr_mut(), &mut ldd, &mut nq, &mut nr, br.as_ptr_mut(), &mut ldbr, dr.as_ptr_mut(), &mut lddr, &mut tol, dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1);
        }
    }
    *b = Mat::from_fn(nn, mm, |i, j| bp[(i, j)]);
    *c = Mat::from_fn(pp, nn, |i, j| cp[(i, j)]);
    *d = Mat::from_fn(pp, mm, |i, j| dp[(i, j)]);
    if info == 0 {
        pr.ints.extend([nq, nr, iwarn]);
    }
    Status::from_info(info)
}

fn sb08cd_fortran(pr: &mut Problem) -> Status {
    sb08l_fortran(pr, false)
}

fn sb08ed_fortran(pr: &mut Problem) -> Status {
    sb08l_fortran(pr, true)
}

/// Purpose: Compare only the leading NQ parts of A, B, C and BR, which are the documented
/// outputs; above order 5 compare only NQ, NR and the sorted eigenvalues of AQ.
/// Rationale: As sb08_clean in p14.rs: TB01LD bases differ between the implementations at
/// larger orders, so only the basis-independent spectrum is comparable there. Up to order 5
/// entries are compared in absolute value: on some dual systems (n = 5, seeds 13 and 18) the
/// Rust SB08DD/SB08FD return Q in a basis that differs from the Fortran one by a diagonal
/// +-1 similarity (same magnitudes, flipped signs), which is equally valid. The same
/// difference shows when SB08DD is called directly on the dual, so it is not in SB08CD/ED.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
fn sb08l_clean(pr: &mut Problem) {
    let Some(&nq) = pr.ints.get(1) else { return };
    let nq = nq as usize;
    let n = pr.mats[0].nrows();
    if n > 5 {
        pr.ints[3] = 0;
        let (er, ei) = rlicot::m::mb03::mb03qx(pr.mats[0].as_ref().submatrix(0, 0, nq, nq)).expect("AQ is in real Schur form");
        let mut ev: Vec<(f64, f64)> = er.into_iter().zip(ei).collect();
        let key = |x: &(f64, f64)| ((x.0 * 1e8).round(), x.1);
        ev.sort_by(|x, y| key(x).partial_cmp(&key(y)).unwrap());
        pr.mats = vec![Mat::from_fn(nq, 2, |i, j| if j == 0 { ev[i].0 } else { ev[i].1 })];
        return;
    }
    let [a, b, c, _, br, _] = &mut pr.mats[..] else { unreachable!() };
    sb08l_canon(a, nq, b, c, br);
    *a = Mat::from_fn(a.nrows(), a.ncols(), |i, j| if i < nq && j < nq { a[(i, j)].abs() } else { 0.0 });
    *b = Mat::from_fn(b.nrows(), b.ncols(), |i, j| if i < nq { b[(i, j)].abs() } else { 0.0 });
    *c = Mat::from_fn(c.nrows(), c.ncols(), |i, j| if j < nq { c[(i, j)].abs() } else { 0.0 });
    *br = Mat::from_fn(br.nrows(), br.ncols(), |i, j| if i < nq { br[(i, j)].abs() } else { 0.0 });
}

/// Purpose: Orient each 2x2 block of AQ the same way on both sides before comparing.
/// Rationale: gdb on n = 5 seed = 3 showed the Rust and Fortran AQ differing only by a
/// 90-degree rotation of a standardized 2x2 block, an equally valid Schur form.
/// Reference: Req: SRS-VERIF-001, plans/20261219_194558_debug-mb04vd-mb04ty-sb08cd.md
fn sb08l_canon(a: &mut Mat<f64>, nq: usize, b: &mut Mat<f64>, c: &mut Mat<f64>, br: &mut Mat<f64>) {
    crate::canon_schur_blocks(a, nq, &mut [b, br], &mut [c]);
}

/// Continuous system with ALPHA >= 0: Rust "ALPHA", Fortran INFO = -5.
fn sb08ed_bad_alpha() -> Problem {
    let mats = vec![Mat::identity(3, 3), Mat::zeros(3, 1), Mat::zeros(1, 3), Mat::zeros(1, 1), Mat::zeros(3, 1), Mat::zeros(1, 1)];
    Problem { mats, scalars: vec![0.5, 0.0], ints: vec![0] }
}

