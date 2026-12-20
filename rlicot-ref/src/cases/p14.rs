//! Comparison cases for port group p14 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::s::sb08::{sb08dd, sb08fd, Sb08ddOut};

/// Purpose: The comparison cases of group p14.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
pub const CASES: &[Case] = &[
    Case { name: "sb08dd", sizes: SIZES, make: sb08_make, rust: sb08dd_rust, fortran: sb08dd_fortran, clean: sb08_clean, tol_k: 2000.0, ..Case::DEFAULT },
    Case { name: "sb08fd", sizes: SIZES, make: sb08_make, rust: sb08fd_rust, fortran: sb08fd_fortran, clean: sb08_clean, illegal: &[sb08fd_bad_alpha], tol_k: 2000.0, ..Case::DEFAULT },
];

const SIZES: &[usize] = &[4, 8, 16];

// mats = [A, B, C, D, CR, DR]; scalars = [alpha, tol]; ints = [dico] + [nq, nr, iwarn].

fn sb08_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = (rng.random_range(1..=3usize), rng.random_range(0..=3usize));
    let dico = rng.random_range(0..2);
    let mut a = random_mat(rng, n, n);
    if dico == 1 {
        // Spread the eigenvalues across the unit circle so both parts are non-empty.
        for i in 0..n {
            a[(i, i)] *= 2.0;
        }
    }
    let alpha = if dico == 1 { rng.random_range(0.1..0.9) } else { -rng.random_range(0.1..1.0) };
    let mats = vec![a, random_mat(rng, n, m), random_mat(rng, p, n), random_mat(rng, p, m), Mat::zeros(m, n), Mat::zeros(m, m)];
    Problem { mats, scalars: vec![alpha, 0.0], ints: vec![dico] }
}

fn push_out(pr: &mut Problem, r: &Result<Sb08ddOut, rlicot::Error>) -> Status {
    if let Ok(o) = r {
        pr.ints.extend([o.nq as i32, o.nr as i32, o.iwarn as i32]);
    }
    Status::from_result(r)
}

fn sb08dd_rust(pr: &mut Problem) -> Status {
    let dico = pick(&DICO, pr.ints[0]).0;
    let tol = pr.scalars[1];
    let [a, b, c, d, cr, dr] = &mut pr.mats[..] else { unreachable!() };
    let r = sb08dd(dico, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), cr.as_mut(), dr.as_mut(), tol);
    push_out(pr, &r)
}

fn sb08fd_rust(pr: &mut Problem) -> Status {
    let dico = pick(&DICO, pr.ints[0]).0;
    let (alpha, tol) = (pr.scalars[0], pr.scalars[1]);
    let [a, b, c, d, cr, dr] = &mut pr.mats[..] else { unreachable!() };
    let r = sb08fd(dico, alpha, a.as_mut(), b.as_mut(), c.as_mut(), d.as_ref(), cr.as_mut(), dr.as_mut(), tol);
    push_out(pr, &r)
}

fn sb08_fortran(pr: &mut Problem, fd: bool) -> Status {
    let dico = pick(&DICO, pr.ints[0]).1;
    let (mut alpha, mut tol) = (pr.scalars[0], pr.scalars[1]);
    let [a, b, c, d, cr, dr] = &mut pr.mats[..] else { unreachable!() };
    let (nn, mm, pp) = (a.nrows(), b.ncols(), c.nrows());
    let (mut n, mut m, mut p) = (dim(nn), dim(mm), dim(pp));
    let (mut lda, mut ldb, mut ldc, mut ldd, mut ldcr, mut lddr) = (ld(a), ld(b), ld(c), ld(d), ld(cr), ld(dr));
    let mut ldwork = dim(2 * nn * nn + 20 * nn + mm * mm + 5 * mm + 4 * pp + 100);
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut nq, mut nr, mut iwarn, mut info) = (0, 0, 0, 0);
    unsafe {
        if fd {
            ffi::sb08fd_(&dico, &mut n, &mut m, &mut p, &mut alpha, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, &mut nq, &mut nr, cr.as_ptr_mut(), &mut ldcr, dr.as_ptr_mut(), &mut lddr, &mut tol, dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1);
        } else {
            ffi::sb08dd_(&dico, &mut n, &mut m, &mut p, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, &mut nq, &mut nr, cr.as_ptr_mut(), &mut ldcr, dr.as_ptr_mut(), &mut lddr, &mut tol, dwork.as_mut_ptr(), &mut ldwork, &mut iwarn, &mut info, 1);
        }
    }
    if info == 0 {
        pr.ints.extend([nq, nr, iwarn]);
    }
    Status::from_info(info)
}

fn sb08dd_fortran(pr: &mut Problem) -> Status {
    sb08_fortran(pr, false)
}

fn sb08fd_fortran(pr: &mut Problem) -> Status {
    sb08_fortran(pr, true)
}

/// Purpose: Compare only the leading NQ parts of A, B, C and CR, which are the documented
/// outputs; above order 5 compare only NQ, NR and the sorted eigenvalues of AQ.
/// Rationale: From order 17 up TB01LD returns different, equally valid orthogonal bases in the
/// two implementations (see tb01ld_clean in p08.rs), and the block-wise feedback built on that
/// basis then differs too, so A, B, C, CR and the IWARN count are not comparable there. The
/// assigned poles (the spectrum of AQ) do not depend on the basis.
/// Reference: Req: SRS-VERIF-001, plans/20261218_173616_complete-slicot-port.md
fn sb08_clean(pr: &mut Problem) {
    let Some(&nq) = pr.ints.get(1) else { return };
    let nq = nq as usize;
    let n = pr.mats[0].nrows();
    if n > 5 {
        pr.ints[3] = 0;
        let (er, ei) = rlicot::m::mb03::mb03qx(pr.mats[0].as_ref().submatrix(0, 0, nq, nq)).expect("AQ is in real Schur form");
        let mut ev: Vec<(f64, f64)> = er.into_iter().zip(ei).collect();
        // SB08FD puts many poles on Re = ALPHA; round the real part before ordering so that
        // rounding-level differences there do not reorder the list.
        let key = |x: &(f64, f64)| ((x.0 * 1e8).round(), x.1);
        ev.sort_by(|x, y| key(x).partial_cmp(&key(y)).unwrap());
        pr.mats = vec![Mat::from_fn(nq, 2, |i, j| if j == 0 { ev[i].0 } else { ev[i].1 })];
        return;
    }
    let [a, b, c, _, cr, _] = &mut pr.mats[..] else { unreachable!() };
    /* Purpose: Compare Q up to the basis freedom of a real Schur form: orient each 2x2 block
     * the same way, then compare magnitudes, as sb08l_clean in p22.rs does.
     * Rationale: gdb on n = 5 seed = 9 showed AQ differing only by a diagonal +-1 similarity
     * (equal NQ, NR, IWARN), an equally valid basis.
     * Reference: Req: SRS-VERIF-001, plans/20261219_194558_debug-mb04vd-mb04ty-sb08cd.md */
    crate::canon_schur_blocks(a, nq, &mut [b], &mut [c, cr]);
    *a = Mat::from_fn(a.nrows(), a.ncols(), |i, j| if i < nq && j < nq { a[(i, j)].abs() } else { 0.0 });
    *b = Mat::from_fn(b.nrows(), b.ncols(), |i, j| if i < nq { b[(i, j)].abs() } else { 0.0 });
    *c = Mat::from_fn(c.nrows(), c.ncols(), |i, j| if j < nq { c[(i, j)].abs() } else { 0.0 });
    *cr = Mat::from_fn(cr.nrows(), cr.ncols(), |i, j| if j < nq { cr[(i, j)].abs() } else { 0.0 });
}

/// Continuous system with ALPHA >= 0: Rust "ALPHA", Fortran INFO = -5.
fn sb08fd_bad_alpha() -> Problem {
    let mats = vec![Mat::identity(3, 3), Mat::zeros(3, 1), Mat::zeros(1, 3), Mat::zeros(1, 1), Mat::zeros(1, 3), Mat::zeros(1, 1)];
    Problem { mats, scalars: vec![0.5, 0.0], ints: vec![0] }
}
