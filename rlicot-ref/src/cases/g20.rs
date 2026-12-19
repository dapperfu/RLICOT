//! Comparison cases for group g20: sb04px sb04py sb04qr sb04qu sb04qy sb04rv sb04rw sb04rx sb04ry.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use rlicot::s::sb04;

/// Purpose: Registry entries for the SB04P*, SB04Q* and SB04R* building blocks.
/// Reference: Req: SRS-VERIF-001, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
pub const CASES: &[Case] = &[
    Case { name: "sb04px", sizes: SCALAR_SIZES, make: sb04px_make, rust: sb04px_rust, fortran: sb04px_fortran, clean: sb04px_clean, ..Case::DEFAULT },
];

const ISGN: [i32; 2] = [1, -1];

/// Status for a routine whose Fortran INFO = 1 is a "perturbed" warning the port returns as a flag.
fn warn_status(perturbed: bool) -> Status {
    if perturbed { Status::Computation(1) } else { Status::Ok }
}

/// Random matrix scaled by `s`.
#[allow(dead_code)]
fn scaled(rng: &mut SmallRng, m: usize, n: usize, s: f64) -> Mat<f64> {
    let mut a = random_mat(rng, m, n);
    for j in 0..n {
        for i in 0..m {
            a[(i, j)] *= s;
        }
    }
    a
}

// ---- SB04PX: 1x1/2x2 op(TL) X op(TR) + isgn X = scale B. mats = [TL, TR, B, X]; ints = [tranl, tranr, isgn]; scalars = [scale, xnorm] ----

fn sb04px_make(_: usize, rng: &mut SmallRng) -> Problem {
    let (n1, n2) = (rng.random_range(1..=2), rng.random_range(1..=2));
    let mats = vec![random_mat(rng, n1, n1), random_mat(rng, n2, n2), random_mat(rng, n1, n2), Mat::zeros(n1, n2)];
    Problem { mats, scalars: vec![0.0, 0.0], ints: modes(rng, &[2, 2, 2]) }
}

fn sb04px_rust(p: &mut Problem) -> Status {
    let (tl, tr, isgn) = (p.ints[0] == 1, p.ints[1] == 1, ISGN[p.ints[2] as usize]);
    let [l, r, b, x] = mats_of(p) else { unreachable!() };
    let res = sb04::sb04px(tl, tr, isgn, l.as_ref(), r.as_ref(), b.as_ref(), x.as_mut());
    let st = Status::from_result(&res);
    if let Ok(o) = res {
        p.scalars = vec![o.scale, o.xnorm];
        return warn_status(o.perturbed);
    }
    st
}

fn sb04px_fortran(p: &mut Problem) -> Status {
    let (mut tl, mut tr, mut isgn) = (p.ints[0], p.ints[1], ISGN[p.ints[2] as usize]);
    let [l, r, b, x] = mats_of(p) else { unreachable!() };
    let (mut n1, mut n2) = (dim(l.nrows()), dim(r.nrows()));
    let (mut ldl, mut ldr, mut ldb, mut ldx) = (ld(l), ld(r), ld(b), ld(x));
    let (mut scale, mut xnorm, mut info) = (0.0, 0.0, 0);
    unsafe {
        ffi::sb04px_(&mut tl, &mut tr, &mut isgn, &mut n1, &mut n2, l.as_ptr_mut(), &mut ldl, r.as_ptr_mut(), &mut ldr,
            b.as_ptr_mut(), &mut ldb, &mut scale, x.as_ptr_mut(), &mut ldx, &mut xnorm, &mut info);
    }
    p.scalars = vec![scale, xnorm];
    Status::from_info(info)
}

/// Only X, SCALE and XNORM are outputs.
fn sb04px_clean(p: &mut Problem) {
    p.mats.drain(0..3);
}
