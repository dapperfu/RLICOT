//! Comparison cases for group g03: ab13cd ab13dd ab13dx ab13ed ab13fd ab13md ag07bd ag08bd ag08by.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use faer::c64;
use rlicot::a::{ab13, ag07, ag08};

/// Iterative norm and zero computations are O(n^3) per iteration.
const ITER_SIZES: &[usize] = &[4, 16, 32, 64];
/// AB13MD works with n^2 m sized complex workspaces and many inner iterations.
const MU_SIZES: &[usize] = &[4, 8, 16];

/// Purpose: Every g03 case.
/// Reference: Req: SRS-VERIF-001, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
/// Reference: Req: SRS-VERIF-002, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
pub const CASES: &[Case] = &[
    Case { name: "ag07bd", make: ag07bd_make, rust: ag07bd_rust, fortran: ag07bd_fortran, bitwise: true, tol_k: 0.0, illegal: &[ag07bd_bad_b as fn() -> Problem], ..Case::DEFAULT },
];

fn wsp(n: usize, m: usize, p: usize) -> usize {
    let k = n + m + p + 4;
    20 * k * k + 1000
}

fn zero_status_outputs(p: &mut Problem) {
    p.mats.clear();
}

// ---- AG07BD: inverse descriptor system. mats = [A, E, B, C, D] -> + [Ai, Ei, Bi, Ci, Di]; ints = [jobe (0 = G, 1 = I)] ----

fn ag07bd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = n / 2 + 1;
    Problem {
        mats: vec![random_mat(rng, n, n), random_mat(rng, n, n), random_mat(rng, n, m), random_mat(rng, m, n), random_mat(rng, m, m)],
        ints: vec![rng.random_range(0..2)],
        ..Default::default()
    }
}

fn ag07bd_bad_b() -> Problem {
    let (n, m) = (BAD_N, 2);
    Problem { mats: vec![ones(n, n), ones(n, n), ones(SHORT, m), ones(m, n), ones(m, m)], ints: vec![0], ..Default::default() }
}

fn ag07bd_rust(p: &mut Problem) -> Status {
    let [a, e, b, c, d] = &p.mats[..] else { unreachable!() };
    let e = (p.ints[0] == 0).then(|| e.as_ref());
    match ag07::ag07bd(a.as_ref(), e, b.as_ref(), c.as_ref(), d.as_ref()) {
        Ok(s) => {
            p.mats.extend([s.ai, s.ei, s.bi, s.ci, s.di]);
            Status::Ok
        }
        Err(err) => Status::from_result::<()>(&Err(err)),
    }
}

fn ag07bd_fortran(p: &mut Problem) -> Status {
    let (n, m) = (p.mats[0].nrows(), p.mats[4].nrows());
    let nm = n + m;
    let mut out = vec![Mat::zeros(nm, nm), Mat::zeros(nm, nm), Mat::zeros(nm, m), Mat::zeros(m, nm), Mat::zeros(m, m)];
    let jobe = if p.ints[0] == 0 { b'G' } else { b'I' };
    let [a, e, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let [ai, ei, bi, ci, di] = &mut out[..] else { unreachable!() };
    let (mut nn, mut mm, mut info) = (dim(n), dim(m), 0);
    let (mut lda, mut lde, mut ldb, mut ldc, mut ldd) = (ld(a), ld(e), ld(b), ld(c), ld(d));
    let (mut l1, mut l2, mut l3, mut l4, mut l5) = (ld(ai), ld(ei), ld(bi), ld(ci), ld(di));
    unsafe {
        ffi::ag07bd_(
            &jobe, &mut nn, &mut mm, a.as_ptr_mut(), &mut lda, e.as_ptr_mut(), &mut lde, b.as_ptr_mut(), &mut ldb,
            c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, ai.as_ptr_mut(), &mut l1, ei.as_ptr_mut(), &mut l2,
            bi.as_ptr_mut(), &mut l3, ci.as_ptr_mut(), &mut l4, di.as_ptr_mut(), &mut l5, &mut info, 1,
        );
    }
    p.mats.extend(out);
    Status::from_info(info)
}
