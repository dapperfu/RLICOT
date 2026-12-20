//! Comparison cases for group g15: nf01ad nf01ay nf01ba nf01be nf01bs nf01bu nf01bv nf01bw nf01bx nf01by nf01by_size.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use crate::{Case, Problem, SCALAR_SIZES, Status, dim, ffi, keep_triangle, ld, random_mat};
use faer::{ColMut, ColRef, Mat};
use rand::Rng;
use rand::rngs::SmallRng;
use rlicot::n::nf01;
use rlicot::types::Uplo;

/// O(m*n^2) routines (J'J, pivoted QR): keep the largest benchmark well under a second.
const QUAD_SIZES: &[usize] = &[8, 64, 256, 512];

pub const CASES: &[Case] = &[
    Case { name: "nf01ay", illegal: &[nf01ay_bad_ipar as fn() -> Problem, nf01ay_bad_wb], make: nf01ay_make, rust: nf01ay_rust, fortran: nf01ay_fortran, tol_k: 16.0, ..Case::DEFAULT },
    Case { name: "nf01ad", illegal: &[nf01ad_bad_x as fn() -> Problem], make: nf01ad_make, rust: nf01ad_rust, fortran: nf01ad_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "nf01by", illegal: &[nf01by_bad_wb as fn() -> Problem], make: nf01by_make, rust: nf01by_rust, fortran: nf01by_fortran, tol_k: 16.0, ..Case::DEFAULT },
    Case { name: "nf01by_size", sizes: SCALAR_SIZES, bitwise: true, make: nf01by_size_make, rust: nf01by_size_rust, fortran: nf01by_size_fortran, ..Case::DEFAULT },
    Case { name: "nf01ba", illegal: &[nf01ba_bad_x as fn() -> Problem], make: nf01ba_make, rust: nf01ba_rust, fortran: nf01ba_fortran, tol_k: 16.0, ..Case::DEFAULT },
    Case { name: "nf01be", illegal: &[nf01ba_bad_x as fn() -> Problem], make: nf01ba_make, rust: nf01be_rust, fortran: nf01be_fortran, tol_k: 16.0, ..Case::DEFAULT },
    Case { name: "nf01bv", sizes: QUAD_SIZES, illegal: &[nf01bv_bad_ipar as fn() -> Problem], make: nf01bv_make, rust: nf01bv_rust, fortran: nf01bv_fortran, clean: jtj_clean, ..Case::DEFAULT },
    Case { name: "nf01bu", sizes: QUAD_SIZES, illegal: &[nf01bu_bad_ipar as fn() -> Problem], make: nf01bu_make, rust: nf01bu_rust, fortran: nf01bu_fortran, clean: jtj_clean, ..Case::DEFAULT },
    Case { name: "nf01bw", illegal: &[nf01bw_bad_x as fn() -> Problem], make: nf01bw_make, rust: nf01bw_rust, fortran: nf01bw_fortran, ..Case::DEFAULT },
    Case { name: "nf01bx", make: nf01bx_make, rust: nf01bx_rust, fortran: nf01bx_fortran, ..Case::DEFAULT },
    Case { name: "nf01bs", sizes: &[8, 64, 256], illegal: &[nf01bs_bad_fnorm as fn() -> Problem], make: nf01bs_make, rust: nf01bs_rust, fortran: nf01bs_fortran, clean: nf01bs_clean, tol_k: 64.0, known_mismatch: Some("NF01BS: with ST = 0 and BSM = BSN (n=5 seed=16, IPAR = (0,2,2,2)) the Fortran R is wrong: a hand-computed pivoted QR of each 2x2 block gives R01 = 0.7086, |R11| = 0.2244 and R01 = -0.7912, |R11| = 0.1629, which the Rust returns, while the Fortran returns 1.1693, -1.0056 and zeros (checked with gdb, plans/20261219_211924_check-known-mismatches.md). The old (1,2,3,2) mismatch no longer occurs."), ..Case::DEFAULT },
];

fn col(m: &Mat<f64>) -> &[f64] {
    m.col_as_slice(0)
}

// ---- NF01AY: neural network outputs. mats = [WB (lwb x 1), Z (nsmp x nz), Y (nsmp x l)]; ints = [nn] ----

fn nf01ay_build(nsmp: usize, nz: usize, l: usize, nn: i32, lwb: usize, rng: &mut SmallRng) -> Problem {
    Problem {
        mats: vec![random_mat(rng, lwb, 1), random_mat(rng, nsmp, nz), Mat::zeros(nsmp, l)],
        ints: vec![nn],
        ..Default::default()
    }
}

fn nf01ay_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (nz, l, nn) = (rng.random_range(0..4), rng.random_range(0..3), rng.random_range(0..5usize));
    nf01ay_build(n, nz, l, nn as i32, (nn * (nz + 2) + 1) * l, rng)
}

fn nf01ay_bad_ipar() -> Problem {
    nf01ay_build(8, 2, 1, -1, 9, &mut crate::rng(1))
}

fn nf01ay_bad_wb() -> Problem {
    nf01ay_build(8, 2, 2, 2, 17, &mut crate::rng(2))
}

fn nf01ay_rust(p: &mut Problem) -> Status {
    let [wb, z, y] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&nf01::nf01ay(&p.ints, col(wb), z.as_ref(), y.as_mut()))
}

fn nf01ay_fortran(p: &mut Problem) -> Status {
    let [wb, z, y] = &mut p.mats[..] else { unreachable!() };
    let (mut nsmp, mut nz, mut l, mut lipar, mut lwb) = (dim(z.nrows()), dim(z.ncols()), dim(y.ncols()), 1, dim(wb.nrows()));
    let (mut ldz, mut ldy, mut info) = (ld(z), ld(y), 0);
    let nn = p.ints[0].max(0) as usize;
    let mut dwork = vec![0.0; 2 * nn + nn * z.nrows() + 1];
    let mut ldwork = dim(dwork.len());
    unsafe {
        ffi::nf01ay_(&mut nsmp, &mut nz, &mut l, p.ints.as_mut_ptr(), &mut lipar, wb.as_ptr_mut(), &mut lwb, z.as_ptr_mut(), &mut ldz, y.as_ptr_mut(), &mut ldy, dwork.as_mut_ptr(), &mut ldwork, &mut info);
    }
    Status::from_info(info)
}

// ---- NF01AD: Wiener system output. mats = [X (lx x 1), U (nsmp x m), Y (nsmp x l)]; ints = [n, nn] ----

fn nf01ad_build(nsmp: usize, m: usize, l: usize, n: usize, nn: usize, short: usize, rng: &mut SmallRng) -> Problem {
    let lx = (nn * (l + 2) + 1) * l + n * (m + l + 1) + l * m - short;
    Problem {
        mats: vec![random_mat(rng, lx, 1), random_mat(rng, nsmp, m), Mat::zeros(nsmp, l)],
        ints: vec![n as i32, nn as i32],
        ..Default::default()
    }
}

fn nf01ad_make(nsmp: usize, rng: &mut SmallRng) -> Problem {
    let (m, l, n, nn) = (rng.random_range(0..3), rng.random_range(0..3), rng.random_range(0..5), rng.random_range(0..4));
    nf01ad_build(nsmp, m, l, n, nn, 0, rng)
}

fn nf01ad_bad_x() -> Problem {
    nf01ad_build(8, 2, 2, 3, 2, 1, &mut crate::rng(3))
}

fn nf01ad_rust(p: &mut Problem) -> Status {
    let [x, u, y] = &mut p.mats[..] else { unreachable!() };
    let r = nf01::nf01ad(y.ncols(), p.ints[0] as usize, p.ints[1] as usize, col(x), u.as_ref());
    if let Ok(out) = &r {
        y.copy_from(out);
    }
    Status::from_result(&r)
}

fn nf01ad_fortran(p: &mut Problem) -> Status {
    let [x, u, y] = &mut p.mats[..] else { unreachable!() };
    let (n, nn) = (p.ints[0] as usize, p.ints[1] as usize);
    let (nsmp, m, l) = (u.nrows(), u.ncols(), y.ncols());
    let jw = if m > 0 { (n * (n + l)).max(n + m + l) } else { (n * (n + l)).max(l) };
    let mut dwork = vec![0.0; nsmp * l + (2 * nn).max((n + l) * (n + m) + 2 * n + jw) + 16];
    let (mut ldwork, mut info, mut lipar) = (dim(dwork.len()), 0, 2);
    let (mut nsmp, mut m, mut l, mut lx, mut ldu, mut ldy) = (dim(nsmp), dim(m), dim(l), dim(x.nrows()), ld(u), ld(y));
    unsafe {
        ffi::nf01ad_(&mut nsmp, &mut m, &mut l, p.ints.as_mut_ptr(), &mut lipar, x.as_ptr_mut(), &mut lx, u.as_ptr_mut(), &mut ldu, y.as_ptr_mut(), &mut ldy, dwork.as_mut_ptr(), &mut ldwork, &mut info);
    }
    Status::from_info(info)
}

// ---- NF01BY: Jacobian of the one-output network.
// mats = [WB (nwb x 1), Z (nsmp x nz), E (nsmp x 1), J (nsmp x nwb), JTE (nwb x 1)]; ints = [nn, cjte] ----

fn nf01by_build(nsmp: usize, nz: usize, nn: usize, lwb: usize, cjte: i32, rng: &mut SmallRng) -> Problem {
    let nwb = nn * (nz + 2) + 1;
    Problem {
        mats: vec![random_mat(rng, lwb, 1), random_mat(rng, nsmp, nz), random_mat(rng, nsmp, 1), Mat::zeros(nsmp, nwb), Mat::zeros(nwb, 1)],
        ints: vec![nn as i32, cjte],
        ..Default::default()
    }
}

fn nf01by_make(nsmp: usize, rng: &mut SmallRng) -> Problem {
    let (nz, nn) = (rng.random_range(0..4), rng.random_range(0..5));
    let cjte = rng.random_range(0..2);
    nf01by_build(nsmp, nz, nn, nn * (nz + 2) + 1, cjte, rng)
}

fn nf01by_bad_wb() -> Problem {
    nf01by_build(8, 2, 2, 8, 1, &mut crate::rng(4))
}

fn nf01by_rust(p: &mut Problem) -> Status {
    let [wb, z, e, j, jte] = &mut p.mats[..] else { unreachable!() };
    let e = (p.ints[1] == 1).then(|| e.col(0));
    let r = nf01::nf01by(p.ints[0] as usize, wb.col(0), z.as_ref(), e, j.as_mut());
    if let Ok(Some(v)) = &r {
        jte.col_mut(0).copy_from(v);
    }
    Status::from_result(&r)
}

fn nf01by_fortran(p: &mut Problem) -> Status {
    let cjte = if p.ints[1] == 1 { b'C' } else { b'N' };
    let [wb, z, e, j, jte] = &mut p.mats[..] else { unreachable!() };
    let (mut nsmp, mut nz, mut l, mut lipar, mut lwb) = (dim(z.nrows()), dim(z.ncols()), 1, 1, dim(wb.nrows()));
    let (mut ldz, mut ldj, mut ldwork, mut info) = (ld(z), ld(j), 1, 0);
    let mut ipar = [p.ints[0]];
    let mut dwork = [0.0];
    unsafe {
        ffi::nf01by_(&cjte, &mut nsmp, &mut nz, &mut l, ipar.as_mut_ptr(), &mut lipar, wb.as_ptr_mut(), &mut lwb, z.as_ptr_mut(), &mut ldz, e.as_ptr_mut(), j.as_ptr_mut(), &mut ldj, jte.as_ptr_mut(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1);
    }
    Status::from_info(info)
}

// ---- nf01by_size: the IPAR(1) < 0 query of NF01BY (returns LJ in IPAR(1) and LDJ).
// ints = [nsmp, nz, nn, lj, ldj] ----

fn nf01by_size_make(_: usize, rng: &mut SmallRng) -> Problem {
    // NN >= 1: the query is selected by IPAR(1) = -NN < 0.
    Problem { ints: vec![rng.random_range(0..200), rng.random_range(0..10), rng.random_range(1..20), -1, -1], ..Default::default() }
}

fn nf01by_size_rust(p: &mut Problem) -> Status {
    let (lj, ldj) = nf01::nf01by_size(p.ints[0] as usize, p.ints[1] as usize, p.ints[2] as usize);
    p.ints[3] = lj as i32;
    p.ints[4] = ldj as i32;
    Status::Ok
}

fn nf01by_size_fortran(p: &mut Problem) -> Status {
    let (mut nsmp, mut nz, mut l, mut lipar, mut lwb, mut ldz, mut ldj, mut ldwork, mut info) = (p.ints[0], p.ints[1], 1, 1, 1, 1, 1, 1, 0);
    let mut ipar = [-p.ints[2]];
    let mut d = [0.0; 4];
    unsafe {
        let x = d.as_mut_ptr();
        ffi::nf01by_(&b'N', &mut nsmp, &mut nz, &mut l, ipar.as_mut_ptr(), &mut lipar, x, &mut lwb, x, &mut ldz, x, x, &mut ldj, x, x, &mut ldwork, &mut info, 1);
    }
    p.ints[3] = ipar[0];
    p.ints[4] = ldj;
    Status::from_info(info)
}

// ---- NF01BA / NF01BE: FCN callbacks. mats = [Z (nsmp x nz), Y (nsmp x 1), X (lx x 1), E (nsmp x 1), J (nsmp x n), JTE (n x 1)];
// ints = [iflag, ipar(1..5), nfevl, ldj]; scalars = [dwork(1)].
// IPAR = [0, NZ, NN, 0, 0] on entry (NF01BA reads NZ = IPAR(2), NN = IPAR(3)); IFLAG = 3 overwrites it.
// IFLAG = 0 is not compared: the Fortran routine only prints the norm. ----

const BA_IFLAG: usize = 0;
const BA_IPAR: usize = 1;
const BA_NFEVL: usize = 6;
const BA_LDJ: usize = 7;

fn nf01ba_build(nsmp: usize, nz: usize, nn: usize, iflag: i32, short: usize, rng: &mut SmallRng) -> Problem {
    let n = nn * (nz + 2) + 1;
    Problem {
        mats: vec![
            random_mat(rng, nsmp, nz),
            random_mat(rng, nsmp, 1),
            random_mat(rng, n - short, 1),
            random_mat(rng, nsmp, 1),
            Mat::zeros(nsmp, n),
            Mat::zeros(n, 1),
        ],
        ints: vec![iflag, 0, nz as i32, nn as i32, 0, 0, -1, 0],
        scalars: vec![0.0],
    }
}

fn nf01ba_make(nsmp: usize, rng: &mut SmallRng) -> Problem {
    let (nz, nn, iflag) = (rng.random_range(0..4), rng.random_range(0..5), rng.random_range(1..4));
    // NSMP >= 1: with NSMP = 0 and IFLAG = 1 the Fortran passes LDY = NSMP = 0 to NF01AY and
    // fails with INFO = -11, while the port returns Ok (reported, not compared).
    nf01ba_build(nsmp.max(1), nz, nn, iflag, 0, rng)
}

/// IFLAG = 1 with X shorter than NN*(NZ+2)+1: NF01AY rejects LWB (INFO = -7), Rust rejects WB.
fn nf01ba_bad_x() -> Problem {
    nf01ba_build(8, 2, 2, 1, 1, &mut crate::rng(5))
}

fn nf01ba_rust(p: &mut Problem) -> Status {
    let nn = p.ints[BA_IPAR + 2] as usize;
    let [z, y, x, e, j, jte] = &mut p.mats[..] else { unreachable!() };
    let r = nf01::nf01ba(p.ints[BA_IFLAG], nn, z.as_ref(), y.col(0), col(x), e.col_as_slice_mut(0), j.as_mut());
    match &r {
        Ok(nf01::Nf01baOut::Errors { dwork1 }) => p.scalars[0] = *dwork1 as f64,
        Ok(nf01::Nf01baOut::Jacobian { jte: v, nfevl }) => {
            if let Some(v) = v {
                jte.col_mut(0).copy_from(v);
            }
            p.ints[BA_NFEVL] = *nfevl as i32;
        }
        Ok(nf01::Nf01baOut::Sizes { ldj, ipar }) => {
            p.ints[BA_LDJ] = *ldj as i32;
            for (k, v) in ipar.iter().enumerate() {
                p.ints[BA_IPAR + k] = *v as i32;
            }
        }
        _ => {}
    }
    Status::from_result(&r)
}

fn nf01be_rust(p: &mut Problem) -> Status {
    let nn = p.ints[BA_IPAR + 2] as usize;
    let [z, y, x, e, j, _] = &mut p.mats[..] else { unreachable!() };
    let r = nf01::nf01be(p.ints[BA_IFLAG], nn, z.as_ref(), y.col(0), col(x), e.col_as_slice_mut(0), j.as_mut());
    match &r {
        Ok(nf01::Nf01beOut::Errors { dwork1 }) => p.scalars[0] = *dwork1 as f64,
        Ok(nf01::Nf01beOut::Jacobian { nfevl }) => p.ints[BA_NFEVL] = *nfevl as i32,
        Ok(nf01::Nf01beOut::Sizes { ldj, ipar }) => {
            p.ints[BA_LDJ] = *ldj as i32;
            for (k, v) in ipar.iter().enumerate() {
                p.ints[BA_IPAR + k] = *v as i32;
            }
        }
        _ => {}
    }
    Status::from_result(&r)
}

fn nf01ba_fortran_common(p: &mut Problem, with_jte: bool) -> Status {
    let iflag = p.ints[BA_IFLAG];
    let [z, y, x, e, j, jte] = &mut p.mats[..] else { unreachable!() };
    let nn = p.ints[BA_IPAR + 2].max(0) as usize;
    let mut dwork = vec![0.0; 2 * nn + nn * z.nrows() + 1];
    let (mut ldwork, mut info, mut nfevl, mut iflag_m) = (dim(dwork.len()), 0, p.ints[BA_NFEVL], iflag);
    let (mut nsmp, mut n, mut lipar, mut ldz, mut ldy, mut ldj) = (dim(z.nrows()), dim(x.nrows()), 5, ld(z), ld(y), ld(j));
    let ipar = p.ints[BA_IPAR..BA_IPAR + 5].as_mut_ptr();
    unsafe {
        if with_jte {
            ffi::nf01ba_(&mut iflag_m, &mut nsmp, &mut n, ipar, &mut lipar, z.as_ptr_mut(), &mut ldz, y.as_ptr_mut(), &mut ldy, x.as_ptr_mut(), &mut nfevl, e.as_ptr_mut(), j.as_ptr_mut(), &mut ldj, jte.as_ptr_mut(), dwork.as_mut_ptr(), &mut ldwork, &mut info);
        } else {
            ffi::nf01be_(&mut iflag_m, &mut nsmp, &mut n, ipar, &mut lipar, z.as_ptr_mut(), &mut ldz, y.as_ptr_mut(), &mut ldy, x.as_ptr_mut(), &mut nfevl, e.as_ptr_mut(), j.as_ptr_mut(), &mut ldj, dwork.as_mut_ptr(), &mut ldwork, &mut info);
        }
    }
    p.ints[BA_NFEVL] = nfevl;
    if iflag == 3 {
        p.ints[BA_LDJ] = ldj;
    }
    p.scalars[0] = dwork[0];
    Status::from_info(info)
}

fn nf01ba_fortran(p: &mut Problem) -> Status {
    nf01ba_fortran_common(p, true)
}

fn nf01be_fortran(p: &mut Problem) -> Status {
    nf01ba_fortran_common(p, false)
}

// ---- NF01BV / NF01BU: J'J + c*I. mats = [J, JTJ (n x n, or n(n+1)/2 x 1 if packed)];
// ints = [stor, uplo, ipar...]; scalars = [c] ----

const STOR: [(nf01::Stor, u8); 2] = [(nf01::Stor::Full, b'F'), (nf01::Stor::Packed, b'P')];
const UPLO2: [(Uplo, u8); 2] = [(Uplo::Upper, b'U'), (Uplo::Lower, b'L')];

fn jtj_out(n: usize, stor: i32) -> Mat<f64> {
    if stor == 0 { Mat::zeros(n, n) } else { Mat::zeros(n * (n + 1) / 2, 1) }
}

fn store_jtj(r: &Result<nf01::Jtj, rlicot::Error>, out: &mut Mat<f64>) {
    match r {
        Ok(nf01::Jtj::Full(a)) => out.copy_from(a),
        Ok(nf01::Jtj::Packed(v)) => out.col_mut(0).copy_from(ColRef::from_slice(v)),
        Err(_) => {}
    }
}

/// Only the `uplo` triangle of a full JTJ is defined.
fn jtj_clean(p: &mut Problem) {
    if p.ints[0] == 0 {
        let upper = p.ints[1] == 0;
        keep_triangle(&mut p.mats[1], upper);
    }
}

fn jtj_fortran(p: &mut Problem, blocked: bool) -> Status {
    let (stor, uplo) = (STOR[p.ints[0] as usize].1, UPLO2[p.ints[1] as usize].1);
    let [j, jtj] = &mut p.mats[..] else { unreachable!() };
    let n = if blocked {
        let (st, bn, bsn) = (p.ints[2], p.ints[3], p.ints[5]);
        bn * bsn + st
    } else {
        dim(j.ncols())
    };
    let (mut n, mut lipar, mut ldpar, mut ldj, mut ldwork, mut info) = (n, if blocked { 4 } else { 1 }, 1, ld(j), 1, 0);
    // NF01BU's blocked full-storage path indexes JTJ linearly as if LDJTJ = N, so JTJ is
    // passed contiguous (LDJTJ = max(1, N)) and copied back.
    let full = p.ints[0] == 0;
    let nu = n.max(0) as usize;
    let mut buf = if full { vec![0.0; (nu * nu).max(1)] } else { jtj.col_as_slice(0).to_vec() };
    let mut ldjtj = if full { n.max(1) } else { 1 };
    let mut dwork = [0.0];
    let ipar = p.ints[2..].as_mut_ptr();
    unsafe {
        let f = if blocked { ffi::nf01bu_ } else { ffi::nf01bv_ };
        f(&stor, &uplo, &mut n, ipar, &mut lipar, p.scalars.as_mut_ptr(), &mut ldpar, j.as_ptr_mut(), &mut ldj, buf.as_mut_ptr(), &mut ldjtj, dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1);
    }
    if info != 0 {
        // Outputs are undefined on error.
    } else if full {
        let (r, c) = jtj.shape();
        for jj in 0..c {
            for i in 0..r {
                jtj[(i, jj)] = buf[i + jj * nu];
            }
        }
    } else {
        let len = jtj.nrows();
        jtj.col_as_slice_mut(0).copy_from_slice(&buf[..len]);
    }
    Status::from_info(info)
}

fn nf01bv_build(m: i32, rows: usize, n: usize, rng: &mut SmallRng) -> Problem {
    let stor = rng.random_range(0..2);
    Problem {
        mats: vec![random_mat(rng, rows, n), jtj_out(n, stor)],
        ints: vec![stor, rng.random_range(0..2), m],
        scalars: vec![if rng.random_bool(0.2) { 0.0 } else { rng.random_range(0.0..2.0) }],
    }
}

fn nf01bv_make(n: usize, rng: &mut SmallRng) -> Problem {
    // J has two spare rows: only the leading IPAR(1) rows are used.
    let m = if rng.random_bool(0.1) { 0 } else { n + rng.random_range(0..4) };
    nf01bv_build(m as i32, m + 2, n, rng)
}

fn nf01bv_bad_ipar() -> Problem {
    nf01bv_build(-1, 8, 4, &mut crate::rng(6))
}

fn nf01bv_rust(p: &mut Problem) -> Status {
    let (stor, uplo) = (STOR[p.ints[0] as usize].0, UPLO2[p.ints[1] as usize].0);
    let r = nf01::nf01bv(stor, uplo, &p.ints[2..], &p.scalars, p.mats[0].as_ref());
    store_jtj(&r, &mut p.mats[1]);
    Status::from_result(&r)
}

fn nf01bv_fortran(p: &mut Problem) -> Status {
    jtj_fortran(p, false)
}

/// Random block structure [ST, BN, BSM, BSN] with about `n` columns, BN*BSM >= N, and the
/// compressed Jacobian (NR x NC) it implies. For BN = 0, BSM = N (the row count NF01BS uses).
fn block_jacobian(n: usize, rng: &mut SmallRng) -> ([i32; 4], Mat<f64>) {
    let bn = rng.random_range(0..5usize);
    let (st, bsn) = if bn == 0 { (n, 0) } else { (rng.random_range(0..=n / 4 + 1), (n / bn).max(1)) };
    let nn = bn * bsn + st;
    let bsm = if bn == 0 { nn } else { bsn + st + rng.random_range(0..3) };
    let nr = if bn > 1 { bn * bsm } else { bsm };
    let nc = if bn <= 1 || bsn == 0 { nn } else { bsn + st };
    ([st, bn, bsm, bsn].map(|v| v as i32), random_mat(rng, nr, nc))
}

fn nf01bu_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (ipar, j) = block_jacobian(n, rng);
    let nn = (ipar[1] * ipar[3] + ipar[0]) as usize;
    let stor = rng.random_range(0..2);
    let mut ints = vec![stor, rng.random_range(0..2)];
    ints.extend(ipar);
    Problem { mats: vec![j, jtj_out(nn, stor)], ints, scalars: vec![if rng.random_bool(0.2) { 0.0 } else { rng.random_range(0.0..2.0) }] }
}

fn nf01bu_bad_ipar() -> Problem {
    let mut p = nf01bu_make(8, &mut crate::rng(7));
    p.ints[2] = -1;
    p
}

fn nf01bu_rust(p: &mut Problem) -> Status {
    let (stor, uplo) = (STOR[p.ints[0] as usize].0, UPLO2[p.ints[1] as usize].0);
    let r = nf01::nf01bu(stor, uplo, &p.ints[2..], &p.scalars, p.mats[0].as_ref());
    store_jtj(&r, &mut p.mats[1]);
    Status::from_result(&r)
}

fn nf01bu_fortran(p: &mut Problem) -> Status {
    jtj_fortran(p, true)
}

// ---- NF01BW / NF01BX: x := (J'J + c*I) x. mats = [J, X (n x 1)]; ints = ipar; scalars = [c] ----

fn nf01bw_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (ipar, j) = block_jacobian(n, rng);
    let nn = (ipar[1] * ipar[3] + ipar[0]) as usize;
    Problem { mats: vec![j, random_mat(rng, nn, 1)], ints: ipar.to_vec(), scalars: vec![rng.random_range(0.0..2.0)] }
}

/// X one entry longer than BN*BSN + ST: Fortran INFO = -1 (N), Rust rejects X.
fn nf01bw_bad_x() -> Problem {
    let mut p = nf01bw_make(8, &mut crate::rng(8));
    let len = p.mats[1].nrows() + 1;
    p.mats[1] = Mat::zeros(len, 1);
    p
}

fn nf01bw_rust(p: &mut Problem) -> Status {
    let [st, bn, bsm, bsn] = [p.ints[0], p.ints[1], p.ints[2], p.ints[3]].map(|v| v as usize);
    let [j, x] = &mut p.mats[..] else { unreachable!() };
    let x: ColMut<'_, f64> = x.col_mut(0);
    Status::from_result(&nf01::nf01bw(st, bn, bsm, bsn, p.scalars[0], j.as_ref(), x))
}

fn nf01bw_fortran(p: &mut Problem) -> Status {
    let [j, x] = &mut p.mats[..] else { unreachable!() };
    let mut dwork = vec![0.0; j.nrows() + 1];
    let (mut n, mut lipar, mut ldpar, mut ldj, mut incx, mut ldwork, mut info) = (dim(x.nrows()), 4, 1, ld(j), 1, dim(dwork.len()), 0);
    unsafe {
        ffi::nf01bw_(&mut n, p.ints.as_mut_ptr(), &mut lipar, p.scalars.as_mut_ptr(), &mut ldpar, j.as_ptr_mut(), &mut ldj, x.as_ptr_mut(), &mut incx, dwork.as_mut_ptr(), &mut ldwork, &mut info);
    }
    Status::from_info(info)
}

fn nf01bx_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = if rng.random_bool(0.1) { 0 } else { n + rng.random_range(0..4) };
    Problem { mats: vec![random_mat(rng, m, n), random_mat(rng, n, 1)], ints: vec![m as i32], scalars: vec![rng.random_range(0.0..2.0)] }
}

fn nf01bx_rust(p: &mut Problem) -> Status {
    let [j, x] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&nf01::nf01bx(p.scalars[0], j.as_ref(), x.col_mut(0)))
}

fn nf01bx_fortran(p: &mut Problem) -> Status {
    let [j, x] = &mut p.mats[..] else { unreachable!() };
    let mut dwork = vec![0.0; j.nrows() + 1];
    let (mut n, mut lipar, mut ldpar, mut ldj, mut incx, mut ldwork, mut info) = (dim(x.nrows()), 1, 1, ld(j), 1, dim(dwork.len()), 0);
    unsafe {
        ffi::nf01bx_(&mut n, p.ints.as_mut_ptr(), &mut lipar, p.scalars.as_mut_ptr(), &mut ldpar, j.as_ptr_mut(), &mut ldj, x.as_ptr_mut(), &mut incx, dwork.as_mut_ptr(), &mut ldwork, &mut info);
    }
    Status::from_info(info)
}

// ---- NF01BS: pivoted QR of the block Jacobian.
// mats = [J (NR x NC, input only), E (NR x 1), R (n x NC), JNORMS (n x 1)];
// scalars = [fnorm, gnorm]; ints = [st, bn, bsm, bsn, ipvt (1-based)...] ----

fn nf01bs_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (ipar, j) = block_jacobian(n, rng);
    let nn = (ipar[1] * ipar[3] + ipar[0]) as usize;
    let e = random_mat(rng, j.nrows(), 1);
    let fnorm = if rng.random_bool(0.1) { 0.0 } else { e.col(0).norm_l2() };
    let nc = j.ncols();
    let mut ints = ipar.to_vec();
    ints.extend(std::iter::repeat_n(0, nn));
    Problem { mats: vec![j, e, Mat::zeros(nn, nc), Mat::zeros(nn, 1)], scalars: vec![fnorm, 0.0], ints }
}

fn nf01bs_bad_fnorm() -> Problem {
    let mut p = nf01bs_make(8, &mut crate::rng(9));
    p.scalars[0] = -1.0;
    p
}

fn nf01bs_rust(p: &mut Problem) -> Status {
    let ipar = p.ints[..4].to_vec();
    let [j, e, r, jn] = &mut p.mats[..] else { unreachable!() };
    let res = nf01::nf01bs(&ipar, p.scalars[0], j.as_ref(), e.col_mut(0));
    if let Ok(o) = &res {
        r.copy_from(&o.r);
        jn.col_mut(0).copy_from(ColRef::from_slice(&o.jnorms));
        p.scalars[1] = o.gnorm;
        for (k, v) in o.ipvt.iter().enumerate() {
            p.ints[4 + k] = *v as i32 + 1;
        }
    }
    Status::from_result(&res)
}

fn nf01bs_fortran(p: &mut Problem) -> Status {
    let [st, bn, bsm, bsn] = [p.ints[0], p.ints[1], p.ints[2], p.ints[3]].map(|v| v.max(0) as usize);
    let n = bn * bsn + st;
    let jwork = if n == 0 {
        1
    } else if bn <= 1 || bsn == 0 {
        4 * n + 1
    } else {
        let mut w = bsn + (3 * bsn + 1).max(st);
        if bsm > bsn {
            w = w.max(4 * st + 1);
            if bsm < 2 * bsn {
                w = w.max((bsm - bsn) * (bn - 1));
            }
        }
        w
    };
    let [j, e, r, jn] = &mut p.mats[..] else { unreachable!() };
    let mut dwork = vec![0.0; jwork + 64 * (n + 1)];
    let (mut nn, mut lipar, mut ldj, mut ldwork, mut info) = (dim(n), 4, ld(j), dim(dwork.len()), 0);
    let (mut fnorm, mut gnorm) = (p.scalars[0], 0.0);
    let (ipar, ipvt) = p.ints.split_at_mut(4);
    unsafe {
        ffi::nf01bs_(&mut nn, ipar.as_mut_ptr(), &mut lipar, &mut fnorm, j.as_ptr_mut(), &mut ldj, e.as_ptr_mut(), jn.as_ptr_mut(), &mut gnorm, ipvt.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info);
    }
    if info == 0 {
        // R is returned in J with leading dimension LDJ = max(1, N).
        let ldr = ldj as usize;
        let ptr = j.as_ptr();
        for c in 0..r.ncols() {
            for i in 0..n {
                r[(i, c)] = unsafe { *ptr.add(i + c * ldr) };
            }
        }
        p.scalars[1] = gnorm;
    }
    Status::from_info(info)
}

/// Purpose: Compare only the parts of the NF01BS result that the routine determines.
/// Rationale: J is workspace on the Fortran side, and below the triangular blocks of R nothing
/// is defined. In the blocked case the row permutation Z of the trailing rows is an
/// implementation choice (Fortran swaps blocks when BSM >= 2*BSN, which does not keep their
/// order for BN > 2; the port concatenates them in order). The trailing e entries beyond N
/// therefore differ, and the last ST rows of R and e(NTHS+1:N) are fixed only up to sign
/// (Householder QR of row-permuted data). Those entries are dropped, and those rows are
/// normalised to a nonnegative R diagonal.
/// Reference: Req: SRS-VERIF-001, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
fn nf01bs_clean(p: &mut Problem) {
    let [st, bn, bsn] = [p.ints[0], p.ints[1], p.ints[3]].map(|v| v.max(0) as usize);
    let nths = bn * bsn;
    p.mats[0].fill(0.0);
    if bn <= 1 || bsn == 0 {
        keep_triangle(&mut p.mats[2], true);
        return;
    }
    let n = nths + st;
    let [_, e, r, _] = &mut p.mats[..] else { unreachable!() };
    for i in n..e.nrows() {
        e[(i, 0)] = 0.0;
    }
    for s in 0..st {
        if r[(nths + s, bsn + s)] < 0.0 {
            e[(nths + s, 0)] = -e[(nths + s, 0)];
            for c in 0..r.ncols() {
                r[(nths + s, c)] = -r[(nths + s, c)];
            }
        }
    }
    for c in 0..r.ncols() {
        for i in 0..r.nrows() {
            let below = if i < nths { c < bsn && i % bsn > c } else { c < bsn || i - nths > c - bsn };
            if below {
                r[(i, c)] = 0.0;
            }
        }
    }
}
