//! Comparison cases for group g17: sb02mw sb02nd sb02od sb02ou sb02ov sb02ow sb02ox sb02oy sb02ru.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use rlicot::s::sb02;

pub const CASES: &[Case] = &[
    Case { name: "sb02mw", sizes: SCALAR_SIZES, make: select_make, rust: sb02mw_rust, fortran: sb02mw_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "sb02ou", sizes: SCALAR_SIZES, make: select_make, rust: sb02ou_rust, fortran: sb02ou_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "sb02ov", sizes: SCALAR_SIZES, make: select_make, rust: sb02ov_rust, fortran: sb02ov_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "sb02ow", sizes: SCALAR_SIZES, make: select_make, rust: sb02ow_rust, fortran: sb02ow_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "sb02ox", sizes: SCALAR_SIZES, make: select_make, rust: sb02ox_rust, fortran: sb02ox_fortran, bitwise: true, ..Case::DEFAULT },
    Case { name: "sb02ru", sizes: SB02_SIZES, illegal: &[sb02ru_bad_g as fn() -> Problem], make: sb02ru_make, rust: sb02ru_rust, fortran: sb02ru_fortran, clean: sb02ru_clean, tol_k: 64.0, ..Case::DEFAULT },
];

/// Dense O(n^3) routines with several solves or a QZ step.
const SB02_SIZES: &[usize] = &[4, 16, 64, 128];

// ---- Eigenvalue selectors. scalars = [alphar, alphai, beta]; ints = [selected] ----

/// Pick from a small set of special values (0, +-1, ties on the unit circle) or a random one.
fn special(rng: &mut SmallRng) -> f64 {
    const V: [f64; 6] = [0.0, 1.0, -1.0, 0.6, -0.8, 2.0];
    if rng.random_bool(0.3) { V[rng.random_range(0..V.len())] } else { rng.random_range(-2.0..2.0) }
}

fn select_make(_: usize, rng: &mut SmallRng) -> Problem {
    Problem { scalars: vec![special(rng), special(rng), special(rng)], ints: vec![-1], ..Default::default() }
}

fn select_set(p: &mut Problem, v: bool) -> Status {
    p.ints[0] = v as i32;
    Status::Ok
}

fn sb02mw_rust(p: &mut Problem) -> Status {
    let v = sb02::sb02mw(p.scalars[0], p.scalars[1]);
    select_set(p, v)
}

fn sb02mw_fortran(p: &mut Problem) -> Status {
    let (mut r, mut i) = (p.scalars[0], p.scalars[1]);
    let v = unsafe { ffi::sb02mw_(&mut r, &mut i) } != 0;
    select_set(p, v)
}

macro_rules! selector3 {
    ($rust:ident, $fortran:ident, $f:ident, $ff:ident) => {
        fn $rust(p: &mut Problem) -> Status {
            let v = sb02::$f(p.scalars[0], p.scalars[1], p.scalars[2]);
            select_set(p, v)
        }
        fn $fortran(p: &mut Problem) -> Status {
            let [mut a, mut b, mut c] = p.scalars[..] else { unreachable!() };
            let v = unsafe { ffi::$ff(&mut a, &mut b, &mut c) } != 0;
            select_set(p, v)
        }
    };
}

selector3!(sb02ou_rust, sb02ou_fortran, sb02ou, sb02ou_);
selector3!(sb02ov_rust, sb02ov_fortran, sb02ov, sb02ov_);
selector3!(sb02ow_rust, sb02ow_fortran, sb02ow, sb02ow_);
selector3!(sb02ox_rust, sb02ox_fortran, sb02ox, sb02ox_);

// ---- SB02RU: Hamiltonian / symplectic matrix. mats = [A, G, Q, S]; scalars = [rcond, pivotg]; ints = [dico, hinv, trana, uplo] ----

const DICO2: [(Dico, u8); 2] = [(Dico::Continuous, b'C'), (Dico::Discrete, b'D')];
const HINV: [(sb02::Hinv, u8); 2] = [(sb02::Hinv::Direct, b'D'), (sb02::Hinv::Inverse, b'I')];

fn sb02ru_make(n: usize, rng: &mut SmallRng) -> Problem {
    // A diagonally dominant keeps A well conditioned for the discrete-time solves.
    let mut a = random_mat(rng, n, n);
    for i in 0..n {
        a[(i, i)] += 2.0 + n as f64 * 0.5;
    }
    Problem {
        mats: vec![a, random_mat(rng, n, n), random_mat(rng, n, n), Mat::zeros(2 * n, 2 * n)],
        scalars: vec![0.0, 0.0],
        ints: modes(rng, &[2, 2, 2, 2]),
    }
}

fn sb02ru_rust(p: &mut Problem) -> Status {
    let (dico, hinv, trana, uplo) = (pick(&DICO2, p.ints[0]).0, pick(&HINV, p.ints[1]).0, pick(&TRANS, p.ints[2]).0, pick(&UPLO, p.ints[3]).0);
    let [a, g, q, s] = &mut p.mats[..] else { unreachable!() };
    let r = sb02::sb02ru(dico, hinv, trana, uplo, a.as_ref(), g.as_ref(), q.as_ref());
    if let Ok(o) = &r {
        s.copy_from(&o.s);
        p.scalars = vec![o.rcond.unwrap_or(0.0), o.pivotg.unwrap_or(0.0)];
    }
    Status::from_result(&r)
}

fn sb02ru_fortran(p: &mut Problem) -> Status {
    let (dico, hinv, trana, uplo) = (pick(&DICO2, p.ints[0]).1, pick(&HINV, p.ints[1]).1, pick(&TRANS, p.ints[2]).1, pick(&UPLO, p.ints[3]).1);
    let [a, g, q, s] = &mut p.mats[..] else { unreachable!() };
    let n = a.ncols();
    let (mut nn, mut lda, mut ldg, mut ldq, mut lds, mut info) = (dim(n), ld(a), ld(g), ld(q), ld(s), 0);
    let mut iwork = vec![0i32; 2 * n + 1];
    let mut ldwork = dim((6 * n).max(2) + 64 * n);
    let mut dwork = vec![0.0; ldwork as usize];
    unsafe {
        ffi::sb02ru_(&dico, &hinv, &trana, &uplo, &mut nn, a.as_ptr_mut(), &mut lda, g.as_ptr_mut(), &mut ldg, q.as_ptr_mut(), &mut ldq, s.as_ptr_mut(), &mut lds, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1, 1);
    }
    if info == 0 && dico == b'D' {
        p.scalars = vec![dwork[0], dwork[1]];
    }
    Status::from_info(info)
}

/// Only S and the discrete-time condition estimates are outputs; Fortran also symmetrises G and Q in place.
fn sb02ru_clean(p: &mut Problem) {
    for m in &mut p.mats[..3] {
        m.fill(0.0);
    }
}

/// G has 8 rows where 9 are needed: Rust "G", Fortran LDG < N (INFO = -9).
fn sb02ru_bad_g() -> Problem {
    Problem { mats: vec![ones(BAD_N, BAD_N), ones(SHORT, BAD_N), ones(BAD_N, BAD_N), Mat::zeros(2 * BAD_N, 2 * BAD_N)], scalars: vec![0.0, 0.0], ints: vec![0, 0, 0, 0] }
}
