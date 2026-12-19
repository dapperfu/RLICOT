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
    Case { name: "sb02oy", sizes: SB02_SIZES, illegal: &[sb02oy_bad_e as fn() -> Problem], make: sb02oy_make, rust: sb02oy_rust, fortran: sb02oy_fortran, tol_k: 32.0, ..Case::DEFAULT },
    Case { name: "sb02nd", sizes: SB02_SIZES, illegal: &[sb02nd_bad_x as fn() -> Problem], make: sb02nd_make, rust: sb02nd_rust, fortran: sb02nd_fortran, clean: sb02nd_clean, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "sb02od", sizes: SB02OD_SIZES, make: sb02od_make, rust: sb02od_rust, fortran: sb02od_fortran, clean: sb02od_clean, tol_k: 1e4, ..Case::DEFAULT },
];

/// QZ on a 2n pencil: keep the largest benchmark well under a second.
const SB02OD_SIZES: &[usize] = &[4, 16, 32, 64];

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
///
/// For DICO = 'D', HINV = 'I' the (1,2) block is masked: the Fortran loop 340 swaps each
/// pair of S(1:N, N+1:2N) twice, so it returns op(A)^-1 G with a negated diagonal instead
/// of the documented -G op(A)^-T, which the Rust port implements. The other blocks are compared.
fn sb02ru_clean(p: &mut Problem) {
    for m in &mut p.mats[..3] {
        m.fill(0.0);
    }
    if p.ints[0] == 1 && p.ints[1] == 1 {
        let n = p.mats[0].nrows();
        p.mats[3].as_mut().submatrix_mut(0, n, n, n).fill(0.0);
    }
}

/// G has 8 rows where 9 are needed: Rust "G", Fortran LDG < N (INFO = -9).
fn sb02ru_bad_g() -> Problem {
    Problem { mats: vec![ones(BAD_N, BAD_N), ones(SHORT, BAD_N), ones(BAD_N, BAD_N), Mat::zeros(2 * BAD_N, 2 * BAD_N)], scalars: vec![0.0, 0.0], ints: vec![0, 0, 0, 0] }
}

// ---- SB02OY: extended Riccati pencil. mats = [A, B, Q, R, L, E, AF, BF]; scalars = [rcond];
// ints = [type, dico, jobb, fact, uplo, jobl, jobe, m, p] ----

const PTYPE: [(sb02::ProblemType, u8); 2] = [(sb02::ProblemType::Optimal, b'O'), (sb02::ProblemType::Spectral, b'S')];
const JOBB: [(sb02::Jobb, u8); 2] = [(sb02::Jobb::B, b'B'), (sb02::Jobb::G, b'G')];
const FACT4: [(sb02::Fact, u8); 4] = [(sb02::Fact::None, b'N'), (sb02::Fact::C, b'C'), (sb02::Fact::D, b'D'), (sb02::Fact::Both, b'B')];

fn sb02oy_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut ints = modes(rng, &[2, 2, 2, 4, 2, 2, 2]);
    let (optc, jobb_b, fact) = (ints[0] == 0, ints[2] == 0, ints[3]);
    let (facq, facr) = (fact == 1 || fact == 3, fact >= 2);
    // Spectral problems with Q given use the leading m rows of Q as C, so m <= n.
    let m = (n / 2 + 1).min(n);
    // FACT = 'D' keeps p <= n: the Rust port rejects q.nrows() < p even when Q is not C (reported).
    let p = if !optc { m } else if fact == 2 { (n / 2 + 2).min(n) } else { n / 2 + 2 };
    ints.extend([m as i32, p as i32]);
    let b = if jobb_b { random_mat(rng, n, m) } else { random_mat(rng, n, n) };
    let q = if facq { random_mat(rng, p, n) } else { random_mat(rng, n, n) };
    let mut r = if facr { random_mat(rng, p, m) } else { random_mat(rng, m, m) };
    // A dominant diagonal keeps the compressed triangular factor away from the INFO = 1 threshold.
    for i in 0..m.min(r.nrows()) {
        r[(i, i)] += 3.0;
    }
    Problem {
        mats: vec![random_mat(rng, n, n), b, q, r, random_mat(rng, n, m), random_mat(rng, n, n), Mat::zeros(2 * n, 2 * n), Mat::zeros(2 * n, 2 * n)],
        scalars: vec![0.0],
        ints,
    }
}

fn sb02oy_rust(p: &mut Problem) -> Status {
    let i = p.ints.clone();
    let [a, b, q, r, l, e, af, bf] = &mut p.mats[..] else { unreachable!() };
    let jobb = pick(&JOBB, i[2]).0;
    let res = sb02::sb02oy(
        pick(&PTYPE, i[0]).0,
        pick(&DICO2, i[1]).0,
        jobb,
        pick(&FACT4, i[3]).0,
        pick(&UPLO, i[4]).0,
        a.as_ref(),
        b.as_ref(),
        q.as_ref(),
        (jobb == sb02::Jobb::B).then(|| r.as_ref()),
        (i[5] == 1).then(|| l.as_ref()),
        (i[6] == 1).then(|| e.as_ref()),
        0.0,
    );
    if let Ok(o) = &res {
        af.copy_from(&o.af);
        if let Some(x) = &o.bf {
            bf.copy_from(x);
        }
        p.scalars[0] = o.rcond.unwrap_or(0.0);
    }
    Status::from_result(&res)
}

fn sb02oy_fortran(p: &mut Problem) -> Status {
    let i = p.ints.clone();
    let [a, b, q, r, l, e, af, bf] = &mut p.mats[..] else { unreachable!() };
    let jobb_b = i[2] == 0;
    let n = a.nrows();
    let (m, pp) = (i[7] as usize, i[8] as usize);
    let nnm = 2 * n + if jobb_b { m } else { 0 };
    let mut afw = Mat::<f64>::zeros(nnm, nnm.max(1));
    let mut bfw = Mat::<f64>::zeros(nnm, (2 * n).max(1));
    let (mut nn, mut mm, mut pi) = (dim(n), dim(m), dim(pp));
    let (mut lda, mut ldb, mut ldq, mut ldr, mut ldl, mut lde, mut ldaf, mut ldbf) = (ld(a), ld(b), ld(q), ld(r), ld(l), ld(e), ld(&afw), ld(&bfw));
    let mut tol = 0.0;
    let mut iwork = vec![0i32; m + 1];
    let mut ldwork = dim(64 * (nnm + 3 * m + 1));
    let mut dwork = vec![0.0; ldwork as usize];
    let mut info = 0;
    let jobl = if i[5] == 1 { b'N' } else { b'Z' };
    let jobe = if i[6] == 1 { b'N' } else { b'I' };
    unsafe {
        ffi::sb02oy_(
            &pick(&PTYPE, i[0]).1, &pick(&DICO2, i[1]).1, &pick(&JOBB, i[2]).1, &pick(&FACT4, i[3]).1, &pick(&UPLO, i[4]).1, &jobl, &jobe,
            &mut nn, &mut mm, &mut pi, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, q.as_ptr_mut(), &mut ldq, r.as_ptr_mut(), &mut ldr,
            l.as_ptr_mut(), &mut ldl, e.as_ptr_mut(), &mut lde, afw.as_ptr_mut(), &mut ldaf, bfw.as_ptr_mut(), &mut ldbf, &mut tol,
            iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1, 1, 1, 1, 1,
        );
    }
    if info == 0 {
        af.copy_from(afw.as_ref().submatrix(0, 0, 2 * n, 2 * n));
        // BF is not referenced for DICO = 'C', JOBB = 'G', JOBE = 'I' (Rust returns None).
        if jobb_b || i[1] == 1 || i[6] == 1 {
            bf.copy_from(bfw.as_ref().submatrix(0, 0, 2 * n, 2 * n));
        }
        if jobb_b && n > 0 {
            p.scalars[0] = dwork[1];
        }
    }
    Status::from_info(info)
}

/// E has 8 rows where 9 are needed: Rust "E", Fortran LDE < N (INFO = -22).
fn sb02oy_bad_e() -> Problem {
    let n = BAD_N;
    Problem {
        mats: vec![ones(n, n), ones(n, n), ones(n, n), ones(1, 1), ones(n, 1), ones(SHORT, n), Mat::zeros(2 * n, 2 * n), Mat::zeros(2 * n, 2 * n)],
        scalars: vec![0.0],
        ints: vec![0, 0, 1, 0, 0, 0, 1, 1, 0],
    }
}

// ---- SB02ND: optimal feedback. mats = [A, B, R, L, X, F]; scalars = [rnorm, rcond];
// ints = [dico, fact, uplo, jobl, oufact1, oufact2, ipiv (m entries, LAPACK form)...] ----

const RFACT: [(sb02::RFact, u8); 4] = [(sb02::RFact::NotFactored, b'N'), (sb02::RFact::D, b'D'), (sb02::RFact::Cholesky, b'C'), (sb02::RFact::Indefinite, b'U')];

fn sb02nd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut ints = modes(rng, &[2, 4, 2, 2]);
    let discr = ints[0] == 1;
    if discr && ints[1] == 3 {
        ints[1] = 0; // FACT = 'U' is not available for DICO = 'D'.
    }
    let upper = ints[2] == 0;
    let m = n / 2 + 1;
    let p = m + 1;
    let mut rnorm = 0.0;
    let mut ipiv = vec![0i32; m];
    let r = match ints[1] {
        0 => {
            let w = random_mat(rng, m, m);
            let mut r = w.transpose() * &w;
            // Continuous time: one in three R is indefinite, which takes the UdU'/LdL' path.
            let shift = if !discr && rng.random_bool(0.33) { -(m as f64) * 0.5 } else { 1.0 };
            for i in 0..m {
                r[(i, i)] += shift;
            }
            r
        }
        1 => random_mat(rng, p, m),
        2 => Mat::from_fn(m, m, |i, j| {
            let (i, j) = if upper { (i, j) } else { (j, i) };
            if i == j { 1.0 + rng.random_range(0.0..1.0) } else if i < j { rng.random_range(-1.0..1.0) } else { 0.0 }
        }),
        _ => {
            let w = random_mat(rng, m, m);
            let mut r = &w + w.transpose();
            rnorm = (0..m).map(|j| (0..m).map(|i| r[(i, j)].abs()).sum::<f64>()).fold(0.0, f64::max);
            let uplo = if upper { Uplo::Upper } else { Uplo::Lower };
            let (pv, _) = rlicot::la::dsytrf::dsytrf(uplo, r.as_mut());
            ipiv = pv.iter().map(|&v| v as i32).collect();
            r
        }
    };
    ints.extend([0, 0]);
    ints.extend(ipiv);
    let z = random_mat(rng, n, n);
    let mut x = &z * z.transpose();
    for i in 0..n {
        x[(i, i)] += 1.0;
    }
    Problem {
        mats: vec![random_mat(rng, n, n), random_mat(rng, n, m), r, random_mat(rng, n, m), x, Mat::zeros(m, n)],
        scalars: vec![rnorm, 0.0],
        ints,
    }
}

fn sb02nd_rust(p: &mut Problem) -> Status {
    let i = p.ints.clone();
    let ipiv: Vec<isize> = i[6..].iter().map(|&v| v as isize).collect();
    let [a, b, r, l, x, f] = &mut p.mats[..] else { unreachable!() };
    let res = sb02::sb02nd(pick(&DICO2, i[0]).0, pick(&RFACT, i[1]).0, pick(&UPLO, i[2]).0, a.as_ref(), b.as_ref(), r.as_ref(), &ipiv, (i[3] == 1).then(|| l.as_ref()), x.as_mut(), p.scalars[0]);
    if let Ok(o) = &res {
        f.copy_from(&o.f);
        r.as_mut().submatrix_mut(0, 0, o.r.nrows(), o.r.ncols()).copy_from(&o.r);
        p.scalars[1] = o.rcond;
        p.ints[4] = if o.rfactor == sb02::RFactor::Cholesky { 1 } else { 2 };
        p.ints[5] = match o.xfactor {
            None => 0,
            Some(sb02::XFactor::Cholesky) => 1,
            Some(sb02::XFactor::Spectral) => 2,
        };
        if o.rfactor == sb02::RFactor::Indefinite {
            for (k, v) in o.ipiv.iter().enumerate() {
                p.ints[6 + k] = *v as i32;
            }
        }
    }
    Status::from_result(&res)
}

fn sb02nd_fortran(p: &mut Problem) -> Status {
    let i = p.ints.clone();
    let (dico, fact) = (pick(&DICO2, i[0]).1, pick(&RFACT, i[1]).1);
    let [a, b, r, l, x, f] = &mut p.mats[..] else { unreachable!() };
    let (n, m) = (b.nrows(), b.ncols());
    let (mut nn, mut mm, mut pp) = (dim(n), dim(m), dim(r.nrows()));
    let (mut lda, mut ldb, mut ldr, mut ldl, mut ldx, mut ldf) = (ld(a), ld(b), ld(r), ld(l), ld(x), ld(f));
    let mut ipiv: Vec<i32> = i[6..].to_vec();
    ipiv.push(0);
    let mut rnorm = p.scalars[0];
    let mut oufact = [0i32; 2];
    let mut iwork = vec![0i32; m + 1];
    let mut ldwork = dim(64 * (4 * n + 3 * m + 2));
    let mut dwork = vec![0.0; ldwork as usize];
    let mut info = 0;
    let jobl = if i[3] == 1 { b'N' } else { b'Z' };
    unsafe {
        ffi::sb02nd_(
            &dico, &fact, &pick(&UPLO, i[2]).1, &jobl, &mut nn, &mut mm, &mut pp, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, r.as_ptr_mut(), &mut ldr,
            ipiv.as_mut_ptr(), l.as_ptr_mut(), &mut ldl, x.as_ptr_mut(), &mut ldx, &mut rnorm, f.as_ptr_mut(), &mut ldf, oufact.as_mut_ptr(),
            iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1, 1,
        );
    }
    if info == 0 {
        p.scalars[1] = dwork[1];
    }
    if info == 0 && n > 0 && m > 0 {
        p.ints[4] = oufact[0];
        // OUFACT(2) is set only for DICO = 'D' with FACT = 'D' or 'C'.
        p.ints[5] = if dico == b'D' && (fact == b'D' || fact == b'C') { oufact[1] } else { 0 };
        if oufact[0] == 2 {
            p.ints[6..].copy_from_slice(&ipiv[..m]);
        }
    }
    Status::from_info(info)
}

/// Inputs A, B, L are not outputs (Fortran destroys B for DICO = 'D', FACT = 'D' or 'C');
/// only the `uplo` triangle of the M-by-M factor in R is defined.
fn sb02nd_clean(p: &mut Problem) {
    for k in [0, 1, 3] {
        p.mats[k].fill(0.0);
    }
    let upper = p.ints[2] == 0;
    let m = p.mats[5].nrows();
    let r = &mut p.mats[2];
    let mut top = r.as_ref().submatrix(0, 0, m.min(r.nrows()), m).to_owned();
    keep_triangle(&mut top, upper);
    *r = top;
    // OUFACT and R are not set on the Fortran quick return (N = 0); Rust reports Cholesky and a zero R.
    if p.mats[5].ncols() == 0 {
        p.ints[4] = 0;
        p.mats[2].fill(0.0);
    }
    // RCOND: the Rust dpocon/dsycon compute ||R^-1||_1 exactly while LAPACK estimates it,
    // so the values differ by the estimator's error (Rust is never above LAPACK).
    p.scalars[1] = 0.0;
}

// ---- SB02OD: Riccati equation by the generalized Schur method. mats = [A, B, Q, R, L, X];
// scalars = [rcondl, scale]; ints = [dico, jobb, fact, uplo, jobl, sort, m, p] ----
//
// Only X and the scalars that do not depend on the Schur basis are compared: the Rust
// port omits DGGES balancing (documented in sb02od), so S, T, U, the order of the
// eigenvalues within each half and the 1-norm estimate RCOND of U1 may legitimately differ.

const SORT: [(sb02::Sort, u8); 2] = [(sb02::Sort::Stable, b'S'), (sb02::Sort::Unstable, b'U')];

fn sb02od_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut ints = modes(rng, &[2, 2, 4, 2, 2, 2]);
    let (jobb_b, fact) = (ints[1] == 0, ints[2]);
    let (facq, facr) = (fact == 1 || fact == 3, fact >= 2);
    let m = n / 2 + 1;
    // FACT = 'D' uses p = m <= n because of the Rust SB02OY Q-row check (see sb02oy_make).
    let p = if fact == 2 { m } else if facr { m + 1 } else { n / 2 + 2 };
    ints.extend([m as i32, p as i32]);
    let mut a = random_mat(rng, n, n);
    if ints[0] == 1 {
        a = &a * (1.5 / (n.max(1) as f64).sqrt());
    }
    let bm = random_mat(rng, n, m);
    // G = B B' (R = I) for JOBB = 'G'.
    let b = if jobb_b { bm } else { &bm * bm.transpose() };
    // Q = C'C + I, or C itself (full column rank needs p >= n only for definiteness; detectability suffices).
    let q = if facq {
        random_mat(rng, p, n)
    } else {
        let c = random_mat(rng, n, n);
        let mut q = c.transpose() * &c;
        for i in 0..n {
            q[(i, i)] += 1.0;
        }
        q
    };
    let r = if facr {
        let mut d = random_mat(rng, p, m);
        for i in 0..m {
            d[(i, i)] += 3.0;
        }
        d
    } else {
        let w = random_mat(rng, m, m);
        let mut r = w.transpose() * &w;
        for i in 0..m {
            r[(i, i)] += 1.0;
        }
        r
    };
    // A small cross term keeps the weighting [Q L; L' R] positive semidefinite in most draws.
    let l = &random_mat(rng, n, m) * 0.05;
    Problem { mats: vec![a, b, q, r, l, Mat::zeros(n, n)], scalars: vec![0.0, 0.0], ints }
}

fn sb02od_rust(p: &mut Problem) -> Status {
    let i = p.ints.clone();
    let [a, b, q, r, l, x] = &mut p.mats[..] else { unreachable!() };
    let jobb_b = i[1] == 0;
    let res = sb02::sb02od(
        pick(&DICO2, i[0]).0,
        pick(&JOBB, i[1]).0,
        pick(&FACT4, i[2]).0,
        pick(&UPLO, i[3]).0,
        pick(&SORT, i[5]).0,
        a.as_ref(),
        b.as_ref(),
        q.as_ref(),
        jobb_b.then(|| r.as_ref()),
        (jobb_b && i[4] == 1).then(|| l.as_ref()),
        0.0,
    );
    if let Ok(o) = &res {
        x.copy_from(&o.x);
        if a.nrows() > 0 {
            p.scalars = vec![o.rcondl.unwrap_or(0.0), o.scale];
        }
    }
    Status::from_result(&res)
}

fn sb02od_fortran(p: &mut Problem) -> Status {
    let i = p.ints.clone();
    let [a, b, q, r, l, x] = &mut p.mats[..] else { unreachable!() };
    let jobb_b = i[1] == 0;
    let n = a.nrows();
    let (m, pp) = (i[6] as usize, i[7] as usize);
    let nnm = 2 * n + if jobb_b { m } else { 0 };
    let mut s = Mat::<f64>::zeros(nnm.max(1), nnm.max(1));
    let mut t = Mat::<f64>::zeros(nnm.max(1), (2 * n).max(1));
    let mut u = Mat::<f64>::zeros((2 * n).max(1), (2 * n).max(1));
    let (mut alfar, mut alfai, mut beta) = (vec![0.0; nnm + 1], vec![0.0; nnm + 1], vec![0.0; nnm + 1]);
    let (mut nn, mut mm, mut pi) = (dim(n), dim(m), dim(pp));
    let (mut lda, mut ldb, mut ldq, mut ldr, mut ldl, mut ldx, mut lds, mut ldt, mut ldu) = (ld(a), ld(b), ld(q), ld(r), ld(l), ld(x), ld(&s), ld(&t), ld(&u));
    let (mut rcond, mut tol, mut info) = (0.0, 0.0, 0);
    let mut iwork = vec![0i32; nnm + m + 1];
    let mut ldwork = dim(64 * (16 * n + 3 * m + 16));
    let mut dwork = vec![0.0; ldwork as usize];
    let mut bwork = vec![0i32; 2 * n + 1];
    let jobl = if i[4] == 1 { b'N' } else { b'Z' };
    unsafe {
        ffi::sb02od_(
            &pick(&DICO2, i[0]).1, &pick(&JOBB, i[1]).1, &pick(&FACT4, i[2]).1, &pick(&UPLO, i[3]).1, &jobl, &pick(&SORT, i[5]).1,
            &mut nn, &mut mm, &mut pi, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, q.as_ptr_mut(), &mut ldq, r.as_ptr_mut(), &mut ldr,
            l.as_ptr_mut(), &mut ldl, &mut rcond, x.as_ptr_mut(), &mut ldx, alfar.as_mut_ptr(), alfai.as_mut_ptr(), beta.as_mut_ptr(),
            s.as_ptr_mut(), &mut lds, t.as_ptr_mut(), &mut ldt, u.as_ptr_mut(), &mut ldu, &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(),
            &mut ldwork, bwork.as_mut_ptr(), &mut info, 1, 1, 1, 1, 1, 1,
        );
    }
    if info == 0 && n > 0 {
        p.scalars = vec![if jobb_b { dwork[1] } else { 0.0 }, dwork[2]];
    }
    Status::from_info(info)
}

/// Only X (mats[5]) is an output.
fn sb02od_clean(p: &mut Problem) {
    for k in 0..5 {
        p.mats[k].fill(0.0);
    }
}

/// X has 8 rows where 9 are needed: Rust "X", Fortran LDX < N (INFO = -18).
fn sb02nd_bad_x() -> Problem {
    let n = BAD_N;
    Problem {
        mats: vec![ones(n, n), ones(n, 2), ones(2, 2), ones(n, 2), ones(SHORT, n), Mat::zeros(2, n)],
        scalars: vec![0.0, 0.0],
        ints: vec![0, 0, 0, 0, 0, 0, 0, 0],
    }
}
