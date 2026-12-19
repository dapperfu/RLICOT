//! Comparison cases for port group p06 (routines ported in the 112-routine follow-up):
//! SB04MD, SB04OD, SB04PD, SB04QD, SB04RD.
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::s::sb04::{self, AbSchu, Sb04odJobd, Sb04odReduce, Sb04pdFact};

const SMALL: &[usize] = &[8, 64];

/// Upper (or lower, `upper = false`) quasi-triangular matrix: entries
/// `scale * U(-1,1)`, diagonal shifted by `shift`, with random 2x2 blocks.
fn quasi(rng: &mut SmallRng, n: usize, upper: bool, scale: f64, shift: f64) -> Mat<f64> {
    let mut t = Mat::from_fn(n, n, |i, j| if i <= j { scale * rng.random_range(-1.0..1.0) } else { 0.0 });
    let mut i = 0;
    while i < n {
        t[(i, i)] += shift;
        if i + 1 < n && rng.random_range(0..3) == 0 {
            t[(i + 1, i + 1)] += shift;
            // Opposite signs of the off-diagonals give a complex pair.
            let s = scale * rng.random_range(0.5..1.0);
            t[(i + 1, i)] = -s;
            t[(i, i + 1)] = s.max(t[(i, i + 1)].abs());
            i += 2;
        } else {
            i += 1;
        }
    }
    if upper { t } else { t.transpose().to_owned() }
}

/// Upper (or lower) Hessenberg matrix with entries `scale * U(-1,1)`.
fn hess(rng: &mut SmallRng, n: usize, upper: bool, scale: f64) -> Mat<f64> {
    let h = Mat::from_fn(n, n, |i, j| if i <= j + 1 { scale * rng.random_range(-1.0..1.0) } else { 0.0 });
    if upper { h } else { h.transpose().to_owned() }
}

/// Random orthogonal matrix (Q factor of a random matrix).
fn orth(rng: &mut SmallRng, n: usize) -> Mat<f64> {
    if n == 0 {
        return Mat::zeros(0, 0);
    }
    random_mat(rng, n, n).qr().compute_Q()
}

fn shifted(rng: &mut SmallRng, n: usize, scale: f64, shift: f64) -> Mat<f64> {
    let mut a = random_mat(rng, n, n);
    for i in 0..n {
        for j in 0..n {
            a[(i, j)] *= scale;
        }
        a[(i, i)] += shift;
    }
    a
}

fn computation_shift(r: Result<Mat<f64>, rlicot::Error>, z: &mut Mat<f64>) -> Status {
    let s = Status::from_result(&r);
    if let Ok(zz) = r {
        *z = zz;
    }
    s
}

// ---- SB04MD / SB04QD: AX + XB = C, X + AXB = C. mats = [A, B, C, Z] ----

fn md_make(n: usize, rng: &mut SmallRng, discrete: bool) -> Problem {
    let m = n.div_ceil(2) + n % 3;
    let (scale, shift) = if discrete {
        (1.0 / (2.0 * (n.max(m) as f64).sqrt() + 1.0), 0.0)
    } else {
        (1.0, (n.max(m) as f64).sqrt() + 1.0)
    };
    Problem {
        mats: vec![shifted(rng, n, scale, shift), shifted(rng, m, scale, shift), random_mat(rng, n, m), Mat::zeros(m, m)],
        ..Problem::default()
    }
}

fn md_rust(p: &mut Problem, discrete: bool) -> Status {
    let [a, b, c, z] = &mut p.mats[..] else { unreachable!() };
    let r = if discrete { sb04::sb04qd(a.as_mut(), b.as_mut(), c.as_mut()) } else { sb04::sb04md(a.as_mut(), b.as_mut(), c.as_mut()) };
    computation_shift(r, z)
}

fn md_fortran(p: &mut Problem, discrete: bool) -> Status {
    let [a, b, c, z] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m) = (dim(a.nrows()), dim(b.nrows()));
    let (mut lda, mut ldb, mut ldc, mut ldz) = (ld(a), ld(b), ld(c), ld(z));
    let (nn, mm) = (a.nrows(), b.nrows());
    let mut ldwork = dim((2 * nn * nn + 9 * nn).max(5 * mm).max(nn + mm).max(1) + nn * mm + nn);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut iwork = vec![0i32; 4 * nn.max(1)];
    let mut info = 0;
    let f = if discrete { ffi::sb04qd_ } else { ffi::sb04md_ };
    unsafe {
        f(
            &mut n,
            &mut m,
            a.as_ptr_mut(),
            &mut lda,
            b.as_ptr_mut(),
            &mut ldb,
            c.as_ptr_mut(),
            &mut ldc,
            z.as_ptr_mut(),
            &mut ldz,
            iwork.as_mut_ptr(),
            dwork.as_mut_ptr(),
            &mut ldwork,
            &mut info,
        );
    }
    Status::from_info(info)
}

/// The real Schur form of B' and its vectors Z come from `rlicot::la::dgees`,
/// whose QR iteration does not reproduce LAPACK DGEES's deflation order on
/// every input (eigenvalues, hence blocks, come out in another order), so
/// B and Z are not compared; the solution X = C is basis independent.
fn md_clean(p: &mut Problem) {
    p.mats[1].fill(0.0);
    p.mats[3].fill(0.0);
}

/// C with no rows: Rust rejects the shape, Fortran rejects LDC = 1 < N.
fn md_bad_c() -> Problem {
    Problem { mats: vec![Mat::identity(3, 3), Mat::identity(2, 2), Mat::zeros(0, 2), Mat::zeros(2, 2)], ..Problem::default() }
}

// ---- SB04RD: X + AXB = C, Hessenberg/Schur. mats = [A, B, C]; ints = [abschu, ula, ulb] ----

const ABSCHU: [(AbSchu, u8); 3] = [(AbSchu::A, b'A'), (AbSchu::B, b'B'), (AbSchu::S, b'S')];
const UPLO: [(Uplo, u8); 2] = [(Uplo::Upper, b'U'), (Uplo::Lower, b'L')];

fn rd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = n.div_ceil(2) + n % 3;
    let (ab, ula, ulb) = (rng.random_range(0..3), rng.random_range(0..2), rng.random_range(0..2));
    let scale = 1.0 / (n.max(m) as f64 + 1.0);
    let (schur_a, schur_b) = (ab != 1, ab != 0);
    let a = if schur_a { quasi(rng, n, ula == 0, scale, 0.0) } else { hess(rng, n, ula == 0, scale) };
    let b = if schur_b { quasi(rng, m, ulb == 0, scale, 0.0) } else { hess(rng, m, ulb == 0, scale) };
    Problem { mats: vec![a, b, random_mat(rng, n, m)], ints: vec![ab, ula, ulb], ..Problem::default() }
}

fn rd_rust(p: &mut Problem) -> Status {
    let [a, b, c] = &mut p.mats[..] else { unreachable!() };
    let (ab, ula, ulb) = (ABSCHU[p.ints[0] as usize].0, UPLO[p.ints[1] as usize].0, UPLO[p.ints[2] as usize].0);
    Status::from_result(&sb04::sb04rd(ab, ula, ulb, a.as_ref(), b.as_ref(), c.as_mut(), 0.0))
}

fn rd_fortran(p: &mut Problem) -> Status {
    let [a, b, c] = &mut p.mats[..] else { unreachable!() };
    let (ab, ula, ulb) = (ABSCHU[p.ints[0] as usize].1, UPLO[p.ints[1] as usize].1, UPLO[p.ints[2] as usize].1);
    let (mut n, mut m) = (dim(a.nrows()), dim(b.nrows()));
    let (mut lda, mut ldb, mut ldc) = (ld(a), ld(b), ld(c));
    let mx = a.nrows().max(b.nrows());
    let mut ldwork = dim((2 * mx * (4 + 2 * mx)).max(2 * a.nrows()).max(1));
    let mut dwork = vec![0.0; ldwork as usize];
    let mut iwork = vec![0i32; 4 * mx.max(1)];
    let (mut tol, mut info) = (0.0, 0);
    unsafe {
        ffi::sb04rd_(
            &ab,
            &ula,
            &ulb,
            &mut n,
            &mut m,
            a.as_ptr_mut(),
            &mut lda,
            b.as_ptr_mut(),
            &mut ldb,
            c.as_ptr_mut(),
            &mut ldc,
            &mut tol,
            iwork.as_mut_ptr(),
            dwork.as_mut_ptr(),
            &mut ldwork,
            &mut info,
            1,
            1,
            1,
        );
    }
    Status::from_info(info)
}

fn rd_bad_c() -> Problem {
    Problem { mats: vec![Mat::identity(3, 3), Mat::identity(2, 2), Mat::zeros(0, 2)], ints: vec![1, 0, 0], ..Problem::default() }
}

// ---- SB04PD: Bartels-Stewart. mats = [A, U, B, V, C]; scalars = [scale];
//      ints = [dico, facta, factb, trana, tranb, isgn] ----

const DICO: [(Dico, u8); 2] = [(Dico::Continuous, b'C'), (Dico::Discrete, b'D')];
const FACT: [(Sb04pdFact, u8); 3] = [(Sb04pdFact::NotFactored, b'N'), (Sb04pdFact::Factored, b'F'), (Sb04pdFact::Schur, b'S')];
const TRANS: [(Trans, u8); 2] = [(Trans::No, b'N'), (Trans::Yes, b'T')];

fn pd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mn = n.div_ceil(2) + n % 3;
    let dico = rng.random_range(0..2);
    let (fa, fb) = (rng.random_range(0..3), rng.random_range(0..3));
    let (ta, tb) = (rng.random_range(0..2), rng.random_range(0..2));
    let isgn = if rng.random_range(0..2) == 0 { 1 } else { -1 };
    let big = n.max(mn) as f64;
    let (scale, sa, sb) = if dico == 0 {
        (1.0, big.sqrt() + 1.0, isgn as f64 * (big.sqrt() + 1.0))
    } else {
        (1.0 / (2.0 * big.sqrt() + 1.0), 0.0, 0.0)
    };
    let mut side = |k: usize, f: i32, shift: f64| -> (Mat<f64>, Mat<f64>) {
        match f {
            0 => (shifted(rng, k, scale, shift), Mat::zeros(k, k)),
            1 => (quasi(rng, k, true, scale, shift), orth(rng, k)),
            _ => (quasi(rng, k, true, scale, shift), Mat::zeros(1, 1)),
        }
    };
    let (a, u) = side(n, fa, sa);
    let (b, v) = side(mn, fb, sb);
    let c = random_mat(rng, n, mn);
    Problem { mats: vec![a, u, b, v, c], scalars: vec![1.0], ints: vec![dico, fa, fb, ta, tb, isgn] }
}

fn pd_rust(p: &mut Problem) -> Status {
    let [a, u, b, v, c] = &mut p.mats[..] else { unreachable!() };
    let i = &p.ints;
    let (m, n) = (a.nrows(), b.nrows());
    let r = sb04::sb04pd(
        DICO[i[0] as usize].0,
        FACT[i[1] as usize].0,
        FACT[i[2] as usize].0,
        TRANS[i[3] as usize].0,
        TRANS[i[4] as usize].0,
        i[5],
        a.as_mut(),
        u.as_mut(),
        b.as_mut(),
        v.as_mut(),
        c.as_mut(),
    );
    match r {
        Ok(o) => {
            p.scalars[0] = o.scale;
            if o.perturbed { Status::Computation((m + n + 1) as i32) } else { Status::Ok }
        }
        Err(e) => Status::from_result::<()>(&Err(e)),
    }
}

fn pd_fortran(p: &mut Problem) -> Status {
    let [a, u, b, v, c] = &mut p.mats[..] else { unreachable!() };
    let i = p.ints.clone();
    let (mm, nn) = (a.nrows(), b.nrows());
    let (mut m, mut n, mut isgn) = (dim(mm), dim(nn), i[5]);
    let (mut lda, mut ldu, mut ldb, mut ldv, mut ldc) = (ld(a), ld(u), ld(b), ld(v), ld(c));
    let mut ldwork = dim(1 + 2 * mm + 2 * nn + 3 * mm.max(nn) + mm * nn + 8);
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut scale, mut info) = (0.0, 0);
    unsafe {
        ffi::sb04pd_(
            &DICO[i[0] as usize].1,
            &FACT[i[1] as usize].1,
            &FACT[i[2] as usize].1,
            &TRANS[i[3] as usize].1,
            &TRANS[i[4] as usize].1,
            &mut isgn,
            &mut m,
            &mut n,
            a.as_ptr_mut(),
            &mut lda,
            u.as_ptr_mut(),
            &mut ldu,
            b.as_ptr_mut(),
            &mut ldb,
            v.as_ptr_mut(),
            &mut ldv,
            c.as_ptr_mut(),
            &mut ldc,
            &mut scale,
            dwork.as_mut_ptr(),
            &mut ldwork,
            &mut info,
            1,
            1,
            1,
            1,
            1,
        );
    }
    p.scalars[0] = if mm == 0 || nn == 0 { 1.0 } else { scale };
    Status::from_info(info)
}

/// As for SB04MD: Schur forms and vectors computed here (FACT = 'N') may come
/// out in another eigenvalue order than LAPACK DGEES gives; X is compared.
fn pd_clean(p: &mut Problem) {
    if p.ints[1] == 0 {
        p.mats[0].fill(0.0);
        p.mats[1].fill(0.0);
    }
    if p.ints[2] == 0 {
        p.mats[2].fill(0.0);
        p.mats[3].fill(0.0);
    }
}

fn pd_bad_isgn() -> Problem {
    let mut p = Problem {
        mats: vec![Mat::identity(2, 2), Mat::zeros(2, 2), Mat::identity(2, 2), Mat::zeros(2, 2), Mat::zeros(2, 2)],
        scalars: vec![1.0],
        ints: vec![0, 0, 0, 0, 0, 2],
    };
    p.mats[0][(0, 1)] = 1.0;
    p
}

// ---- SB04OD: generalized Sylvester. mats = [A, B, C, D, E, F, P, Q, U, V];
//      scalars = [scale, dif]; ints = [reduce, trans, jobd] ----

const REDUCE: [(Sb04odReduce, u8); 4] =
    [(Sb04odReduce::Both, b'R'), (Sb04odReduce::A, b'A'), (Sb04odReduce::B, b'B'), (Sb04odReduce::None, b'N')];
const JOBD: [(Sb04odJobd, u8); 5] =
    [(Sb04odJobd::None, b'N'), (Sb04odJobd::D, b'D'), (Sb04odJobd::F, b'F'), (Sb04odJobd::One, b'1'), (Sb04odJobd::Two, b'2')];

fn od_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mm = n;
    let nn = n.div_ceil(2) + n % 3;
    let (red, tr, jobd) = (rng.random_range(0..4), rng.random_range(0..2), rng.random_range(0..5));
    let s = (n as f64).sqrt() + 1.0;
    // Pencils with generalized eigenvalues near +s (A,D) and -s (B,E).
    let reda = red == 0 || red == 1;
    let redb = red == 0 || red == 2;
    let mut pencil = |k: usize, reduced: bool, shift: f64| -> (Mat<f64>, Mat<f64>) {
        if reduced {
            (shifted(rng, k, 1.0, shift), shifted(rng, k, 0.1, 1.0))
        } else {
            let mut t = quasi(rng, k, true, 1.0, shift);
            // Standard 2x2 blocks are not required by DTGSYL; keep D triangular.
            let mut d = quasi(rng, k, true, 0.1, 1.0);
            for i in 0..k {
                for j in 0..i {
                    d[(i, j)] = 0.0;
                }
            }
            for i in 0..k.saturating_sub(1) {
                if t[(i + 1, i)] != 0.0 {
                    d[(i, i + 1)] = 0.0;
                    t[(i + 1, i)] = -t[(i + 1, i)].abs().max(0.5);
                }
            }
            (t, d)
        }
    };
    let (a, d) = pencil(mm, reda, s);
    let (b, e) = pencil(nn, redb, -s);
    let (pq, uv) = (if reda { mm } else { 1 }, if redb { nn } else { 1 });
    Problem {
        mats: vec![
            a,
            b,
            random_mat(rng, mm, nn),
            d,
            e,
            random_mat(rng, mm, nn),
            Mat::zeros(pq, pq),
            Mat::zeros(pq, pq),
            Mat::zeros(uv, uv),
            Mat::zeros(uv, uv),
        ],
        scalars: vec![1.0, 0.0],
        ints: vec![red, tr, jobd],
    }
}

fn od_rust(p: &mut Problem) -> Status {
    let [a, b, c, d, e, f, pp, q, u, v] = &mut p.mats[..] else { unreachable!() };
    let i = &p.ints;
    let r = sb04::sb04od(
        REDUCE[i[0] as usize].0,
        TRANS[i[1] as usize].0,
        JOBD[i[2] as usize].0,
        a.as_mut(),
        b.as_mut(),
        c.as_mut(),
        d.as_mut(),
        e.as_mut(),
        f.as_mut(),
        pp.as_mut(),
        q.as_mut(),
        u.as_mut(),
        v.as_mut(),
    );
    if let Ok(o) = &r {
        p.scalars[0] = o.scale;
        p.scalars[1] = o.dif.unwrap_or(0.0);
    }
    Status::from_result(&r)
}

fn od_fortran(p: &mut Problem) -> Status {
    let [a, b, c, d, e, f, pp, q, u, v] = &mut p.mats[..] else { unreachable!() };
    let i = p.ints.clone();
    let (mm, nn) = (a.nrows(), b.nrows());
    let (mut m, mut n) = (dim(mm), dim(nn));
    let (mut lda, mut ldb, mut ldc, mut ldd, mut lde, mut ldf) = (ld(a), ld(b), ld(c), ld(d), ld(e), ld(f));
    let (mut ldp, mut ldq, mut ldu, mut ldv) = (ld(pp), ld(q), ld(u), ld(v));
    let mut ldwork = dim(8 * mm.max(nn) + 2 * mm * nn + 64);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut iwork = vec![0i32; mm + nn + 6];
    let (mut scale, mut dif, mut info) = (0.0, 0.0, 0);
    unsafe {
        ffi::sb04od_(
            &REDUCE[i[0] as usize].1,
            &TRANS[i[1] as usize].1,
            &JOBD[i[2] as usize].1,
            &mut m,
            &mut n,
            a.as_ptr_mut(),
            &mut lda,
            b.as_ptr_mut(),
            &mut ldb,
            c.as_ptr_mut(),
            &mut ldc,
            d.as_ptr_mut(),
            &mut ldd,
            e.as_ptr_mut(),
            &mut lde,
            f.as_ptr_mut(),
            &mut ldf,
            &mut scale,
            &mut dif,
            pp.as_ptr_mut(),
            &mut ldp,
            q.as_ptr_mut(),
            &mut ldq,
            u.as_ptr_mut(),
            &mut ldu,
            v.as_ptr_mut(),
            &mut ldv,
            iwork.as_mut_ptr(),
            dwork.as_mut_ptr(),
            &mut ldwork,
            &mut info,
            1,
            1,
            1,
        );
    }
    p.scalars[0] = scale;
    // DIF is set only for TRANS = 'N' and JOBD != 'N'.
    p.scalars[1] = if i[1] == 0 && i[2] != 0 { dif } else { 0.0 };
    Status::from_info(info)
}

/// The generalized Schur forms computed by DGEGS (LAPACK) and by faer's QZ
/// (Rust) may differ in the signs of Schur vectors and in the 2x2 block
/// normalization, so A, B, D, E, P, Q, U, V and the look-ahead DIF estimate
/// (which depends on the basis) are compared only when nothing is reduced.
/// R and L (C, F) are basis independent and always compared.
fn od_clean(p: &mut Problem) {
    if p.ints[0] != 3 {
        for k in [0, 1, 3, 4, 6, 7, 8, 9] {
            p.mats[k].fill(0.0);
        }
        p.scalars[1] = 0.0;
    }
}

/// P too small for REDUCE = 'R': Rust rejects the shape, Fortran LDP = 1 < M.
fn od_bad_p() -> Problem {
    let mut p = od_make(3, &mut crate::rng(0));
    p.ints[0] = 0;
    p.mats[6] = Mat::zeros(0, 0);
    p
}

pub const CASES: &[Case] = &[
    Case {
        name: "sb04md",
        sizes: SMALL,
        tol_k: 1000.0,
        make: |n, r| md_make(n, r, false),
        illegal: &[md_bad_c],
        rust: |p| md_rust(p, false),
        fortran: |p| md_fortran(p, false),
        clean: md_clean,
        ..Case::DEFAULT
    },
    Case {
        name: "sb04qd",
        sizes: SMALL,
        tol_k: 1000.0,
        make: |n, r| md_make(n, r, true),
        illegal: &[md_bad_c],
        rust: |p| md_rust(p, true),
        fortran: |p| md_fortran(p, true),
        clean: md_clean,
        ..Case::DEFAULT
    },
    Case { name: "sb04rd", sizes: SMALL, tol_k: 100.0, make: rd_make, illegal: &[rd_bad_c], rust: rd_rust, fortran: rd_fortran, ..Case::DEFAULT },
    Case {
        name: "sb04pd",
        sizes: SMALL,
        tol_k: 1000.0,
        make: pd_make,
        illegal: &[pd_bad_isgn],
        rust: pd_rust,
        fortran: pd_fortran,
        clean: pd_clean,
        ..Case::DEFAULT
    },
    Case {
        name: "sb04od",
        sizes: SMALL,
        tol_k: 1000.0,
        make: od_make,
        illegal: &[od_bad_p],
        rust: od_rust,
        fortran: od_fortran,
        clean: od_clean,
        ..Case::DEFAULT
    },
];
