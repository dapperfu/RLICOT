//! Comparison cases for group g22: sg02ad sg03ax sg03ay sg03bw sg03bx sg03by tb03ay tb04bv tb04bw tb04bx tb05ad.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use rlicot::s::sg03;

/// Kernels with O(n^3) scalar loops.
const CUBIC_SIZES: &[usize] = &[4, 16, 64, 128];

pub const CASES: &[Case] = &[
    Case { name: "sg03by", sizes: SCALAR_SIZES, make: sg03by_make, rust: sg03by_rust, fortran: sg03by_fortran, tol_k: 4.0, ..Case::DEFAULT },
    Case { name: "sg03bx", sizes: SCALAR_SIZES, make: sg03bx_make, rust: sg03bx_rust, fortran: sg03bx_fortran, clean: sg03bx_clean, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "sg03bw", sizes: CUBIC_SIZES, illegal: &[sg03bw_bad_x as fn() -> Problem], make: sg03bw_make, rust: sg03bw_rust, fortran: sg03bw_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "sg03ay", sizes: CUBIC_SIZES, illegal: &[sg03a_bad_x as fn() -> Problem], make: sg03ay_make, rust: sg03ay_rust, fortran: sg03ay_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "sg03ax", sizes: CUBIC_SIZES, illegal: &[sg03a_bad_x as fn() -> Problem], make: sg03ax_make, rust: sg03ax_rust, fortran: sg03ax_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "tb04bx", sizes: CUBIC_SIZES, make: tb04bx_make, rust: tb04bx_rust, fortran: tb04bx_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "tb04bv", illegal: &[tb04b_bad_md as fn() -> Problem], make: tb04b_make, rust: tb04bv_rust, fortran: tb04bv_fortran, clean: tb04b_clean, ..Case::DEFAULT },
    Case { name: "tb04bw", illegal: &[tb04b_bad_md as fn() -> Problem], make: tb04b_make, rust: tb04bw_rust, fortran: tb04bw_fortran, clean: tb04b_clean, ..Case::DEFAULT },
    Case { name: "tb03ay", sizes: CUBIC_SIZES, make: tb03ay_make, rust: tb03ay_rust, fortran: tb03ay_fortran, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "sg02ad", sizes: CUBIC_SIZES, make: sg02ad_make, rust: sg02ad_rust, fortran: sg02ad_fortran, clean: sg02ad_clean, tol_k: 1e4,
        known_mismatch: Some("n <= 17 agree; at n = 64 (stable, Q > 0) Rust returns INFO = 6 where Fortran succeeds (seed 8: DICO=C JOBB=B FACT=C SCAL=G ACC=R, m=20 p=64) and closed-loop eigenvalues differ by up to 1e-5; the run takes ~1000 s, pointing at the port's QZ/DTGSEN path on the 2n+m pencil"),
        ..Case::DEFAULT },
    Case { name: "tb05ad", sizes: TB05_SIZES, illegal: &[tb05ad_bad_b as fn() -> Problem], make: tb05ad_make, rust: tb05ad_rust, fortran: tb05ad_fortran, clean: tb05ad_clean, tol_k: 64.0, ..Case::DEFAULT },
];

// ---- SG03BY: complex Givens rotation. scalars = [xr, xi, yr, yi, cr, ci, sr, si, z] ----

fn sg03by_make(_: usize, rng: &mut SmallRng) -> Problem {
    let mut s: Vec<f64> = (0..4).map(|_| if rng.random_bool(0.2) { 0.0 } else { rng.random_range(-1e3..1e3) }).collect();
    if rng.random_bool(0.1) {
        s.fill(0.0);
    }
    s.extend([0.0; 5]);
    Problem { scalars: s, ..Default::default() }
}

fn sg03by_rust(p: &mut Problem) -> Status {
    let s = &mut p.scalars;
    let (cr, ci, sr, si, z) = sg03::sg03by(s[0], s[1], s[2], s[3]);
    s[4..].copy_from_slice(&[cr, ci, sr, si, z]);
    Status::Ok
}

fn sg03by_fortran(p: &mut Problem) -> Status {
    let [mut xr, mut xi, mut yr, mut yi, mut cr, mut ci, mut sr, mut si, mut z] = p.scalars[..] else { unreachable!() };
    unsafe { ffi::sg03by_(&mut xr, &mut xi, &mut yr, &mut yi, &mut cr, &mut ci, &mut sr, &mut si, &mut z) };
    p.scalars[4..].copy_from_slice(&[cr, ci, sr, si, z]);
    Status::Ok
}

// ---- Shared: a pencil A - lambda E in generalized real Schur form ----

/// A upper quasitriangular (2x2 blocks with complex eigenvalues), E upper triangular
/// with a diagonal 2x2 part under each A block, as DGGES leaves them. Eigenvalues are
/// stable (left half plane, or inside the unit circle when `discrete`) so the
/// Lyapunov/Sylvester kernels are well conditioned.
fn schur_pencil(n: usize, rng: &mut SmallRng, discrete: bool) -> (Mat<f64>, Mat<f64>) {
    let mut a = random_mat(rng, n, n);
    let mut e = random_mat(rng, n, n);
    keep_triangle(&mut a, true);
    keep_triangle(&mut e, true);
    let mut j = 0;
    while j < n {
        let d = rng.random_range(0.5..1.5);
        e[(j, j)] = d;
        if j + 1 < n && rng.random_bool(0.35) {
            let re = if discrete { rng.random_range(-0.5..0.5) } else { rng.random_range(-2.0..-0.2) };
            let (w1, w2) = (rng.random_range(0.1..0.5), rng.random_range(0.1..0.5));
            e[(j, j + 1)] = 0.0;
            e[(j + 1, j + 1)] = d;
            a[(j, j)] = d * re;
            a[(j, j + 1)] = d * w1;
            a[(j + 1, j)] = -d * w2;
            a[(j + 1, j + 1)] = d * re;
            j += 2;
        } else {
            let lam = if discrete { rng.random_range(-0.8..0.8) } else { rng.random_range(-2.0..-0.2) };
            a[(j, j)] = d * lam;
            j += 1;
        }
    }
    (a, e)
}

fn random_sym(rng: &mut SmallRng, n: usize) -> Mat<f64> {
    let y = random_mat(rng, n, n);
    Mat::from_fn(n, n, |i, j| if i <= j { y[(i, j)] } else { y[(j, i)] })
}

/// ints[1] records Fortran INFO = 1 / Rust `perturbed`, so the solution is still compared.
fn perturbed_flag(p: &mut Problem, perturbed: bool) -> Status {
    p.ints[1] = perturbed as i32;
    Status::Ok
}

// ---- SG03AY / SG03AX: reduced generalized Lyapunov / Stein. mats = [A, E, X]; scalars = [scale]; ints = [trans, perturbed] ----

fn sg03a_make(n: usize, rng: &mut SmallRng, discrete: bool) -> Problem {
    let (a, e) = schur_pencil(n, rng, discrete);
    Problem { mats: vec![a, e, random_sym(rng, n)], scalars: vec![0.0], ints: vec![rng.random_range(0..2), 0] }
}

fn sg03ay_make(n: usize, rng: &mut SmallRng) -> Problem {
    sg03a_make(n, rng, false)
}

fn sg03ax_make(n: usize, rng: &mut SmallRng) -> Problem {
    sg03a_make(n, rng, true)
}

fn sg03ay_rust(p: &mut Problem) -> Status {
    let trans = pick(&TRANS, p.ints[0]).0;
    let [a, e, x] = mats_of(p) else { unreachable!() };
    match sg03::sg03ay(trans, a.as_ref(), e.as_ref(), x.as_mut()) {
        Ok(r) => {
            p.scalars[0] = r.scale;
            perturbed_flag(p, r.perturbed)
        }
        Err(e) => Status::from_result::<()>(&Err(e)),
    }
}

fn sg03ax_rust(p: &mut Problem) -> Status {
    let trans = pick(&TRANS, p.ints[0]).0;
    let [a, e, x] = mats_of(p) else { unreachable!() };
    match sg03::sg03ax(trans, a.as_ref(), e.as_ref(), x.as_mut()) {
        Ok(r) => {
            p.scalars[0] = r.scale;
            perturbed_flag(p, r.perturbed)
        }
        Err(e) => Status::from_result::<()>(&Err(e)),
    }
}

type Sg03aFn = unsafe extern "C" fn(*const u8, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32, usize);

fn sg03a_fortran(p: &mut Problem, f: Sg03aFn) -> Status {
    let trans = pick(&TRANS, p.ints[0]).1;
    let mut scale = 0.0;
    let [a, e, x] = mats_of(p) else { unreachable!() };
    let (mut n, mut lda, mut lde, mut ldx, mut info) = (dim(a.nrows()), ld(a), ld(e), ld(x), 0);
    unsafe { f(&trans, &mut n, a.as_ptr_mut(), &mut lda, e.as_ptr_mut(), &mut lde, x.as_ptr_mut(), &mut ldx, &mut scale, &mut info, 1) };
    p.scalars[0] = scale;
    if info == 1 { perturbed_flag(p, true) } else { Status::from_info(info) }
}

fn sg03ay_fortran(p: &mut Problem) -> Status {
    sg03a_fortran(p, ffi::sg03ay_)
}

fn sg03ax_fortran(p: &mut Problem) -> Status {
    sg03a_fortran(p, ffi::sg03ax_)
}

/// X must be 9 x 9 but is 8 x 8: Rust "X", Fortran LDX < N (INFO = -8).
fn sg03a_bad_x() -> Problem {
    Problem { mats: vec![ones(BAD_N, BAD_N), ones(BAD_N, BAD_N), ones(SHORT, BAD_N)], scalars: vec![0.0], ints: vec![0, 0] }
}

// ---- SG03BW: generalized Sylvester, N = 1 or 2. mats = [A, E (m x m), C, D (n x n), X (m x n)]; scalars = [scale]; ints = [trans, perturbed] ----

fn sg03bw_make(m: usize, rng: &mut SmallRng) -> Problem {
    let (a, e) = schur_pencil(m, rng, false);
    let nn = rng.random_range(1..=2);
    let c = random_mat(rng, nn, nn);
    let mut d = random_mat(rng, nn, nn);
    for i in 0..nn {
        d[(i, i)] += 2.0;
    }
    let x = random_mat(rng, m, nn);
    Problem { mats: vec![a, e, c, d, x], scalars: vec![0.0], ints: vec![rng.random_range(0..2), 0] }
}

fn sg03bw_rust(p: &mut Problem) -> Status {
    let trans = pick(&TRANS, p.ints[0]).0;
    let [a, e, c, d, x] = mats_of(p) else { unreachable!() };
    match sg03::sg03bw(trans, a.as_ref(), e.as_ref(), c.as_ref(), d.as_ref(), x.as_mut()) {
        Ok(r) => {
            p.scalars[0] = r.scale;
            perturbed_flag(p, r.perturbed)
        }
        Err(e) => Status::from_result::<()>(&Err(e)),
    }
}

fn sg03bw_fortran(p: &mut Problem) -> Status {
    let trans = pick(&TRANS, p.ints[0]).1;
    let mut scale = 0.0;
    let [a, e, c, d, x] = mats_of(p) else { unreachable!() };
    let (mut m, mut n, mut info) = (dim(a.nrows()), dim(c.nrows()), 0);
    let (mut lda, mut lde, mut ldc, mut ldd, mut ldx) = (ld(a), ld(e), ld(c), ld(d), ld(x));
    unsafe {
        ffi::sg03bw_(&trans, &mut m, &mut n, a.as_ptr_mut(), &mut lda, c.as_ptr_mut(), &mut ldc, e.as_ptr_mut(), &mut lde,
            d.as_ptr_mut(), &mut ldd, x.as_ptr_mut(), &mut ldx, &mut scale, &mut info, 1);
    }
    p.scalars[0] = scale;
    if info == 1 { perturbed_flag(p, true) } else { Status::from_info(info) }
}

/// X must be 9 x 1 but is 8 x 1: Rust "X", Fortran LDX < M (INFO = -13).
fn sg03bw_bad_x() -> Problem {
    Problem { mats: vec![ones(BAD_N, BAD_N), ones(BAD_N, BAD_N), ones(1, 1), ones(1, 1), ones(SHORT, 1)], scalars: vec![0.0], ints: vec![0, 0] }
}

// ---- SG03BX: 2x2 Cholesky-factor Lyapunov. mats = [A, E, B, U, M1, M2]; scalars = [scale]; ints = [dico, trans] ----

fn sg03bx_make(_: usize, rng: &mut SmallRng) -> Problem {
    let mut e = random_mat(rng, 2, 2);
    e[(1, 0)] = 0.0;
    for i in 0..2 {
        e[(i, i)] = rng.random_range(0.5..1.5) * if rng.random_bool(0.5) { 1.0 } else { -1.0 };
    }
    // A = E K with K = [[r, w1], [-w2, r]] has complex eigenvalues r +/- i sqrt(w1 w2); r of
    // either sign and |.| near 1 exercise both stable and unstable (INFO = 3) inputs.
    let r: f64 = rng.random_range(-1.5..1.5);
    let (w1, w2): (f64, f64) = (rng.random_range(0.1..1.0), rng.random_range(0.1..1.0));
    let k = Mat::from_fn(2, 2, |i, j| [[r, w1], [-w2, r]][i][j]);
    let mut a = &e * &k;
    if rng.random_bool(0.1) {
        a = random_mat(rng, 2, 2); // often real eigenvalues: INFO = 2
    }
    let mut b = random_mat(rng, 2, 2);
    b[(1, 0)] = 0.0;
    Problem {
        mats: vec![a, e, b, Mat::zeros(2, 2), Mat::zeros(2, 2), Mat::zeros(2, 2)],
        scalars: vec![0.0],
        ints: modes(rng, &[2, 2]),
    }
}

fn sg03bx_rust(p: &mut Problem) -> Status {
    let (dico, trans) = (pick(&DICO, p.ints[0]).0, pick(&TRANS, p.ints[1]).0);
    let r = sg03::sg03bx(dico, trans, p.mats[0].as_ref(), p.mats[1].as_ref(), p.mats[2].as_ref());
    let st = Status::from_result(&r);
    if let Ok(r) = r {
        p.mats[3] = r.u;
        p.mats[4] = r.m1;
        p.mats[5] = r.m2;
        p.scalars[0] = r.scale;
    }
    st
}

fn sg03bx_fortran(p: &mut Problem) -> Status {
    let (dico, trans) = (pick(&DICO, p.ints[0]).1, pick(&TRANS, p.ints[1]).1);
    let mut scale = 0.0;
    let [a, e, b, u, m1, m2] = mats_of(p) else { unreachable!() };
    let (mut lda, mut lde, mut ldb, mut ldu, mut ldm1, mut ldm2, mut info) = (ld(a), ld(e), ld(b), ld(u), ld(m1), ld(m2), 0);
    unsafe {
        ffi::sg03bx_(&dico, &trans, a.as_ptr_mut(), &mut lda, e.as_ptr_mut(), &mut lde, b.as_ptr_mut(), &mut ldb,
            u.as_ptr_mut(), &mut ldu, &mut scale, m1.as_ptr_mut(), &mut ldm1, m2.as_ptr_mut(), &mut ldm2, &mut info, 1, 1);
    }
    p.scalars[0] = scale;
    Status::from_info(info)
}

/// U is upper triangular; its (2,1) entry is not specified.
fn sg03bx_clean(p: &mut Problem) {
    keep_triangle(&mut p.mats[3], true);
}

// ---- TB04BX: SISO gain. mats = [A (Hessenberg), b, c, pr, pi, zr, zi] (vectors as columns); scalars = [d, gain] ----

/// Real values and complex conjugate pairs, stored consecutively as TB04BX expects.
fn conj_pairs(rng: &mut SmallRng, k: usize) -> (Mat<f64>, Mat<f64>) {
    let (mut re, mut im) = (Mat::zeros(k, 1), Mat::zeros(k, 1));
    let mut i = 0;
    while i < k {
        let r = rng.random_range(-3.0..3.0);
        if i + 1 < k && rng.random_bool(0.4) {
            let w = rng.random_range(0.1..2.0);
            (re[(i, 0)], im[(i, 0)], re[(i + 1, 0)], im[(i + 1, 0)]) = (r, w, r, -w);
            i += 2;
        } else {
            re[(i, 0)] = r;
            i += 1;
        }
    }
    (re, im)
}

fn tb04bx_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut a = random_mat(rng, n, n);
    crate::keep_band(&mut a, 1, n);
    let (pr, pi) = conj_pairs(rng, n);
    let iz = rng.random_range(0..=n);
    let (zr, zi) = conj_pairs(rng, iz);
    let (b, c) = (random_mat(rng, n, 1), random_mat(rng, n, 1));
    Problem { mats: vec![a, b, c, pr, pi, zr, zi], scalars: vec![rng.random_range(-1.0..1.0), 0.0], ..Default::default() }
}

fn tb04bx_rust(p: &mut Problem) -> Status {
    let d = p.scalars[0];
    let [a, b, c, pr, pi, zr, zi] = mats_of(p) else { unreachable!() };
    let r = rlicot::t::tb04::tb04bx(a.as_mut(), b.col_as_slice_mut(0), c.col_as_slice(0), d, pr.col_as_slice(0), pi.col_as_slice(0), zr.col_as_slice(0), zi.col_as_slice(0));
    let st = Status::from_result(&r);
    if let Ok(g) = r {
        p.scalars[1] = g;
    }
    st
}

fn tb04bx_fortran(p: &mut Problem) -> Status {
    let (mut d, mut gain) = (p.scalars[0], 0.0);
    let [a, b, c, pr, pi, zr, zi] = mats_of(p) else { unreachable!() };
    let (mut ip, mut iz, mut lda) = (dim(a.nrows()), dim(zr.nrows()), ld(a));
    let mut iwork = vec![0i32; a.nrows().max(1)];
    unsafe {
        ffi::tb04bx_(&mut ip, &mut iz, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), c.as_ptr_mut(), &mut d, pr.as_ptr_mut(), pi.as_ptr_mut(),
            zr.as_ptr_mut(), zi.as_ptr_mut(), &mut gain, iwork.as_mut_ptr());
    }
    p.scalars[1] = gain;
    Status::Ok
}

// ---- TB04BV / TB04BW: polynomial-ratio matrix G = GN ./ GD and its feedthrough D.
// mats = [GN (p*m*md x 1), GD (p*m*md x 1), D (p x m)]; scalars = [tol];
// ints = [order, md, ign (p*m, column-wise)..., igd (p*m)...] (ign is an output) ----

const ORDER: [(rlicot::t::tb04::PolyOrder, u8); 2] =
    [(rlicot::t::tb04::PolyOrder::Increasing, b'I'), (rlicot::t::tb04::PolyOrder::Decreasing, b'D')];
const TB04_MD: usize = 4;

/// Proper G with mostly equal numerator/denominator degrees (nonzero D part); about
/// 2% of entries are improper (INFO = 1) and some numerators are the zero constant.
fn tb04b_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (p, m, md) = (n, n / 2 + 1, TB04_MD);
    let pm = p * m;
    let mut ints = vec![rng.random_range(0..2), md as i32];
    let igd: Vec<usize> = (0..pm).map(|_| rng.random_range(0..md)).collect();
    let ign: Vec<usize> = igd
        .iter()
        .map(|&d| if rng.random_bool(0.02) { md - 1 } else if rng.random_bool(0.6) { d } else { rng.random_range(0..=d) })
        .collect();
    let ascend = ints[0] == 0;
    let (mut gn, mut gd) = (Mat::zeros(pm * md, 1), Mat::zeros(pm * md, 1));
    for idx in 0..pm {
        let zero_num = ign[idx] == 0 && rng.random_bool(0.1);
        for t in 0..=ign[idx] {
            gn[(idx * md + t, 0)] = if zero_num { 0.0 } else { rng.random_range(-1.0..1.0) };
        }
        for t in 0..=igd[idx] {
            gd[(idx * md + t, 0)] = rng.random_range(0.5..1.5);
        }
        // An exact cancellation so the degree-reduction loop of TB04BV runs.
        if ign[idx] == igd[idx] && ign[idx] > 0 && rng.random_bool(0.3) {
            let lead = if ascend { idx * md + ign[idx] } else { idx * md };
            let next = if ascend { lead - 1 } else { lead + 1 };
            gn[(next, 0)] = gn[(lead, 0)] / gd[(lead, 0)] * gd[(next, 0)];
        }
    }
    ints.extend(ign.iter().map(|&d| d as i32));
    ints.extend(igd.iter().map(|&d| d as i32));
    let mut dm = random_mat(rng, p, m);
    for j in 0..m {
        for i in 0..p {
            if rng.random_bool(0.2) {
                dm[(i, j)] = 0.0;
            }
        }
    }
    let tol = if rng.random_bool(0.5) { 0.0 } else { 1e-10 };
    Problem { mats: vec![gn, gd, dm], scalars: vec![tol], ints }
}

fn tb04b_degrees(p: &Problem) -> (Vec<usize>, Vec<usize>) {
    let pm = p.mats[2].nrows() * p.mats[2].ncols();
    let deg = |r: &[i32]| r.iter().map(|&d| d as usize).collect();
    (deg(&p.ints[2..2 + pm]), deg(&p.ints[2 + pm..2 + 2 * pm]))
}

fn tb04b_rust(p: &mut Problem, bv: bool) -> Status {
    let order = pick(&ORDER, p.ints[0]).0;
    let md = p.ints[1] as usize;
    let (mut ign, igd) = tb04b_degrees(p);
    let tol = p.scalars[0];
    let [gn, gd, d] = mats_of(p) else { unreachable!() };
    let (gn, gd) = (gn.col_as_slice_mut(0), gd.col_as_slice(0));
    let r = if bv {
        rlicot::t::tb04::tb04bv(order, md, &mut ign, &igd, gn, gd, d.as_mut(), tol)
    } else {
        rlicot::t::tb04::tb04bw(order, md, &mut ign, &igd, gn, gd, d.as_ref())
    };
    for (k, &v) in ign.iter().enumerate() {
        p.ints[2 + k] = v as i32;
    }
    Status::from_result(&r)
}

fn tb04b_fortran(p: &mut Problem, bv: bool) -> Status {
    let order = pick(&ORDER, p.ints[0]).1;
    let mut md = p.ints[1];
    let (pp, mm) = (p.mats[2].nrows(), p.mats[2].ncols());
    let pm = pp * mm;
    let mut ign = p.ints[2..2 + pm].to_vec();
    let mut igd = p.ints[2 + pm..2 + 2 * pm].to_vec();
    ign.push(0);
    igd.push(0);
    let mut tol = p.scalars[0];
    let [gn, gd, d] = mats_of(p) else { unreachable!() };
    let (mut np, mut nm, mut ldi, mut ldd, mut info) = (dim(pp), dim(mm), dim(pp.max(1)), ld(d), 0);
    let mut ldi2 = ldi;
    // Fortran reads GN/GD even for P*M = 0 only through bounds; keep a non-empty buffer.
    let (mut gnb, mut gdb) = (gn.col_as_slice(0).to_vec(), gd.col_as_slice(0).to_vec());
    gnb.push(0.0);
    gdb.push(0.0);
    unsafe {
        if bv {
            ffi::tb04bv_(&order, &mut np, &mut nm, &mut md, ign.as_mut_ptr(), &mut ldi, igd.as_mut_ptr(), &mut ldi2, gnb.as_mut_ptr(),
                gdb.as_mut_ptr(), d.as_ptr_mut(), &mut ldd, &mut tol, &mut info, 1);
        } else {
            ffi::tb04bw_(&order, &mut np, &mut nm, &mut md, ign.as_mut_ptr(), &mut ldi, igd.as_mut_ptr(), &mut ldi2, gnb.as_mut_ptr(),
                gdb.as_mut_ptr(), d.as_ptr_mut(), &mut ldd, &mut info, 1);
        }
    }
    let len = gn.nrows();
    gn.col_as_slice_mut(0).copy_from_slice(&gnb[..len]);
    p.ints[2..2 + pm].copy_from_slice(&ign[..pm]);
    Status::from_info(info)
}

fn tb04bv_rust(p: &mut Problem) -> Status {
    tb04b_rust(p, true)
}
fn tb04bv_fortran(p: &mut Problem) -> Status {
    tb04b_fortran(p, true)
}
fn tb04bw_rust(p: &mut Problem) -> Status {
    tb04b_rust(p, false)
}
fn tb04bw_fortran(p: &mut Problem) -> Status {
    tb04b_fortran(p, false)
}

/// Only coefficients 0..=IGN(i,j) of each numerator are defined on exit.
fn tb04b_clean(p: &mut Problem) {
    let (ign, _) = tb04b_degrees(p);
    let md = p.ints[1] as usize;
    for (idx, &deg) in ign.iter().enumerate() {
        for t in deg + 1..md {
            p.mats[0][(idx * md + t, 0)] = 0.0;
        }
    }
}

/// MD = 0: Rust "MD", Fortran INFO = -4.
fn tb04b_bad_md() -> Problem {
    Problem { mats: vec![ones(1, 1), ones(1, 1), ones(1, 1)], scalars: vec![0.0], ints: vec![0, 0, 0, 0] }
}

// ---- TB03AY: polynomial matrix V(s) from a staircase A.
// mats = [A, V_0..V_k, P_0..P_k] (k = INDBLK, V_i maxb x nr, P_i maxb x maxb); ints = nblk ----

fn tb03ay_make(n: usize, rng: &mut SmallRng) -> Problem {
    // Non-increasing block sizes summing to n, as TB01UD's staircase form produces.
    let mut nblk = Vec::new();
    let mut left = n;
    let mut cur = if n == 0 { 0 } else { rng.random_range(1..=n.min(4)) };
    while left > 0 {
        let b = rng.random_range(1..=cur.min(left));
        nblk.push(b);
        left -= b;
        cur = b;
    }
    let maxb = nblk.iter().copied().max().unwrap_or(0);
    let mut a = random_mat(rng, n, n);
    // Keep the triangular superdiagonal blocks away from singular; ~3% hit INFO > 0.
    let mut off = 0;
    for w in nblk.windows(2) {
        for i in 0..w[1] {
            let v = &mut a[(off + i, off + w[0] + i)];
            *v = if rng.random_bool(0.03) { 0.0 } else { v.signum() * (1.0 + v.abs()) };
        }
        off += w[0];
    }
    let mut mats = vec![a];
    mats.extend((0..=nblk.len()).map(|_| random_mat(rng, maxb, n)));
    mats.extend((0..=nblk.len()).map(|_| Mat::zeros(maxb, maxb)));
    Problem { mats, ints: nblk.iter().map(|&b| b as i32).collect(), ..Default::default() }
}

fn tb03ay_rust(p: &mut Problem) -> Status {
    let nblk: Vec<usize> = p.ints.iter().map(|&b| b as usize).collect();
    let k = nblk.len() + 1;
    let (a, rest) = p.mats.split_first_mut().unwrap();
    let (v, pc) = rest.split_at_mut(k);
    Status::from_result(&rlicot::t::tb03::tb03ay(a.as_ref(), &nblk, v, pc))
}

/// Pack matrices of one shape into a Fortran (ld1, ld2, k) array.
fn pack3(ms: &[Mat<f64>], ld1: usize, ld2: usize) -> Vec<f64> {
    let mut buf = vec![0.0; (ld1 * ld2 * ms.len()).max(1)];
    for (k, m) in ms.iter().enumerate() {
        for j in 0..m.ncols() {
            for i in 0..m.nrows() {
                buf[k * ld1 * ld2 + j * ld1 + i] = m[(i, j)];
            }
        }
    }
    buf
}

fn unpack3(ms: &mut [Mat<f64>], buf: &[f64], ld1: usize, ld2: usize) {
    for (k, m) in ms.iter_mut().enumerate() {
        for j in 0..m.ncols() {
            for i in 0..m.nrows() {
                m[(i, j)] = buf[k * ld1 * ld2 + j * ld1 + i];
            }
        }
    }
}

fn tb03ay_fortran(p: &mut Problem) -> Status {
    let mut nblk = p.ints.clone();
    nblk.push(0);
    let k = p.ints.len() + 1;
    let (a, rest) = p.mats.split_first_mut().unwrap();
    let (v, pc) = rest.split_at_mut(k);
    let (nr, maxb) = (a.nrows(), v[0].nrows());
    let (l1, l2) = (maxb.max(1), nr.max(1));
    let (mut vb, mut pb) = (pack3(v, l1, l2), pack3(pc, l1, l1));
    let (mut n, mut lda, mut indblk, mut info) = (dim(nr), ld(a), dim(k - 1), 0);
    let (mut lv1, mut lv2, mut lp1, mut lp2) = (dim(l1), dim(l2), dim(l1), dim(l1));
    unsafe {
        ffi::tb03ay_(&mut n, a.as_ptr_mut(), &mut lda, &mut indblk, nblk.as_mut_ptr(), vb.as_mut_ptr(), &mut lv1, &mut lv2,
            pb.as_mut_ptr(), &mut lp1, &mut lp2, &mut info);
    }
    unpack3(v, &vb, l1, l2);
    unpack3(pc, &pb, l1, l1);
    Status::from_info(info)
}

// ---- TB05AD: frequency response. mats = [A, B, C, Gre, Gim, HBre, HBim, evre, evim];
// scalars = [freq re, freq im, rcond]; ints = [baleig, inita, eig_failed] ----

use rlicot::t::tb05::{BalEig, InitA};
const BALEIG: [(BalEig, u8); 5] =
    [(BalEig::None, b'N'), (BalEig::Condition, b'C'), (BalEig::Eigenvalues, b'B'), (BalEig::Eigenvalues, b'E'), (BalEig::All, b'A')];
const INITA: [(InitA, u8); 2] = [(InitA::General, b'G'), (InitA::Hessenberg, b'H')];
const TB05_SIZES: &[usize] = &[8, 64, 256];

fn tb05ad_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ints = vec![rng.random_range(0..5), rng.random_range(0..2), 0];
    let (m, p) = (rng.random_range(0..=n + 1), rng.random_range(0..=n + 1));
    let mut a = random_mat(rng, n, n);
    if ints[1] == 1 {
        crate::keep_band(&mut a, 1, n);
    }
    let z = |r, c| Mat::zeros(r, c);
    Problem {
        mats: vec![a, random_mat(rng, n, m), random_mat(rng, p, n), z(p, m), z(p, m), z(n, m), z(n, m), z(n, 1), z(n, 1)],
        scalars: vec![rng.random_range(-2.0..2.0), rng.random_range(-2.0..2.0), 0.0],
        ints,
    }
}

fn tb05ad_rust(p: &mut Problem) -> Status {
    let (baleig, inita) = (pick(&BALEIG, p.ints[0]).0, pick(&INITA, p.ints[1]).0);
    let freq = faer::c64::new(p.scalars[0], p.scalars[1]);
    let [a, b, c, gr, gi, hr, hi, er, ei] = mats_of(p) else { unreachable!() };
    let r = rlicot::t::tb05::tb05ad(baleig, inita, freq, a.as_mut(), b.as_mut(), c.as_mut());
    let st = Status::from_result(&r);
    if let Ok(r) = r {
        *gr = Mat::from_fn(r.g.nrows(), r.g.ncols(), |i, j| r.g[(i, j)].re);
        *gi = Mat::from_fn(r.g.nrows(), r.g.ncols(), |i, j| r.g[(i, j)].im);
        *hr = Mat::from_fn(r.hinvb.nrows(), r.hinvb.ncols(), |i, j| r.hinvb[(i, j)].re);
        *hi = Mat::from_fn(r.hinvb.nrows(), r.hinvb.ncols(), |i, j| r.hinvb[(i, j)].im);
        for (k, (&x, &y)) in r.evre.iter().zip(&r.evim).enumerate() {
            (er[(k, 0)], ei[(k, 0)]) = (x, y);
        }
        p.scalars[2] = r.rcond;
        p.ints[2] = r.eig_failed as i32;
    }
    st
}

fn tb05ad_fortran(p: &mut Problem) -> Status {
    let (baleig, inita) = (pick(&BALEIG, p.ints[0]).1, pick(&INITA, p.ints[1]).1);
    let mut freq = [p.scalars[0], p.scalars[1]];
    let mut rcond = 0.0;
    let [a, b, c, gr, gi, hr, hi, er, ei] = mats_of(p) else { unreachable!() };
    let (n, m, pp) = (a.nrows(), b.ncols(), c.nrows());
    let mut g = vec![[0.0; 2]; (pp * m).max(1)];
    let mut h = vec![[0.0; 2]; (n * m).max(1)];
    let mut ldwork = dim((2 * n + 64 * n.max(m).max(pp)).max(1));
    let mut dwork = vec![0.0; ldwork as usize];
    let mut lzwork = dim((n * n + 2 * n).max(1));
    let mut zwork = vec![[0.0; 2]; lzwork as usize];
    let mut iwork = vec![0i32; n.max(1)];
    let (mut evre, mut evim) = (vec![0.0; n.max(1)], vec![0.0; n.max(1)]);
    let (mut nn, mut mm, mut np, mut lda, mut ldb, mut ldc) = (dim(n), dim(m), dim(pp), ld(a), ld(b), ld(c));
    let (mut ldg, mut ldh, mut info) = (dim(pp.max(1)), dim(n.max(1)), 0);
    unsafe {
        ffi::tb05ad_(&baleig, &inita, &mut nn, &mut mm, &mut np, &mut freq, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb,
            c.as_ptr_mut(), &mut ldc, &mut rcond, g.as_mut_ptr(), &mut ldg, evre.as_mut_ptr(), evim.as_mut_ptr(), h.as_mut_ptr(),
            &mut ldh, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, zwork.as_mut_ptr(), &mut lzwork, &mut info, 1, 1);
    }
    for j in 0..m {
        for i in 0..pp {
            (gr[(i, j)], gi[(i, j)]) = (g[j * pp + i][0], g[j * pp + i][1]);
        }
        for i in 0..n {
            (hr[(i, j)], hi[(i, j)]) = (h[j * n + i][0], h[j * n + i][1]);
        }
    }
    for k in 0..n {
        (er[(k, 0)], ei[(k, 0)]) = (evre[k], evim[k]);
    }
    p.scalars[2] = rcond;
    if info == 1 {
        p.ints[2] = 1;
        return Status::Ok;
    }
    Status::from_info(info)
}

/// RCOND is defined only for BALEIG = 'C'/'A'; eigenvalues only for INITA = 'G' with
/// BALEIG = 'B'/'E'/'A' (otherwise "not referenced").
fn tb05ad_clean(p: &mut Problem) {
    let (bal, general) = (p.ints[0], p.ints[1] == 0);
    if bal != 1 && bal != 4 {
        p.scalars[2] = 0.0;
    }
    if !(general && bal >= 2) {
        p.mats.truncate(7);
        return;
    }
    // The port's DGEBAL is LAPACK 3.0's (powers of 8, 1-norms, see src/la/dgebal.rs) while
    // the reference library links a newer LAPACK (powers of 2, 2-norms), so with balancing
    // the transformed A, B, C, H^-1 B and RCOND may differ by a diagonal scaling by design.
    // Compare the invariants: G(freq) and the eigenvalue set (sorted; |im| for conjugates).
    let n = p.mats[0].nrows();
    let mut ev: Vec<(f64, f64)> = (0..n).map(|k| (p.mats[7][(k, 0)], p.mats[8][(k, 0)].abs())).collect();
    ev.sort_by(|x, y| x.partial_cmp(y).unwrap());
    p.mats[7] = Mat::from_fn(n, 1, |k, _| ev[k].0);
    p.mats[8] = Mat::from_fn(n, 1, |k, _| ev[k].1);
    for k in [0, 1, 2, 5, 6] {
        p.mats[k] = Mat::zeros(0, 0);
    }
    p.scalars[2] = 0.0;
}

// ---- SG02AD: descriptor Riccati equation.
// mats = [A, E, B|G, Q|C, R|D, L, X, S, T, U, alfar, alfai, beta] (S, T, U leading 2n x 2n);
// scalars = [tol, rcondu, rcondl, pivotu, scale];
// ints = [dico, jobb, fact, uplo, jobl, scal, sort, acc, iwarn] ----

use rlicot::s::sb02::{Fact as SbFact, Jobb};
use rlicot::s::sg02::Sort;
const JOBB: [(Jobb, u8); 2] = [(Jobb::B, b'B'), (Jobb::G, b'G')];
const FACT: [(SbFact, u8); 4] = [(SbFact::None, b'N'), (SbFact::C, b'C'), (SbFact::D, b'D'), (SbFact::Both, b'B')];
const SORT: [(Sort, u8); 2] = [(Sort::Stable, b'S'), (Sort::Unstable, b'U')];

fn sg02ad_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut ints = modes(rng, &[2, 2, 4, 2, 2, 2, 2, 2]);
    ints.push(0);
    let (m, p) = (rng.random_range(1..=n.max(1)), rng.random_range(1..=n.max(1)));
    let jobb_g = ints[1] == 1;
    let (fact_c, fact_d) = (ints[2] == 1 || ints[2] == 3, ints[2] == 2 || ints[2] == 3);
    // With FACT = 'C'/'B', P >= N keeps Q = C'C positive definite, so no Hamiltonian
    // eigenvalue drifts to the stability boundary (where SG02AD warns or fails, INFO = 6).
    let p = if fact_c { n.max(m) } else if fact_d { p.max(m) } else { p };
    let mut e = random_mat(rng, n, n) * (1.0 / (n.max(1) as f64).sqrt());
    for i in 0..n {
        e[(i, i)] += 3.0; // nonsingular, well-conditioned E
    }
    // A stable pencil (shifted left, or contracted inside the unit circle) keeps X and the
    // system for X well conditioned, so the solution is comparable at every n.
    let a0 = random_mat(rng, n, n) * (1.0 / (n.max(1) as f64).sqrt());
    // For SORT = 'U' (anti-stabilizing X) the pencil is mirrored to be anti-stable, for
    // the same reason.
    let a = match (ints[0], ints[6]) {
        (0, 0) => a0 - &e * 1.0,
        (0, _) => a0 + &e * 1.0,
        (_, 0) => &e * 0.3 + a0 * 0.3,
        _ => &e * 3.0 + a0 * 0.5,
    };
    let b = random_mat(rng, n, m);
    let b = if jobb_g { &b * b.transpose() } else { b };
    let c = random_mat(rng, p, n);
    let q = if fact_c { c } else { c.transpose() * &c + Mat::<f64>::identity(n, n) };
    let d = random_mat(rng, p, m);
    let r = if jobb_g {
        Mat::zeros(1, 1)
    } else if fact_d {
        // D'D must be positive definite: give D full column rank.
        let mut d = random_mat(rng, p, m);
        for i in 0..m {
            d[(i, i)] += 3.0;
        }
        d
    } else {
        d.transpose() * &d + Mat::<f64>::identity(m, m) * 2.0
    };
    let l = if ints[4] == 1 && !jobb_g { random_mat(rng, n, m) * 0.1 } else { Mat::zeros(n, m) };
    let z = |r, c| Mat::zeros(r, c);
    let n2 = 2 * n;
    Problem {
        mats: vec![a, e, b, q, r, l, z(n, n), z(n2, n2), z(n2, n2), z(n2, n2), z(n2, 1), z(n2, 1), z(n2, 1)],
        scalars: vec![0.0, 0.0, 0.0, 0.0, 0.0],
        ints,
    }
}

fn copy_col(dst: &mut Mat<f64>, v: &[f64]) {
    for (k, &x) in v.iter().enumerate() {
        dst[(k, 0)] = x;
    }
}

fn sg02ad_rust(p: &mut Problem) -> Status {
    let i = p.ints.clone();
    let (dico, jobb, fact) = (pick(&DICO, i[0]).0, pick(&JOBB, i[1]).0, pick(&FACT, i[2]).0);
    let (uplo, sort) = (pick(&UPLO, i[3]).0, pick(&SORT, i[6]).0);
    let jobb_g = i[1] == 1;
    let tol = p.scalars[0];
    let ms = mats_of(p);
    let r = if jobb_g { None } else { Some(ms[4].as_ref()) };
    let l = if i[4] == 1 && !jobb_g { Some(ms[5].as_ref()) } else { None };
    let res = rlicot::s::sg02::sg02ad(dico, jobb, fact, uplo, sort, ms[0].as_ref(), ms[1].as_ref(), ms[2].as_ref(), ms[3].as_ref(),
        r, l, i[5] == 1, i[7] == 1, tol);
    let st = Status::from_result(&res);
    if let Ok(o) = res {
        let ms = mats_of(p);
        ms[6] = o.x;
        ms[7] = o.s;
        ms[8] = o.t;
        ms[9] = o.u;
        copy_col(&mut ms[10], &o.alfar);
        copy_col(&mut ms[11], &o.alfai);
        copy_col(&mut ms[12], &o.beta);
        p.scalars[1..].copy_from_slice(&[o.rcondu, o.rcondl.unwrap_or(0.0), o.pivotu.unwrap_or(0.0), o.scale]);
        p.ints[8] = o.iwarn as i32;
    }
    st
}

fn sg02ad_fortran(p: &mut Problem) -> Status {
    let i = p.ints.clone();
    let (dico, jobb, fact) = (pick(&DICO, i[0]).1, pick(&JOBB, i[1]).1, pick(&FACT, i[2]).1);
    let (uplo, sort) = (pick(&UPLO, i[3]).1, pick(&SORT, i[6]).1);
    let jobl = if i[4] == 1 { b'N' } else { b'Z' };
    let scal = if i[5] == 1 { b'G' } else { b'N' };
    let acc = if i[7] == 1 { b'R' } else { b'N' };
    let mut tol = p.scalars[0];
    let [a, e, b, q, r, l, x, s, t, u, ar, ai, be] = mats_of(p) else { unreachable!() };
    let n = a.nrows();
    let m = if i[1] == 1 { 0 } else { b.ncols() };
    let pp = match i[2] { 1 | 3 => q.nrows(), 2 => r.nrows(), _ => 0 };
    let ls = (2 * n + m).max(1);
    let mut sb = vec![0.0; ls * ls];
    let mut tb = vec![0.0; ls * 2 * n.max(1)];
    let mut ub = vec![0.0; (2 * n).max(1) * 2 * n.max(1)];
    let (mut alfar, mut alfai, mut beta) = (vec![0.0; 2 * n + 1], vec![0.0; 2 * n + 1], vec![0.0; 2 * n + 1]);
    let mut ldwork = dim((7 * (2 * n + 1) + 16).max(16 * n).max(2 * n + m).max(3 * m) + 64 * (2 * n + m + 1));
    let mut dwork = vec![0.0; ldwork as usize];
    let mut iwork = vec![0i32; m.max(2 * n).max(1)];
    let mut bwork = vec![0i32; 2 * n + 1];
    let (mut nn, mut mm, mut np, mut rcondu, mut iwarn, mut info) = (dim(n), dim(m), dim(pp), 0.0, 0, 0);
    let (mut lda, mut lde, mut ldb, mut ldq, mut ldr, mut ldl, mut ldx) = (ld(a), ld(e), ld(b), ld(q), ld(r), ld(l), ld(x));
    let (mut lds, mut ldt, mut ldu) = (dim(ls), dim(ls), dim((2 * n).max(1)));
    unsafe {
        ffi::sg02ad_(&dico, &jobb, &fact, &uplo, &jobl, &scal, &sort, &acc, &mut nn, &mut mm, &mut np, a.as_ptr_mut(), &mut lda,
            e.as_ptr_mut(), &mut lde, b.as_ptr_mut(), &mut ldb, q.as_ptr_mut(), &mut ldq, r.as_ptr_mut(), &mut ldr, l.as_ptr_mut(),
            &mut ldl, &mut rcondu, x.as_ptr_mut(), &mut ldx, alfar.as_mut_ptr(), alfai.as_mut_ptr(), beta.as_mut_ptr(),
            sb.as_mut_ptr(), &mut lds, tb.as_mut_ptr(), &mut ldt, ub.as_mut_ptr(), &mut ldu, &mut tol, iwork.as_mut_ptr(),
            dwork.as_mut_ptr(), &mut ldwork, bwork.as_mut_ptr(), &mut iwarn, &mut info, 1, 1, 1, 1, 1, 1, 1, 1);
    }
    let n2 = 2 * n;
    *s = Mat::from_fn(n2, n2, |r, c| sb[c * ls + r]);
    *t = Mat::from_fn(n2, n2, |r, c| tb[c * ls + r]);
    *u = Mat::from_fn(n2, n2, |r, c| ub[c * n2.max(1) + r]);
    copy_col(ar, &alfar[..n2]);
    copy_col(ai, &alfai[..n2]);
    copy_col(be, &beta[..n2]);
    p.scalars[1..].copy_from_slice(&[rcondu, dwork[1], dwork[2], dwork[3]]);
    p.ints[8] = iwarn;
    Status::from_info(info)
}

/// DWORK(2) (rcondl) is defined only for JOBB = 'B' and N > 0, DWORK(3) (pivot growth)
/// only for ACC = 'R'; RCONDU and the DWORK values only when N > 0.
fn sg02ad_clean(p: &mut Problem) {
    let n = p.mats[0].nrows();
    // S, T, U and the (alpha, beta) scaling are fixed only up to the QZ path (signs,
    // order inside each deflating subspace): compare X, which they determine, and the
    // eigenvalue sets of the selected and remaining halves, each sorted (|im| for conjugates).
    for k in 7..10 {
        p.mats[k] = Mat::zeros(0, 0);
    }
    // Real parts and |imaginary parts| are sorted separately, so near-ties in one do not
    // reorder the other.
    let eig = |k: usize, im: bool| {
        let (ar, ai, b) = (p.mats[10][(k, 0)], p.mats[11][(k, 0)], p.mats[12][(k, 0)]);
        match (b == 0.0, im) {
            (true, false) => f64::INFINITY,
            (true, true) => 0.0,
            (false, false) => ar / b,
            (false, true) => (ai / b).abs(),
        }
    };
    let mut re: Vec<f64> = (0..2 * n).map(|k| eig(k, false)).collect();
    let mut im: Vec<f64> = (0..2 * n).map(|k| eig(k, true)).collect();
    for v in [&mut re, &mut im] {
        for half in v.chunks_mut(n.max(1)) {
            half.sort_by(|x, y| x.partial_cmp(y).unwrap());
        }
    }
    p.mats[10] = Mat::from_fn(2 * n, 1, |k, _| re[k]);
    p.mats[11] = Mat::from_fn(2 * n, 1, |k, _| im[k]);
    p.mats.truncate(12);
    // RCONDU (condition of U11) and DWORK(3) (pivot growth of its LU) depend on the Schur
    // basis chosen above, so they agree only in magnitude: they are not compared.
    p.scalars[1] = 0.0;
    p.scalars[3] = 0.0;
    if p.ints[1] == 1 || n == 0 {
        p.scalars[2] = 0.0;
    }
    if n == 0 {
        p.scalars[4] = 0.0;
    }
}

/// B must be 9 x 2 but is 8 x 2: Rust "B", Fortran LDB < N (INFO = -10).
fn tb05ad_bad_b() -> Problem {
    let z = |r, c| Mat::zeros(r, c);
    Problem {
        mats: vec![ones(BAD_N, BAD_N), ones(SHORT, 2), ones(2, BAD_N), z(2, 2), z(2, 2), z(BAD_N, 2), z(BAD_N, 2), z(BAD_N, 1), z(BAD_N, 1)],
        scalars: vec![0.5, 0.5, 0.0],
        ints: vec![0, 0, 0],
    }
}
