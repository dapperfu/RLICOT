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
    Case { name: "ab13cd", sizes: ITER_SIZES, make: ab13cd_make, rust: ab13cd_rust, fortran: ab13cd_fortran, clean: drop_mats, tol_k: 64.0, known_mismatch: Some("Not a port bug. AB13CD stops when no Hamiltonian eigenvalue passes SB02CX, an absolute |Re| < 100*eps test. gdb on n=3 seed=8: Rust's last Hamiltonian has truly imaginary eigenvalues at w = 2.1577 and 2.3932 (bracketing the true peak, 1.29275 at w = 2.271 on a dense grid) with computed real parts 8.2e-14 and 8.4e-14, so it stops at 1.29254; Fortran stops earlier the same way at 1.28717. Which crossings pass is decided by rounding, so hnorm is not comparable."), ..Case::DEFAULT },
    Case { name: "ab13dd", sizes: ITER_SIZES, make: ab13dd_make, rust: ab13dd_rust, fortran: ab13dd_fortran, clean: drop_mats, tol_k: 64.0, illegal: &[ab13dd_bad_tol as fn() -> Problem], known_mismatch: Some("Fortran-side difference, not a port bug. Checked with gdb against a dense frequency grid on the four failing seeds (n=2 seed=11, n=3 seeds 4 and 11, n=5 seed=1, all discrete): Rust's gpeak and fpeak equal the grid maximum (e.g. 0.943776 at w = 2.0249), while Fortran returns a lower local peak (0.931965 at w = 1.6163), up to 1.3% low in gain. The Rust call can also run for minutes inside faer's QZ reordering via dgges."), ..Case::DEFAULT },
    Case { name: "ab13dx", sizes: ITER_SIZES, make: ab13dx_make, rust: ab13dx_rust, fortran: ab13dx_fortran, clean: drop_mats, tol_k: 1024.0, ..Case::DEFAULT },
    Case { name: "ab13ed", sizes: ITER_SIZES, make: radius_make, rust: ab13ed_rust, fortran: ab13ed_fortran, clean: drop_mats, tol_k: 64.0, ..Case::DEFAULT },
    Case { name: "ab13fd", sizes: ITER_SIZES, make: radius_make, rust: ab13fd_rust, fortran: ab13fd_fortran, clean: ab13fd_clean, tol_k: 1024.0, ..Case::DEFAULT },
    Case { name: "ab13md", sizes: MU_SIZES, make: ab13md_make, rust: ab13md_rust, fortran: ab13md_fortran, tol_k: 1024.0, ..Case::DEFAULT },
    Case { name: "ag08bd", sizes: ITER_SIZES, make: ag08bd_make, rust: ag08bd_rust, fortran: ag08bd_fortran, clean: ag08bd_clean, tol_k: 64.0, illegal: &[ag08bd_bad_tol as fn() -> Problem], ..Case::DEFAULT },
    Case { name: "ag08by", sizes: ITER_SIZES, make: ag08by_make, rust: ag08by_rust, fortran: ag08by_fortran, clean: ag08by_clean, tol_k: 64.0, illegal: &[ag08by_bad_svlmax as fn() -> Problem], ..Case::DEFAULT },
];

fn wsp(n: usize, m: usize, p: usize) -> usize {
    let k = n + m + p + 4;
    20 * k * k + 1000
}

/// Inputs the Fortran overwrites but the Rust leaves untouched are not outputs: drop them.
fn drop_mats(p: &mut Problem) {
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

/// Continuous-time stable A: random spectrum of radius about 0.6 shifted left by 1.5.
fn stable_c(rng: &mut SmallRng, n: usize) -> Mat<f64> {
    let s = 1.0 / (n.max(1) as f64).sqrt();
    let r = random_mat(rng, n, n);
    Mat::from_fn(n, n, |i, j| r[(i, j)] * s - if i == j { 1.5 } else { 0.0 })
}

/// Discrete-time stable A: spectral radius about 0.3.
fn stable_d(rng: &mut SmallRng, n: usize) -> Mat<f64> {
    let s = 0.5 / (n.max(1) as f64).sqrt();
    let r = random_mat(rng, n, n);
    Mat::from_fn(n, n, |i, j| r[(i, j)] * s)
}

/// Well-conditioned E = I + small perturbation.
fn near_identity(rng: &mut SmallRng, n: usize) -> Mat<f64> {
    let s = 0.2 / (n.max(1) as f64).sqrt();
    let r = random_mat(rng, n, n);
    Mat::from_fn(n, n, |i, j| r[(i, j)] * s + if i == j { 1.0 } else { 0.0 })
}

fn sys_dims(n: usize) -> (usize, usize) {
    (n / 2 + 1, n / 3 + 1)
}

// ---- AB13CD: H-infinity norm. mats = [A, B, C, D]; scalars = [tol, hnorm, fpeak] ----

fn ab13cd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, np) = sys_dims(n);
    Problem {
        mats: vec![stable_c(rng, n), random_mat(rng, n, m), random_mat(rng, np, n), random_mat(rng, np, m)],
        scalars: vec![1e-9, 0.0, 0.0],
        ..Default::default()
    }
}

fn ab13cd_rust(p: &mut Problem) -> Status {
    let [a, b, c, d] = &p.mats[..] else { unreachable!() };
    let r = ab13::ab13cd(a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), p.scalars[0]);
    if let Ok((h, f)) = r {
        p.scalars[1..].copy_from_slice(&[h, f]);
    }
    Status::from_result(&r)
}

fn ab13cd_fortran(p: &mut Problem) -> Status {
    let mut tol = p.scalars[0];
    let [a, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let (n, m, np) = (a.nrows(), b.ncols(), c.nrows());
    let w = wsp(n, m, np);
    let (mut dwork, mut cwork) = (vec![0.0; w], vec![[0.0; 2]; w]);
    let (mut iwork, mut bwork) = (vec![0i32; n + 1], vec![0i32; 2 * n + 1]);
    let (mut nn, mut mm, mut pp, mut lw, mut lc, mut info) = (dim(n), dim(m), dim(np), dim(w), dim(w), 0);
    let (mut lda, mut ldb, mut ldc, mut ldd) = (ld(a), ld(b), ld(c), ld(d));
    let h = unsafe {
        ffi::ab13cd_(
            &mut nn, &mut mm, &mut pp, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc,
            d.as_ptr_mut(), &mut ldd, &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut lw, cwork.as_mut_ptr(),
            &mut lc, bwork.as_mut_ptr(), &mut info,
        )
    };
    if info == 0 {
        p.scalars[1..].copy_from_slice(&[h, dwork[1]]);
    }
    Status::from_info(info)
}

// ---- AB13DD: L-infinity norm. mats = [A, E, B, C, D]; ints = [dico, jobe, equil, jobd]; scalars = [tol, f0, f1, g0, g1] ----

fn ab13dd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = sys_dims(n);
    let ints = modes(rng, &[2, 2, 2, 2]);
    let a = if ints[0] == 0 { stable_c(rng, n) } else { stable_d(rng, n) };
    Problem {
        mats: vec![a, near_identity(rng, n), random_mat(rng, n, m), random_mat(rng, p, n), random_mat(rng, p, m)],
        ints,
        scalars: vec![1e-10, 0.0, 1.0, 0.0, 0.0],
    }
}

fn ab13dd_bad_tol() -> Problem {
    let mut p = ab13dd_make(3, &mut crate::rng(0));
    p.scalars[0] = 1.0;
    p
}

fn ab13dd_rust(p: &mut Problem) -> Status {
    let dico = pick(&DICO, p.ints[0]).0;
    let jobe = [ab13::Ab13ddJobe::General, ab13::Ab13ddJobe::Identity][p.ints[1] as usize];
    let jobd = [ab13::Ab13ddJobd::D, ab13::Ab13ddJobd::Zero][p.ints[3] as usize];
    let [a, e, b, c, d] = &p.mats[..] else { unreachable!() };
    let r = ab13::ab13dd(dico, jobe, p.ints[2] == 0, jobd, [p.scalars[1], p.scalars[2]], a.as_ref(), e.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), p.scalars[0]);
    if let Ok(o) = &r {
        p.scalars[1..].copy_from_slice(&[o.fpeak[0], o.fpeak[1], o.gpeak[0], o.gpeak[1]]);
    }
    Status::from_result(&r)
}

fn ab13dd_fortran(p: &mut Problem) -> Status {
    let dico = pick(&DICO, p.ints[0]).1;
    let jobe = [b'G', b'I'][p.ints[1] as usize];
    let equil = [b'S', b'N'][p.ints[2] as usize];
    let jobd = [b'D', b'Z'][p.ints[3] as usize];
    let mut tol = p.scalars[0];
    let mut fpeak = [p.scalars[1], p.scalars[2]];
    let mut gpeak = [0.0; 2];
    let [a, e, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let (n, m, np) = (a.nrows(), b.ncols(), c.nrows());
    let w = wsp(n, m, np);
    let (mut dwork, mut cwork) = (vec![0.0; w], vec![[0.0; 2]; w]);
    let (mut iwork, mut bwork) = (vec![0i32; n + 1], vec![0i32; 2 * n + 1]);
    let (mut nn, mut mm, mut pp, mut lw, mut lc, mut info) = (dim(n), dim(m), dim(np), dim(w), dim(w), 0);
    let (mut lda, mut lde, mut ldb, mut ldc, mut ldd) = (ld(a), ld(e), ld(b), ld(c), ld(d));
    unsafe {
        ffi::ab13dd_(
            &dico, &jobe, &equil, &jobd, &mut nn, &mut mm, &mut pp, fpeak.as_mut_ptr(), a.as_ptr_mut(), &mut lda,
            e.as_ptr_mut(), &mut lde, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd,
            gpeak.as_mut_ptr(), &mut tol, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut lw, cwork.as_mut_ptr(), &mut lc,
            bwork.as_mut_ptr(), &mut info, 1, 1, 1, 1,
        );
    }
    if info == 0 {
        p.scalars[1..].copy_from_slice(&[fpeak[0], fpeak[1], gpeak[0], gpeak[1]]);
    }
    Status::from_info(info)
}

// ---- AB13DX: singular values of G(lambda). mats = [A (Hessenberg), E (upper triangular), B, C, D]; ints = [dico, jobe, jobd]; scalars = [omega] + svs ----

fn ab13dx_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, p) = sys_dims(n);
    // Stable A keeps lambda*E - A well conditioned on the frequency axis, so the
    // singular values are not amplified round-off.
    let ints = modes(rng, &[2, 2, 2]);
    let mut a = if ints[0] == 0 { stable_c(rng, n) } else { stable_d(rng, n) };
    crate::keep_band(&mut a, 1, n);
    let mut e = near_identity(rng, n);
    keep_triangle(&mut e, true);
    let omega = if rng.random_range(0..4) == 0 { 0.0 } else { rng.random_range(0.0..3.0) };
    Problem { mats: vec![a, e, random_mat(rng, n, m), random_mat(rng, p, n), random_mat(rng, p, m)], ints, scalars: vec![omega] }
}

fn ab13dx_rust(p: &mut Problem) -> Status {
    let dico = pick(&DICO, p.ints[0]).0;
    let jobe = [ab13::Ab13dxJobe::General, ab13::Ab13dxJobe::Identity][p.ints[1] as usize];
    let jobd = [ab13::Ab13dxJobd::D, ab13::Ab13dxJobd::Zero][p.ints[2] as usize];
    let [a, e, b, c, d] = &p.mats[..] else { unreachable!() };
    let e = (p.ints[1] == 0).then(|| e.as_ref());
    let d = (p.ints[2] == 0).then(|| d.as_ref());
    let r = ab13::ab13dx(dico, jobe, jobd, p.scalars[0], a.as_ref(), e, b.as_ref(), c.as_ref(), d);
    if let Ok(s) = &r {
        p.scalars.extend(s);
    }
    Status::from_result(&r)
}

fn ab13dx_fortran(p: &mut Problem) -> Status {
    let dico = pick(&DICO, p.ints[0]).1;
    let jobe = [b'G', b'I'][p.ints[1] as usize];
    let jobd = [b'D', b'Z'][p.ints[2] as usize];
    let mut omega = p.scalars[0];
    let [a, e, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let (n, m, np) = (a.nrows(), b.ncols(), c.nrows());
    let w = wsp(n, m, np);
    let (mut dwork, mut cwork, mut iwork) = (vec![0.0; w], vec![[0.0; 2]; w], vec![0i32; n + 1]);
    let (mut nn, mut mm, mut pp, mut lw, mut lc, mut info) = (dim(n), dim(m), dim(np), dim(w), dim(w), 0);
    let (mut lda, mut lde, mut ldb, mut ldc, mut ldd) = (ld(a), ld(e), ld(b), ld(c), ld(d));
    let s0 = unsafe {
        ffi::ab13dx_(
            &dico, &jobe, &jobd, &mut nn, &mut mm, &mut pp, &mut omega, a.as_ptr_mut(), &mut lda, e.as_ptr_mut(),
            &mut lde, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, iwork.as_mut_ptr(),
            dwork.as_mut_ptr(), &mut lw, cwork.as_mut_ptr(), &mut lc, &mut info, 1, 1, 1,
        )
    };
    if info == 0 {
        // With N = 0 and JOBD = 'Z' only the function value is defined (the Rust side returns one value).
        let k = if n == 0 && jobd == b'Z' { 1 } else { m.min(np) };
        p.scalars.push(s0);
        p.scalars.extend(&dwork[1..k.max(1)]);
    }
    Status::from_info(info)
}

// ---- AB13ED / AB13FD: complex stability radius. mats = [A]; scalars = [tol, out1, out2]; ints = [within_tol] (AB13FD) ----

fn radius_make(n: usize, rng: &mut SmallRng) -> Problem {
    let tol = [9.0, 0.0, 1e-3][rng.random_range(0..3)];
    Problem { mats: vec![stable_c(rng, n)], scalars: vec![tol, 0.0, 0.0], ..Default::default() }
}

fn ab13ed_rust(p: &mut Problem) -> Status {
    let r = ab13::ab13ed(p.mats[0].as_ref(), p.scalars[0]);
    if let Ok((lo, hi)) = r {
        p.scalars[1..].copy_from_slice(&[lo, hi]);
    }
    Status::from_result(&r)
}

fn ab13ed_fortran(p: &mut Problem) -> Status {
    let a = &mut p.mats[0];
    let n = a.nrows();
    let w = wsp(n, 0, 0);
    let mut dwork = vec![0.0; w];
    let (mut nn, mut lda, mut lw, mut info, mut tol) = (dim(n), ld(a), dim(w), 0, p.scalars[0]);
    let (mut lo, mut hi) = (0.0, 0.0);
    unsafe { ffi::ab13ed_(&mut nn, a.as_ptr_mut(), &mut lda, &mut lo, &mut hi, &mut tol, dwork.as_mut_ptr(), &mut lw, &mut info) };
    if info == 0 {
        p.scalars[1..].copy_from_slice(&[lo, hi]);
    }
    Status::from_info(info)
}

fn ab13fd_rust(p: &mut Problem) -> Status {
    let r = ab13::ab13fd(p.mats[0].as_ref(), p.scalars[0]);
    if let Ok((beta, omega, within)) = r {
        p.scalars[1..].copy_from_slice(&[beta, omega]);
        p.ints = vec![i32::from(within)];
    }
    Status::from_result(&r)
}

fn ab13fd_fortran(p: &mut Problem) -> Status {
    let a = &mut p.mats[0];
    let n = a.nrows();
    let w = wsp(n, 0, 0);
    let (mut dwork, mut cwork) = (vec![0.0; w], vec![[0.0; 2]; w]);
    let (mut nn, mut lda, mut lw, mut lc, mut info, mut tol) = (dim(n), ld(a), dim(w), dim(w), 0, p.scalars[0]);
    let (mut beta, mut omega) = (0.0, 0.0);
    unsafe {
        ffi::ab13fd_(&mut nn, a.as_ptr_mut(), &mut lda, &mut beta, &mut omega, &mut tol, dwork.as_mut_ptr(), &mut lw, cwork.as_mut_ptr(), &mut lc, &mut info)
    };
    // INFO = 1 is a warning with valid outputs; the Rust port returns it as `within_tol = false`.
    if info == 0 || info == 1 {
        p.scalars[1..].copy_from_slice(&[beta, omega]);
        p.ints = vec![i32::from(info == 0)];
        return Status::Ok;
    }
    Status::from_info(info)
}

/// Only beta is compared: omega minimises a flat function and the tolerance warning flag
/// depends on rounding near the minimum, so both legitimately differ between the two codes.
fn ab13fd_clean(p: &mut Problem) {
    p.mats.clear();
    p.ints.clear();
    p.scalars[2] = 0.0;
}

// ---- AB13MD: mu upper bound. mats = [Re Z, Im Z, X (len x 1)] -> + [D, G]; ints = [m, nblock.., itype..]; scalars = [bound] ----

fn ab13md_make(n: usize, rng: &mut SmallRng) -> Problem {
    // The Rust iteration takes over a minute at n = 64; the comparison caps the order at 17.
    let n = n.min(17);
    let mut nblock = Vec::new();
    let mut left = n;
    while left > 0 {
        let s = rng.random_range(1..=left.min(3));
        nblock.push(s as i32);
        left -= s;
    }
    if nblock.is_empty() {
        nblock.push(0);
    }
    let itype: Vec<i32> = nblock.iter().map(|&s| if s == 1 && rng.random_range(0..2) == 0 { 1 } else { 2 }).collect();
    let mr = itype.iter().filter(|&&t| t == 1).count();
    let lx = (nblock.len() + mr).max(2) - 1;
    let mut ints = vec![nblock.len() as i32];
    ints.extend(&nblock);
    ints.extend(&itype);
    Problem { mats: vec![random_mat(rng, n, n), random_mat(rng, n, n), Mat::zeros(lx, 1)], ints, scalars: vec![0.0] }
}

fn ab13md_blocks(p: &Problem) -> (Vec<i32>, Vec<i32>) {
    let m = p.ints[0] as usize;
    (p.ints[1..=m].to_vec(), p.ints[m + 1..=2 * m].to_vec())
}

fn ab13md_rust(p: &mut Problem) -> Status {
    let (nb, it) = ab13md_blocks(p);
    let n = p.mats[0].nrows();
    let z = Mat::from_fn(n, n, |i, j| c64::new(p.mats[0][(i, j)], p.mats[1][(i, j)]));
    let nblock: Vec<usize> = nb.iter().map(|&b| b as usize).collect();
    let itype: Vec<ab13::BlockType> = it.iter().map(|&t| if t == 1 { ab13::BlockType::Real } else { ab13::BlockType::Complex }).collect();
    let mut x: Vec<f64> = (0..p.mats[2].nrows()).map(|i| p.mats[2][(i, 0)]).collect();
    let r = ab13::ab13md(ab13::Ab13mdFact::NoInfo, z.as_ref(), &nblock, &itype, &mut x);
    if let Ok(o) = &r {
        p.scalars[0] = o.bound;
        p.mats[2] = Mat::from_fn(x.len(), 1, |i, _| x[i]);
        p.mats.push(Mat::from_fn(n, 1, |i, _| o.d[i]));
        p.mats.push(Mat::from_fn(n, 1, |i, _| o.g[i]));
    }
    Status::from_result(&r)
}

fn ab13md_fortran(p: &mut Problem) -> Status {
    let (mut nb, mut it) = ab13md_blocks(p);
    let n = p.mats[0].nrows();
    let mut z: Vec<[f64; 2]> = (0..n * n).map(|k| [p.mats[0][(k % n, k / n)], p.mats[1][(k % n, k / n)]]).collect();
    z.push([0.0; 2]);
    let m = nb.len();
    let mut x: Vec<f64> = (0..p.mats[2].nrows()).map(|i| p.mats[2][(i, 0)]).collect();
    let (mut d, mut g) = (vec![0.0; n + 1], vec![0.0; n + 1]);
    let lw = 2 * n * n * m + 9 * m * m + n * m + 11 * n + 33 * m + 5 * n + 2 * n * 64 + 100;
    let lz = 6 * n * n * m + 12 * n * n + 6 * m + 6 * n + n * 64 + 100;
    let (mut dwork, mut zwork, mut iwork) = (vec![0.0; lw], vec![[0.0; 2]; lz], vec![0i32; 4 * m + n + 2]);
    let (mut nn, mut ldz, mut mm, mut ldw, mut ldzw, mut info, mut bound) = (dim(n), dim(n.max(1)), dim(m), dim(lw), dim(lz), 0, 0.0);
    unsafe {
        ffi::ab13md_(
            &b'N', &mut nn, z.as_mut_ptr(), &mut ldz, &mut mm, nb.as_mut_ptr(), it.as_mut_ptr(), x.as_mut_ptr(), &mut bound,
            d.as_mut_ptr(), g.as_mut_ptr(), iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldw, zwork.as_mut_ptr(), &mut ldzw, &mut info, 1,
        )
    };
    if info == 0 {
        p.scalars[0] = bound;
        p.mats[2] = Mat::from_fn(x.len(), 1, |i, _| x[i]);
        p.mats.push(Mat::from_fn(n, 1, |i, _| d[i]));
        p.mats.push(Mat::from_fn(n, 1, |i, _| g[i]));
    }
    Status::from_info(info)
}

// ---- AG08BD: zeros of a descriptor system. mats = [A (LxN), E, B, C, D]; ints = [equil] + structure; scalars = [tol] ----

fn ag08bd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let l = n + rng.random_range(0..2);
    let (m, p) = (rng.random_range(0..3), rng.random_range(0..3));
    let mut e = random_mat(rng, l, n);
    // Make E rank deficient sometimes, so infinite structure appears.
    if n > 1 && rng.random_range(0..2) == 0 {
        for i in 0..l {
            e[(i, n - 1)] = 0.0;
        }
    }
    let tol = [0.0, 1e-10][rng.random_range(0..2)];
    Problem {
        mats: vec![random_mat(rng, l, n), e, random_mat(rng, l, m), random_mat(rng, p, n), random_mat(rng, p, m)],
        ints: vec![rng.random_range(0..2)],
        scalars: vec![tol],
    }
}

fn ag08bd_bad_tol() -> Problem {
    let mut p = ag08bd_make(3, &mut crate::rng(1));
    p.scalars[0] = 1.0;
    p
}

fn ag08bd_rust(p: &mut Problem) -> Status {
    let equil = [ag08::Equil::Scale, ag08::Equil::NoScale][p.ints[0] as usize];
    let [a, e, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let r = ag08::ag08bd(equil, a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), d.as_ref(), p.scalars[0]);
    if let Ok(o) = &r {
        let u = |v: &[usize]| v.iter().map(|&x| x as i32).collect::<Vec<_>>();
        p.ints.extend([o.nfz, o.nrank, o.niz, o.dinfz, o.kronr.len(), o.infe.len(), o.kronl.len()].map(|x| x as i32));
        p.ints.extend(u(&o.infz[..o.dinfz]));
        p.ints.extend(u(&o.kronr));
        p.ints.extend(u(&o.infe));
        p.ints.extend(u(&o.kronl));
    }
    Status::from_result(&r)
}

fn ag08bd_fortran(p: &mut Problem) -> Status {
    let equil = [b'S', b'N'][p.ints[0] as usize];
    let mut tol = p.scalars[0];
    let [a, e, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let (l, n, m, np) = (a.nrows(), a.ncols(), b.ncols(), c.nrows());
    let k = l + n + m + np + 2;
    let ldw = (np + l).max(m + n).pow(2) + 5 * (np + l).max(m + n) + 4 * (l + n) + 100;
    let (mut infz, mut kronr, mut infe, mut kronl) = (vec![0i32; k], vec![0i32; k], vec![0i32; k], vec![0i32; k]);
    let (mut iwork, mut dwork) = (vec![0i32; n + m + 2], vec![0.0; ldw]);
    let (mut ll, mut nn, mut mm, mut pp, mut lw, mut info) = (dim(l), dim(n), dim(m), dim(np), dim(ldw), 0);
    let (mut lda, mut lde, mut ldb, mut ldc, mut ldd) = (ld(a), ld(e), ld(b), ld(c), ld(d));
    let mut s = [0i32; 7];
    let [nfz, nrank, niz, dinfz, nkror, ninfe, nkrol] = &mut s;
    unsafe {
        ffi::ag08bd_(
            &equil, &mut ll, &mut nn, &mut mm, &mut pp, a.as_ptr_mut(), &mut lda, e.as_ptr_mut(), &mut lde, b.as_ptr_mut(),
            &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, nfz, nrank, niz, dinfz, nkror, ninfe, nkrol,
            infz.as_mut_ptr(), kronr.as_mut_ptr(), infe.as_mut_ptr(), kronl.as_mut_ptr(), &mut tol, iwork.as_mut_ptr(),
            dwork.as_mut_ptr(), &mut lw, &mut info, 1,
        )
    };
    if info == 0 {
        p.ints.extend(s);
        p.ints.extend(&infz[..s[3] as usize]);
        p.ints.extend(&kronr[..s[4] as usize]);
        p.ints.extend(&infe[..s[5] as usize]);
        p.ints.extend(&kronl[..s[6] as usize]);
    }
    Status::from_info(info)
}

/// Only the leading NFZ x NFZ parts of A and E (the pencil Af - lambda Ef) are specified on exit.
fn ag08bd_clean(p: &mut Problem) {
    let nfz = p.ints[1] as usize;
    for a in &mut p.mats[..2] {
        for j in 0..a.ncols() {
            for i in 0..a.nrows() {
                if i >= nfz || j >= nfz {
                    a[(i, j)] = 0.0;
                }
            }
        }
    }
    p.mats.truncate(2);
}

// ---- AG08BY: reduction step. mats = [ABCD ((n+p) x (m+n)), E (n x n upper triangular)]; ints = [first, m] + structure; scalars = [svlmax, tol] ----

fn ag08by_make(n: usize, rng: &mut SmallRng) -> Problem {
    let first = rng.random_range(0..2);
    let m = rng.random_range(0..3);
    let p = if first == 1 { rng.random_range(0..3) } else { m + rng.random_range(0..2) };
    let mut abcd = random_mat(rng, n + p, m + n);
    if first == 0 {
        // D (rows n.., columns ..m) has full column rank with its last M rows upper triangular.
        for j in 0..m {
            for i in n + p - m + j + 1..n + p {
                abcd[(i, j)] = 0.0;
            }
            abcd[(n + p - m + j, j)] = 1.0 + abcd[(n + p - m + j, j)].abs();
        }
    }
    let mut e = near_identity(rng, n);
    keep_triangle(&mut e, true);
    let fro = abcd.norm_l2();
    let svlmax = [0.0, fro][rng.random_range(0..2)];
    Problem { mats: vec![abcd, e], ints: vec![first, m as i32], scalars: vec![svlmax, [0.0, 1e-10][rng.random_range(0..2)]] }
}

fn ag08by_bad_svlmax() -> Problem {
    let mut p = ag08by_make(3, &mut crate::rng(2));
    p.scalars[0] = -1.0;
    p
}

fn ag08by_rust(p: &mut Problem) -> Status {
    let [abcd, e] = &mut p.mats[..] else { unreachable!() };
    let r = ag08::ag08by(p.ints[0] == 1, p.scalars[0], abcd.as_mut(), e.as_mut(), p.scalars[1]);
    if let Ok(o) = &r {
        p.ints.extend([o.nr, o.pr, o.ninfz, o.dinfz, o.nkronl].map(|x| x as i32));
        p.ints.extend(o.infz[..o.dinfz].iter().map(|&x| x as i32));
        p.ints.extend(o.kronl[..o.nkronl].iter().map(|&x| x as i32));
    }
    Status::from_result(&r)
}

fn ag08by_fortran(p: &mut Problem) -> Status {
    let (mut first, m) = (p.ints[0], p.ints[1] as usize);
    let (mut svlmax, mut tol) = (p.scalars[0], p.scalars[1]);
    let [abcd, e] = &mut p.mats[..] else { unreachable!() };
    let n = e.nrows();
    let np = abcd.nrows() - n;
    let k = n + m + np + 2;
    let (mut infz, mut kronl, mut iwork) = (vec![0i32; k], vec![0i32; k], vec![0i32; m + 1]);
    let mut dwork = vec![0.0; 5 * k + 3 * m + 100];
    let (mut nn, mut mm, mut pp, mut lda, mut lde, mut info) = (dim(n), dim(m), dim(np), ld(abcd), ld(e), 0);
    let mut s = [0i32; 5];
    let [nr, pr, ninfz, dinfz, nkronl] = &mut s;
    unsafe {
        ffi::ag08by_(
            &mut first, &mut nn, &mut mm, &mut pp, &mut svlmax, abcd.as_ptr_mut(), &mut lda, e.as_ptr_mut(), &mut lde,
            nr, pr, ninfz, dinfz, nkronl, infz.as_mut_ptr(), kronl.as_mut_ptr(), &mut tol, iwork.as_mut_ptr(),
            dwork.as_mut_ptr(), &mut info,
        )
    };
    if info == 0 {
        p.ints.extend(s);
        p.ints.extend(&infz[..s[3] as usize]);
        p.ints.extend(&kronl[..s[4] as usize]);
    }
    Status::from_info(info)
}

/// Only the leading (NR+PR) x (M+NR) part of ABCD and NR x NR part of E are specified on exit.
fn ag08by_clean(p: &mut Problem) {
    let (m, nr, pr) = (p.ints[1] as usize, p.ints[2] as usize, p.ints[3] as usize);
    let keep = [(nr + pr, m + nr), (nr, nr)];
    for (a, (r, c)) in p.mats.iter_mut().zip(keep) {
        for j in 0..a.ncols() {
            for i in 0..a.nrows() {
                if i >= r || j >= c {
                    a[(i, j)] = 0.0;
                }
            }
        }
    }
}
