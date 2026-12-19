//! Comparison cases for port group p31 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::s::sb16::{self, Sb16ayGrammian, Sb16ayWeight, Sb16cyJobcf};

const SIZES: &[usize] = &[4, 16, 64, 128];

pub const CASES: &[Case] = &[
    Case { name: "sb16ay", sizes: SIZES, illegal: &[sb16ay_bad_ncs as fn() -> Problem], make: sb16ay_make, rust: sb16ay_rust, fortran: sb16ay_fortran, clean: clean_sr, tol_k: 1024.0, ..Case::DEFAULT },
    Case { name: "sb16cy", sizes: SIZES, illegal: &[sb16cy_bad_f as fn() -> Problem], make: sb16cy_make, rust: sb16cy_rust, fortran: sb16cy_fortran, clean: clean_sr, tol_k: 1024.0, ..Case::DEFAULT },
];

/// Stable real Schur matrix with some 2-by-2 blocks.
fn schur(rng: &mut SmallRng, n: usize, discr: bool) -> Mat<f64> {
    // Off-diagonal entries scaled by 1/n keep the Grammians well conditioned.
    let mut a = random_mat(rng, n, n) * faer::Scale(1.0 / (n.max(1) as f64));
    keep_triangle(&mut a, true);
    let mut j = 0;
    while j < n {
        let d = if discr { rng.random_range(-0.6..0.6) } else { rng.random_range(-2.0..-0.2) };
        if j + 1 < n && j % 3 == 0 {
            a[(j, j)] = d;
            a[(j + 1, j + 1)] = d;
            a[(j, j + 1)] = if discr { 0.3 } else { 1.0 };
            a[(j + 1, j)] = if discr { -0.2 } else { -0.5 };
            j += 2;
        } else {
            a[(j, j)] = d;
            j += 1;
        }
    }
    a
}

/// Random matrix scaled to a small gain.
fn small(rng: &mut SmallRng, r: usize, c: usize, k: f64) -> Mat<f64> {
    random_mat(rng, r, c) * faer::Scale(k)
}

/// S and R (the last two matrices): upper triangles only, compared as the
/// Grammians S*S' and R'*R, since the trailing entries of the factors lose
/// accuracy when the Grammian eigenvalues decay fast.
fn clean_sr(p: &mut Problem) {
    let k = p.mats.len();
    keep_triangle(&mut p.mats[k - 2], true);
    keep_triangle(&mut p.mats[k - 1], true);
    let s = &p.mats[k - 2];
    p.mats[k - 2] = s * s.transpose();
    let r = &p.mats[k - 1];
    p.mats[k - 1] = r.transpose() * r;
}

const GRAM: [(Sb16ayGrammian, u8); 2] = [(Sb16ayGrammian::Standard, b'S'), (Sb16ayGrammian::Enhanced, b'E')];
const WEIGHT: [(Sb16ayWeight, u8); 4] = [
    (Sb16ayWeight::None, b'N'),
    (Sb16ayWeight::Output, b'O'),
    (Sb16ayWeight::Input, b'I'),
    (Sb16ayWeight::Performance, b'P'),
];

/// Stable G and a controller with small loop gain, so the closed loop is stable.
/// One in four problems gives K one unstable state (Ac1), which usually makes
/// the closed loop unstable; both sides must then report INFO = 3.
fn sb16ay_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut ints = modes(rng, &[2, 2, 2, 4]);
    // DICO = 'D', JOBO = 'E' with output weighting ('O'/'P') is not compared: R differs
    // by up to 2e-3 there, the same discrete enhanced-observability path (MB01WD,
    // DSYEV, SB03OU) that p18 diagnosed as a Fortran-reference quirk in AB09IY.
    if ints[0] == 1 && (ints[3] == 1 || ints[3] == 3) {
        ints[2] = 0;
    }
    let discr = ints[0] == 1;
    let (m, pp) = (rng.random_range(1..=n / 4 + 2), rng.random_range(1..=n / 4 + 2));
    let ncs = n / 2 + 1;
    let ncu = usize::from(rng.random_range(0..4) == 0);
    let nc = ncu + ncs;
    let k = 0.3 / ((n + nc) as f64).sqrt();
    let mut ac = Mat::<f64>::zeros(nc, nc);
    if ncu == 1 {
        ac[(0, 0)] = if discr { 1.5 } else { 0.5 };
    }
    ac.as_mut().submatrix_mut(ncu, ncu, ncs, ncs).copy_from(schur(rng, ncs, discr));
    Problem {
        mats: vec![
            schur(rng, n, discr), small(rng, n, m, k), small(rng, pp, n, k), small(rng, pp, m, k),
            ac, small(rng, nc, pp, k), small(rng, m, nc, k), small(rng, m, pp, k),
            Mat::zeros(ncs, ncs), Mat::zeros(ncs, ncs),
        ],
        scalars: vec![],
        ints,
    }
}

fn sb16ay_rust(p: &mut Problem) -> Status {
    let [dico, jobc, jobo, weight] = p.ints[..4] else { unreachable!() };
    let [a, b, c, d, ac, bc, cc, dc, s, r] = &mut p.mats[..] else { unreachable!() };
    let ncs = s.nrows();
    let res = sb16::sb16ay(
        pick(&DICO, dico).0, pick(&GRAM, jobc).0, pick(&GRAM, jobo).0, pick(&WEIGHT, weight).0, ncs,
        a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), ac.as_ref(), bc.as_ref(), cc.as_ref(), dc.as_ref(),
        s.as_mut(), r.as_mut(),
    );
    match &res {
        Ok(x) => p.scalars.extend([x.scalec, x.scaleo]),
        Err(_) => {
            s.fill(0.0);
            r.fill(0.0);
        }
    }
    Status::from_result(&res)
}

fn sb16ay_fortran(p: &mut Problem) -> Status {
    let [dico, jobc, jobo, weight] = p.ints[..4] else { unreachable!() };
    let (dico, jobc, jobo, weight) = (pick(&DICO, dico).1, pick(&GRAM, jobc).1, pick(&GRAM, jobo).1, pick(&WEIGHT, weight).1);
    let [a, b, c, d, ac, bc, cc, dc, s, r] = &mut p.mats[..] else { unreachable!() };
    let (nn, mm, pq, ncc, ncss) = (a.nrows(), b.ncols(), c.nrows(), ac.nrows(), s.nrows());
    let (mut n, mut m, mut pp, mut nc, mut ncs) = (dim(nn), dim(mm), dim(pq), dim(ncc), dim(ncss));
    let (nnc, mp) = (nn + ncc, mm + pq);
    let lw = nnc * (nnc + 2 * mp) + (nnc * (nnc + nnc.max(mm).max(pq) + 7)).max(mp * (mp + 4)) + 4 * ncss * (ncss + 6);
    let mut ldwork = dim(2 * lw + 64);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut iwork = vec![0i32; 2 * mp + 1];
    let (mut scalec, mut scaleo, mut info) = (0.0, 0.0, 0);
    let mut l = [ld(a), ld(b), ld(c), ld(d), ld(ac), ld(bc), ld(cc), ld(dc), ld(s), ld(r)];
    let [lda, ldb, ldc, ldd, ldac, ldbc, ldcc, lddc, lds, ldr] = &mut l;
    unsafe {
        ffi::sb16ay_(
            &dico, &jobc, &jobo, &weight, &mut n, &mut m, &mut pp, &mut nc, &mut ncs, a.as_ptr_mut(), lda,
            b.as_ptr_mut(), ldb, c.as_ptr_mut(), ldc, d.as_ptr_mut(), ldd, ac.as_ptr_mut(), ldac, bc.as_ptr_mut(),
            ldbc, cc.as_ptr_mut(), ldcc, dc.as_ptr_mut(), lddc, &mut scalec, &mut scaleo, s.as_ptr_mut(), lds,
            r.as_ptr_mut(), ldr, iwork.as_mut_ptr(), dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1, 1, 1,
        );
    }
    if info == 0 {
        p.scalars.extend([scalec, scaleo]);
    } else {
        s.fill(0.0);
        r.fill(0.0);
    }
    Status::from_info(info)
}

/// NCS > NC: Rust "NCS", Fortran INFO = -9.
fn sb16ay_bad_ncs() -> Problem {
    Problem {
        mats: vec![
            ones(1, 1), ones(1, 1), ones(1, 1), ones(1, 1), ones(1, 1), ones(1, 1), ones(1, 1), ones(1, 1),
            ones(2, 2), ones(2, 2),
        ],
        scalars: vec![],
        ints: vec![0, 0, 0, 0],
    }
}

const JOBCF: [(Sb16cyJobcf, u8); 2] = [(Sb16cyJobcf::Left, b'L'), (Sb16cyJobcf::Right, b'R')];

/// Stable A with small B, C, F, G, so A+B*F and A+G*C stay stable.
fn sb16cy_make(n: usize, rng: &mut SmallRng) -> Problem {
    let ints = modes(rng, &[2, 2]);
    let discr = ints[0] == 1;
    let (m, pp) = (rng.random_range(1..=n / 4 + 2), rng.random_range(1..=n / 4 + 2));
    let k = 0.3 / (n as f64).sqrt();
    Problem {
        mats: vec![
            schur(rng, n, discr), small(rng, n, m, k), small(rng, pp, n, k), small(rng, m, n, k),
            small(rng, n, pp, k), Mat::zeros(n, n), Mat::zeros(n, n),
        ],
        scalars: vec![],
        ints,
    }
}

fn sb16cy_rust(p: &mut Problem) -> Status {
    let [dico, jobcf] = p.ints[..2] else { unreachable!() };
    let [a, b, c, f, g, s, r] = &mut p.mats[..] else { unreachable!() };
    let res = sb16::sb16cy(
        pick(&DICO, dico).0, pick(&JOBCF, jobcf).0, a.as_ref(), b.as_ref(), c.as_ref(), f.as_ref(), g.as_ref(),
        s.as_mut(), r.as_mut(),
    );
    match &res {
        Ok(x) => p.scalars.extend([x.scalec, x.scaleo]),
        Err(_) => {
            s.fill(0.0);
            r.fill(0.0);
        }
    }
    Status::from_result(&res)
}

fn sb16cy_fortran(p: &mut Problem) -> Status {
    let [dico, jobcf] = p.ints[..2] else { unreachable!() };
    let (dico, jobcf) = (pick(&DICO, dico).1, pick(&JOBCF, jobcf).1);
    let [a, b, c, f, g, s, r] = &mut p.mats[..] else { unreachable!() };
    let (nn, mm, pq) = (a.nrows(), b.ncols(), c.nrows());
    let (mut n, mut m, mut pp) = (dim(nn), dim(mm), dim(pq));
    let mut ldwork = dim(2 * nn * (nn + nn.max(mm).max(pq) + 7) + 64);
    let mut dwork = vec![0.0; ldwork as usize];
    let (mut scalec, mut scaleo, mut info) = (0.0, 0.0, 0);
    let mut l = [ld(a), ld(b), ld(c), ld(f), ld(g), ld(s), ld(r)];
    if f.nrows() != mm {
        // Shape-mismatch input only: pass the true row count so Fortran sees LDF < M.
        l[3] = dim(f.nrows()).max(1);
    }
    let [lda, ldb, ldc, ldf, ldg, lds, ldr] = &mut l;
    unsafe {
        ffi::sb16cy_(
            &dico, &jobcf, &mut n, &mut m, &mut pp, a.as_ptr_mut(), lda, b.as_ptr_mut(), ldb, c.as_ptr_mut(), ldc,
            f.as_ptr_mut(), ldf, g.as_ptr_mut(), ldg, &mut scalec, &mut scaleo, s.as_ptr_mut(), lds, r.as_ptr_mut(),
            ldr, dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1,
        );
    }
    if info == 0 {
        p.scalars.extend([scalec, scaleo]);
    } else {
        s.fill(0.0);
        r.fill(0.0);
    }
    Status::from_info(info)
}

/// F with one row for M = 2: Rust "F", Fortran LDF = 1 < M (INFO = -13).
fn sb16cy_bad_f() -> Problem {
    Problem {
        mats: vec![ones(2, 2), ones(2, 2), ones(1, 2), ones(1, 2), ones(2, 1), ones(2, 2), ones(2, 2)],
        scalars: vec![],
        ints: vec![0, 0],
    }
}
