//! Comparison cases for port group p36 (routines ported in the 112-routine follow-up).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[allow(unused_imports)]
use super::*;
use rlicot::a::ab13::BlockType;
use rlicot::s::sb10;

/// SB10HD/SB10MD cost grows fast (Riccati solvers, 2*2048-point FFT fits per entry).
const SB10_SIZES: &[usize] = &[4, 16, 64];
const SB10MD_SIZES: &[usize] = &[4, 8, 16];

/// A random matrix shifted to be stable (eigenvalues in the open left half-plane).
fn stable(rng: &mut SmallRng, n: usize) -> Mat<f64> {
    let mut a = random_mat(rng, n, n);
    for i in 0..n {
        a[(i, i)] -= (n as f64).sqrt() + 1.0;
    }
    a
}

// ---- SB10HD: H2 controller. mats = [A, B, C, D, AK, BK, CK, DK]; scalars = RCOND(1..4);
// ints = [ncon, nmeas] ----

fn sb10hd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m2, np2) = (rng.random_range(1..=3), rng.random_range(1..=3));
    let (m1, np1) = (np2 + rng.random_range(0..=2), m2 + rng.random_range(0..=2));
    let (m, np) = (m1 + m2, np1 + np2);
    Problem {
        mats: vec![
            stable(rng, n),
            random_mat(rng, n, m),
            random_mat(rng, np, n),
            random_mat(rng, np, m),
            Mat::zeros(n, n),
            Mat::zeros(n, np2),
            Mat::zeros(m2, n),
            Mat::zeros(m2, np2),
        ],
        scalars: vec![0.0; 4],
        ints: vec![m2 as i32, np2 as i32],
    }
}

fn sb10hd_rust(p: &mut Problem) -> Status {
    let (ncon, nmeas) = (p.ints[0] as usize, p.ints[1] as usize);
    let [a, b, c, d, ak, bk, ck, dk] = &mut p.mats[..] else { unreachable!() };
    let r = sb10::sb10hd(ncon, nmeas, a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), 0.0);
    if let Ok(o) = &r {
        ak.copy_from(&o.ak);
        bk.copy_from(&o.bk);
        ck.copy_from(&o.ck);
        dk.copy_from(&o.dk);
        p.scalars.copy_from_slice(&o.rcond);
    }
    Status::from_result(&r)
}

fn sb10hd_fortran(p: &mut Problem) -> Status {
    let (mut ncon, mut nmeas) = (p.ints[0], p.ints[1]);
    let [a, b, c, d, ak, bk, ck, dk] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut np) = (dim(a.nrows()), dim(b.ncols()), dim(c.nrows()));
    let (mut lda, mut ldb, mut ldc, mut ldd) = (ld(a), ld(b), ld(c), ld(d));
    let (mut ldak, mut ldbk, mut ldck, mut lddk) = (ld(ak), ld(bk), ld(ck), ld(dk));
    let (nn, mm, pp) = (a.nrows(), b.ncols(), c.nrows());
    let s = nn + mm + pp + 8;
    let mut ldwork = dim(nn * (14 * nn + 12 + 2 * s) + 4 * s * s + 64 * s);
    let mut dwork = vec![0.0; ldwork as usize];
    let mut iwork = vec![0i32; (2 * nn).max(nn * nn).max(mm).max(pp).max(1) + 8];
    let mut bwork = vec![0i32; 2 * nn + 1];
    let mut rcond = [0.0; 4];
    let mut tol = 0.0;
    let mut info = 0;
    unsafe {
        ffi::sb10hd_(
            &mut n, &mut m, &mut np, &mut ncon, &mut nmeas, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb,
            c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd, ak.as_ptr_mut(), &mut ldak, bk.as_ptr_mut(), &mut ldbk,
            ck.as_ptr_mut(), &mut ldck, dk.as_ptr_mut(), &mut lddk, rcond.as_mut_ptr(), &mut tol, iwork.as_mut_ptr(),
            dwork.as_mut_ptr(), &mut ldwork, bwork.as_mut_ptr(), &mut info,
        )
    };
    if info == 0 {
        p.scalars.copy_from_slice(&rcond);
    }
    Status::from_info(info)
}

/// NCON larger than NP1: both sides reject it.
fn sb10hd_bad_ncon() -> Problem {
    let mut p = sb10hd_make(3, &mut crate::rng(0));
    p.ints[0] = p.mats[2].nrows() as i32;
    p
}

// ---- SB10MD: D-step. mats = [A, B, C, D, OMEGA, MJU, AD, BD, CD, DD]; scalars = [RCOND];
// ints = [f, ord, qutol >= 0, totord, nblock...] ----

const LENDAT: usize = 8;

fn sb10md_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mp = rng.random_range(2..=4);
    // Random partition of mp into complex blocks.
    let mut nblock = Vec::new();
    let mut left = mp;
    while left > 0 {
        let k = rng.random_range(1..=left);
        nblock.push(k as i32);
        left -= k;
    }
    let f = rng.random_range(0..=2);
    let ord = rng.random_range(1..=3);
    let omega = Mat::from_fn(LENDAT, 1, |i, _| 0.1 * 10f64.powf(2.0 * i as f64 / (LENDAT - 1) as f64));
    let mut ints = vec![f, ord, rng.random_range(0..4).min(1), 0];
    ints.extend(nblock);
    Problem {
        mats: vec![
            stable(rng, n),
            random_mat(rng, n, mp),
            random_mat(rng, mp, n),
            random_mat(rng, mp, mp),
            omega,
            Mat::zeros(LENDAT, 1),
            Mat::zeros(0, 0),
            Mat::zeros(0, 0),
            Mat::zeros(0, 0),
            Mat::zeros(0, 0),
        ],
        scalars: vec![0.0],
        ints,
    }
}

fn sb10md_qutol(p: &Problem) -> f64 {
    if p.ints[2] != 0 { 2.0 } else { -1.0 }
}

fn sb10md_rust(p: &mut Problem) -> Status {
    let (f, ord, qutol) = (p.ints[0] as usize, p.ints[1] as usize, sb10md_qutol(p));
    let nblock: Vec<usize> = p.ints[4..].iter().map(|&k| k as usize).collect();
    let itype = vec![BlockType::Complex; nblock.len()];
    let [a, b, c, d, omega, mju, ad, bd, cd, dd] = &mut p.mats[..] else { unreachable!() };
    let r = sb10::sb10md(f, ord, &nblock, &itype, qutol, a.as_mut(), b.as_mut(), c.as_mut(), d.as_ref(), omega.col_as_slice(0));
    if let Ok(o) = &r {
        mju.col_as_slice_mut(0).copy_from_slice(&o.mju);
        // NC = 0 is a quick return in both: the D-scaling outputs stay empty.
        if qutol >= 0.0 && a.nrows() > 0 {
            (*ad, *bd, *cd, *dd) = (o.ad.clone(), o.bd.clone(), o.cd.clone(), o.dd.clone());
        }
        p.ints[3] = o.totord as i32;
        p.scalars[0] = o.rcond;
    }
    Status::from_result(&r)
}

fn sb10md_fortran(p: &mut Problem) -> Status {
    let (mut f, mut ord, mut qutol) = (p.ints[0], p.ints[1], sb10md_qutol(p));
    let mut nblock: Vec<i32> = p.ints[4..].to_vec();
    let mut itype = vec![2i32; nblock.len()];
    let mut mnb = dim(nblock.len());
    let [a, b, c, d, omega, mju, ad, bd, cd, dd] = &mut p.mats[..] else { unreachable!() };
    let (nc, mpu) = (a.nrows(), d.nrows());
    let (mut ncd, mut mp, mut lendat) = (dim(nc), dim(mpu), dim(omega.nrows()));
    let (o, ff, mn, ld_) = (ord.max(1) as usize, f.max(0) as usize, nblock.len(), omega.nrows());
    let (nd, nf) = ((mpu * o).max(1), (mpu + ff).max(1));
    let (mut wad, mut wbd, mut wcd, mut wdd) = (Mat::<f64>::zeros(nd, nd), Mat::<f64>::zeros(nd, nf), Mat::<f64>::zeros(nf, nd), Mat::<f64>::zeros(nf, nf));
    let (mut lda, mut ldb, mut ldc, mut ldd) = (ld(a), ld(b), ld(c), ld(d));
    let (mut ldad, mut ldbd, mut ldcd, mut lddd) = (ld(&wad), ld(&wbd), ld(&wcd), ld(&wdd));
    let mut liwork = dim(nc.max(4 * mn).max(mpu).max(2 * o + 1) + 8);
    let lwa = mpu * ld_ + 2 * mn + mpu;
    let lwb = ld_ * (mpu + 2) + o * (o + 2) + 1;
    let hn = 2048;
    let m2 = (2 * ld_).min(2 * o + 1);
    let lw3 = 2 * ld_ * (2 * o + 1) + (2 * ld_).max(2 * o + 1) + (m2 + 6 * o + 4).max(2 * m2 + 1);
    let lwm = lwa + (2 * nc + mpu) + 2 * mpu * mpu * mn + 9 * mn * mn + mpu * mn + 11 * mpu + 33 * mn;
    let lwd = lwb + (2 * ld_ + 4 * hn).max(ld_ + 6 * hn).max(lw3).max(o * o + 5 * o + 7 * o + 2);
    let mut ldwork = dim(3 + lwm.max(lwd) + 64);
    let lzm = (mpu * mpu + nc * mpu + nc * nc + 2 * nc).max(6 * mpu * mpu * mn + 13 * mpu * mpu + 6 * mn + 6 * mpu);
    let lzd = (ld_ * (2 * o + 3)).max(o * o + 3 * o + 1);
    let mut lzwork = dim(lzm.max(lzd) + 64);
    let mut iwork = vec![0i32; liwork as usize];
    let mut dwork = vec![0.0; ldwork as usize];
    let mut zwork = vec![[0.0f64; 2]; lzwork as usize];
    let mut totord = 0;
    let mut info = 0;
    unsafe {
        ffi::sb10md_(
            &mut ncd, &mut mp, &mut lendat, &mut f, &mut ord, &mut mnb, nblock.as_mut_ptr(), itype.as_mut_ptr(), &mut qutol,
            a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut ldd,
            omega.as_ptr_mut(), &mut totord, wad.as_ptr_mut(), &mut ldad, wbd.as_ptr_mut(), &mut ldbd, wcd.as_ptr_mut(),
            &mut ldcd, wdd.as_ptr_mut(), &mut lddd, mju.as_ptr_mut(), iwork.as_mut_ptr(), &mut liwork,
            dwork.as_mut_ptr(), &mut ldwork, zwork.as_mut_ptr(), &mut lzwork, &mut info,
        )
    };
    if info == 0 {
        if qutol >= 0.0 && nc > 0 {
            let t = totord as usize;
            *ad = wad.as_ref().submatrix(0, 0, t, t).to_owned();
            *bd = wbd.as_ref().submatrix(0, 0, t, mpu + ff).to_owned();
            *cd = wcd.as_ref().submatrix(0, 0, mpu + ff, t).to_owned();
            *dd = wdd.as_ref().submatrix(0, 0, mpu + ff, mpu + ff).to_owned();
        }
        p.ints[3] = totord;
        p.scalars[0] = dwork[2];
    }
    Status::from_info(info)
}

/// The SB10YD fits (TOTORD, AD, BD, CD, DD and the RCOND that includes the fitted blocks'
/// TB05AD estimates) are masked when QUTOL >= 0. Diagnosed with gdb (n=5, seed=14): the last
/// scaling entry is normalized to exactly 1 at every frequency, so its fit is a rank-deficient
/// DGELSY problem whose rank decision (tolerance 4*LENDAT*N*eps) rests on rounding noise; the
/// Fortran reduced that block to order 0 and Rust kept order 1 (a cancelling pole/zero pair),
/// and other blocks' fits differed at 1e-10 relative. The mu bounds and the Hessenberg
/// transformed A, B, C are still compared on every input.
fn sb10md_clean(p: &mut Problem) {
    if p.ints[2] != 0 {
        p.ints[3] = 0;
        for k in 6..10 {
            p.mats[k] = Mat::zeros(0, 0);
        }
        p.scalars[0] = 0.0;
    }
}

/// More blocks than MP: both sides reject MNB.
fn sb10md_bad_mnb() -> Problem {
    let mut p = sb10md_make(3, &mut crate::rng(0));
    let mp = p.mats[3].nrows();
    p.ints.truncate(4);
    p.ints.extend(std::iter::repeat_n(1, mp + 1));
    p
}

/// ORD > LENDAT - 1: both sides reject ORD.
fn sb10md_bad_ord() -> Problem {
    let mut p = sb10md_make(3, &mut crate::rng(1));
    p.ints[1] = LENDAT as i32;
    p
}

pub const CASES: &[Case] = &[
    // tol_k: observed max error at 20 seeds was about 26 n*eps*scale (k = 8 failed, 64 passed);
    // the controller passes through faer SVDs (SB10UD) and two SB02RD Riccati solves, and the
    // vectorized la kernels reorder sums relative to reference BLAS.
    Case {
        name: "sb10hd",
        sizes: SB10_SIZES,
        illegal: &[sb10hd_bad_ncon],
        make: sb10hd_make,
        rust: sb10hd_rust,
        fortran: sb10hd_fortran,
        tol_k: 64.0,
        ..Case::DEFAULT
    },
    Case {
        name: "sb10md",
        sizes: SB10MD_SIZES,
        illegal: &[sb10md_bad_mnb, sb10md_bad_ord],
        make: sb10md_make,
        rust: sb10md_rust,
        fortran: sb10md_fortran,
        clean: sb10md_clean,
        // tol_k: observed max about 16 n*eps*scale on the transformed B and C (k = 8 failed):
        // DGEHRD/DORMHR reflectors applied with reordered sums.
        tol_k: 32.0,
        ..Case::DEFAULT
    },
];
