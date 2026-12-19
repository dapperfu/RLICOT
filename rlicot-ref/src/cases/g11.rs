//! Comparison cases for group g11: mb04dy mb04gd mb04id mb04iy mb04jd mb04kd mb04ld mb04md mb04nd mb04ny mb04od mb04ow mb04ox.
//! Reference: plans/20261218_225420_fortran-cases-for-all-ported-routines.md

#[allow(unused_imports)]
use super::*;
use rlicot::m::mb04;
use rlicot::types::Part;

/// O(n^3) factorizations: 1024 would take seconds per benchmark call.
const CUBIC_SIZES: &[usize] = &[8, 64, 256];

/// Purpose: Every g11 routine, compared against the Fortran reference.
/// Reference: Req: SRS-VERIF-001, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
/// Reference: Req: SRS-VERIF-002, plans/20261218_225420_fortran-cases-for-all-ported-routines.md
pub const CASES: &[Case] = &[
    Case { name: "mb04dy", known_mismatch: Some("Symplectic scaling: Rust dgebal_scale ports the older DGEBAL (SCLFAC=8, off-diagonal 1-norm sums); the linked LAPACK 3.12 DGEBAL uses a different algorithm, so D, A and QG differ"), illegal: &[mb04dy_bad_qg as fn() -> Problem], make: mb04dy_make, rust: mb04dy_rust, fortran: mb04dy_fortran, ..Case::DEFAULT },
    Case { name: "mb04gd", sizes: CUBIC_SIZES, tol_k: 16.0, make: mb04gd_make, rust: mb04gd_rust, fortran: mb04gd_fortran, ..Case::DEFAULT },
    Case { name: "mb04id", sizes: CUBIC_SIZES, tol_k: 16.0, illegal: &[mb04id_bad_b as fn() -> Problem], make: mb04id_make, rust: mb04id_rust, fortran: mb04id_fortran, ..Case::DEFAULT },
    Case { name: "mb04iy", known_mismatch: Some("Rust panics at src/m/mb04/mb04iy.rs:48 (v[0] = 1.0 on an empty vector) when p == nq and k > 0; Fortran calls DLARF with length 0, a no-op"), sizes: CUBIC_SIZES, tol_k: 16.0, illegal: &[mb04iy_bad_k as fn() -> Problem], make: mb04iy_make, rust: mb04iy_rust, fortran: mb04iy_fortran, ..Case::DEFAULT },
    Case { name: "mb04jd", sizes: CUBIC_SIZES, tol_k: 16.0, make: mb04jd_make, rust: mb04jd_rust, fortran: mb04jd_fortran, ..Case::DEFAULT },
    Case { name: "mb04kd", sizes: CUBIC_SIZES, tol_k: 16.0, make: mb04kd_make, rust: mb04kd_rust, fortran: mb04kd_fortran, ..Case::DEFAULT },
    Case { name: "mb04ld", sizes: CUBIC_SIZES, tol_k: 16.0, make: mb04ld_make, rust: mb04ld_rust, fortran: mb04ld_fortran, ..Case::DEFAULT },
    Case { name: "mb04md", illegal: &[mb04md_bad_maxred as fn() -> Problem], make: mb04md_make, rust: mb04md_rust, fortran: mb04md_fortran, ..Case::DEFAULT },
    Case { name: "mb04nd", sizes: CUBIC_SIZES, tol_k: 16.0, make: mb04nd_make, rust: mb04nd_rust, fortran: mb04nd_fortran, ..Case::DEFAULT },
    Case { name: "mb04ny", make: mb04ny_make, rust: mb04ny_rust, fortran: mb04ny_fortran, ..Case::DEFAULT },
    Case { name: "mb04od", sizes: CUBIC_SIZES, tol_k: 16.0, make: mb04od_make, rust: mb04od_rust, fortran: mb04od_fortran, ..Case::DEFAULT },
    Case { name: "mb04ow", make: mb04ow_make, rust: mb04ow_rust, fortran: mb04ow_fortran, clean: mb04ow_clean, ..Case::DEFAULT },
    Case { name: "mb04ox", make: mb04ox_make, rust: mb04ox_rust, fortran: mb04ox_fortran, clean: mb04ox_clean, ..Case::DEFAULT },
];

/// Random matrix with entries spread over 2^-10..2^10 by row/column grading, so balancing has work to do.
fn graded(rng: &mut SmallRng, n: usize) -> Mat<f64> {
    let e: Vec<i32> = (0..n).map(|_| rng.random_range(-10..=10)).collect();
    let mut a = random_mat(rng, n, n);
    for j in 0..n {
        for i in 0..n {
            a[(i, j)] *= 2f64.powi(e[i] - e[j]);
        }
    }
    a
}

/// One of a few column counts around `n`, so wide, square and tall shapes all occur.
fn around(rng: &mut SmallRng, n: usize) -> usize {
    [n / 2 + 1, n, n + 3][rng.random_range(0..3)]
}

fn col(v: &[f64]) -> Mat<f64> {
    Mat::from_fn(v.len(), 1, |i, _| v[i])
}

// ---- MB04DY: scale a Hamiltonian. mats = [A, QG (n x n+1), D (k x 1)]; ints = [job] ----

const DY_JOB: [(mb04::Mb04dyJob, u8); 3] =
    [(mb04::Mb04dyJob::Symplectic, b'S'), (mb04::Mb04dyJob::Norm, b'1'), (mb04::Mb04dyJob::None, b'N')];

fn mb04dy_make(n: usize, rng: &mut SmallRng) -> Problem {
    let job = rng.random_range(0..3);
    let mut qg = random_mat(rng, n, n + 1);
    // Norm scaling needs a large norm to do anything.
    let s = if job == 1 { 2f64.powi(rng.random_range(0..20)) } else { 1.0 };
    qg *= faer::Scale(s);
    let mut a = graded(rng, n);
    a *= faer::Scale(s);
    let k = match job { _ if n == 0 => 0, 0 => n, 1 => 1, _ => 0 };
    Problem { mats: vec![a, qg, Mat::zeros(k, 1)], ints: vec![job], ..Default::default() }
}

fn mb04dy_rust(p: &mut Problem) -> Status {
    let job = pick(&DY_JOB, p.ints[0]).0;
    let [a, qg, d] = &mut p.mats[..] else { unreachable!() };
    let r = mb04::mb04dy(job, a.as_mut(), qg.as_mut());
    if let Ok(v) = &r {
        *d = col(v);
    }
    Status::from_result(&r)
}

fn mb04dy_fortran(p: &mut Problem) -> Status {
    let job = pick(&DY_JOB, p.ints[0]).1;
    let [a, qg, d] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut lda, mut ldqg, mut info) = (dim(a.nrows()), ld(a), ld(qg), 0);
    let mut dv = vec![0.0; a.nrows().max(1)];
    let mut dwork = vec![0.0; a.nrows().max(1)];
    unsafe {
        ffi::mb04dy_(&job, &mut n, a.as_ptr_mut(), &mut lda, qg.as_ptr_mut(), &mut ldqg, dv.as_mut_ptr(), dwork.as_mut_ptr(), &mut info, 1);
    }
    if info == 0 {
        let k = d.nrows();
        *d = col(&dv[..k]);
    }
    Status::from_info(info)
}

/// QG must be 9 x 10 but has 8 rows: Rust "QG", Fortran LDQG < N (INFO = -6).
fn mb04dy_bad_qg() -> Problem {
    Problem { mats: vec![ones(BAD_N, BAD_N), ones(SHORT, BAD_N + 1), Mat::zeros(BAD_N, 1)], ints: vec![0], ..Default::default() }
}

// ---- MB04GD: RQ with row pivoting. mats = [A (m x n), TAU]; ints = [jpvt (in: fixed flags, out: 0-based perm)] ----

fn mb04gd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = around(rng, n);
    let jpvt = (0..m).map(|_| rng.random_bool(0.3) as i32).collect();
    Problem { mats: vec![random_mat(rng, m, n), Mat::zeros(m.min(n), 1)], ints: jpvt, ..Default::default() }
}

fn mb04gd_rust(p: &mut Problem) -> Status {
    let mut jpvt: Vec<usize> = p.ints.iter().map(|&i| i as usize).collect();
    let r = mb04::mb04gd(p.mats[0].as_mut(), &mut jpvt);
    if let Ok(tau) = &r {
        p.mats[1] = col(tau);
        p.ints = jpvt.iter().map(|&i| i as i32).collect();
    }
    Status::from_result(&r)
}

fn mb04gd_fortran(p: &mut Problem) -> Status {
    let [a, tau] = &mut p.mats[..] else { unreachable!() };
    let (mut m, mut n, mut lda, mut info) = (dim(a.nrows()), dim(a.ncols()), ld(a), 0);
    let mut dwork = vec![0.0; 3 * a.nrows().max(1)];
    unsafe {
        ffi::mb04gd_(&mut m, &mut n, a.as_ptr_mut(), &mut lda, p.ints.as_mut_ptr(), tau.as_ptr_mut(), dwork.as_mut_ptr(), &mut info);
    }
    p.ints.iter_mut().for_each(|i| *i -= 1);
    Status::from_info(info)
}

// ---- MB04ID: structured QR. mats = [A (n x m), B (n x l), TAU]; ints = [p] ----

fn mb04id_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = around(rng, n);
    let pz = rng.random_range(0..=n);
    let l = if rng.random_bool(0.3) { 0 } else { n / 2 + 1 };
    let mut a = random_mat(rng, n, m);
    // Zero the p-by-min(p,m) lower-left triangle (not referenced).
    for i in 0..pz {
        for j in 0..(i + 1).min(m) {
            a[(n - pz + i, j)] = 0.0;
        }
    }
    Problem { mats: vec![a, random_mat(rng, n, l), Mat::zeros(n.min(m), 1)], ints: vec![pz as i32], ..Default::default() }
}

fn mb04id_rust(p: &mut Problem) -> Status {
    let [a, b, tau] = &mut p.mats[..] else { unreachable!() };
    let r = mb04::mb04id(p.ints[0] as usize, a.as_mut(), b.as_mut());
    if let Ok(t) = &r {
        *tau = col(t);
    }
    Status::from_result(&r)
}

fn mb04id_fortran(p: &mut Problem) -> Status {
    let [a, b, tau] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut pz, mut l) = (dim(a.nrows()), dim(a.ncols()), p.ints[0], dim(b.ncols()));
    let (mut lda, mut ldb, mut info) = (ld(a), ld(b), 0);
    let lw = 64 * (a.nrows() + a.ncols() + b.ncols() + 1);
    let mut dwork = vec![0.0; lw];
    let mut ldwork = dim(lw);
    unsafe {
        ffi::mb04id_(&mut n, &mut m, &mut pz, &mut l, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, tau.as_ptr_mut(),
            dwork.as_mut_ptr(), &mut ldwork, &mut info);
    }
    Status::from_info(info)
}

/// B must have N = 9 rows but has 8: Rust "B", Fortran LDB < N (INFO = -8).
fn mb04id_bad_b() -> Problem {
    Problem { mats: vec![ones(BAD_N, 5), ones(SHORT, 3), Mat::zeros(5, 1)], ints: vec![0], ..Default::default() }
}

// ---- MB04IY: apply the MB04ID factor. mats = [A (nq x k), TAU (k x 1), C (n x m)]; ints = [side, trans, p] ----

fn mb04iy_make(n: usize, rng: &mut SmallRng) -> Problem {
    let side = rng.random_range(0..2);
    let m = around(rng, n);
    let nq = if side == 0 { n } else { m };
    let k = rng.random_range(0..=nq);
    let pz = rng.random_range(0..=nq + 1);
    let tau = Mat::from_fn(k, 1, |_, _| if rng.random_bool(0.1) { 0.0 } else { rng.random_range(0.0..2.0) });
    Problem {
        mats: vec![random_mat(rng, nq, k), tau, random_mat(rng, n, m)],
        ints: vec![side, rng.random_range(0..2), pz as i32],
        ..Default::default()
    }
}

fn mb04iy_rust(p: &mut Problem) -> Status {
    let (side, trans) = (pick(&SIDE2, p.ints[0]).0, pick(&TRANS, p.ints[1]).0);
    let [a, tau, c] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&mb04::mb04iy(side, trans, p.ints[2] as usize, a.as_ref(), tau.col_as_slice(0), c.as_mut()))
}

fn mb04iy_fortran(p: &mut Problem) -> Status {
    let (side, trans) = (pick(&SIDE2, p.ints[0]).1, pick(&TRANS, p.ints[1]).1);
    let [a, tau, c] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut k, mut pz) = (dim(c.nrows()), dim(c.ncols()), dim(a.ncols()), p.ints[2]);
    let (mut lda, mut ldc, mut info) = (ld(a), ld(c), 0);
    let lw = 64 * (c.nrows() + c.ncols() + 1);
    let mut dwork = vec![0.0; lw];
    let mut ldwork = dim(lw);
    unsafe {
        ffi::mb04iy_(&side, &trans, &mut n, &mut m, &mut k, &mut pz, a.as_ptr_mut(), &mut lda, tau.as_ptr_mut(), c.as_ptr_mut(),
            &mut ldc, dwork.as_mut_ptr(), &mut ldwork, &mut info, 1, 1);
    }
    Status::from_info(info)
}

/// Left side with K = 9 reflectors for N = 8 rows: Rust "K", Fortran K > N (INFO = -5).
fn mb04iy_bad_k() -> Problem {
    Problem { mats: vec![ones(SHORT, BAD_N), ones(BAD_N, 1), ones(SHORT, 4)], ints: vec![0, 0, 0], ..Default::default() }
}

// ---- MB04JD: structured LQ. mats = [A (n x m), B (l x m), TAU]; ints = [p] ----

fn mb04jd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = around(rng, n);
    let pz = rng.random_range(0..=m);
    let l = if rng.random_bool(0.3) { 0 } else { n / 2 + 1 };
    let mut a = random_mat(rng, n, m);
    // Zero the min(p,n)-by-p upper-right triangle (not referenced).
    for j in 0..pz {
        for i in 0..(j + 1).min(n) {
            a[(i, m - pz + j)] = 0.0;
        }
    }
    Problem { mats: vec![a, random_mat(rng, l, m), Mat::zeros(n.min(m), 1)], ints: vec![pz as i32], ..Default::default() }
}

fn mb04jd_rust(p: &mut Problem) -> Status {
    let [a, b, tau] = &mut p.mats[..] else { unreachable!() };
    let r = mb04::mb04jd(p.ints[0] as usize, a.as_mut(), b.as_mut());
    if let Ok(t) = &r {
        *tau = col(t);
    }
    Status::from_result(&r)
}

fn mb04jd_fortran(p: &mut Problem) -> Status {
    let [a, b, tau] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut pz, mut l) = (dim(a.nrows()), dim(a.ncols()), p.ints[0], dim(b.nrows()));
    let (mut lda, mut ldb, mut info) = (ld(a), ld(b), 0);
    let lw = 64 * (a.nrows() + a.ncols() + b.nrows() + 1);
    let mut dwork = vec![0.0; lw];
    let mut ldwork = dim(lw);
    unsafe {
        ffi::mb04jd_(&mut n, &mut m, &mut pz, &mut l, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb, tau.as_ptr_mut(),
            dwork.as_mut_ptr(), &mut ldwork, &mut info);
    }
    Status::from_info(info)
}

// ---- Square-root filter updates MB04KD / MB04LD / MB04ND / MB04OD.
// mats = [R or L, A, B, C, TAU]; ints = [structure of A] ----

fn sizes3(rng: &mut SmallRng, n: usize) -> (usize, usize) {
    (around(rng, n), around(rng, n))
}

const KD_UPLO: [(Part, u8); 2] = [(Part::Upper, b'U'), (Part::Full, b'F')];
const LD_UPLO: [(Part, u8); 2] = [(Part::Lower, b'L'), (Part::Full, b'F')];
const OD_UPLO: [(Uplo, u8); 2] = [(Uplo::Upper, b'U'), (Uplo::Lower, b'F')];

type Filter = unsafe extern "C" fn(*const u8, *mut i32, *mut i32, *mut i32, *mut f64, *mut i32, *mut f64, *mut i32,
    *mut f64, *mut i32, *mut f64, *mut i32, *mut f64, *mut f64, usize);

/// Shared Fortran call; `n, m, p` in the routine's own argument order.
fn filter_fortran(p: &mut Problem, uplo: u8, (n, m, pp): (usize, usize, usize), f: Filter) -> Status {
    let [r, a, b, c, tau] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut m, mut pp) = (dim(n), dim(m), dim(pp));
    let (mut ldr, mut lda, mut ldb, mut ldc) = (ld(r), ld(a), ld(b), ld(c));
    let mut dwork = vec![0.0; (n + m + pp + 1) as usize];
    unsafe {
        f(&uplo, &mut n, &mut m, &mut pp, r.as_ptr_mut(), &mut ldr, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb,
            c.as_ptr_mut(), &mut ldc, tau.as_ptr_mut(), dwork.as_mut_ptr(), 1);
    }
    Status::Ok
}

fn store_tau(p: &mut Problem, r: &rlicot::error::Result<Vec<f64>>) -> Status {
    if let Ok(t) = r {
        p.mats[4] = col(t);
    }
    Status::from_result(r)
}

fn mb04kd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, pp) = sizes3(rng, n);
    let uplo = rng.random_range(0..2);
    let mut a = random_mat(rng, pp, n);
    if uplo == 0 {
        keep_triangle(&mut a, true);
    }
    Problem {
        mats: vec![random_mat(rng, n, n), a, random_mat(rng, pp, m), Mat::zeros(n, m), Mat::zeros(n, 1)],
        ints: vec![uplo],
        ..Default::default()
    }
}

fn mb04kd_rust(p: &mut Problem) -> Status {
    let uplo = pick(&KD_UPLO, p.ints[0]).0;
    let [r, a, b, c, _] = &mut p.mats[..] else { unreachable!() };
    let res = mb04::mb04kd(uplo, r.as_mut(), a.as_mut(), b.as_mut(), c.as_mut());
    store_tau(p, &res)
}

fn mb04kd_fortran(p: &mut Problem) -> Status {
    let uplo = pick(&KD_UPLO, p.ints[0]).1;
    let dims = (p.mats[0].nrows(), p.mats[2].ncols(), p.mats[1].nrows());
    filter_fortran(p, uplo, dims, ffi::mb04kd_)
}

fn mb04ld_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, pp) = sizes3(rng, n);
    let uplo = rng.random_range(0..2);
    let mut a = random_mat(rng, n, m);
    if uplo == 0 {
        keep_triangle(&mut a, false);
    }
    Problem {
        mats: vec![random_mat(rng, n, n), a, random_mat(rng, pp, m), Mat::zeros(pp, n), Mat::zeros(n, 1)],
        ints: vec![uplo],
        ..Default::default()
    }
}

fn mb04ld_rust(p: &mut Problem) -> Status {
    let uplo = pick(&LD_UPLO, p.ints[0]).0;
    let [l, a, b, c, _] = &mut p.mats[..] else { unreachable!() };
    let res = mb04::mb04ld(uplo, l.as_mut(), a.as_mut(), b.as_mut(), c.as_mut());
    store_tau(p, &res)
}

fn mb04ld_fortran(p: &mut Problem) -> Status {
    let uplo = pick(&LD_UPLO, p.ints[0]).1;
    let dims = (p.mats[0].nrows(), p.mats[1].ncols(), p.mats[2].nrows());
    filter_fortran(p, uplo, dims, ffi::mb04ld_)
}

fn mb04nd_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, pp) = sizes3(rng, n);
    let uplo = rng.random_range(0..2);
    let mut a = random_mat(rng, n, pp);
    if uplo == 0 {
        // Row i keeps only its last min(n-i, p) entries (0-based i).
        for i in 0..n {
            for j in 0..pp {
                if j + n < pp + i + 1 {
                    a[(i, j)] = 0.0;
                }
            }
        }
    }
    Problem {
        mats: vec![random_mat(rng, n, n), a, random_mat(rng, m, n), random_mat(rng, m, pp), Mat::zeros(n, 1)],
        ints: vec![uplo],
        ..Default::default()
    }
}

fn mb04nd_rust(p: &mut Problem) -> Status {
    let uplo = pick(&OD_UPLO, p.ints[0]).0;
    let [r, a, b, c, _] = &mut p.mats[..] else { unreachable!() };
    let res = mb04::mb04nd(uplo, r.as_mut(), a.as_mut(), b.as_mut(), c.as_mut());
    store_tau(p, &res)
}

fn mb04nd_fortran(p: &mut Problem) -> Status {
    let uplo = pick(&OD_UPLO, p.ints[0]).1;
    let dims = (p.mats[0].nrows(), p.mats[2].nrows(), p.mats[1].ncols());
    filter_fortran(p, uplo, dims, ffi::mb04nd_)
}

fn mb04od_make(n: usize, rng: &mut SmallRng) -> Problem {
    let (m, pp) = sizes3(rng, n);
    let uplo = rng.random_range(0..2);
    let mut a = random_mat(rng, pp, n);
    if uplo == 0 {
        keep_triangle(&mut a, true);
    }
    Problem {
        mats: vec![random_mat(rng, n, n), a, random_mat(rng, n, m), random_mat(rng, pp, m), Mat::zeros(n, 1)],
        ints: vec![uplo],
        ..Default::default()
    }
}

fn mb04od_rust(p: &mut Problem) -> Status {
    let uplo = pick(&OD_UPLO, p.ints[0]).0;
    let [r, a, b, c, _] = &mut p.mats[..] else { unreachable!() };
    let res = mb04::mb04od(uplo, r.as_mut(), a.as_mut(), b.as_mut(), c.as_mut());
    store_tau(p, &res)
}

fn mb04od_fortran(p: &mut Problem) -> Status {
    let uplo = pick(&OD_UPLO, p.ints[0]).1;
    let dims = (p.mats[0].nrows(), p.mats[2].ncols(), p.mats[1].nrows());
    filter_fortran(p, uplo, dims, ffi::mb04od_)
}

// ---- MB04NY: apply a reflector from the right. mats = [V (len x 1), A (m x 1), B (m x len)]; scalars = [tau]; ints = [incv] ----

fn mb04ny_make(n: usize, rng: &mut SmallRng) -> Problem {
    // Lengths 0..=9 take the unrolled special-case code paths of the Fortran.
    let len = if rng.random_bool(0.5) { rng.random_range(0..=10.min(n)) } else { n };
    let tau = if rng.random_bool(0.1) { 0.0 } else { rng.random_range(0.0..2.0) };
    Problem {
        mats: vec![random_mat(rng, len, 1), random_mat(rng, n, 1), random_mat(rng, n, len)],
        scalars: vec![tau],
        ints: vec![[1, -1][rng.random_range(0..2)]],
    }
}

fn mb04ny_rust(p: &mut Problem) -> Status {
    let [v, a, b] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&mb04::mb04ny(v.col(0), p.scalars[0], a.col_mut(0), b.as_mut()))
}

fn mb04ny_fortran(p: &mut Problem) -> Status {
    let [v, a, b] = &mut p.mats[..] else { unreachable!() };
    // INCV = -1 stores v reversed; the Rust side takes the logical order.
    let mut vs: Vec<f64> = v.col_as_slice(0).to_vec();
    let mut incv = p.ints[0];
    if incv < 0 {
        vs.reverse();
    }
    vs.push(0.0);
    let (mut m, mut n, mut tau, mut lda, mut ldb) = (dim(a.nrows()), dim(v.nrows()), p.scalars[0], ld(a), ld(b));
    let mut dwork = vec![0.0; a.nrows().max(1)];
    unsafe {
        ffi::mb04ny_(&mut m, &mut n, vs.as_mut_ptr(), &mut incv, &mut tau, a.as_ptr_mut(), &mut lda, b.as_ptr_mut(), &mut ldb,
            dwork.as_mut_ptr());
    }
    Status::Ok
}

// ---- MB04OW: rank-one update of a trapezoidal/triangular pair. mats = [A (m x m+n), T, x, B, C, d] ----

fn mb04ow_make(n: usize, rng: &mut SmallRng) -> Problem {
    let m = n / 2 + rng.random_range(0..3);
    let pp = around(rng, n);
    let mut a = random_mat(rng, m, m + n);
    keep_triangle(&mut a, true);
    let mut t = random_mat(rng, n, n);
    keep_triangle(&mut t, true);
    Problem {
        mats: vec![a, t, random_mat(rng, m + n, 1), random_mat(rng, m, pp), random_mat(rng, n, pp), random_mat(rng, pp, 1)],
        ..Default::default()
    }
}

fn mb04ow_rust(p: &mut Problem) -> Status {
    let [a, t, x, b, c, d] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&mb04::mb04ow(a.as_mut(), t.as_mut(), x.col_mut(0), b.as_mut(), c.as_mut(), d.col_mut(0)))
}

fn mb04ow_fortran(p: &mut Problem) -> Status {
    let [a, t, x, b, c, d] = &mut p.mats[..] else { unreachable!() };
    let (mut m, mut n, mut pp) = (dim(a.nrows()), dim(t.nrows()), dim(d.nrows()));
    let (mut lda, mut ldt, mut ldb, mut ldc, mut inc1, mut inc2) = (ld(a), ld(t), ld(b), ld(c), 1, 1);
    unsafe {
        ffi::mb04ow_(&mut m, &mut n, &mut pp, a.as_ptr_mut(), &mut lda, t.as_ptr_mut(), &mut ldt, x.as_ptr_mut(), &mut inc1,
            b.as_ptr_mut(), &mut ldb, c.as_ptr_mut(), &mut ldc, d.as_ptr_mut(), &mut inc2);
    }
    Status::Ok
}

/// x is destroyed (documented workspace).
fn mb04ow_clean(p: &mut Problem) {
    p.mats[2].fill(0.0);
}

// ---- MB04OX: rank-one Cholesky update. mats = [A (upper), x] ----

fn mb04ox_make(n: usize, rng: &mut SmallRng) -> Problem {
    let mut a = random_mat(rng, n, n);
    keep_triangle(&mut a, true);
    Problem { mats: vec![a, random_mat(rng, n, 1)], ..Default::default() }
}

fn mb04ox_rust(p: &mut Problem) -> Status {
    let [a, x] = &mut p.mats[..] else { unreachable!() };
    Status::from_result(&mb04::mb04ox(a.as_mut(), x.col_mut(0)))
}

fn mb04ox_fortran(p: &mut Problem) -> Status {
    let [a, x] = &mut p.mats[..] else { unreachable!() };
    // MB04OX does not check N and reads A(N,N) even for N = 0.
    if a.nrows() == 0 {
        return Status::Ok;
    }
    let (mut n, mut lda, mut incx) = (dim(a.nrows()), ld(a), 1);
    unsafe { ffi::mb04ox_(&mut n, a.as_ptr_mut(), &mut lda, x.as_ptr_mut(), &mut incx) };
    Status::Ok
}

/// x is destroyed (documented workspace).
fn mb04ox_clean(p: &mut Problem) {
    p.mats[1].fill(0.0);
}

// ---- MB04MD: 1-norm balancing. mats = [A, SCALE (n x 1)]; scalars = [maxred in / ratio out] ----

fn mb04md_make(n: usize, rng: &mut SmallRng) -> Problem {
    let maxred = [0.0, -1.0, rng.random_range(1.5..100.0)][rng.random_range(0..3)];
    let mut a = graded(rng, n);
    // Some zero rows/columns exercise the MAXRED bound.
    for _ in 0..n / 8 {
        let k = rng.random_range(0..n);
        a.as_mut().row_mut(k).fill(0.0);
    }
    Problem { mats: vec![a, Mat::zeros(n, 1)], scalars: vec![maxred], ..Default::default() }
}

fn mb04md_rust(p: &mut Problem) -> Status {
    let r = mb04::mb04md(p.scalars[0], p.mats[0].as_mut());
    if let Ok((scale, ratio)) = &r {
        p.mats[1] = col(scale);
        p.scalars[0] = *ratio;
    }
    Status::from_result(&r)
}

fn mb04md_fortran(p: &mut Problem) -> Status {
    let [a, scale] = &mut p.mats[..] else { unreachable!() };
    let (mut n, mut lda, mut info) = (dim(a.nrows()), ld(a), 0);
    let mut s = vec![0.0; a.nrows().max(1)];
    unsafe { ffi::mb04md_(&mut n, &mut p.scalars[0], a.as_ptr_mut(), &mut lda, s.as_mut_ptr(), &mut info) };
    if info == 0 {
        *scale = col(&s[..a.nrows()]);
    }
    Status::from_info(info)
}

/// MAXRED in (0, 1): Rust "MAXRED", Fortran INFO = -2.
fn mb04md_bad_maxred() -> Problem {
    Problem { mats: vec![ones(BAD_N, BAD_N), Mat::zeros(BAD_N, 1)], scalars: vec![0.5], ..Default::default() }
}
