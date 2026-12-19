//! TP-MB04XD: reference test from slicot/examples (TMB04XD.f, MB04XD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::m::mb04::{mb04xd, JobUv};

/// Columns are compared up to sign: MB04XD.res was printed with a LAPACK older
/// than 3.10, whose DLARTG chose other rotation signs than the one the port
/// follows, so the bidiagonal entries and the singular vectors outside the
/// subspace may come out negated.
fn close(x: &Mat<f64>, e: &Mat<f64>) {
    for j in 0..e.ncols() {
        let s = if (0..e.nrows()).map(|i| x[(i, j)] * e[(i, j)]).sum::<f64>() < 0.0 { -1.0 } else { 1.0 };
        for i in 0..e.nrows() {
            assert!((s * x[(i, j)] - e[(i, j)]).abs() < 5e-4, "({i},{j}): {} vs {}", x[(i, j)], e[(i, j)]);
        }
    }
}

#[test]
fn tp_mb04xd() {
    let mut a = mat![
        [0.80010, 0.39985, 0.60005, 0.89999],
        [0.29996, 0.69990, 0.39997, 0.82997],
        [0.49994, 0.60003, 0.20012, 0.79011],
        [0.90013, 0.20016, 0.79995, 0.85002],
        [0.39998, 0.80006, 0.49985, 0.99016],
        [0.20002, 0.90007, 0.70009, 1.02994]
    ];
    let mut u = Mat::<f64>::zeros(6, 6);
    let mut v = Mat::<f64>::zeros(4, 4);
    let mut q = vec![0.0; 7];
    let mut inul = vec![false; 6];
    let o = mb04xd(JobUv::All, JobUv::All, None, 0.001, a.as_mut(), u.as_mut(), v.as_mut(), &mut q, &mut inul, 0.0, 0.0).unwrap();
    assert_eq!(o.iwarn, 0);
    assert_eq!(o.rank, 3);
    let qe = [3.2280, 0.8714, 0.3698, 0.0001, -0.0287, 0.0168, 0.0000];
    for i in 0..7 {
        assert!((q[i].abs() - f64::abs(qe[i])).abs() < 5e-5, "q[{i}] = {}", q[i]);
    }
    close(
        &u,
        &mat![
            [0.8933, 0.4328, -0.1209, 0.2499, -0.5812, 0.4913],
            [-0.4493, 0.8555, -0.2572, 0.1617, -0.4608, -0.7379],
            [-0.0079, 0.2841, 0.9588, -0.5352, 0.1892, 0.0525],
            [0.0000, 0.0000, 0.0003, -0.1741, 0.3389, -0.3397],
            [0.0000, 0.0000, 0.0000, 0.6482, 0.5428, 0.1284],
            [0.0000, 0.0000, 0.0000, -0.4176, -0.0674, 0.2819]
        ],
    );
    assert_eq!(inul, [false, false, false, true, true, true]);
    close(
        &v,
        &mat![
            [-0.3967, -0.7096, 0.4612, -0.3555],
            [0.9150, -0.2557, 0.2414, -0.5687],
            [-0.0728, 0.6526, 0.5215, -0.2128],
            [0.0000, 0.0720, 0.6761, 0.7106]
        ],
    );
}
