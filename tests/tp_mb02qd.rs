//! TP-MB02QD: reference test from slicot/examples (TMB02QD.f, MB02QD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::m::mb02::{mb02qd, Mb02qdJob};

#[test]
fn tp_mb02qd() {
    let mut a = mat![
        [2.0, 2.0, -3.0],
        [3.0, 3.0, -1.0],
        [4.0, 4.0, -5.0],
        [-1.0, -1.0, -2.0],
    ];
    let mut b = Mat::<f64>::zeros(4, 2);
    b[(0, 0)] = 1.0;
    b[(3, 1)] = 1.0;
    let r = mb02qd(Mb02qdJob::LeastSquares, None, 2.3e-16, 0.0, a.as_mut(), b.as_mut(), None).unwrap();
    assert_eq!(r.rank, 2);
    let sval = [7.8659, 2.6698, 0.0];
    for i in 0..3 {
        assert!((r.sval[i] - sval[i]).abs() < 5e-5, "sval {i}");
    }
    let x = [[-0.0034, -0.1054], [-0.0034, -0.1054], [-0.0816, -0.1973]];
    for i in 0..3 {
        for j in 0..2 {
            assert!((b[(i, j)] - x[i][j]).abs() < 5e-5, "x({i},{j}) = {}", b[(i, j)]);
        }
    }
}
