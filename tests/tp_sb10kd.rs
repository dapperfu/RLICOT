//! TP-SB10KD: reference test from slicot/examples (TSB10KD.f, SB10KD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::s::sb10::sb10kd;

fn close(x: &Mat<f64>, e: &Mat<f64>) {
    assert_eq!(x.shape(), e.shape());
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((x[(i, j)] - e[(i, j)]).abs() < 1e-4, "({i},{j}) {} vs {}", x[(i, j)], e[(i, j)]);
        }
    }
}

#[test]
fn tp_sb10kd() {
    let a = mat![
        [0.2, 0.0, 0.3, 0.0, -0.3, -0.1],
        [-0.3, 0.2, -0.4, -0.3, 0.0, 0.0],
        [-0.1, 0.1, -0.1, 0.0, 0.0, -0.3],
        [0.1, 0.0, 0.0, -0.1, -0.1, 0.0],
        [0.0, 0.3, 0.6, 0.2, 0.1, -0.4],
        [0.2, -0.4, 0.0, 0.0, 0.2, -0.2],
    ];
    let b = mat![[-1.0, -2.0], [1.0, 3.0], [-3.0, -4.0], [1.0, -2.0], [0.0, 1.0], [1.0, 5.0]];
    let c = mat![[1.0, -1.0, 2.0, -2.0, 0.0, -3.0], [-3.0, 0.0, 1.0, -1.0, 1.0, -1.0]];
    let r = sb10kd(a.as_ref(), b.as_ref(), c.as_ref(), 1.1).unwrap();
    close(
        &r.ak,
        &mat![
            [0.0337, 0.0222, 0.0858, 0.1264, -0.1872, 0.1547],
            [0.4457, 0.0668, -0.2255, -0.3204, -0.4548, -0.0691],
            [-0.2419, -0.2506, -0.0982, -0.1321, -0.0130, -0.0838],
            [-0.4402, 0.3654, -0.0335, -0.2444, 0.6366, -0.6469],
            [-0.3623, 0.3854, 0.4162, 0.4502, 0.0065, 0.1261],
            [-0.0121, -0.4377, 0.0604, 0.2265, -0.3389, 0.4542],
        ],
    );
    close(
        &r.bk,
        &mat![
            [0.0931, -0.0269],
            [-0.0872, 0.1599],
            [0.0956, -0.1469],
            [-0.1728, 0.0129],
            [0.2022, -0.1154],
            [0.2419, -0.1737],
        ],
    );
    close(
        &r.ck,
        &mat![
            [-0.3677, 0.2188, 0.0403, -0.0854, 0.3564, -0.3535],
            [0.1624, -0.0708, 0.0058, 0.0606, -0.2163, 0.1802],
        ],
    );
    close(&r.dk, &mat![[-0.0857, -0.0246], [0.0460, 0.0074]]);
    // RCOND(1..3) are SB02OD's U1 condition estimates; they depend on the
    // Schur basis of the LAPACK build (the Fortran reference built here prints
    // 0.11269D-01 0.17596D-01 0.18225D+00, not the .res values), so only
    // RCOND(4) is checked against SB10KD.res.
    assert!((r.rcond[3] - 0.75968e-03).abs() < 1e-3 * 0.75968e-03, "rcond 4: {}", r.rcond[3]);
}
