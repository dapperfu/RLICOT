//! TP-AB05MD: reference test from slicot/examples (TAB05MD.f, AB05MD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::a::ab05::ab05md;
use rlicot::types::Uplo;

fn close(x: &Mat<f64>, e: &Mat<f64>) {
    assert_eq!((x.nrows(), x.ncols()), (e.nrows(), e.ncols()));
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((x[(i, j)] - e[(i, j)]).abs() < 5e-5, "({i},{j})");
        }
    }
}

#[test]
fn tp_ab05md() {
    let a1 = mat![[1.0, 0.0, -1.0], [0.0, -1.0, 1.0], [1.0, 1.0, 2.0]];
    let b1 = mat![[1.0, 2.0], [1.0, 0.0], [0.0, 1.0]];
    let c1 = mat![[3.0, -2.0, 1.0], [0.0, 1.0, 0.0]];
    let d1 = mat![[1.0, 0.0], [0.0, 1.0]];
    let a2 = mat![[-3.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, -1.0, 2.0]];
    let b2 = mat![[0.0, 1.0], [-1.0, 0.0], [0.0, 2.0]];
    let c2 = mat![[1.0, 1.0, 0.0], [1.0, 1.0, -1.0]];
    let d2 = mat![[1.0, 1.0], [0.0, 1.0]];
    let (a, b, c, d) = ab05md(
        Uplo::Lower,
        a1.as_ref(),
        b1.as_ref(),
        c1.as_ref(),
        d1.as_ref(),
        a2.as_ref(),
        b2.as_ref(),
        c2.as_ref(),
        d2.as_ref(),
    )
    .unwrap();
    close(
        &a,
        &mat![
            [1.0, 0.0, -1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 2.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, -3.0, 0.0, 0.0],
            [-3.0, 2.0, -1.0, 1.0, 0.0, 1.0],
            [0.0, 2.0, 0.0, 0.0, -1.0, 2.0],
        ],
    );
    close(&b, &mat![[1.0, 2.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [-1.0, 0.0], [0.0, 2.0]]);
    close(&c, &mat![[3.0, -1.0, 1.0, 1.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0, 1.0, -1.0]]);
    close(&d, &mat![[1.0, 1.0], [0.0, 1.0]]);
}
