//! TP-AB09DD: reference test from slicot/examples (TAB09DD.f, AB09DD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat, MatRef};
use rlicot::a::ab09::ab09dd;
use rlicot::types::Dico;

fn check(x: MatRef<'_, f64>, e: &Mat<f64>) {
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((x[(i, j)] - e[(i, j)]).abs() < 6e-5, "({i},{j})");
        }
    }
}

#[test]
fn tp_ab09dd() {
    let mut a = mat![
        [-0.04165, 4.92, -4.92, 0.0, 0.0, 0.0, 0.0],
        [0.0, -3.33, 0.0, 0.0, 0.0, 3.33, 0.0],
        [0.545, 0.0, 0.0, -0.545, 0.0, 0.0, 0.0],
        [0.0, 0.0, 4.92, -0.04165, 4.92, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, -3.33, 0.0, 3.33],
        [-5.21, 0.0, 0.0, 0.0, 0.0, -12.5, 0.0],
        [0.0, 0.0, 0.0, -5.21, 0.0, 0.0, -12.5],
    ];
    let mut b = Mat::<f64>::zeros(7, 2);
    b[(5, 0)] = 12.5;
    b[(6, 1)] = 12.5;
    let mut c = Mat::<f64>::zeros(3, 7);
    c[(0, 0)] = 1.0;
    c[(1, 2)] = 1.0;
    c[(2, 3)] = 1.0;
    let mut d = Mat::<f64>::zeros(3, 2);
    let rcond = ab09dd(Dico::Continuous, 5, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut()).unwrap();
    assert!((rcond - 1.0).abs() < 5e-6);
    check(
        a.as_ref().submatrix(0, 0, 5, 5),
        &mat![
            [-0.0416, 4.92, -4.92, 0.0, 0.0],
            [-1.3879, -3.33, 0.0, 0.0, 0.0],
            [0.545, 0.0, 0.0, -0.545, 0.0],
            [0.0, 0.0, 4.92, -0.0416, 4.92],
            [0.0, 0.0, 0.0, -1.3879, -3.33],
        ],
    );
    check(
        b.as_ref().subrows(0, 5),
        &mat![[0.0, 0.0], [3.33, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 3.33]],
    );
    check(
        c.as_ref().subcols(0, 5),
        &mat![[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0]],
    );
    check(d.as_ref(), &Mat::zeros(3, 2));
}
