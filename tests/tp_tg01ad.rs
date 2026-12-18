//! TP-TG01AD: reference test from slicot/examples (TTG01AD.f, TG01AD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::t::tg01::{tg01ad, BalanceJob};

fn check(x: &Mat<f64>, exp: &Mat<f64>, tol: f64) {
    for i in 0..exp.nrows() {
        for j in 0..exp.ncols() {
            assert!((x[(i, j)] - exp[(i, j)]).abs() < tol, "({i},{j}): {} vs {}", x[(i, j)], exp[(i, j)]);
        }
    }
}

#[test]
fn tp_tg01ad() {
    let mut a = mat![
        [-1.0, 0.0, 0.0, 0.003],
        [0.0, 0.0, 0.1, 0.02],
        [100.0, 10.0, 0.0, 0.4],
        [0.0, 0.0, 0.0, 0.0],
    ];
    let mut e = mat![
        [1.0, 0.2, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.01],
        [300.0, 90.0, 6.0, 0.3],
        [0.0, 0.0, 20.0, 0.0],
    ];
    let mut b = mat![[10.0, 0.0], [0.0, 0.0], [0.0, 1000.0], [10000.0, 10000.0]];
    let mut c = mat![[-0.1, 0.0, 0.001, 0.0], [0.0, 0.01, -0.001, 0.0001]];
    let (ls, rs) = tg01ad(BalanceJob::All, 0.0, a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut()).unwrap();
    let tol = 5e-5;
    check(&a, &mat![
        [-1.0, 0.0, 0.0, 0.3],
        [0.0, 0.0, 1.0, 2.0],
        [1.0, 0.1, 0.0, 0.4],
        [0.0, 0.0, 0.0, 0.0],
    ], tol);
    check(&e, &mat![
        [1.0, 0.2, 0.0, 0.0],
        [0.0, 1.0, 0.0, 1.0],
        [3.0, 0.9, 0.6, 0.3],
        [0.0, 0.0, 0.2, 0.0],
    ], tol);
    check(&b, &mat![[100.0, 0.0], [0.0, 0.0], [0.0, 100.0], [100.0, 100.0]], tol);
    check(&c, &mat![[-0.01, 0.0, 0.001, 0.0], [0.0, 0.001, -0.001, 0.001]], tol);
    let el = [10.0, 10.0, 0.1, 0.01];
    let er = [0.1, 0.1, 1.0, 10.0];
    for i in 0..4 {
        assert!((ls[i] - el[i]).abs() < tol && (rs[i] - er[i]).abs() < tol, "{i}");
    }
}
