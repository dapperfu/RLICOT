//! TP-TB01ID: reference test from slicot/examples (TTB01ID.f, TB01ID.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::t::tb01::{tb01id, BalanceJob};

fn check(got: &Mat<f64>, want: &Mat<f64>, name: &str) {
    for i in 0..want.nrows() {
        for j in 0..want.ncols() {
            let w = want[(i, j)];
            // .res prints 7 significant digits.
            assert!((got[(i, j)] - w).abs() <= 5e-7 * w.abs(), "{name}({i},{j}) {} vs {w}", got[(i, j)]);
        }
    }
}

#[test]
fn tp_tb01id() {
    let mut a = mat![
        [0.0, 1.0, 0.0, 0.0, 0.0],
        [-1.58e6, -1.257e3, 0.0, 0.0, 0.0],
        [3.541e14, 0.0, -1.434e3, 0.0, -5.33e11],
        [0.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, -1.863e4, -1.482],
    ];
    let mut b = mat![[0.0, 0.0], [1.103e2, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 8.333e-3]];
    let mut c = mat![
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0],
        [6.664e-1, 0.0, -6.2e-13, 0.0, 0.0],
        [0.0, 0.0, -1.0e-3, 1.896e6, 1.508e2],
    ];
    let (scale, maxred) = tb01id(BalanceJob::All, 0.0, a.as_mut(), b.as_mut(), c.as_mut()).unwrap();

    let ea = mat![
        [0.0, 1.0e4, 0.0, 0.0, 0.0],
        [-1.58e2, -1.257e3, 0.0, 0.0, 0.0],
        [3.541e4, 0.0, -1.434e3, 0.0, -5.33e2],
        [0.0, 0.0, 0.0, 0.0, 1.0e2],
        [0.0, 0.0, 0.0, -1.863e2, -1.482],
    ];
    let eb = mat![[0.0, 0.0], [1.103e3, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 8.333e1]];
    let ec = mat![
        [1.0e-5, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0e5, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0e-6, 0.0],
        [6.664e-6, 0.0, -6.2e-8, 0.0, 0.0],
        [0.0, 0.0, -1.0e2, 1.896, 1.508e-2],
    ];
    check(&a, &ea, "A");
    check(&b, &eb, "B");
    check(&c, &ec, "C");
    let es = [1.0e-5, 1.0e-1, 1.0e5, 1.0e-6, 1.0e-4];
    for j in 0..5 {
        assert!((scale[j] - es[j]).abs() <= 5e-7 * es[j], "SCALE({j})");
    }
    // Printed as 0.3488E+10 (E13.4).
    assert!((maxred - 0.3488e10).abs() <= 0.00005e10, "MAXRED {maxred}");
}
