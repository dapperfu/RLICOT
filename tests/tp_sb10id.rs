//! TP-SB10ID: reference test from slicot/examples (TSB10ID.f, SB10ID.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::s::sb10::sb10id;

/// The controller state basis comes from SVDs in SB10JD, so each state is fixed only up
/// to sign: `s` holds the row signs and `t` the column signs applied to `x` before comparing.
fn close_signed(x: &Mat<f64>, e: &Mat<f64>, s: &[f64], t: &[f64]) {
    assert_eq!((x.nrows(), x.ncols()), (e.nrows(), e.ncols()));
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            let v = s[i] * t[j] * x[(i, j)];
            assert!((v - e[(i, j)]).abs() < 5e-4, "({i},{j}): {v} vs {}", e[(i, j)]);
        }
    }
}

fn close(x: &Mat<f64>, e: &Mat<f64>) {
    assert_eq!((x.nrows(), x.ncols()), (e.nrows(), e.ncols()));
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((x[(i, j)] - e[(i, j)]).abs() < 5e-4, "({i},{j}): {} vs {}", x[(i, j)], e[(i, j)]);
        }
    }
}

#[test]
fn tp_sb10id() {
    let a = mat![
        [-1.0, 0.0, 4.0, 5.0, -3.0, -2.0],
        [-2.0, 4.0, -7.0, -2.0, 0.0, 3.0],
        [-6.0, 9.0, -5.0, 0.0, 2.0, -1.0],
        [-8.0, 4.0, 7.0, -1.0, -3.0, 0.0],
        [2.0, 5.0, 8.0, -9.0, 1.0, -4.0],
        [3.0, -5.0, 8.0, 0.0, 2.0, -6.0],
    ];
    let b = mat![[-3.0, -4.0], [2.0, 0.0], [-5.0, -7.0], [4.0, -6.0], [-3.0, 9.0], [1.0, -2.0]];
    let c = mat![[1.0, -1.0, 2.0, -4.0, 0.0, -3.0], [-3.0, 0.0, 5.0, -1.0, 1.0, 1.0], [-7.0, 5.0, 0.0, -8.0, 2.0, -2.0]];
    let d = mat![[1.0, -2.0], [0.0, 4.0], [5.0, -3.0]];
    let r = sb10id(a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), 1.0).unwrap();
    let ebk = mat![
        [-10.2905, -16.5382, -10.9782],
        [-4.3598, -8.7525, -5.1447],
        [6.5962, 1.8975, 6.2316],
        [-9.8770, -14.7041, -11.8778],
        [-9.6726, -22.7309, -18.2692],
    ];
    let sg: Vec<f64> = (0..5).map(|i| (r.bk[(i, 0)] * ebk[(i, 0)]).signum()).collect();
    let one = [1.0; 5];
    close_signed(
        &r.ak,
        &mat![
            [-39.0671, 9.9293, 22.2322, -27.4113, 43.8655],
            [-6.6117, 3.0006, 11.0878, -11.4130, 15.4269],
            [33.6805, -6.6934, -23.9953, 14.1438, -33.4358],
            [-32.3191, 9.7316, 25.4033, -24.0473, 42.0517],
            [-44.1655, 18.7767, 34.8873, -42.4369, 50.8437],
        ],
        &sg,
        &sg,
    );
    close_signed(&r.bk, &ebk, &sg, &one);
    close_signed(
        &r.ck,
        &mat![[-0.6647, -0.0599, -1.0376, 0.5619, 1.7297], [-8.4202, 3.9573, 7.3094, -7.6283, 10.6768]],
        &one,
        &sg,
    );
    close(&r.dk, &mat![[0.8466, 0.4979, -0.6993], [-1.2226, -4.8689, -4.5056]]);
    let e = [0.013861, 0.0090541];
    for (k, (&x, &y)) in r.rcond.iter().zip(e.iter()).enumerate() {
        assert!((x - y).abs() <= 5e-5 * y, "RCOND({}) {x} vs {y}", k + 1);
    }
}
