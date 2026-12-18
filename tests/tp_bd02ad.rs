//! TP-BD02AD: reference test from slicot/examples (TBD02AD.f, BD02AD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::b::bd02::{bd02ad, Bd02Def};

fn close(x: &Mat<f64>, y: &Mat<f64>) {
    assert_eq!((x.nrows(), x.ncols()), (y.nrows(), y.ncols()));
    for i in 0..x.nrows() {
        for j in 0..x.ncols() {
            assert!((x[(i, j)] - y[(i, j)]).abs() < 5e-5, "({i},{j})");
        }
    }
}

#[test]
fn tp_bd02ad() {
    // BD02AD.dat: DEF = 'D', NR = (1, 1).
    let s = bd02ad(Bd02Def::Default, [1, 1], &mut [0.0; 7], &mut [0; 7]).unwrap();
    assert_eq!(s.note, "Laub 1979, Ex. 2: uncontrollable-unobservable data");
    assert!(!s.vec[3] && !s.vec[7]);
    close(&s.e, &mat![[1.0, 0.0], [0.0, 1.0]]);
    close(&s.a, &mat![[4.0, 3.0], [-4.5, -3.5]]);
    close(&s.b, &mat![[1.0], [-1.0]]);
    close(&s.c, &mat![[3.0, 2.0]]);
    close(&s.d, &mat![[0.0]]);
}
