//! TP-SB03OD: reference test from slicot/examples (TSB03OD.f, SB03OD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::s::sb03::{sb03od, Sb03mdFact};
use rlicot::types::{Dico, Trans};

#[test]
fn tp_sb03od() {
    let mut a = mat![[-1.0, 37.0, -12.0, -12.0], [-1.0, -10.0, 0.0, 4.0], [2.0, -4.0, 7.0, -6.0], [2.0, 2.0, 7.0, -9.0]];
    let b = mat![
        [1.0, 2.5, 1.0, 3.5],
        [0.0, 1.0, 0.0, 1.0],
        [-1.0, -2.5, -1.0, -1.5],
        [1.0, 2.5, 4.0, -5.5],
        [-1.0, -2.5, -4.0, 3.5]
    ];
    let mut q = Mat::<f64>::zeros(4, 4);
    let r = sb03od(Dico::Continuous, Sb03mdFact::NotFactored, Trans::No, a.as_mut(), q.as_mut(), b.as_ref()).unwrap();
    let ut = mat![[1.0, 0.0, 0.0, 0.0], [3.0, 1.0, 0.0, 0.0], [2.0, -1.0, 1.0, 0.0], [-1.0, 1.0, -2.0, 1.0]];
    let x: Mat<f64> = r.u.transpose() * &r.u;
    let ex = mat![[1.0, 3.0, 2.0, -1.0], [3.0, 10.0, 5.0, -2.0], [2.0, 5.0, 6.0, -5.0], [-1.0, -2.0, -5.0, 7.0]];
    for i in 0..4 {
        for j in 0..4 {
            assert!((r.u[(j, i)] - ut[(i, j)]).abs() < 5e-5, "U'({i},{j})");
            assert!((x[(i, j)] - ex[(i, j)]).abs() < 5e-5, "X({i},{j})");
        }
    }
    assert!((r.scale - 1.0).abs() < 5e-5);
}
