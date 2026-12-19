//! TP-SG03BD: reference test from slicot/examples (TSG03BD.f, SG03BD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::mat;
use rlicot::s::sg03::sg03bd;
use rlicot::types::{Dico, Trans};

#[test]
fn tp_sg03bd() {
    let mut a = mat![[-1.0, 3.0, -4.0], [0.0, 5.0, -2.0], [-4.0, 4.0, 1.0]];
    let mut e = mat![[2.0, 1.0, 3.0], [2.0, 0.0, 1.0], [4.0, 5.0, 1.0]];
    let b = mat![[2.0, -1.0, 7.0]];
    let r = sg03bd(Dico::Continuous, Trans::No, a.as_mut(), e.as_mut(), None, b.as_ref()).unwrap();
    assert!((r.scale - 1.0).abs() < 5e-5);
    let u = mat![[1.6003, -0.4418, -0.1523], [0.0, 0.6795, -0.2499], [0.0, 0.0, 0.2041]];
    for i in 0..3 {
        for j in 0..3 {
            assert!((r.u[(i, j)] - u[(i, j)]).abs() < 5e-5, "({i},{j}) {}", r.u[(i, j)]);
        }
    }
}
