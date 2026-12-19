//! TP-SB03MD: reference test from slicot/examples (TSB03MD.f, SB03MD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::s::sb03::{sb03md, Sb03mdFact, Sb03mdJob};
use rlicot::types::{Dico, Trans};

#[test]
fn tp_sb03md() {
    let mut a = mat![[3.0, 1.0, 1.0], [1.0, 3.0, 0.0], [0.0, 0.0, 3.0]];
    let mut u = Mat::<f64>::zeros(3, 3);
    let mut c = mat![[25.0, 24.0, 15.0], [24.0, 32.0, 8.0], [15.0, 8.0, 40.0]];
    let r = sb03md(Dico::Discrete, Sb03mdJob::Solution, Sb03mdFact::NotFactored, Trans::No, a.as_mut(), u.as_mut(), c.as_mut())
        .unwrap();
    assert!(!r.perturbed);
    let e = mat![[2.0, 1.0, 1.0], [1.0, 3.0, 0.0], [1.0, 0.0, 4.0]];
    for i in 0..3 {
        for j in 0..3 {
            assert!((c[(i, j)] - e[(i, j)]).abs() < 5e-5, "({i},{j})");
        }
    }
    assert!((r.scale - 1.0).abs() < 5e-5);
}
