//! TP-SB02MD: reference test from slicot/examples (TSB02MD.f, SB02MD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::mat;
use rlicot::s::sb02::{sb02md, Hinv, Scal, Sort};
use rlicot::types::{Dico, Uplo};

#[test]
fn tp_sb02md() {
    let mut a = mat![[0.0, 1.0], [0.0, 0.0]];
    let q = mat![[1.0, 0.0], [0.0, 2.0]];
    let g = mat![[0.0, 0.0], [0.0, 1.0]];
    let r = sb02md(Dico::Continuous, Hinv::Direct, Uplo::Upper, Scal::None, Sort::Stable, a.as_mut(), g.as_ref(), q.as_ref())
        .unwrap();
    assert!((r.rcond - 0.31).abs() < 5e-3, "rcond {}", r.rcond);
    let e = mat![[2.0, 1.0], [1.0, 2.0]];
    for i in 0..2 {
        for j in 0..2 {
            assert!((r.x[(i, j)] - e[(i, j)]).abs() < 5e-5, "({i},{j})");
        }
    }
}
