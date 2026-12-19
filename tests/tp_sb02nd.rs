//! TP-SB02ND: reference test from slicot/examples (TSB02ND.f, SB02ND.dat/.res).
//! The example computes X with SB02OD; X is taken from SB02ND.res (identity).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::mat;
use rlicot::s::sb02::{sb02nd, RFact};
use rlicot::types::{Dico, Uplo};

#[test]
fn tp_sb02nd() {
    let a = mat![[2.0, -1.0], [1.0, 0.0]];
    let b = mat![[1.0], [0.0]];
    let d = mat![[0.0], [0.0], [0.0]];
    let mut x = mat![[1.0, 0.0], [0.0, 1.0]];
    let r = sb02nd(Dico::Discrete, RFact::D, Uplo::Upper, a.as_ref(), b.as_ref(), d.as_ref(), &[], None, x.as_mut(), 0.0).unwrap();
    let e = [2.0, -1.0];
    for j in 0..2 {
        assert!((r.f[(0, j)] - e[j]).abs() < 5e-5, "F(1,{j})");
    }
}
