//! TP-SG02AD: reference test from slicot/examples (TSG02AD.f, SG02AD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::mat;
use rlicot::s::sb02::{Fact, Jobb};
use rlicot::s::sg02::{sg02ad, Sort};
use rlicot::types::{Dico, Uplo};

#[test]
fn tp_sg02ad() {
    // N=2, M=1, P=3, TOL=0, DICO=C, JOBB=B, FACT=B, UPLO=U, JOBL=Z, SCAL=N, SORT=S, ACC=N
    let a = mat![[0.0, 1.0], [0.0, 0.0]];
    let e = mat![[1.0, 0.0], [0.0, 1.0]];
    let b = mat![[0.0], [1.0]];
    let c = mat![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]];
    let d = mat![[0.0], [0.0], [1.0]];
    let res = sg02ad(
        Dico::Continuous,
        Jobb::B,
        Fact::Both,
        Uplo::Upper,
        Sort::Stable,
        a.as_ref(),
        e.as_ref(),
        b.as_ref(),
        c.as_ref(),
        Some(d.as_ref()),
        None,
        false,
        false,
        0.0,
    )
    .unwrap();
    let expected = mat![[1.7321, 1.0000], [1.0000, 1.7321]];
    for i in 0..2 {
        for j in 0..2 {
            assert!((res.x[(i, j)] - expected[(i, j)]).abs() < 5e-5, "({i},{j})");
        }
    }
}
