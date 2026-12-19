//! TP-SG03AD: reference test from slicot/examples (TSG03AD.f, SG03AD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::mat;
use rlicot::s::sg03::{sg03ad, Sg03adJob};
use rlicot::types::{Dico, Trans, Uplo};

#[test]
fn tp_sg03ad() {
    // N = 3, JOB = 'B', DICO = 'C', FACT = 'N', TRANS = 'N', UPLO = 'U'.
    let mut a = mat![[3.0, 1.0, 1.0], [1.0, 3.0, 0.0], [1.0, 0.0, 2.0]];
    let mut e = mat![[1.0, 3.0, 0.0], [3.0, 2.0, 1.0], [1.0, 0.0, 1.0]];
    let mut x = mat![[-64.0, -73.0, -28.0], [0.0, -70.0, -25.0], [0.0, 0.0, -18.0]];
    let r = sg03ad(Dico::Continuous, Sg03adJob::Both, Trans::No, Uplo::Upper, a.as_mut(), e.as_mut(), None, x.as_mut())
        .unwrap();
    let sep = r.sep.unwrap();
    assert!((sep - 0.29).abs() < 0.005, "SEP = {sep}");
    let ferr = r.ferr.unwrap();
    assert!((ferr - 0.40e-13).abs() < 0.005e-13, "FERR = {ferr}");
    assert_eq!(r.scale, 1.0);
    let ex = mat![[-2.0, -1.0, 0.0], [-1.0, -3.0, -1.0], [0.0, -1.0, -3.0]];
    for i in 0..3 {
        for j in 0..3 {
            assert!((x[(i, j)] - ex[(i, j)]).abs() < 5e-5, "X({i},{j}) = {}", x[(i, j)]);
        }
    }
}
