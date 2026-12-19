//! TP-SB02PD: reference test from slicot/examples (TSB02PD.f, SB02PD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::mat;
use rlicot::s::sb02::{sb02pd, Sb02pdJob};
use rlicot::types::{Trans, Uplo};

#[test]
fn tp_sb02pd() {
    // N = 2, JOB = 'A', TRANA = 'N', UPLO = 'U'.
    let a = mat![[0.0, 1.0], [0.0, 0.0]];
    let q = mat![[1.0, 0.0], [0.0, 2.0]];
    let g = mat![[0.0, 0.0], [0.0, 1.0]];
    let r = sb02pd(Sb02pdJob::All, Trans::No, Uplo::Upper, a.as_ref(), g.as_ref(), q.as_ref()).unwrap();
    assert!(r.converged);
    let e = mat![[2.0, 1.0], [1.0, 2.0]];
    for i in 0..2 {
        for j in 0..2 {
            assert!((r.x[(i, j)] - e[(i, j)]).abs() < 5e-5, "X({i},{j})");
        }
    }
    assert!((r.rcond.unwrap() - 0.1333).abs() < 5e-5);
    // Printed 0.0000000000000063: a rounding-level bound.
    let ferr = r.ferr.unwrap();
    assert!((0.0..1e-13).contains(&ferr), "{ferr}");
}
