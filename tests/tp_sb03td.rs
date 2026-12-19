//! TP-SB03TD and TP-SB03UD: reference tests from slicot/examples
//! (TSB03TD.f / TSB03UD.f with their .dat/.res files).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::s::sb03::{sb03td, sb03ud, Sb03qdFact, Sb03qdLyapun, Sb03td, Sb03tdJob};
use rlicot::types::{Trans, Uplo};

fn run(discrete: bool) -> (Mat<f64>, Sb03td) {
    let a = mat![[3.0, 1.0, 1.0], [1.0, 3.0, 0.0], [0.0, 0.0, 3.0]];
    let c = mat![[25.0, 24.0, 15.0], [24.0, 32.0, 8.0], [15.0, 8.0, 40.0]];
    let (mut t, mut u, mut x) = (Mat::<f64>::zeros(3, 3), Mat::<f64>::zeros(3, 3), Mat::<f64>::zeros(3, 3));
    let f = if discrete { sb03ud } else { sb03td };
    let r = f(Sb03tdJob::All, Sb03qdFact::NotFactored, Trans::No, Uplo::Upper, Sb03qdLyapun::Original, 0.0,
        a.as_ref(), t.as_mut(), u.as_mut(), c.as_ref(), x.as_mut()).unwrap();
    (x, r)
}

fn check(x: &Mat<f64>, r: &Sb03td, ex: Mat<f64>, sep: f64, rcond: f64) {
    for i in 0..3 {
        for j in 0..3 {
            assert!((x[(i, j)] - ex[(i, j)]).abs() < 5e-5, "X({i},{j}) = {}", x[(i, j)]);
        }
    }
    assert!((r.scale - 1.0).abs() < 5e-5);
    assert!((r.sep.unwrap() - sep).abs() < 5e-5, "sep {:?}", r.sep);
    assert!((r.rcond.unwrap() - rcond).abs() < 5e-5, "rcond {:?}", r.rcond);
    assert!(r.ferr.unwrap() < 5e-5);
}

#[test]
fn tp_sb03td() {
    let (x, r) = run(false);
    let ex = mat![[3.2604, 2.7187, 1.8616], [2.7187, 4.4271, 0.5699], [1.8616, 0.5699, 6.0461]];
    check(&x, &r, ex, 4.9068, 0.3611);
}

#[test]
fn tp_sb03ud() {
    let (x, r) = run(true);
    let ex = mat![[2.0, 1.0, 1.0], [1.0, 3.0, 0.0], [1.0, 0.0, 4.0]];
    check(&x, &r, ex, 5.2302, 0.1832);
}
