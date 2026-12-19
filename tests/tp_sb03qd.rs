//! TP-SB03QD: reference test from slicot/examples (TSB03QD.f, SB03QD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::s::sb03::{sb03md, sb03qd, Sb03mdFact, Sb03mdJob, Sb03qdFact, Sb03qdJob, Sb03qdLyapun};
use rlicot::types::{Dico, Trans, Uplo};

#[test]
fn tp_sb03qd() {
    let a = mat![[3.0, 1.0, 1.0], [1.0, 3.0, 0.0], [0.0, 0.0, 3.0]];
    let c = mat![[25.0, 24.0, 15.0], [24.0, 32.0, 8.0], [15.0, 8.0, 40.0]];
    let (mut t, mut u, mut x) = (a.clone(), Mat::<f64>::zeros(3, 3), c.clone());
    let s = sb03md(Dico::Continuous, Sb03mdJob::Solution, Sb03mdFact::NotFactored, Trans::No, t.as_mut(), u.as_mut(), x.as_mut()).unwrap();
    let ex = mat![[3.2604, 2.7187, 1.8616], [2.7187, 4.4271, 0.5699], [1.8616, 0.5699, 6.0461]];
    for i in 0..3 {
        for j in 0..3 {
            assert!((x[(i, j)] - ex[(i, j)]).abs() < 5e-5, "X({i},{j})");
        }
    }
    let r = sb03qd(Sb03qdJob::Both, Sb03qdFact::Factored, Trans::No, Uplo::Upper, Sb03qdLyapun::Original, s.scale,
        a.as_ref(), t.as_mut(), u.as_mut(), c.as_ref(), x.as_ref()).unwrap();
    assert!((s.scale - 1.0).abs() < 5e-5);
    assert!((r.sep.unwrap() - 4.9068).abs() < 5e-5, "sep {:?}", r.sep);
    assert!((r.rcond.unwrap() - 0.3611).abs() < 5e-5, "rcond {:?}", r.rcond);
    assert!(r.ferr.unwrap().abs() < 5e-5, "ferr {:?}", r.ferr);
}
