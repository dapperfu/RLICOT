//! TP-SB02RD: reference test from slicot/examples (TSB02RD.f, SB02RD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::s::sb02::{sb02rd, Hinv, Sb02qdFact, Sb02qdLyapun, Sb02rdJob, Scal, Sort};
use rlicot::types::{Dico, Trans, Uplo};

#[test]
fn tp_sb02rd() {
    // N = 2, JOB = 'A', DICO = 'C', HINV = 'D', TRANA = 'N', UPLO = 'U',
    // SCAL = 'N', SORT = 'S', FACT = 'N', LYAPUN = 'O'.
    let a = mat![[0.0, 1.0], [0.0, 0.0]];
    let mut q = mat![[1.0, 0.0], [0.0, 2.0]];
    let mut g = mat![[0.0, 0.0], [0.0, 1.0]];
    let (mut t, mut v, mut x) = (Mat::<f64>::zeros(2, 2), Mat::<f64>::zeros(2, 2), Mat::<f64>::zeros(2, 2));
    let r = sb02rd(
        Sb02rdJob::All, Dico::Continuous, Hinv::Direct, Trans::No, Uplo::Upper, Scal::None, Sort::Stable,
        Sb02qdFact::NotFactored, Sb02qdLyapun::Original, a.as_ref(), t.as_mut(), v.as_mut(), g.as_mut(), q.as_mut(), x.as_mut(),
    )
    .unwrap();
    assert!(!r.perturbed);
    let e = mat![[2.0, 1.0], [1.0, 2.0]];
    for i in 0..2 {
        for j in 0..2 {
            assert!((x[(i, j)] - e[(i, j)]).abs() < 5e-5, "X({i},{j})");
        }
    }
    assert!((r.sep.unwrap() - 0.4).abs() < 5e-5);
    assert!((r.rcond.unwrap() - 0.1333).abs() < 5e-5);
    assert!(r.ferr.unwrap() < 5e-5);
}
