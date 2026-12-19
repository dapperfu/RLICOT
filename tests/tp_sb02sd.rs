//! TP-SB02SD: reference test from slicot/examples (TSB02SD.f, SB02SD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::s::sb02::{sb02md, sb02sd, Hinv, Scal, Sb02qdFact, Sb02qdJob, Sb02qdLyapun, Sort};
use rlicot::types::{Dico, Trans, Uplo};

#[test]
fn tp_sb02sd() {
    let a = mat![[2.0, -1.0], [1.0, 0.0]];
    let q = mat![[0.0, 0.0], [0.0, 1.0]];
    let g = mat![[1.0, 0.0], [0.0, 0.0]];
    let mut a2 = a.clone();
    let x = sb02md(Dico::Discrete, Hinv::Direct, Uplo::Upper, Scal::None, Sort::Stable, a2.as_mut(), g.as_ref(), q.as_ref())
        .unwrap()
        .x;
    let e = mat![[-0.7691, 1.2496], [1.2496, -2.3306]];
    for i in 0..2 {
        for j in 0..2 {
            assert!((x[(i, j)] - e[(i, j)]).abs() < 5e-5, "x({i},{j})");
        }
    }
    let mut t = Mat::<f64>::zeros(2, 2);
    let mut u = Mat::<f64>::zeros(2, 2);
    let r = sb02sd(
        Sb02qdJob::Both,
        Sb02qdFact::NotFactored,
        Trans::No,
        Uplo::Upper,
        Sb02qdLyapun::Original,
        a.as_ref(),
        t.as_mut(),
        u.as_mut(),
        g.as_ref(),
        q.as_ref(),
        x.as_ref(),
    )
    .unwrap();
    assert!(!r.perturbed);
    assert!((r.sep.unwrap() - 0.4456).abs() < 5e-5, "sepd {:?}", r.sep);
    assert!((r.rcond.unwrap() - 0.1445).abs() < 5e-5, "rcond {:?}", r.rcond);
    assert!(r.ferr.unwrap().abs() < 5e-5, "ferr {:?}", r.ferr);
}
