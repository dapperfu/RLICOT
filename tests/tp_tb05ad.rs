//! TP-TB05AD: reference test from slicot/examples (TTB05AD.f, TB05AD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{c64, mat};
use rlicot::t::tb05::{tb05ad, BalEig, InitA};

#[test]
fn tp_tb05ad() {
    let mut a = mat![[1.0, 2.0, 0.0], [4.0, -1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut b = mat![[1.0], [0.0], [1.0]];
    let mut c = mat![[1.0, 0.0, -1.0], [0.0, 0.0, 1.0]];
    let r = tb05ad(BalEig::All, InitA::General, c64::new(0.0, 0.5), a.as_mut(), b.as_mut(), c.as_mut()).unwrap();
    let close = |x: f64, y: f64| (x - y).abs() < 5e-3;
    assert!(close(r.rcond, 0.22), "RCOND = {}", r.rcond);
    for (i, e) in [3.0, -3.0, 1.0].iter().enumerate() {
        assert!(close(r.evre[i], *e) && close(r.evim[i], 0.0), "EV {i} = {}", r.evre[i]);
    }
    let eg = [(0.69, 0.35), (-0.80, -0.40)];
    for (i, (re, im)) in eg.iter().enumerate() {
        assert!(close(r.g[(i, 0)].re, *re) && close(r.g[(i, 0)].im, *im), "G({i}) = {:?}", r.g[(i, 0)]);
    }
    let eh = [(-0.11, -0.05), (-0.43, 0.0), (-0.80, -0.40)];
    for (i, (re, im)) in eh.iter().enumerate() {
        assert!(close(r.hinvb[(i, 0)].re, *re) && close(r.hinvb[(i, 0)].im, *im), "HINVB({i}) = {:?}", r.hinvb[(i, 0)]);
    }
}
