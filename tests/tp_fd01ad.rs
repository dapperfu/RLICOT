//! TP-FD01AD: reference test from slicot/examples (TFD01AD.f, FD01AD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use rlicot::f::fd01::{fd01ad, Jp};

#[test]
fn tp_fd01ad() {
    let l = 2;
    let lambda = 0.99;
    let mut efor = 1.0e-2;
    let (mut xf, mut yq, mut eb) = (vec![0.0; l], vec![0.0; l], vec![0.0; l + 1]);
    eb[l] = 1.0;
    let (mut ct, mut st, mut sa) = (vec![1.0; l], vec![0.0; l], vec![0.0; l]);
    let mut iwarn = 0;
    for i in 1..=500 {
        let x = (0.3 * i as f64).sin();
        let y = 0.5 * x + 2.0 * (0.3 * (i - 1) as f64).sin();
        let o = fd01ad(Jp::Both, lambda, x, y, &mut efor, &mut xf, &mut eb, &mut ct, &mut st, &mut yq, &mut sa).unwrap();
        iwarn = o.iwarn;
    }
    let close = |g: f64, e: f64| assert!((g - e).abs() < 5e-7, "{g} vs {e}");
    close(xf[0], 4.880088);
    close(xf[1], -1.456881);
    close(yq[0], 12.307615);
    close(yq[1], 2.914057);
    close(eb[0], -0.140367);
    close(eb[1], -0.140367);
    close(eb[2], 0.980099);
    assert!((efor - 0.197e-2).abs() < 5e-6);
    assert_eq!(iwarn, 0);
}
