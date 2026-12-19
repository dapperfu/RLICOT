//! TP-MB03MD: reference test from slicot/examples (TMB03MD.f, MB03MD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use rlicot::m::mb03::mb03md;

#[test]
fn tp_mb03md() {
    let q = [1.0, 2.0, 3.0, 4.0, 5.0];
    let e = [2.0, 3.0, 4.0, 5.0];
    let q2: Vec<f64> = q.iter().map(|x| x * x).collect();
    let e2: Vec<f64> = e.iter().map(|x| x * x).collect();
    let mut pivmin = q2[4];
    for i in 0..4 {
        pivmin = pivmin.max(q2[i]).max(e2[i]);
    }
    let safmin = f64::MIN_POSITIVE;
    pivmin = (pivmin * safmin).max(safmin);
    // RELTOL <= 0 in the data: the driver uses BASE * EPS.
    let reltol = 2.0 * f64::EPSILON / 2.0;
    let r = mb03md(3, -3.0, &q, &e, &q2, &e2, pivmin, 0.0, reltol).unwrap();
    assert_eq!(r.iwarn, 0);
    assert_eq!(r.l, 3);
    assert!((r.theta - 4.75).abs() < 5e-5, "theta = {}", r.theta);
}
