//! TP-MB03ND: reference test from slicot/examples (TMB03ND.f, MB03ND.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use rlicot::m::mb03::mb03nd;

#[test]
fn tp_mb03nd() {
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
    assert_eq!(mb03nd(5.0, &q2, &e2, pivmin).unwrap(), 3);
}
