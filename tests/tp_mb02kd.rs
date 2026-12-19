//! TP-MB02KD: reference test from slicot/examples (TMB02KD.f, MB02KD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::Mat;
use rlicot::m::mb02::{mb02kd, Ldblk};
use rlicot::types::Trans;

#[test]
fn tp_mb02kd() {
    let (k, l, m, n) = (3, 2, 4, 5);
    let tcv = [
        4.0, 1.0, 3.0, 5.0, 2.0, 1.0, 4.0, 1.0, 3.0, 4.0, 2.0, 4.0, 3.0, 1.0, 3.0, 0.0, 4.0, 4.0,
        5.0, 1.0, 3.0, 1.0, 4.0, 3.0,
    ];
    let tc = Mat::from_fn(m * k, l, |i, j| tcv[i * l + j]);
    let trv = [
        5.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 3.0, 4.0, 1.0, 5.0, 4.0, 5.0, 4.0, 1.0, 2.0, 2.0, 3.0,
        4.0, 1.0, 3.0, 3.0, 3.0, 3.0,
    ];
    let tr = Mat::from_fn(k, (n - 1) * l, |i, j| trv[i * (n - 1) * l + j]);
    let bv = [0.0, 2.0, 2.0, 2.0, 1.0, 3.0, 3.0, 4.0, 2.0, 3.0];
    let b = Mat::from_fn(n * l, 1, |i, _| bv[i]);
    let mut c = Mat::<f64>::zeros(m * k, 1);
    mb02kd(
        Ldblk::Column,
        Trans::No,
        k,
        l,
        m,
        n,
        1.0,
        0.0,
        tc.as_ref(),
        tr.as_ref(),
        b.as_ref(),
        c.as_mut(),
    )
    .unwrap();
    let exp = [45.0, 76.0, 55.0, 44.0, 84.0, 56.0, 52.0, 70.0, 54.0, 49.0, 63.0, 59.0];
    for i in 0..m * k {
        assert!((c[(i, 0)] - exp[i]).abs() < 5e-5, "row {i}");
    }
}
