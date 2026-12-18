//! TP-DE01OD: reference test from slicot/examples (TDE01OD.f, DE01OD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use rlicot::d::de01::{de01od, Conv};

#[test]
fn tp_de01od() {
    let mut a = [0.4862, 0.1948, 0.5788, -0.5861, 0.8254, 0.1815, 0.2904, -0.3599];
    let mut b = [0.2288, 0.3671, 0.6417, 0.3875, 0.2380, 0.4682, 0.5312, 0.6116];
    let expected = [0.5844, 0.5769, 0.6106, 1.0433, 0.6331, 0.4531, 0.7027, 0.9929];
    de01od(Conv::Convolution, &mut a, &mut b).unwrap();
    for i in 0..8 {
        assert!((a[i] - expected[i]).abs() <= 5e-5, "A({}) = {}", i + 1, a[i]);
    }
}
