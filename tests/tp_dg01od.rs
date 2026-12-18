//! TP-DG01OD: reference test from slicot/examples (TDG01OD.f, DG01OD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use rlicot::d::dg01::{dg01od, Scramble, Weights};

#[test]
fn tp_dg01od() {
    let mut a: Vec<f64> = (1..=16).map(|i| i as f64).collect();
    let mut w = vec![0.0; 16];
    let mut wght = Weights::NotAvailable;
    let e = [
        136.0, -48.2187, -27.3137, -19.9728, -16.0, -13.3454, -11.3137, -9.5913, -8.0, -6.4087,
        -4.6863, -2.6546, 0.0, 3.9728, 11.3137, 32.2187,
    ];
    dg01od(Scramble::None, &mut wght, &mut a, &mut w).unwrap();
    for i in 0..16 {
        assert!((a[i] - e[i]).abs() < 5e-5, "A({i})");
    }
}
