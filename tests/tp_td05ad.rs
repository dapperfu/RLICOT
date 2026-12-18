//! TP-TD05AD: reference test from slicot/examples (TTD05AD.f, TD05AD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use rlicot::t::td05::{FreqUnit, OutputForm, td05ad};

#[test]
fn tp_td05ad() {
    let a = [1.0, 1.0, 0.0, 0.0, 2.0, 1.0];
    let b = [6.0, 2.0, 3.0, 1.0];
    let (r, i) = td05ad(FreqUnit::Radians, OutputForm::Cartesian, 1.0, &a, &b).unwrap();
    assert!((r - 0.8462).abs() < 5e-5, "{r}");
    assert!((i + 0.2308).abs() < 5e-5, "{i}");
}
