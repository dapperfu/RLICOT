//! TP-AB13FD: reference test from slicot/examples (TAB13FD.f, AB13FD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::mat;
use rlicot::a::ab13::ab13fd;

#[test]
fn tp_ab13fd() {
    let a = mat![
        [246.5, 242.5, 202.5, -197.5],
        [-252.5, -248.5, -207.5, 202.5],
        [-302.5, -297.5, -248.5, 242.5],
        [-307.5, -302.5, -252.5, 246.5],
    ];
    // The Fortran INFO = 1 warning may be raised by rounding-level SVD noise at
    // the minimum; beta and omega are still checked.
    let (beta, omega, _) = ab13fd(a.as_ref(), 0.0).unwrap();
    // The .res prints 11 digits (half-ulp 5e-14), so check one digit looser.
    assert!((beta - 0.39196472317e-02).abs() < 1e-12, "{beta}");
    // The minimum is flat: sigma_min(A - jwI) changes by less than the SVD
    // rounding (~eps*||A||) over |dw| ~ 1e-5, so omega is only determined to
    // that level and is checked there.
    assert!((omega - 0.98966520430).abs() < 1e-5, "{omega}");
}
