//! TP-MB04YD: reference test from slicot/examples (TMB04YD.f, MB04YD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::Mat;
use rlicot::m::mb04::{mb04yd, JobQz};

#[test]
fn tp_mb04yd() {
    let mut q = [1.0, 2.0, 3.0, 4.0, 5.0];
    let mut e = [2.0, 3.0, 4.0, 5.0];
    let mut inul = [false; 5];
    let mut u = Mat::<f64>::zeros(0, 0);
    let mut v = Mat::<f64>::zeros(0, 0);
    let r = mb04yd(JobQz::None, JobQz::None, 5, 5, None, 2.0, &mut q, &mut e, u.as_mut(), v.as_mut(), &mut inul, 0.0, 0.0).unwrap();
    let eq = [0.4045, 1.9839, 3.4815, 5.3723, 7.9948];
    let ee = [0.0, 0.0, 0.0128, 0.0273];
    // MB04YD.res prints +0.4045 and +1.9839; the Fortran built against the
    // installed reference LAPACK prints -0.4045 and -1.9839 (sign of the 2x2
    // SVD rotations), as does this port. Signs of singular values are free.
    for i in 0..5 {
        assert!((q[i].abs() - eq[i]).abs() < 5e-5, "q[{i}] = {}", q[i]);
    }
    for i in 0..4 {
        assert!((e[i] - ee[i]).abs() < 5e-5, "e[{i}] = {}", e[i]);
    }
    assert_eq!(r.rank, 3);
    assert!((r.theta - 2.0).abs() < 5e-5);
}
