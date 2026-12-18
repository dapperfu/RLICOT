//! TP-MB03OD: reference test from slicot/examples (TMB03OD.f, MB03OD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::mat;
use rlicot::m::mb03::{mb03od, JobQr};

#[test]
fn tp_mb03od() {
    let mut a = mat![
        [1.0, 2.0, 6.0, 3.0, 5.0],
        [-2.0, -1.0, -1.0, 0.0, -2.0],
        [5.0, 5.0, 1.0, 5.0, 1.0],
        [-2.0, -1.0, -1.0, 0.0, -2.0],
        [4.0, 8.0, 4.0, 20.0, 4.0],
        [-2.0, -1.0, -1.0, 0.0, -2.0],
    ];
    let r = mb03od(JobQr::Factor, a.as_mut(), &[false; 5], 5e-16, 0.0).unwrap();
    assert_eq!(r.rank, 4);
    let jpvt: Vec<usize> = r.jpvt.iter().map(|k| k + 1).collect();
    assert_eq!(jpvt, vec![4, 3, 1, 5, 2]);
    let sval = [22.7257, 1.4330, 0.0000];
    for i in 0..3 {
        assert!((r.sval[i] - sval[i]).abs() < 5e-5, "sval[{i}] = {}", r.sval[i]);
    }
}
