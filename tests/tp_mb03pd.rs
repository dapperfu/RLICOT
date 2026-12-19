//! TP-MB03PD: reference test from slicot/examples (TMB03PD.f, MB03PD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::mat;
use rlicot::m::mb03::mb03pd;

#[test]
fn tp_mb03pd() {
    let mut a = mat![
        [1.0, 2.0, 6.0, 3.0, 5.0],
        [-2.0, -1.0, -1.0, 0.0, -2.0],
        [5.0, 5.0, 1.0, 5.0, 1.0],
        [-2.0, -1.0, -1.0, 0.0, -2.0],
        [4.0, 8.0, 4.0, 20.0, 4.0],
        [-2.0, -1.0, -1.0, 0.0, -2.0],
    ];
    let mut jpvt = [0usize; 6];
    let r = mb03pd(a.as_mut(), Some(&mut jpvt), 5e-16, 0.0).unwrap();
    assert_eq!(r.rank, 4);
    // The .res prints 1-based indices 2 4 6 3 1 5.
    assert_eq!(jpvt, [1, 3, 5, 2, 0, 4]);
    let exp = [24.5744, 0.9580, 0.0000];
    for i in 0..3 {
        assert!((r.sval[i] - exp[i]).abs() < 5e-5, "sval[{i}] = {}", r.sval[i]);
    }
}
