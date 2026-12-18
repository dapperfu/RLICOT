//! TP-MB04UD: reference test from slicot/examples (TMB04UD.f, MB04UD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::m::mb04::{mb04ud, JobQz};

#[test]
fn tp_mb04ud() {
    let mut a = mat![
        [2.0, 0.0, 2.0, -2.0],
        [0.0, -2.0, 0.0, 2.0],
        [2.0, 0.0, -2.0, 0.0],
        [2.0, -2.0, 0.0, 2.0],
    ];
    let mut e = mat![
        [1.0, 0.0, 1.0, -1.0],
        [0.0, -1.0, 0.0, 1.0],
        [1.0, 0.0, -1.0, 0.0],
        [1.0, -1.0, 0.0, 1.0],
    ];
    let ea = mat![
        [0.5164, 1.0328, 1.1547, -2.3094],
        [0.0, -2.5820, 0.0, -1.1547],
        [0.0, 0.0, -3.4641, 0.0],
        [0.0, 0.0, 0.0, -3.4641],
    ];
    let ee = mat![
        [0.2582, 0.5164, 0.5774, -1.1547],
        [0.0, -1.2910, 0.0, -0.5774],
        [0.0, 0.0, -1.7321, 0.0],
        [0.0, 0.0, 0.0, -1.7321],
    ];
    let mut q = Mat::<f64>::zeros(0, 0);
    let mut z = Mat::<f64>::zeros(0, 0);
    let (rank, istair) =
        mb04ud(JobQz::None, JobQz::None, a.as_mut(), e.as_mut(), q.as_mut(), z.as_mut(), 0.0).unwrap();
    assert_eq!(rank, 4);
    assert_eq!(istair, vec![1, 2, 3, 4]);
    for i in 0..4 {
        for j in 0..4 {
            assert!((a[(i, j)] - ea[(i, j)]).abs() < 5e-5, "A({i},{j})");
            assert!((e[(i, j)] - ee[(i, j)]).abs() < 5e-5, "E({i},{j})");
        }
    }
}
