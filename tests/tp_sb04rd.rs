//! TP-SB04RD: reference test from slicot/examples (TSB04RD.f, SB04RD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::s::sb04::{sb04rd, AbSchu};
use rlicot::types::Uplo;

#[test]
fn tp_sb04rd() {
    let a = mat![
        [1.0, 2.0, 3.0, 4.0, 5.0],
        [6.0, 7.0, 8.0, 9.0, 1.0],
        [0.0, 2.0, 3.0, 4.0, 5.0],
        [0.0, 0.0, 6.0, 7.0, 8.0],
        [0.0, 0.0, 0.0, 9.0, 1.0]
    ];
    let b = mat![
        [1.0, 2.0, 3.0, 4.0, 5.0],
        [0.0, 1.0, 2.0, 3.0, 4.0],
        [0.0, 0.0, 1.0, 2.0, 3.0],
        [0.0, 0.0, 0.0, 1.0, -5.0],
        [0.0, 0.0, 0.0, 4.0, 1.0]
    ];
    let mut c = mat![
        [2.0, 4.0, 10.0, 40.0, 7.0],
        [6.0, 20.0, 40.0, 74.0, 38.0],
        [0.0, 2.0, 8.0, 36.0, 2.0],
        [0.0, 0.0, 6.0, 52.0, -9.0],
        [0.0, 0.0, 0.0, 13.0, -43.0]
    ];
    sb04rd(AbSchu::B, Uplo::Upper, Uplo::Upper, a.as_ref(), b.as_ref(), c.as_mut(), 0.0).unwrap();
    let e = Mat::<f64>::identity(5, 5);
    for i in 0..5 {
        for j in 0..5 {
            assert!((c[(i, j)] - e[(i, j)]).abs() < 5e-5, "({i},{j}) {}", c[(i, j)]);
        }
    }
}
