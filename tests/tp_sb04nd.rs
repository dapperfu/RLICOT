//! TP-SB04ND: reference test from slicot/examples (TSB04ND.f, SB04ND.dat/.res).
//! Reference: Req: TP-SB04ND, plans/20261218_173616_complete-slicot-port.md

use faer::mat;
use rlicot::s::sb04::{sb04nd, AbSchu};
use rlicot::types::Uplo;

#[test]
fn tp_sb04nd() {
    let a = mat![
        [17.0, 24.0, 1.0, 8.0, 15.0],
        [23.0, 5.0, 7.0, 14.0, 16.0],
        [0.0, 6.0, 13.0, 20.0, 22.0],
        [0.0, 0.0, 19.0, 21.0, 3.0],
        [0.0, 0.0, 0.0, 2.0, 9.0],
    ];
    let b = mat![[8.0, 1.0, 6.0], [0.0, 5.0, 7.0], [0.0, 9.0, 2.0]];
    let mut c = mat![
        [62.0, -12.0, 26.0],
        [59.0, -10.0, 31.0],
        [70.0, -6.0, 9.0],
        [35.0, 31.0, -7.0],
        [36.0, -15.0, 7.0],
    ];
    let expected = mat![
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, -1.0],
        [2.0, -2.0, 1.0],
    ];
    sb04nd(AbSchu::B, Uplo::Upper, Uplo::Upper, a.as_ref(), b.as_ref(), c.as_mut(), 0.0).unwrap();
    for i in 0..5 {
        for j in 0..3 {
            assert!((c[(i, j)] - expected[(i, j)]).abs() < 5e-5, "({i},{j})");
        }
    }
}
