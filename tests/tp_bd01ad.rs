//! TP-BD01AD: reference test from slicot/examples (TBD01AD.f, BD01AD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use rlicot::b::bd01::{bd01ad, Def};

#[test]
fn tp_bd01ad() {
    // BD01AD.dat: DEF = 'D', NR = 1 1.
    let x = bd01ad(Def::Default, [1, 1], &mut [0.0; 7], &mut [0]).unwrap();
    assert_eq!(x.note, "Laub 1979, Ex.1");
    assert_eq!((x.a.nrows(), x.b.ncols(), x.c.nrows()), (2, 1, 2));
    assert!(!x.vec[3] && !x.vec[7]);
    let a = [[0.0, 1.0], [0.0, 0.0]];
    let b = [0.0, 1.0];
    let c = [[1.0, 0.0], [0.0, 1.0]];
    for i in 0..2 {
        assert!((x.b[(i, 0)] - b[i]).abs() < 5e-5);
        assert_eq!(x.d[(i, 0)], 0.0);
        for j in 0..2 {
            assert!((x.a[(i, j)] - a[i][j]).abs() < 5e-5);
            assert!((x.c[(i, j)] - c[i][j]).abs() < 5e-5);
            assert!((x.e[(i, j)] - c[i][j]).abs() < 5e-5);
        }
    }
}
