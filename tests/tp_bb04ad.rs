//! TP-BB04AD: reference test from slicot/examples (TBB04AD.f, BB04AD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::b::bb03::BenchDef;
use rlicot::b::bb04::bb04ad;

fn close(got: &Mat<f64>, want: &Mat<f64>) {
    assert_eq!((got.nrows(), got.ncols()), (want.nrows(), want.ncols()));
    for i in 0..want.nrows() {
        for j in 0..want.ncols() {
            assert!((got[(i, j)] - want[(i, j)]).abs() <= 6e-5, "({i},{j}): {} vs {}", got[(i, j)], want[(i, j)]);
        }
    }
}

/// Purpose: Check BB04AD against the SLICOT example results (DEF = 'N', NR = 4 1, DPAR = 1.5 1.5, IPAR = 5).
/// Reference: Req: TP-BB04AD, plans/20261218_173616_complete-slicot-port.md
#[test]
fn tp_bb04ad() {
    let p = bb04ad(BenchDef::NonDefault, [4, 1], &mut [1.5, 1.5], &mut [5]).unwrap();
    assert_eq!(p.note, "DTLEX: Example 4.1");
    assert_eq!((p.n, p.m), (5, 1));
    assert_eq!(p.vec, [true, true, false, true, true, true, true, false]);
    close(&p.a, &mat![
        [0.4562, 0.0308, 0.1990, 0.0861, 0.0217],
        [0.0637, 0.5142, -0.1828, 0.0096, -0.1148],
        [0.3139, 0.1287, 0.3484, 0.1653, -0.1975],
        [0.1500, 0.0053, -0.1838, 0.2501, -0.0687],
        [0.0568, -0.1006, -0.3735, -0.0202, 0.2285],
    ]);
    close(&p.b, &mat![[0.3086, 0.0247, -0.4691, 0.1728, -0.3704]]);
    let y = mat![
        [-0.0953, -0.0076, 0.1448, -0.0533, 0.1143],
        [-0.0076, -0.0006, 0.0116, -0.0043, 0.0091],
        [0.1448, 0.0116, -0.2201, 0.0811, -0.1738],
        [-0.0533, -0.0043, 0.0811, -0.0299, 0.0640],
        [0.1143, 0.0091, -0.1738, 0.0640, -0.1372],
    ];
    close(&p.y, &y);
    close(&p.x, &Mat::from_fn(5, 5, |i, j| -y[(i, j)]));
}
