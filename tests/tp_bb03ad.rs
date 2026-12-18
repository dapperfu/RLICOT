//! TP-BB03AD: reference test from slicot/examples (TBB03AD.f, BB03AD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::b::bb03::{bb03ad, BenchDef};

fn close(got: &Mat<f64>, want: &Mat<f64>) {
    assert_eq!((got.nrows(), got.ncols()), (want.nrows(), want.ncols()));
    for i in 0..want.nrows() {
        for j in 0..want.ncols() {
            assert!((got[(i, j)] - want[(i, j)]).abs() <= 6e-5, "({i},{j}): {} vs {}", got[(i, j)], want[(i, j)]);
        }
    }
}

/// Purpose: Check BB03AD against the SLICOT example results (DEF = 'N', NR = 4 1, DPAR = 1.5 1.5, IPAR = 5).
/// Reference: Req: TP-BB03AD, plans/20261218_173616_complete-slicot-port.md
#[test]
fn tp_bb03ad() {
    let p = bb03ad(BenchDef::NonDefault, [4, 1], &mut [1.5, 1.5], &mut [5]).unwrap();
    assert_eq!(p.note, "CTLEX: Example 4.1");
    assert_eq!((p.n, p.m), (5, 1));
    assert_eq!(p.vec, [true, true, false, true, true, true, true, false]);
    close(&p.a, &mat![
        [-3.6360, -0.6921, -1.1933, -0.8137, 0.3507],
        [0.1406, -2.9375, 0.9063, 0.1562, 0.3438],
        [-2.5735, -1.4421, -2.8183, -1.1887, 1.2257],
        [-0.3779, 0.0810, 0.5544, -1.5891, 0.0660],
        [0.8961, 1.1586, 1.6279, 0.5631, -2.2066],
    ]);
    close(&p.b, &mat![[-3.6914, -3.9753, -0.0247, -1.9012, 1.1111]]);
    close(&p.y, &mat![
        [-13.6261, -14.6743, -0.0911, -7.0181, 4.1015],
        [-14.6743, -15.8031, -0.0982, -7.5580, 4.4170],
        [-0.0911, -0.0982, -0.0006, -0.0469, 0.0274],
        [-7.0181, -7.5580, -0.0469, -3.6147, 2.1125],
        [4.1015, 4.4170, 0.0274, 2.1125, -1.2346],
    ]);
    close(&p.x, &mat![
        [1.7737, 1.9307, -0.0703, 1.0497, -0.4681],
        [1.9307, 2.1036, -0.0752, 1.1489, -0.5069],
        [-0.0703, -0.0752, 0.0076, -0.0428, 0.0178],
        [1.0497, 1.1489, -0.0428, 0.6509, -0.2651],
        [-0.4681, -0.5069, 0.0178, -0.2651, 0.1284],
    ]);
}
