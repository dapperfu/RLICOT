//! TP-TB01ND: reference test from slicot/examples (TTB01ND.f, TB01ND.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{Mat, mat};
use rlicot::t::tb01::{JobU, tb01nd};
use rlicot::types::Uplo;

#[test]
fn tp_tb01nd() {
    // The example reads A column by column and C row by row.
    let acols = [
        [15.0, 21.0, -3.0, 3.0, 9.0],
        [20.0, 1.0, 2.0, 8.0, 9.0],
        [4.0, 1.0, 7.0, 13.0, 14.0],
        [5.0, 6.0, 12.0, 13.0, -6.0],
        [5.0, 11.0, 17.0, -7.0, -1.0],
    ];
    let mut a = Mat::from_fn(5, 5, |i, j| acols[j][i]);
    let mut c = mat![
        [7.0, -1.0, 3.0, -6.0, -3.0],
        [4.0, 5.0, 6.0, -2.0, -3.0],
        [9.0, 8.0, 5.0, 2.0, 1.0],
    ];
    let mut u = Mat::<f64>::zeros(0, 0);
    tb01nd(JobU::None, Uplo::Upper, a.as_mut(), c.as_mut(), u.as_mut()).unwrap();
    let ea = mat![
        [7.1637, -0.9691, -16.5046, 0.2869, 0.9205],
        [-2.3285, 11.5431, -8.7471, 3.4122, -3.7118],
        [-10.5440, -7.6032, -0.3215, 3.6571, -0.4335],
        [-3.6845, 5.6449, 0.5906, -15.6996, 17.4267],
        [0.0000, -6.4260, 1.5591, 14.4317, 32.3143],
    ];
    let ec = mat![
        [0.0000, 0.0000, 7.6585, 5.2973, -4.1576],
        [0.0000, 0.0000, 0.0000, 5.8305, -7.4837],
        [0.0000, 0.0000, 0.0000, 0.0000, -13.2288],
    ];
    for j in 0..5 {
        for i in 0..5 {
            assert!((a[(i, j)] - ea[(i, j)]).abs() < 5e-5, "A({i},{j}) = {}", a[(i, j)]);
        }
        for i in 0..3 {
            assert!((c[(i, j)] - ec[(i, j)]).abs() < 5e-5, "C({i},{j}) = {}", c[(i, j)]);
        }
    }
}
