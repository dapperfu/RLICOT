//! TP-MB03UD: reference test from slicot/examples (TMB03UD.f, MB03UD.dat/.res).
//! Singular vectors are compared up to the sign of each singular pair, which
//! the SVD leaves free.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::mat;
use rlicot::m::mb03::mb03ud;

#[test]
fn tp_mb03ud() {
    let mut a = mat![
        [-1.0, 37.0, -12.0, -12.0],
        [0.0, -10.0, 0.0, 4.0],
        [0.0, 0.0, 7.0, -6.0],
        [0.0, 0.0, 0.0, -9.0],
    ];
    let sv_res = [42.0909, 11.7764, 5.4420, 0.2336];
    let pt_res: faer::Mat<f64> = mat![
        [0.0230, -0.9084, 0.2759, 0.3132],
        [0.0075, -0.1272, 0.5312, -0.8376],
        [0.0092, 0.3978, 0.8009, 0.4476],
        [0.9997, 0.0182, -0.0177, -0.0050],
    ];
    let q_res: faer::Mat<f64> = mat![
        [-0.9671, -0.0882, -0.0501, -0.2335],
        [0.2456, -0.1765, -0.4020, -0.8643],
        [0.0012, 0.7425, 0.5367, -0.4008],
        [-0.0670, 0.6401, -0.7402, 0.1945],
    ];
    let (sv, q) = mb03ud(true, true, a.as_mut()).unwrap();
    let q = q.unwrap();
    for k in 0..4 {
        assert!((sv[k] - sv_res[k]).abs() < 5e-5, "sv {k}");
        // Common sign of pair k, fixed from the largest entry of Q's column.
        let i = (0..4).max_by(|&x, &y| q_res[(x, k)].abs().partial_cmp(&q_res[(y, k)].abs()).unwrap()).unwrap();
        let s = (q[(i, k)] * q_res[(i, k)]).signum();
        for i in 0..4 {
            assert!((s * q[(i, k)] - q_res[(i, k)]).abs() < 5e-5, "Q({i},{k})");
            assert!((s * a[(k, i)] - pt_res[(k, i)]).abs() < 5e-5, "P'({k},{i})");
        }
    }
}
