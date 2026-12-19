//! TP-MB03VD: reference test from slicot/examples (TMB03VD.f, MB03VD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::m::mb03::{mb03vd, mb03vy};

fn check(m: &Mat<f64>, e: &[[f64; 4]; 4], what: &str) {
    for i in 0..4 {
        for j in 0..4 {
            assert!((m[(i, j)] - e[i][j]).abs() < 5e-5, "{what}({i},{j}) = {}", m[(i, j)]);
        }
    }
}

#[test]
fn tp_mb03vd() {
    let a0 = mat![[1.5, -0.7, 3.5, -0.7], [1.0, 0.0, 2.0, 3.0], [1.5, -0.7, 2.5, -0.3], [1.0, 0.0, 2.0, 1.0]];
    let (mut a1, mut a2) = (a0.clone(), a0.clone());
    let tau = mb03vd(1, 4, &mut [a1.as_mut(), a2.as_mut()]).unwrap();
    let (mut q1, mut q2) = (a1.clone(), a2.clone());
    // As TMB03VD: clear the reflector entries before printing.
    let h1 = Mat::from_fn(4, 4, |i, j| if i > j + 1 { 0.0 } else { a1[(i, j)] });
    let h2 = Mat::from_fn(4, 4, |i, j| if i > j { 0.0 } else { a2[(i, j)] });
    check(&h1, &[[-2.3926, 2.7042, -0.9598, -1.2335], [4.1417, -1.7046, 1.3001, -1.3120], [0.0, -1.6247, -0.2534, 1.6453], [0.0, 0.0, -0.0169, -0.4451]], "H1");
    check(&h2, &[[-2.5495, 2.3402, 4.7021, 0.2329], [0.0, 1.9725, -0.2483, -2.3493], [0.0, 0.0, -0.6290, -0.5975], [0.0, 0.0, 0.0, -0.4426]], "H2");
    mb03vy(1, 4, &mut [q1.as_mut(), q2.as_mut()], tau.as_ref()).unwrap();
    check(&q1, &[[1.0, 0.0, 0.0, 0.0], [0.0, -0.7103, 0.5504, -0.4388], [0.0, -0.4735, -0.8349, -0.2807], [0.0, -0.5209, 0.0084, 0.8536]], "Q1");
    check(&q2, &[[-0.5883, 0.2947, 0.7528, -0.0145], [-0.3922, -0.8070, 0.0009, -0.4415], [-0.5883, 0.4292, -0.6329, -0.2630], [-0.3922, -0.2788, -0.1809, 0.8577]], "Q2");
    let r1 = q1.transpose() * &a0 * &q2 - &h1;
    let r2 = q2.transpose() * &a0 * &q1 - &h2;
    assert!(r1.norm_l2().hypot(r2.norm_l2()) < 1e-13);
}
