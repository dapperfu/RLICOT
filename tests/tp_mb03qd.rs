//! TP-MB03QD: reference test from slicot/examples (TMB03QD.f, MB03QD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::a::ab09::Stdom;
use rlicot::la::dgees::dgees;
use rlicot::m::mb03::{mb03qd, JobU};
use rlicot::types::Dico;

#[test]
fn tp_mb03qd() {
    let mut a = mat![
        [-1.0, 37.0, -12.0, -12.0],
        [-1.0, -10.0, 0.0, 4.0],
        [2.0, -4.0, 7.0, -6.0],
        [2.0, 2.0, 7.0, -9.0],
    ];
    let mut u = Mat::<f64>::zeros(4, 4);
    let (mut wr, mut wi) = ([0.0; 4], [0.0; 4]);
    dgees(a.as_mut(), u.as_mut(), &mut wr, &mut wi).unwrap();
    let nd = mb03qd(Dico::Continuous, Stdom::Stable, JobU::Update, 0, 3, 0.0, a.as_mut(), u.as_mut()).unwrap();
    assert_eq!(nd, 4);
    let ea = [
        [-3.1300, -26.5066, 27.2262, -16.2009],
        [0.9070, -3.1300, 13.6254, 8.9206],
        [0.0000, 0.0000, -3.3700, 0.3419],
        [0.0000, 0.0000, -1.7879, -3.3700],
    ];
    let eu = [
        [0.9611, 0.1784, 0.2064, -0.0440],
        [-0.1468, -0.2704, 0.8116, -0.4965],
        [-0.2224, 0.7675, 0.4555, 0.3924],
        [-0.0733, 0.5531, -0.3018, -0.7730],
    ];
    for i in 0..4 {
        for j in 0..4 {
            assert!((a[(i, j)] - ea[i][j]).abs() < 5e-5, "A({i},{j}) = {}", a[(i, j)]);
            assert!((u[(i, j)] - eu[i][j]).abs() < 5e-5, "U({i},{j}) = {}", u[(i, j)]);
        }
    }
}
