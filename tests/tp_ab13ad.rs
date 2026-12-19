//! TP-AB13AD: reference test from slicot/examples (TAB13AD.f, AB13AD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::a::ab13::ab13ad;
use rlicot::types::Dico;

fn sys() -> (Mat<f64>, Mat<f64>, Mat<f64>) {
    let a = mat![
        [-0.04165, 0.0, 4.92, -4.92, 0.0, 0.0, 0.0],
        [-5.21, -12.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 3.33, -3.33, 0.0, 0.0, 0.0, 0.0],
        [0.545, 0.0, 0.0, 0.0, -0.545, 0.0, 0.0],
        [0.0, 0.0, 0.0, 4.92, -0.04165, 0.0, 4.92],
        [0.0, 0.0, 0.0, 0.0, -5.21, -12.5, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 3.33, -3.33],
    ];
    let mut b = Mat::<f64>::zeros(7, 2);
    b[(1, 0)] = 12.5;
    b[(5, 1)] = 12.5;
    let mut c = Mat::<f64>::zeros(3, 7);
    c[(0, 0)] = 1.0;
    c[(1, 3)] = 1.0;
    c[(2, 4)] = 1.0;
    (a, b, c)
}

#[test]
fn tp_ab13ad() {
    let (mut a, mut b, mut c) = sys();
    let r = ab13ad(Dico::Continuous, false, 0.0, a.as_mut(), b.as_mut(), c.as_mut()).unwrap();
    assert!((r.norm - 2.51388).abs() < 5e-5);
    let hsv = [2.5139, 2.0846, 1.9178, 0.7666, 0.5473, 0.0253, 0.0246];
    assert_eq!(r.hsv.len(), 7);
    for (x, e) in r.hsv.iter().zip(hsv) {
        assert!((x - e).abs() < 5e-4);
    }
}
