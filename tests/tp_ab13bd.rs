//! TP-AB13BD: reference test from slicot/examples (TAB13BD.f, AB13BD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::mat;
use rlicot::a::ab13::{ab13bd, Ab13bdJobn};
use rlicot::types::Dico;

#[test]
fn tp_ab13bd() {
    let mut a = mat![
        [-0.04165, 0.0, 4.92, 0.492, 0.0, 0.0, 0.0],
        [-5.21, -12.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 3.33, -3.33, 0.0, 0.0, 0.0, 0.0],
        [0.545, 0.0, 0.0, 0.0, 0.0545, 0.0, 0.0],
        [0.0, 0.0, 0.0, -0.492, 0.004165, 0.0, 4.92],
        [0.0, 0.0, 0.0, 0.0, 0.521, -12.5, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 3.33, -3.33],
    ];
    let mut b = mat![[0.0, 0.0], [12.5, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 12.5], [0.0, 0.0]];
    let mut c = mat![
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    ];
    let mut d = faer::Mat::<f64>::zeros(3, 2);
    let r = ab13bd(Dico::Continuous, Ab13bdJobn::L2, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), 1e-10).unwrap();
    assert!((r.norm - 7.93948).abs() < 5e-5, "{}", r.norm);
}
