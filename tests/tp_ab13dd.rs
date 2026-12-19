//! TP-AB13DD: reference test from slicot/examples (TAB13DD.f, AB13DD.dat/.res).
//! Reference: Req: TP-AB13DD, plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::a::ab13::{ab13dd, Ab13ddJobd, Ab13ddJobe};
use rlicot::types::Dico;

#[test]
fn tp_ab13dd() {
    let a = mat![
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [-0.5, -0.0002, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, -0.00002, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, -2.0, -0.000002],
    ];
    let b = mat![[1.0], [0.0], [1.0], [0.0], [1.0], [0.0]];
    let c = mat![[1.0, 0.0, 1.0, 0.0, 1.0, 0.0]];
    let d = mat![[0.0]];
    let e = Mat::<f64>::zeros(0, 0);
    let r = ab13dd(Dico::Continuous, Ab13ddJobe::Identity, false, Ab13ddJobd::D, [0.0, 1.0], a.as_ref(),
                   e.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), 1e-9)
    .unwrap();
    assert_eq!(r.gpeak[1], 1.0);
    assert_eq!(r.fpeak[1], 1.0);
    assert!((r.gpeak[0] - 0.5000000001e6).abs() <= 0.5e-4, "{:?}", r);
    assert!((r.fpeak[0] - 0.1414213562e1).abs() <= 0.5e-9, "{:?}", r);
}
