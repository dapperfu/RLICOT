//! TP-TB04BD: reference test from slicot/examples (TTB04BD.f, TB04BD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::mat;
use rlicot::a::ag08::Equil;
use rlicot::t::tb04::{tb04bd, PolyOrder};

#[test]
fn tp_tb04bd() {
    let mut a = mat![[-1.0, 0.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, -3.0]];
    let mut b = mat![[0.0, 1.0], [1.0, 1.0], [-1.0, 0.0]];
    let mut c = mat![[0.0, 1.0, 1.0], [1.0, 1.0, 1.0]];
    let d = mat![[1.0, 0.0], [0.0, 1.0]];
    let md = 4;
    let r = tb04bd(PolyOrder::Increasing, Equil::NoScale, md, a.as_mut(), b.as_mut(), c.as_mut(), Some(d.as_ref()), 0.0).unwrap();
    // (i, j, numerator, denominator), increasing powers.
    let expect: [(usize, usize, &[f64], &[f64]); 4] = [
        (0, 0, &[7.0, 5.0, 1.0], &[6.0, 5.0, 1.0]),
        (1, 0, &[1.0], &[6.0, 5.0, 1.0]),
        (0, 1, &[1.0], &[2.0, 1.0]),
        (1, 1, &[5.0, 5.0, 1.0], &[2.0, 3.0, 1.0]),
    ];
    for (i, j, num, den) in expect {
        let e = j * 2 + i;
        assert_eq!(r.ign[e] + 1, num.len(), "deg num ({i},{j})");
        assert_eq!(r.igd[e] + 1, den.len(), "deg den ({i},{j})");
        for (k, v) in num.iter().enumerate() {
            assert!((r.gn[e * md + k] - v).abs() < 5e-3, "num ({i},{j}) {k}");
        }
        for (k, v) in den.iter().enumerate() {
            assert!((r.gd[e * md + k] - v).abs() < 5e-3, "den ({i},{j}) {k}");
        }
    }
}
