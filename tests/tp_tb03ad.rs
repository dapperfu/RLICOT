//! TP-TB03AD: reference test from slicot/examples (TTB03AD.f, TB03AD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::mat;
use rlicot::a::ag08::Equil;
use rlicot::t::tb03::tb03ad;
use rlicot::t::tc01::Leri;

#[test]
fn tp_tb03ad() {
    let mut a = mat![[1.0, 2.0, 0.0], [4.0, -1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut b = mat![[1.0, 0.0], [0.0, 0.0], [1.0, 0.0]];
    let mut c = mat![[0.0, 1.0, -1.0], [0.0, 0.0, 1.0]];
    let mut d = mat![[0.0, 0.0], [1.0, 0.0]];
    let r = tb03ad(Leri::Right, Equil::NoScale, 1, 2, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), 0.0).unwrap();
    assert_eq!(r.nr, 3);
    assert_eq!(r.nblk, vec![1, 1, 1]);
    assert_eq!(r.index, vec![3]);
    let ea = [[1.0000, -1.4142, 0.0000], [-2.8284, -1.0000, 2.8284], [0.0000, 1.4142, 1.0000]];
    let eb = [-1.4142, 0.0, 0.0];
    let ec = [[0.7071, 1.0000, 0.7071], [-0.7071, 0.0000, -0.7071]];
    for i in 0..3 {
        for j in 0..3 {
            assert!((a[(i, j)] - ea[i][j]).abs() < 5e-5, "A({i},{j})");
        }
        assert!((b[(i, 0)] - eb[i]).abs() < 5e-5, "B({i})");
    }
    for i in 0..2 {
        for j in 0..3 {
            assert!((c[(i, j)] - ec[i][j]).abs() < 5e-5, "C({i},{j})");
        }
    }
    let ep = [0.1768, -0.1768, -1.5910, 1.5910];
    let eq = [[0.0000, -0.1768, 0.7071, 0.8839], [0.1768, 0.0000, -1.5910, 0.0000]];
    assert_eq!(r.pcoeff.len(), 4);
    for k in 0..4 {
        assert!((r.pcoeff[k][(0, 0)] - ep[k]).abs() < 5e-5, "P {k}");
        for i in 0..2 {
            assert!((r.qcoeff[k][(i, 0)] - eq[i][k]).abs() < 5e-5, "Q({i}) {k}");
        }
    }
}
