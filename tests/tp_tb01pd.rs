//! TP-TB01PD: reference test from slicot/examples (TTB01PD.f, TB01PD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::mat;
use rlicot::a::ag08::Equil;
use rlicot::t::tb01::{tb01pd, Tb01pdJob};

#[test]
fn tp_tb01pd() {
    let mut a = mat![[1.0, 2.0, 0.0], [4.0, -1.0, 0.0], [0.0, 0.0, 1.0]];
    // B is n x max(m,p), C is max(m,p) x n, as the Fortran storage.
    let mut b = mat![[1.0, 0.0], [0.0, 0.0], [1.0, 0.0]];
    let mut c = mat![[0.0, 1.0, -1.0], [0.0, 0.0, 1.0]];
    let r = tb01pd(Tb01pdJob::Minimal, Equil::NoScale, 1, 2, a.as_mut(), b.as_mut(), c.as_mut(), 0.0).unwrap();
    assert_eq!(r.nr, 3);
    let ea = [[1.0000, -1.4142, 1.4142], [-2.8284, 0.0000, 1.0000], [2.8284, 1.0000, 0.0000]];
    let eb = [-1.0000, 0.7071, 0.7071];
    let ec = [[0.0000, 0.0000, -1.4142], [0.0000, 0.7071, 0.7071]];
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
}
