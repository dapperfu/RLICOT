//! TP-TB01ZD: reference test from slicot/examples (TTB01ZD.f, TB01ZD.dat/.res).
//! Reference: Req: TP-TB01ZD, plans/20261218_173616_complete-slicot-port.md

use faer::{col, mat};
use rlicot::t::tb01::{tb01zd, JobZ};

#[test]
fn tp_tb01zd() {
    let mut a = mat![[1.0, 2.0, 0.0], [4.0, -1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut b = col![1.0, 0.0, 1.0];
    let mut c = mat![[0.0, 2.0, 1.0], [1.0, 0.0, 0.0]];
    let r = tb01zd(JobZ::Identity, a.as_mut(), b.as_mut(), c.as_mut(), 0.0).unwrap();
    assert_eq!(r.ncont, 3);
    let ea = mat![[1.0000, 1.4142, 0.0000], [2.8284, -1.0000, 2.8284], [0.0000, 1.4142, 1.0000]];
    let eb = [-1.4142, 0.0, 0.0];
    let ec = mat![[-0.7071, -2.0000, 0.7071], [-0.7071, 0.0000, -0.7071]];
    let ez = mat![[-0.7071, 0.0000, -0.7071], [0.0000, -1.0000, 0.0000], [-0.7071, 0.0000, 0.7071]];
    let tol = 5e-5;
    for i in 0..3 {
        for j in 0..3 {
            assert!((a[(i, j)] - ea[(i, j)]).abs() < tol, "A({i},{j})");
            assert!((r.z[(i, j)] - ez[(i, j)]).abs() < tol, "Z({i},{j})");
        }
        assert!((b[i] - eb[i]).abs() < tol, "B({i})");
        for p in 0..2 {
            assert!((c[(p, i)] - ec[(p, i)]).abs() < tol, "C({p},{i})");
        }
    }
}
