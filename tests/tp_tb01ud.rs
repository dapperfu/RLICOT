//! TP-TB01UD: reference test from slicot/examples (TTB01UD.f, TB01UD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::mat;
use rlicot::t::tb01::{tb01ud, JobZ};

#[test]
fn tp_tb01ud() {
    let mut a = mat![[-1.0, 0.0, 0.0], [-2.0, -2.0, -2.0], [-1.0, 0.0, -3.0]];
    let mut b = mat![[1.0, 0.0], [0.0, 2.0], [0.0, 1.0]];
    let mut c = mat![[0.0, 2.0, 1.0], [1.0, 0.0, 0.0]];
    let r = tb01ud(JobZ::Identity, a.as_mut(), b.as_mut(), c.as_mut(), 0.0).unwrap();
    assert_eq!(r.ncont, 2);
    assert_eq!(r.indcon, 1);
    assert_eq!(r.nblk, vec![2]);
    let close = |x: f64, y: f64| (x - y).abs() < 5e-5;
    let ea = mat![[-3.0, 2.2361], [0.0, -1.0]];
    let eb = mat![[0.0, -2.2361], [1.0, 0.0]];
    let ec = mat![[-2.2361, 0.0], [0.0, 1.0]];
    for i in 0..2 {
        for j in 0..2 {
            assert!(close(a[(i, j)], ea[(i, j)]), "A({i},{j}) = {}", a[(i, j)]);
            assert!(close(b[(i, j)], eb[(i, j)]), "B({i},{j}) = {}", b[(i, j)]);
            assert!(close(c[(i, j)], ec[(i, j)]), "C({i},{j}) = {}", c[(i, j)]);
        }
    }
    let ez = mat![[0.0, 1.0, 0.0], [-0.8944, 0.0, -0.4472], [-0.4472, 0.0, 0.8944]];
    for i in 0..3 {
        for j in 0..3 {
            assert!(close(r.z[(i, j)], ez[(i, j)]), "Z({i},{j}) = {}", r.z[(i, j)]);
        }
    }
}
