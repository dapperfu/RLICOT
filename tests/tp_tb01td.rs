//! TP-TB01TD: reference test from slicot/examples (TTB01TD.f, TB01TD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::mat;
use rlicot::t::tb01::tb01td;

#[test]
fn tp_tb01td() {
    let mut a = mat![
        [0.0, 0.0, 1.0, 4.0, 5.0],
        [50.0, 10.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 90.0, 10.0, 0.0],
        [0.0, 1.0, 1.0, 1.0, 1.0],
        [100.0, 0.0, 0.0, 0.0, 70.0],
    ];
    let mut b = mat![[0.0, 0.0], [2.0, 20.0], [0.0, 100.0], [1.0, 1.0], [2.0, 0.0]];
    let mut c = mat![[1.0, 0.0, 0.0, 1.0, 0.0], [1.0, 1.0, 0.0, 2.0, 1.0]];
    let mut d = mat![[1.0, 1.0], [1.0, 1.0]];
    let r = tb01td(a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut()).unwrap();
    assert_eq!((r.low + 1, r.igh), (1, 5));
    let ea = mat![
        [0.0, 0.0, 1.0, 4.0, 40.0],
        [6.25, 10.0, 0.125, 0.0, 0.0],
        [0.0, 0.0, 90.0, 10.0, 0.0],
        [0.0, 8.0, 1.0, 1.0, 8.0],
        [12.5, 0.0, 0.0, 0.0, 70.0],
    ];
    let eb = mat![[0.0, 0.0], [16.0, 2.5], [0.0, 100.0], [64.0, 1.0], [16.0, 0.0]];
    let ec = mat![[32.0, 0.0, 0.0, 32.0, 0.0], [4.0, 32.0, 0.0, 8.0, 32.0]];
    let ed = mat![[2048.0, 32.0], [256.0, 4.0]];
    let close = |x: f64, y: f64| (x - y).abs() < 5e-5;
    for i in 0..5 {
        for j in 0..5 {
            assert!(close(a[(i, j)], ea[(i, j)]), "A({i},{j}) = {}", a[(i, j)]);
        }
        for j in 0..2 {
            assert!(close(b[(i, j)], eb[(i, j)]), "B({i},{j}) = {}", b[(i, j)]);
        }
    }
    for i in 0..2 {
        for j in 0..5 {
            assert!(close(c[(i, j)], ec[(i, j)]), "C({i},{j}) = {}", c[(i, j)]);
        }
        for j in 0..2 {
            assert!(close(d[(i, j)], ed[(i, j)]), "D({i},{j}) = {}", d[(i, j)]);
        }
    }
}
