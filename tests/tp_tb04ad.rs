//! TP-TB04AD: reference test from slicot/examples (TTB04AD.f, TB04AD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::t::tb04::{tb04ad, Tb04adRowcol};

fn close(x: &Mat<f64>, e: &Mat<f64>, what: &str) {
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((x[(i, j)] - e[(i, j)]).abs() < 5e-5, "{what} ({i},{j}) {}", x[(i, j)]);
        }
    }
}

#[test]
fn tp_tb04ad() {
    let mut a = mat![[-1.0, 0.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, -3.0]];
    // B is read column by column in the example.
    let mut b = mat![[0.0, 1.0], [1.0, 1.0], [-1.0, 0.0]];
    let mut c = mat![[0.0, 1.0, 1.0], [1.0, 1.0, 1.0]];
    let mut d = mat![[1.0, 0.0], [0.0, 1.0]];
    let r = tb04ad(Tb04adRowcol::Rows, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), 0.0, 0.0).unwrap();
    assert_eq!(r.nr, 3);
    close(&a, &mat![[-2.5, -0.2887, -0.4082], [-0.2887, -1.5, -0.7071], [-0.4082, -0.7071, -2.0]], "A");
    close(&b, &mat![[-1.4142, -0.7071], [0.0, 1.2247], [0.0, 0.0]], "B");
    close(&c, &mat![[0.0, 0.8165, 1.1547], [0.0, 1.6330, 0.5774]], "C");
    let blocks: Vec<usize> = r.nblk.iter().copied().filter(|&x| x != 0).collect();
    assert_eq!(blocks, vec![2, 1]);
    assert_eq!(r.index, vec![2, 3]);
    // Printed to 2 decimals: numerators per (i, j), denominators per row.
    let num = [[[1.0, 5.0, 7.0, 0.0], [0.0, 1.0, 3.0, 0.0]], [[0.0, 0.0, 1.0, 1.0], [1.0, 8.0, 20.0, 15.0]]];
    let den = [[1.0, 5.0, 6.0, 0.0], [1.0, 6.0, 11.0, 6.0]];
    for i in 0..2 {
        for k in 0..4 {
            assert!((r.dcoeff[(i, k)] - den[i][k]).abs() < 5e-3, "den ({i}) {k}");
            for j in 0..2 {
                assert!((r.ucoeff[k][(i, j)] - num[i][j][k]).abs() < 5e-3, "num ({i},{j}) {k}");
            }
        }
    }
}
