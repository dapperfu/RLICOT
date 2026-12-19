//! TP-TD04AD: reference test from slicot/examples (TTD04AD.f, TD04AD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::t::td03::RowCol;
use rlicot::t::td04::td04ad;

fn close(x: &Mat<f64>, e: &Mat<f64>) {
    assert_eq!((x.nrows(), x.ncols()), (e.nrows(), e.ncols()));
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((x[(i, j)] - e[(i, j)]).abs() < 1e-4, "({i},{j}): {} vs {}", x[(i, j)], e[(i, j)]);
        }
    }
}

#[test]
fn tp_td04ad() {
    let dc = mat![[1.0, 6.0, 11.0, 6.0], [1.0, 6.0, 11.0, 6.0]];
    let u = [[[1.0, 6.0, 12.0, 7.0], [0.0, 1.0, 4.0, 3.0]], [[0.0, 0.0, 1.0, 1.0], [1.0, 8.0, 20.0, 15.0]]];
    let uc: Vec<Mat<f64>> = (0..4).map(|k| Mat::from_fn(2, 2, |i, j| u[i][j][k])).collect();
    let r = td04ad(RowCol::Rows, 2, 2, &[3, 3], dc.as_ref(), &uc, 0.0).unwrap();
    assert_eq!(r.nr, 3);
    close(&r.a, &mat![[0.5, -0.8028, 0.9387], [4.4047, -2.3380, 2.5076], [-5.5541, 1.6872, -4.1620]]);
    close(&r.b, &mat![[-0.2, -1.25], [0.0, -0.6097], [0.0, 2.2217]]);
    close(&r.c, &mat![[0.0, -0.8679, 0.2119], [0.0, 0.0, 0.9002]]);
    close(&r.d, &mat![[1.0, 0.0], [0.0, 1.0]]);
    assert_eq!(&r.blocks[..2], &[2, 1]);
}
