//! TP-AB01ND: reference test from slicot/examples (TAB01ND.f, AB01ND.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::a::ab01::{ab01nd, Ab01mdJobz};

fn close(x: &Mat<f64>, e: &Mat<f64>) {
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((x[(i, j)] - e[(i, j)]).abs() < 5e-5, "({i},{j})");
        }
    }
}

/// Purpose: Check AB01ND against the SLICOT example results.
/// Reference: Req: TP-AB01ND, plans/20261218_173616_complete-slicot-port.md
#[test]
fn tp_ab01nd() {
    let mut a = mat![[-1.0, 0.0, 0.0], [-2.0, -2.0, -2.0], [-1.0, 0.0, -3.0]];
    let mut b = mat![[1.0, 0.0], [0.0, 2.0], [0.0, 1.0]];
    let r = ab01nd(Ab01mdJobz::Identity, a.as_mut(), b.as_mut(), 0.0).unwrap();
    assert_eq!(r.ncont, 2);
    assert_eq!(r.indcon, 1);
    assert_eq!(r.nblk, vec![2]);
    close(&a.as_ref().submatrix(0, 0, 2, 2).to_owned(), &mat![[-3.0, 2.2361], [0.0, -1.0]]);
    close(&b.as_ref().submatrix(0, 0, 2, 2).to_owned(), &mat![[0.0, -2.2361], [1.0, 0.0]]);
    close(&r.z, &mat![[0.0, 1.0, 0.0], [-0.8944, 0.0, -0.4472], [-0.4472, 0.0, 0.8944]]);
}
