//! TP-AB05RD: reference test from slicot/examples (TAB05RD.f, AB05RD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::a::ab05::ab05rd;

fn close(x: &Mat<f64>, e: &Mat<f64>) {
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((x[(i, j)] - e[(i, j)]).abs() < 5e-5, "({i},{j})");
        }
    }
}

/// Purpose: Check AB05RD against the SLICOT example results.
/// Reference: Req: TP-AB05RD, plans/20261218_173616_complete-slicot-port.md
#[test]
fn tp_ab05rd() {
    let mut a = mat![[1.0, 0.0, -1.0], [0.0, -1.0, 1.0], [1.0, 1.0, 2.0]];
    let mut b = mat![[1.0, 2.0], [1.0, 0.0], [0.0, 1.0]];
    let k = mat![[2.0, 1.0, 0.0], [1.0, 0.0, 1.0]];
    let mut c = mat![[3.0, -2.0, 1.0], [0.0, 1.0, 0.0]];
    let mut d = mat![[1.0, 0.0], [0.0, 1.0]];
    let f = mat![[1.0, 2.0], [3.0, 4.0]];
    let g = mat![[1.0, 1.0], [0.0, 1.0]];
    let h = mat![[4.0, 3.0], [2.0, 1.0]];
    let r = ab05rd(
        1.0,
        1.0,
        a.as_mut(),
        b.as_mut(),
        c.as_mut(),
        Some(d.as_mut()),
        Some(f.as_ref()),
        k.as_ref(),
        g.as_ref(),
        h.as_ref(),
    )
    .unwrap();
    assert!((r.rcond - 0.2).abs() < 5e-5);
    close(&a, &mat![[-4.8333, 0.1667, -2.8333], [-0.8333, 0.1667, 0.1667], [-1.5, 0.5, 1.5]]);
    close(&r.bc, &mat![[-0.5, -0.8333], [0.5, 0.1667], [-0.5, -0.5]]);
    close(&r.cc, &mat![[1.1667, -1.8333, -0.8333], [1.8333, -1.1667, -0.1667]]);
    close(r.dc.as_ref().unwrap(), &mat![[0.5, -0.8333], [0.5, -0.1667]]);
}
