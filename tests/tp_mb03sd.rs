//! TP-MB03SD: reference test from slicot/examples (TMB03SD.f, MB03SD.dat/.res).
//! The example prints the N returned eigenvalues followed by their negatives.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::m::mb03::{mb03sd, Jobscl};

#[test]
fn tp_mb03sd() {
    let a = mat![[2.0, 0.0, 0.0], [0.0, 1.0, 2.0], [0.0, -1.0, 3.0]];
    let mut qg = Mat::<f64>::zeros(3, 4);
    // G' upper triangle, read row-wise into QG(J, I+1).
    let g = [[1.0, 0.0, 0.0], [0.0, 2.0, 3.0], [0.0, 0.0, 4.0]];
    for i in 0..3 {
        for j in i..3 {
            qg[(i, j + 1)] = g[i][j];
        }
    }
    // Q' lower triangle, read column-wise: (-2, 0, 0), (0, 0), (0).
    qg[(0, 0)] = -2.0;
    let (wr, wi) = mb03sd(Jobscl::Scale, a.as_ref(), qg.as_ref()).unwrap();
    let res = [(2.0, 1.0), (2.0, -1.0), (1.4142, 0.0)];
    for k in 0..3 {
        assert!((wr[k] - res[k].0).abs() < 5e-5, "wr {k}");
        assert!((wi[k] - res[k].1).abs() < 5e-5, "wi {k}");
    }
}
