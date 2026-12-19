//! TP-MB05MD: reference test from slicot/examples (TMB05MD.f, MB05MD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::m::mb05::{mb05md, Mb05myBalance};

fn close(x: &Mat<f64>, e: &Mat<f64>, tol: f64) {
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((x[(i, j)] - e[(i, j)]).abs() < tol, "({i},{j}): {} vs {}", x[(i, j)], e[(i, j)]);
        }
    }
}

#[test]
fn tp_mb05md() {
    let mut a = mat![[0.5, 0.0, 2.3, -2.6], [0.0, 0.5, -1.4, -0.7], [2.3, -1.4, 0.5, 0.0], [-2.6, -0.7, 0.0, 0.5]];
    let mut v = Mat::<f64>::zeros(4, 4);
    let mut y = Mat::<f64>::zeros(4, 4);
    let o = mb05md(Mb05myBalance::None, 1.0, a.as_mut(), v.as_mut(), y.as_mut()).unwrap();
    close(
        &a,
        &mat![
            [26.8551, -3.2824, 18.7409, -19.4430],
            [-3.2824, 4.3474, -5.1848, 0.2700],
            [18.7409, -5.1848, 15.6012, -11.7228],
            [-19.4430, 0.2700, -11.7228, 15.6012]
        ],
        5e-4,
    );
    // The shared DLAHQR port (src/la/dgees.rs) orders the eigenvalues differently
    // from the LAPACK behind MB05MD.res, which permutes the columns of V and the
    // rows of Y (and may flip their signs). Each computed eigenpair is matched to
    // the printed one with the same eigenvalue.
    let ev = [-3.0, 4.0, -1.0, 2.0];
    let vres = mat![
        [-0.7000, 0.7000, 0.1000, -0.1000],
        [0.1000, -0.1000, 0.7000, -0.7000],
        [0.5000, 0.5000, 0.5000, 0.5000],
        [-0.5000, -0.5000, 0.5000, 0.5000]
    ];
    let yres = mat![
        [-0.0349, 0.0050, 0.0249, -0.0249],
        [38.2187, -5.4598, 27.2991, -27.2991],
        [0.0368, 0.2575, 0.1839, 0.1839],
        [-0.7389, -5.1723, 3.6945, 3.6945]
    ];
    let mut seen = [false; 4];
    for i in 0..4 {
        assert!(o.vali[i].abs() < 5e-2, "eigenvalue {i} is not real");
        let j = (0..4).find(|&j| (o.valr[i] - ev[j]).abs() < 5e-2).expect("eigenvalue not in MB05MD.res");
        assert!(!seen[j]);
        seen[j] = true;
        let s = if v[(0, i)] * vres[(0, j)] < 0.0 { -1.0 } else { 1.0 };
        for r in 0..4 {
            assert!((v[(r, i)] - s * vres[(r, j)]).abs() < 5e-4, "V({r},{i})");
            assert!((y[(i, r)] - s * yres[(j, r)]).abs() < 5e-4, "Y({i},{r})");
        }
    }
}
