//! TP-AB09GD: reference test from slicot/examples (TAB09GD.f, AB09GD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::a::ab09::{ab09gd, Ab09axJob, Ab09fdFact, Ab09fdJobcf, OrdSel};
use rlicot::types::Dico;

/// Entries are compared in absolute value: each reduced state comes from an SVD vector,
/// which is fixed only up to sign, so a state may be flipped relative to the Fortran.
fn close(x: Mat<f64>, e: &Mat<f64>) {
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((x[(i, j)].abs() - e[(i, j)].abs()).abs() < 1e-4, "({i},{j}): {} vs {}", x[(i, j)], e[(i, j)]);
        }
    }
}

#[test]
fn tp_ab09gd() {
    let mut a = mat![
        [-0.04165, 0.0, 4.92, 0.492, 0.0, 0.0, 0.0],
        [-5.21, -12.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 3.33, -3.33, 0.0, 0.0, 0.0, 0.0],
        [0.545, 0.0, 0.0, 0.0, 0.0545, 0.0, 0.0],
        [0.0, 0.0, 0.0, -0.492, 0.004165, 0.0, 4.92],
        [0.0, 0.0, 0.0, 0.0, 0.521, -12.5, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 3.33, -3.33]
    ];
    let mut b = mat![[0.0, 0.0], [12.5, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 12.5], [0.0, 0.0]];
    let mut c = mat![
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    ];
    let mut d = Mat::<f64>::zeros(3, 2);
    let r = ab09gd(
        Dico::Continuous, Ab09fdJobcf::Left, Ab09fdFact::Inner, Ab09axJob::Balanced, true, OrdSel::Auto, 0, -0.1,
        a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), 0.1, 1e-10, 1e-10,
    )
    .unwrap();
    assert_eq!(r.nr, 5);
    let hsv = [13.6047, 9.4106, 1.7684, 0.7456, 0.6891, 0.0241, 0.0230];
    assert_eq!(r.nq, 7);
    for (x, e) in r.hsv.iter().zip(hsv) {
        assert!((x - e).abs() < 1e-4);
    }
    close(a.as_ref().submatrix(0, 0, 5, 5).to_owned(), &mat![
        [0.0521, -0.1491, 0.0032, -0.0242, 0.0181],
        [0.2341, 0.2615, 0.0009, -0.0171, -0.0362],
        [0.1170, 0.0076, -0.5471, 2.0904, -0.8098],
        [0.1675, -0.2122, -2.2113, -2.4097, -0.4139],
        [0.0390, -0.5061, 0.8787, -0.3166, -3.2955]
    ]);
    close(b.as_ref().subrows(0, 5).to_owned(), &mat![[1.0449, 0.5863], [-0.0490, -1.9210], [-1.3930, 0.0540], [-1.7206, -0.8039], [0.6358, -2.0542]]);
    close(c.as_ref().subcols(0, 5).to_owned(), &mat![
        [0.4331, 0.1125, -1.2534, 1.6965, -0.6773],
        [1.1171, 0.3963, 0.6102, 0.1213, -0.0841],
        [0.0736, -1.8815, 0.0134, 0.8457, 2.0413]
    ]);
    close(d, &mat![[0.0480, 0.0003], [-0.0017, 0.0001], [0.0005, 0.0460]]);
}
