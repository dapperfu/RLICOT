//! TP-AB09AD: reference test from slicot/examples (TAB09AD.f, AB09AD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::a::ab09::{ab09ad, Ab09axJob, OrdSel};
use rlicot::a::ag08::Equil;
use rlicot::types::Dico;

fn close(x: Mat<f64>, e: &Mat<f64>) {
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((x[(i, j)] - e[(i, j)]).abs() < 1e-4, "({i},{j}) {} vs {}", x[(i, j)], e[(i, j)]);
        }
    }
}

#[test]
fn tp_ab09ad() {
    let mut a = mat![
        [-0.04165, 0.0, 4.92, -4.92, 0.0, 0.0, 0.0],
        [-5.21, -12.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 3.33, -3.33, 0.0, 0.0, 0.0, 0.0],
        [0.545, 0.0, 0.0, 0.0, -0.545, 0.0, 0.0],
        [0.0, 0.0, 0.0, 4.92, -0.04165, 0.0, 4.92],
        [0.0, 0.0, 0.0, 0.0, -5.21, -12.5, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 3.33, -3.33],
    ];
    let mut b = mat![[0.0, 0.0], [12.5, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 12.5], [0.0, 0.0]];
    let mut c = mat![
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    ];
    let r = ab09ad(Dico::Continuous, Ab09axJob::BalancingFree, Equil::NoScale, OrdSel::Auto, 0, a.as_mut(), b.as_mut(), c.as_mut(), 0.1)
        .unwrap();
    assert_eq!((r.nr, r.iwarn), (5, 0));
    let hsv = [2.5139, 2.0846, 1.9178, 0.7666, 0.5473, 0.0253, 0.0246];
    for i in 0..7 {
        assert!((r.hsv[i] - hsv[i]).abs() < 1e-4, "hsv {i}");
    }
    // Each reduced state is fixed only up to sign (SVD/QR vectors): align state k with the
    // printed Cr column (or Br row when that column is ~0) before comparing.
    let (ec, eb) = (
        mat![[-0.6704, 0.1828, -0.6582, 0.2222, -0.0104], [0.1089, 0.4867, 0.0, 0.0, 0.8651], [0.6704, -0.1828, -0.6582, 0.2222, 0.0104]],
        mat![[-0.3857, 0.3857], [-3.1753, 3.1753], [-0.7447, -0.7447], [-3.6872, -3.6872], [1.8197, -1.8197]],
    );
    let mut s = [1.0; 5];
    for k in 0..5 {
        let dot: f64 = (0..3).map(|i| c[(i, k)] * ec[(i, k)]).sum::<f64>() + (0..2).map(|j| b[(k, j)] * eb[(k, j)]).sum::<f64>();
        s[k] = dot.signum();
    }
    for k in 0..5 {
        for j in 0..5 {
            a[(k, j)] *= s[k] * s[j];
        }
        for j in 0..2 {
            b[(k, j)] *= s[k];
        }
        for i in 0..3 {
            c[(i, k)] *= s[k];
        }
    }
    close(a.as_ref().submatrix(0, 0, 5, 5).to_owned(), &mat![
        [1.3451, 5.0399, 0.0, 0.0, 4.5315],
        [-4.0214, -3.6604, 0.0, 0.0, -0.9056],
        [0.0, 0.0, 0.5124, 1.7910, 0.0],
        [0.0, 0.0, -4.2167, -2.9900, 0.0],
        [1.2402, 1.6416, 0.0, 0.0, -0.0586],
    ]);
    close(b.as_ref().subrows(0, 5).to_owned(), &mat![
        [-0.3857, 0.3857],
        [-3.1753, 3.1753],
        [-0.7447, -0.7447],
        [-3.6872, -3.6872],
        [1.8197, -1.8197],
    ]);
    close(c.as_ref().subcols(0, 5).to_owned(), &mat![
        [-0.6704, 0.1828, -0.6582, 0.2222, -0.0104],
        [0.1089, 0.4867, 0.0, 0.0, 0.8651],
        [0.6704, -0.1828, -0.6582, 0.2222, 0.0104],
    ]);
}
