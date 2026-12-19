//! TP-AB09BD: reference test from slicot/examples (TAB09BD.f, AB09BD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::a::ab09::{ab09bd, Ab09axJob, OrdSel};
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
fn tp_ab09bd() {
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
    let mut d = Mat::<f64>::zeros(3, 2);
    let r = ab09bd(Dico::Continuous, Ab09axJob::BalancingFree, Equil::NoScale, OrdSel::Auto, 0, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), 0.1, 1e-14)
        .unwrap();
    assert_eq!((r.nr, r.iwarn), (5, 0));
    let hsv = [2.5139, 2.0846, 1.9178, 0.7666, 0.5473, 0.0253, 0.0246];
    for i in 0..7 {
        assert!((r.hsv[i] - hsv[i]).abs() < 1e-4, "hsv {i}");
    }
    // Each reduced state is fixed only up to sign (SVD/QR vectors): align state k with the
    // printed Cr column (or Br row when that column is ~0) before comparing.
    let (ec, eb) = (
        mat![[-0.6570, 0.2053, -0.6416, 0.2526, -0.0364], [0.1094, 0.4875, 0.0, 0.0, 0.8641], [0.6570, -0.2053, -0.6416, 0.2526, 0.0364]],
        mat![[-0.2901, 0.2901], [-3.4004, 3.4004], [-0.6379, -0.6379], [-3.9315, -3.9315], [1.9813, -1.9813]],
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
        [1.3960, 5.1248, 0.0, 0.0, 4.4331],
        [-4.1411, -3.8605, 0.0, 0.0, -0.6738],
        [0.0, 0.0, 0.5847, 1.9230, 0.0],
        [0.0, 0.0, -4.3823, -3.2922, 0.0],
        [1.3261, 1.7851, 0.0, 0.0, -0.2249],
    ]);
    close(b.as_ref().subrows(0, 5).to_owned(), &eb);
    close(c.as_ref().subcols(0, 5).to_owned(), &ec);
    close(d, &mat![[0.0498, -0.0007], [0.0010, -0.0010], [-0.0007, 0.0498]]);
}
