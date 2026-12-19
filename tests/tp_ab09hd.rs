//! TP-AB09HD: reference test from slicot/examples (TAB09HD.f, AB09HD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat, MatRef};
use rlicot::a::ab09::{ab09hd, OrdSel, ReductionJob};
use rlicot::a::ag08::Equil;
use rlicot::types::Dico;

fn close(x: MatRef<'_, f64>, e: &Mat<f64>) {
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((x[(i, j)] - e[(i, j)]).abs() < 1e-4, "({i},{j}): {} vs {}", x[(i, j)], e[(i, j)]);
        }
    }
}

#[test]
fn tp_ab09hd() {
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
    let r = ab09hd(
        Dico::Continuous, ReductionJob::BtaFree, Equil::NoScale, OrdSel::Auto, 0, 0.0, 1.0,
        a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), 0.1, 0.0,
    )
    .unwrap();
    assert_eq!(r.nr, 5);
    let hsv = [0.8803, 0.8506, 0.8038, 0.4494, 0.3973, 0.0214, 0.0209];
    for (x, e) in r.hsv.iter().zip(hsv) {
        assert!((x - e).abs() < 1e-4);
    }
    // State signs are fixed only up to the SVD/QR basis sign choices: align them
    // with the reference Br (every row has a nonzero entry) before comparing.
    let eb = mat![[0.1331, -0.1331], [-0.0862, -0.0862], [-2.6777, 2.6777], [-3.5767, -3.5767], [-2.3033, 2.3033]];
    for i in 0..5 {
        if b[(i, 0)] * eb[(i, 0)] < 0.0 {
            for j in 0..7 {
                a[(i, j)] = -a[(i, j)];
                a[(j, i)] = -a[(j, i)];
            }
            for j in 0..2 {
                b[(i, j)] = -b[(i, j)];
            }
            for j in 0..3 {
                c[(j, i)] = -c[(j, i)];
            }
        }
    }
    close(
        a.as_ref().submatrix(0, 0, 5, 5),
        &mat![
            [1.2729, 0.0, 6.5947, 0.0, -3.4229],
            [0.0, 0.8169, 0.0, 2.4821, 0.0],
            [-2.9889, 0.0, -2.9028, 0.0, -0.3692],
            [0.0, -3.3921, 0.0, -3.1126, 0.0],
            [-1.4767, 0.0, -2.0339, 0.0, -0.6107],
        ],
    );
    close(b.as_ref().subrows(0, 5), &eb);
    close(
        c.as_ref().subcols(0, 5),
        &mat![
            [-0.6907, -0.6882, 0.0779, 0.0958, -0.0038],
            [0.0676, 0.0, 0.6532, 0.0, -0.7522],
            [0.6907, -0.6882, -0.0779, 0.0958, 0.0038],
        ],
    );
    close(d.as_ref(), &Mat::zeros(3, 2));
}
