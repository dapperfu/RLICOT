//! TP-AB09MD: reference test from slicot/examples (TAB09MD.f, AB09MD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat, MatRef};
use rlicot::a::ab09::{ab09md, Ab09axJob, OrdSel};
use rlicot::types::Dico;

fn sys() -> (Mat<f64>, Mat<f64>, Mat<f64>) {
    let a = mat![
        [-0.04165, 0.0, 4.92, -4.92, 0.0, 0.0, 0.0],
        [-5.21, -12.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 3.33, -3.33, 0.0, 0.0, 0.0, 0.0],
        [0.545, 0.0, 0.0, 0.0, -0.545, 0.0, 0.0],
        [0.0, 0.0, 0.0, 4.92, -0.04165, 0.0, 4.92],
        [0.0, 0.0, 0.0, 0.0, -5.21, -12.5, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 3.33, -3.33],
    ];
    let mut b = Mat::<f64>::zeros(7, 2);
    b[(1, 0)] = 12.5;
    b[(5, 1)] = 12.5;
    let mut c = Mat::<f64>::zeros(3, 7);
    c[(0, 0)] = 1.0;
    c[(1, 3)] = 1.0;
    c[(2, 4)] = 1.0;
    (a, b, c)
}

/// Purpose: Compare against the printed .res values (4 decimals).
/// Rationale: With `abs`, only magnitudes of Ar, Br, Cr are checked entrywise: the Rust LAPACK DGEES port returns the
/// 2x2 Schur blocks with opposite off-diagonal signs from the reference LAPACK used for the .res
/// and so states with flipped signs (an equivalent realization); the Markov parameters
/// Cr*Ar^k*Br, which do not depend on the state basis, are checked with signs.
/// Reference: plans/20261218_173616_complete-slicot-port.md
fn close_abs(x: MatRef<'_, f64>, e: &Mat<f64>) {
    close_with(x, e, true)
}

fn close_with(x: MatRef<'_, f64>, e: &Mat<f64>, abs: bool) {
    let mut bad = Vec::new();
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            let (u, v) = if abs { (x[(i, j)].abs(), e[(i, j)].abs()) } else { (x[(i, j)], e[(i, j)]) };
            if (u - v).abs() >= 5e-4 {
                bad.push(format!("({i},{j}): {:.4} vs {:.4}", x[(i, j)], e[(i, j)]));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("; "));
}

#[test]
fn tp_ab09md() {
    let (mut a, mut b, mut c) = sys();
    let r = ab09md(Dico::Continuous, Ab09axJob::BalancingFree, false, OrdSel::Auto, 0, -0.6, a.as_mut(), b.as_mut(), c.as_mut(), 0.1).unwrap();
    assert_eq!((r.nr, r.iwarn), (5, 0));
    let hsv = [1.9178, 0.8621, 0.7666, 0.0336, 0.0246];
    for (x, e) in r.hsv.iter().zip(hsv) {
        assert!((x - e).abs() < 5e-4);
    }
    let ea = mat![
        [-0.5181, -1.1084, 0.0, 0.0, 0.0],
        [8.8157, -0.5181, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.5124, 0.0, 1.7910],
        [0.0, 0.0, 0.0, -1.4460, 0.0],
        [0.0, 0.0, -4.2167, 0.0, -2.9900],
    ];
    close_abs(a.as_ref().submatrix(0, 0, 5, 5), &ea);
    let eb = mat![
        [-1.2837, 1.2837],
        [-0.7522, 0.7522],
        [-0.7447, -0.7447],
        [1.9275, -1.9275],
        [-3.6872, -3.6872],
    ];
    close_abs(b.as_ref().submatrix(0, 0, 5, 2), &eb);
    let ec = mat![
        [-0.1380, -0.6445, -0.6582, -0.5771, 0.2222],
        [0.6246, 0.0196, 0.0, 0.4131, 0.0],
        [0.1380, 0.6445, -0.6582, 0.5771, 0.2222],
    ];
    close_abs(c.as_ref().submatrix(0, 0, 3, 5), &ec);
    let (ar, br, cr) = (a.as_ref().submatrix(0, 0, 5, 5), b.as_ref().submatrix(0, 0, 5, 2), c.as_ref().submatrix(0, 0, 3, 5));
    let (mut x, mut y) = (br.to_owned(), eb.clone());
    for _ in 0..3 {
        let (mx, my): (Mat<f64>, Mat<f64>) = (cr * &x, &ec * &y);
        for i in 0..3 {
            for j in 0..2 {
                assert!((mx[(i, j)] - my[(i, j)]).abs() < 5e-3 * my.norm_max().max(1.0), "Markov ({i},{j})");
            }
        }
        x = ar * &x;
        y = &ea * &y;
    }
}
