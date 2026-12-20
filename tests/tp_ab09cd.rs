//! TP-AB09CD: reference test from slicot/examples (TAB09CD.f, AB09CD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::a::ab09::{ab09cd, OrdSel};
use rlicot::a::ag08::Equil;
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
/// Rationale: NR, HSV and Dr are basis independent and are checked entrywise. Ar, Br, Cr depend on the
/// Schur basis (the Rust DGEES port can return 2x2 blocks rotated or states with flipped signs relative to
/// the reference LAPACK used for the .res), so they are checked through the Markov parameters
/// Cr*Ar^k*Br, k = 0..4, which do not depend on the state basis.
/// Reference: plans/20261218_173616_complete-slicot-port.md
#[test]
fn tp_ab09cd() {
    let (mut a, mut b, mut c) = sys();
    let mut d = Mat::<f64>::zeros(3, 2);
    let r = ab09cd(Dico::Continuous, Equil::NoScale, OrdSel::Auto, 0, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), 0.1, 1e-14).unwrap();
    assert_eq!((r.nr, r.iwarn), (5, 0));
    let hsv = [2.5139, 2.0846, 1.9178, 0.7666, 0.5473, 0.0253, 0.0246];
    assert_eq!(r.hsv.len(), hsv.len());
    for (x, e) in r.hsv.iter().zip(hsv) {
        assert!((x - e).abs() < 5e-4, "hsv {x} vs {e}");
    }
    let ed = mat![[0.0126, -0.0126], [0.0005, -0.0005], [-0.0126, 0.0126]];
    for i in 0..3 {
        for j in 0..2 {
            assert!((d[(i, j)] - ed[(i, j)]).abs() < 5e-4, "D ({i},{j}) {} vs {}", d[(i, j)], ed[(i, j)]);
        }
    }
    let ea = mat![
        [-0.5038, -5.3070, -3.2250, 0.0, 0.0],
        [1.8355, -0.5038, -2.6289, 0.0, 0.0],
        [0.0, 0.0, -1.5171, 0.0, 0.0],
        [0.0, 0.0, 0.0, -1.2925, -9.0718],
        [0.0, 0.0, 0.0, 0.5047, -1.2925],
    ];
    let eb = mat![
        [-1.5343, 1.5343],
        [-0.3614, 0.3614],
        [-1.1096, 1.1096],
        [-4.5325, -4.5325],
        [-0.7396, -0.7396],
    ];
    let ec = mat![
        [1.8971, -0.3055, -2.1124, 0.4421, -2.1023],
        [-0.0394, 1.1112, -0.3119, 0.0, 0.0],
        [-1.8971, 0.3055, 2.1124, 0.4421, -2.1023],
    ];
    let (ar, br, cr) = (a.as_ref().submatrix(0, 0, 5, 5), b.as_ref().submatrix(0, 0, 5, 2), c.as_ref().submatrix(0, 0, 3, 5));
    let (mut x, mut y) = (br.to_owned(), eb.clone());
    for k in 0..5 {
        let (mx, my): (Mat<f64>, Mat<f64>) = (cr * &x, &ec * &y);
        for i in 0..3 {
            for j in 0..2 {
                assert!((mx[(i, j)] - my[(i, j)]).abs() < 5e-3 * my.norm_max().max(1.0), "Markov k={k} ({i},{j}) {} vs {}", mx[(i, j)], my[(i, j)]);
            }
        }
        x = ar * &x;
        y = &ea * &y;
    }
}
