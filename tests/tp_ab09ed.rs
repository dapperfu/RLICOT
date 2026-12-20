//! TP-AB09ED: reference test from slicot/examples (TAB09ED.f, AB09ED.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::a::ab09::{ab09ed, OrdSel};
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
fn tp_ab09ed() {
    let (mut a, mut b, mut c) = sys();
    let mut d = Mat::<f64>::zeros(3, 2);
    let r = ab09ed(Dico::Continuous, false, OrdSel::Auto, 0, -0.6, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), 0.1, 1e-14).unwrap();
    assert_eq!((r.nr, r.iwarn), (5, 0));
    let hsv = [1.9178, 0.8621, 0.7666, 0.0336, 0.0246];
    assert_eq!(r.hsv.len(), hsv.len());
    for (x, e) in r.hsv.iter().zip(hsv) {
        assert!((x - e).abs() < 5e-4, "hsv {x} vs {e}");
    }
    let ed = mat![[0.0168, -0.0168], [0.0008, -0.0008], [-0.0168, 0.0168]];
    for i in 0..3 {
        for j in 0..2 {
            assert!((d[(i, j)] - ed[(i, j)]).abs() < 5e-4, "D ({i},{j}) {} vs {}", d[(i, j)], ed[(i, j)]);
        }
    }
    let ea = mat![
        [-0.5181, -1.1084, 0.0, 0.0, 0.0],
        [8.8157, -0.5181, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.2769, 7.3264, 0.0],
        [0.0, 0.0, -0.6203, -1.2769, 0.0],
        [0.0, 0.0, 0.0, 0.0, -1.5496],
    ];
    let eb = mat![
        [-1.2837, 1.2837],
        [-0.7522, 0.7522],
        [3.2016, 3.2016],
        [-0.7640, -0.7640],
        [1.3415, -1.3415],
    ];
    let ec = mat![
        [-0.1380, -0.6445, -0.6247, -2.0857, -0.8964],
        [0.6246, 0.0196, 0.0, 0.0, 0.6131],
        [0.1380, 0.6445, -0.6247, -2.0857, 0.8964],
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
