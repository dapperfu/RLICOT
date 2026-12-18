//! TP-MB04GD: reference test from slicot/examples (TMB04GD.f, MB04GD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::mat;
use rlicot::m::mb04::mb04gd;

#[test]
fn tp_mb04gd() {
    let mut a = mat![
        [1.0, 2.0, 6.0, 3.0, 5.0],
        [-2.0, -1.0, -1.0, 0.0, -2.0],
        [5.0, 5.0, 1.0, 5.0, 1.0],
        [-2.0, -1.0, -1.0, 0.0, -2.0],
        [4.0, 8.0, 4.0, 20.0, 4.0],
        [-2.0, -1.0, -1.0, 0.0, -2.0],
    ];
    let (m, n) = (6, 5);
    let mut jpvt = [0usize; 6];
    mb04gd(a.as_mut(), &mut jpvt).unwrap();
    assert_eq!(jpvt, [1, 3, 5, 2, 0, 4]);
    // As TMB04GD: clear the reflector entries below R before printing.
    for r in m - n + 1..m {
        for c in 0..=r - (m - n + 1) {
            a[(r, c)] = 0.0;
        }
    }
    let exp = [
        [0.0000, -1.0517, -1.8646, -1.9712, 1.2374],
        [0.0000, -1.0517, -1.8646, -1.9712, 1.2374],
        [0.0000, -1.0517, -1.8646, -1.9712, 1.2374],
        [0.0000, 0.0000, 4.6768, 0.0466, -7.4246],
        [0.0000, 0.0000, 0.0000, 6.7059, -5.4801],
        [0.0000, 0.0000, 0.0000, 0.0000, -22.6274],
    ];
    for i in 0..m {
        for j in 0..n {
            assert!((a[(i, j)] - exp[i][j]).abs() < 5e-5, "({i},{j}) {}", a[(i, j)]);
        }
    }
}
