//! TP-MB04MD: reference test from slicot/examples (TMB04MD.f, MB04MD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::mat;
use rlicot::m::mb04::mb04md;

#[test]
fn tp_mb04md() {
    let mut a = mat![
        [1.0, 0.0, 0.0, 0.0],
        [300.0, 400.0, 500.0, 600.0],
        [1.0, 2.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
    ];
    let (scale, _) = mb04md(0.0, a.as_mut()).unwrap();
    let exp = [
        [1.0, 0.0, 0.0, 0.0],
        [30.0, 400.0, 50.0, 60.0],
        [1.0, 20.0, 0.0, 0.0],
        [1.0, 10.0, 1.0, 1.0],
    ];
    for i in 0..4 {
        for j in 0..4 {
            assert!((a[(i, j)] - exp[i][j]).abs() < 5e-5, "({i},{j}) {}", a[(i, j)]);
        }
    }
    let es = [1.0, 10.0, 1.0, 1.0];
    for i in 0..4 {
        assert!((scale[i] - es[i]).abs() < 5e-5);
    }
}
