//! TP-TF01RD: reference test from slicot/examples (TTF01RD.f, TF01RD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::Mat;
use rlicot::t::tf01::tf01rd;

fn colmajor(r: usize, c: usize, v: &[f64]) -> Mat<f64> {
    Mat::from_fn(r, c, |i, j| v[i + j * r])
}

#[test]
fn tp_tf01rd() {
    let a = colmajor(3, 3, &[0.0, -0.07, 0.015, 1.0, 0.8, -0.15, 0.0, 0.0, 0.5]);
    let b = colmajor(3, 2, &[0.0, 2.0, 1.0, -1.0, -0.1, 1.0]);
    let c = colmajor(2, 3, &[0.0, 1.0, 0.0, 0.0, 1.0, 0.0]);
    let expected = [
        [[1.0000, 1.0000], [0.0000, -1.0000]],
        [[0.2000, 0.5000], [2.0000, -0.1000]],
        [[-0.1100, 0.2500], [1.6000, -0.0100]],
        [[-0.2020, 0.1250], [1.1400, -0.0010]],
        [[-0.2039, 0.0625], [0.8000, -0.0001]],
    ];
    let mut h = Mat::<f64>::zeros(2, 10);
    tf01rd(5, a.as_ref(), b.as_ref(), c.as_ref(), h.as_mut()).unwrap();
    for (k, mk) in expected.iter().enumerate() {
        for i in 0..2 {
            for j in 0..2 {
                let v = h[(i, 2 * k + j)];
                assert!((v - mk[i][j]).abs() < 5.0001e-5, "M({})({i},{j}) = {v}", k + 1);
            }
        }
    }
}
