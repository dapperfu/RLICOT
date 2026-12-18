//! TP-TF01QD: reference test from slicot/examples (TTF01QD.f, TF01QD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::Mat;
use rlicot::t::tf01::tf01qd;

#[test]
fn tp_tf01qd() {
    let iord = [2, 1, 3, 4];
    let ma = [1.0, -0.5, 1.0, 0.5, -0.4, 0.3, 1.0, 0.5, -0.5, 0.0];
    let ar = [0.6, -0.2, -0.8, 0.8, 0.4, 0.1, -0.8, 0.6, 0.0, -0.2];
    // expected[k] = M(k+1) row by row.
    let expected = [
        [[1.0000, 1.0000], [0.5000, 1.0000]],
        [[-1.1000, 0.8000], [-0.8000, 1.3000]],
        [[0.8600, 0.6400], [0.7400, -0.0600]],
        [[-0.7360, 0.5120], [-0.3220, -0.8280]],
        [[0.6136, 0.4096], [0.0416, -0.4264]],
        [[-0.5154, 0.3277], [0.0215, 0.4157]],
        [[0.4319, 0.2621], [-0.0017, 0.5764]],
        [[-0.3622, 0.2097], [-0.0114, 0.0461]],
    ];
    let mut h = Mat::<f64>::zeros(2, 16);
    tf01qd(2, 8, &iord, &ar, &ma, h.as_mut()).unwrap();
    for (k, mk) in expected.iter().enumerate() {
        for i in 0..2 {
            for j in 0..2 {
                let v = h[(i, 2 * k + j)];
                assert!((v - mk[i][j]).abs() < 5.0001e-5, "M({})({i},{j}) = {v}", k + 1);
            }
        }
    }
}
