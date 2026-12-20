//! TP-SB16CD: reference test from slicot/examples (TSB16CD.f, SB16CD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::Mat;
use rlicot::a::ab09::{Ab09axJob, OrdSel};
use rlicot::s::sb16::{sb16cd, Sb16cyJobcf};
use rlicot::types::Dico;

fn rows(r: usize, c: usize, v: &[f64]) -> Mat<f64> {
    Mat::from_fn(r, c, |i, j| v[i * c + j])
}

/// Purpose: Plant matrices shared by the SB16BD and SB16CD examples.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn plant() -> (Mat<f64>, Mat<f64>, Mat<f64>) {
    let mut a = Mat::<f64>::zeros(8, 8);
    a[(0, 1)] = 1.0;
    for (k, (s, w)) in [(-0.015, 0.765), (-0.028, 1.41), (-0.04, 1.85)].iter().enumerate() {
        let i = 2 + 2 * k;
        a[(i, i)] = *s;
        a[(i + 1, i + 1)] = *s;
        a[(i, i + 1)] = *w;
        a[(i + 1, i)] = -*w;
    }
    let b = rows(8, 1, &[0.026, -0.251, 0.033, -0.886, -4.017, 0.145, 3.604, 0.28]);
    let c = rows(1, 8, &[-0.996, -0.105, 0.261, 0.009, -0.001, -0.043, 0.002, -0.026]);
    (a, b, c)
}

#[test]
fn tp_sb16cd() {
    let (mut a, mut b, mut c) = plant();
    let d = Mat::<f64>::zeros(1, 1);
    let mut f = rows(
        1,
        8,
        &[
            4.472135954999638e-002, 6.610515358414598e-001, 4.698598960657579e-003, 3.601363251422058e-001,
            1.032530880771415e-001, -3.754055214487997e-002, -4.268536964759344e-002, 3.287284547842979e-002,
        ],
    );
    let mut g = rows(
        8,
        1,
        &[
            4.108939884667451e-001, 8.684600000000012e-002, 3.852317308197148e-004, -3.619366874815911e-003,
            -8.803722876359955e-003, 8.420521094001852e-003, 1.234944428038507e-003, 4.263205617645322e-003,
        ],
    );
    let r = sb16cd(Dico::Continuous, true, Ab09axJob::BalancingFree, Sb16cyJobcf::Right, OrdSel::Fixed, 2, a.as_mut(), b.as_mut(), c.as_mut(), d.as_ref(), f.as_mut(), g.as_mut(), 0.1).unwrap();
    assert_eq!(r.ncr, 2);
    let hsv = [3.3073, 0.7274, 0.1124, 0.0784, 0.0242, 0.0182, 0.0101, 0.0094];
    for (x, e) in r.hsv.iter().zip(hsv) {
        assert!((x - e).abs() < 5.1e-5, "hsv {x} {e}");
    }
    let ac = rows(2, 2, &[-0.4334, 0.4884, -0.1950, -0.1093]);
    let bc = rows(2, 1, &[-0.4231, -0.1785]);
    let cc = rows(1, 2, &[-0.0326, -0.2307]);
    for i in 0..2 {
        for j in 0..2 {
            assert!((a[(i, j)] - ac[(i, j)]).abs() < 5.1e-5, "Ac({i},{j})");
        }
        assert!((g[(i, 0)] - bc[(i, 0)]).abs() < 5.1e-5, "Bc({i})");
        assert!((f[(0, i)] - cc[(0, i)]).abs() < 5.1e-5, "Cc({i})");
    }
}
