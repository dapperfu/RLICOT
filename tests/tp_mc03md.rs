//! TP-MC03MD: reference test from slicot/examples (TMC03MD.f, MC03MD.dat/.res).
//! Reference: Req: TP-MC03MD, plans/20261218_173616_complete-slicot-port.md

use faer::Mat;
use rlicot::m::mc03::mc03md;

/// Build coefficients from data lines read as P(I,J,K), K outer, J, I inner.
fn poly(r: usize, c: usize, cols: &[&[f64]]) -> Vec<Mat<f64>> {
    cols.chunks(c)
        .map(|k| Mat::from_fn(r, c, |i, j| k[j][i]))
        .collect()
}

#[test]
fn tp_mc03md() {
    let p1 = poly(3, 2, &[
        &[1.0, 0.0, 3.0], &[2.0, -1.0, 2.0],
        &[-2.0, 4.0, 9.0], &[3.0, 7.0, -2.0],
        &[6.0, 2.0, -3.0], &[1.0, 2.0, 4.0],
    ]);
    let p2 = poly(2, 2, &[&[6.0, 1.0], &[1.0, 7.0], &[-9.0, -6.0], &[7.0, 8.0]]);
    let mut p3 = poly(3, 2, &[
        &[1.0, 1.0, 0.0], &[0.0, 1.0, 1.0],
        &[-1.0, 1.0, 1.0], &[-1.0, -1.0, 1.0],
    ]);
    let r1: Vec<_> = p1.iter().map(|m| m.as_ref()).collect();
    let r2: Vec<_> = p2.iter().map(|m| m.as_ref()).collect();
    mc03md(3, 2, 2, 1.0, &r1, &r2, &mut p3).unwrap();
    let expected = [
        [[9.0, -31.0, 37.0, -60.0], [15.0, 41.0, 23.0, 50.0]],
        [[0.0, 38.0, -64.0, -30.0], [-6.0, 44.0, 100.0, 30.0]],
        [[20.0, 14.0, -83.0, 3.0], [18.0, 33.0, 72.0, 11.0]],
    ];
    assert_eq!(p3.len(), 4);
    for i in 0..3 {
        for j in 0..2 {
            for k in 0..4 {
                assert!((p3[k][(i, j)] - expected[i][j][k]).abs() < 5e-3, "({i},{j},{k})");
            }
        }
    }
}
