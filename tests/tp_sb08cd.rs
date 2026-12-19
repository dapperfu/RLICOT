//! TP-SB08CD / TP-SB08ED: reference tests from slicot/examples (TSB08CD.f, TSB08ED.f).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat, MatRef};
use rlicot::s::sb08::{sb08cd, sb08ed};
use rlicot::types::Dico;

/// Values are printed with F8.4, so 5e-5 is the printout's rounding limit.
fn close(x: MatRef<'_, f64>, e: &Mat<f64>) {
    assert_eq!((x.nrows(), x.ncols()), (e.nrows(), e.ncols()));
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((x[(i, j)] - e[(i, j)]).abs() < 5e-5 + 1e-12, "({i},{j}): {} vs {}", x[(i, j)], e[(i, j)]);
        }
    }
}

/// The Schur basis of AQ is fixed only up to the sign of each basis vector. This port returns
/// the 5th vector with the opposite sign to the .res file (an exact diagonal +-1 similarity),
/// so that vector is flipped back before comparing; NR = 2, so BR is unaffected.
fn flip_fifth(a: &mut Mat<f64>, b: &mut Mat<f64>, c: &mut Mat<f64>) {
    for k in 0..a.nrows() {
        if k != 4 {
            a[(k, 4)] = -a[(k, 4)];
            a[(4, k)] = -a[(4, k)];
        }
    }
    for k in 0..b.ncols() {
        b[(4, k)] = -b[(4, k)];
    }
    for k in 0..c.nrows() {
        c[(k, 4)] = -c[(k, 4)];
    }
}

fn data() -> [Mat<f64>; 4] {
    let a = mat![[-0.04165, 0.0, 4.92, 0.492, 0.0, 0.0, 0.0], [-5.21, -12.5, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 3.33, -3.33, 0.0, 0.0, 0.0, 0.0], [0.545, 0.0, 0.0, 0.0, 0.0545, 0.0, 0.0], [0.0, 0.0, 0.0, -0.492, 0.004165, 0.0, 4.92], [0.0, 0.0, 0.0, 0.0, 0.521, -12.5, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 3.33, -3.33]];
    let b = mat![[0.0, 0.0], [12.5, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 12.5], [0.0, 0.0]];
    let c = mat![[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]];
    [a, b, c, Mat::zeros(3, 2)]
}

#[test]
fn tp_sb08cd() {
    let [mut a, mut b, mut c, mut d] = data();
    let (mut br, mut dr) = (Mat::<f64>::zeros(7, 3), Mat::<f64>::zeros(3, 3));
    let o = sb08cd(Dico::Continuous, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), br.as_mut(), dr.as_mut(), 1e-10).unwrap();
    assert_eq!((o.nq, o.nr), (7, 2));
    flip_fifth(&mut a, &mut b, &mut c);
    close(a.as_ref(), &mat![[-0.1605, 0.0523, 0.9423, 2.0193, 0.4166, 0.2518, 1.6140], [-0.4489, -0.1605, 1.7955, 3.8719, -0.2394, 0.0491, -0.8740], [0.0, 0.0, -12.4245, 3.5463, -0.0057, 0.0254, -0.0053], [0.0, 0.0, 0.0, -3.5957, -0.0153, -0.0290, -0.0616], [0.0, 0.0, 0.0, 0.0, -13.1627, -1.9835, -3.6182], [0.0, 0.0, 0.0, 0.0, 0.0, -1.4178, 5.6218], [0.0, 0.0, 0.0, 0.0, 0.0, -0.8374, -1.4178]]);
    close(b.as_ref(), &mat![[-1.0157, 0.2554], [0.5523, 0.4443], [0.0056, -11.6989], [0.0490, 4.3728], [11.7198, -0.0038], [-2.8173, 0.0308], [3.1018, -0.0009]]);
    close(c.as_ref(), &mat![[0.1975, -0.1063, -0.0006, -0.0083, 0.1279, 0.8797, 0.3994], [0.8541, -0.4513, -0.0007, -0.0041, 0.0305, -0.2562, 0.0122], [0.4668, 0.8826, 0.0248, -0.0506, 0.0, 0.0022, -0.0017]]);
    close(d.as_ref(), &Mat::zeros(3, 2));
    close(br.as_ref().subrows(0, 2), &mat![[-0.0158, -0.0692, -0.1688], [0.0306, 0.1281, -0.4984]]);
    close(dr.as_ref(), &Mat::identity(3, 3));
}

#[test]
fn tp_sb08ed() {
    let [mut a, mut b, mut c, mut d] = data();
    let (mut br, mut dr) = (Mat::<f64>::zeros(7, 3), Mat::<f64>::zeros(3, 3));
    let o = sb08ed(Dico::Continuous, -1.0, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), br.as_mut(), dr.as_mut(), 1e-10).unwrap();
    assert_eq!((o.nq, o.nr), (7, 2));
    flip_fifth(&mut a, &mut b, &mut c);
    close(a.as_ref(), &mat![[-1.0, 0.0526, -0.1408, -0.3060, 0.4199, 0.2408, 1.7274], [-0.4463, -1.0, 2.0067, 4.3895, 0.0062, 0.1813, 0.0895], [0.0, 0.0, -12.4245, 3.5463, -0.0057, 0.0254, -0.0053], [0.0, 0.0, 0.0, -3.5957, -0.0153, -0.0290, -0.0616], [0.0, 0.0, 0.0, 0.0, -13.1627, -1.9835, -3.6182], [0.0, 0.0, 0.0, 0.0, 0.0, -1.4178, 5.6218], [0.0, 0.0, 0.0, 0.0, 0.0, -0.8374, -1.4178]]);
    close(b.as_ref(), &mat![[-1.1544, -0.0159], [-0.0631, 0.5122], [0.0056, -11.6989], [0.0490, 4.3728], [11.7198, -0.0038], [-2.8173, 0.0308], [3.1018, -0.0009]]);
    close(c.as_ref(), &mat![[0.2238, 0.0132, -0.0006, -0.0083, 0.1279, 0.8797, 0.3994], [0.9639, 0.0643, -0.0007, -0.0041, 0.0305, -0.2562, 0.0122], [-0.0660, 0.9962, 0.0248, -0.0506, 0.0, 0.0022, -0.0017]]);
    close(d.as_ref(), &Mat::zeros(3, 2));
    close(br.as_ref().subrows(0, 2), &mat![[-0.2623, -1.1297, 0.0764], [-0.0155, -0.0752, -1.1676]]);
    close(dr.as_ref(), &Mat::identity(3, 3));
}
