//! TP-AG08BD: reference test from slicot/examples (TAG08BD.f, AG08BD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::Mat;
use rlicot::a::ag08::{ag08bd, Equil};

fn data() -> (Mat<f64>, Mat<f64>, Mat<f64>, Mat<f64>, Mat<f64>) {
    let a = Mat::<f64>::identity(9, 9);
    let mut e = Mat::<f64>::zeros(9, 9);
    for (i, j) in [(1, 0), (2, 1), (4, 3), (5, 4), (7, 6), (8, 7)] {
        e[(i, j)] = 1.0;
    }
    let mut b = Mat::<f64>::zeros(9, 3);
    b[(0, 0)] = -1.0;
    b[(3, 1)] = -1.0;
    b[(6, 2)] = -1.0;
    let cr = [
        [0.0, 1.0, 1.0, 0.0, 3.0, 4.0, 0.0, 0.0, 2.0],
        [0.0, 1.0, 0.0, 0.0, 4.0, 0.0, 0.0, 2.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, -1.0, 4.0, 0.0, -2.0, 2.0],
    ];
    let c = Mat::from_fn(3, 9, |i, j| cr[i][j]);
    let dr = [[1.0, 2.0, -2.0], [0.0, -1.0, -2.0], [0.0, 0.0, 0.0]];
    let d = Mat::from_fn(3, 3, |i, j| dr[i][j]);
    (a, e, b, c, d)
}

#[test]
fn tp_ag08bd() {
    let tol = 1e-7;
    let (a0, e0, b0, c0, d0) = data();

    // Poles (M = 0, P = 0).
    let (mut a, mut e) = (a0.clone(), e0.clone());
    let r = ag08bd(
        Equil::NoScale,
        a.as_mut(),
        e.as_mut(),
        Mat::<f64>::zeros(9, 0).as_mut(),
        Mat::<f64>::zeros(0, 9).as_mut(),
        Mat::<f64>::zeros(0, 0).as_ref(),
        tol,
    )
    .unwrap();
    assert_eq!(r.niz, 6);
    assert_eq!(r.infz, vec![0, 3]);
    assert_eq!(r.infe, vec![3, 3, 3]);
    assert_eq!(r.nfz, 0);

    // Observability (M = 0).
    let (mut a, mut e, mut c) = (a0.clone(), e0.clone(), c0.clone());
    let r = ag08bd(
        Equil::NoScale,
        a.as_mut(),
        e.as_mut(),
        Mat::<f64>::zeros(9, 0).as_mut(),
        c.as_mut(),
        Mat::<f64>::zeros(3, 0).as_ref(),
        tol,
    )
    .unwrap();
    assert_eq!(r.niz, 4);
    assert_eq!(r.infz, vec![0, 2]);
    assert_eq!(r.infe, vec![1, 3, 3]);
    assert_eq!(r.kronl, vec![0, 1, 1]);
    assert_eq!(r.nfz, 0);

    // Controllability (P = 0).
    let (mut a, mut e, mut b) = (a0.clone(), e0.clone(), b0.clone());
    let r = ag08bd(
        Equil::NoScale,
        a.as_mut(),
        e.as_mut(),
        b.as_mut(),
        Mat::<f64>::zeros(0, 9).as_mut(),
        Mat::<f64>::zeros(0, 3).as_ref(),
        tol,
    )
    .unwrap();
    assert_eq!(r.niz, 0);
    assert_eq!(r.infe, vec![1, 1, 1]);
    assert_eq!(r.kronr, vec![2, 2, 2]);
    assert_eq!(r.nfz, 0);

    // Full system.
    let (mut a, mut e, mut b, mut c) = (a0, e0, b0, c0);
    let r = ag08bd(Equil::NoScale, a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), d0.as_ref(), tol).unwrap();
    assert_eq!(r.nrank - 9, 2);
    assert_eq!(r.nfz, 1);
    assert_eq!(r.niz, 2);
    assert_eq!(r.infz, vec![0, 1]);
    assert_eq!(r.infe, vec![1, 1, 1, 1, 3]);
    assert_eq!(r.kronr, vec![2]);
    assert_eq!(r.kronl, vec![1]);
    assert!((a[(0, 0)].abs() - 0.7705).abs() < 5e-5, "Af = {}", a[(0, 0)]);
    assert!((e[(0, 0)].abs() - 0.7705).abs() < 5e-5, "Ef = {}", e[(0, 0)]);
    assert!((a[(0, 0)] / e[(0, 0)] - 1.0).abs() < 5e-5);
}
