//! TP-MB02ND: reference test from slicot/examples (TMB02ND.f, MB02ND.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::m::mb02::mb02nd;

#[test]
fn tp_mb02nd() {
    let mut c = mat![
        [0.80010, 0.39985, 0.60005, 0.89999],
        [0.29996, 0.69990, 0.39997, 0.82997],
        [0.49994, 0.60003, 0.20012, 0.79011],
        [0.90013, 0.20016, 0.79995, 0.85002],
        [0.39998, 0.80006, 0.49985, 0.99016],
        [0.20002, 0.90007, 0.70009, 1.02994]
    ];
    let mut x = Mat::<f64>::zeros(3, 1);
    let mut q = vec![0.0; 7];
    let mut inul = vec![false; 4];
    let o = mb02nd(6, 1, None, 0.001, c.as_mut(), x.as_mut(), &mut q, &mut inul, 0.0, 0.0).unwrap();
    assert_eq!(o.iwarn, 0);
    assert_eq!(o.rank, 3);
    // MB02ND.res was printed with a LAPACK older than 3.10, whose DLARTG chose
    // other rotation signs, so bidiagonal entries and the right singular
    // vectors outside the subspace are compared up to sign.
    let qe = [3.2280, 0.8714, 0.3698, 0.0001, -0.0287, 0.0168, 0.0000];
    for i in 0..7 {
        assert!((q[i].abs() - f64::abs(qe[i])).abs() < 5e-5, "q[{i}] = {}", q[i]);
    }
    let xe = [0.5003, 0.8003, 0.2995];
    for i in 0..3 {
        assert!((x[(i, 0)] - xe[i]).abs() < 5e-5, "x[{i}] = {}", x[(i, 0)]);
    }
    let ce = mat![
        [-0.3967, -0.7096, 0.4612, -0.3555],
        [0.9150, -0.2557, 0.2414, -0.5687],
        [-0.0728, 0.6526, 0.5215, -0.2128],
        [0.0000, 0.0720, 0.6761, 0.7106],
        [0.1809, 0.3209, 0.0247, -0.4139],
        [0.0905, 0.4609, -0.3528, 0.5128]
    ];
    for j in 0..4 {
        let s = if (0..4).map(|i| c[(i, j)] * ce[(i, j)]).sum::<f64>() < 0.0 { -1.0 } else { 1.0 };
        for i in 0..6 {
            // Rows 5 and 6 keep the DGEQRF reflectors and have no sign freedom.
            let e = if i < 4 { s * ce[(i, j)] } else { ce[(i, j)] };
            assert!((c[(i, j)] - e).abs() < 5e-4, "C({i},{j}) = {}", c[(i, j)]);
        }
    }
    assert_eq!(inul, [false, false, false, true]);
}
