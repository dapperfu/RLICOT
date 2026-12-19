//! TP-MB02GD: reference test from slicot/examples (TMB02GD.f, MB02GD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};

use rlicot::m::mb02::{mb02gd, Mb02gdState, Struct, TypeT};

#[test]
fn tp_mb02gd() {
    let (k, n, nl) = (2, 4, 2);
    let mut t = mat![[3.0, 1.0, 0.1, 0.4, 0.2, 0.0], [0.0, 4.0, 0.1, 0.1, 0.05, 0.2]];
    let sizr = nl * k + 1;
    let mut rb = Mat::<f64>::zeros(sizr, n * k);
    let mut st = Mb02gdState::default();
    mb02gd(TypeT::Row, Struct::Triangular, k, n, nl, 0, n, t.as_mut(), rb.as_mut(), &mut st).unwrap();
    let expected = [
        [0.0000, 0.0000, 0.0000, 0.0000, 0.1155, 0.1044, 0.1156, 0.1051],
        [0.0000, 0.0000, 0.0000, 0.2309, -0.0087, 0.2290, -0.0084, 0.2302],
        [0.0000, 0.0000, 0.0577, -0.0174, 0.0541, -0.0151, 0.0544, -0.0159],
        [0.0000, 0.5774, 0.0348, 0.5704, 0.0222, 0.5725, 0.0223, 0.5724],
        [1.7321, 1.9149, 1.7307, 1.9029, 1.7272, 1.8996, 1.7272, 1.8995],
    ];
    for i in 0..sizr {
        for j in 0..n * k {
            assert!((rb[(i, j)] - expected[i][j]).abs() < 5e-5, "({i},{j}) {}", rb[(i, j)]);
        }
    }
}
