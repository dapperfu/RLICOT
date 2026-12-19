//! TP-MB04VD: reference test from slicot/examples (TMB04VD.f, MB04VD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::m::mb04::{mb04ud, mb04vd, JobQz, Mb04vdMode};

fn close(x: &Mat<f64>, e: &Mat<f64>) {
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((x[(i, j)] - e[(i, j)]).abs() < 5e-5, "({i},{j}): {} vs {}", x[(i, j)], e[(i, j)]);
        }
    }
}

#[test]
fn tp_mb04vd() {
    let mut a = mat![[1.0, 0.0, -1.0, 0.0], [1.0, 1.0, 0.0, -1.0]];
    let mut e = mat![[0.0, -1.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0]];
    let mut q = Mat::<f64>::zeros(2, 2);
    let mut z = Mat::<f64>::zeros(4, 4);
    let (ranke, mut istair) = mb04ud(JobQz::Init, JobQz::Init, a.as_mut(), e.as_mut(), q.as_mut(), z.as_mut(), 0.0).unwrap();
    let r = mb04vd(Mb04vdMode::Separate, JobQz::Update, JobQz::Update, ranke, a.as_mut(), e.as_mut(), q.as_mut(), z.as_mut(), &mut istair, 0.0).unwrap();
    close(&q, &mat![[0.7071, -0.7071], [0.7071, 0.7071]]);
    close(&e, &mat![[0.0, 0.0, -1.1547, 0.8165], [0.0, 0.0, 0.0, 0.0]]);
    close(&a, &mat![[0.0, 1.7321, 0.5774, -0.4082], [0.0, 0.0, 0.0, -1.2247]]);
    close(
        &z,
        &mat![
            [0.5774, 0.8165, 0.0, 0.0],
            [0.0, 0.0, 0.8165, -0.5774],
            [0.5774, -0.4082, -0.4082, -0.5774],
            [0.5774, -0.4082, 0.4082, 0.5774]
        ],
    );
    assert_eq!(r.imuk, vec![2, 1]);
    assert_eq!(r.inuk, vec![1, 0]);
    assert_eq!(r.imuk0, vec![1]);
    assert_eq!(r.mnei, [1, 3, 1]);
}
