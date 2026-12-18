//! TP-BB01AD: reference test from slicot/examples (TBB01AD.f, BB01AD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{Mat, mat};
use rlicot::b::bb01::{Bb01adDef, Bb01adForm, SymMat, SymStorage, bb01ad};

fn close(a: &Mat<f64>, e: &Mat<f64>) {
    assert_eq!((a.nrows(), a.ncols()), (e.nrows(), e.ncols()));
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((a[(i, j)] - e[(i, j)]).abs() < 5e-5, "({i},{j}): {}", a[(i, j)]);
        }
    }
}

/// BB01AD.dat: DEF = 'N', NR = (2,3), BPAR = T T T F F T, DPAR(1) = .1234.
#[test]
fn tp_bb01ad() {
    let form = Bb01adForm {
        g_unfactored: true,
        g_storage: SymStorage::Full,
        q_unfactored: false,
        q_storage: SymStorage::PackedUpper,
    };
    let mut dpar = [0.1234, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let mut ipar = [0; 3];
    let e = bb01ad(Bb01adDef::NonDefault, [2, 3], &mut dpar, &mut ipar, form, None).unwrap();
    assert_eq!(e.note, "Kenney/Laub/Wette 1989, Ex.2: ARE ill conditioned for EPS -> oo");
    assert_eq!((e.n, e.m, e.p), (2, 1, 2));
    close(&e.a, &mat![[0.0, 0.1234], [0.0, 0.0]]);
    assert!(e.b.is_none());
    close(e.c.as_ref().unwrap(), &mat![[1.0, 0.0], [0.0, 1.0]]);
    let SymMat::Full(g) = &e.g else { panic!("G not full") };
    close(g, &mat![[0.0, 0.0], [0.0, 1.0]]);
    let SymMat::Packed(w) = &e.q else { panic!("W not packed") };
    assert_eq!(w.len(), 3);
    let wf = Mat::from_fn(2, 2, |i, j| w[i.min(j) + i.max(j) * (i.max(j) + 1) / 2]);
    close(&wf, &mat![[1.0, 0.0], [0.0, 1.0]]);
    close(e.x.as_ref().unwrap(), &mat![[9.0486, 1.0], [1.0, 1.1166]]);
}
