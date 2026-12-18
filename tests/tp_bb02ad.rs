//! TP-BB02AD: reference test from slicot/examples (TBB02AD.f, BB02AD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::Mat;
use rlicot::b::bb02::{bb02ad, Bb02Def, SymStore};
use std::path::Path;

fn close(a: &Mat<f64>, e: &[&[f64]]) {
    for (i, row) in e.iter().enumerate() {
        for (j, v) in row.iter().enumerate() {
            assert!((a[(i, j)] - v).abs() < 5e-5, "({i},{j}) {} vs {v}", a[(i, j)]);
        }
    }
}

#[test]
fn tp_bb02ad() {
    // BB02AD.dat: DEF = N, NR = 2 3, BPAR = T T T F F T T, DPAR = .1234, IPAR none.
    let bpar = [true, true, true, false, false, true, true];
    let mut dpar = [0.1234, 0.0, 0.0, 0.0];
    let mut ipar = [0; 3];
    let o = bb02ad(Bb02Def::NoDefault, (2, 3), &mut dpar, &mut ipar, &bpar, Path::new(".")).unwrap();
    assert_eq!(o.chpar, "increasingly bad scaled system as eps -> oo");
    assert_eq!((o.n, o.m, o.p), (2, 1, 2));
    close(&o.a, &[&[0.0, 0.1234], &[0.0, 0.0]]);
    assert!(o.vec[4] && !o.vec[5]);
    close(&o.b, &[&[0.0], &[1.0]]);
    close(&o.q.to_full(2), &[&[1.0, 0.0], &[0.0, 1.0]]);
    assert_eq!(o.r, SymStore::PackedUpper(vec![1.0]));
    close(o.s.as_ref().unwrap(), &[&[0.0], &[0.0]]);
    close(o.x.as_ref().unwrap(), &[&[1.0, 0.0], &[0.0, 1.0152]]);
}
