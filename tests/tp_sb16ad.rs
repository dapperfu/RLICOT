//! TP-SB16AD: reference test from slicot/examples (TSB16AD.f, SB16AD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::a::ab09::{OrdSel, ReductionJob};
use rlicot::s::sb16::{sb16ad, Sb16ayGrammian, Sb16ayWeight};
use rlicot::types::Dico;

#[test]
fn tp_sb16ad() {
    let mut a = mat![[-1.0, 0.0, 4.0], [0.0, 2.0, 0.0], [0.0, 0.0, -3.0]];
    let mut b = mat![[1.0], [1.0], [1.0]];
    let mut c = mat![[1.0, 1.0, 1.0]];
    let d = mat![[0.0]];
    let mut ac = mat![[-26.4, 6.4023, 4.3868], [32.0, 0.0, 0.0], [0.0, 8.0, 0.0]];
    let mut bc = mat![[-16.0], [0.0], [0.0]];
    let mut cc = mat![[9.2994, 1.1624, 0.1090]];
    let mut dc = Mat::<f64>::zeros(1, 1);
    let r = sb16ad(
        Dico::Continuous,
        Sb16ayGrammian::Standard,
        Sb16ayGrammian::Standard,
        ReductionJob::BtaFree,
        Sb16ayWeight::Input,
        false,
        OrdSel::Fixed,
        2,
        0.0,
        a.as_mut(),
        b.as_mut(),
        c.as_mut(),
        d.as_ref(),
        ac.as_mut(),
        bc.as_mut(),
        cc.as_mut(),
        dc.as_mut(),
        0.1,
        0.0,
    )
    .unwrap();
    assert_eq!((r.ncr, r.iwarn), (2, 0));
    let tol = 5.1e-5;
    for (x, e) in r.hsvc.iter().zip([3.8253, 0.2005]) {
        assert!((x - e).abs() < tol, "hsvc {x} {e}");
    }
    let acr = [[9.19, 0.0], [0.0, -34.5297]];
    let bcr = [-11.9593, 86.3137];
    let ccr = [2.8955, -1.3566];
    // The balancing-free basis is fixed only up to the sign of each state
    // (QR/SVD sign choices may differ from reference LAPACK), so compare
    // diag(s)*(Ac, Bc, Cc) with s taken from Cc.
    let s: Vec<f64> = (0..2).map(|i| if cc[(0, i)] * ccr[i] < 0.0 { -1.0 } else { 1.0 }).collect();
    for i in 0..2 {
        for j in 0..2 {
            assert!((s[i] * s[j] * ac[(i, j)] - acr[i][j]).abs() < tol, "Ac({i},{j}) {}", ac[(i, j)]);
        }
        assert!((s[i] * bc[(i, 0)] - bcr[i]).abs() < tol, "Bc({i}) {}", bc[(i, 0)]);
        assert!((s[i] * cc[(0, i)] - ccr[i]).abs() < tol, "Cc({i}) {}", cc[(0, i)]);
    }
    assert!(dc[(0, 0)].abs() < tol);
}
