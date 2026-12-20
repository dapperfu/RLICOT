//! TP-AB09JD: reference test from slicot/examples (TAB09JD.f, AB09JD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::a::ab09::{ab09jd, Ab09idSys, Ab09jdJobInv, Ab09jdWeightOp, OrdSel};
use rlicot::a::ag08::Equil;
use rlicot::types::Dico;

/// Markov parameters C A^k B, k = 0..3: invariant under the state basis, which the
/// Schur reduction fixes only up to signs / 2x2 rotations.
fn markov(a: &Mat<f64>, b: &Mat<f64>, c: &Mat<f64>) -> Vec<f64> {
    let mut x = b.clone();
    let mut out = Vec::new();
    for _ in 0..4 {
        out.push((c * &x)[(0, 0)]);
        x = a * &x;
    }
    out
}

#[test]
fn tp_ab09jd() {
    let mut a = mat![
        [-3.8637, -7.4641, -9.1416, -7.4641, -3.8637, -1.0],
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    ];
    let mut b = mat![[1.0], [0.0], [0.0], [0.0], [0.0], [0.0]];
    let mut c = mat![[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]];
    let mut d = mat![[0.0]];
    let mut av = mat![[0.2, -1.0], [1.0, 0.0]];
    let mut bv = mat![[1.0], [0.0]];
    let mut cv = mat![[-1.8, 0.0]];
    let mut dv = mat![[1.0]];
    let (mut aw, mut bw, mut cw, mut dw) =
        (Mat::<f64>::zeros(0, 0), Mat::<f64>::zeros(0, 1), Mat::<f64>::zeros(1, 0), Mat::<f64>::zeros(1, 1));
    let r = ab09jd(
        Ab09jdWeightOp::Direct, Ab09jdWeightOp::None, Ab09jdJobInv::Inversion, Dico::Continuous, Equil::Scale,
        OrdSel::Auto, 0, 0.0,
        a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(),
        Ab09idSys { a: av.as_mut(), b: bv.as_mut(), c: cv.as_mut(), d: dv.as_mut() },
        Ab09idSys { a: aw.as_mut(), b: bw.as_mut(), c: cw.as_mut(), d: dw.as_mut() },
        0.1, 1e-14,
    )
    .unwrap();
    assert_eq!(r.nr, 4);
    assert_eq!(r.iwarn, 0);
    let tol = |x: f64, e: f64, t: f64| assert!((x - e).abs() <= t * e.abs().max(1.0), "{x} vs {e}");
    for (x, e) in r.hsv.iter().zip([2.6790, 2.1589, 0.8424, 0.1929, 0.0219, 0.0011]) {
        tol(*x, e, 1e-4);
    }
    tol(d[(0, 0)], 0.0219, 1e-4);
    let ea = mat![
        [-0.2391, 0.3072, 1.1630, 1.1967],
        [-2.9709, -0.2391, 2.6270, 3.1027],
        [0.0, 0.0, -0.5137, -1.2842],
        [0.0, 0.0, 0.1519, -0.5137],
    ];
    let eb = mat![[-1.0497], [-3.7052], [0.8223], [0.7435]];
    let ec = mat![[-0.4466, 0.0143, -0.4780, -0.2013]];
    let ar = a.as_ref().submatrix(0, 0, 4, 4).to_owned();
    let br = b.as_ref().subrows(0, 4).to_owned();
    let cr = c.as_ref().subcols(0, 4).to_owned();
    // The printed 4-digit entries carry up to 5e-5 error each, amplified by A^k (|A| ~ 5).
    for (x, e) in markov(&ar, &br, &cr).into_iter().zip(markov(&ea, &eb, &ec)) {
        tol(x, e, 5e-3);
    }
    // Diagonal of the Schur form: eigenvalue real parts are basis independent.
    for i in 0..4 {
        tol(ar[(i, i)], ea[(i, i)], 1e-4);
    }
}
