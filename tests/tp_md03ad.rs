//! TP-MD03AD: reference test from slicot/examples (TMD03AD.f with the
//! MD03AF problem, MD03AD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::MatMut;
use rlicot::error::Result;
use rlicot::m::mb02::Stor;
use rlicot::m::md03::{md03ad, Md03adAlg, Md03adOptions, Md03adProblem, Xinit};
use rlicot::types::Uplo;

/// MD03AF: the MINPACK LMDER example (15 functions, 3 variables).
struct Md03af;

const Y: [f64; 15] = [
    0.14, 0.18, 0.22, 0.25, 0.29, 0.32, 0.35, 0.39, 0.37, 0.58, 0.73, 0.96, 1.34, 2.1, 4.39,
];

fn t(i: usize) -> (f64, f64, f64) {
    let t1 = (i + 1) as f64;
    let t2 = (15 - i) as f64;
    (t1, t2, if i + 1 > 8 { t2 } else { t1 })
}

impl Md03adProblem for Md03af {
    fn jac_shape(&self, m: usize, n: usize) -> (usize, usize) {
        (m, n)
    }
    fn fcn(&mut self, x: &[f64], e: &mut [f64]) -> Result<i32> {
        for i in 0..15 {
            let (t1, t2, t3) = t(i);
            e[i] = Y[i] - (x[0] + t1 / (x[1] * t2 + x[2] * t3));
        }
        Ok(0)
    }
    fn jac(&mut self, x: &[f64], e: &[f64], mut j: MatMut<'_, f64>, jte: &mut [f64]) -> Result<(i32, i64)> {
        for i in 0..15 {
            let (t1, t2, t3) = t(i);
            let t4 = (x[1] * t2 + x[2] * t3).powi(2);
            j[(i, 0)] = -1.0;
            j[(i, 1)] = t1 * t2 / t4;
            j[(i, 2)] = t1 * t3 / t4;
        }
        for k in 0..3 {
            jte[k] = (0..15).map(|i| j[(i, k)] * e[i]).sum();
        }
        Ok((0, 0))
    }
}

#[test]
fn tp_md03ad() {
    // 15 3 100 0 -1. -1. G D F U ; x = 1 1 1
    let opt = Md03adOptions { itmax: 100, nprint: 0, tol: -1.0, cgtol: -1.0 };
    let mut x = [1.0, 1.0, 1.0];
    let r = md03ad(
        Xinit::Given,
        Md03adAlg::Direct(Stor::Full, Uplo::Upper),
        &mut Md03af,
        15,
        opt,
        &mut x,
    )
    .unwrap();
    assert_eq!(r.iwarn, 0);
    assert!((r.fnorm - 0.9063596e-1).abs() <= 5e-8, "{}", r.fnorm);
    assert_eq!((r.nfev, r.njev), (13, 12));
    for (g, e) in x.iter().zip([0.0824, 1.1330, 2.3437]) {
        assert!((g - e).abs() <= 5e-5, "{g} vs {e}");
    }
}
