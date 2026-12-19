//! TP-MD03BD: reference test from slicot/examples (TMD03BD.f, MD03BD.dat/.res),
//! with the example's FCN, QRFACT and LMPARM (MD03BF, MD03BA, MD03BB).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{MatMut, MatRef};
use rlicot::error::Result;
use rlicot::m::mb02::RankCond;
use rlicot::m::md03::{md03ba, md03bb, md03bd, md03bf, Md03Cond, Md03Scale, Md03bdOptions, Md03bdProblem, Xinit};

/// The TMD03BD problem: FCN = MD03BF, QRFACT = MD03BA, LMPARM = MD03BB.
struct Example;

impl Md03bdProblem for Example {
    fn jac_shape(&self, m: usize, n: usize) -> (usize, usize) {
        (m, n)
    }
    fn fcn(&mut self, x: &[f64], e: &mut [f64]) -> Result<i32> {
        md03bf(1, e.len(), x.len(), x, e, MatMut::from_column_major_slice_mut(&mut [], 0, 0))?;
        Ok(0)
    }
    fn jac(&mut self, x: &[f64], e: &[f64], j: MatMut<'_, f64>) -> Result<(i32, usize)> {
        let mut ec = e.to_vec();
        md03bf(2, e.len(), x.len(), x, &mut ec, j)?;
        Ok((0, 0))
    }
    fn report(&mut self, _x: &[f64], _nfev: usize, _e: &[f64], _j: MatRef<'_, f64>) -> i32 {
        0
    }
    fn qrfact(&mut self, fnorm: f64, mut j: MatMut<'_, f64>, e: &mut [f64], jnorms: &mut [f64], ipvt: &mut [usize]) -> Result<f64> {
        let n = j.ncols();
        let mut ec = faer::Col::<f64>::from_fn(e.len(), |i| e[i]);
        let o = md03ba(fnorm, j.as_ref(), ec.as_mut())?;
        for i in 0..e.len() {
            e[i] = ec[i];
        }
        j.as_mut().submatrix_mut(0, 0, n, n).copy_from(&o.r);
        jnorms.copy_from_slice(&o.jnorms);
        for k in 0..n {
            ipvt[k] = o.ipvt[k] + 1;
        }
        Ok(o.gnorm)
    }
    fn lmparm(
        &mut self,
        cond: Md03Cond,
        j: MatMut<'_, f64>,
        ipvt: &[usize],
        diag: &[f64],
        qtb: &[f64],
        delta: f64,
        par: &mut f64,
        ranks: &mut Vec<usize>,
        x: &mut [f64],
        rx: &mut [f64],
        tol: f64,
    ) -> Result<()> {
        let n = j.ncols();
        let c = match cond {
            Md03Cond::Estimate => RankCond::Estimate,
            Md03Cond::NoEstimate => RankCond::ZeroDiagonal,
        };
        let p0: Vec<usize> = ipvt.iter().map(|&v| v - 1).collect();
        let o = md03bb(c, j.subrows_mut(0, n), &p0, diag, &qtb[..n], delta, *par, tol)?;
        *par = o.par;
        *ranks = vec![o.rank];
        x.copy_from_slice(&o.x);
        rx.copy_from_slice(&o.rx);
        Ok(())
    }
}

#[test]
fn tp_md03bd() {
    // M N ITMAX FACTOR NPRINT FTOL XTOL GTOL TOL XINIT SCALE COND = 15 3 100 1e2 0 -1 -1 -1 -1 G I E
    let opt = Md03bdOptions { itmax: 100, factor: 100.0, nprint: 0, ftol: -1.0, xtol: -1.0, gtol: -1.0, tol: -1.0 };
    let mut x = vec![1.0, 1.0, 1.0];
    let mut diag = vec![0.0; 3];
    let r = md03bd(Xinit::Given, Md03Scale::Internal, Md03Cond::Estimate, &mut Example, 15, opt, &mut x, &mut diag).unwrap();
    assert_eq!(r.iwarn, 1);
    assert!((r.fnorm - 0.9063596e-1).abs() < 5e-8, "fnorm {}", r.fnorm);
    assert_eq!((r.nfev, r.njev), (6, 5));
    for (v, e) in x.iter().zip([0.0824, 1.1330, 2.3437]) {
        assert!((v - e).abs() < 5e-5, "{x:?}");
    }
}
