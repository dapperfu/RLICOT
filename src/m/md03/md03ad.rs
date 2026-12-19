//! MD03AD: Levenberg-Marquardt minimisation of a sum of squares with a
//! Cholesky or conjugate gradients solver for the step (SSS-MD03AD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlarnv::{dlarnv, Dist};
use crate::m::mb02::{mb02wd, mb02xd, Ata, Form, Mb02wdForm, Stor};
use crate::m::md03::Xinit;
use crate::n::nf01::{nf01bv, nf01bx, Jtj, Stor as JtjStor};
use crate::types::Uplo;
use faer::{ColMut, Mat, MatMut, MatRef};

/// ALG: how `(J'J + par*I) p = J'e` is solved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Md03adAlg {
    /// 'D': Cholesky factorization (MB02XD) of `J'J + par*I`, stored as
    /// `stor` in the `uplo` triangle.
    Direct(Stor, Uplo),
    /// 'I': conjugate gradients (MB02WD) on `(J'J + par*I) x`.
    Iterative,
}

/// The user routines FCN and JPJ of MD03AD. The Jacobian storage is a
/// `ldj`-by-`nc` matrix of the shape given by
/// [`jac_shape`](Md03adProblem::jac_shape) (FCN with IFLAG = 3). Problem
/// parameters (IPAR, DPAR1, DPAR2) are fields of the implementor. An `Err`
/// from `fcn` gives INFO = 1, from `jac` INFO = 2, from the JPJ methods
/// INFO = 3. A negative returned IFLAG stops MD03AD (IWARN = IFLAG).
/// The JPJ defaults treat `j` as the full `m`-by-`n` Jacobian (NF01BV, NF01BX).
pub trait Md03adProblem {
    /// FCN, IFLAG = 3: the Jacobian storage shape `(ldj, nc)`.
    fn jac_shape(&self, m: usize, n: usize) -> (usize, usize);
    /// FCN, IFLAG = 1: `e = f(x)`. Returns IFLAG.
    fn fcn(&mut self, x: &[f64], e: &mut [f64]) -> Result<i32>;
    /// FCN, IFLAG = 2: Jacobian `j` and `jte = J'e` at `x` (`e` = f(x)).
    /// Returns (IFLAG, NFEVL); NFEVL <= 0 for an analytic Jacobian.
    fn jac(&mut self, x: &[f64], e: &[f64], j: MatMut<'_, f64>, jte: &mut [f64]) -> Result<(i32, i64)>;
    /// FCN, IFLAG = 0: progress report every NPRINT iterations. Returns IFLAG.
    fn report(&mut self, _x: &[f64], _nfev: usize, _e: &[f64], _j: MatRef<'_, f64>) -> i32 {
        0
    }
    /// JPJ for ALG = 'D': the `uplo` triangle of `J'J + par*I` into `ata`
    /// (already allocated in the requested storage).
    fn jpj_direct(&mut self, uplo: Uplo, par: f64, j: MatRef<'_, f64>, ata: &mut Ata) -> Result<()> {
        let stor = match ata {
            Ata::Full(_) => JtjStor::Full,
            Ata::Packed(_) => JtjStor::Packed,
        };
        *ata = match nf01bv(stor, uplo, &[j.nrows() as i32], &[par], j)? {
            Jtj::Full(m) => Ata::Full(m),
            Jtj::Packed(p) => Ata::Packed(p),
        };
        Ok(())
    }
    /// JPJ for ALG = 'I': `x := (J'J + par*I) x`.
    fn jpj_iter(&mut self, par: f64, j: MatRef<'_, f64>, x: &mut [f64]) -> Result<()> {
        nf01bx(par, j, ColMut::from_slice_mut(x))
    }
}

/// Scalar controls of MD03AD. `tol < 0` selects `sqrt(eps)`; `cgtol` is
/// used as in the Fortran (CG tolerance `cgtol * ||J'e||`, MB02WD default
/// when that is not positive).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Md03adOptions {
    pub itmax: usize,
    pub nprint: usize,
    pub tol: f64,
    pub cgtol: f64,
}

/// Results of MD03AD (NFEV, NJEV, IWARN and DWORK(2:5)).
#[derive(Debug, Clone, PartialEq)]
pub struct Md03adResult {
    pub nfev: usize,
    pub njev: usize,
    /// Final residual norm ||e||_2 (DWORK(2)).
    pub fnorm: f64,
    /// Levenberg-Marquardt iterations (DWORK(3)).
    pub iter: usize,
    /// Total conjugate gradients iterations (DWORK(4); 0 for Direct).
    pub itercg: usize,
    /// Final Levenberg factor (DWORK(5)).
    pub par: f64,
    /// IWARN: 0..4 as documented, or the negative user IFLAG.
    pub iwarn: i32,
}

/// MD03AD: minimise `sum e_i(x)^2` over `x` (length `n <= m`) by a
/// Levenberg-Marquardt method; `x` is the initial point for
/// `Xinit::Given` and the solution on exit.
///
/// Purpose: SLICOT LM driver with structured J'J products supplied by the user.
/// Rationale: A trait replaces the FCN/JPJ externals with their IPAR/DPAR/workspace.
/// Reference: Req: SSS-MD03AD, plans/20261218_173616_complete-slicot-port.md
pub fn md03ad<P: Md03adProblem>(
    xinit: Xinit,
    alg: Md03adAlg,
    prob: &mut P,
    m: usize,
    opt: Md03adOptions,
    x: &mut [f64],
) -> Result<Md03adResult> {
    const FACTOR: f64 = 100.0;
    const MARQF: f64 = 4.0;
    const MINIMP: f64 = 0.125;
    const PARMAX: f64 = 1e20;
    let n = x.len();
    if n > m {
        return Err(Error::IllegalArgument("N"));
    }
    let mut res = Md03adResult { nfev: 0, njev: 0, fnorm: 0.0, iter: 0, itercg: 0, par: 0.0, iwarn: 0 };
    if n == 0 || opt.itmax == 0 {
        return Ok(res);
    }
    let (ldj, nc) = prob.jac_shape(m, n);
    let epsmch = dlamch(Mach::Eps);
    let sqreps = epsmch.sqrt();
    let toldef = if opt.tol < 0.0 { sqreps } else { opt.tol };
    let gsmin = FACTOR * epsmch;
    let smlnum = dlamch(Mach::SafeMin) / dlamch(Mach::Precision);
    let bignum = 1.0 / smlnum;
    if let Xinit::Random(s) = xinit {
        let mut seed = [s[0] % 4096, s[1] % 4096, s[2] % 4096, (2 * s[3] + 1) % 4096];
        dlarnv(Dist::Uniform11, &mut seed, x)?;
    }

    let fcn_err = |_| Error::Computation { info: 1, reason: "FCN returned INFO <> 0 for IFLAG = 1" };
    let jac_err = |_| Error::Computation { info: 2, reason: "FCN returned INFO <> 0 for IFLAG = 2" };
    let sol_err = |_| Error::Computation { info: 3, reason: "MB02XD, MB02WD or JPJ failed" };
    let nrm2 = |v: &[f64]| v.iter().map(|t| t * t).sum::<f64>().sqrt();

    let mut e = vec![0.0; m];
    let mut j = Mat::<f64>::zeros(ldj, nc);
    let mut jte = vec![0.0; n];
    let mut p = vec![0.0; n];
    let mut xt = vec![0.0; n];
    let mut iflag = prob.fcn(x, &mut e).map_err(fcn_err)?;
    res.nfev = 1;
    let mut fnorm = nrm2(&e);
    let mut actred = 0.0;
    let mut iwarnl = 0;
    let mut iwarn = 0;
    let mut par = 0.0;
    let mut iter = 0usize;

    'outer: {
        if iflag < 0 || fnorm == 0.0 {
            break 'outer;
        }
        loop {
            iter += 1;
            let (fl, nfevl) = prob.jac(x, &e, j.as_mut(), &mut jte).map_err(jac_err)?;
            iflag = fl;
            let gnorm = nrm2(&jte);
            if nfevl > 0 {
                res.nfev += nfevl as usize;
            }
            res.njev += 1;
            if gnorm <= gsmin {
                iwarn = 3;
            }
            if iwarn != 0 {
                break 'outer;
            }
            if iter == 1 {
                par = gnorm.min(PARMAX.sqrt());
            }
            if iflag < 0 {
                break 'outer;
            }
            if opt.nprint > 0 && (iter - 1) % opt.nprint == 0 {
                iflag = prob.report(x, res.nfev, &e, j.as_ref());
                if iflag < 0 {
                    break 'outer;
                }
            }
            loop {
                // Solve (J'J + PAR*I) p = J'e.
                match alg {
                    Md03adAlg::Direct(stor, uplo) => {
                        p.copy_from_slice(&jte);
                        let jr = j.as_ref();
                        let mut f = |u: Uplo, ata: &mut Ata| -> std::result::Result<(), i32> {
                            prob.jpj_direct(u, par, jr, ata).map_err(|_| 1)
                        };
                        mb02xd(Form::Function(&mut f), stor, uplo, MatMut::from_column_major_slice_mut(&mut p, n, 1))
                            .map_err(sol_err)?;
                    }
                    Md03adAlg::Iterative => {
                        let jr = j.as_ref();
                        let mut f = |v: &mut [f64]| -> std::result::Result<(), i32> {
                            prob.jpj_iter(par, jr, v).map_err(|_| 1)
                        };
                        let r = mb02wd(Mb02wdForm::Function(&mut f), 3 * n, &jte, &mut p, opt.cgtol * gnorm)
                            .map_err(sol_err)?;
                        res.itercg += r.iterations;
                        iwarn = r.iwarn;
                        iwarnl = iwarnl.max(2 * iwarn);
                    }
                }
                for i in 0..n {
                    xt[i] = x[i] - p[i];
                }
                iflag = prob.fcn(&xt, &mut e).map_err(fcn_err)?;
                res.nfev += 1;
                if iflag < 0 {
                    break 'outer;
                }
                let fnorm1 = nrm2(&e);
                let grow = |par: f64| {
                    if par > PARMAX {
                        if par / MARQF <= bignum {
                            par * MARQF
                        } else {
                            par
                        }
                    } else {
                        par * MARQF
                    }
                };
                if fnorm < fnorm1 {
                    actred = 1.0;
                    par = grow(par);
                } else {
                    actred = 1.0 - (fnorm1 / fnorm).powi(2);
                    let pj: f64 = p.iter().zip(&jte).map(|(a, b)| a * b).sum();
                    if (fnorm - fnorm1) * (fnorm + fnorm1) < MINIMP * pj {
                        par = grow(par);
                    } else {
                        par = (par / MARQF).max(smlnum);
                    }
                    x.copy_from_slice(&xt);
                    fnorm = fnorm1;
                }
                if actred <= toldef || iter > opt.itmax || par > PARMAX {
                    break 'outer;
                }
                if actred <= epsmch {
                    iwarn = 4;
                    break 'outer;
                }
                if fnorm >= fnorm1 {
                    break;
                }
            }
        }
    }

    if actred > toldef {
        iwarn = 1;
    }
    if iwarnl != 0 {
        iwarn = 2;
    }
    if iflag < 0 {
        iwarn = iflag;
    }
    if opt.nprint > 0 {
        let fl = prob.report(x, res.nfev, &e, j.as_ref());
        if fl < 0 {
            iwarn = fl;
        }
    }
    res.fnorm = fnorm;
    res.iter = iter;
    res.par = par;
    res.iwarn = iwarn;
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Linear least squares e = A x - b with an exact solution.
    struct Lin;
    const A: [[f64; 2]; 3] = [[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]];
    impl Md03adProblem for Lin {
        fn jac_shape(&self, m: usize, n: usize) -> (usize, usize) {
            (m, n)
        }
        fn fcn(&mut self, x: &[f64], e: &mut [f64]) -> Result<i32> {
            let b = [1.0, 4.0, 3.0];
            for i in 0..3 {
                e[i] = A[i][0] * x[0] + A[i][1] * x[1] - b[i];
            }
            Ok(0)
        }
        fn jac(&mut self, _x: &[f64], e: &[f64], mut j: MatMut<'_, f64>, jte: &mut [f64]) -> Result<(i32, i64)> {
            for i in 0..3 {
                for k in 0..2 {
                    j[(i, k)] = A[i][k];
                }
            }
            for k in 0..2 {
                jte[k] = (0..3).map(|i| A[i][k] * e[i]).sum();
            }
            Ok((0, 0))
        }
    }

    #[test]
    fn linear_problem_all_solvers() {
        let opt = Md03adOptions { itmax: 200, nprint: 0, tol: -1.0, cgtol: -1.0 };
        for alg in [
            Md03adAlg::Direct(Stor::Full, Uplo::Upper),
            Md03adAlg::Direct(Stor::Packed, Uplo::Lower),
            Md03adAlg::Iterative,
        ] {
            let mut x = [0.0, 0.0];
            let r = md03ad(Xinit::Given, alg, &mut Lin, 3, opt, &mut x).unwrap();
            assert!(r.fnorm < 1e-6, "{alg:?}: {r:?}");
            assert!((x[0] - 1.0).abs() < 1e-6 && (x[1] - 2.0).abs() < 1e-6);
        }
    }

    #[test]
    fn quick_return_and_bad_n() {
        let opt = Md03adOptions { itmax: 0, nprint: 0, tol: -1.0, cgtol: -1.0 };
        let mut x = [0.0, 0.0];
        let r = md03ad(Xinit::Given, Md03adAlg::Iterative, &mut Lin, 3, opt, &mut x).unwrap();
        assert_eq!((r.nfev, r.iter), (0, 0));
        assert!(md03ad(Xinit::Given, Md03adAlg::Iterative, &mut Lin, 1, opt, &mut x).is_err());
    }
}
