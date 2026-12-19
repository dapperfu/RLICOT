//! TG01JD: irreducible descriptor representation (SSS-TG01JD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::m::ma02::ma02cd;
use crate::t::tb01::{tb01xd, JobD};
use crate::t::tg01::{tg01ad, BalanceJob};
use crate::t::tg01::{tg01hx, Accumulate};
use faer::{Mat, MatMut};

/// Which uncontrollable/unobservable parts TG01JD removes (Fortran JOB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrredJob {
    /// 'I': remove both uncontrollable and unobservable eigenvalues.
    Irreducible,
    /// 'C': remove uncontrollable eigenvalues only.
    Controllable,
    /// 'O': remove unobservable eigenvalues only.
    Observable,
}

/// Which eigenvalues are considered (Fortran SYSTYP).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SysType {
    /// 'R': finite and infinite.
    Rational,
    /// 'S': finite only (proper/standard part).
    Standard,
    /// 'P': infinite only (polynomial part).
    Polynomial,
}

/// Result of [`tg01jd`].
#[derive(Debug, Clone, PartialEq)]
pub struct Tg01jd {
    /// NR: order of the reduced system.
    pub nr: usize,
    /// INFRED(1..4): order reductions of the four phases; -1 if a phase
    /// was not performed.
    pub infred: [i64; 4],
    /// INFRED(5): subdiagonals of Ar.
    pub lba: usize,
    /// INFRED(6): subdiagonals of Er.
    pub lbe: usize,
    /// INFRED(7): blocks of the last staircase form computed.
    pub nblck: usize,
}

fn sub_band(nblck: usize, rtau: &[usize]) -> usize {
    match nblck {
        0 => 0,
        1 => rtau[0] - 1,
        _ => rtau[0] + rtau[1] - 1,
    }
}

/// TG01JD: find a reduced (irreducible / controllable / observable) descriptor
/// representation (Ar-lambda*Er, Br, Cr) of (A-lambda*E, B, C), with `a`, `e`
/// N-by-N, `b` N-by-M, `c` P-by-N. On exit the leading NR-by-NR, NR-by-M and
/// P-by-NR parts of `a`, `e`, `b`, `c` hold the reduced system; with `equil`
/// the system is first scaled by TG01AD. `tol < 1` is the rank tolerance
/// (`<= 0` selects a default). `restore` selects the Fortran large-workspace
/// behaviour (LSPACE): a phase that removes nothing leaves its input unchanged;
/// otherwise every performed phase applies its transformations and reports
/// its (possibly zero) reduction, as with minimal LDWORK.
///
/// Purpose: Port of SLICOT TG01JD.
/// Rationale: The four phases are run on dual systems via TB01XD/MA02CD exactly
/// as in the Fortran; a phase that removes nothing restores its input (LSPACE).
/// Reference: Req: SSS-TG01JD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn tg01jd(
    job: IrredJob,
    systyp: SysType,
    equil: bool,
    mut a: MatMut<'_, f64>,
    mut e: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    tol: f64,
    restore: bool,
) -> Result<Tg01jd> {
    let n = a.nrows();
    let (m, p) = (b.ncols(), c.nrows());
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if e.nrows() != n || e.ncols() != n {
        return Err(Error::IllegalArgument("E"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if tol >= 1.0 {
        return Err(Error::IllegalArgument("TOL"));
    }
    let mut out = Tg01jd { nr: 0, infred: [-1; 4], lba: 0, lbe: 0, nblck: 0 };
    let mx = m.max(p);
    if n.max(mx) == 0 {
        return Ok(out);
    }
    let ljobc = job != IrredJob::Observable;
    let ljobo = job != IrredJob::Controllable;
    let lsyss = systyp != SysType::Polynomial;
    let lsysp = systyp != SysType::Standard;
    if equil {
        tg01ad(BalanceJob::All, 0.0, a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut())?;
    }
    // Working copies: B is N-by-max(M,P), C is max(M,P)-by-N (dual storage).
    let mut wa = a.to_owned();
    let mut we = e.to_owned();
    let mut wb = Mat::<f64>::zeros(n, mx);
    let mut wc = Mat::<f64>::zeros(mx, n);
    wb.as_mut().submatrix_mut(0, 0, n, m).copy_from(b.as_ref());
    wc.as_mut().submatrix_mut(0, 0, p, n).copy_from(c.as_ref());

    let mut lba = n.saturating_sub(1);
    let mut lbe = lba;
    let mut nc = n;
    // (phase index, run, inputs-in-B, outputs-in-C, finite?)
    let phases = [
        (0, ljobc && lsyss, m, p, true),
        (1, ljobc && lsysp, m, p, false),
        (2, ljobo && lsyss, p, m, true),
        (3, ljobo && lsysp, p, m, false),
    ];
    let dual = |wa: &mut Mat<f64>, we: &mut Mat<f64>, wb: &mut Mat<f64>, wc: &mut Mat<f64>,
                nc: usize, mi: usize, po: usize, lba: usize, lbe: usize| -> Result<()> {
        let ku = nc.saturating_sub(1);
        let mut d = Mat::<f64>::zeros(0, 0);
        tb01xd(
            JobD::ZeroD, mi, po, lba, ku,
            wa.as_mut().submatrix_mut(0, 0, nc, nc),
            wb.as_mut().submatrix_mut(0, 0, nc, mx),
            wc.as_mut().submatrix_mut(0, 0, mx, nc),
            d.as_mut(),
        )?;
        ma02cd(lbe, ku, we.as_mut().submatrix_mut(0, 0, nc, nc))
    };
    for (idx, run, mi, po, finite) in phases {
        if idx == 2 && ljobo {
            dual(&mut wa, &mut we, &mut wb, &mut wc, nc, m, p, lba, lbe)?;
        }
        if run {
            let (sa, se, sb, sc) = (wa.clone(), we.clone(), wb.clone(), wc.clone());
            let (wa_, we_) = (wa.as_mut().submatrix_mut(0, 0, nc, nc), we.as_mut().submatrix_mut(0, 0, nc, nc));
            let (pa, pe, lb) = if finite { (wa_, we_, lbe) } else { (we_, wa_, lba) };
            let r = tg01hx(
                Accumulate::No, Accumulate::No, nc, lb, pa, pe,
                wb.as_mut().submatrix_mut(0, 0, nc, mi),
                wc.as_mut().submatrix_mut(0, 0, po, nc),
                None, None, tol,
            )?;
            if r.nr < nc || !restore {
                let band = sub_band(r.nrblck, &r.rtau);
                if finite {
                    lba = band;
                    lbe = 0;
                } else {
                    lbe = band;
                    lba = 0;
                }
                out.infred[idx] = (nc - r.nr) as i64;
                out.nblck = r.nrblck;
                nc = r.nr;
            } else {
                wa = sa;
                we = se;
                wb = sb;
                wc = sc;
            }
        }
        if idx == 3 && ljobo {
            dual(&mut wa, &mut we, &mut wb, &mut wc, nc, p, m, lba, lbe)?;
        }
    }
    a.as_mut().submatrix_mut(0, 0, nc, nc).copy_from(wa.as_ref().submatrix(0, 0, nc, nc));
    e.as_mut().submatrix_mut(0, 0, nc, nc).copy_from(we.as_ref().submatrix(0, 0, nc, nc));
    b.as_mut().submatrix_mut(0, 0, nc, m).copy_from(wb.as_ref().submatrix(0, 0, nc, m));
    c.as_mut().submatrix_mut(0, 0, p, nc).copy_from(wc.as_ref().submatrix(0, 0, p, nc));
    out.nr = nc;
    out.lba = lba;
    out.lbe = lbe;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn removes_uncontrollable_state() {
        // x2 is decoupled from the input.
        let mut a = mat![[-1.0, 0.0], [0.0, -2.0]];
        let mut e = Mat::<f64>::identity(2, 2);
        let mut b = mat![[1.0], [0.0]];
        let mut c = mat![[1.0, 1.0]];
        let r = tg01jd(IrredJob::Controllable, SysType::Standard, false,
                       a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), 0.0, true).unwrap();
        assert_eq!(r.nr, 1);
        assert_eq!(r.infred, [1, -1, -1, -1]);
        assert!((a[(0, 0)] / e[(0, 0)] + 1.0).abs() < 1e-12);
    }

    #[test]
    fn rejects_bad_tol() {
        let mut a = Mat::<f64>::zeros(1, 1);
        let mut e = Mat::<f64>::identity(1, 1);
        let mut b = Mat::<f64>::zeros(1, 1);
        let mut c = Mat::<f64>::zeros(1, 1);
        assert!(tg01jd(IrredJob::Irreducible, SysType::Rational, false,
                       a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), 1.0, true).is_err());
    }
}
