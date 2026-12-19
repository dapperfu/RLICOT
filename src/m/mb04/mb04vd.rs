//! MB04VD: upper block triangular form of a rectangular pencil `s*E - A`
//! with `E` in column echelon form (Kronecker structure, SSS-MB04VD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dlange::{dlange, Norm};
use crate::m::mb04::{mb04tt, mb04ty, mb04vx, JobQz};
use faer::MatMut;

/// Structure computed by MB04VD (Fortran MODE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mb04vdMode {
    /// 'B': basic reduction to `s*E(eps,inf)-A(eps,inf)` and `s*E(r)-A(r)`.
    Basic,
    /// 'T': basic reduction plus triangularization of the full rank blocks.
    Triangular,
    /// 'S': further separation of `s*E(eps,inf)-A(eps,inf)` into
    /// `s*E(eps)-A(eps)` and `s*E(inf)-A(inf)`.
    Separate,
}

/// Output of [`mb04vd`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mb04vd {
    /// Column dimensions mu(1..NBLCKS) of the full column rank blocks.
    pub imuk: Vec<usize>,
    /// Row dimensions nu(1..NBLCKS) of the full row rank blocks.
    pub inuk: Vec<usize>,
    /// Orders mu0(1..NBLCKI) of the diagonal blocks of `s*E(inf)-A(inf)` (mode `Separate` only).
    pub imuk0: Vec<usize>,
    /// Fortran MNEI: row and column dimension of the eps part and the order of the inf part.
    pub mnei: [usize; 3],
}

/// `Some(m)` when the transformation matrix is referenced.
fn opt<'a>(on: bool, m: &'a mut MatMut<'_, f64>) -> Option<MatMut<'a, f64>> {
    if on { Some(m.as_mut()) } else { None }
}

/// MB04VD: reduce the m x n pencil `s*E - A` (with `E` in column echelon form
/// of rank `ranke`, described by `istair`, e.g. from MB04UD) to the
/// staircase form of Beelen's algorithm, applying row transformations to `q`
/// (m x m) and column transformations to `z` (n x n) as `jobq`, `jobz` say.
/// `tol <= 0` uses `eps * max(max|A|, max|E|)`. `istair` is destroyed.
///
/// Purpose: Kronecker structure of a singular pencil.
/// Rationale: Faithful port of the MB04TT / MB04TY / MB04VX sequence.
/// Assumptions: `istair` has length m with 1-based column numbers (`+j` corner, `-j` not).
/// Constraints: Errors `Computation(1|2)` from the triangularization phase (MB04TY).
/// Reference: Req: SSS-MB04VD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn mb04vd(
    mode: Mb04vdMode,
    jobq: JobQz,
    jobz: JobQz,
    ranke: usize,
    mut a: MatMut<'_, f64>,
    mut e: MatMut<'_, f64>,
    mut q: MatMut<'_, f64>,
    mut z: MatMut<'_, f64>,
    istair: &mut [isize],
    tol: f64,
) -> Result<Mb04vd> {
    let (m, n) = a.shape();
    let updatq = jobq != JobQz::None;
    let updatz = jobz != JobQz::None;
    if e.shape() != (m, n) {
        return Err(Error::IllegalArgument("E"));
    }
    if updatq && q.shape() != (m, m) {
        return Err(Error::IllegalArgument("Q"));
    }
    if updatz && z.shape() != (n, n) {
        return Err(Error::IllegalArgument("Z"));
    }
    if istair.len() < m {
        return Err(Error::IllegalArgument("ISTAIR"));
    }
    if jobq == JobQz::Init {
        q.fill(0.0);
        q.as_mut().diagonal_mut().fill(1.0);
    }
    if jobz == JobQz::Init {
        z.fill(0.0);
        z.as_mut().diagonal_mut().fill(1.0);
    }
    let mut out = Mb04vd { imuk: vec![], inuk: vec![], imuk0: vec![], mnei: [0; 3] };
    if n == 0 {
        return Ok(out);
    }
    if m == 0 {
        out.imuk = vec![1; n];
        out.inuk = vec![0; n];
        out.mnei = [0, n, 0];
        return Ok(out);
    }
    let mut toler = tol;
    if toler <= 0.0 {
        toler = EPS * dlange(Norm::Max, a.as_ref()).max(dlange(Norm::Max, e.as_ref()));
    }
    // 0-based first row / column of the current Aj; Fortran IFIRA - 1, IFICA - 1.
    let (mut ifira, mut ifica) = (0usize, 0usize);
    let mut nca = n as isize - ranke as isize;
    let (mut isnuk, mut ismuk) = (0usize, 0usize);
    let (mut imuk, mut inuk) = (Vec::new(), Vec::new());
    loop {
        let ranka = mb04tt(ifira, ifica, nca as usize, a.as_mut(), e.as_mut(), opt(updatq, &mut q), opt(updatz, &mut z), istair, toler)?;
        imuk.push(nca as usize);
        ismuk += nca as usize;
        inuk.push(ranka);
        isnuk += ranka;
        ifira = isnuk;
        ifica = ismuk;
        let jk = if ifira >= m { n + 1 } else { istair[ifira].unsigned_abs() };
        nca = jk as isize - 1 - ismuk as isize;
        if nca <= 0 {
            break;
        }
    }
    let mut nblcks = imuk.len();
    out.mnei = [isnuk, ismuk, 0];
    if mode == Mb04vdMode::Basic {
        out.imuk = imuk;
        out.inuk = inuk;
        return Ok(out);
    }
    mb04ty(&inuk, &imuk, a.as_mut(), e.as_mut(), opt(updatq, &mut q), opt(updatz, &mut z))?;
    if mode == Mb04vdMode::Triangular {
        out.imuk = imuk;
        out.inuk = inuk;
        return Ok(out);
    }
    let mut imuk0 = inuk.clone();
    let mnei = mb04vx(&mut inuk, &mut imuk, a.as_mut(), e.as_mut(), opt(updatq, &mut q), opt(updatz, &mut z))?;
    out.mnei = mnei;
    let (mut first, mut firsti) = (true, true);
    let mut nblcki = nblcks;
    for i in (0..nblcks).rev() {
        imuk0[i] -= inuk[i];
        if firsti && imuk0[i] == 0 {
            nblcki -= 1;
        } else {
            firsti = false;
        }
        if first && imuk[i] == 0 {
            nblcks -= 1;
        } else {
            first = false;
        }
    }
    imuk.truncate(nblcks);
    inuk.truncate(nblcks);
    imuk0.truncate(nblcki);
    out.imuk = imuk;
    out.inuk = inuk;
    out.imuk0 = imuk0;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn empty_rows() {
        let mut a = Mat::<f64>::zeros(0, 3);
        let mut e = Mat::<f64>::zeros(0, 3);
        let mut q = Mat::<f64>::zeros(0, 0);
        let mut z = Mat::<f64>::zeros(3, 3);
        let r = mb04vd(Mb04vdMode::Separate, JobQz::None, JobQz::Init, 0, a.as_mut(), e.as_mut(), q.as_mut(), z.as_mut(), &mut [], 0.0).unwrap();
        assert_eq!(r.imuk, vec![1, 1, 1]);
        assert_eq!(r.mnei, [0, 3, 0]);
        assert_eq!(z, Mat::<f64>::identity(3, 3));
    }
}
