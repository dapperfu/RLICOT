//! SB10VD: state feedback and output injection matrices of an H2 optimal
//! controller from two Riccati equations (SSS-SB10VD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::s::sb02::{sb02rd, Hinv, Sb02qdFact, Sb02qdLyapun, Sb02rdJob, Scal, Sort};
use crate::types::{Dico, Trans, Uplo};
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatRef, Par};

/// Results of [`sb10vd`].
#[derive(Debug, Clone)]
pub struct Sb10vd {
    /// State feedback matrix F (`ncon x n`).
    pub f: Mat<f64>,
    /// Output injection matrix H (`n x nmeas`).
    pub h: Mat<f64>,
    /// Solution X of the X-Riccati equation (`n x n`).
    pub x: Mat<f64>,
    /// Solution Y of the Y-Riccati equation (`n x n`).
    pub y: Mat<f64>,
    /// Estimated reciprocal condition numbers of the X- and Y-Riccati equations.
    pub xycond: [f64; 2],
}

/// Purpose: Port of SLICOT SB10VD: for the normalized plant
/// `P = [A B1 B2; C1 0 D12; C2 D21 D22]` (D12 = [0; I], D21 = [0 I]),
/// solve `Ax'X + X Ax + Cx - X Dx X = 0` and `Ay Y + Y Ay' + Cy - Y Dy Y = 0`
/// and return `F = -(B2'X + D12'C1)` and `H = -(Y C2' + B1 D21')`.
/// `a` is `n x n`, `b` is `n x m`, `c` is `np x n`; `ncon = m2`, `nmeas = np2`.
/// Rationale: Same steps as the Fortran: two SB02RD calls ('All', continuous,
/// general scaling, stable sort) with the lower (X) and upper (Y) triangles.
/// Assumptions: the plant was normalized by SB10UD.
/// Constraints: Errors: `Computation { info: 1 }` when the X-Riccati equation
/// failed (any SB02RD INFO > 0, including the "perturbed" warning INFO = 7)
/// and `info: 2` for the Y-Riccati equation. Quick return (zero F, H, X, Y,
/// XYCOND = [1, 1]) when any dimension is zero.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn sb10vd(ncon: usize, nmeas: usize, a: MatRef<'_, f64>, b: MatRef<'_, f64>, c: MatRef<'_, f64>) -> Result<Sb10vd> {
    let n = a.nrows();
    let m = b.ncols();
    let np = c.nrows();
    if ncon > m || ncon > np.saturating_sub(nmeas) {
        return Err(Error::IllegalArgument("NCON"));
    }
    if nmeas > np || nmeas > m - ncon {
        return Err(Error::IllegalArgument("NMEAS"));
    }
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    let (m2, np2) = (ncon, nmeas);
    let (m1, np1) = (m - m2, np - np2);
    let mut out = Sb10vd {
        f: Mat::zeros(m2, n),
        h: Mat::zeros(n, np2),
        x: Mat::zeros(n, n),
        y: Mat::zeros(n, n),
        xycond: [1.0, 1.0],
    };
    if n == 0 || m == 0 || np == 0 || m1 == 0 || m2 == 0 || np1 == 0 || np2 == 0 {
        return Ok(out);
    }
    let nd1 = np1 - m2;
    let nd2 = m1 - np2;
    let b2 = b.subcols(m1, m2);
    let c1d = c.subrows(nd1, m2);
    let b1d = b.subcols(nd2, np2);
    let c2 = c.subrows(np1, np2);

    let riccati = |ac: Mat<f64>, mut g: Mat<f64>, mut q: Mat<f64>, trana: Trans, uplo: Uplo, x: &mut Mat<f64>| {
        let mut t = Mat::<f64>::zeros(n, n);
        let mut v = Mat::<f64>::zeros(n, n);
        let r = sb02rd(
            Sb02rdJob::All,
            Dico::Continuous,
            Hinv::Direct,
            trana,
            uplo,
            Scal::General,
            Sort::Stable,
            Sb02qdFact::NotFactored,
            Sb02qdLyapun::Original,
            ac.as_ref(),
            t.as_mut(),
            v.as_mut(),
            g.as_mut(),
            q.as_mut(),
            x.as_mut(),
        );
        match r {
            Ok(o) if !o.perturbed => Ok(o.rcond.unwrap_or(0.0)),
            Ok(_) | Err(Error::Computation { .. }) => Err(()),
            Err(e) => panic!("SB10VD: SB02RD rejected internal arguments: {e:?}"),
        }
    };

    // X-Riccati: Ax = A - B2*D12'*C1, Cx = C1'*(I - D12*D12')*C1, Dx = B2*B2'.
    let mut ax = a.to_owned();
    matmul(ax.as_mut(), Accum::Add, b2, c1d, -1.0, Par::Seq);
    let mut qx = Mat::<f64>::zeros(n, n);
    if nd1 > 0 {
        let c1 = c.subrows(0, nd1);
        matmul(qx.as_mut(), Accum::Replace, c1.transpose(), c1, 1.0, Par::Seq);
    }
    let gx = b2 * b2.transpose();
    out.xycond[0] = riccati(ax, gx, qx, Trans::No, Uplo::Lower, &mut out.x)
        .map_err(|_| Error::Computation { info: 1, reason: "the X-Riccati equation was not solved successfully" })?;

    // F = -(B2'X + C1(nd1.., :)).
    matmul(out.f.as_mut(), Accum::Replace, b2.transpose(), out.x.as_ref(), -1.0, Par::Seq);
    for j in 0..n {
        for i in 0..m2 {
            out.f[(i, j)] -= c1d[(i, j)];
        }
    }

    // Y-Riccati: Ay = A - B1*D21'*C2, Cy = B1*(I - D21'*D21)*B1', Dy = C2'*C2.
    let mut ay = a.to_owned();
    matmul(ay.as_mut(), Accum::Add, b1d, c2, -1.0, Par::Seq);
    let mut qy = Mat::<f64>::zeros(n, n);
    if nd2 > 0 {
        let b1 = b.subcols(0, nd2);
        matmul(qy.as_mut(), Accum::Replace, b1, b1.transpose(), 1.0, Par::Seq);
    }
    let gy = c2.transpose() * c2;
    out.xycond[1] = riccati(ay, gy, qy, Trans::Yes, Uplo::Upper, &mut out.y)
        .map_err(|_| Error::Computation { info: 2, reason: "the Y-Riccati equation was not solved successfully" })?;

    // H = -(Y*C2' + B1(:, nd2..)).
    matmul(out.h.as_mut(), Accum::Replace, out.y.as_ref(), c2.transpose(), -1.0, Par::Seq);
    for j in 0..np2 {
        for i in 0..n {
            out.h[(i, j)] -= b1d[(i, j)];
        }
    }
    Ok(out)
}
