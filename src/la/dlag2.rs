//! DLAG2: eigenvalues of a 2x2 generalized problem A - w B, B upper triangular,
//! with scaling to avoid over/underflow.

/// Result of [`dlag2`]: `(scale1, scale2, wr1, wr2, wi)`. For complex
/// eigenvalues `wi > 0`, `wr1 = wr2` and the eigenvalues are
/// `(wr1 +/- i wi) / scale1`; otherwise they are `wr1/scale1` and `wr2/scale2`.
pub type Dlag2 = (f64, f64, f64, f64, f64);

/// Purpose: DLAG2 as in reference LAPACK, needed by SG03BX.
/// Rationale: SG03BX scales the QZ shift by SCALE1, so the exact LAPACK
/// scaling is ported. Only the upper triangle of `b` is referenced.
/// Reference: Req: SSS-SG03BX, plans/20261218_173616_complete-slicot-port.md
pub fn dlag2(a: [[f64; 2]; 2], b: [[f64; 2]; 2], safmin: f64) -> Dlag2 {
    const FUZZY1: f64 = 1.0 + 1.0e-5;
    let rtmin = safmin.sqrt();
    let rtmax = 1.0 / rtmin;
    let safmax = 1.0 / safmin;

    // Scale A.
    let anorm = (a[0][0].abs() + a[1][0].abs()).max(a[0][1].abs() + a[1][1].abs()).max(safmin);
    let ascale = 1.0 / anorm;
    let a11 = ascale * a[0][0];
    let a21 = ascale * a[1][0];
    let a12 = ascale * a[0][1];
    let a22 = ascale * a[1][1];

    // Perturb B if necessary to insure non-singularity.
    let (mut b11, mut b12, mut b22) = (b[0][0], b[0][1], b[1][1]);
    let bmin = rtmin * b11.abs().max(b12.abs()).max(b22.abs()).max(rtmin);
    if b11.abs() < bmin {
        b11 = bmin.copysign(b11);
    }
    if b22.abs() < bmin {
        b22 = bmin.copysign(b22);
    }

    // Scale B.
    let bnorm = b11.abs().max(b12.abs() + b22.abs()).max(safmin);
    let bsize = b11.abs().max(b22.abs());
    let bscale = 1.0 / bsize;
    b11 *= bscale;
    b12 *= bscale;
    b22 *= bscale;

    // Compute larger eigenvalue by method described by C. van Loan.
    let binv11 = 1.0 / b11;
    let binv22 = 1.0 / b22;
    let s1 = a11 * binv11;
    let s2 = a22 * binv22;
    let (as12, ss, abi22, pp, shift);
    if s1.abs() <= s2.abs() {
        as12 = a12 - s1 * b12;
        let as22 = a22 - s1 * b22;
        ss = a21 * (binv11 * binv22);
        abi22 = as22 * binv22 - ss * b12;
        pp = 0.5 * abi22;
        shift = s1;
    } else {
        as12 = a12 - s2 * b12;
        let as11 = a11 - s2 * b11;
        ss = a21 * (binv11 * binv22);
        abi22 = -ss * b12;
        pp = 0.5 * (as11 * binv11 + abi22);
        shift = s2;
    }
    let qq = ss * as12;
    let (discr, r);
    if (pp * rtmin).abs() >= 1.0 {
        discr = (rtmin * pp).powi(2) + qq * safmin;
        r = discr.abs().sqrt() * rtmax;
    } else if pp * pp + qq.abs() <= safmin {
        discr = (rtmax * pp).powi(2) + qq * safmax;
        r = discr.abs().sqrt() * rtmin;
    } else {
        discr = pp * pp + qq;
        r = discr.abs().sqrt();
    }

    let (mut wr1, mut wr2, mut wi);
    if discr >= 0.0 || r == 0.0 {
        // Real eigenvalues.
        let sum = pp + r.copysign(pp);
        let diff = pp - r.copysign(pp);
        let wbig = shift + sum;
        let mut wsmall = shift + diff;
        if 0.5 * wbig.abs() > wsmall.abs().max(safmin) {
            let wdet = (a11 * a22 - a12 * a21) * (binv11 * binv22);
            wsmall = wdet / wbig;
        }
        if pp > abi22 {
            wr1 = wbig.min(wsmall);
            wr2 = wbig.max(wsmall);
        } else {
            wr1 = wbig.max(wsmall);
            wr2 = wbig.min(wsmall);
        }
        wi = 0.0;
    } else {
        wr1 = shift + pp;
        wr2 = wr1;
        wi = r;
    }

    // Further scaling to avoid underflow and overflow in computing
    // SCALE1 and overflow in computing w*B.
    let c1 = bsize * (safmin * 1f64.max(ascale));
    let c2 = safmin * 1f64.max(bnorm);
    let c3 = bsize * safmin;
    let c4 = if ascale <= 1.0 && bsize <= 1.0 { 1f64.min((ascale / safmin) * bsize) } else { 1.0 };
    let c5 = if ascale <= 1.0 || bsize <= 1.0 { 1f64.min(ascale * bsize) } else { 1.0 };
    let scaled = |wsize: f64| {
        let wscale = 1.0 / wsize;
        if wsize > 1.0 {
            (ascale.max(bsize) * wscale) * ascale.min(bsize)
        } else {
            (ascale.min(bsize) * wscale) * ascale.max(bsize)
        }
    };

    // Scale first eigenvalue.
    let wabs = wr1.abs() + wi.abs();
    let wsize = safmin.max(c1).max(FUZZY1 * (wabs * c2 + c3)).max(c4.min(0.5 * wabs.max(c5)));
    let scale1;
    let mut scale2 = 0.0;
    if wsize != 1.0 {
        let wscale = 1.0 / wsize;
        scale1 = scaled(wsize);
        wr1 *= wscale;
        if wi != 0.0 {
            wi *= wscale;
            wr2 = wr1;
            scale2 = scale1;
        }
    } else {
        scale1 = ascale * bsize;
        scale2 = scale1;
    }

    // Scale second eigenvalue (if real).
    if wi == 0.0 {
        let wsize = safmin.max(c1).max(FUZZY1 * (wr2.abs() * c2 + c3)).max(c4.min(0.5 * wr2.abs().max(c5)));
        if wsize != 1.0 {
            scale2 = scaled(wsize);
            wr2 *= 1.0 / wsize;
        } else {
            scale2 = ascale * bsize;
        }
    }
    (scale1, scale2, wr1, wr2, wi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_eigenvalues() {
        // A = diag(2, 6), B = diag(1, 2): eigenvalues 2 and 3.
        let (s1, s2, wr1, wr2, wi) = dlag2([[2.0, 0.0], [0.0, 6.0]], [[1.0, 0.0], [0.0, 2.0]], f64::MIN_POSITIVE);
        assert_eq!(wi, 0.0);
        let mut w = [wr1 / s1, wr2 / s2];
        w.sort_by(|x, y| x.partial_cmp(y).unwrap());
        assert!((w[0] - 2.0).abs() < 1e-14 && (w[1] - 3.0).abs() < 1e-14);
    }

    #[test]
    fn complex_eigenvalues() {
        // A = [1 -2; 2 1], B = I: eigenvalues 1 +/- 2i.
        let (s1, _, wr1, wr2, wi) = dlag2([[1.0, -2.0], [2.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]], f64::MIN_POSITIVE);
        assert_eq!(wr1, wr2);
        assert!((wr1 / s1 - 1.0).abs() < 1e-14 && (wi / s1 - 2.0).abs() < 1e-14);
    }

    #[test]
    fn generalized_complex() {
        // det(A - w B) for A = [0 -1; 1 0], B = [2 1; 0 1]: 2w^2 - ... check w satisfies it.
        let a = [[0.0, -1.0], [1.0, 0.0]];
        let b = [[2.0, 1.0], [0.0, 1.0]];
        let (s1, _, wr, _, wi) = dlag2(a, b, f64::MIN_POSITIVE);
        let (xr, xi) = (wr / s1, wi / s1);
        // det = (a11 - w b11)(a22 - w b22) - (a12 - w b12) a21
        let m11 = (a[0][0] - xr * b[0][0], -xi * b[0][0]);
        let m22 = (a[1][1] - xr * b[1][1], -xi * b[1][1]);
        let m12 = (a[0][1] - xr * b[0][1], -xi * b[0][1]);
        let re = m11.0 * m22.0 - m11.1 * m22.1 - m12.0 * a[1][0];
        let im = m11.0 * m22.1 + m11.1 * m22.0 - m12.1 * a[1][0];
        assert!(re.abs() < 1e-14 && im.abs() < 1e-14 && wi > 0.0);
    }
}
