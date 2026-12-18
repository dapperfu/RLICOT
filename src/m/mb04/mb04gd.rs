//! MB04GD: RQ factorization with row pivoting, `P * A = R * Q` (SSS-MB04GD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgerq2::dgerq2;
use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::la::dnrm2::dnrm2;
use crate::la::dormr2::dormr2;
use crate::la::idamax::idamax;
use crate::types::{Side, Trans};
use faer::MatMut;

/// MB04GD: RQ factorization with row pivoting of the M-by-N `a`.
///
/// `jpvt` (length M): on entry, a nonzero `jpvt[i]` moves row `i` to the bottom
/// of `P * A` (a fixed row), zero marks a free row. On exit `jpvt[i] = k`
/// means row `i` of `P * A` was row `k` of `A` (0-based).
/// On exit `a` holds R and the reflectors as DGERQ2 stores them (Q = H(1)...H(k),
/// reflector `i` in row `m-k+i`). Returns `tau` (length `min(M, N)`).
/// Purpose: rank-revealing RQ used by descriptor-system routines.
/// Reference: Req: SSS-MB04GD, plans/20261218_173616_complete-slicot-port.md
pub fn mb04gd(mut a: MatMut<'_, f64>, jpvt: &mut [usize]) -> Result<Vec<f64>> {
    let (m, n) = a.shape();
    if jpvt.len() != m {
        return Err(Error::IllegalArgument("JPVT"));
    }
    let k = m.min(n);
    let mut tau = vec![0.0; k];
    // Move non-free rows to the bottom (1-based ITEMP of the Fortran is `itemp`).
    let mut itemp = m;
    for i in (1..=m).rev() {
        if jpvt[i - 1] != 0 {
            if i != itemp {
                for j in 0..n {
                    let t = a[(i - 1, j)];
                    a[(i - 1, j)] = a[(itemp - 1, j)];
                    a[(itemp - 1, j)] = t;
                }
                jpvt[i - 1] = jpvt[itemp - 1];
                jpvt[itemp - 1] = i - 1;
            } else {
                jpvt[i - 1] = i - 1;
            }
            itemp -= 1;
        } else {
            jpvt[i - 1] = i - 1;
        }
    }
    let nfree = m - itemp;
    if nfree > 0 {
        let ma = nfree.min(n);
        let (top, mut bot) = a.as_mut().split_at_row_mut(m - ma);
        dgerq2(bot.as_mut(), &mut tau[k - ma..]);
        dormr2(Side::Right, Trans::Yes, bot.as_ref(), &tau[k - ma..], top);
    }
    if nfree < k {
        let mut w1 = vec![0.0; m];
        let mut w2 = vec![0.0; m];
        for i in 0..itemp {
            w1[i] = dnrm2(a.as_ref().row(i).subcols(0, n - nfree).transpose());
            w2[i] = w1[i];
        }
        for i in (1..=k - nfree).rev() {
            let mki = m - k + i - 1;
            let nki = n - k + i - 1;
            let pvt = idamax(faer::ColRef::from_slice(&w1[..=mki]));
            if pvt != mki {
                for j in 0..n {
                    let t = a[(pvt, j)];
                    a[(pvt, j)] = a[(mki, j)];
                    a[(mki, j)] = t;
                }
                jpvt.swap(pvt, mki);
                w1[pvt] = w1[mki];
                w2[pvt] = w2[mki];
            }
            let mut alpha = a[(mki, nki)];
            tau[i - 1] = dlarfg(&mut alpha, a.as_mut().row_mut(mki).subcols_mut(0, nki).transpose_mut());
            a[(mki, nki)] = alpha;
            let mut v = a.as_ref().row(mki).subcols(0, nki + 1).transpose().to_owned();
            v[nki] = 1.0;
            dlarf(Side::Right, v.as_ref(), tau[i - 1], a.as_mut().submatrix_mut(0, 0, mki, nki + 1));
            for j in 0..mki {
                if w1[j] != 0.0 {
                    let temp = (1.0 - (a[(j, nki)].abs() / w1[j]).powi(2)).max(0.0);
                    let temp2 = 1.0 + 0.05 * temp * (w1[j] / w2[j]).powi(2);
                    if temp2 == 1.0 {
                        w1[j] = dnrm2(a.as_ref().row(j).subcols(0, nki).transpose());
                        w2[j] = w1[j];
                    } else {
                        w1[j] *= temp.sqrt();
                    }
                }
            }
        }
    }
    Ok(tau)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn rq_reproduces_permuted_a() {
        let a0 = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 7.0]];
        let mut a = a0.clone();
        let mut jp = [0, 0];
        let tau = mb04gd(a.as_mut(), &mut jp).unwrap();
        // R * Q = P * A with R in the last 2 columns.
        let mut r = Mat::<f64>::zeros(2, 3);
        for i in 0..2 {
            for j in i + 1..3 {
                r[(i, j)] = a[(i, j)];
            }
        }
        dormr2(Side::Right, Trans::No, a.as_ref(), &tau, r.as_mut());
        for i in 0..2 {
            for j in 0..3 {
                assert!((r[(i, j)] - a0[(jp[i], j)]).abs() < 1e-12);
            }
        }
        assert!(mb04gd(a.as_mut(), &mut [0]).is_err());
    }
}
