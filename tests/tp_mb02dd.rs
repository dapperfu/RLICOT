//! TP-MB02DD: reference test from slicot/examples (TMB02DD.f, MB02DD.dat/.res).
//! MB02CD (used by the example for the first N = 3 blocks) is not in this
//! tree, so the N = 3 factorization is made by MB02DD from the N = 1 state,
//! which is what MB02CD returns for one block.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::la::dpotrf::dpotrf;
use rlicot::la::dtrsm::dtrsm;
use rlicot::m::mb02::{mb02dd, DdJob, TypeT};
use rlicot::types::{Diag, Side, Trans, Uplo};

fn check(name: &str, got: &Mat<f64>, exp: &[&[f64]], lower: bool) {
    for (i, row) in exp.iter().enumerate() {
        for (j, &e) in row.iter().enumerate() {
            if (lower && j > i) || (!lower && i > j) {
                continue;
            }
            assert!((got[(i, j)] - e).abs() < 5e-5, "{name} ({i},{j}): {} vs {e}", got[(i, j)]);
        }
    }
}

#[test]
fn tp_mb02dd() {
    let (k, m) = (2, 2); // N = 3 in the example
    let mut t = mat![
        [3.0, 1.0, 0.1, 0.1, 0.2, 0.05, 0.1, 0.04, 0.01, 0.02],
        [1.0, 4.0, 0.4, 0.1, 0.04, 0.2, 0.03, 0.02, 0.03, 0.01]
    ];
    let s = 10;
    let mut r = Mat::<f64>::zeros(s, s);
    let mut g = Mat::<f64>::zeros(2 * k, s);
    let mut l = Mat::<f64>::zeros(s, s);
    let mut cs = vec![0.0; 3 * 4 * k];
    // N = 1 state, as MB02CD leaves it.
    dpotrf(Uplo::Upper, t.as_mut().submatrix_mut(0, 0, k, k)).unwrap();
    let u = t.as_ref().submatrix(0, 0, k, k).to_owned();
    let mut gi = Mat::<f64>::identity(k, k);
    dtrsm(Side::Left, Uplo::Upper, Trans::Yes, Diag::NonUnit, 1.0, u.as_ref(), gi.as_mut());
    for j in 0..k {
        for i in j..k {
            g[(i, j)] = gi[(i, j)];
            g[(k + i, j)] = gi[(i, j)];
            l[(i, j)] = gi[(i, j)];
        }
        for i in 0..=j {
            r[(i, j)] = u[(i, j)];
        }
    }
    // N = 1 -> 2, 2 -> 3 (in place of
    // MB02CD), then the example's update N = 3 -> 5.
    for (n, mm) in [(1usize, 1usize), (2, 1), (3, m)] {
        let nk = n * k;
        let w = (n + mm) * k;
        let last = r.as_ref().submatrix(0, nk - k, nk, k).to_owned();
        r.as_mut().submatrix_mut(k, nk, nk, k).copy_from(&last);
        let t_old = t.as_ref().subcols(0, nk).to_owned();
        mb02dd(
            DdJob::All,
            TypeT::Row,
            k,
            mm,
            n,
            t.as_mut().subcols_mut(nk, mm * k),
            t_old.as_ref(),
            g.as_mut().subcols_mut(0, w),
            r.as_mut().submatrix_mut(0, nk, w, mm * k),
            l.as_mut().submatrix_mut(nk, 0, mm * k, w),
            &mut cs[..3 * (n + mm - 1) * k],
        )
        .unwrap();
        if n == 2 {
            let r3: [&[f64]; 6] = [
                &[1.7321, 0.5774, 0.0577, 0.0577, 0.1155, 0.0289],
                &[0.0, 1.9149, 0.1915, 0.0348, -0.0139, 0.0957],
                &[0.0, 0.0, 1.7205, 0.5754, 0.0558, 0.0465],
                &[0.0, 0.0, 0.0, 1.9142, 0.1890, 0.0357],
                &[0.0, 0.0, 0.0, 0.0, 1.7169, 0.5759],
                &[0.0, 0.0, 0.0, 0.0, 0.0, 1.9118],
            ];
            check("R(N=3)", &r, &r3, false);
        }
    }
    let r_exp: [&[f64]; 10] = [
        &[1.7321, 0.5774, 0.0577, 0.0577, 0.1155, 0.0289, 0.0577, 0.0231, 0.0058, 0.0115],
        &[0.0, 1.9149, 0.1915, 0.0348, -0.0139, 0.0957, -0.0017, 0.0035, 0.0139, 0.0017],
        &[0.0, 0.0, 1.7205, 0.5754, 0.0558, 0.0465, 0.1145, 0.0279, 0.0564, 0.0227],
        &[0.0, 0.0, 0.0, 1.9142, 0.1890, 0.0357, -0.0152, 0.0953, -0.0017, 0.0033],
        &[0.0, 0.0, 0.0, 0.0, 1.7169, 0.5759, 0.0523, 0.0453, 0.1146, 0.0273],
        &[0.0, 0.0, 0.0, 0.0, 0.0, 1.9118, 0.1902, 0.0357, -0.0157, 0.0955],
        &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.7159, 0.5757, 0.0526, 0.0450],
        &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.9118, 0.1901, 0.0357],
        &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.7159, 0.5757],
        &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.9117],
    ];
    check("R", &r, &r_exp, false);
    let g_exp: [&[f64]; 4] = [
        &[-0.5599, 0.3310, -0.0305, 0.0098, 0.0392, -0.0209, 0.0191, -0.0010, -0.0045, 0.0035],
        &[-0.2289, -0.4091, 0.0612, -0.0012, 0.0125, 0.0182, 0.0042, 0.0017, 0.0014, 0.0000],
        &[0.5828, 0.0000, 0.0027, -0.0029, -0.0195, 0.0072, -0.0393, 0.0057, 0.0016, -0.0580],
        &[-0.1755, 0.5231, -0.0037, 0.0022, 0.0005, -0.0022, 0.0125, -0.0266, -0.0109, 0.0077],
    ];
    for (i, row) in g_exp.iter().enumerate() {
        for (j, &e) in row.iter().enumerate() {
            assert!((g[(i, j)] - e).abs() < 5e-5, "G ({i},{j}): {} vs {e}", g[(i, j)]);
        }
    }
    let l_exp: [&[f64]; 10] = [
        &[0.5774],
        &[-0.1741, 0.5222],
        &[0.0, -0.0581, 0.5812],
        &[-0.0142, 0.0080, -0.1747, 0.5224],
        &[-0.0387, 0.0052, 0.0003, -0.0575, 0.5825],
        &[0.0119, -0.0265, -0.0110, 0.0076, -0.1754, 0.5231],
        &[-0.0199, 0.0073, -0.0391, 0.0056, 0.0017, -0.0580, 0.5828],
        &[0.0007, -0.0023, 0.0122, -0.0265, -0.0110, 0.0077, -0.1755, 0.5231],
        &[0.0027, -0.0029, -0.0195, 0.0072, -0.0393, 0.0057, 0.0016, -0.0580, 0.5828],
        &[-0.0037, 0.0022, 0.0005, -0.0022, 0.0125, -0.0266, -0.0109, 0.0077, -0.1755, 0.5231],
    ];
    check("L", &l, &l_exp, true);
}
