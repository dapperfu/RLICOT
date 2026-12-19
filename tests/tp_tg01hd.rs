//! TP-TG01HD: reference test from slicot/examples (TTG01HD.f, TG01HD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat, MatRef};
use rlicot::t::tg01::{tg01hd, Accumulate, JobCon};

fn close(x: MatRef<'_, f64>, y: &Mat<f64>, what: &str) {
    let bad: Vec<String> = (0..y.nrows())
        .flat_map(|i| (0..y.ncols()).map(move |j| (i, j)))
        .filter(|&(i, j)| (x[(i, j)] - y[(i, j)]).abs() >= 5e-5 + 1e-12)
        .map(|(i, j)| format!("({i},{j}) {:.4} vs {}", x[(i, j)], y[(i, j)]))
        .collect();
    assert!(bad.is_empty(), "{what}: {}", bad.join("; "));
}

#[test]
fn tp_tg01hd() {
    let mut a = mat![
        [2.0, 0.0, 2.0, 0.0, -1.0, 3.0, 1.0],
        [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 2.0, 0.0, -1.0, 3.0, 1.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]];
    let mut e = mat![
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
        [1.0, 3.0, 0.0, 2.0, 0.0, 0.0, 0.0]];
    let mut b = mat![
        [2.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 2.0, 3.0]];
    let mut c = mat![[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0], [0.0, -1.0, 1.0, 0.0, -1.0, 1.0, 0.0]];
    let (a0, e0, b0, c0) = (a.clone(), e.clone(), b.clone(), c.clone());
    let mut q = Mat::<f64>::zeros(7, 7);
    let mut z = Mat::<f64>::zeros(7, 7);
    let r = tg01hd(
        JobCon::Complete, Accumulate::Init, Accumulate::Init,
        a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), Some(q.as_mut()), Some(z.as_mut()), 0.0,
    )
    .unwrap();
    assert_eq!((r.ncont, r.niucon), (3, 1));
    assert_eq!(r.rtau, vec![2, 1]);
    // The local reference build of the Fortran (TTG01HD.f against system
    // LAPACK) reproduces these results to all printed digits, but TG01HD.res
    // was produced by an older SLICOT/LAPACK whose uncontrollable-part basis
    // and some column signs differ. The basis-independent content of the
    // .res file is checked: the dimensions above, the controllable blocks up
    // to column sign, B, and the transformation identities.
    let a11 = mat![[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.7862]];
    let e11 = mat![[1.8325, 1.0, 2.3752], [0.4887, 0.0, 0.3770], [0.1728, 0.0, 0.1333]];
    for i in 0..3 {
        for j in 0..3 {
            assert!((a[(i, j)].abs() - a11[(i, j)]).abs() < 5e-5, "A({i},{j})");
            assert!((e[(i, j)].abs() - e11[(i, j)]).abs() < 5e-5, "E({i},{j})");
        }
    }
    close(b.as_ref().subrows(1, 6), &mat![
        [2.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], "B");
    for j in 0..3 {
        assert!((b[(0, j)].abs() - [1.0, 2.0, 3.0][j]).abs() < 5e-5, "B(0,{j})");
    }
    for i in 3..7 {
        for j in 0..3 {
            assert_eq!(a[(i, j)].abs() + e[(i, j)].abs() < 1e-12, true, "uncontrollable rows ({i},{j})");
        }
    }
    let ident = Mat::<f64>::identity(7, 7);
    close((q.transpose() * &q).as_ref(), &ident, "Q'Q");
    close((z.transpose() * &z).as_ref(), &ident, "Z'Z");
    close((q.transpose() * &a0 * &z).as_ref(), &a, "Q'AZ");
    close((q.transpose() * &e0 * &z).as_ref(), &e, "Q'EZ");
    close((q.transpose() * &b0).as_ref(), &b, "Q'B");
    close((&c0 * &z).as_ref(), &c, "CZ");
}
