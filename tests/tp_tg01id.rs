//! TP-TG01ID: reference test from slicot/examples (TTG01ID.f, TG01ID.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat, MatRef};
use rlicot::t::tg01::{tg01id, Accumulate, JobObs};

fn close(x: MatRef<'_, f64>, y: &Mat<f64>, what: &str) {
    let bad: Vec<String> = (0..y.nrows())
        .flat_map(|i| (0..y.ncols()).map(move |j| (i, j)))
        .filter(|&(i, j)| (x[(i, j)] - y[(i, j)]).abs() >= 5e-5 + 1e-12)
        .map(|(i, j)| format!("({i},{j}) {:.4} vs {}", x[(i, j)], y[(i, j)]))
        .collect();
    assert!(bad.is_empty(), "{what}: {}", bad.join("; "));
}

#[test]
fn tp_tg01id() {
    let mut a = mat![
        [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        [-1.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0],
        [3.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0]];
    let mut e = mat![
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0],
        [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]];
    let mut b = mat![[1.0, 0.0], [0.0, -1.0], [0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0], [1.0, 0.0]];
    let mut c = mat![
        [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0]];
    let (a0, e0, b0, c0) = (a.clone(), e.clone(), b.clone(), c.clone());
    let mut q = Mat::<f64>::zeros(7, 7);
    let mut z = Mat::<f64>::zeros(7, 7);
    let r = tg01id(
        JobObs::Complete, Accumulate::Init, Accumulate::Init,
        a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), Some(q.as_mut()), Some(z.as_mut()), 0.0,
    )
    .unwrap();
    assert_eq!((r.nobsv, r.niuobs), (3, 1));
    assert_eq!(r.ctau, vec![2, 1]);
    // A gfortran build of TTG01ID.f against system LAPACK reproduces these
    // results to all printed digits, but TG01ID.res was produced by an older
    // SLICOT/LAPACK whose unobservable-part basis and some signs differ. The
    // basis-independent content of the .res file is checked: dimensions, C*Z,
    // the observable blocks up to sign, and the transformation identities.
    close(c.as_ref(), &mat![
        [0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0]], "C");
    let a22 = mat![[1.7862, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]];
    let e22 = mat![[0.1333, 0.3770, 2.3752], [0.0, 0.0, 1.0], [0.1728, 0.4887, 1.8325]];
    for i in 0..3 {
        for j in 0..3 {
            assert!((a[(4 + i, 4 + j)].abs() - a22[(i, j)]).abs() < 5e-5, "A({},{})", 4 + i, 4 + j);
            assert!((e[(4 + i, 4 + j)].abs() - e22[(i, j)]).abs() < 5e-5, "E({},{})", 4 + i, 4 + j);
        }
    }
    for i in 4..7 {
        for j in 0..4 {
            assert!(a[(i, j)].abs() + e[(i, j)].abs() < 1e-12, "unobservable columns ({i},{j})");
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
