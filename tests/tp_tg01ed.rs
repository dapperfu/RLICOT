//! TP-TG01ED: reference test from slicot/examples (TTG01ED.f, TG01ED.dat/.res).
//! Singular vectors are unique only up to sign, so the columns of Q and Z
//! are sign-aligned to the printed ones and the other results compared
//! under the same signs.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::t::tg01::{tg01ed, Tg01edJob};

fn close(a: &Mat<f64>, e: &Mat<f64>, tol: f64) {
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((a[(i, j)] - e[(i, j)]).abs() <= tol, "({i},{j}): {} vs {}", a[(i, j)], e[(i, j)]);
        }
    }
}

/// Signs making each column of `x` agree with `e` at its largest entry.
fn signs(x: &Mat<f64>, e: &Mat<f64>) -> Vec<f64> {
    (0..e.ncols())
        .map(|j| {
            let i = (0..e.nrows()).max_by(|&p, &q| e[(p, j)].abs().total_cmp(&e[(q, j)].abs())).unwrap();
            if x[(i, j)] * e[(i, j)] < 0.0 { -1.0 } else { 1.0 }
        })
        .collect()
}

#[test]
fn tp_tg01ed() {
    let mut a = mat![[-1.0, 0.0, 0.0, 3.0], [0.0, 0.0, 1.0, 2.0], [1.0, 1.0, 0.0, 4.0], [0.0, 0.0, 0.0, 0.0]];
    let mut e = mat![[1.0, 2.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0], [3.0, 9.0, 6.0, 3.0], [0.0, 0.0, 2.0, 0.0]];
    let mut b = mat![[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    let mut c = mat![[-1.0, 0.0, 1.0, 0.0], [0.0, 1.0, -1.0, 1.0]];
    let r = tg01ed(Tg01edJob::Reduce, a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), 0.0).unwrap();
    assert_eq!((r.ranke, r.rnka22), (3, Some(1)));
    let eq = mat![
        [-0.1534, 0.5377, -0.6049, 0.5669],
        [-0.0872, 0.2536, 0.7789, 0.5669],
        [-0.9805, -0.0360, 0.0395, -0.1890],
        [-0.0863, -0.8033, -0.1608, 0.5669]
    ];
    let ez = mat![
        [-0.2612, 0.2017, -0.4737, 0.8165],
        [-0.7780, 0.4718, -0.0738, -0.4082],
        [-0.5111, -0.8556, -0.0826, 0.0000],
        [-0.2556, 0.0684, 0.8737, 0.4082]
    ];
    let (sq, sz) = (signs(&r.q, &eq), signs(&r.z, &ez));
    let tol = 5e-5;
    close(&Mat::from_fn(4, 4, |i, j| r.q[(i, j)] * sq[j]), &eq, tol);
    close(&Mat::from_fn(4, 4, |i, j| r.z[(i, j)] * sz[j]), &ez, tol);
    let ea = mat![
        [2.1882, -0.8664, -3.5097, -2.1353],
        [-0.4569, -0.2146, 1.9802, 0.3531],
        [-0.5717, -0.5245, -0.4591, 0.4696],
        [-0.4766, -0.5846, 2.1414, 0.3086]
    ];
    close(&Mat::from_fn(4, 4, |i, j| a[(i, j)] * sq[i] * sz[j]), &ea, tol);
    let ee = Mat::from_fn(4, 4, |i, j| if i == j { [11.8494, 2.1302, 1.0270, 0.0][i] } else { 0.0 });
    close(&e, &ee, tol);
    let eb = mat![[-0.2396, -1.0668], [-0.2656, -0.8393], [-0.7657, -0.1213], [1.1339, 0.3780]];
    close(&Mat::from_fn(4, 2, |i, j| b[(i, j)] * sq[i]), &eb, tol);
    let ec = mat![[-0.2499, -1.0573, 0.3912, -0.8165], [-0.5225, 1.3958, 0.8825, 0.0000]];
    close(&Mat::from_fn(2, 4, |i, j| c[(i, j)] * sz[j]), &ec, tol);
}
