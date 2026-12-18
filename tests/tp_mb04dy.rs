//! TP-MB04DY: reference test from slicot/examples (TMB04DY.f, MB04DY.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::m::mb04::{mb04dy, Mb04dyJob};

#[test]
fn tp_mb04dy() {
    let mut a = mat![[-0.4, 0.05, 0.0007], [-4.7, 0.8, 0.025], [81.0, 29.0, -0.9]];
    let n = 3;
    let mut qg = Mat::<f64>::zeros(n, n + 1);
    let g = [[0.0034, 0.0014, 0.00077], [0.0, -0.005, 0.0004], [0.0, 0.0, 0.003]];
    let q = [[-18.0, 0.0, 0.0], [-12.0, 99.0, 0.0], [43.0, 420.0, -200.0]];
    for i in 0..n {
        for j in 0..n {
            if j >= i {
                qg[(i, j + 1)] = g[i][j];
            }
            if i >= j {
                qg[(i, j)] = q[i][j];
            }
        }
    }
    let d = mb04dy(Mb04dyJob::Symplectic, a.as_mut(), qg.as_mut()).unwrap();
    let h = Mat::from_fn(2 * n, 2 * n, |i, j| {
        if i < n && j < n {
            a[(i, j)]
        } else if i < n {
            let k = j - n;
            if k >= i { qg[(i, k + 1)] } else { qg[(k, i + 1)] }
        } else if j < n {
            let k = i - n;
            if k >= j { qg[(k, j)] } else { qg[(j, k)] }
        } else {
            -a[(j - n, i - n)]
        }
    });
    let exp = [
        [-0.4000, 0.4000, 0.3584, 418.4403, 21.5374, 0.1851],
        [-0.5875, 0.8000, 1.6000, 21.5374, -9.6149, 0.0120],
        [0.1582, 0.4531, -0.9000, 0.1851, 0.0120, 0.0014],
        [-0.0001, -0.0008, 0.1789, 0.4000, 0.5875, -0.1582],
        [-0.0008, 0.0515, 13.9783, -0.4000, -0.8000, -0.4531],
        [0.1789, 13.9783, -426.0056, -0.3584, -1.6000, 0.9000],
    ];
    for i in 0..2 * n {
        for j in 0..2 * n {
            assert!((h[(i, j)] - exp[i][j]).abs() < 5e-5, "({i},{j}) {}", h[(i, j)]);
        }
    }
    let ed = [0.0029, 0.0228, 1.4595];
    for i in 0..n {
        assert!((d[i] - ed[i]).abs() < 5e-5, "d[{i}] {}", d[i]);
    }
}
