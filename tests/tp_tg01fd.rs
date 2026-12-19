//! TP-TG01FD: reference test from slicot/examples (TTG01FD.f, TG01FD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat, MatRef};
use rlicot::t::tg01::{tg01fd, JobA22, OrthAccum};

fn close(x: MatRef<'_, f64>, y: &Mat<f64>, what: &str) {
    for i in 0..y.nrows() {
        for j in 0..y.ncols() {
            assert!((x[(i, j)] - y[(i, j)]).abs() < 5e-5 + 1e-12, "{what}({i},{j}) = {} vs {}", x[(i, j)], y[(i, j)]);
        }
    }
}

#[test]
fn tp_tg01fd() {
    let mut a = mat![[-1.0, 0.0, 0.0, 3.0], [0.0, 0.0, 1.0, 2.0], [1.0, 1.0, 0.0, 4.0], [0.0, 0.0, 0.0, 0.0]];
    let mut e = mat![[1.0, 2.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0], [3.0, 9.0, 6.0, 3.0], [0.0, 0.0, 2.0, 0.0]];
    let mut b = mat![[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    let mut c = mat![[-1.0, 0.0, 1.0, 0.0], [0.0, 1.0, -1.0, 1.0]];
    let mut q = Mat::<f64>::zeros(4, 4);
    let mut z = Mat::<f64>::zeros(4, 4);
    let r = tg01fd(
        OrthAccum::Init, OrthAccum::Init, JobA22::Reduce,
        a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), q.as_mut(), z.as_mut(), 0.0,
    )
    .unwrap();
    assert_eq!(r.ranke, 3);
    assert_eq!(r.rnka22, Some(1));
    close(a.as_ref(), &mat![
        [2.0278, 0.1078, 3.9062, -2.1571],
        [-0.0980, 0.2544, 1.6053, -0.1269],
        [0.2713, 0.7760, -0.3692, -0.4853],
        [0.0690, -0.5669, -2.1974, 0.3086]], "A");
    close(e.as_ref(), &mat![
        [10.1587, 5.8230, 1.3021, 0.0],
        [0.0, -2.4684, -0.1896, 0.0],
        [0.0, 0.0, 1.0338, 0.0],
        [0.0, 0.0, 0.0, 0.0]], "E");
    close(b.as_ref(), &mat![[-0.2157, -0.9705], [0.3015, 0.9516], [0.7595, 0.0991], [1.1339, 0.3780]], "B");
    close(c.as_ref(), &mat![[0.3651, -1.0, -0.4472, -0.8165], [-1.0954, 1.0, -0.8944, 0.0]], "C");
    close(q.as_ref(), &mat![
        [-0.2157, -0.5088, 0.6109, 0.5669],
        [-0.1078, -0.2544, -0.7760, 0.5669],
        [-0.9705, 0.1413, -0.0495, -0.1890],
        [0.0, 0.8102, 0.1486, 0.5669]], "Q");
    close(z.as_ref(), &mat![
        [-0.3651, 0.0, 0.4472, 0.8165],
        [-0.9129, 0.0, 0.0, -0.4082],
        [0.0, -1.0, 0.0, 0.0],
        [-0.1826, 0.0, -0.8944, 0.4082]], "Z");
}
