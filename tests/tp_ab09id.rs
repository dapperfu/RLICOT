//! TP-AB09ID: reference test from slicot/examples (TAB09ID.f, AB09ID.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::a::ab09::{ab09id, Ab09idSys, Ab09iyGrammian, Ab09iyWeight, OrdSel, ReductionJob};
use rlicot::a::ag08::Equil;
use rlicot::types::Dico;

#[test]
fn tp_ab09id() {
    let mut a = mat![[-26.4, 6.4023, 4.3868], [32.0, 0.0, 0.0], [0.0, 8.0, 0.0]];
    let mut b = mat![[16.0], [0.0], [0.0]];
    let mut c = mat![[9.2994, 1.1624, 0.1090]];
    let mut d = mat![[0.0]];
    let mut av = mat![
        [-1.0, 0.0, 4.0, -9.2994, -1.1624, -0.1090],
        [0.0, 2.0, 0.0, -9.2994, -1.1624, -0.1090],
        [0.0, 0.0, -3.0, -9.2994, -1.1624, -0.1090],
        [16.0, 16.0, 16.0, -26.4, 6.4023, 4.3868],
        [0.0, 0.0, 0.0, 32.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 8.0, 0.0],
    ];
    let mut bv = mat![[1.0], [1.0], [1.0], [0.0], [0.0], [0.0]];
    let mut cv = mat![[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]];
    let mut dv = mat![[0.0]];
    let (mut aw, mut bw, mut cw, mut dw) =
        (Mat::<f64>::zeros(0, 0), Mat::<f64>::zeros(0, 0), Mat::<f64>::zeros(1, 0), Mat::<f64>::zeros(1, 0));
    let r = ab09id(
        Dico::Continuous, Ab09iyGrammian::Standard, Ab09iyGrammian::Standard, ReductionJob::BtaFree,
        Ab09iyWeight::Left, Equil::Scale, OrdSel::Fixed, 2, 0.0, 0.0, 0.0,
        a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(),
        Ab09idSys { a: av.as_mut(), b: bv.as_mut(), c: cv.as_mut(), d: dv.as_mut() },
        Ab09idSys { a: aw.as_mut(), b: bw.as_mut(), c: cw.as_mut(), d: dw.as_mut() },
        0.1, 0.0,
    )
    .unwrap();
    assert_eq!(r.nr, 2);
    let tol = |x: f64, e: f64| assert!((x - e).abs() < 1e-4 * e.abs().max(1.0), "{x} vs {e}");
    tol(r.hsv[0], 3.8253);
    tol(r.hsv[1], 0.2005);
    // State signs are a rounding-level basis choice: align with the reference Br.
    let eb = [11.9593, 16.9329];
    for i in 0..2 {
        if b[(i, 0)] * eb[i] < 0.0 {
            b[(i, 0)] = -b[(i, 0)];
            c[(0, i)] = -c[(0, i)];
            for j in 0..2 {
                a[(i, j)] = -a[(i, j)];
                a[(j, i)] = -a[(j, i)];
            }
        }
    }
    let ea = [[9.19, 0.0], [0.0, -34.5297]];
    for i in 0..2 {
        for j in 0..2 {
            tol(a[(i, j)], ea[i][j]);
        }
        tol(b[(i, 0)], eb[i]);
    }
    tol(c[(0, 0)], 2.8955);
    tol(c[(0, 1)], 6.9152);
    tol(d[(0, 0)], 0.0);
}
