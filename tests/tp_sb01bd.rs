//! TP-SB01BD: reference test from slicot/examples (TSB01BD.f, SB01BD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::mat;
use rlicot::m::mb03::mb03qx;
use rlicot::s::sb01::sb01bd;
use rlicot::types::Dico;

#[test]
fn tp_sb01bd() {
    let a0 = mat![
        [-6.8, 0.0, -207.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [43.2, 0.0, 0.0, -4.2],
        [0.0, 0.0, 1.0, 0.0]
    ];
    let b = mat![[5.64, 0.0], [0.0, 0.0], [0.0, 1.18], [0.0, 0.0]];
    let mut a = a0.clone();
    let mut wr = [-0.5, -0.5];
    let mut wi = [0.15, -0.15];
    let o = sb01bd(Dico::Continuous, -0.4, a.as_mut(), b.as_ref(), &mut wr, &mut wi, 1e-8).unwrap();
    assert_eq!((o.info, o.iwarn, o.nap, o.nfp, o.nup), (0, 0, 2, 2, 0));
    let e = mat![[-0.0876, -4.2138, 0.0837, -18.1412], [-0.0233, 18.2483, -0.4259, -4.8120]];
    for i in 0..2 {
        for j in 0..4 {
            assert!((o.f[(i, j)] - e[(i, j)]).abs() < 5e-4, "F({i},{j}) = {}", o.f[(i, j)]);
        }
    }
    let (er, ei) = mb03qx(a.as_ref()).unwrap();
    let ee = [(-3.3984, 94.5253), (-3.3984, -94.5253), (-0.5, 0.15), (-0.5, -0.15)];
    for k in 0..4 {
        assert!((er[k] - ee[k].0).abs() < 5e-4 && (ei[k] - ee[k].1).abs() < 5e-4, "eig {k}");
    }
    // Z*Aout*Z' = A + B*F to working precision.
    let r = &a0 + &b * &o.f - &o.z * &a * o.z.transpose();
    let nrm = r.norm_l2() / (f64::EPSILON * 0.5 * a0.norm_l2());
    assert!(nrm < 1e3, "residual {nrm}");
}
