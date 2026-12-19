//! TP-TB04CD: reference test from slicot/examples (TTB04CD.f, TB04CD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::mat;
use rlicot::a::ag08::Equil;
use rlicot::t::tb04::tb04cd;

#[test]
fn tp_tb04cd() {
    let mut a = mat![[-1.0, 0.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, -3.0]];
    let mut b = mat![[0.0, 1.0], [1.0, 1.0], [-1.0, 0.0]];
    let mut c = mat![[0.0, 1.0, 1.0], [1.0, 1.0, 1.0]];
    let d = mat![[1.0, 0.0], [0.0, 1.0]];
    let npz = 3;
    let r = tb04cd(Equil::NoScale, npz, a.as_mut(), b.as_mut(), c.as_mut(), Some(d.as_ref()), 0.0).unwrap();
    // (i, j, zeros, poles), as printed (real, imag).
    let expect: [(usize, usize, &[(f64, f64)], &[(f64, f64)]); 4] = [
        (0, 0, &[(-2.5, 0.8660), (-2.5, -0.8660)], &[(-2.0, 0.0), (-3.0, 0.0)]),
        (1, 0, &[], &[(-2.0, 0.0), (-3.0, 0.0)]),
        (0, 1, &[], &[(-2.0, 0.0)]),
        (1, 1, &[(-3.6180, 0.0), (-1.3820, 0.0)], &[(-1.0, 0.0), (-2.0, 0.0)]),
    ];
    // The order of real poles of element (1,1) is decided at rounding level: the Fortran
    // prints -2, -3 and the port returns -3, -2 (each is a valid DHSEQR result for that
    // nearly triangular Hessenberg matrix), so poles and zeros are matched as sets.
    let found = |re: &[f64], im: &[f64], (x, y): (f64, f64)| re.iter().zip(im).any(|(a, b)| (a - x).abs() < 5e-5 && (b - y).abs() < 5e-5);
    for (i, j, zs, ps) in expect {
        let e = j * 2 + i;
        assert_eq!((r.nz[e], r.np[e]), (zs.len(), ps.len()), "counts ({i},{j})");
        let k = e * npz;
        for &z in zs {
            assert!(found(&r.zerosr[k..k + zs.len()], &r.zerosi[k..k + zs.len()], z), "zero ({i},{j}) {z:?}");
        }
        for &p in ps {
            assert!(found(&r.polesr[k..k + ps.len()], &r.polesi[k..k + ps.len()], p), "pole ({i},{j}) {p:?}");
        }
        assert!((r.gains[(i, j)] - 1.0).abs() < 5e-5, "gain ({i},{j})");
    }
}
