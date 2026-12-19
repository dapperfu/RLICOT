//! TP-SB01DD: reference test from slicot/examples (TSB01DD.f, SB01DD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::mat;
use rlicot::a::ab01::{ab01nd, Ab01mdJobz};
use rlicot::s::sb01::sb01dd;

#[test]
fn tp_sb01dd() {
    let mut a = mat![[-1.0, 0.0, 2.0, -3.0], [1.0, -4.0, 3.0, -1.0], [0.0, 2.0, 4.0, -5.0], [0.0, 0.0, -1.0, -2.0]];
    let mut b = mat![[1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 1.0]];
    let wr = [-1.0; 4];
    let wi = [0.0; 4];
    let y = [1.0, 2.0, 2.0, 1.0, -1.0, -2.0, 3.0, 1.0];
    let r = ab01nd(Ab01mdJobz::Identity, a.as_mut(), b.as_mut(), 0.0).unwrap();
    let mut z = r.z.clone();
    let o = sb01dd(r.indcon, a.as_mut(), b.as_mut(), &r.nblk, &wr, &wi, z.as_mut(), &y, 0.0).unwrap();
    let e = mat![[-5.2339, 3.1725, -15.7885, 21.7043], [-1.6022, 0.8504, -5.1914, 6.2339]];
    for i in 0..2 {
        for j in 0..4 {
            assert!((o.g[(i, j)] - e[(i, j)]).abs() < 5e-4, "G({i},{j}) = {}", o.g[(i, j)]);
        }
    }
}
