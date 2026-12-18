//! TP-AB13MD: reference test from slicot/examples (TAB13MD.f, AB13MD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{c64, Mat};
use rlicot::a::ab13::{ab13md, Ab13mdFact, BlockType};

#[test]
fn tp_ab13md() {
    // Z read row-wise, rows repeat with period 3.
    let r: [[(f64, f64); 6]; 3] = [
        [(-1.0, 6.0), (2.0, -3.0), (3.0, 8.0), (3.0, 8.0), (-5.0, -9.0), (-6.0, 2.0)],
        [(4.0, 2.0), (-2.0, 5.0), (-6.0, -7.0), (-4.0, 11.0), (8.0, -7.0), (12.0, -1.0)],
        [(5.0, -4.0), (-4.0, -8.0), (1.0, -3.0), (-6.0, 14.0), (2.0, -5.0), (4.0, 16.0)],
    ];
    let z = Mat::from_fn(6, 6, |i, j| c64::new(r[i % 3][j].0, r[i % 3][j].1));
    use BlockType::{Complex as C, Real as R};
    let mut x = [0.0; 9];
    let res = ab13md(Ab13mdFact::NoInfo, z.as_ref(), &[1, 1, 2, 1, 1], &[R, R, C, C, C], &mut x).unwrap();
    assert!((res.bound - 0.4174753408e2).abs() < 5e-9 * 0.4174753408e2 + 5e-9, "{}", res.bound);
}
