//! TP-UD01MD: reference test from slicot/examples (TUD01MD.f, UD01MD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::mat;
use rlicot::u::ud01::ud01md;

/// UD01MD.res after the two records written by TUD01MD itself.
const RES: &str = " Matrix A ( 4X 4)

            1              2              3              4
  1    0.1000000D+01  0.2000000D+01  0.3000000D+01  0.4000000D+01
  2    0.5000000D+01  0.6000000D+01  0.7000000D+01  0.8000000D+01
  3    0.9000000D+01  0.1000000D+02  0.1100000D+02  0.1200000D+02
  4    0.1300000D+02  0.1400000D+02  0.1500000D+02  0.1600000D+02
 
";

#[test]
fn tp_ud01md() {
    // UD01MD.dat: M = N = L = 4, TEXT = 'Matrix A' read into CHARACTER*72.
    let a = mat![
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0],
        [13.0, 14.0, 15.0, 16.0],
    ];
    let text = format!("{:<72}", "Matrix A");
    let mut out = Vec::new();
    ud01md(4, &mut out, a.as_ref(), &text).unwrap();
    assert_eq!(String::from_utf8(out).unwrap(), RES);
}
