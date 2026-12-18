//! TP-UD01DD: reference test from slicot/examples (TUD01DD.f, UD01DD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use rlicot::u::ud01::ud01dd;
use std::io::Cursor;

/// UD01DD.dat after the title and dimension records read by TUD01DD.
const DAT: &str = "1   1   -1.1
6   1    1.5
2   2   -2.2
6   2    2.5
3   3   -3.3
6   3    3.5
4   4   -4.4
6   4    4.5
5   5   -5.5
6   5    5.5
";

#[test]
fn tp_ud01dd() {
    let (a, iwarn) = ud01dd(6, 5, &mut Cursor::new(DAT)).unwrap();
    assert_eq!(iwarn, 0);
    for i in 0..6 {
        for j in 0..5 {
            let want = if i == 5 {
                1.0 * (j + 1) as f64 + 0.5
            } else if i == j {
                -1.1 * (i + 1) as f64
            } else {
                0.0
            };
            assert!((a[(i, j)] - want).abs() < 5e-7, "({i},{j})");
        }
    }
}
