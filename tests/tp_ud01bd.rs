//! TP-UD01BD: reference test from slicot/examples (TUD01BD.f, UD01BD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use rlicot::u::ud01::ud01bd;
use std::io::Cursor;

/// UD01BD.dat after the title and dimension records read by TUD01BD.
const DAT: &str = "P0
 1.0D-00  0.0D-00  0.0D-00
 0.0D-00  2.0D-00  4.0D-00
 0.0D-00  4.0D-00  8.0D-00
 0.0D-00  6.0D-00  1.2D+01
P1
 0.0D-00  1.0D-00  2.0D-00
 1.0D-00  0.0D-00  0.0D-00
 2.0D-00  0.0D-00  0.0D-00
 3.0D-00  0.0D-00  0.0D-00
P2
 1.0D-00  0.0D-00  0.0D-00
 0.0D-00  0.0D-00  0.0D-00
 0.0D-00  0.0D-00  0.0D-00
 0.0D-00  0.0D-00  0.0D-00
";

#[test]
fn tp_ud01bd() {
    let p = ud01bd(4, 3, 2, &mut Cursor::new(DAT)).unwrap();
    let want = [
        [[1.0, 0.0, 0.0], [0.0, 2.0, 4.0], [0.0, 4.0, 8.0], [0.0, 6.0, 12.0]],
        [[0.0, 1.0, 2.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        [[1.0, 0.0, 0.0], [0.0; 3], [0.0; 3], [0.0; 3]],
    ];
    assert_eq!(p.len(), 3);
    for k in 0..3 {
        for i in 0..4 {
            for j in 0..3 {
                assert!((p[k][(i, j)] - want[k][i][j]).abs() < 5e-7, "({k},{i},{j})");
            }
        }
    }
}
