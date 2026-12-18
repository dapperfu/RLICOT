//! TP-UD01CD: reference test from slicot/examples (TUD01CD.f, UD01CD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use rlicot::u::ud01::ud01cd;
use std::io::Cursor;

/// UD01CD.dat after the title and dimension records read by TUD01CD.
const DAT: &str = "1  1  1
1.0  1.0
2  2  2
2.0  0.0  1.0
3  3  2
0.0  3.0  1.0
4  1  0
4.0
";

#[test]
fn tp_ud01cd() {
    let (p, iwarn) = ud01cd(4, 3, 2, &mut Cursor::new(DAT)).unwrap();
    assert_eq!(iwarn, 0);
    let want = [
        [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0; 3], [4.0, 0.0, 0.0]],
        [[1.0, 0.0, 0.0], [0.0; 3], [0.0, 0.0, 3.0], [0.0; 3]],
        [[0.0; 3], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0; 3]],
    ];
    for k in 0..3 {
        for i in 0..4 {
            for j in 0..3 {
                assert!((p[k][(i, j)] - want[k][i][j]).abs() < 5e-7, "({k},{i},{j})");
            }
        }
    }
}
