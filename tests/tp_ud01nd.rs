//! TP-UD01ND: reference test from slicot/examples (TUD01ND.f, UD01ND.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use rlicot::u::ud01::{ud01bd, ud01nd};
use std::io::Cursor;

/// UD01ND.dat after the title and `MP NP DP L TEXT` records read by TUD01ND.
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

/// UD01ND.res records written by UD01ND (after the MP/NP/DP line of TUD01ND).
const RES: [&str; 22] = [
    "",
    " P( 0) ( 4X 3)",
    "            1              2              3",
    "  1    0.1000000D+01  0.0000000D+00  0.0000000D+00",
    "  2    0.0000000D+00  0.2000000D+01  0.4000000D+01",
    "  3    0.0000000D+00  0.4000000D+01  0.8000000D+01",
    "  4    0.0000000D+00  0.6000000D+01  0.1200000D+02",
    "",
    " P( 1) ( 4X 3)",
    "            1              2              3",
    "  1    0.0000000D+00  0.1000000D+01  0.2000000D+01",
    "  2    0.1000000D+01  0.0000000D+00  0.0000000D+00",
    "  3    0.2000000D+01  0.0000000D+00  0.0000000D+00",
    "  4    0.3000000D+01  0.0000000D+00  0.0000000D+00",
    "",
    " P( 2) ( 4X 3)",
    "            1              2              3",
    "  1    0.1000000D+01  0.0000000D+00  0.0000000D+00",
    "  2    0.0000000D+00  0.0000000D+00  0.0000000D+00",
    "  3    0.0000000D+00  0.0000000D+00  0.0000000D+00",
    "  4    0.0000000D+00  0.0000000D+00  0.0000000D+00",
    " ",
];

#[test]
fn tp_ud01nd() {
    // UD01ND.dat: MP = 4, NP = 3, DP = 2, L = 5, TEXT = 'P' read into CHARACTER*72.
    let p = ud01bd(4, 3, 2, &mut Cursor::new(DAT)).unwrap();
    let mut out = Vec::new();
    ud01nd(5, &mut out, &p, &format!("{:<72}", "P")).unwrap();
    let got = String::from_utf8(out).unwrap();
    assert_eq!(got.lines().collect::<Vec<_>>(), RES);
}
