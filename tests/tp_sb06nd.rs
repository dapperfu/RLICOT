//! TP-SB06ND: reference test from slicot/examples (TSB06ND.f, SB06ND.dat/.res).
//! Reference: Req: TP-SB06ND, plans/20261218_173616_complete-slicot-port.md
//!
//! TSB06ND first reduces the .dat pair (A, B) with AB01OD (STAGES = 'A',
//! JOBU = JOBV = 'N', TOL = 0), which is not ported yet. The staircase form
//! below is that AB01OD output, printed by the Fortran reference to 17
//! digits; the .dat values are kept alongside for the record.

use faer::{mat, Mat};
use rlicot::s::sb06::sb06nd;

#[test]
fn tp_sb06nd() {
    // SB06ND.dat: N = 5, M = 2, TOL = 0.0, JOBU = JOBV = 'N'.
    let _a_dat = mat![
        [-17.0, 24.0, 41.0, 68.0, 15.0],
        [23.0, -35.0, 27.0, 14.0, 16.0],
        [34.0, 26.0, -13.0, 20.0, 22.0],
        [10.0, 12.0, 19.0, -21.0, 63.0],
        [11.0, 18.0, 25.0, 52.0, -29.0],
    ]
    .transpose()
    .to_owned();
    let _b_dat = mat![[-31.0, 14.0], [74.0, -69.0], [-59.0, 16.0], [16.0, -25.0], [-25.0, 36.0]];
    // AB01OD output: NCONT = 5, KMAX = 3, KSTAIR = [2, 2, 1].
    let mut a = mat![
        [-6.31584810331365674E+001, 1.13842897349028664E+001, 2.92909125790983964E+001, 3.57349016902241878E+000, -1.42005219251336001E+001],
        [3.51849248168660012E+000, -2.14631433642374780E+000, 5.60036962489513002E+001, 2.89068621652352356E+001, -1.78584485832981876E+001],
        [2.40497326132146725E+001, 4.17983560261510405E+001, -3.38635554842091437E+001, 3.60452390959511675E+001, 1.36344604050980784E+001],
        [0.0, 4.45016649783164056E+001, 4.75632371877235940E+001, 2.99158674674558931E+001, -1.76048291444570459E+001],
        [0.0, 0.0, 0.0, 2.91258681453893331E+001, -4.57475166136864431E+001],
    ];
    let mut b = mat![
        [-6.73129467657333862E+001, 9.88512951890765947E+001],
        [0.0, -6.02527064716233127E+001],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
    ];
    let mut u = Mat::<f64>::identity(5, 5);
    let mut f = Mat::<f64>::zeros(2, 5);
    sb06nd(a.as_mut(), b.as_mut(), &[2, 2, 1], u.as_mut(), f.as_mut()).unwrap();
    // SB06ND.res, printed with F8.4.
    let expected = mat![
        [-0.4819, -0.5782, -2.7595, -3.1093, 0.0000],
        [0.2121, -0.4462, 0.7698, -1.5421, -0.5773],
    ];
    for i in 0..2 {
        for j in 0..5 {
            assert!((f[(i, j)] - expected[(i, j)]).abs() < 5e-5, "F({i},{j}) = {}", f[(i, j)]);
        }
    }
}
