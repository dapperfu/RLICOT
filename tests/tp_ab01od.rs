//! TP-AB01OD: reference test from slicot/examples (TAB01OD.f, AB01OD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::a::ab01::{ab01od, Ab01odStages};

#[test]
fn tp_ab01od() {
    // TAB01OD reads A column by column.
    let mut a = mat![
        [17.0, 24.0, 1.0, 8.0, 15.0],
        [23.0, 5.0, 7.0, 14.0, 16.0],
        [4.0, 6.0, 13.0, 20.0, 22.0],
        [10.0, 12.0, 19.0, 21.0, 3.0],
        [11.0, 18.0, 25.0, 2.0, 9.0],
    ]
    .transpose()
    .to_owned();
    let mut b = mat![[-1.0, -4.0], [4.0, 9.0], [-9.0, -16.0], [16.0, 25.0], [-25.0, -36.0]];
    let mut u = Mat::<f64>::zeros(0, 0);
    let (mut ncont, mut ks) = (0, Vec::new());
    ab01od(Ab01odStages::Forward, false, false, a.as_mut(), b.as_mut(), u.as_mut(), &mut ncont, &mut ks, 0.0).unwrap();
    let ea = mat![
        [12.8848, 3.2345, 11.8211, 3.3758, -0.8982],
        [4.4741, -12.5544, 5.3509, 5.9403, 1.4360],
        [14.4576, 7.6855, 23.1452, 26.3872, -29.9557],
        [0.0, 1.4805, 27.4668, 22.6564, -0.0072],
        [0.0, 0.0, -30.4822, 0.6745, 18.8680],
    ];
    let eb = mat![[31.1199, 47.6865], [3.2480, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]];
    assert_eq!(ks, vec![2, 2, 1]);
    assert!((&a - &ea).norm_max() < 5e-4, "{a:?}");
    assert!((&b - &eb).norm_max() < 5e-4, "{b:?}");
}
