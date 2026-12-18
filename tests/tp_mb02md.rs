//! TP-MB02MD: reference test from slicot/examples (TMB02MD.f, MB02MD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::m::mb02::{mb02md, TlsJob};

#[test]
fn tp_mb02md() {
    // M = 6, N = 3, L = 1, JOB = 'B', SDEV = 0.0.
    let data = mat![
        [0.80010, 0.39985, 0.60005, 0.89999],
        [0.29996, 0.69990, 0.39997, 0.82997],
        [0.49994, 0.60003, 0.20012, 0.79011],
        [0.90013, 0.20016, 0.79995, 0.85002],
        [0.39998, 0.80006, 0.49985, 0.99016],
        [0.20002, 0.90007, 0.70009, 1.02994],
    ];
    let mut c = Mat::<f64>::zeros(6, 4);
    c.copy_from(&data);
    let r = mb02md(TlsJob::Both, 6, 3, 0, c.as_mut(), 0.0).unwrap();
    assert_eq!(r.iwarn, 0);
    assert_eq!(r.rank, 3);
    let x = [0.5003, 0.8003, 0.2995];
    for i in 0..3 {
        assert!((r.x[(i, 0)] - x[i]).abs() < 5e-5, "x[{i}] = {}", r.x[(i, 0)]);
    }
    let s = [3.2281, 0.8716, 0.3697, 0.0001];
    for i in 0..4 {
        assert!((r.s[i] - s[i]).abs() < 5e-5, "s[{i}] = {}", r.s[i]);
    }
}
