//! TP-MC01QD: reference test from slicot/examples (TMC01QD.f, MC01QD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use rlicot::m::mc01::mc01qd;

#[test]
fn tp_mc01qd() {
    let r = mc01qd(&[2.0, 2.0, -1.0, 2.0, 1.0], &[1.0, -1.0, 1.0]).unwrap();
    assert_eq!(r.db, 2);
    let q = &r.rq[r.db..];
    let rem = &r.rq[..r.db];
    for (x, e) in q.iter().zip([1.0, 3.0, 1.0]) {
        assert!((x - e).abs() < 5e-5);
    }
    for (x, e) in rem.iter().zip([1.0, 0.0]) {
        assert!((x - e).abs() < 5e-5);
    }
}
