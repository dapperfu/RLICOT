//! TP-IB03BD: reference test from slicot/examples (TIB03BD.f, IB03BD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[path = "data/ib03_example.rs"]
mod data;

use data::{IB03_SEED, IB03_U, IB03_Y};
use faer::MatRef;
use rlicot::i::ib03::{ib03bd, Ib03Init};

/// Purpose: Reproduce TIB03BD (NOBR=10, N=4, NN=12, INIT='B').
/// Rationale: The fit is a 1000-iteration nonconvex optimization; the vectorized
/// kernels reorder sums, so iteration counts and the parameters (many local
/// minima of equal quality) need not match the printed ones. The printed norm
/// 0.3048502 is itself build dependent: the prebuilt reference SLICOT library
/// gives 0.29380 (70 iterations) on this data and Rust 0.29383, so the residual
/// norm is checked to 5% of the .res value; IWARN = 12 must match.
/// Reference: plans/20261218_173616_complete-slicot-port.md
#[test]
fn tp_ib03bd() {
    let u = MatRef::from_column_major_slice(&IB03_U, 1024, 1);
    let y = MatRef::from_column_major_slice(&IB03_Y, 1024, 1);
    let (nn, n, l, m) = (12, 4, 1, 1);
    let lx = (nn * (l + 2) + 1) * l + n * (l + m + 1) + l * m;
    let mut x = vec![0.0; lx];
    let r = ib03bd(Ib03Init::Both, 10, Some(n), nn, 500, 1000, 0, u, y, &mut x, 1e-5, 1e-5, IB03_SEED).unwrap();
    assert!((r.fnorm - 0.3048502).abs() < 0.05 * 0.3048502, "{r:?}");
    assert_eq!(r.rcond.len(), 5);
    assert_eq!(r.iwarn, 12);
}
