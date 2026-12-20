//! TP-IB03AD: reference test from slicot/examples (TIB03AD.f, IB03AD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

#[path = "data/ib03_example.rs"]
mod data;

use data::{IB03_SEED, IB03_U, IB03_Y};
use faer::MatRef;
use rlicot::i::ib03::{ib03ad, Ib03Init};
use rlicot::m::mb02::Stor;
use rlicot::m::md03::Md03adAlg;
use rlicot::types::Uplo;

/// Purpose: Reproduce TIB03AD (NOBR=10, N=4, NN=12, INIT='B', ALG='D', STOR='F').
/// Rationale: The fit is a 1000-iteration nonconvex optimization; the vectorized
/// kernels reorder sums, so iteration counts and the parameters (many local
/// minima of equal quality) need not match the printed ones. The residual
/// norm, which is what the identification is judged by, is checked to 1%.
/// Reference: plans/20261218_173616_complete-slicot-port.md
#[test]
fn tp_ib03ad() {
    let u = MatRef::from_column_major_slice(&IB03_U, 1024, 1);
    let y = MatRef::from_column_major_slice(&IB03_Y, 1024, 1);
    let (nn, n, l, m) = (12, 4, 1, 1);
    let lx = (nn * (l + 2) + 1) * l + n * (l + m + 1) + l * m;
    let mut x = vec![0.0; lx];
    let r = ib03ad(Ib03Init::Both, Md03adAlg::Direct(Stor::Full, Uplo::Upper), 10, Some(n), nn, 500, 1000, 0, u, y, &mut x, 1e-5, 1e-5, IB03_SEED).unwrap();
    assert!((r.fnorm - 0.2970365).abs() < 0.01 * 0.2970365, "{r:?}");
    assert_eq!(r.itercg, 0);
    assert_eq!(r.rcond.len(), 5);
}
