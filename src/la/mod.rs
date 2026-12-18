//! BLAS/LAPACK subset used by SLICOT, on faer views (SRS-007).
//! Names follow the reference routines; vectors are faer columns (pass
//! `row.transpose()` for a row). Reference: plans/20261218_171119_mb01-and-blas-helpers.md

pub mod aux;
pub mod dlaexc;
pub mod dlaic1;
pub mod dlanv2;
pub mod dlarf;
pub mod dlarfg;
pub mod dlartg;
pub mod dlasy2;
pub mod dorghr;
pub mod dorgqr;
pub mod dtrexc;
pub mod level1;
pub mod level2;
pub mod level3;
