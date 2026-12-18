//! BLAS/LAPACK subset used by SLICOT, on faer views (SRS-007).
//! Names follow the reference routines; vectors are faer columns (pass
//! `row.transpose()` for a row). Reference: plans/20261218_171119_mb01-and-blas-helpers.md

pub mod aux;
pub mod dgebal;
pub mod dgelq2;
pub mod dgeqr2;
pub mod dger;
pub mod dgerq2;
pub mod dlange;
pub mod dlansy;
pub mod dlarf;
pub mod dlarfg;
pub mod dnrm2;
pub mod dorm2r;
pub mod dorml2;
pub mod dormr2;
pub mod idamax;
pub mod level1;
pub mod level2;
pub mod level3;
