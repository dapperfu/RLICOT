//! BLAS/LAPACK subset used by SLICOT, on faer views (SRS-007).
//! Names follow the reference routines; vectors are faer columns (pass
//! `row.transpose()` for a row). Reference: plans/20261218_171119_mb01-and-blas-helpers.md

pub mod aux;
pub mod dgecon;
pub mod dgeequ;
pub mod dgerfs;
pub mod dgerqf;
pub mod dgetrf;
pub mod dgetrs;
pub mod dlacn2;
pub mod dlange;
pub mod dlantr;
pub mod dlaqge;
pub mod dlarf;
pub mod dlarfg;
pub mod dlartg;
pub mod dlarz;
pub mod dlasr;
pub mod dormrq;
pub mod dormrz;
pub mod dtrcon;
pub mod dtrsm;
pub mod dtzrzf;
pub mod level1;
pub mod level2;
pub mod level3;
