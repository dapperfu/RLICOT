//! BLAS/LAPACK subset used by SLICOT, on faer views (SRS-007).
//! Names follow the reference routines; vectors are faer columns (pass
//! `row.transpose()` for a row). Reference: plans/20261218_171119_mb01-and-blas-helpers.md

pub mod aux;
pub mod dgecon;
pub mod dgeqlf;
pub mod dgetrf;
pub mod dgetri;
pub mod dgetrs;
pub mod dlacn2;
pub mod dlarf;
pub mod dlarfg;
pub mod dlatrs;
pub mod dormql;
pub mod dtrcon;
pub mod level1;
pub mod level2;
pub mod level3;
