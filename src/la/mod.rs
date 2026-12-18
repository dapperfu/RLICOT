//! BLAS/LAPACK subset used by SLICOT, on faer views (SRS-007).
//! Names follow the reference routines; vectors are faer columns (pass
//! `row.transpose()` for a row). Reference: plans/20261218_171119_mb01-and-blas-helpers.md

pub mod aux;
pub mod dgecon;
pub mod dgeequ;
pub mod dgehrd;
pub mod dgelq2;
pub mod dgelsy;
pub mod dgeqpf;
pub mod dgeqrf;
pub mod dgerfs;
pub mod dgerqf;
pub mod dgetrf;
pub mod dgetri;
pub mod dgetrs;
pub mod dlacn2;
pub mod dlaic1;
pub mod dlange;
pub mod dlansy;
pub mod dlantr;
pub mod dlaqge;
pub mod dlarf;
pub mod dlarfg;
pub mod dlartg;
pub mod dlarz;
pub mod dlasr;
pub mod dnrm2;
pub mod dorgqr;
pub mod dormqr;
pub mod dormrq;
pub mod dormrz;
pub mod dpotrf;
pub mod dpotrs;
pub mod dpttrf;
pub mod dpttrs;
pub mod drot;
pub mod dsymv;
pub mod dtrcon;
pub mod dtrsm;
pub mod dtzrzf;
pub mod idamax;
pub mod level1;
pub mod level2;
pub mod level3;
pub mod zlacn2;
