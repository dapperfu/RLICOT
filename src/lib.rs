//! RLICOT: a pure-Rust port of the SLICOT library (SRS-001, SRS-002).
//!
//! Routines are grouped by SLICOT chapter (SRS-009). Matrices are faer views
//! (SRS-005, SRS-007); Fortran mode characters are enums (SRS-008).
//! Reference: plans/20261218_165926_crate-setup-aux-and-ma-routines.md

pub mod a;
pub mod aux;
pub mod b;
pub mod d;
pub mod error;
pub mod f;
pub mod i;
pub mod la;
pub mod m;
pub mod n;
pub mod s;
pub mod t;
pub mod types;
pub mod u;

pub use error::Error;
