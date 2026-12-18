//! Typed errors replacing the Fortran INFO argument (SRS-004).
//! Reference: plans/20261218_165926_crate-setup-aux-and-ma-routines.md

use std::fmt;

/// Error reported by an RLICOT routine.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// An argument was invalid (Fortran INFO < 0). Holds the argument name.
    IllegalArgument(&'static str),
    /// The computation failed (Fortran INFO > 0). Holds the INFO code and a description.
    Computation { info: i32, reason: &'static str },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::IllegalArgument(a) => write!(f, "illegal value of argument {a}"),
            Error::Computation { info, reason } => write!(f, "INFO = {info}: {reason}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
