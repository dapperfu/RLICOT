//! Enums for Fortran CHARACTER mode parameters (SRS-008).
//! Reference: plans/20261218_171119_mb01-and-blas-helpers.md

/// Which part of a matrix a routine acts on (Fortran 'U', 'L', other).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Upper,
    Lower,
    Full,
}

/// Triangle of a matrix (Fortran UPLO = 'U' or 'L').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Uplo {
    Upper,
    Lower,
}

/// Side of a multiplication or permutation (Fortran SIDE = 'L', 'R', 'B').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
    Both,
}

/// Transposition (Fortran TRANS = 'N', or 'T'/'C', identical for real data).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trans {
    No,
    Yes,
}

/// Whether a triangular matrix has an implicit unit diagonal (Fortran DIAG = 'U', 'N').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Diag {
    NonUnit,
    Unit,
}

/// System type (Fortran DICO = 'C' or 'D').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dico {
    Continuous,
    Discrete,
}
