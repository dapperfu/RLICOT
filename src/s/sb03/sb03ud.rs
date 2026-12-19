//! SB03UD: solve the discrete-time Lyapunov equation
//! `op(A)'*X*op(A) - X = scale*C` with condition and error estimates (SSS-SB03UD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::sb03qd::{Sb03qdFact, Sb03qdLyapun};
use super::sb03td::{sb03td_impl, Sb03td, Sb03tdJob};
use crate::error::Result;
use crate::types::{Trans, Uplo};
use faer::{MatMut, MatRef};

/// SB03UD: solve `op(A)'*X*op(A) - X = scale*C` and/or estimate `sepd`, the
/// reciprocal condition number and the forward error bound. Arguments and
/// outputs as for [`super::sb03td`]; `x` is also used as workspace (and
/// restored) by the SB03SD error bound.
///
/// Purpose: expert driver for the discrete-time Lyapunov equation.
/// Rationale: The Fortran differs from SB03TD only in SB03MX, SB03SY and
/// SB03SD replacing SB03MY, SB03QY and SB03QD, so the SB03TD body is shared.
/// Assumptions: for `Factored`, `t` is in Schur canonical form.
/// Constraints: no workspace arguments.
/// Reference: plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb03ud(
    job: Sb03tdJob,
    fact: Sb03qdFact,
    trana: Trans,
    uplo: Uplo,
    lyapun: Sb03qdLyapun,
    scale: f64,
    a: MatRef<'_, f64>,
    t: MatMut<'_, f64>,
    u: MatMut<'_, f64>,
    c: MatRef<'_, f64>,
    x: MatMut<'_, f64>,
) -> Result<Sb03td> {
    sb03td_impl(true, job, fact, trana, uplo, lyapun, scale, a, t, u, c, x)
}
