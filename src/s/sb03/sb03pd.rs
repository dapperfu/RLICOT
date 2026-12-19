//! SB03PD: discrete-time Lyapunov equation solver with separation estimate (SSS-SB03PD).
//! Reference: Req: SSS-SB03PD, plans/20261218_173616_complete-slicot-port.md

use super::sb03md::{sb03md, Sb03md, Sb03mdFact, Sb03mdJob};
use crate::error::Result;
use crate::types::{Dico, Trans};
use faer::MatMut;

/// SB03PD: solve `op(A)'*X*op(A) - X = scale*C` and/or estimate
/// `sepd(op(A), op(A)')`. Arguments and outputs as [`sb03md`] with
/// `Dico::Discrete` (`sep` holds SEPD).
///
/// Purpose: SLICOT's discrete-only entry point to the Lyapunov solver.
/// Rationale: The Fortran body is step for step SB03MD with DICO = 'D' (DGEES, MB01RD, SB03MX, DLACON), so it delegates.
/// Constraints: The Fortran overwrites INFO = N+1 with the INFO of its second MB01RD call, so it never reports
/// near-reciprocal eigenvalues; this port keeps that information in `perturbed`.
/// Reference: Req: SSS-SB03PD, plans/20261218_173616_complete-slicot-port.md
pub fn sb03pd(
    job: Sb03mdJob,
    fact: Sb03mdFact,
    trana: Trans,
    a: MatMut<'_, f64>,
    u: MatMut<'_, f64>,
    c: MatMut<'_, f64>,
) -> Result<Sb03md> {
    sb03md(Dico::Discrete, job, fact, trana, a, u, c)
}
