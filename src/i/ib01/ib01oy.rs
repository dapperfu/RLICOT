//! IB01OY: ask the user to confirm the system order found by IB01OD (SSS-IB01OY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use std::io::{BufRead, Write};

fn read_line<R: BufRead>(input: &mut R) -> Result<String> {
    let mut s = String::new();
    match input.read_line(&mut s) {
        Ok(0) | Err(_) => Err(Error::Computation { info: 1, reason: "terminal input ended" }),
        Ok(_) => Ok(s),
    }
}

/// IB01OY: shows the singular values `sv` and the estimated order `n`, asks
/// whether to keep `n`, and if not reads a new order `0 <= n <= nmax`.
/// The dialogue runs on `input`/`output` (the Fortran uses units 5 and 6).
/// Returns the confirmed order. `sv.len()` is NS.
///
/// Errors: IllegalArgument for NS = 0, NMAX > NS or N > NS. An extra
/// Computation error (INFO = 1) is returned if `input` ends or fails, which
/// the Fortran cannot report.
///
/// Purpose: Interactive confirmation of the identified system order.
/// Rationale: Generic reader/writer keeps the routine testable and lets callers choose the terminal.
/// Reference: Req: SSS-IB01OY, plans/20261218_173616_complete-slicot-port.md
pub fn ib01oy<R: BufRead, W: Write>(nmax: usize, n: usize, sv: &[f64], input: &mut R, output: &mut W) -> Result<usize> {
    let ns = sv.len();
    if ns == 0 {
        return Err(Error::IllegalArgument("NS"));
    }
    if nmax > ns {
        return Err(Error::IllegalArgument("NMAX"));
    }
    if n > ns {
        return Err(Error::IllegalArgument("N"));
    }
    // Terminal write failures are not reportable in the Fortran either; ignore them.
    let _ = write!(output, "\n Singular values (in descending order) used to estimate the system order:\n\n");
    for chunk in sv.chunks(5) {
        let line: String = chunk.iter().map(|v| format!("{v:15.8E}")).collect();
        let _ = writeln!(output, "{line}");
    }
    let _ = write!(output, "\n Estimated order of the system,  n = {n:5}\n");
    let _ = write!(output, "\n Do you want this value of  n  to be used to determine the system matrices?\n");
    loop {
        let _ = write!(output, "\n  Type \"yes\" or \"no\":  \n");
        let _ = output.flush();
        let ans = read_line(input)?;
        match ans.trim_start().chars().next().map(|c| c.to_ascii_uppercase()) {
            Some('Y') => {
                if n <= nmax {
                    return Ok(n);
                }
                let _ = write!(output, "\n n  should be less than or equal to {nmax:5}\n");
                let _ = writeln!(output, " (It may be useful to restart with a larger tolerance.)");
                break;
            }
            Some('N') => break,
            _ => continue,
        }
    }
    loop {
        let _ = write!(output, "\n Enter the desired value of n (n <= {nmax:5});  n = \n");
        let _ = output.flush();
        let line = read_line(input)?;
        let v: i64 = match line.split_whitespace().next().and_then(|t| t.parse().ok()) {
            Some(v) => v,
            None => continue,
        };
        if v < 0 {
            let _ = write!(output, "\n n  should be larger than zero.\n");
        } else if v as usize > nmax {
            let _ = write!(output, "\n n  should be less than or equal to {nmax:5}\n");
        } else {
            return Ok(v as usize);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(nmax: usize, n: usize, answers: &str) -> Result<usize> {
        let mut out = Vec::new();
        ib01oy(nmax, n, &[3.0, 2.0, 1.0], &mut answers.as_bytes(), &mut out)
    }

    #[test]
    fn dialogue() {
        assert_eq!(run(3, 2, "yes\n"), Ok(2));
        assert_eq!(run(3, 2, "maybe\nn\n-1\n7\n1\n"), Ok(1));
        assert_eq!(run(1, 2, "y\n0\n"), Ok(0));
        assert!(run(3, 2, "").is_err());
        assert_eq!(run(4, 2, "y\n"), Err(Error::IllegalArgument("NMAX")));
    }
}
