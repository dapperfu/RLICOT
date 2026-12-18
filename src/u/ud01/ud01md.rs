//! UD01MD: print a real matrix row by row (SSS-UD01MD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::fortran_io::{column_header, fmt_i, put, row_line, trimmed_text};
use crate::error::{Error, Result};
use faer::MatRef;
use std::io::Write;

/// UD01MD: writes `a` to `nout` in the SLICOT layout, `l` (1..=5) columns per
/// block, each element as Fortran `D15.7` (7 significant figures). The title
/// line is `text` (first 72 characters, trailing blanks removed) followed by
/// the dimensions. A write failure gives `Error::Computation` (INFO = 2).
///
/// Purpose: Port of SLICOT UD01MD with the Fortran unit replaced by a writer.
/// Reference: Req: SSS-UD01MD, plans/20261218_173616_complete-slicot-port.md
pub fn ud01md<W: Write>(l: usize, nout: &mut W, a: MatRef<'_, f64>, text: &str) -> Result<()> {
    let (m, n) = (a.nrows(), a.ncols());
    if m < 1 {
        return Err(Error::IllegalArgument("M"));
    }
    if n < 1 {
        return Err(Error::IllegalArgument("N"));
    }
    if !(1..=5).contains(&l) {
        return Err(Error::IllegalArgument("L"));
    }
    let t = trimmed_text(if text.is_empty() { " " } else { text }, 1);
    put(nout, &format!(" {t} ({}X{})", fmt_i(m, 2), fmt_i(n, 2)))?;
    put(nout, "")?;
    let mut j1 = 0;
    while j1 < n {
        let j2 = (j1 + l).min(n);
        put(nout, &column_header(j1 + 1, j2))?;
        for i in 0..m {
            put(nout, &row_line(i + 1, (j1..j2).map(|j| a[(i, j)])))?;
        }
        put(nout, " ")?;
        j1 = j2;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn blocks_of_two() {
        let a = mat![[1.0, -2.0, 3.0]];
        let mut out = Vec::new();
        ud01md(2, &mut out, a.as_ref(), "A  ").unwrap();
        let s = String::from_utf8(out).unwrap();
        let want = " A ( 1X 3)\n\n            1              2\n  1    0.1000000D+01 -0.2000000D+01\n \n            3\n  1    0.3000000D+01\n \n";
        assert_eq!(s, want);
    }

    #[test]
    fn errors() {
        let a = faer::Mat::<f64>::zeros(1, 1);
        assert_eq!(ud01md(6, &mut Vec::new(), a.as_ref(), "x"), Err(Error::IllegalArgument("L")));
        let z = faer::Mat::<f64>::zeros(0, 1);
        assert_eq!(ud01md(1, &mut Vec::new(), z.as_ref(), "x"), Err(Error::IllegalArgument("M")));
    }
}
