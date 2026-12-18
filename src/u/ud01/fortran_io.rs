//! Fortran list-directed input and fixed-format output used by the UD01 routines.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use std::io::{BufRead, Write};

/// Error returned when the input ends inside a record list or cannot be read
/// or parsed (a Fortran run-time I/O error, which stops the program there).
pub(super) fn read_error() -> Error {
    Error::Computation { info: 2, reason: "input read error or premature end of file" }
}

fn write_error() -> Error {
    Error::Computation { info: 2, reason: "output write error" }
}

/// Reads one record (line). Returns `None` at end of file.
fn record<R: BufRead>(r: &mut R) -> Result<Option<String>> {
    let mut s = String::new();
    match r.read_line(&mut s) {
        Ok(0) => Ok(None),
        Ok(_) => Ok(Some(s.trim_end_matches(['\n', '\r']).to_string())),
        Err(_) => Err(read_error()),
    }
}

/// `READ (NIN, FMT = '()')`: skips one record. Fails at end of file.
pub(super) fn skip_record<R: BufRead>(r: &mut R) -> Result<()> {
    record(r)?.map(|_| ()).ok_or_else(read_error)
}

/// List-directed `READ (NIN, FMT = *)` of `n` items. Items are separated by
/// blanks or commas, may carry `r*` repeat counts, and a `/` ends the list.
/// An item is `None` when it is null (the Fortran variable keeps its value).
/// Reads further records until `n` items are found; the rest of the last
/// record is discarded. Returns `Ok(None)` at end of file before any record
/// (the `END=` branch) and an error at end of file inside the list.
pub(super) fn read_list<R: BufRead>(r: &mut R, n: usize) -> Result<Option<Vec<Option<String>>>> {
    let mut items = Vec::with_capacity(n);
    let mut first = true;
    while items.len() < n {
        let Some(line) = record(r)? else {
            return if first { Ok(None) } else { Err(read_error()) };
        };
        first = false;
        let (body, slash) = match line.find('/') {
            Some(p) => (&line[..p], true),
            None => (line.as_str(), false),
        };
        let fields: Vec<&str> = body.split(',').collect();
        let last = fields.len() - 1;
        for (f, field) in fields.iter().enumerate() {
            let toks: Vec<&str> = field.split_whitespace().collect();
            if toks.is_empty() {
                // Empty field between commas (or before the first) is a null value.
                if f < last && items.len() < n {
                    items.push(None);
                }
                continue;
            }
            for t in toks {
                let (count, value) = match t.split_once('*') {
                    Some((c, v)) => (c.parse::<usize>().map_err(|_| read_error())?, v),
                    None => (1, t),
                };
                for _ in 0..count {
                    if items.len() < n {
                        items.push(if value.is_empty() { None } else { Some(value.to_string()) });
                    }
                }
            }
        }
        if slash {
            break;
        }
    }
    items.resize(n, None);
    Ok(Some(items))
}

/// Parses a Fortran real constant (accepts `D` and `d` exponents).
pub(super) fn parse_real(s: &str) -> Result<f64> {
    s.replace(['D', 'd'], "E").parse::<f64>().map_err(|_| read_error())
}

/// Parses a Fortran integer constant.
pub(super) fn parse_int(s: &str) -> Result<i64> {
    s.trim_start_matches('+').parse::<i64>().map_err(|_| read_error())
}

/// Fortran `Iw` edit descriptor: right-justified, `*` filled on overflow.
pub(super) fn fmt_i(v: usize, w: usize) -> String {
    let s = v.to_string();
    if s.len() > w { "*".repeat(w) } else { format!("{s:>w$}") }
}

/// Fortran `D15.7` edit descriptor as written by gfortran (`0.1234567D+01`).
pub(super) fn fmt_d15_7(x: f64) -> String {
    if x.is_nan() {
        return format!("{:>15}", "NaN");
    }
    if x.is_infinite() {
        return format!("{:>15}", if x < 0.0 { "-Infinity" } else { "Infinity" });
    }
    let (digits, exp) = if x == 0.0 {
        ("0000000".to_string(), 0i32)
    } else {
        let e = format!("{:.6e}", x.abs());
        let (m, ex) = e.split_once('e').unwrap();
        (m.replace('.', ""), ex.parse::<i32>().unwrap() + 1)
    };
    let sign = if x.is_sign_negative() && x != 0.0 { "-" } else { "" };
    let expo = if exp.abs() <= 99 {
        format!("D{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        format!("{}{:03}", if exp < 0 { '-' } else { '+' }, exp.abs())
    };
    format!("{:>15}", format!("{sign}0.{digits}{expo}"))
}

/// Text as the UD01 printers use it: the first 72 characters, trailing blanks
/// removed but at least `min` characters kept.
pub(super) fn trimmed_text(text: &str, min: usize) -> String {
    let t: Vec<char> = text.chars().take(72).collect();
    let mut l = t.len();
    while l > min && t[l - 1] == ' ' {
        l -= 1;
    }
    t[..l].iter().collect()
}

/// Writes one record.
pub(super) fn put<W: Write>(w: &mut W, line: &str) -> Result<()> {
    writeln!(w, "{line}").map_err(|_| write_error())
}

/// `FORMAT (5X, 5(6X, I2, 7X))` for the column indices `j1..=j2` (1-based).
pub(super) fn column_header(j1: usize, j2: usize) -> String {
    let mut s = " ".repeat(5);
    for (k, j) in (j1..=j2).enumerate() {
        if k > 0 {
            s.push_str(&" ".repeat(7));
        }
        s.push_str(&" ".repeat(6));
        s.push_str(&fmt_i(j, 2));
    }
    s
}

/// `FORMAT (1X, I2, 2X, 5D15.7)` for row `i` (1-based) and its values.
pub(super) fn row_line(i: usize, vals: impl Iterator<Item = f64>) -> String {
    let mut s = format!(" {}  ", fmt_i(i, 2));
    for v in vals {
        s.push_str(&fmt_d15_7(v));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn d15_7() {
        assert_eq!(fmt_d15_7(1.0), "  0.1000000D+01");
        assert_eq!(fmt_d15_7(-1.1), " -0.1100000D+01");
        assert_eq!(fmt_d15_7(0.0), "  0.0000000D+00");
        assert_eq!(fmt_d15_7(12.0), "  0.1200000D+02");
        assert_eq!(fmt_d15_7(1.25e-3), "  0.1250000D-02");
        assert_eq!(fmt_d15_7(9.99999996), "  0.1000000D+02");
        assert_eq!(fmt_d15_7(1e200), "  0.1000000+201");
    }

    #[test]
    fn list_spans_records_and_discards_rest() {
        let mut c = Cursor::new("1.0D0 2\n\n3 4 5\n6\n");
        let v = read_list(&mut c, 3).unwrap().unwrap();
        assert_eq!(v, vec![Some("1.0D0".into()), Some("2".into()), Some("3".into())]);
        let v = read_list(&mut c, 1).unwrap().unwrap();
        assert_eq!(v, vec![Some("6".into())]);
        assert_eq!(read_list(&mut c, 1).unwrap(), None);
    }

    #[test]
    fn list_nulls_repeats_slash() {
        let mut c = Cursor::new("1,,2*7 /\n");
        let v = read_list(&mut c, 6).unwrap().unwrap();
        assert_eq!(v, vec![Some("1".into()), None, Some("7".into()), Some("7".into()), None, None]);
        let mut c = Cursor::new("1 2\n");
        assert!(read_list(&mut c, 3).is_err());
        assert_eq!(parse_real("1.2D+01").unwrap(), 12.0);
    }

    #[test]
    fn text_and_headers() {
        assert_eq!(trimmed_text("Matrix A   ", 1), "Matrix A");
        assert_eq!(trimmed_text("   ", 0), "");
        assert_eq!(column_header(1, 2), "            1              2");
        assert_eq!(row_line(3, [1.0].into_iter()), "  3    0.1000000D+01");
    }
}
