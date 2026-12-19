# Rust vs Fortran benchmark report page

Run the criterion benchmarks (`rlicot-ref/benches/rust_vs_fortran.rs`) for
every `Case` and publish the results as `docs/benchmark.html`: a heading per
routine with a table of size | Rust | Fortran | Rust/Fortran, grouped by
chapter, with a summary table and machine/build information at the top.
`docs/index.html` gets a link to it.

## Questions

Asked:
1. Where does the report go? [`docs/benchmark.html`, linked at the top of the requirements index `docs/index.html` (user changed the name from benchmarks.html mid-task)]
2. `docs/index.html` is a StrictDoc export that re-exports overwrite. How is the link kept? [The generator inserts it between marker comments and is re-run after a StrictDoc export]
3. Measurement budget? [Quick: 10 samples, 0.5 s warm-up, 1 s measurement per point]
4. Wait for wave-2 group p23 (SB10DD/SD/ZP) before the run? [Yes]
5. Summary table at the top? [Yes]
6. Machine and build information? [Yes]
7. Confidence intervals? [No]
8. Group by chapter? [Yes]

Defaults (not asked; change on request):
9. Which statistic is reported? [Criterion's mean point estimate]
10. Time units? [Chosen per value: ns, µs, ms or s, three significant digits]
11. Ratio direction? [Rust time / Fortran time: below 1 means Rust is faster]
12. Summary ratio per routine? [Geometric mean of the per-size ratios]
13. Where does the generator live? [`tools/bench_report.py`, standard library only, reading `$CARGO_TARGET_DIR/criterion/*/{rust,fortran}/*/new/estimates.json`]
14. Routines with no criterion data (bench not run or failed)? [Listed in the page as "no data", never silently dropped]
15. Commit the criterion raw data? [No: only the generated page and the index link]

## TODOs

- [x] Save this plan in `plans/`
- [x] `tools/bench_report.py` generates `docs/benchmark.html` and the index link
- [x] Merge p23 and check off wave 2 in `plans/20261218_173616_complete-slicot-port.md`
- [ ] Run the full benchmark suite with the quick settings
- [ ] Generate and commit `docs/benchmark.html` and the `docs/index.html` link
