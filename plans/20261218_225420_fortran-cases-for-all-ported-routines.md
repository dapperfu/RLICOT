# Fortran comparison cases for every ported routine

The coverage test reports 280 of 309 public routines without a `Case` in
`rlicot-ref`. This plan adds them in parallel with one agent per group.

## Questions (answered with defaults; user asked to start, with as many parallel agents as possible)

1. One registry file per group (`rlicot-ref/src/cases/gNN.rs`) so agents never edit the same file? [Yes]
2. Group size? [25 groups of 6-18 routines, by SLICOT family; finer groups cost more build time than they save]
3. Each agent in its own git worktree and branch? [Yes; merged into main afterwards]
4. Share one prebuilt `libslicot.a` instead of compiling Fortran per worktree? [Yes, via `RLICOT_REF_SLICOT_LIB`]
5. Share one cargo target directory to avoid 25 concurrent full builds on 8 cores? [Yes]
6. May agents change `src/` (the Rust port) when a mismatch is a real port bug? [No: report it, mark the case, leave the port alone]
7. How should a genuine mismatch be recorded? [Keep the case, exclude it with a `known_mismatch` note, list it in the agent report]
8. Illegal-argument inputs? [Where both sides can detect them, per the existing rules (8-row operand for shape errors)]
9. Benchmarks for every case? [Yes, every Case is benchmarked automatically; agents choose sizes]
10. Routines whose Rust signature has no Fortran equivalent (e.g. `nf01by_size`)? [Adapter maps to the Fortran call the Rust helper replaces; if none, note it]
11. Commit rules in agents? [One commit per edit, project commit template]

## Groups

```
g01 ab01md ab01nd ab01od ab04md ab05md ab05nd ab05od ab05pd ab05qd ab05rd ab05sd
g02 ab07md ab07nd ab08md ab08nd ab08nx ab09dd ab09ix ab09jv ab09jw ab09jx ab09kx
g03 ab13cd ab13dd ab13dx ab13ed ab13fd ab13md ag07bd ag08bd ag08by
g04 bb01ad bb02ad bb03ad bb04ad bd01ad bd02ad de01od de01pd df01md dk01md fd01ad
g05 dg01md dg01nd dg01ny dg01od fb01qd fb01rd fb01sd fb01td fb01vd
g06 ib01my ib01nd ib01od ib01oy ib01px ib01py ud01bd ud01cd ud01dd ud01md ud01nd
g07 mb02cd mb02cu mb02cv mb02cx mb02cy mb02dd mb02ed mb02fd mb02gd mb02hd mb02id mb02jd mb02kd mb02md mb02ny mb02od
g08 mb02pd mb02qd mb02qy mb02rd mb02rz mb02sd mb02sz mb02td mb02tz mb02ud mb02uu mb02uv mb02vd mb02wd mb02xd mb02yd
g09 mb03md mb03my mb03nd mb03ny mb03od mb03oy mb03pd mb03py mb03qd mb03qx
g10 mb03qy mb03rd mb03rx mb03ry mb03sd mb03ud mb03vd mb03vy mb03wd mb03wx
g11 mb04dy mb04gd mb04id mb04iy mb04jd mb04kd mb04ld mb04md mb04nd mb04ny mb04od mb04ow mb04ox
g12 mb04oy mb04py mb04tt mb04tu mb04tv mb04tw mb04ty mb04ud mb04vx mb04xy mb04yw mb04zd mb05nd mb05od mb05oy
g13 mc01md mc01nd mc01od mc01pd mc01py mc01qd mc01rd mc01sd mc01sw mc01sx mc01sy mc01td mc01vd mc01wd
g14 mc03md mc03nx mc03ny md03ad md03ba md03bd md03bf md03bx
g15 nf01ad nf01ay nf01ba nf01be nf01bs nf01bu nf01bv nf01bw nf01bx nf01by nf01by_size
g16 sb01bx sb01by sb01md sb02cx sb02md sb02mr sb02ms sb02mu sb02mv
g17 sb02mw sb02nd sb02od sb02ou sb02ov sb02ow sb02ox sb02oy sb02ru
g18 sb03mu sb03mv sb03mw sb03mx sb03my sb03or sb03ov sb03oy sb06nd sb09md
g19 sb04mr sb04mu sb04mw sb04my sb04nd sb04nv sb04nw sb04nx sb04ny
g20 sb04px sb04py sb04qr sb04qu sb04qy sb04rv sb04rw sb04rx sb04ry
g21 sb08gd sb08hd sb08md sb08my sb08nd sb08ny sb10jd sb10ld sb10pd sb10rd sb10td sb10ud sb10wd
g22 sg02ad sg03ax sg03ay sg03bw sg03bx sg03by tb03ay tb04bv tb04bw tb04bx tb05ad
g23 tb01id tb01md tb01nd tb01td tb01ty tb01ud tb01vy tb01wd tb01xd tb01yd tb01zd
g24 tc01od tc04ad tc05ad td03ay td05ad tf01md tf01mx tf01my tf01nd tf01od tf01pd tf01qd tf01rd
g25 tg01ad tg01bd tg01cd tg01dd tg01ed tg01fd tg01hd tg01hx tg01id tg01jd tg01wd
```

## TODO

- [x] Save this plan to `plans/`
- [x] Let `rlicot-ref/build.rs` link a prebuilt `libslicot.a` from `RLICOT_REF_SLICOT_LIB`
- [x] Split the registry: `cases::all()` over `cases.rs` and per-group files `cases/g01.rs`..`g25.rs`
- [x] Agents write the 25 group files
- [x] Merge the agent branches; coverage and comparison pass (309 routines, 20 seeds; 16 cases skipped as known_mismatch)
