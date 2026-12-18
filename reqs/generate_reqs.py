import pathlib,re,sys
root=pathlib.Path(sys.argv[1]); src=root/'slicot/src'; ex=root/'slicot/examples'; out=root/'reqs'
CH={'A':'Analysis Routines','B':'Benchmark and Test Problems','D':'Data Analysis','F':'Filtering',
'I':'Identification','M':'Mathematical Routines','N':'Nonlinear Systems','S':'Synthesis Routines',
'T':'Transformation Routines','U':'Utility Routines'}
def esc(s): return s.replace(']]]','] ] ]')
def purpose(f):
    L=f.read_text(errors='replace').splitlines(); p=[];on=False
    for l in L:
        s=l[1:].strip() if l[:1] in 'Cc*' else None
        if s is None:
            if on: break
            continue
        if s=='PURPOSE': on=True; continue
        if on and re.fullmatch(r'[A-Z][A-Z ]+',s) and s!='': break
        if on: p.append(l[1:].rstrip()[4:] if len(l)>5 else '')
    return '\n'.join(p).strip('\n') or 'See source.'
import textwrap
def lit(p): return textwrap.indent(textwrap.dedent(p),'    ')
def hdr(title,uid): return f'[DOCUMENT]\nTITLE: {title}\n\n'
def req(uid,title,stmt,parent=None,comment=None):
    s=f'[REQUIREMENT]\nUID: {uid}\nSTATUS: Draft\nTITLE: {title}\nSTATEMENT: >>>\n{esc(stmt)}\n<<<\n'
    if comment: s+=f'COMMENT: >>>\n{esc(comment)}\n<<<\n'
    if parent: s+=f'RELATIONS:\n- TYPE: Parent\n  VALUE: {parent}\n'
    return s+'\n'
files=sorted(src.glob('*.f'))
routines=[f for f in files if f.stem[0].isupper()]
aux=[f for f in files if not f.stem[0].isupper()]
# SRS
srs=[('SRS-001','Complete port of SLICOT','The RLICOT library SHALL provide a Rust implementation of every routine in the SLICOT library source tree (slicot/src), totalling %d routines.'%len(files)),
('SRS-002','Pure Rust implementation','The port SHALL be implemented in Rust and SHALL NOT link to or call the original Fortran SLICOT code at runtime.'),
('SRS-003','Numerical equivalence','Each ported routine SHALL produce results numerically equivalent to the Fortran reference within a documented tolerance derived from machine precision and problem conditioning.'),
('SRS-004','Error reporting','Each ported routine SHALL report the conditions signalled by the Fortran INFO argument (illegal argument values and computational failures) through a Rust Result type with a typed error, and SHALL report warnings (e.g. IWARN) without losing computed results.'),
('SRS-005','Safe public API','The public API SHALL be safe Rust: no unsafe in public signatures, matrices passed as typed views with dimensions checked at runtime instead of separate leading-dimension arguments.'),
('SRS-006','Workspace management','Ported routines SHALL allocate internal workspace themselves; callers SHALL NOT be required to supply DWORK/IWORK/LDWORK arguments. An optional workspace-reuse API MAY be provided.'),
('SRS-007','Linear algebra backend','BLAS and LAPACK functionality required by SLICOT SHALL be provided through a documented Rust backend, selectable without changing the public API.'),
('SRS-008','Mode parameters as enums','Fortran CHARACTER mode parameters (e.g. JOBZ, UPLO, DICO) SHALL be mapped to Rust enums.'),
('SRS-009','Module organisation','Routines SHALL be organised into Rust modules by SLICOT chapter (A, B, D, F, I, M, N, S, T, U).'),
('SRS-010','Reference tests','Every routine that has an example program and data in slicot/examples SHALL have an automated test reproducing that example and comparing against the .res reference output.'),
('SRS-011','Traceability','Each Rust function SHALL carry a source comment referencing the requirement UID it implements and the original SLICOT routine name.'),
('SRS-012','Licence','The port SHALL be distributed under a licence compatible with SLICOT\'s GPL (version 2 or later).'),
('SRS-013','Documentation','Each public Rust function SHALL have rustdoc documentation derived from the SLICOT PURPOSE, ARGUMENTS, METHOD and FURTHER COMMENTS sections.')]
(out/'srs').mkdir(parents=True,exist_ok=True)
t=hdr('RLICOT System Requirements','')+''.join(req(u,ti,s) for u,ti,s in srs)
(out/'srs/rlicot_system.sdoc').write_text(t)
(out/'sss').mkdir(exist_ok=True); (out/'tp').mkdir(exist_ok=True)
groups={}
for f in routines: groups.setdefault(f.stem[0],[]).append(f)
tp=hdr('RLICOT Test Plan','')
for c,fs in sorted(groups.items()):
    d=hdr(f'SLICOT Chapter {c}: {CH[c]} - Rust Port','')
    for f in fs:
        n=f.stem; uid=f'SSS-{n}'
        d+=req(uid,f'Port {n}',f'RLICOT SHALL provide a Rust implementation of SLICOT routine {n} (slicot/src/{f.name}) that satisfies the following purpose::\n\n'+lit(purpose(f)),'SRS-001')
        if (ex/f'T{n}.f').exists():
            tp+=req(f'TP-{n}',f'Reference test for {n}',f'An automated Rust test SHALL run the example of slicot/examples/T{n}.f with input {n}.dat and compare the output against {n}.res within the tolerance of SRS-003.',uid)
    (out/f'sss/chapter_{c}.sdoc').write_text(d)
d=hdr('SLICOT Auxiliary Routines - Rust Port','')
for f in aux:
    d+=req(f'SSS-AUX-{f.stem.upper()}',f'Port {f.stem}',f'RLICOT SHALL provide a Rust equivalent of auxiliary routine {f.stem} (slicot/src/{f.name})::\n\n'+lit(purpose(f)),'SRS-001')
(out/'sss/auxiliary.sdoc').write_text(d)
(out/'tp/reference_tests.sdoc').write_text(tp)
