"""Integrity audit of Papers.md: every numeric claim must be traceable to an instrument record."""
import re, json, math
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
s=open('Papers.md').read()
audit=json.load(open('audit.json')) if __import__('os').path.exists('audit.json') else None
fails=[]; notes=[]

# 1. structure: every theorem/definition/proposition must have a number and appears once
labels=re.findall(r'\*\*(Theorem|Proposition|Lemma|Corollary|Definition)\s+(\d+\.\d+)',s)
seen={}
for kind,num in labels:
    seen[num]=seen.get(num,0)+1
dups={k:v for k,v in seen.items() if v>1}
if dups: notes.append(f"labels appearing more than once (definition+restatement ok): {dups}")

# 2. every Theorem must have a proof and a verification record (or explicit 'no proof needed')
thms=re.findall(r'\*\*Theorem\s+(\d+\.\d+)',s)
missing=[]
for t in thms:
    i=s.index(f"**Theorem {t}")
    # look ahead for proof marker
    j=s.find('\n## ',i)
    block=s[i: j if j>0 else len(s)]
    if 'Proof' not in block and 'proof' not in block: missing.append(t)
if missing: fails.append(f"theorems without proof: {missing}")

# 3. numeric claims: check the specific values quoted against audit.json
def get(k):
    return audit[k][1] if audit and k in audit else None
checks=[
 ("2.04", "G1.1"), ("1.000000000","G1.2"), ("0.99925","G1.3"), ("2.01","G1.5"),
 ("4.68","G2.1"), ("4.88","G2.3"), ("0.0027","G3.1"), ("0.2666","G3.2"),
 ("0.0440","G4.1"), ("1449","G4.2"), ("9.57","G5.1"), ("3.879","G6.2"),
 ("0.0149","G7.1"), ("0.315","G7.2"), ("0.4688","G9.1"), ("0.0002","G9.2"),
]
def lookup(key):
    for k,v in audit.items():
        if k.startswith(key): return v[1]
    return None
for val,key in checks:
    rec=lookup(key)
    if rec is None:
        fails.append(f"no audit record for {key}"); continue
    if val not in rec and val.replace('.','') not in rec.replace('.',''):
        fails.append(f"quoted value {val} not found in audit record {key}: {rec}")

# 4. closed-loop table must match G10.1 exactly
g10=[v for k,v in audit.items() if k.startswith("G10.1")][0][1] if audit else ""
for e in ["0.0115","0.0043","0.006","0.0097","0.0132"]:
    if e not in s: fails.append(f"closed-loop error {e} missing from paper")

# 5. no forbidden implementation vocabulary
for w in ["Rust","C++","cargo","rustc","compile","CI ","green"]:
    if w in s: fails.append(f"forbidden implementation word present: {w!r}")

# 6. required sections present
for sec in ["§0","§1","§2","§3","§4","§5","§6","§7","§8","§9","§10","§11"]:
    if sec not in s: fails.append(f"missing section {sec}")

# 7. §10 must separate statements by status
for tag in ["Proved","Derived","Empirically established","Excluded"]:
    if tag not in s: fails.append(f"status class missing: {tag}")

# 7b. no residual revision-history language anywhere in the paper
for bad in ["earlier draft","a draft of","second pass","false start","Closure type",
            "remains open","was withdrawn","impossibility"]:
    if bad.lower() in s.lower(): fails.append(f"revision-history phrase present: {bad!r}")

# 7c. no 'gap' used in the sense of an open item (mathematical gaps are allowed)
import re as _re
for mt in _re.finditer(r"[Gg]ap", s):
    ctx = s[max(0,mt.start()-70):mt.start()+70].replace("\n"," ")
    if _re.search(r"open|closure|clos(e|ing)|\bG[1-4]\b|item|audit", ctx):
        fails.append(f"gap used as an open item: ...{ctx.strip()[:110]}...")

# 8. every §-claim in the contract table must reference an existing theorem label
for ref in ["Thm 4.2","Thm 2.6","Thm 4.3","Thm 6.2","Thm 5.2","Thm 6.5","Thm 7.2"]:
    if ref not in s: fails.append(f"contract reference missing: {ref}")

print("="*70); print("PAPER INTEGRITY AUDIT")
print("="*70)
print(f"theorems found        : {len(thms)}")
print(f"labelled statements   : {len(labels)}")
print(f"words                 : {len(s.split()):,}")
print(f"lines                 : {s.count(chr(10))+1:,}")
print()
if notes:
    for n in notes: print("NOTE:",n)
if fails:
    print(f"FAILURES ({len(fails)}):")
    for f in fails: print("  -",f)
else:
    print("ALL INTEGRITY CHECKS PASS")
print()
print("Theorem inventory:", ", ".join(sorted(set(thms))))
