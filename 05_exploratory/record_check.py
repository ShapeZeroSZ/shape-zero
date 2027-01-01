#!/usr/bin/env python3
"""
record_check.py -- EXPLORATORY. The check-in's second tool: checks the written record of this folder against git, without running anything.

  CITED     every commit named in this folder's documents and script docstrings exists (a name written only in digits counts if it is a commit, since it could be a number)
  PICTURES  every picture shown in the documents exists
  SCRIPTS   every script named in the documents exists
  KEPT      for every commit that committed predictions before a run: each line of its predictions (the script's docstring, or the *_PREDICTIONS.md file) is still
            there word for word today, and the commit itself holds no printout or picture of the script it pre-registers. A script counts as pre-registered by a
            commit if the commit wrote or changed its docstring; usage lines are not predictions
  OUTSIDE   the commits of this phase changed nothing outside this folder except the claim index
  FOLDER    what the folder holds;  BRANCH  how far this branch is from main, if main is known here
Added 2027-01-01: a commit whose message reads "predictions for <script>, committed before any run" counts too (d553222 was written so, and was missed).
usage: python3 record_check.py
"""
import ast, re, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; FIRST = "c9112b4"     # the first commit of the exploratory phase (2026-12-31)


def git(*a): return subprocess.run(["git", "-C", str(ROOT)] + list(a), capture_output=True, text=True).stdout


def doc(text):
    try: return ast.get_docstring(ast.parse(text), clean=False) or ""
    except SyntaxError: return ""


def lines(t): return [l.strip() for l in t.splitlines() if l.strip()]


def main():
    mds = sorted(HERE.glob("*.md")); texts = {p.name: p.read_text() for p in mds}; texts.update({p.name: doc(p.read_text()) for p in HERE.glob("*.py")})
    cited = {}
    for name, t in texts.items():
        for m in re.finditer(r"(?<![#\w])([0-9a-f]{7})(?![\w])", t):
            h = m.group(1)
            if (re.search(r"\d", h) and re.search(r"[a-f]", h)) or (h.isdigit() and git("cat-file", "-t", h).strip() == "commit"): cited.setdefault(h, set()).add(name)
    bad = [h for h in cited if git("cat-file", "-t", h).strip() != "commit"]
    print("CITED     %d commits named; missing: %s" % (len(cited), ", ".join("%s (%s)" % (h, ", ".join(sorted(cited[h]))) for h in bad) or "none"))
    pics = {m for t in (texts[p.name] for p in mds) for m in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", t)}; gone = sorted(p for p in pics if not (HERE / p).exists())
    print("PICTURES  %d shown; missing: %s" % (len(pics), ", ".join(gone) or "none"))
    named = {m for t in (texts[p.name] for p in mds) for m in re.findall(r"`(?:05_exploratory/)?([A-Za-z0-9_]+\.py)`", t)}; gone = sorted(s for s in named if not (HERE / s).exists())
    print("SCRIPTS   %d named; missing: %s" % (len(named), ", ".join(gone) or "none"))
    pre = [l.split("\t", 1) for l in git("log", "--reverse", "--format=%h\t%s", FIRST + "^..HEAD", "--", "05_exploratory").splitlines() if re.search(r"(predictions|expectations)( for \S+,)? committed", l)]
    changed = 0; held = 0
    for h, subject in pre:
        files = [l.split("\t") for l in git("show", "--name-status", "--format=", h).splitlines() if l.startswith(("A", "M")) and "\t05_exploratory/" in "\t" + l.split("\t")[-1]]
        paths = [f[-1] for f in files]
        keep = [p for p in paths if p.endswith("_PREDICTIONS.md") or (p.endswith(".py") and doc(git("show", "%s:%s" % (h, p))) != doc(git("show", "%s^:%s" % (h, p))))]
        stems = {Path(p).stem for p in keep if p.endswith(".py")}
        results = [p for p in paths if (p.endswith(".png") or "_output" in p) and any(Path(p).stem.startswith(s.replace("_test", "").replace("_check", "")) for s in stems)]
        held += bool(results)
        for p in keep:
            old = git("show", "%s:%s" % (h, p)); now = (ROOT / p).read_text() if (ROOT / p).exists() else ""
            if p.endswith(".py"): old, now = doc(old), doc(now)
            if not re.search(r"PREDICTION|EXPECT|mark", old, re.I): continue
            lost = [l for l in lines(old) if l not in set(lines(now)) and not l.startswith("usage:")]
            if lost: changed += 1; print("KEPT?     %s %s: %d line(s) of the committed predictions are not there word for word today, first: %r" % (h, p, len(lost), lost[0][:150]))
        if results: print("KEPT?     %s holds results of the script it pre-registers: %s" % (h, ", ".join(results)))
    print("KEPT      %d pre-registration commits; predictions changed afterwards in %d file(s); results inside a pre-registration commit: %d" % (len(pre), changed, held))
    allc = git("log", "--format=%h", FIRST + "^..HEAD").split(); here = git("log", "--format=%h", FIRST + "^..HEAD", "--", "05_exploratory").split()
    out = sorted({l for c in git("log", "--format=%h", FIRST + "^..HEAD").split() for l in git("show", "--name-only", "--format=", c).splitlines() if l and not l.startswith(("05_exploratory/", "00_START_HERE/CLAIM_INDEX"))})
    print("OUTSIDE   %d commits since %s (%d touching this folder, %d only the claim index); files changed outside this folder and the claim index: %s" % (len(allc), FIRST, len(here), len(allc) - len(here), ", ".join(out) or "none"))
    n = lambda pat: len(list(HERE.glob(pat)))
    print("FOLDER    %d scripts, %d saved printouts (%d more kept from first runs, before a fix), %d pictures, %d documents" % (n("*.py"), n("*_output.txt"), n("*_output_first.txt"), n("*.png"), n("*.md")))
    if git("rev-parse", "--verify", "-q", "origin/main").strip():
        ahead = int(git("rev-list", "--count", "origin/main..HEAD")); before = int(git("rev-list", "--count", "origin/main.." + FIRST + "^")); has = bool(git("ls-tree", "origin/main", "05_exploratory").strip())
        days = git("log", "--format=%ad", "--date=short", "origin/main.." + FIRST + "^").split()
        print("BRANCH    %d commits not on main, %d of them from before this phase (%s to %s); main %s this folder; main's last commit: %s" % (ahead, before, min(days, default="-"), max(days, default="-"), "has" if has else "does not have", git("log", "-1", "--format=%ad %s", "--date=short", "origin/main").strip()[:90]))


if __name__ == "__main__":
    main()
