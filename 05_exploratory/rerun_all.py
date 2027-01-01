#!/usr/bin/env python3
"""
rerun_all.py -- EXPLORATORY. The check-in tool: runs every script in this folder that has a saved printout again, and compares the two.

Each script runs in a throw-away copy of this folder, beside links to the repository's other folders (read only), so no saved printout or picture is touched. Lines about running time are ignored. Verdicts:
  same      every line identical
  rounding  the words are identical, and every number agrees to 1 part in a million or is rounding-size in both (below 1e-9)
  DIFFERS   anything else; the first differing lines are shown
  FAILED / OUT OF TIME
The printouts kept from a first run, before a fix (*_output_first.txt), are not re-run: the scripts that made them were changed, and git has both.
Not re-run either: this tool's own printout, and record_check.py's, which reads git and so changes with every commit.
Scripts that use every core themselves run one at a time, beside the others. Progress goes to the screen; the table, in name order, to the printout.
usage: python3 rerun_all.py [seconds allowed per script, default 600] [words: only scripts whose names contain one of them]
"""
import os, re, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent; NUM = re.compile(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?"); LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 600
SPECIAL = {"two_wheels": "two_wheels_score.py"}; SKIP = {"rerun_all_output.txt", "record_check_output.txt"}; MORE = {"crossed_machine_output.txt": [[], ["again"]]}      # a second run with this word was added to the same printout


def script(out):
    b = out.name[:-len("_output.txt")]; names = [SPECIAL[b]] if b in SPECIAL else [b + e for e in (".py", "_test.py", "_check.py")]
    return next((n for n in names if (HERE / n).exists()), None)


def lines(text): return [l.rstrip() for l in text.splitlines() if l.strip() and not re.match(r"(real|user|sys)\s", l)]


def near(a, b):
    if NUM.sub("#", a) != NUM.sub("#", b): return False
    for x, y in zip(map(float, NUM.findall(a)), map(float, NUM.findall(b))):
        if abs(x - y) > 1e-6 * max(abs(x), abs(y)) and max(abs(x), abs(y)) > 1e-9: return False
    return True


def one(out):
    s = script(out); t = time.time()
    if s is None: return out.name, None, "NO SCRIPT", 0, []
    with tempfile.TemporaryDirectory() as d:
        w = Path(d) / HERE.name; shutil.copytree(HERE, w, ignore=shutil.ignore_patterns("__pycache__", "*.png")); got = ""
        for other in HERE.parent.iterdir():
            if other.name not in (HERE.name, ".git"): (Path(d) / other.name).symlink_to(other)
        for args in MORE.get(out.name, [[]]):
            try: r = subprocess.run([sys.executable, s] + args, cwd=w, capture_output=True, text=True, timeout=LIMIT, env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"))
            except subprocess.TimeoutExpired: return out.name, s, "OUT OF TIME", time.time() - t, []
            if r.returncode: return out.name, s, "FAILED", time.time() - t, r.stderr.strip().splitlines()[-3:]
            got += r.stdout
    a, b = lines(out.read_text()), lines(got); dt = time.time() - t
    if a == b: return out.name, s, "same", dt, []
    bad = [(x, y) for x, y in zip(a, b) if not near(x, y)]
    if not bad and len(a) == len(b): return out.name, s, "rounding", dt, []
    return out.name, s, "DIFFERS", dt, ["%d lines saved, %d now" % (len(a), len(b))] * (len(a) != len(b)) + [w for x, y in bad[:2] for w in ("saved: " + x[:170], "now:   " + y[:170])]


def main():
    outs = [o for o in sorted(HERE.glob("*_output.txt")) if o.name not in SKIP and (not sys.argv[2:] or any(w in (script(o) or o.name) for w in sys.argv[2:]))]; tally = {}; rows = []; own = lambda o: script(o) is not None and "Pool(" in (HERE / script(o)).read_text()      # scripts that already use every core go one at a time
    with ThreadPoolExecutor(os.cpu_count() or 1) as many, ThreadPoolExecutor(1) as single:
        for f in as_completed([(single if own(o) else many).submit(one, o) for o in outs]):
            name, s, v, dt, why = f.result(); tally[v] = tally.get(v, 0) + 1; rows.append((s or name, v, dt, why)); print("%-12s %-36s %6.1f s" % (v, s or name, dt), file=sys.stderr, flush=True)
    for s, v, dt, why in sorted(rows):
        print("%-12s %-36s %6.1f s" % (v, s, dt))
        for w in why: print("             " + w)
    print("RERUN  %d printouts: %s" % (len(outs), ", ".join("%s %d" % (k, n) for k, n in sorted(tally.items(), key=lambda kv: -kv[1]))))
    sys.exit(any(k not in ("same", "rounding") for k in tally))


if __name__ == "__main__":
    main()
