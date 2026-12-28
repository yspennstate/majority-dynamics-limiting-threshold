"""Exact checks of the finite combinatorial statements used in the paper.

`python3 check.py` needs Python 3 and a C++17 compiler.  All counts are integers.
Pass rule, fixed before the first run:
  check_graph.py  no failure with the paper's diagonal rule, and at least one
                  failure with each of the two altered rules;
  sim exact       on every run, at most half as many flips as initially
                  disagreeing edges; every finite initial component of the
                  enhancement graph (not spreading over a quarter of the torus)
                  has a footprint of at most three times its size, within
                  sup-distance 1 of it.
The script exits with status 1 if any item fails.  These checks test the
statements on finite tori; they are not part of the proofs.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(HERE, "sim")


def main():
    subprocess.run(["c++", "-std=c++17", "-O2", "-o", SIM, os.path.join(HERE, "sim.cpp")], check=True)
    ok = True
    for mode in ("right", "wrong", "none"):
        r = subprocess.run([sys.executable, os.path.join(HERE, "check_graph.py"), mode, "1500", "7"],
                           capture_output=True, text=True)
        print(r.stdout.strip())
        ok = ok and r.returncode == 0
    for p in ("0.3", "0.5", "0.65", "0.8"):
        out = subprocess.run([SIM, "exact", "64", p, "200"], check=True, capture_output=True,
                             text=True).stdout.split()
        over, comps, foot, far, flips = (int(v) for v in out[:5])
        good = over == 0 and foot == 0 and far == 0 and comps > 0
        ok = ok and good
        print("p=%s: %d flips, %d finite components, runs over the flip bound %d, "
              "footprints over 3m %d, far vertices %d, largest footprint ratio %s %s"
              % (p, flips, comps, over, foot, far, out[6], "PASS" if good else "FAIL"))
    print("ALL PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
