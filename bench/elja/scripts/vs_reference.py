#!/usr/bin/env python3
"""Compare a fleet result file against the published reference CSV.

Usage: vs_ref.py RESULTS_TXT REFERENCE_CSV

Pairs on (spin, mol_id). Only cells present in the results file are counted,
so a partial run reports on its own prefix.
"""
import csv
import sys


def load_results(path):
    out = {}
    for line in open(path):
        f = line.split()
        if not f or "/" not in f[0]:
            continue
        spin, idx = f[0].split("/")
        d = dict(x.split("=", 1) for x in f[1:] if "=" in x)
        out[(spin, idx)] = d
    return out


def load_ref(path):
    out = {}
    for r in csv.DictReader(open(path)):
        spin = "singlet" if r["spin"].startswith("singlet") else "doublet"
        out[(spin, r["mol_id"])] = r
    return out


def main():
    res, ref = load_results(sys.argv[1]), load_ref(sys.argv[2])
    common = sorted(set(res) & set(ref))
    print(f"cells run                {len(common)}")

    rconv = [c for c in common if ref[c]["success"] == "true"]
    nconv = [c for c in common if res[c].get("conv") == "1"]
    print(f"converged, reference     {len(rconv)}/{len(common)}")
    print(f"converged, this work     {len(nconv)}/{len(common)}")

    both = [c for c in common
            if c in set(rconv) and c in set(nconv)
            and res[c].get("evals", "NA").isdigit()]
    if not both:
        print("no jointly converged cells yet")
        return
    ne = [int(res[c]["evals"]) for c in both]
    re_ = [int(ref[c]["pes_calls"]) for c in both]
    mn, mr = sum(ne) / len(ne), sum(re_) / len(re_)
    print(f"\npaired on                {len(both)} converged in both")
    print(f"mean calls               {mn:.1f} against {mr:.1f}")
    print(f"median calls             {sorted(ne)[len(ne)//2]} against {sorted(re_)[len(re_)//2]}")
    print(f"excess                   {(mn/mr-1)*100:+.1f}%")
    fewer = sum(1 for c in both if int(res[c]["evals"]) < int(ref[c]["pes_calls"]))
    same = sum(1 for c in both if int(res[c]["evals"]) == int(ref[c]["pes_calls"]))
    print(f"fewer / equal / more     {fewer} / {same} / {len(both)-fewer-same}")


if __name__ == "__main__":
    main()
