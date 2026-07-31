#!/usr/bin/env python3
"""Pair two fleet result files on cell id and report convergence and calls.

Usage: pair.py BASELINE NEW [--ref REF_CSV]

Only cells present in both files are compared, so a partial NEW file reports
on its own prefix rather than crediting the arm with cells it never ran.
"""
import sys


def load(path):
    out = {}
    for line in open(path):
        f = line.split()
        if not f or "/" not in f[0]:
            continue
        out[f[0]] = dict(x.split("=", 1) for x in f[1:] if "=" in x)
    return out


def conv(d):
    return d.get("conv") == "1"


def calls(d):
    v = d.get("evals", "NA")
    return int(v) if v.isdigit() else None


def main():
    base, new = load(sys.argv[1]), load(sys.argv[2])
    common = sorted(set(base) & set(new))
    print(f"paired cells          {len(common)}")
    bc = sum(1 for c in common if conv(base[c]))
    nc = sum(1 for c in common if conv(new[c]))
    print(f"converged  baseline   {bc}/{len(common)}")
    print(f"converged  new        {nc}/{len(common)}")

    both = [c for c in common if conv(base[c]) and conv(new[c])
            and calls(base[c]) and calls(new[c])]
    if both:
        be = [calls(base[c]) for c in both]
        ne = [calls(new[c]) for c in both]
        mb, mn = sum(be) / len(be), sum(ne) / len(ne)
        print(f"\non {len(both)} converged in both arms:")
        print(f"  mean calls          {mb:.1f} -> {mn:.1f}  ({(mn/mb-1)*100:+.1f}%)")
        print(f"  median calls        {sorted(be)[len(be)//2]} -> {sorted(ne)[len(ne)//2]}")
        fewer = sum(1 for c in both if calls(new[c]) < calls(base[c]))
        same = sum(1 for c in both if calls(new[c]) == calls(base[c]))
        print(f"  fewer/equal/more    {fewer}/{same}/{len(both)-fewer-same}")

    gained = [c for c in common if not conv(base[c]) and conv(new[c])]
    lost = [c for c in common if conv(base[c]) and not conv(new[c])]
    print(f"\nnewly converged       {len(gained)}")
    print(f"newly failing         {len(lost)}  {lost[:10]}")


if __name__ == "__main__":
    main()
