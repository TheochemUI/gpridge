#!/bin/bash
OUT=$HOME/aie_master.txt; : > $OUT
for d in $HOME/uma_aie/*/; do s=$(basename $d); L=$d/run.log; [ -f "$L" ] || continue
  b=$(grep -hoE "Barrier energy \(eV\): [0-9.eE+-]+" $L | tail -1 | awk "{print \$4}")
  c=$(grep -h "^Converged:" $L | tail -1 | cut -c1-16)
  o=$(grep -oE "Outer relaxation iterations: [0-9]+" $L | tail -1 | awk "{print \$4}")
  k=$(grep -oE "Oracle calls: [0-9]+" $L | tail -1 | awk "{print \$3}")
  [ -n "$b" ] && printf "%-26s bar=%-11s %-16s outers=%-6s calls=%s\n" "$s" "$b" "${c:-none}" "${o:-?}" "${k:-?}" >> $OUT
done
echo "AIE=$(wc -l < $OUT) conv=$(grep -c "Converged: yes" $OUT)"
