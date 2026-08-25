#!/bin/bash
R=/users/home/rog32/wt/gpr_optim/elja-final
CLS=/users/home/rog32/var/scratch/2026-08/uma-baker24-classical
export LD_LIBRARY_PATH=$R/subprojects/ira/lib:$LD_LIBRARY_PATH
CELLS=$(ls $R/bench_data/baker/endpoints-irc/ | grep -E "^[0-9]" | sort)
printf "%-24s | %-9s %-11s %-7s | %-9s %-11s %-7s | %s\n" \
  "cell" "OIE conv" "OIE bar" "OIE rmsd" "AIE conv" "AIE bar" "AIE rmsd" "classical"
for s in $CELLS; do
  ob=$( (grep -h "^$s " $HOME/fixboard_results.txt $HOME/rest_results.txt 2>/dev/null | grep -oE "bar=[0-9.eE+-]+" | cut -d= -f2 | head -1) )
  oc=$( (grep -h "^$s " $HOME/fixboard_results.txt $HOME/rest_results.txt 2>/dev/null | grep -c "Converged: yes") )
  ab=$( (cat $HOME/aie_results.txt $HOME/aie_first6.txt 2>/dev/null | grep -h "^$s " | grep -oE "bar=[0-9.eE+-]+" | cut -d= -f2 | head -1) )
  ac=$( (cat $HOME/aie_results.txt $HOME/aie_first6.txt 2>/dev/null | grep -h "^$s " | grep -c "Converged: yes") )
  cb=$(grep -hoE "Barrier energy \(eV\): [0-9.eE+-]+" $CLS/$s/gprn.out 2>/dev/null | tail -1 | awk "{print \$4}")
  ref=$R/bench_data/baker/reference_saddles/$s.xyz
  orm="-"; arm="-"
  for tag in fixboard rest; do
    f=$HOME/ira_xyz/${tag}__$s.xyz
    [ -f "$f" ] && [ -f "$ref" ] && { orm=$($HOME/iracmp "$ref" "$f" 2>/dev/null | grep -oE "rmsd=[0-9.]+" | cut -d= -f2); break; }
  done
  f=$HOME/ira_xyz/aie__$s.xyz
  [ -f "$f" ] && [ -f "$ref" ] && arm=$($HOME/iracmp "$ref" "$f" 2>/dev/null | grep -oE "rmsd=[0-9.]+" | cut -d= -f2)
  printf "%-24s | %-9s %-11s %-7s | %-9s %-11s %-7s | %s\n" \
    "$s" "${oc:-0}" "${ob:-NA}" "${orm:-NA}" "${ac:-0}" "${ab:-NA}" "${arm:-NA}" "${cb:-pending}"
done
echo
echo "OIE converged: $( (cat $HOME/fixboard_results.txt $HOME/rest_results.txt 2>/dev/null | awk "{print \$1}" | sort -u | while read c; do grep -h "^$c " $HOME/fixboard_results.txt $HOME/rest_results.txt | grep -q "Converged: yes" && echo x; done) | wc -l)/24"
echo "AIE converged: $( (cat $HOME/aie_results.txt $HOME/aie_first6.txt 2>/dev/null | awk "{print \$1}" | sort -u | while read c; do cat $HOME/aie_results.txt $HOME/aie_first6.txt | grep -h "^$c " | grep -q "Converged: yes" && echo x; done) | wc -l)/24"
