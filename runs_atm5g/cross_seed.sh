#!/bin/zsh
# Cross-seed pass (5-group campaign): warm-start each atmosphere's optimization from the best
# foreign tiling of its matrix column (runs_atm5g/cross_seed_plan.txt) and refine; save as
# trees/atm5g/<atm>_s2.json so build_matrix.py picks it up as an extra native candidate.
# Resumable (skips existing _s2 trees), serial, no eval/time caps. Ends by rebuilding the matrix.
cd "$(dirname "$0")/.." || exit 1
LOG=runs_atm5g/cross_seed.log
echo "=== cross-seed pass START $(date) ===" >> "$LOG"
while IFS=$'\t' read -r atm src tree; do
  [ -z "$atm" ] && continue
  out="trees/atm5g/${atm}_s2.json"
  if [ -f "$out" ]; then
    echo "SKIP  $atm (exists $out)" >> "$LOG"
    continue
  fi
  echo "START $atm from $src ($tree) $(date +%H:%M:%S)" >> "$LOG"
  if uv run python qrad_optimize.py --model "${atm}.dat" \
      --load-tree "$tree" \
      --max-groups 5 --max-evals 1000000 --max-seconds 1000000 --seed 0 \
      --save-tree "$out" --plot "runs_atm5g/${atm}_s2" \
      > "runs_atm5g/${atm}_s2.log" 2>&1; then
    rms=$(grep -o "rms: [0-9.e+-]* -> [0-9.e+-]*" "runs_atm5g/${atm}_s2.log" | tail -1)
    echo "DONE  $atm $rms $(date +%H:%M:%S)" >> "$LOG"
  else
    echo "FAIL  $atm (see runs_atm5g/${atm}_s2.log) $(date +%H:%M:%S)" >> "$LOG"
  fi
done < runs_atm5g/cross_seed_plan.txt
echo "=== rebuilding matrix (campaign + cross trees) $(date) ===" >> "$LOG"
PYTHONPATH=. uv run python runs_atm5g/matrix/build_matrix.py >> "$LOG" 2>&1
echo "=== cross-seed pass END $(date) ===" >> "$LOG"
