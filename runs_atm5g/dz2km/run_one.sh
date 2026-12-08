#!/bin/zsh
# One 2 km optimization: run_one.sh <atm> <tag s0|s1|warm> <seed-tree or -> ; resumable (skips existing tree).
# Waits while system free memory < MIN_FREE_PCT (one process peaks at ~3.9 GB).
cd "$(dirname "$0")/../.." || exit 1
atm=$1 tag=$2 seed_tree=$3
D=runs_atm5g/dz2km
out="trees/atm5g_dz2km/${atm}_${tag}.json" log="$D/logs/${atm}_${tag}.log"
[ -f "$out" ] && { echo "SKIP  $atm $tag"; exit 0; }
MIN_FREE_PCT=${MIN_FREE_PCT:-30}
while (( $(memory_pressure | awk -F': ' '/free percentage/{print $2+0}') < MIN_FREE_PCT )); do sleep 30; done
seed=0; [ "$tag" = s1 ] && seed=1
extra=(); [ "$seed_tree" != "-" ] && extra=(--load-tree "$seed_tree")
echo "START $atm $tag $(date +%H:%M:%S)"
if uv run python "$D/qrad_optimize_dz2km.py" --model "${atm}.dat" "${extra[@]}" \
    --max-groups 5 --max-evals 1000000 --max-seconds 1000000 --seed "$seed" \
    --save-tree "$out" > "$log" 2>&1; then
  echo "DONE  $atm $tag $(grep -o 'rms: [0-9.e+-]* -> [0-9.e+-]*' "$log" | tail -1) $(date +%H:%M:%S)"
else
  echo "FAIL  $atm $tag (see $log) $(date +%H:%M:%S)"
fi
