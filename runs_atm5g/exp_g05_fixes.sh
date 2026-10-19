#!/bin/zsh
# Two fixes for the g05 diagonal: (1) warm-start from g06's winning tree + refine,
# (2) a fresh run with the frozen top cut released (--no-freeze-top).
cd "$(dirname "$0")/.." || exit 1
uv run python qrad_optimize.py --model mean_atmosphere_group_05.dat \
  --load-tree trees/atm5g/mean_atmosphere_group_06_s1.json \
  --max-groups 5 --max-evals 1000000 --max-seconds 1000000 --seed 0 \
  --save-tree trees/atm5g/mean_atmosphere_group_05_warmstart.json \
  --plot runs_atm5g/mean_atmosphere_group_05_warmstart \
  > runs_atm5g/mean_atmosphere_group_05_warmstart.log 2>&1
uv run python qrad_optimize.py --model mean_atmosphere_group_05.dat \
  --no-freeze-top \
  --max-groups 5 --max-evals 1000000 --max-seconds 1000000 --seed 0 \
  --save-tree trees/atm5g/mean_atmosphere_group_05_nofreeze.json \
  --plot runs_atm5g/mean_atmosphere_group_05_nofreeze \
  > runs_atm5g/mean_atmosphere_group_05_nofreeze.log 2>&1
echo "g05 fixes done"
