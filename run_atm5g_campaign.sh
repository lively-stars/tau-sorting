#!/bin/zsh
# Serial 5-group opacity-binning campaign for the cross-atmosphere matrix.
# Per atmosphere: seeds 0 and 1 (best-of-two), cap 5, staged path, beam 3, topo on,
# freeze-top on, window [-5,3], smooth 15. No eval/time cap (1e6 ~= unlimited; the
# search stops on its own convergence). Seed-0 pass over all atmospheres first, then
# seed-1, so a partial campaign still gives a complete matrix.
cd "$(dirname "$0")" || exit 1
mkdir -p trees/atm5g runs_atm5g
exec >> runs_atm5g/campaign.log 2>&1
echo "[campaign] $(date '+%F %T') start; git=$(git rev-parse --short HEAD 2>/dev/null) dirty=$(git status --porcelain 2>/dev/null | wc -l | tr -d ' ')"

if ! command -v uv >/dev/null; then
  echo "[campaign] uv not on PATH; aborting"; exit 1
fi

atms=(G2_1D K4_p05 mean_atmosphere_group_01 mean_atmosphere_group_02 mean_atmosphere_group_03 \
      mean_atmosphere_group_04 mean_atmosphere_group_05 mean_atmosphere_group_06 \
      mean_atmosphere_group_07 mean_atmosphere_group_08 mean_atmosphere_group_09 mean_atmosphere_group_10)

for seed in 0 1; do
  for atm in ${atms[@]}; do
    tag="${atm}_s${seed}"
    log="runs_atm5g/${tag}.log"
    if [[ -s "trees/atm5g/${tag}.json" ]]; then
      echo "[campaign] $(date '+%F %T') SKIP  ${tag} (tree already saved)"
      continue
    fi
    echo "[campaign] $(date '+%F %T') START ${tag}"
    if uv run python qrad_optimize.py \
         --model "${atm}.dat" \
         --max-groups 5 \
         --max-evals 1000000 \
         --max-seconds 1000000 \
         --seed "${seed}" \
         --save-tree "trees/atm5g/${tag}.json" \
         --plot "runs_atm5g/${tag}" \
         > "${log}" 2>&1; then
      echo "[campaign] $(date '+%F %T') DONE  ${tag}  $(grep -E '^  rms:' "${log}" | tail -1)"
    else
      echo "[campaign] $(date '+%F %T') FAIL  ${tag}  (see ${log})"
    fi
  done
done
echo "[campaign] $(date '+%F %T') ALL DONE"
