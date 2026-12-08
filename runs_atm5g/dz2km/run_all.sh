#!/bin/zsh
# Re-optimize every campaign atmosphere on its 2 km resampling: seeds 0 and 1 cold, plus a warm
# start from the paper's 10 km winner (released tree). Campaign settings: --max-groups 5, no
# eval/time caps. JOBS (default 2) runs in parallel via xargs -P -- each process peaks at
# ~3.9 GB, so keep JOBS * 4 GB well under RAM. Resumable (skips trees that exist).
cd "$(dirname "$0")/../.." || exit 1
JOBS=${JOBS:-2}
D=runs_atm5g/dz2km
mkdir -p "$D/logs" trees/atm5g_dz2km
uv run python - > "$D/jobs.txt" <<'PY'
import json
p = json.load(open("runs_atm5g/paper_v2.json"))
for atm in p["matrix"]["atms"]:
    rel = p["winners"][atm]["tree"]
    warm = "runs_atm5g/released_trees/" + rel.replace("/", "__").replace(".json", "") + ".json"
    print(f"{atm} s0 -")
    print(f"{atm} s1 -")
    print(f"{atm} warm {warm}")
PY
echo "=== dz2km campaign START $(date) jobs=$JOBS ==="
xargs -P "$JOBS" -L 1 "$D/run_one.sh" < "$D/jobs.txt"
echo "=== dz2km campaign END $(date) ==="
