#!/usr/bin/env bash
# Walk through the evaluation process end to end.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}

banner() { printf '\n\033[1m== %s ==\033[0m\n' "$1"; }

banner "1. Unit tests (metrics, gates, cascade, ablation, gate integrity)"
$PY -m unittest discover -s tests -q

banner "2. Fast suite -- what runs on every pull request"
$PY -m iue_eval run --suite fast --resamples 200 --name demo-fast

banner "3. Full suite -- nightly: every module, system level, oracle ablation"
$PY -m iue_eval run --suite full --resamples 300 --name demo-baseline \
    --save-baseline reports/baseline.json

banner "4. Do the gates have teeth? Fault 1: detector cannot read stage-1 text"
set +e
$PY -m iue_eval run --suite fast --resamples 150 --no-stage1-injection \
    --name demo-fault-placement | sed -n '/^gates:/,$p' | head -6
set -e

banner "5. Fault 2: router thresholds misconfigured (0.60 / 0.95)"
set +e
$PY -m iue_eval run --suite full --resamples 150 --complexity-thresholds 0.6,0.95 \
    --baseline reports/baseline.json --name demo-fault-router \
    | sed -n '/^gates:/,$p' | head -8
set -e

banner "6. Where the end-to-end headroom is"
$PY - <<'PYEOF'
import json
d = json.load(open("reports/demo-baseline.json"))
for row in d["ablation"]["rows"]:
    if row.get("headroom_pts") is None:
        continue
    base = row.get("baseline_on_subset")
    print("  %-18s %-16s baseline %-6s -> %.3f  (%+.2f pts, n=%d)"
          % (row["configuration"], row.get("subset", "full corpus"),
             "-" if base is None else "%.3f" % base, row["acceptable"],
             row["headroom_pts"], row["n"]))
print("\n  total IUE cost: %.1f pts" % d["ablation"]["total_iue_cost_pts"])
PYEOF

banner "Reports"
ls -1 reports/*.md
