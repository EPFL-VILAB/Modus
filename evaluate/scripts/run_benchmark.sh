#!/usr/bin/env bash
# Usage: run_benchmark.sh CONFIG DATA_ROOT OUTPUT_DIR [--resume] [--limit N] ...
set -euo pipefail
config=$1; data=$2; out=$3; shift 3
if [[ -n "${CUDA_VISIBLE_DEVICES+x}" ]]; then
    devices=$CUDA_VISIBLE_DEVICES
else
    devices=$(python -c 'import torch; print(",".join(map(str,range(torch.cuda.device_count()))))')
fi
[[ -n "$devices" && "$devices" != "-1" ]] || { echo "No visible CUDA devices" >&2; exit 1; }
[[ "$devices" != *, ]] || { echo "Empty CUDA device" >&2; exit 1; }
IFS=, read -r -a gpu <<< "$devices"
seen=,
for id in "${gpu[@]}"; do
    if [[ -z "$id" || "$id" == -* || "$id" == *[[:space:]]* || "$seen" == *",$id,"* ]]; then
        echo "Invalid or duplicate CUDA device: $id" >&2
        exit 1
    fi
    seen+="$id,"
done
n=${NUM_GPUS:-${#gpu[@]}}
[[ "$n" =~ ^[1-9][0-9]*$ && "$n" -le "${#gpu[@]}" ]] || { echo "Invalid NUM_GPUS" >&2; exit 1; }
for flag in "$@"; do
    case "$flag" in
        --shard*|--config*|--data_root*|--output_dir*) echo "Reserved launcher flag: $flag" >&2; exit 1;;
    esac
done
if [[ -f "$out/config_used.yaml" && ! -f "$out/run.json" ]]; then
    echo "Legacy outputs support scoring only. Choose a fresh directory." >&2
    exit 1
fi
mkdir -p "$out/logs"
pids=()
stop_workers() {
    trap - INT TERM HUP
    for pid in $(jobs -pr); do
        kill -TERM "$pid" 2>/dev/null || true
    done
    wait || true
    exit "$1"
}
trap 'stop_workers 130' INT
trap 'stop_workers 143' TERM
trap 'stop_workers 129' HUP
for ((i=0;i<n;i++)); do
    CUDA_VISIBLE_DEVICES=${gpu[i]} python -m evaluate.run generate --config "$config" \
        --data_root "$data" --output_dir "$out" --shard "$i/$n" "$@" \
        >> "$out/logs/generate_$i.log" 2>&1 &
    pids+=("$!")
done
failed=0
for ((i=0;i<n;i++)); do
    if ! wait "${pids[i]}"; then
        echo "Shard $i failed. See $out/logs/generate_$i.log" >&2
        failed=1
    fi
done
trap - INT TERM HUP
((failed == 0)) || exit 1
kind=$(python -c 'import json,sys; r=json.load(open(sys.argv[1])); print("smoke" if r["limit"] else r["config"]["benchmark"])' "$out/run.json")
case "$kind" in
    smoke) echo "Smoke test complete. No score written." ;;
    geneval) printf 'Score in the GenEval environment with bash evaluate/scripts/score_geneval.sh %q %q\n' "$out/images" "$data/geneval/detector" ;;
    *) python -m evaluate.run score --config "$config" --data_root "$data" --output_dir "$out" "$@" ;;
esac
