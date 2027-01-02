#!/bin/bash
# rounds.sh <last>: round 0 is learned from the guide alone; in each later one the student plays half of the time, the
# guide corrects it, and it studies everything recorded so far. If stopped, it continues where it left off.
set -eo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
folder=${FOLDER:-models/guide}
games=${GAMES:-90}
minutes=${MINUTES:-7}
python=${PYTHON:-uv run}
mkdir -p "$folder"
data=()
for r in $(seq 0 "$1"); do
  previous=$folder/$((r - 1)).pt
  net=() init_from=()
  if [ "$r" -gt 0 ]; then net=(--student "$previous") init_from=(--init-from "$previous"); fi
  [ -f "$folder/$r.npz" ] || $python imitation/collect.py "$folder/$r.npz" "${net[@]}" --games "$games" --seed $((1000000 + r * 1000))
  data+=("$folder/$r.npz")
  [ -f "$folder/$r.pt" ] && continue
  $python imitation/study.py "$folder/$r.pt" "${data[@]}" "${init_from[@]}" --minutes "$minutes"
  $python imitation/measure_student.py "$folder/$r.pt"
done
