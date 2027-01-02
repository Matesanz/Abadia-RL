#!/bin/bash
# rondas.sh <última>: la ronda 0 se aprende de la guía sola; en cada una de las siguientes la alumna juega la mitad del
# tiempo, la guía la corrige, y estudia todo lo apuntado hasta entonces. Si se para, sigue por donde iba.
set -eo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
carpeta=${CARPETA:-modelos/guia}
partidas=${PARTIDAS:-90}
minutos=${MINUTOS:-7}
python=${PYTHON:-uv run}
mkdir -p "$carpeta"
datos=()
for r in $(seq 0 "$1"); do
  anterior=$carpeta/$((r - 1)).pt
  red=() desde=()
  if [ "$r" -gt 0 ]; then red=(--alumna "$anterior") desde=(--desde "$anterior"); fi
  [ -f "$carpeta/$r.npz" ] || $python imitacion/recoge.py "$carpeta/$r.npz" "${red[@]}" --partidas "$partidas" --semilla $((1000000 + r * 1000))
  datos+=("$carpeta/$r.npz")
  [ -f "$carpeta/$r.pt" ] && continue
  $python imitacion/estudia.py "$carpeta/$r.pt" "${datos[@]}" "${desde[@]}" --minutos "$minutos"
  $python imitacion/mide_alumna.py "$carpeta/$r.pt"
done
