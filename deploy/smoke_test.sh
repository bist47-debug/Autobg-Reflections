#!/usr/bin/env bash
# Check a running service: health + the same car in option A and B, with timings.
#   bash deploy/smoke_test.sh http://localhost:8100 /path/car.png /path/car_shadow.png
set -e
URL="${1:-http://localhost:8100}"; CAR="$2"; SH="$3"
KEY=(); [ -n "$AUTOBG_API_KEY" ] && KEY=(-H "X-API-Key: $AUTOBG_API_KEY")
echo "== health"; curl -fs "${KEY[@]}" "$URL/health"; echo
[ -z "$CAR" ] && { echo "(give a car PNG + shadow PNG to test processing)"; exit 0; }
SHF=(); [ -n "$SH" ] && SHF=(-F "shadow=@$SH")
for OPT in A B A B; do
  curl -fs "${KEY[@]}" -o "/tmp/smoke_$OPT.jpg" -D /tmp/smoke_h.txt -F "car=@$CAR" "${SHF[@]}" -F "option=$OPT" "$URL/v1/reflect"
  echo "option $OPT: $(grep -i -E 'x-autobg-view|x-process-ms' /tmp/smoke_h.txt | tr -d '\r' | tr '\n' ' ') -> /tmp/smoke_$OPT.jpg"
done
echo "(first call after a start can be ~1-2 s slower; the rest should be ~2.5-3 s on an RTX 5060 Ti)"
