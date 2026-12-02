#!/bin/zsh
# Copy the private app assets from the TReNDS cluster into .local/ and verify every SHA-256.
#   app/api/tools/fetch_private_assets.sh [--uni original|compact] [--skip-weights] [--with-caches]
# original (default): the licensed UNI2-h checkpoint, 2.73 GB. compact: the verified fp16 copy, 1.37 GB.
# CONCH is always the original checkpoint (0.80 GB). Refuses to run without enough free disk space.
set -euo pipefail

UNI_SHA=6e077eda234bebc595868d918d3458d9dd32a050199b0ff04443b2f46a0a3b1e
CONCH_SHA=40a9644b9ba0e83a74576e0a5e5f7313599fa9c9cdaf3c20f8a3e271b0e9ae7c
R=${MAGSET_ROOT:?Set MAGSET_ROOT to the cluster project root}
S=$R/runs/ssl-vl-supplied-92491c87
RUN=$R/runs/app-backend-20261201
HOST=${APP_CLUSTER_HOST:?Set APP_CLUSTER_HOST to your SSH alias for the cluster}
UNI_REMOTE=$S/hub/models--MahmoodLab--UNI2-h/snapshots/d517a8dd47902dd7c308b3c36f63bce47e7b9a43/pytorch_model.bin
CONCH_REMOTE=$S/hub/models--MahmoodLab--conch/snapshots/f9ca9f877171a28ade80228fb195ac5d79003357/pytorch_model.bin
HEADROOM_MB=1500

uni_mode=original; weights=1; caches=0
while (( $# )); do
  case $1 in
    --uni) uni_mode=$2; shift 2;;
    --skip-weights) weights=0; shift;;
    --with-caches) caches=1; shift;;
    *) echo "unknown option $1" >&2; exit 2;;
  esac
done
[[ $uni_mode == original || $uni_mode == compact ]] || { echo "--uni must be original or compact" >&2; exit 2; }

ROOT=${0:A:h:h:h:h}
LOCAL=$ROOT/.local
umask 077

free_mb() { df -m "$LOCAL" | awk 'NR==2 {print $4}'; }
need_space() {
  local need=$1 free; free=$(free_mb)
  if (( free < need + HEADROOM_MB )); then
    echo "Not enough disk space: ${free} MB free, need ${need} MB plus ${HEADROOM_MB} MB headroom." >&2
    exit 1
  fi
}
check_sha() {
  local file=$1 expected=$2 actual
  actual=$(shasum -a 256 "$file" | awk '{print $1}')
  if [[ $actual != "$expected" ]]; then rm -f "$file"; echo "SHA-256 mismatch for ${file:t}" >&2; exit 1; fi
}
fetch() {  # fetch REMOTE LOCAL EXPECTED_SHA
  local remote=$1 target=$2 expected=$3
  if [[ -f $target ]] && [[ $(shasum -a 256 "$target" | awk '{print $1}') == "$expected" ]]; then
    echo "ok (present): ${target#$ROOT/}"; return
  fi
  mkdir -p "${target:h}"
  scp -q "$HOST:$remote" "$target.partial"
  check_sha "$target.partial" "$expected"
  mv "$target.partial" "$target"; chmod 600 "$target"
  echo "ok (copied, SHA-256 verified): ${target#$ROOT/}"
}

echo "== bundles and sample photos"
need_space 20
mkdir -p "$LOCAL/bundles" "$LOCAL/app-samples"
rsync -a "$HOST:$RUN/bundles/" "$LOCAL/bundles/"
rsync -a "$HOST:$RUN/samples/" "$LOCAL/app-samples/"

if (( caches )); then
  echo "== feature caches"
  need_space 80
  mkdir -p "$LOCAL/app-cache"
  rsync -a "$HOST:$S/outputs/cache/uni2.npz" "$HOST:$R/runs/dual-native-20261130/cache/conch_native.npz" \
    "$HOST:$R/data/processed/manifest.csv" "$LOCAL/app-cache/"
fi

if (( weights )); then
  echo "== encoder weights (licensed; private storage only)"
  if [[ $uni_mode == original ]]; then
    need_space 3600
    fetch "$UNI_REMOTE" "$LOCAL/weights/uni2-h/pytorch_model.bin" "$UNI_SHA"
  else
    need_space 2250
    provenance=$LOCAL/weights/uni2-h/provenance.json
    mkdir -p "${provenance:h}"
    scp -q "$HOST:$RUN/weights/uni2-h/provenance.json" "$provenance"
    [[ $(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['source_sha256'])" "$provenance") == "$UNI_SHA" ]] \
      || { echo "The compact copy was not made from the verified UNI2-h checkpoint" >&2; exit 1; }
    compact_sha=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['compact_sha256'])" "$provenance")
    fetch "$RUN/weights/uni2-h/pytorch_model.fp16.safetensors" \
      "$LOCAL/weights/uni2-h/pytorch_model.fp16.safetensors" "$compact_sha"
  fi
  fetch "$CONCH_REMOTE" "$LOCAL/weights/conch/pytorch_model.bin" "$CONCH_SHA"
fi
echo "Done. Free disk space now: $(free_mb) MB"
