#!/usr/bin/env bash
set -euo pipefail

# Apply the same patch sequence as the Docker build. The active repo patches
# use GNU patch because several deliberately overlap; required KVarN patches
# then use strict git apply so any rejected KVarN hunk fails CI.
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
VLLM_SOURCE=${1:?usage: bash patches/check_vllm_series.sh /path/to/vllm-v0.28.0}

git -C "$VLLM_SOURCE" rev-parse --is-inside-work-tree >/dev/null

for patch in "$HERE"/patches/*.patch; do
  name=$(basename "$patch")
  if [[ "$name" == dflash2-backport.patch ]]; then
    echo "== skip $name (DFlash2 is native in vLLM 0.28.0)"
    continue
  fi
  echo "== patch $name"
  patch --batch -p1 -d "$VLLM_SOURCE" < "$patch"
done

# Docker copies these modules before applying the required KVarN patches.
cp -r "$HERE/kvarn/files/vllm/." "$VLLM_SOURCE/"
kvarn_patches=(
  "$HERE/kvarn/kvarn-0.28.0.patch"
  "$HERE/kvarn/kvarn-v2-runner-0.28.0.patch"
)
for patch in "${kvarn_patches[@]}"; do
  name=$(basename "$patch")
  echo "== git apply --check $name"
  git -C "$VLLM_SOURCE" apply --check --whitespace=error -p1 < "$patch"
  git -C "$VLLM_SOURCE" apply --whitespace=error -p1 < "$patch"
done

grep -Fq 'shared_page = vllm_config.cache_config.mamba_page_size_padded' "$VLLM_SOURCE/model_executor/layers/attention/attention.py"
grep -Fq 'return scheduler_block_size, _hash_gcd_all' "$VLLM_SOURCE/v1/core/kv_cache_utils.py"
grep -Fq 'requested if requested is not None else _hash_gcd_all' "$VLLM_SOURCE/v1/core/kv_cache_utils.py"

git -C "$VLLM_SOURCE" diff --check
echo "patch integrity: OK"
