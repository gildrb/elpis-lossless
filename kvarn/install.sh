#!/bin/bash
# Install the KVarN KV-cache port into this repo's vLLM 0.28.0 venv:
# copies the new modules into site-packages/vllm and applies the upstream hunks.
# usage: bash kvarn/install.sh            (safe to rerun after a complete install)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
PY=${PY:-$REPO/venv/bin/python}
SP=$("$PY" -c 'import vllm, os; print(os.path.dirname(vllm.__file__))' 2>/dev/null | tail -n1)
[ -n "$SP" ] && [ -d "$SP" ] || { echo "cannot import vllm with $PY (README: Setup)"; exit 1; }
cp -r "$HERE/files/vllm/." "$SP/"
apply_required_patch() {
  local patch=$1
  if patch -p1 -N --dry-run -s -d "$SP" < "$patch" >/dev/null 2>&1; then
    patch -p1 -N -r /dev/null -d "$SP" < "$patch"
    return
  fi
  if patch -p1 -R --dry-run -s -d "$SP" < "$patch" >/dev/null 2>&1; then
    echo "already applied: $(basename "$patch")"
    return
  fi
  echo "required KVarN patch does not apply completely: $patch" >&2
  exit 1
}
apply_required_patch "$HERE/kvarn-0.28.0.patch"
# V2-runner port: lets SPEC=dflash2 run with CTX=huge (KVarN KV + prefix caching, 240k).
# Depends on hunks from both the patches/ set and kvarn-0.28.0.patch, hence applied last.
apply_required_patch "$HERE/kvarn-v2-runner-0.28.0.patch"
for patch in "$HERE/kvarn-0.28.0.patch" "$HERE/kvarn-v2-runner-0.28.0.patch"; do
  patch -p1 -R --dry-run -s -d "$SP" < "$patch" >/dev/null 2>&1 || {
    echo "required KVarN patch is incomplete after installation: $patch" >&2
    exit 1
  }
done
find "$SP" -type d -name __pycache__ -path "*kvarn*" -prune -exec rm -rf {} + 2>/dev/null || true
"$PY" - "$SP" "$HERE" <<'PY'
import sys
from pathlib import Path
from typing import get_args
from vllm.config.cache import CacheDType
assert "kvarn_k4v2_g128" in get_args(CacheDType)
from vllm.v1.attention.backends.registry import AttentionBackendEnum
print("KVarN backend:", AttentionBackendEnum.KVARN.get_class().get_name())
from vllm.model_executor.layers.quantization.kvarn.config import KVarNConfig
c = KVarNConfig.from_cache_dtype("kvarn_k4v2_g128", 256)
print("tile bytes", c.tile_bytes, "-> per token per head", c.tile_bytes_aligned // c.group, "B (fp8: 256 B)")

# The patch commands fail before mutation when any required hunk is stale.
# Check the critical cross-group semantics too: generic content thresholds and
# marker counts alone cannot prove that a short hunk landed.
sp, here = Path(sys.argv[1]), Path(sys.argv[2])
required = {
    "model_executor/layers/attention/attention.py": [
        "shared_page = vllm_config.cache_config.mamba_page_size_padded",
    ],
    "v1/core/kv_cache_utils.py": [
        "return scheduler_block_size, _hash_gcd_all",
        "requested if requested is not None else _hash_gcd_all",
    ],
}
missing = [
    f"{rel}: {line}"
    for rel, lines in required.items()
    for line in lines
    if line not in (sp / rel).read_text()
]
if missing:
    print("\nERROR: required KVarN V2 semantics are missing:", file=sys.stderr)
    print("\n".join(f"  {item}" for item in missing), file=sys.stderr)
    sys.exit(1)

# Markers give additional file-local evidence for the hunks that carry one.
want, current = {}, None
for line in (here / "kvarn-v2-runner-0.28.0.patch").read_text().splitlines():
    if line.startswith("+++ b/"):
        current = line[len("+++ b/"):].strip()
        want.setdefault(current, 0)
    elif current and line.startswith("+") and "port(kvarn-v2)" in line:
        want[current] += 1
want = {rel: expected for rel, expected in want.items() if expected}
short = []
for rel, expected in sorted(want.items()):
    target = sp / rel
    found = target.read_text().count("port(kvarn-v2)") if target.is_file() else 0
    if found < expected:
        short.append(f"  {rel}: {found}/{expected} markers")
if short:
    print("\nERROR: kvarn-v2-runner-0.28.0.patch did not apply completely:", file=sys.stderr)
    print("\n".join(short), file=sys.stderr)
    print(
        "\nThis vLLM tree differs from the one the patch was cut against.\n"
        "Re-cut the failing hunks before using SPEC=dflash2 CTX=huge -- a\n"
        "partially applied port runs, but silently drops correctness fixes.",
        file=sys.stderr,
    )
    sys.exit(1)
print(f"kvarn-v2 runner semantics complete ({sum(want.values())} markers across {len(want)} files)")
PY
echo "kvarn installed"
