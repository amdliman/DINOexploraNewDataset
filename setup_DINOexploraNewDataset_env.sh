#!/usr/bin/env bash
# Build the single DINOexploraNewDataset environment from uv.lock and register its Jupyter kernel.
# Usage (login node, from anywhere):  bash /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset/setup_DINOexploraNewDataset_env.sh
# Safe to rerun: it refuses conflicting targets and otherwise re-syncs exactly to the lock.
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
cd "$project"
: "${PSCRATCH:?PSCRATCH must be set}"

env_dir=/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset
kernel_name=dinoexplora-newdataset
kernel_display=DINOexploraNewDataset
pin=6876159a11b4df116f30f667f8c9888617df0751
repo=https://github.com/facebookresearch/dinov3.git
vendor="$project/third_party/dinov3"
export UV_CACHE_DIR="$PSCRATCH/.cache/uv" UV_PROJECT_ENVIRONMENT="$env_dir" UV_LINK_MODE=copy
export PYTHONNOUSERSITE=1 GIT_OPTIONAL_LOCKS=0
unset PYTHONPATH

# Every destination must be a real path, so the environment cannot silently land elsewhere.
for path in "$project" "$env_dir" "$UV_CACHE_DIR" "$vendor"; do
    [[ $(realpath -m "$path") == "$path" ]] ||
        { echo "A setup destination resolves through a symlink: $path. Inspect it before installing." >&2; exit 1; }
done
# The read-only reference environments must never be the target.
for reference in /pscratch/sd/i/iman/0_conda/DINOexplora /pscratch/sd/i/iman/0_conda/4DMAKE-abTEM; do
    [[ $env_dir != "$reference" ]] || { echo "Refusing to install into the reference env $reference" >&2; exit 1; }
done

# 1. Vendored official DINOv3 at the pinned commit, clean.
if [[ ! -e $vendor ]]; then
    mkdir -p "$project/third_party"
    git clone --no-checkout "$repo" "$vendor"
    git -C "$vendor" -c advice.detachedHead=false checkout --detach "$pin"
fi
[[ $(git -C "$vendor" remote get-url origin) == "$repo" && $(git -C "$vendor" rev-parse HEAD) == "$pin" &&
   -z $(git -C "$vendor" status --porcelain) ]] ||
    { echo "Expected a clean official DINOv3 checkout at $pin in $vendor." >&2; exit 1; }

# 2. Resolve the lock once (first run only); later runs install exactly the committed lock.
if [[ ! -e uv.lock ]]; then
    uv lock --python 3.12.12
fi

# 3. One Python 3.12.12 venv at the fixed prefix; refuse anything else already there.
if [[ ! -e $env_dir ]]; then
    uv venv --python 3.12.12 "$env_dir"
fi
python="$env_dir/bin/python"
[[ -f $env_dir/pyvenv.cfg && -x $python ]] &&
    "$python" -I -c 'import sys; from pathlib import Path
raise SystemExit(sys.version_info[:3] != (3, 12, 12) or Path(sys.prefix) != Path(sys.argv[1]))' "$env_dir" ||
    { echo "Conflicting environment target at $env_dir." >&2; exit 1; }

# 4. Install exactly the lock (the project and DINOv3 as editable packages), then check dependency consistency.
uv sync --locked
uv pip check --python "$python"

# 5. Register the kernel, or confirm an existing registration points at this interpreter.
"$python" -I - "$python" "$kernel_name" "$kernel_display" <<'PY'
import subprocess
import sys
from pathlib import Path

from jupyter_client.kernelspec import KernelSpecManager

python, name, display = sys.argv[1:]
manager = KernelSpecManager()
if name in manager.find_kernel_specs():
    spec = manager.get_kernel_spec(name)
    if Path(spec.argv[0]).absolute() != Path(python) or spec.display_name != display:
        raise SystemExit(f"Conflicting {name} kernelspec at {spec.resource_dir}: {spec.argv}, {spec.display_name!r}")
else:
    subprocess.run([python, "-m", "ipykernel", "install", "--user", "--name", name, "--display-name", display],
                   check=True)
spec = manager.get_kernel_spec(name)
print(f"Kernel {name} ({spec.display_name}) uses {spec.argv[0]}")
PY

"$python" -I -c 'import sys, dinoexplora_pilot, dinov3; print(sys.executable); print(dinoexplora_pilot.__file__); print(dinov3.__file__)'
printf 'Environment ready. Activate with: source %q/bin/activate\n' "$env_dir"
