#!/bin/sh
set -eu
# Linux or WSL. Put the dedicated Python environment and the verified download
# in a credential-free directory. The process sees the system runtimes,
# read-only tools/venv/weights, a scratch /tmp and a writable output directory.
if [ "$#" -ne 3 ]; then
    echo "Usage: sh tools/export_isolated.sh /path/to/venv /path/to/checkpoint /path/to/output" >&2
    exit 2
fi
venv=$(realpath "$1")
weights=$(realpath "$2")
tools=$(realpath "$(dirname "$0")")
mkdir -p "$3"
output=$(realpath "$3")
python=$(realpath "$venv/bin/python")
runtime=$(dirname "$(dirname "$python")")
runtime_home=$(sed -n 's/^home = //p' "$venv/pyvenv.cfg")
runtime_alias=$(dirname "$runtime_home")
bwrap --unshare-all --die-with-parent --new-session --clearenv \
    --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib \
    --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp \
    --dir /etc --dir /home --dir /home/export --dir /work \
    --setenv HOME /home/export --setenv PATH /usr/bin \
    --setenv OMP_NUM_THREADS 2 --setenv OPENBLAS_NUM_THREADS 2 \
    --ro-bind "$runtime" "$runtime" --ro-bind "$runtime" "$runtime_alias" \
    --ro-bind "$venv" "$venv" \
    --ro-bind "$tools/export_model.py" /work/export_model.py \
    --ro-bind "$weights" /work/fire_seg_yolo11n.pt --bind "$output" /output \
    --chdir /tmp /usr/bin/sh -c 'cp /work/fire_seg_yolo11n.pt /tmp/weights.pt
    exec "$1" /work/export_model.py export --weights /tmp/weights.pt --output /output' sh "$venv/bin/python"
