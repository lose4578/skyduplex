#!/bin/sh
# Build the native host with the project's existing Python and Xcode command line tools.
set -eu
root=$(CDPATH='' cd -P "$(dirname "$0")/../.." && pwd)
if [ ! -x "$root/.venv/bin/skyduplex" ] || [ ! -x "$root/.venv/bin/python" ]; then
    echo "SkyDuplex needs the project's .venv with the mac and voice extras installed." >&2
    exit 1
fi
exec "$root/.venv/bin/python" -I -B "$root/scripts/mac/install_app.py" "$@"
