#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
export LD_LIBRARY_PATH="$PWD/bin"
exec ./bin/audiocpp_server --config server.json "$@"
