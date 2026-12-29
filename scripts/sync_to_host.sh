#!/usr/bin/env bash
# Sync ZeusLLM sources to a remote GPU host over rsync/ssh.
# Usage: ZEUS_HOST=user@gpu-host [ZEUS_DEST=~/zeusllm/] [ZEUS_SSH_KEY=~/.ssh/id_ed25519] ./scripts/sync_to_host.sh
set -euo pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)/"
HOST="${ZEUS_HOST:?set ZEUS_HOST=user@host}"
DEST="${ZEUS_DEST:-~/zeusllm/}"
SSH_OPTS="-o BatchMode=yes"
if [[ -n "${ZEUS_SSH_KEY:-}" ]]; then SSH_OPTS="$SSH_OPTS -i $ZEUS_SSH_KEY"; fi
rsync -az --exclude '.git/' --exclude 'build*/' --exclude '__pycache__/' \
  -e "ssh $SSH_OPTS" "$SRC" "$HOST:$DEST"
echo "OK -> $HOST:$DEST"
