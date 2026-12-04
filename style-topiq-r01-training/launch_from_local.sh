#!/usr/bin/env bash
# Run from the extracted package on a Mac/Linux machine with SSH connectivity.
set -euo pipefail
if [[ $# -ne 2 || ! "$1" =~ ^[[:alnum:]_.-]+@[[:alnum:]_.-]+$ || ! "$2" =~ ^[0-9]+$ || "$2" -gt 65535 || "$2" -lt 1 ]]; then
  echo 'Usage: bash launch_from_local.sh user@host port' >&2
  exit 2
fi
dest=$1
port=$2
here=$(cd "$(dirname "$0")" && pwd)
session_dir=$(mktemp -d)
sock="$session_dir/ssh"
# Keep a single authenticated connection for the upload and launch.
cleanup() { ssh -o ControlPath="$sock" -p "$port" -O exit "$dest" >/dev/null 2>&1 || true; rm -f "$sock"; rmdir "$session_dir" 2>/dev/null || true; }
trap cleanup EXIT
ssh -o ControlPath="$sock" -o ControlMaster=yes -o ControlPersist=1m -o ConnectTimeout=15 -p "$port" -fnNT "$dest"
conn=(ssh -o ControlPath="$sock" -p "$port" "$dest")
remote=$("${conn[@]}" 'set -eu; umask 077; mkdir -p "$HOME/style-topiq-r01"; mktemp -d "$HOME/style-topiq-r01/launch-XXXXXXXX"')
if [[ ! "$remote" =~ ^/[[:alnum:]_./-]+$ ]]; then
  echo "Remote launch directory could not be identified." >&2
  exit 1
fi
files=(README.md start_server.sh topiq_data.py topiq_train.py topiq_evaluate.py topiq_fr_content.py topiq_predict.py data)
for f in "${files[@]}"; do test -e "$here/$f"; done
tar -C "$here" -cf - "${files[@]}" | "${conn[@]}" "umask 077; cd '$remote' && tar -xf -"
"${conn[@]}" "cd '$remote' && umask 077 && (nohup bash -c 'bash start_server.sh; rc=\$?; echo \$rc > launch.exit; exit \$rc' > launch.log 2>&1 < /dev/null & echo \$! > launch.pid)"
printf 'Server directory: %s\n' "$remote"
printf "Live log: ssh -p %s %s 'tail -f %s/launch.log'\n" "$port" "$dest" "$remote"
printf "Exit status when complete: ssh -p %s %s 'cat %s/launch.exit'\n" "$port" "$dest" "$remote"
