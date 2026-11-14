#!/bin/sh
# Writes chrome/dev-build.txt (commit hash + time). DevAutoReload in the unpacked
# extension sees the change and reloads itself. Called by the hooks in this folder.
root=$(git rev-parse --show-toplevel) || exit 0
printf '%s %s\n' "$(git rev-parse HEAD 2>/dev/null)" "$(date +%s)" > "$root/chrome/dev-build.txt"
