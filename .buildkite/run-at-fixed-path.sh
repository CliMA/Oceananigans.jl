#!/bin/bash
# Run a command with the current directory mounted at `$OCEANANIGANS_FIXED_DIR`, in a mount namespace private to
# this job, so that concurrent jobs checked out in different directories all see their checkout at the same path.
# Julia's native code cache is keyed on the compiled code including the source file paths in its debug info, so a
# fixed path lets jobs reuse each other's cached code.  Falls back to running in place if bubblewrap is unavailable.
set -euo pipefail

fixed="${OCEANANIGANS_FIXED_DIR:?}"

if command -v bwrap > /dev/null && bwrap --dev-bind / / true 2> /dev/null; then
    # Empty mount point shared by all jobs on this machine; each job only sees its own checkout mounted on it.
    mkdir -vp "$fixed"
    exec bwrap --dev-bind / / --bind "$PWD" "$fixed" --chdir "$fixed" "$@"
fi

echo "bubblewrap is not available, running in $PWD: compiled code will not be shared with other checkouts" >&2
exec "$@"
