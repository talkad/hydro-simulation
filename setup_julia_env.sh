#!/usr/bin/env bash
# Configure the Julia environment for this project.
#
# Why: `module load julia` leaves /usr/lib, /usr/lib64 (and anaconda's libfabric)
# on LD_LIBRARY_PATH. Julia then loads the system's old libpcre2 / libgmp instead
# of its bundled ones, and every `using ...` fails with
#   "PCRE compilation error: unrecognised compile-time option bit(s)".
#
# Usage:
#   source setup_julia_env.sh          # fix the current shell (module + LD_LIBRARY_PATH + project)
#   ./setup_julia_env.sh install       # one-time: install & precompile the project's packages
#   ./setup_julia_env.sh run main.jl   # run a script with the fixed environment

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGES='["CairoMakie", "FileIO", "Interpolations", "IterativeSolvers", "ProfileView",
           "SparseArrays", "LinearAlgebra", "SuiteSparse"]'

_setup_julia_env() {
    # 1. Load the julia module if julia isn't already on PATH.
    if ! command -v julia >/dev/null 2>&1; then
        if command -v module >/dev/null 2>&1; then
            module load julia/latest || { echo "setup_julia_env: 'module load julia/latest' failed" >&2; return 1; }
        else
            echo "setup_julia_env: julia not found and 'module' is unavailable" >&2
            return 1
        fi
    fi

    # 2. Drop system/anaconda library dirs from LD_LIBRARY_PATH so Julia uses its own libs.
    local cleaned="" entry
    local IFS=':'
    for entry in $LD_LIBRARY_PATH; do
        case "$entry" in
            ""|/usr/lib|/usr/lib/|/usr/lib64|/usr/lib64/|/lib|/lib64|*anaconda*|*conda*) ;;
            *) cleaned="${cleaned:+$cleaned:}$entry" ;;
        esac
    done
    unset IFS
    if [ -n "$cleaned" ]; then export LD_LIBRARY_PATH="$cleaned"; else unset LD_LIBRARY_PATH; fi

    # 3. Use this repo's Project.toml as the active environment.
    export JULIA_PROJECT="$PROJECT_DIR"
    export JULIA_NUM_THREADS="${JULIA_NUM_THREADS:-auto}"
}

# Sourced: just configure the shell.
if [ "${BASH_SOURCE[0]}" != "$0" ]; then
    _setup_julia_env && echo "Julia env ready: $(command -v julia), JULIA_PROJECT=$JULIA_PROJECT"
    return
fi

# Executed: configure, then act on the subcommand.
set -e
_setup_julia_env
case "${1:-install}" in
    install)
        echo ">> Installing packages into $PROJECT_DIR/Project.toml and precompiling (CairoMakie takes a while)..."
        julia -e "using Pkg; Pkg.add($PACKAGES); Pkg.instantiate(); Pkg.precompile()"
        julia -e 'using SparseArrays, LinearAlgebra, SuiteSparse, IterativeSolvers, FileIO, Interpolations, CairoMakie; println(">> All imports OK")'
        ;;
    run)
        shift
        cd "$PROJECT_DIR"
        exec julia "${@:-main.jl}"
        ;;
    *)
        echo "Usage: source $0 | $0 install | $0 run [script.jl args...]" >&2
        exit 1
        ;;
esac
