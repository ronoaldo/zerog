#!/usr/bin/env bash
# utils.sh - Shared logging and dependency helpers for backends/audio-cpp

if [[ -n "${_AUDIO_UTILS_LOADED:-}" ]]; then
    return 0
fi
_AUDIO_UTILS_LOADED=1

# ==========================================
# ANSI Color Definitions
# ==========================================
readonly COLOR_RESET='\033[0m'
readonly COLOR_RED='\033[0;31m'
readonly COLOR_GREEN='\033[0;32m'
readonly COLOR_YELLOW='\033[1;33m'
readonly COLOR_BLUE='\033[0;34m'
readonly COLOR_CYAN='\033[0;36m'
readonly COLOR_BOLD='\033[1m'

# ==========================================
# Logging Helpers
# ==========================================

# log_info: Standard informational message (Green)
log_info() {
    echo -e "${COLOR_GREEN}[INFO]${COLOR_RESET} $1"
}

# log_warn: Warning message (Yellow)
log_warn() {
    echo -e "${COLOR_YELLOW}[WARN]${COLOR_RESET} $1"
}

# log_err: Critical error message to stderr (Red)
log_err() {
    echo -e "${COLOR_RED}[ERROR]${COLOR_RESET} $1" >&2
}

# log_step: Highlights major execution phases (Bold Cyan)
log_step() {
    echo -e "${COLOR_CYAN}${COLOR_BOLD}* $1${COLOR_RESET}"
}

# log_success: Highlights successful completion (Bold Green)
log_success() {
    echo -e "${COLOR_GREEN}${COLOR_BOLD}✔ $1${COLOR_RESET}"
}

# ==========================================
# General Helpers
# ==========================================

# die: Print error message and exit with failure status
die() {
    log_err "$1"
    exit 1
}

# check_dep: Ensure a required command is installed
check_dep() {
    local cmd=$1
    if ! command -v "$cmd" &> /dev/null; then
        die "Required dependency '$cmd' was not found. Please install it and try again."
    fi
}
