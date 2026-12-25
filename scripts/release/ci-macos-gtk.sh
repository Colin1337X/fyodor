#!/usr/bin/env bash
# Set up GTK on the disposable macOS release runners.
set -euo pipefail

if [[ ${GITHUB_ACTIONS:-} != true || ${RUNNER_ENVIRONMENT:-} != github-hosted || $(uname -s) != Darwin ]]; then
    echo "For a local installation, use brew install pkgconf gtk4." >&2
    exit 1
fi

packages=(pkgconf gtk4 adwaita-icon-theme shared-mime-info)
if [[ $(uname -m) == x86_64 ]]; then
    # Current formulae would build GTK and its toolchain from source on Intel.
    # This snapshot has the Sonoma x86_64 bottles for GTK 4.22.4 and its dependencies.
    revision=82961e9eb9ac22ede6555ac7611e2e237588b904
    core="$(brew --repository)/Library/Taps/homebrew/homebrew-core"
    if [[ ! -d "$core/.git" ]]; then
        git init -q "$core"
        git -C "$core" remote add origin https://github.com/Homebrew/homebrew-core.git
    fi
    git -C "$core" fetch --depth=1 origin "$revision"
    git -C "$core" checkout --quiet --detach "$revision"
    export HOMEBREW_NO_AUTO_UPDATE=1 HOMEBREW_NO_INSTALL_FROM_API=1
    export HOMEBREW_NO_INSTALLED_DEPENDENTS_CHECK=1 HOMEBREW_NO_INSTALL_UPGRADE=1
    brew install --force-bottle "${packages[@]}"
else
    brew install "${packages[@]}"
fi
pkg-config --print-errors --atleast-version=4.6 gtk4
pkg-config --modversion gtk4
