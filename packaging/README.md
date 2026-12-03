# Release packages

Each tagged release publishes CPU archives for Linux x86_64, Linux arm64, and
macOS Apple Silicon, plus a Linux x86_64 CUDA archive. The release workflow
also builds Debian packages for amd64 and arm64, a CUDA Debian package, and
Arch CPU and CUDA packages. The Arch CUDA build is best effort; when it fails,
the CUDA package uses the portable CUDA archive. Homebrew, apt, and pacman
packages are published to the shared ApiPlant repositories when their release
credentials are configured.

The binary embeds the SolidJS interface. Model weights are downloaded from
Hugging Face on first use and cached per user; they are not included in the
packages. CUDA packages need a compatible NVIDIA driver and CUDA runtime.

## Install

Homebrew on macOS Apple Silicon or Linux:

```sh
brew tap apiplant/tap
brew install apiplant/tap/kale-tts
```

For Debian/Ubuntu and Arch Linux, add the signed ApiPlant apt or pacman
repository using the setup commands in the [project README](../README.md), then
install `kale-tts`. Use `kale-tts-cuda` on Linux x86_64 for CUDA. Direct
archives and Debian packages are listed on the [GitHub releases page](https://github.com/apiplant/kale-tts-rs/releases).

For each package, preserve the Kale model and frontend license notices. Do not
bundle model weights unless their redistribution terms have been reviewed.
