#!/bin/bash
# Which dinkster-aimdo 0.6.2.post2 file pip picks per target, offline, from three sets of wheels:
#   links-native  the four native wheels, as a release publishes them
#   links         the four native wheels and the py3-none-any stub
#   links-mac     the four native wheels and the stub renamed py3-none-macosx_11_0_universal2
# Usage: select.sh <python with pip> ; run in the directory that holds the three sets.
PIP="$1 -m pip"
sel() { d=$1; shift; rm -rf out/x; $PIP download -q --no-index --find-links $d --no-deps --only-binary=:all: -d out/x "$@" dinkster-aimdo==0.6.2.post2 >/dev/null 2>&1
  f=$(ls out/x 2>/dev/null | sed 's/dinkster_aimdo-0.6.2.post2-//;s/\.manylinux_2_17_[a-z0-9_]*//;s/\.whl$//'); printf '%s' "${f:-none}"; }
row() { n=$1; shift; echo "$n | $(sel links-native "$@") | $(sel links "$@") | $(sel links-mac "$@")"; }
$PIP --version | cut -d' ' -f1-2
echo "target | four native only | native + py3-none-any | native + macOS-only"
row "Linux x86_64, CPython 3.12" --platform manylinux2014_x86_64 --python-version 3.12 --implementation cp
row "Linux x86_64, CPython 3.13" --platform manylinux2014_x86_64 --python-version 3.13 --implementation cp
row "Linux x86_64, CPython 3.14" --platform manylinux2014_x86_64 --python-version 3.14 --implementation cp
row "Linux aarch64, CPython 3.13" --platform manylinux2014_aarch64 --python-version 3.13 --implementation cp
row "Windows amd64, CPython 3.13" --platform win_amd64 --python-version 3.13 --implementation cp
row "Windows arm64, CPython 3.13" --platform win_arm64 --python-version 3.13 --implementation cp
row "macOS 14 arm64, CPython 3.12" --platform macosx_14_0_arm64 --python-version 3.12 --implementation cp
row "macOS 15 arm64, CPython 3.14" --platform macosx_15_0_arm64 --python-version 3.14 --implementation cp
row "macOS 13 x86_64, CPython 3.12" --platform macosx_13_0_x86_64 --python-version 3.12 --implementation cp
row "macOS 10.13 x86_64, CPython 3.12" --platform macosx_10_13_x86_64 --python-version 3.12 --implementation cp
row "Linux x86_64, free-threaded CPython 3.13" --platform manylinux2014_x86_64 --python-version 3.13 --implementation cp --abi cp313t
row "Windows amd64, free-threaded CPython 3.14" --platform win_amd64 --python-version 3.14 --implementation cp --abi cp314t
row "Linux x86_64 musl, CPython 3.12" --platform musllinux_1_2_x86_64 --python-version 3.12 --implementation cp
row "Windows 32-bit, CPython 3.12" --platform win32 --python-version 3.12 --implementation cp
row "Linux x86_64, CPython 3.11" --platform manylinux2014_x86_64 --python-version 3.11 --implementation cp
