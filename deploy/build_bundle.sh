#!/usr/bin/env bash
# Build the offline install bundle on the hub host (cifa): every .deb and Python wheel a fresh
# Ubuntu 24.04 machine needs. Runs a clean ubuntu:24.04 container, so the host is not changed.
#   bash build_bundle.sh <bundle folder>      (uses http_proxy/https_proxy of this shell)
set -euo pipefail
out=$(mkdir -p "$1" && cd "$1" && pwd)
rm -f "$out/built"
docker run --rm -i --network host -e http_proxy -e https_proxy -e no_proxy -e OWNER="$(id -u):$(id -g)" \
  -v "$out":/out ubuntu:24.04 bash -s <<'INSIDE'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
NPU_VERSION=1.38.0 NPU_BUILD=20260910-34487311128
NPU_SHA=1efcd4b60c22abee751d8f2705962cbcc2a569de45c7e0e670cf08afbfcdc1d2
apt-get update -qq
apt-get install -y -qq software-properties-common wget python3-pip python3-venv dpkg-dev >/dev/null
add-apt-repository -y ppa:kobuk-team/intel-graphics >/dev/null
apt-get update -qq
# Start from an empty cache so the folder holds the full dependency set of what is asked for.
rm -rf /tmp/debs && mkdir -p /tmp/debs/partial /out/debs /out/wheels
fresh=$(mktemp -d); touch $fresh/status
get() {  # dependencies are resolved against an empty system: nothing is assumed installed
  apt-get -o Dir::State::status=$fresh/status -o Dir::Cache::archives=/tmp/debs \
    install -y -qq --no-install-recommends --download-only "$@" >/dev/null
}
get python3-venv docker.io iptables libze1 libze-intel-gpu1 intel-opencl-icd xpu-smi libtbb12 linux-tools-common
get linux-generic-hwe-24.04 linux-tools-generic-hwe-24.04 linux-firmware
# The NPU driver is published as a release archive, not in an apt repository.
f=linux-npu-driver-v$NPU_VERSION.$NPU_BUILD-ubuntu2404.tar.gz
cd /tmp && wget -q https://github.com/intel/linux-npu-driver/releases/download/v$NPU_VERSION/$f
echo "$NPU_SHA  $f" | sha256sum -c -
mkdir npu && tar -xzf $f -C npu && cp npu/*.deb /tmp/debs/
cp /tmp/debs/*.deb /out/debs/
cd /out/debs && dpkg-scanpackages -m . /dev/null 2>/dev/null > Packages
python3 -m pip download -q --only-binary=:all: -d /out/wheels \
  openvino==2026.5.1 openvino-genai==2026.5.1.0 openvino-tokenizers==2026.5.1.0 \
  numpy faiss-cpu httpx opencv-python-headless pyyaml tokenizers==0.23.3
chown -R $OWNER /out
echo "debs $(ls /out/debs/*.deb | wc -l), wheels $(ls /out/wheels | wc -l), $(du -sh /out | cut -f1)"
INSIDE
date -Iseconds > "$out/built"
