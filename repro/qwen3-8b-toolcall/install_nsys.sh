#!/usr/bin/env bash
# Ubuntu 24.04 x86_64: install Nsight Systems before starting the GPU run.
set -euo pipefail
curl -fsSL -o /tmp/cuda-keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i /tmp/cuda-keyring.deb
sudo apt-get update
sudo env DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=l apt-get install -y --no-install-recommends --no-remove cuda-nsight-systems-13-0
found=$(find /opt/nvidia /usr/local -maxdepth 5 -type f -name nsys 2>/dev/null | head -n 1)
test -n "$found"
sudo ln -sf "$found" /usr/local/bin/nsys
/usr/local/bin/nsys --version
