#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# cibuildwheel before-all for the CUDA packages: installs the parts of the CUDA toolkit the build
# uses into the manylinux_2_28 (AlmaLinux 8) container, from NVIDIA's RHEL 8 repository.
#
#   scripts/python/install-cuda-manylinux.sh 13.0.0    # the latest 13.0 patch release
#
# The wheels do not carry the CUDA runtime or cuBLAS (NVIDIA's pip packages provide them), and
# the build machine has no driver: /opt/cuda-driver-stub/libcuda.so.1, the toolkit's stub, lets
# the tests import the module and run on the CPU.
set -euo pipefail

IFS=. read -r major minor _ <<< "${1:?usage: $0 CUDA_VERSION (e.g. 13.0.0)}"
version="$major.$minor"
package_version="$major-$minor"
case "$(uname -m)" in
  x86_64) repo_arch=x86_64 ;;
  aarch64) repo_arch=sbsa ;;
  *) echo "unsupported architecture $(uname -m)" >&2; exit 1 ;;
esac

dnf install -y git ccache dnf-plugins-core
dnf config-manager --add-repo \
  "https://developer.download.nvidia.com/compute/cuda/repos/rhel8/${repo_arch}/cuda-rhel8.repo"
dnf install -y \
  "cuda-nvcc-${package_version}" \
  "cuda-cudart-devel-${package_version}" \
  "cuda-driver-devel-${package_version}" \
  "cuda-cccl-${package_version}" \
  "libcublas-devel-${package_version}"
ln -sfn "/usr/local/cuda-${version}" /usr/local/cuda

mkdir -p /opt/cuda-driver-stub
ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /opt/cuda-driver-stub/libcuda.so.1
/usr/local/cuda/bin/nvcc --version | tail -2
