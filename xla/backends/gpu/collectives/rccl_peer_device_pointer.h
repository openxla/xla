/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef XLA_BACKENDS_GPU_COLLECTIVES_RCCL_PEER_DEVICE_POINTER_H_
#define XLA_BACKENDS_GPU_COLLECTIVES_RCCL_PEER_DEVICE_POINTER_H_

#include <cstddef>

#include "rocm/include/rccl/rccl.h"
#include "rocm/rocm_config.h"  // defines TF_ROCM_VERSION

#if (TF_ROCM_VERSION >= 100000)
// ROCm/RCCL 10.0+ exposes the host-side symmetric-memory pointer helper
// ncclGetPeerDevicePointer as an `NCCL_EXTERN_C __host__` symbol exported from
// librccl.so.
//
// These are declared in RCCL's nccl_device/core.h, but that header is NOT
// shipped by the ROCm install -- the installed RCCL dev package only provides
// rocm/include/rccl/rccl.h (nccl_device/ lives solely in the RCCL source
// tree).
//
// PROVENANCE: copied verbatim from RCCL hip-version_10.2.62640,
// nccl_device/core.h.
extern "C" {
ncclResult_t ncclGetPeerDevicePointer(ncclWindow_t window, size_t offset,
                                      int peer, void** outPtr);
}  // extern "C"
#endif  // TF_ROCM_VERSION >= 100000

#endif  // XLA_BACKENDS_GPU_COLLECTIVES_RCCL_PEER_DEVICE_POINTER_H_
