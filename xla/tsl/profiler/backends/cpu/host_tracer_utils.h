/* Copyright 2019 The TensorFlow Authors. All Rights Reserved.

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
#ifndef XLA_TSL_PROFILER_BACKENDS_CPU_HOST_TRACER_UTILS_H_
#define XLA_TSL_PROFILER_BACKENDS_CPU_HOST_TRACER_UTILS_H_

#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xla/tsl/platform/types.h"
#include "xla/tsl/profiler/backends/cpu/traceme_recorder.h"

namespace tsl {
namespace profiler {

// Converts complete events to XPlane format.
// Precondition: `start_timestamp_ns`, `events`, and any existing lines in
// `raw_plane` must share one raw clock domain whose relative offsets fit in
// signed int64_t picoseconds (do not append raw epoch events onto a normalized
// zero-anchored line).
void ConvertCompleteEventsToXPlane(uint64_t start_timestamp_ns,
                                   TraceMeRecorder::Events&& events,
                                   tensorflow::profiler::XPlane* raw_plane);

}  // namespace profiler
}  // namespace tsl

#endif  // XLA_TSL_PROFILER_BACKENDS_CPU_HOST_TRACER_UTILS_H_
