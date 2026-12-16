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

// Test only utilities for verifying that HLO analyses and copy insertion passes
// treat transparent passthrough instructions invariantly relative to a stripped
// baseline module. These helpers emit GoogleTest assertions and must not be
// used in production code.

#ifndef XLA_HLO_ANALYSIS_PASSTHROUGH_INVARIANCE_TEST_UTILS_H_
#define XLA_HLO_ANALYSIS_PASSTHROUGH_INVARIANCE_TEST_UTILS_H_

#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_dataflow_analysis.h"
#include "xla/hlo/ir/hlo_module.h"

namespace xla {

// Options forwarded to HloDataflowAnalysis::Run, in tests, by
// ExpectPassthroughAnalysisInvariance.
struct PassthroughAnalysisInvarianceOptions {
  bool ssa_form = true;
  absl::flat_hash_set<absl::string_view> execution_threads = {};
};

// Verifies in tests that running `HloDataflowAnalysis` and `HloAliasAnalysis`
// on `module` with `is_passthrough` produces the same name based values, uses,
// and buffers as running the same analyses without a passthrough predicate on a
// copy of `module` with all accepted passthrough instructions stripped.
//
// REQUIRES:
// - `alias_info` is not null.
// - `is_passthrough` is not null.
// - Every instruction accepted by `is_passthrough` has `operand_count() == 1`.
void ExpectPassthroughAnalysisInvariance(
    const HloModule& module, const AliasInfo* alias_info,
    HloDataflowAnalysis::PassthroughPredicate is_passthrough,
    const PassthroughAnalysisInvarianceOptions& options = {});

// Verifies in tests that a copy insertion pass or phase is invariant under
// passthrough instructions. Clones `module_with_passthroughs` into two modules
// (one keeping passthroughs and one with accepted passthroughs stripped first),
// invokes `run_copy_insertion` on each, strips passthroughs from the first
// result, and checks that both produce the same canonical HLO graph, control
// edges, and valid schedule.
//
// `run_copy_insertion` should run the copy insertion pass or phase under test
// in place on its `HloModule*` argument and return its `absl::Status`. Example:
//
//   ExpectCopyInsertionInvariance(
//       *module, IsTestPassthrough,
//       [&](HloModule* m) { return CopyInsertion(&alias_info).Run(m).status();
//       });
//
// REQUIRES:
// - `is_passthrough` is not null.
// - Every instruction accepted by `is_passthrough` has `operand_count() == 1`.
void ExpectCopyInsertionInvariance(
    const HloModule& module_with_passthroughs,
    HloDataflowAnalysis::PassthroughPredicate is_passthrough,
    absl::FunctionRef<absl::Status(HloModule*)> run_copy_insertion);

}  // namespace xla

#endif  // XLA_HLO_ANALYSIS_PASSTHROUGH_INVARIANCE_TEST_UTILS_H_
