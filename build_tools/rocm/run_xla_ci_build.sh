#!/usr/bin/env bash
# Copyright 2025 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ==============================================================================

set -e
set -x

SCRIPT_DIR=$(realpath $(dirname $0))
TAG_FILTERS=$($SCRIPT_DIR/rocm_tag_filters.sh)

mkdir -p /tf/pkg

for arg in "$@"; do
    if [[ "$arg" == "--config=ci_multi_gpu" ]]; then
        TAG_FILTERS="${TAG_FILTERS},multi_gpu"
    fi
    if [[ "$arg" == "--config=ci_single_gpu" ]]; then
        TAG_FILTERS="${TAG_FILTERS},requires-gpu-rocm,requires-gpu-amd,-multi_gpu"
    fi
    if [[ "$arg" == "--config=ci_rocm_cpu" ]]; then
        TAG_FILTERS="${TAG_FILTERS},gpu,-requires-gpu-rocm,-requires-gpu-amd"
    fi
    if [[ "$arg" == "--config=no_flaky" ]]; then
        TAG_FILTERS="${TAG_FILTERS},-flaky"
    fi
    if [[ "$arg" == "--config=asan" ]]; then
        TAG_FILTERS="${TAG_FILTERS},-noasan,-lit_test"
    fi
    if [[ "$arg" == "--config=tsan" ]]; then
        TAG_FILTERS="${TAG_FILTERS},-notsan,-lit_test"
    fi
done

SCRIPT_DIR=$(dirname $0)

# Stall probe. Runs every test under hang_probe, which logs the node and GPU
# that ran it and prints all thread backtraces of a test about to time out.
# Tests all targets instead of the bazel-diff ones, keeps going after
# failures, does not take test results from the cache, and logs every remote
# gRPC call (worker names and queue/fetch/execution timestamps of every
# action).
PROBE_ARGS=()
PROBE_NAME=default
for arg in "$@"; do
    case "$arg" in
        --config=ci_single_gpu) PROBE_NAME=single_gpu ;;
        --config=ci_multi_gpu) PROBE_NAME=multi_gpu ;;
        --config=ci_rocm_cpu) PROBE_NAME=rocm_cpu ;;
    esac
done
if [[ "${XLA_CI_HANG_PROBE:-0}" == "1" ]]; then
    unset XLA_ROCM_TARGET_PATTERN_FILE
    PROBE_ARGS=(
        "--run_under=//build_tools/rocm:hang_probe"
        "--keep_going"
        "--nocache_test_results"
        "--runs_per_test=${XLA_CI_HANG_PROBE_RUNS:-1}"
        "--test_env=HANG_PROBE_DEADLINE_S=${XLA_CI_HANG_PROBE_DEADLINE_S:-900}"
        "--remote_download_regex=.*/testlogs/.*/test\\.log"
        "--remote_grpc_log=${PWD}/remote_grpc_${PROBE_NAME}.binpb"
        "--experimental_ui_max_stdouterr_bytes=16777216"
    )
    HANG_PROBE_MARKER="$(mktemp "${RUNNER_TEMP:-/tmp}/hangprobe_start.XXXXXX")"
fi

BAZEL_ARGS=()
if [[ -n "${XLA_ROCM_TARGET_PATTERN_FILE:-}" && -f "${XLA_ROCM_TARGET_PATTERN_FILE}" ]]; then
    TAG_FILTERS="${TAG_FILTERS},-manual"
    for arg in "$@"; do
        if [[ "$arg" == "--" ]]; then
            break
        fi
        BAZEL_ARGS+=("$arg")
    done
    BAZEL_ARGS+=(
        "--skip_incompatible_explicit_targets"
        "--build_tests_only"
        "--target_pattern_file=${XLA_ROCM_TARGET_PATTERN_FILE}"
    )
else
    BAZEL_ARGS=("$@")
fi

# The probe flags go after the --config expansions (rocm_rbe_base sets
# --cache_test_results=yes) and before the targets.
if (( ${#PROBE_ARGS[@]} > 0 )); then
    WITH_PROBE=()
    PROBE_ADDED=0
    for arg in "${BAZEL_ARGS[@]}"; do
        if [[ "$arg" == "--" && $PROBE_ADDED == 0 ]]; then
            WITH_PROBE+=("${PROBE_ARGS[@]}")
            PROBE_ADDED=1
        fi
        WITH_PROBE+=("$arg")
    done
    (( PROBE_ADDED )) || WITH_PROBE+=("${PROBE_ARGS[@]}")
    BAZEL_ARGS=("${WITH_PROBE[@]}")
fi

set +e
bazel --bazelrc="$SCRIPT_DIR/rocm_xla_ci.bazelrc" test \
    --build_tag_filters=$TAG_FILTERS \
    --test_tag_filters=$TAG_FILTERS \
    --nokeep_going \
    --test_env=TF_TESTS_PER_GPU=1 \
    --action_env=XLA_FLAGS="--xla_gpu_force_compilation_parallelism=16 --xla_gpu_blas_max_algorithms=8" \
    --test_output=errors \
    --sandbox_add_mount_pair=/dev/null:/etc/ld.so.cache \
    --curses=no \
    --color=yes \
    "${BAZEL_ARGS[@]}"
BAZEL_RC=$?
set -e

if [[ -n "${HANG_PROBE_MARKER:-}" ]]; then
    { set +x; } 2>/dev/null
    python3 "$SCRIPT_DIR/hang_probe_summary.py" \
        --testlogs=bazel-testlogs \
        --marker="$HANG_PROBE_MARKER" \
        --tsv="hang_probe_${PROBE_NAME}.tsv" \
        --copy-dir="hang_probe_logs_${PROBE_NAME}" || true
    rm -f "$HANG_PROBE_MARKER"
    # The next bazel run overwrites the execution log.
    [[ -f execution_log.binpb.zst ]] && mv execution_log.binpb.zst "execution_log_${PROBE_NAME}.binpb.zst"
    if [[ -f "remote_grpc_${PROBE_NAME}.binpb" ]] && command -v zstd > /dev/null; then
        zstd -q -T0 --rm -f "remote_grpc_${PROBE_NAME}.binpb"
    fi
    ls -la remote_grpc_* execution_log_* hang_probe_* 2>/dev/null || true
    set -x
fi

if [[ $BAZEL_RC -eq 4 && -n "${XLA_ROCM_TARGET_PATTERN_FILE:-}" ]]; then
    echo "Bazel returned exit code 4 (no matching test targets in ${XLA_ROCM_TARGET_PATTERN_FILE}); treating as success."
    exit 0
fi
exit $BAZEL_RC
