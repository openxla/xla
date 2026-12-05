#!/usr/bin/env bash
# Copyright 2026 The OpenXLA Authors. All Rights Reserved.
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
# ==============================================================================
# Bazel --run_under wrapper that captures a coredump + backtrace of a test
# that looks stuck, before Bazel/RBE kills it for exceeding --test_timeout.
#
# This is a debugging aid, opt-in via --config=debug_hang (see
# rocm_xla.bazelrc) -- not meant to run on every CI test. It relies on two
# things that are true regardless of which RBE backend executes the action:
#   - Bazel exports TEST_TIMEOUT (seconds) into every test action's
#     environment, so we can arm our own watchdog deadline instead of trying
#     to guess whether/when the RBE executor sends SIGTERM before SIGKILL.
#   - Dumping via gdb attach (not kernel core_pattern, which is host-wide and
#     not something we can safely touch on a shared RBE worker) just needs
#     ptrace, which the ROCm CI container already grants via
#     --cap-add=SYS_PTRACE --security-opt=seccomp=unconfined (see
#     docs/rocm_ci.md).
#
# Uses rocgdb (ROCm's AMDGPU/HSA-aware gdb build) from
# @local_config_rocm//rocm:rocgdb, rather than whatever (if anything) happens
# to be on PATH. Located the same way parallel_gpu_execute.sh locates
# rocminfo: a `find` over TEST_SRCDIR for a file named "rocgdb" under a
# "bin/" dir, rather than hardcoding @local_config_rocm's internal directory
# layout (which differs between hermetic and system rocm_path_type).
#
# Also best-effort: sets ulimit -c unlimited for the test process, so an
# actual crash (SIGSEGV/SIGABRT/etc, as opposed to a hang) gets a kernel
# coredump too -- gdb-attach can't help there, since by the time our `wait`
# notices the child died, the process is already gone. Unlike the gdb-attach
# path, this one depends on the container's /proc/sys/kernel/core_pattern
# (host-wide, outside our control), so it isn't guaranteed to land anywhere
# retrievable -- it's a free-if-it-works addition, not the primary mechanism.
# Regardless of whether a dump was captured, if the test process is ever
# observed to have died from a signal, that fact is always logged.
#
# Tunables (set via --test_env):
#   COREDUMP_MARGIN_SECONDS - how long before TEST_TIMEOUT to treat the test
#                             as stuck and dump it. Default 20.
#   COREDUMP_FILTER         - value written to /proc/<pid>/coredump_filter
#                             before dumping, to keep the core small. Default
#                             0x01 (anonymous private mappings only; drops
#                             shared/file-backed pages such as shared libs).

set -uo pipefail

margin="${COREDUMP_MARGIN_SECONDS:-20}"
coredump_filter="${COREDUMP_FILTER:-0x01}"
out_dir="${TEST_UNDECLARED_OUTPUTS_DIR:-${TEST_TMPDIR:-/tmp}}/coredump"

# Applies to every branch below, including the early `exec "$@"` fallbacks:
# ulimit set in this shell is inherited across exec.
ulimit -c unlimited 2>/dev/null || true

rocgdb_bin="$(find -L "${TEST_SRCDIR:-.}" -name "rocgdb" -path "*/bin/rocgdb" 2>/dev/null | head -n 1)"
rocgdb_datadir=""
if [[ -n "${rocgdb_bin}" ]]; then
  rocgdb_bin="$(readlink -f "${rocgdb_bin}")"
  rocgdb_datadir="$(dirname "$(dirname "${rocgdb_bin}")")/share/rocgdb"
fi

deadline="${TEST_TIMEOUT:-0}"

if [[ -z "${rocgdb_bin}" ]]; then
  echo "coredump_wrapper: rocgdb not found under TEST_SRCDIR (${TEST_SRCDIR:-<unset>}), running test without a hang watchdog." >&2
  exec "$@"
fi

if (( deadline <= margin )); then
  echo "coredump_wrapper: TEST_TIMEOUT (${deadline}) too small for margin (${margin}), running test without a hang watchdog." >&2
  exec "$@"
fi

mkdir -p "${out_dir}"

"$@" &
child_pid=$!

# The watchdog (below) runs in a background subshell, so a plain variable
# flag wouldn't be visible across processes to dedup against the SIGTERM
# trap, which fires in this (the main) shell. Use an atomic mkdir as a
# cross-process test-and-set instead.
dump_child() {
  local reason="$1"
  if ! mkdir "${out_dir}/.dump.lock" 2>/dev/null; then
    return
  fi
  if ! kill -0 "${child_pid}" 2>/dev/null; then
    return
  fi

  echo "coredump_wrapper: capturing coredump for pid ${child_pid} (reason: ${reason})" >&2
  echo "${coredump_filter}" > "/proc/${child_pid}/coredump_filter" 2>/dev/null || true

  local base="${out_dir}/${reason}.${child_pid}"
  # Tee the backtrace into the test's own log (stderr), not just the
  # *.backtrace.txt artifact, so it's visible without downloading
  # test.outputs.zip.
  {
    echo "coredump_wrapper: rocgdb backtrace for pid ${child_pid} (reason: ${reason})"
    "${rocgdb_bin}" -nx -batch --data-directory="${rocgdb_datadir}" -p "${child_pid}" \
      -ex "set pagination off" \
      -ex "thread apply all bt full" \
      -ex "generate-core-file ${base}.core" \
      -ex "detach"
  } 2>&1 | tee "${base}.backtrace.txt" >&2

  if [[ -f "${base}.core" ]]; then
    gzip -f "${base}.core"
  fi
}

on_term() {
  dump_child "sigterm"
}
trap on_term TERM INT

(
  sleep "$(( deadline - margin ))"
  if kill -0 "${child_pid}" 2>/dev/null; then
    dump_child "timeout"
  fi
) &
watchdog_pid=$!

exit_code=0
while true; do
  if wait "${child_pid}"; then
    exit_code=0
  else
    exit_code=$?
  fi
  if ! kill -0 "${child_pid}" 2>/dev/null; then
    break
  fi
done

kill "${watchdog_pid}" 2>/dev/null || true
wait "${watchdog_pid}" 2>/dev/null || true

# A process killed by a signal reports exit status 128+signal (bash and the
# wait builtin agree on this). Log it unconditionally -- regardless of
# whether a gdb dump above succeeded, this is a free, guaranteed-correct
# signal number straight from the kernel, unlike ulimit -c's core, which may
# not land anywhere retrievable.
if (( exit_code > 128 )); then
  sig=$(( exit_code - 128 ))
  signame="$(kill -l "${sig}" 2>/dev/null || echo "UNKNOWN")"
  echo "coredump_wrapper: test process (pid ${child_pid}) terminated by signal ${sig} (SIG${signame})" >&2
fi

exit "${exit_code}"
