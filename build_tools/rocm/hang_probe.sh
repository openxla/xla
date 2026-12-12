#!/usr/bin/env bash
# Copyright 2026 The OpenXLA Authors.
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
# ============================================================================
#
# Stall probe for test actions, used as bazel test --run_under.
#
# For every test it logs which machine, container and GPU ran it and how loaded
# the machine was (START and END lines), so test.log files can be grouped by
# node. If the test is still running close to its deadline, it takes two
# snapshots of the test's process tree from /proc (to tell a stuck test from a
# slow one), attaches a debugger to every process of the tree, prints all
# thread backtraces and kills the test with exit code 124 before the executor
# does. Every probe line starts with HANGPROBE and goes to stderr, so it ends
# up in test.log, which the executor returns for timed out tests too.
#
# The executor kills a timed out test with SIGALRM and no grace period, so the
# backtraces have to be taken before the deadline: the deadline is
# min(TEST_TIMEOUT, HANG_PROBE_DEADLINE_S), and the snapshots are taken
# HANG_PROBE_SNAPSHOT_LEAD_S and HANG_PROBE_DUMP_LEAD_S seconds before it.
# HANG_PROBE_AFTER_S overrides the dump time.
#
# Containers usually run with Yama ptrace_scope=1, which only lets an ancestor
# attach. The test therefore runs in a subshell that execs the debugger, so the
# debugger becomes an ancestor of every process of the test.
#
# CI logs are public: environment values whose names look like secrets are
# redacted.

set -u

log() { echo "HANGPROBE $*" >&2; }

SECONDS=0
START_EPOCH="$(date +%s)"
DEADLINE="${TEST_TIMEOUT:-900}"
if (( DEADLINE > ${HANG_PROBE_DEADLINE_S:-900} )); then
  DEADLINE="${HANG_PROBE_DEADLINE_S:-900}"
fi
DUMP_AT=$(( DEADLINE - ${HANG_PROBE_DUMP_LEAD_S:-90} ))
SNAP_AT=$(( DEADLINE - ${HANG_PROBE_SNAPSHOT_LEAD_S:-180} ))
# Short deadlines leave no room for the fixed leads: use fractions instead.
(( DUMP_AT < DEADLINE * 3 / 4 )) && DUMP_AT=$(( DEADLINE * 9 / 10 ))
(( SNAP_AT < DEADLINE / 2 )) && SNAP_AT=$(( DEADLINE * 3 / 4 ))
if [[ -n "${HANG_PROBE_AFTER_S:-}" ]]; then
  DUMP_AT="$HANG_PROBE_AFTER_S"
  SNAP_AT=$(( DUMP_AT * 2 / 3 ))
fi
(( DUMP_AT < 1 )) && DUMP_AT=1
(( SNAP_AT < 0 )) && SNAP_AT=0
MAX_PROCS="${HANG_PROBE_MAX_PROCS:-6}"
TMP="$(mktemp -d "${TEST_TMPDIR:-/tmp}/hangprobe.XXXXXX")"

rd() { [[ -r "$1" ]] && tr '\n' ' ' < "$1" 2> /dev/null | sed 's/ *$//'; }
kv() { awk -v k="$2" '$1 == k { print $2; exit }' "$1" 2> /dev/null; }

# Identity of the machine and container. boot_id is shared by every container
# on one machine, so it is the key to group tests by node.
node_info() {
  log "NODE boot_id=$(rd /proc/sys/kernel/random/boot_id)" \
      "host=$(hostname 2> /dev/null)" \
      "machine_id=$(rd /etc/machine-id || echo na)" \
      "uptime_s=$(cut -d. -f1 /proc/uptime)" \
      "kernel=$(uname -r)" \
      "target=${TEST_TARGET:-na}" \
      "shard=${TEST_SHARD_INDEX:-na}/${TEST_TOTAL_SHARDS:-na}" \
      "run=${TEST_RUN_NUMBER:-na}" \
      "start_epoch=$START_EPOCH" \
      "test_timeout=${TEST_TIMEOUT:-na} dump_at=$DUMP_AT"
  log "NODE cgroup=\"$(head -c 300 /proc/self/cgroup | tr '\n' ' ')\"" \
      "nproc=$(nproc 2> /dev/null)" \
      "online=$(getconf _NPROCESSORS_ONLN 2> /dev/null)" \
      "cpus_allowed=$(awk '/^Cpus_allowed_list:/ { print $2 }' /proc/self/status)" \
      "cpu.max=\"$(rd /sys/fs/cgroup/cpu.max)\"" \
      "memory.max=$(rd /sys/fs/cgroup/memory.max)" \
      "ptrace_scope=$(rd /proc/sys/kernel/yama/ptrace_scope || echo na)" \
      "cap_eff=$(awk '/^CapEff:/ { print $2 }' /proc/self/status)" \
      "uid=$(id -u)"
  env | grep -E '^(ENGFLOW|EXECUTOR|NODE_|POD_|KUBERNETES|K8S|HOSTNAME|BB_|RBE|REMOTE)' |
      sort | while IFS='=' read -r k v; do
    [[ "$k" =~ (TOKEN|KEY|SECRET|PASS|CRED|AUTH|CERT) ]] && v="<redacted>"
    log "ENVVAR $k=${v:0:160}"
  done
}

# GPUs this container can open, with the identifiers that survive across
# containers: KFD unique_id and PCI location.
gpu_info() {
  local n p minor gpus=""
  for n in /sys/class/kfd/kfd/topology/nodes/*; do
    p="$n/properties"
    [[ -r "$p" && "$(kv "$p" simd_count)" != "0" ]] || continue
    minor="$(kv "$p" drm_render_minor)"
    [[ -e "/dev/dri/renderD$minor" ]] || continue
    gpus+="${gpus:+,}node${n##*/}:renderD$minor:uid=$(kv "$p" unique_id):loc=$(kv "$p" domain).$(kv "$p" location_id)"
  done
  log "GPU rocr=${ROCR_VISIBLE_DEVICES:-unset} hip=${HIP_VISIBLE_DEVICES:-unset}" \
      "kfd=$([[ -e /dev/kfd ]] && echo yes || echo no) gpus=${gpus:-none}"
}

# Load of the machine and of this container's cgroup, and the busy percentage
# and VRAM use of the GPUs this container can open.
load_info() {
  local tag="$1" r psi="" gpu="" d busy vram
  for r in cpu io memory; do
    [[ -r "/proc/pressure/$r" ]] &&
        psi+=" psi_$r=$(awk '/^some/ { split($2, a, "="); print a[2] }' "/proc/pressure/$r")"
    [[ -r "/sys/fs/cgroup/$r.pressure" ]] &&
        psi+=" cg_psi_$r=$(awk '/^some/ { split($2, a, "="); print a[2] }' "/sys/fs/cgroup/$r.pressure")"
  done
  for d in /dev/dri/renderD*; do
    [[ -e "$d" ]] || continue
    busy="$(rd "/sys/class/drm/${d##*/}/device/gpu_busy_percent")"
    vram="$(rd "/sys/class/drm/${d##*/}/device/mem_info_vram_used")"
    [[ -n "$busy$vram" ]] && gpu+="${gpu:+,}${d##*/}:${busy:-na}%:$(( ${vram:-0} / 1048576 ))MB"
  done
  log "$tag t=$SECONDS loadavg=\"$(cut -d' ' -f1-3 /proc/loadavg)\"" \
      "memavail_mb=$(awk '/^MemAvailable:/ { print int($2 / 1024) }' /proc/meminfo)" \
      "throttled_usec=$(kv /sys/fs/cgroup/cpu.stat throttled_usec)" \
      "nr_throttled=$(kv /sys/fs/cgroup/cpu.stat nr_throttled)" \
      "disk_free_mb=$(df -Pm . 2> /dev/null | awk 'NR == 2 { print $4 }')" \
      "gpu_busy=${gpu:-na}${psi}"
}

# The test process and its descendants, breadth first, at most MAX_PROCS.
tree_pids() {
  local s line pid rest out=() queue=("$1") p
  : > "$TMP/ppid"
  for s in /proc/[0-9]*/stat; do
    read -r line < "$s" 2> /dev/null || continue
    pid="${line%% *}"
    rest="${line##*) }"
    set -- $rest
    echo "$pid $2" >> "$TMP/ppid"
  done
  while (( ${#queue[@]} > 0 && ${#out[@]} < MAX_PROCS )); do
    p="${queue[0]}"
    queue=("${queue[@]:1}")
    out+=("$p")
    queue+=($(awk -v p="$p" '$2 == p { print $1 }' "$TMP/ppid"))
  done
  echo "${out[@]}"
}

# Per process counters that tell a stuck process from a slow one between two
# snapshots, thread states and kernel wait channels, the futexes the threads
# wait on, and the kernel stacks if they are readable.
proc_snapshot() {
  local tag="$1" pid="$2" p st
  load_info "$tag"
  for p in $(tree_pids "$pid"); do
    st="$(cat "/proc/$p/stat" 2> /dev/null)" || continue
    set -- ${st##*) }
    log "$tag pid=$p comm=$(rd "/proc/$p/comm") state=$1 threads=$(ls "/proc/$p/task" 2> /dev/null | wc -l)" \
        "cpu_ticks=$(( ${12} + ${13} ))" \
        "vcsw=$(awk '/^voluntary_ctxt_switches/ { print $2 }' "/proc/$p/status" 2> /dev/null)" \
        "nvcsw=$(awk '/^nonvoluntary_ctxt_switches/ { print $2 }' "/proc/$p/status" 2> /dev/null)" \
        "rchar=$(kv "/proc/$p/io" rchar:) wchar=$(kv "/proc/$p/io" wchar:)" \
        "rss_mb=$(awk '/^VmRSS:/ { print int($2 / 1024) }' "/proc/$p/status" 2> /dev/null)" \
        "cmd=\"$(tr '\0\n' '  ' < "/proc/$p/cmdline" 2> /dev/null | cut -c1-200)\""
    [[ "$tag" == "SNAP2" ]] || continue
    dump_threads "$p"
    dump_futexes "$p"
    dump_kernel_stacks "$p"
  done
}

dump_threads() {
  local pid="$1" t
  for t in /proc/"$pid"/task/*; do
    echo "comm=$(cat "$t/comm" 2> /dev/null)" \
         "state=$(awk '{ print $3 }' "$t/stat" 2> /dev/null)" \
         "wchan=$(cat "$t/wchan" 2> /dev/null)"
  done | sort | uniq -c | sort -rn | head -n 20 | while read -r n rest; do
    log "THREADS pid=$pid n=$n $rest"
  done
}

dump_kernel_stacks() {
  local pid="$1" t
  [[ -r "/proc/$pid/task/$pid/stack" ]] || return 0
  for t in /proc/"$pid"/task/*; do
    awk '{ printf "%s;", $2 }' "$t/stack" 2> /dev/null
    echo
  done | grep . | sort | uniq -c | sort -rn | head -n 8 | while read -r n stack; do
    log "KSTACK pid=$pid n=$n ${stack:0:400}"
  done
}

# Resolves the futex each sleeping thread waits on to the mapping and, for
# addresses inside a shared object or its .bss, to the nearest symbol.
dump_futexes() {
  local pid="$1" t nr uaddr rest
  # /proc/PID/task/TID/syscall needs ptrace access, which Yama ptrace_scope=1
  # only grants to ancestors. This shell is an ancestor of the test, so read
  # the files here (redirecting to a file), not in a forked pipeline stage.
  for t in /proc/"$pid"/task/*; do
    read -r nr uaddr rest < "$t/syscall" 2> /dev/null || continue
    [[ "$nr" == "202" ]] && echo "$uaddr"
  done > "$TMP/raw"
  sort "$TMP/raw" | uniq -c | sort -rn > "$TMP/addrs"
  cp "/proc/$pid/maps" "$TMP/maps" 2> /dev/null || return 0
  local count addr a range perms off dev inode path start end last_path base where sym file
  while read -r count addr; do
    a=$((addr))
    where="unmapped"; sym=""; last_path=""
    while read -r range perms off dev inode path; do
      start=$((16#${range%-*})); end=$((16#${range#*-}))
      # Anonymous mappings right after a shared object are its .bss.
      [[ -n "$path" ]] && last_path="$path"
      if (( a >= start && a < end )); then
        if [[ -z "$path" && "$last_path" == /* ]]; then path="$last_path (.bss)"; fi
        where="${path:-[anon]}"
        file="${path% (.bss)}"
        if [[ "$file" == /*.so* || "$file" == */_solib_* ]] && command -v nm > /dev/null; then
          base=$((16#$(awk -v f="$file" '$6 == f { split($1, r, "-"); print r[1]; exit }' "$TMP/maps")))
          # mawk has no strtonum, so parse the hex addresses by hand.
          sym="$(nm -n --defined-only -C "$file" 2> /dev/null | awk -v v="$(( a - base ))" '
              function hex(s,  i, n) {
                n = 0; s = tolower(s)
                for (i = 1; i <= length(s); i++) n = n * 16 + index("0123456789abcdef", substr(s, i, 1)) - 1
                return n
              }
              { if (hex($1) <= v) best = $0; else exit } END { print best }')"
        fi
        break
      fi
    done < "$TMP/maps"
    log "FUTEX pid=$pid threads=$count addr=$addr in=${where##*/} sym=${sym:-?}"
  done < <(head -n 12 "$TMP/addrs")
}

find_gdb() {
  local g pattern
  command -v gdb 2> /dev/null && return
  for pattern in "*/bin/rocgdb-pynone" "*/bin/rocgdb"; do
    g="$(find -L "${TEST_SRCDIR:-.}" -path "$pattern" -type f 2> /dev/null | head -n 1)"
    [[ -n "$g" ]] && { echo "$g"; return; }
  done
}

if (( $# == 0 )); then
  log "usage hang_probe.sh TEST_BINARY ARGS"
  exit 2
fi

node_info
gpu_info
load_info START
PIDFILE="$TMP/pid"

(
  "$@" &
  test_pid=$!
  echo "$test_pid" > "$PIDFILE"
  snapped=0
  while kill -0 "$test_pid" 2> /dev/null; do
    if (( !snapped && SECONDS >= SNAP_AT )); then
      snapped=1
      log "SLOW test still running after ${SECONDS}s, pid=$test_pid deadline=$DEADLINE"
      proc_snapshot SNAP1 "$test_pid"
    fi
    if (( SECONDS >= DUMP_AT )); then
      log "HANG test still running after ${SECONDS}s, pid=$test_pid deadline=$DEADLINE"
      proc_snapshot SNAP2 "$test_pid"
      pids=($(tree_pids "$test_pid"))
      gdb="$(find_gdb)"
      if [[ -z "$gdb" ]]; then
        log "HANG no debugger found, killing the test"
        kill -KILL "${pids[@]}" 2> /dev/null
        exit 124
      fi
      # Each -ex runs even if an earlier one failed, so a process that exited
      # or refused the attach does not lose the others.
      args=(-batch -nx -iex "set debuginfod enabled off"
            -ex "set pagination off" -ex "set width 0" -ex "set confirm off"
            -ex "set print thread-events off" -ex "set print inferior-events off")
      i=0
      for p in "${pids[@]}"; do
        i=$(( i + 1 ))
        (( i > 1 )) && args+=(-ex "add-inferior" -ex "inferior $i")
        args+=(-ex "attach $p")
      done
      args+=(-ex "info inferiors" -ex "info threads"
             -ex "thread apply all bt ${HANG_PROBE_BT_DEPTH:-40}"
             -ex "kill inferiors $(seq -s ' ' 1 "$i")" -ex "quit 124")
      log "STACKS BEGIN gdb=$gdb pids=${pids[*]} t=$SECONDS"
      exec "$gdb" "${args[@]}" >&2
    fi
    sleep 1
  done
  wait "$test_pid"
) &
RUNNER=$!

on_signal() {
  log "SIGNAL $1 t=$SECONDS, killing the test"
  load_info KILLED
  local pid
  pid="$(cat "$PIDFILE" 2> /dev/null)"
  kill -KILL $([[ -n "$pid" ]] && tree_pids "$pid") "$RUNNER" 2> /dev/null
  rm -rf "$TMP"
  exit 142
}
trap 'on_signal ALRM' ALRM
trap 'on_signal TERM' TERM
trap 'on_signal INT' INT

wait "$RUNNER"
RC=$?
# If the debugger failed to attach, it exits without killing the test.
TEST_PID="$(cat "$PIDFILE" 2> /dev/null)"
if [[ -n "$TEST_PID" ]] && kill -0 "$TEST_PID" 2> /dev/null; then
  log "STACKS END debugger rc=$RC, test still alive, killing it"
  kill -KILL $(tree_pids "$TEST_PID") 2> /dev/null
  RC=124
elif (( SECONDS >= DUMP_AT )); then
  log "STACKS END rc=$RC t=$SECONDS"
fi
load_info END
log "EXIT rc=$RC wall_s=$SECONDS"
rm -rf "$TMP"
exit "$RC"
