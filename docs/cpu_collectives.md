# CPU collective tracing

CPU runtime embedders can enable bounded, process-local tracing with
`xla::cpu::GetCpuCollectiveTrace().Configure(capacity)` before executing a
distributed workload. A capacity of zero disables tracing. Reconfiguring clears
the captured events.

```cpp
#include <fstream>
#include "xla/backends/cpu/runtime/collective_trace.h"

auto& trace = xla::cpu::GetCpuCollectiveTrace();
trace.Configure(4096);
// Execute the workload.
auto snapshot = trace.Snapshot();
std::ofstream output("cpu-collectives.json");
xla::cpu::WriteCollectiveTraceJson(snapshot, /*process_id=*/0, output);
trace.Configure(0);
```

Open the output in a Chrome Trace Event viewer. Events are grouped by global
device ID. Each event records the run and operation IDs, collective kind, clique
size and rank when known, logical operand and result bytes, and completion
status. The output distinguishes rendezvous, communicator lookup, and
transport time. Logical bytes are derived from buffer shapes and do not account
for protocol headers or retransmission.

Call `Snapshot(run_id)` to filter by run. In-flight records remain visible
until completion or eviction. Check the overwrite counters when diagnosing a
run with more operations than the configured capacity. The summary API reports
counts by collective kind and latency percentiles for successful retained
events. Monotonic timestamps are relative to each export and require external
clock correlation to compare across hosts.
