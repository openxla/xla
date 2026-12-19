# Buffer assignment in async regions

## The design of `AsyncReservation` in heap traces

An [async region](./async_ops.md) can reuse scratch space as soon as the last
local user of that space releases it. The parent computation must reserve
the same space from `async-start` through `async-done` because it cannot tell
how far the region has progressed.

Replaying a local `FREE` in the parent trace can release scratch space too
early. Extending every temporary's lifetime to `async-done` would make
temporaries that reuse the same bytes appear live together.

[`HeapSimulatorTrace`][proto] keeps each region's `ALLOC`, `SHARE_WITH`, and
`FREE` events together in local schedule order. A separate repeated field,
`async_reservations`, stores one `AsyncReservation` per packed region.
Each record links a block of local events to the lifetime and size of the
scratch space in the parent. This preserves the original buffer IDs and
avoids adding a synthetic buffer or a new event kind.

### Encoding the two ranges

An `AsyncReservation` describes two half-open ranges in the same zero-based
`events` list. Both start at `first_local_event`, the length of the trace
just before the region's local events are appended at `async-start`.

*   The **local event range** ends at `first_local_event + local_event_count`.
    Parent replay resumes at this boundary.
*   The **reservation lifetime** ends at `end_event`, the length of the trace
    after processing `async-done`. This boundary can coincide with the end of
    the local events or come later.

For example, consider two async regions, R1 and R2. In R1, temporary B reuses
A's storage. R2 uses C, and the parent allocates D while both regions are
active. Each buffer holds 32 bytes. R1 reserves 64 bytes including padding.

```text
Boundary       0    1    2    3    4    5    6    7    8
Event          | +A | -A | +B | -B | +C | -C | +D | -D |
R1 local       [-------------------)
R1 reserved    [----------------------------------)
R2 local                           [---------)
R2 reserved                        [-------------------)
```

Here `+` means `ALLOC` and `-` means `FREE`. Boundary *i* precedes event *i*.
The diagram shows the order in the trace. The relative execution order of
events on different streams is unknown.

| Field               |  R1 |  R2 | Meaning                                   |
| ------------------- | --: | --: | ----------------------------------------- |
| `first_local_event` |   0 |   4 | Start of the local events and reservation |
| `local_event_count` |   4 |   2 | Number of consecutive local events        |
| `end_event`         |   7 |   8 | Exclusive end of the reservation          |
| `size` (bytes)      |  64 |  32 | Packed scratch space, including padding   |

R1's local events occupy `[0, 4)`, but its reservation spans `[0, 7)`.
It still holds 64 bytes when R2 starts and when the parent allocates D at
event 6. Replay releases R1's reservation before event 7. R2 remains active
through the last event, so its `end_event` equals `events_size()`.

### How replay uses the two ranges

`WalkHeapTrace` replaces each local block with a single reservation step
during parent replay. Applying the individual events to the parent as well
would double-count the scratch space.

*   **Padded usage** adds each active reservation's packed `size` to the
    parent's live bytes. At event 6 the peak is 32 + 64 + 32 = **128 bytes**.
*   **Unpadded usage** adds each active region's peak live unpadded bytes.
    Replay computes this peak separately for each local block, keeping
    lifetimes and aliases independent even when buffer IDs coincide. A and
    B reuse storage, so R1 contributes only 32 bytes. The unpadded peak is
    32 + 32 + 32 = **96 bytes**.

XLA finds each allocation's earliest peak using only the reservations that
belong to it. It reports the live parent buffers together with the buffers
at each active region's earliest local peak. A and B tie, so XLA selects A
and reports **A, C, and D**. This is an estimate because the trace cannot
tell which local buffer was live when D was allocated.

### Trace invariants and compatibility

Reservations must have positive sizes and nonempty, ordered, disjoint local
event ranges. Their lifetimes may overlap. Each reservation must cover its
own local events and end no later than the final trace boundary. Since replay
steps over a whole local block at once, an end can fall on either boundary of
another block but never inside it. In the example, boundaries 4 and 6 are
valid ends for R1. Boundary 5 would split R2's local events.

Remapping a preset trace can remove redundant events. XLA updates all three
boundaries by counting the events retained before each one. The difference
between the new local boundaries gives the new `local_event_count`. The
packed size stays the same.

Older readers can still replay the original events, but may underestimate
peak memory if they ignore `async_reservations`. Execution uses the buffer
slices recorded in the buffer assignment, so this affects only reporting.

[proto]: https://github.com/openxla/xla/blob/main/xla/service/hlo.proto
