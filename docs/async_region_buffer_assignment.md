# Buffer assignment in async regions

## Async reservations in heap traces

Between [`async-start` and `async-done`](./async_ops.md), the parent computation
can allocate buffers while the async region is still using its scratch space.
The region's local heap events describe when its temporary buffers can reuse
space **within the region**. A local `FREE` does not tell the parent when that
space becomes available. The parent must reserve the region's entire scratch
space through `async-done`.

### How a local free can hide a peak

Suppose an async region needs 128 bytes of scratch space, including alignment
padding, for a 96-byte temporary `S`. The parent allocates a 64-byte buffer `P`
before the region finishes. The heap trace stores the local events together,
so their order relative to parent events does not imply execution order.

| Index | Scope  | Event     | Parent (B) | Reserved (B) | Padded total (B) |
| ----: | ------ | --------- | ---------: | -----------: | ---------------: |
|     0 | Local  | `ALLOC S` |          0 |          128 |              128 |
|     1 | Local  | `FREE S`  |          0 |          128 |              128 |
|     2 | Parent | `ALLOC P` |         64 |          128 |              192 |
|     3 | Parent | `FREE P`  |          0 |            0 |                0 |

Here the region finishes just before event 3. At event 2, the padded peak is
**192 bytes** (128 + 64) and the unpadded peak is **160 bytes** (96 + 64).
Older readers that ignore reservations see `FREE S` before `ALLOC P` and miss
the overlap. This affects the reported peak. Execution uses the buffer slices
recorded in the buffer assignment.

### Reading a reservation

Each entry in `HeapSimulatorTrace.async_reservations` describes two ranges in
the same zero-based event list. In the example, `first_local_event = 0`,
`local_event_count = 2`, `end_event = 3`, and `size = 128` bytes.

*   **Local events** start at `first_local_event` and span `local_event_count`
    events, or `[0, 2)` here. Replay them separately to compute the region's
    peak live unpadded bytes. Track buffer lifetimes and aliases independently
    for each region, even when the parent uses the same buffer IDs.
*   **The reservation** spans `[first_local_event, end_event)`, or `[0, 3)`.
    For module-wide accounting, replace the local events with one reservation.
    Charge its packed `size` to padded usage and its local unpadded peak to
    unpadded usage. Applying the local events to the parent as well would count
    the scratch space twice.

Local event ranges must be nonempty, ordered, and disjoint. Reservation
lifetimes can overlap, in which case all active reservations contribute to the
peak calculation. Each reservation covers its entire local range. Its exclusive
`end_event` can equal the number of events in the trace, but cannot fall inside
another local range.

### Attributing the peak to buffers

For each allocation, XLA finds the earliest peak using the full packed size of
each active reservation that belongs to that allocation. To identify the
logical buffers at that peak, XLA combines the live parent buffers with the
buffers live at each active region's earliest local peak. In the example,
these are `P` and `S`. This attribution estimates which buffers overlap because
the trace does not record the relative progress of the two computations.
