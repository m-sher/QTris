# One-lock native joins between recorded boards

Adding 10,629 native edges raised none of the 40 same-tape scoring ceilings.
Three added edges appear on tied optimal paths. The gains over the earlier
recorded-path envelope come from recomputing score on the recorded keys after
joining histories with different incoming combo or bank.

| Panel | Locks | Recorded envelope | Rescored recorded keys | With native joins | Generated + payable |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 1,536 | 1,861 | 1,865 | 1,865 | 1,437 + 428 |
| Replication | 1,536 | 1,772 | 1,776 | 1,776 | 1,363 + 413 |
| Long | 4,096 | 4,608 | 4,610 | 4,610 | 3,501 + 1,109 |
| Confirmation | 8,192 | 9,067 | 9,067 | 9,067 | 6,864 + 2,203 |

Each seed uses its own recorded zero-garbage piece tape. The scan pins the
54 source files and their SHA-256 values to the original envelope. A source
prefix stops at its first death, B2B break, or decision outside 0–100 ms.
Each native move must arrive at the exact board, draw cursor and held piece
recorded at the next depth. The solver carries combo and payable-bank credit
across joins and admits only B2B-preserving paths. Of the new edges, 9,411
add a spin classification to an existing clearing transition and 904 to an
existing non-clearing transition. The rest span 297 new pairs of adjacent
recorded states.

The two entries counted as missing from native joins are seed 1975973 at
lock 149 and seed 465936900 at lock 191. Both recorded keys were independently
replayed in QTris and found verbatim in native enumeration. Each recorded
run died on the following lock, leaving its post-lock board out of the
next eligible layer. The solver retains the two recorded edges.

An independent backward pass reproduced all recorded-only and native-join
optima. Scalar geometry and score checks and the QTris game core agreed on
all 15,360 chosen locks, including exact draw advancement, hold, combo and
bank. All 40 paths survived with zero breaks. The join receipt regenerated
byte-for-byte from the frozen envelope.

This is a hindsight ceiling for one-lock joins within those recorded next
states. The added keys have no online timing measurement. A move that needs
a new intermediate board, or a sequence outside the recorded states, lies
outside this experiment.
[Frozen sources](timed_trace_envelope01.json) · [Native join receipt](trace_native_joins02.json)
