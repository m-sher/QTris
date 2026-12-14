# Washing Machine

Run `uv run demo --controller washing-machine --seed 101 --garbage-chance 0`
to watch the controller build from an empty board. The demo displays the entry
pose and eight quarter turns. Step through them with the right arrow. The lock
counter advances once per placement. Solo play defaults to 15% garbage chance.
Add `--mode 1v1` instead of the garbage options for self-play.

The controller needs the native search library. Build it from the checkout with
`(cd tetrisenv && uv run python setup.py build_ext --inplace)`.

## Triangle room controls

The Triangle connector lives outside Git. On an installation with a matching
unmodified `tetrio/` directory, run `git apply --check scripts/triangle-washing.patch`
and then `git apply scripts/triangle-washing.patch` once from the repository root.
Restart the connector after building the native library and applying the patch.

The bot starts in MCTS mode. Allowlisted players can use these room commands.

| Command | Effect |
| --- | --- |
| `!washing on` | Play Washing Machine on ten-column boards until switched off |
| `!washing` | Show the current setting |
| `!washing off` | Return to MCTS with the existing search budget |

Changing modes discards unsent moves and preserves the pace settings. Any
round that uses Washing Machine stays off the local rating ladder, including
a round where the player switches back to MCTS. Four-wide games keep MCTS.

Run `bun --env-file=/dev/null smoke_offline.ts` from `tetrio/connect` to
exercise the room commands and Python adapter against Triangle's local engine.
The test checks bottom locks and compares the adapter replay to the engine.

For a dedicated ten-column bot, the local harness can instead launch
`scripts/triangle_washing_machine.py` directly. This launcher always uses
Washing Machine. Both paths send one key sequence per lock and need no lock
notification.

## Search and execution

Each decision searches up to 96 retained positions per ply over the active
piece, hold and five public previews. An empty hold can consume an extra
preview, so the first search spans five placements. A filled hold allows six.
The controller uses the last complete ply if it runs out of planning time.
It replans from the next observation without caching commitments across garbage
changes, previews or rewinds.

A useful precursor has a three-cell gap, support below its two outer cells
and a partially filled row above it. Clearing that row can leave one floating
cell. The search also values a side wall for the kick over the center and
reserving a matching J or L. A completed path earns more than partial shapes.
The beam keeps line clears that spend B2B. It scores attack, stack height,
covered cells and surface roughness alongside construction.

When visible height plus queued garbage reaches 10, the controller devotes
the beam to recovery. It resumes construction as soon as that sum falls
below 10. Pending rows inform risk. The planner does not know the holes in
incoming garbage or simulate future arrivals.

An L enters from the right and turns clockwise underneath the center.
A J enters from the left and turns counterclockwise. Both start their
two revolutions below the floating cell and return there before locking.
One clockwise L revolution looks like this.

```text
...    L..    LLL    .LL    ...
.#L    L#.    L#.    .#L    .#L
LLL    LL.    ...    ..L    LLL
```

The pathfinder checks the entry, kicks and soft drops for one full circuit.
It repeats the same six inputs from the identical pose, then hard drops
without further movement. The three cells under the center can complete
a line. The search scores the final rotation under QTris spin rules.
An orbit takes 16 to 19 inputs including optional hold and translation.
Only Washing Machine play uses the wider action buffer.

## Evaluation

Run `uv run python scripts/evaluate_washing_machine.py` for JSON lines with
individual lock numbers and pooled results. The paired control uses the same
beam with construction and orbit execution disabled. Both arms use the same
pieces and pre-drawn garbage arrivals by seed. The evaluation checks the nine
poses through QTris key playback and checks that the hard drop leaves the
piece under the center. It commits the serialized action before counting
a completion. `orbit_clears` counts machines that cleared at least one line.
Rates use locks actually played.

### Matched games on seeds 101 through 106

Each game ran for 256 placements. Garbage chance 0.15 means a 15% chance
per lock of receiving one to four rows. The controller uses a 70 ms planning
budget within the demo's 100 ms deadline. Timing can affect the final depth.

| Garbage chance | Finish | Survived | Machines | Per 100 | Realized APP | Productive APP | Surge APP | Payable terminal B2B |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Bottom | 6/6 | 85 | 5.53 | 0.299 | 0.153 | 0.020 | 0 |
| 0 | Earlier side or top | 6/6 | 79 | 5.14 | 0.267 | 0.141 | 0.000 | 0 |
| 0.15 | Bottom | 6/6 | 32 | 2.08 | 0.511 | 0.280 | 0.006 | 0 |
| 0.15 | Earlier side or top | 6/6 | 34 | 2.21 | 0.475 | 0.227 | 0.005 | 0 |

Bottom locks cleared lines on 63 of 85 machines without garbage and 28 of
32 under pressure. The earlier rows use saved measurements from the
15-input controller. Both versions used the same recovery threshold.
The wider buffer also expands the set of centers reachable with hold.
On seed 101 without garbage, the first bottom lock occurred on placement
15 and the last on placement 252.

### Additional pressure games

On seeds 201 through 206 with the same 0.15 garbage chance, all six games
reached 256 locks. Bottom locks produced 39 machines (2.54 per 100) and
32 of them cleared lines. Realized APP was 0.471, productive APP was 0.247
and surge APP was 0.007. No terminal bank was payable. The earlier controller
completed 34 machines (2.21 per 100) with 0.495 realized APP.

Across both pressure groups, bottom locks produced 71 machines in 3,072
placements, with 0.491 realized APP. These measurements cover simulated
garbage and local key execution. Real opponents and network timing can
change the result.
