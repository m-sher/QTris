# Linux native PC10 repair

`column_pc_repair.x86_64-linux-gnu.so.gz` contains the strict repair ELF used by the evaluated closed2649 controller. It targets Linux x86-64 and depends on the system C, math, and OpenMP runtime libraries.

| File | SHA-256 |
|---|---|
| Gzip archive | `f4f68c14e2d0905f5a620cf79ded4418691ff2732e5983f5c873a09169d58e0e` |
| Decoded ELF | `8e0234a8ed2213c6a361e603e3bbf6d1a843466565a1a99165f862dddb278158` |

The recovered strict solver source is `docs/diagnostics/2026-11-29-total-app/pc_patterns/column_pc_repair_strict.c`. It exports `column_pc_solve_c` and uses the shared C movement and scoring engine in `tetrisenv/TetrisEnv/b2b_search.c`. The archived ELF embeds an earlier revision of that engine. Building the recovered source with the current engine produces a different ELF. Use the checksummed archive to reproduce the evaluated binary.

```sh
P=docs/diagnostics/2026-11-29-total-app/pc_patterns
B=build/pc10-research
mkdir -p "$B"
gcc -O3 -std=c11 -fPIC -shared -fopenmp "$P/column_pc_repair_strict.c" \
    tetrisenv/TetrisEnv/pathfinder.c -lm -o "$B/column_pc_repair_local.so"
```

The anytime planner and utility libraries regenerate byte for byte with Ubuntu GCC 13.3.0 from the same source directory.

```sh
g++ -O3 -std=c++17 -fPIC -shared "$P/retro_bellman_anytime.cpp" \
    -o "$B/retro_bellman_anytime.so"
g++ -O3 -std=c++17 -fPIC -shared "$P/retro_utility_native.cpp" \
    -o "$B/retro_utility_native.so"
```
