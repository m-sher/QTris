# Alternative keys that rejoin a recorded state

We replayed the two closed2649 zero-garbage panels from reset. At each occupied-hold, mature-B2B, nonempty position we considered three through six placements when the recorded moves cleared at least one row. Search used the publicly visible pieces and the recorded future board as a target. The target also fixed the held piece, B2B counter and combo. Every admitted alternate kept B2B throughout. The future endpoint makes this a hindsight diagnostic.

Across 16 games, the native search exhausted 6,685 of 8,437 windows within eight milliseconds each. It found a witness at 7,721 windows. Only two improved generated attack, by one each on seeds 404752516 and 1502492344. The other 1,752 searches reached the deadline, so a higher gain there remains possible. A weighted interval calculation selected disjoint changes for each seed. Replaying the stitched keys for all 3,072 placements through both the independent scalar rules and the gameplay environment raised generated attack from 2,539 to 2,541. All 16 still reached 192 with no B2B breaks and the same 800 payable. The two credits cover 2 of the 348 additional credits needed for the 1.2 cohort target.

The result applies to alternate paths that restore these particular recorded states within six locks. Changing the shape or inventory of the board may open additional opportunities.

Inputs are public_finish_retile_closed2649_dev08.json and public_finish_retile_closed2649_rep08.json one directory up. The receipt retro_endpoint_credit16.json includes input hashes and every selected key. From the repository root run

```bash
d=docs/diagnostics/2026-11-29-total-app
p="$d/pc_patterns"
cc -O3 -std=c99 -fopenmp -shared -fPIC "$p/surface_return_five.c" tetrisenv/TetrisEnv/pathfinder.c -lm -o build/pc10-research/surface_endpoint.so
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python "$p/retro_endpoint_credit.py" "$d/public_finish_retile_closed2649_dev08.json" "$d/public_finish_retile_closed2649_rep08.json" --library build/pc10-research/surface_endpoint.so --out "$p/retro_endpoint_credit16.json"
```
