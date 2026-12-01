# Search discount on matched zero-garbage games

QTris closed2649 played the same 16 public piece streams from reset, with a 192-lock cap, the selected attention checkpoint, a 100 ms decision deadline, 256 simulations and 16 leaves per round. Both arms used the production zero-garbage player and changed only the discount that the native search applies during backup. Arm order alternated by seed. The trained value head retained its original weights in both arms.

| Discount | Locks | Generated | Ending payable | Total APP | Perfect clears | Combo uplift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.97 | 3,072 | 2,511 | 792 | 1.07520 | 150 | 65 |
| 1.00 | 3,072 | 2,502 | 771 | 1.06543 | 132 | 61 |

Every game reached the cap with zero deaths, breaks and deadline misses. The undiscounted arm lost one credit across the first eight seeds and 29 on the replication seeds. Its pooled difference was −0.00977 APP, with a paired seed-bootstrap 95% interval of −0.02702 to +0.00977. Neither arm advanced the corresponding development, replication, pooled, or individual gallery record. Time budgeting allows a repeated run to complete different simulation counts. These measurements concern changing the search discount with a fixed critic. Retraining the critic for a different horizon would be a separate intervention.

The [runner](paired_search_discount.py) invokes the same live controller used by the demo. The [verification](verify_search_discount.py) replayed all 6,144 locks with the game core and independent scalar movement and scoring rules. The [trace](paired_search_discount16.json) and [verification receipt](paired_search_discount16_verified.json) include the seed pairs, hashes and yields.

```bash
D=docs/diagnostics/2026-11-29-total-app
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --no-sync python "$D/paired_search_discount.py" /tmp/qtris-discount.json \
  "$D/public_finish_retile_closed2649_dev08.json" "$D/public_finish_retile_closed2649_rep08.json"
uv run --no-sync python "$D/verify_search_discount.py" /tmp/qtris-discount.json /tmp/qtris-discount-verified.json
```
