# Which stations stand out? A note for the process engineer

We trained a model to predict which parts fail the final quality check. This note says which stations it relies on, what we would like you to check, and what the data cannot tell us.

The numbers come from 567,917 parts in four consecutive time periods. In each period, the model was trained only on earlier parts. Overall, 3,500 of these parts failed (0.62%).

## The main finding: one unusual route

Almost every part (97%) is measured at station S33 on line 3. A small group is measured at S32 and has no measurement at S33. We call this the special route.

- It holds **0.5% of the parts but 17% of the failures**.
- About 1 in 5 of its parts fail (20.5%), against 1 in 200 of all other parts.
- The rate fell over the four periods, from 28% to 13%, but stayed far above normal.

Two more facts split this group sharply:

| Parts on the special route | Parts | Failed | Failure rate |
|---|---|---|---|
| Code T2 or T4 at S32, not measured at S38 | 1,179 | 495 | **42.0%** |
| Any other code at S32, not measured at S38 | 1,426 | 105 | 7.4% |
| Measured at S38, any code | 336 | 2 | **0.6%** |

"Code" is the value of one recorded category at S32 (`L3_S32_F3854`). The pattern held in all four periods.

The S38 row needs care. **S38 does not look like a sign of a good part. It looks like a step after a problem.** Of those 336 records, 332 seem to be a second record of a part that is already in the data. S38 is always the last step, usually about 5 time units after the first record ended. Where we know the first result, 145 of 169 had failed. The likely story is: the part fails, goes to S38, is recorded again and passes.

## Other stations

| Station | What we see | How sure we are |
|---|---|---|
| Line 1, S24 | Some measured values point to a higher risk. The model relies on this station in all four periods. | It changes over time. It helped little in the first period. Of the parts flagged mainly because of S24, 24% failed in period 2, 10% in period 3 and 32% in period 4 (only 22 parts). |
| Line 3, S29 and S30 | The model uses them for nearly every part, but only for small adjustments. | Not a lead. Without them, the model finds failures about as well. |
| Line 3, S38 | It lowers the predicted risk of special-route parts that go there. | Consistent in all four periods, but see the caution above. |
| Line 2, and most of line 0 | Little or no effect on finding failures. | Fairly sure for this model. |

## Questions for you

1. Why does a part go to S32 and skip S33? Is it rework, a repair, or a product variant?
2. What do codes T2 and T4 at S32 mean?
3. Is S38 a rework or retest station? If so, does the final check run again after it, and should the part count as one failure, one pass, or both?
4. Did anything change at S24 during the period covered? Its link to failures changed from period to period, with a burst of failures around the end of the first one.

## What the data cannot tell us

- **Causes.** The special route may cause failures, or it may be where parts with a known problem are sent. The data looks the same in both cases.
- **What was measured.** All names and values are anonymized, so we cannot say whether a value is a temperature, a force or a dimension.
- **Most failures.** Using our alert rule, the model flags about 1 failure in 5. The other 4 look like normal parts in this data. A station missing from this note is not proven to be fine.

Please do not change the process based on this note alone. A useful first step is to follow a few parts on the special route and see why they went there.

The model was tuned again on 24 December 2026 and these numbers were updated. The main finding did not change.

Details and method: [results/importance_stability.md](results/importance_stability.md) and [results/s38_copies.md](results/s38_copies.md).
