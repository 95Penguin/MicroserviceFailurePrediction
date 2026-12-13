# Experimental protocol

## Inputs and outcomes

Each sample ends at the last fully observed minute. The decision covers the immediately following minute. Cases are partitioned by deployment group. Both systems use a ten-minute warm-up. Training-only scaling is fit on unique training minutes, with call statistics fit only on observed calls. Binary visibility flags are preserved.

The offline outcome is sustained latency impact, using completed requests. The injection minute is excluded as a target. The reference is computed before injection for label adjudication. The online rolling entry feature uses only past observations.

| System | Entry signal | Minimum traffic per minute | P95 criterion |
| --- | --- | ---: | --- |
| RE2-OB | Frontend operation | 100 | At least 1.5 times baseline and an increase of at least 100 ms |
| RE2-TT | Root HTTP operation | 20 | At least twice the operation baseline and an increase of at least 100 ms |

Two consecutive high minutes are required for an event. TT requires the same operation to remain high. The TT audit produces per-operation time series and preliminary diagnostics. The final TT labeling function applies its own 2.0 ratio. Use the final labels for evaluation. The injected service is used for root supervision only on valid positive windows. Entry observations missing from the target interval are excluded.

### Fold contract

`prepare.py` creates one JSON and one compressed NumPy archive per system and fold. The JSON stores the ordered service names, feature order, scaling statistics, window metadata, partition indices, and archive checksum.

| Array | Shape | Meaning |
| --- | --- | --- |
| X | B × 5 × N × 19 | Per-service metrics, logs, traces and entry features |
| E | B × 5 × K × 3 | Log-transformed count, mean latency and maximum latency for each directed pair |
| M | B × 5 × K | Observed-call indicator |
| endpoints | K × 2 | Caller and callee service indices |
| G | B × 5 × N × N | Symmetric service graph used by panel comparators |
| y | B | Next-minute degradation target |
| roots | B | Candidate service index, or −1 for an unavailable label |

B counts windows, N counts services and K counts indexed directed pairs. M3 uses E, M and endpoints for message passing. It does not consume G. Service pairs share the same GRU and the final minute's visibility mask determines graph connectivity.

## Optimization and metrics

Neural runs use Adam, 30 epochs, batch size 32 and learning rate 0.001. Joint models use risk cross-entropy plus 0.5 times service cross-entropy on root-labeled positive windows. Both outputs use the earliest checkpoint with maximal validation average precision. The alarm threshold maximizes validation F1 over 0.05 through 0.95 in 0.01 increments, taking the first maximum. Equal risk scores enter AP together. Ranking uses the worst rank among ties.

- AP, precision, recall, F1 and false positive rate measure risk prediction.
- Hit@K and mean reciprocal rank use every root-valid positive window, including missed alarms.
- Alarm@K counts windows that triggered an alarm and ranked the labeled service within the first K, divided by all root-valid positives.

## Attribution and adaptation

- [InstantOps](https://doi.org/10.1145/3629526.3645047) motivates graph-based forecasting and service attribution. The local GCN-GRU uses failure labels only. At inference it zeroes each service's standardized input history while keeping the graph fixed and ranks risk drops. This differs from the original permutation protocol.
- [Eadro](https://zbchern.github.io/papers/icse23c.pdf) targets troubleshooting. This adapter calls its encoder and detection and localization heads on five-minute histories with next-minute labels. It uses time-averaged logs, a single trace duration channel and the final panel graph. Compatibility edits are applied in memory to the pinned constructor.
- [LTFP](https://doi.org/10.3390/a19090720) informs the modality-wise temporal encoders, gated fusion and joint readout in this project. These components were adapted from a local LTFP implementation. The separate LTFP comparator loads the pinned author model, combines the union of training dependencies with the two strongest absolute activity correlations per service by elementwise maximum, and uses a single horizon. The activity signal averages absolute standardized features across time and channels.
- The supervised GCN-GRU and service TCN are architecture controls. The self-only comparison removes all inter-service messages while retaining the two graph updates and self messages. M9 and M10 retain the full call mask and service histories. Standardized call values are zeroed before the last minute or at every step, respectively.

The methods use different attribution mechanisms, input subsets and supervision. Comparisons describe these adaptations under the shared evaluation protocol.
