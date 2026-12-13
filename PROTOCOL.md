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

## How pair histories enter the model

Each directed pair contributes log-transformed count, mean latency, maximum latency and a visibility bit at each of five steps. Missing steps have zero numeric inputs and an explicit zero mask. A shared GRU encodes the sequence. A pair absent in the last minute sends no messages. For an active pair, the two message directions use the same observed history. The caller as source contributes a positive role vector and the callee contributes its negative. Self messages have zero role and zero edge evidence.

Both the attention score and the message content use the pair encoding. Each of two layers aggregates over available incoming messages and self messages. The updated states feed a mean/max system readout and a service readout conditioned on the system representation. The model does not identify a causal propagation direction.

## Optimization and metrics

Supervised neural runs use Adam, 30 epochs, batch size 32 and learning rate 0.001. Joint models use risk cross-entropy plus 0.5 times service cross-entropy on root-labeled positive windows. Both outputs use the earliest checkpoint with maximal validation average precision. The alarm threshold maximizes validation F1 over 0.05 through 0.95 in 0.01 increments, taking the first maximum. Equal risk scores enter AP together. Ranking uses the worst rank among ties.

- AP, precision, recall, F1 and false positive rate measure risk prediction.
- Hit@K and mean reciprocal rank use every root-valid positive window, including missed alarms.
- Alarm@K counts windows that triggered an alarm and ranked the labeled service within the first K, divided by all root-valid positives.

## Attribution and adaptation

- [InstantOps](https://doi.org/10.1145/3629526.3645047) motivates graph-based forecasting and service attribution. The local GCN-GRU uses failure labels only. At inference it zeroes each service's standardized input history while keeping the graph fixed and ranks risk drops. This differs from the original permutation protocol.
- [Eadro](https://zbchern.github.io/papers/icse23c.pdf) targets troubleshooting. This adapter calls its encoder and detection and localization heads on five-minute histories with next-minute labels. It uses time-averaged logs, a single trace duration channel and the final panel graph. Compatibility edits are applied in memory to the pinned constructor.
- [LTFP](https://doi.org/10.3390/a19090720) informs the modality-wise temporal encoders, gated fusion and joint readout in this project. These components were adapted from a local LTFP implementation. The separate LTFP comparator loads the pinned author model, combines the union of training dependencies with the two strongest absolute activity correlations per service by elementwise maximum, and uses a single horizon. The activity signal averages absolute standardized features across time and channels.
- The supervised GCN-GRU and service TCN are architecture controls. The self-only comparison removes all inter-service messages while retaining the two graph updates and self messages. M9 and M10 retain the full call mask and service histories. Standardized call values are zeroed before the last minute or at every step, respectively.

The methods use different attribution mechanisms, input subsets and supervision. Comparisons describe these adaptations under the shared evaluation protocol.

## Additional comparators

- ART and AnoFusion train on windows whose five observed input minutes all have normal adjudicated labels. The first four observations predict the fifth. The residual at that observed minute provides a risk score for the next minute. Training uses Adam at 0.001 with gradient norm clipping at 5, batch sizes 32 and 16, respectively. The earliest minimum training reconstruction loss selects the checkpoint. ART weights losses by batch size and AnoFusion averages batch losses. The lowest validation F1-maximizing threshold among unique residual scores is used because the scores are unbounded.
- ART uses the final panel graph, aggregates residuals from the three most affected services and ranks services by cosine similarity to the aggregate. AnoFusion estimates six channel relation types using discretized mutual information over unique training inputs and reports the largest service reconstruction loss.
- TraceRCA and MicroRank use only spans completed in the 300 seconds preceding each decision. Per-service and operation latency references use observed healthy training minutes, with at least two spans and a 0.1 ms standard deviation floor. Deviations above three standard deviations in absolute value and status codes starting with 5 mark abnormal spans. TraceRCA scores singleton patterns with minimum support 0.1 and checks the recovered pre-sort scores against the upstream order. MicroRank takes each service's maximum operation score. Unavailable rankings contribute zero to Hit@K and reciprocal rank. The test labels select evaluation windows only.

## What the controls identify

- Self-only measures the combined effect of all cross-service messages. The per-service TCN and joint GCN-GRU change multiple components.
- The shuffle control groups active pairs by their entire five-bit visibility pattern inside each window. For each group with two or more members it draws a random order and rotates complete numeric histories by one position. The random seed is 20261213 plus the fold number. This preserves service inputs, the graph, visibility and the multiset of histories. The fixed permutation applies throughout training, validation and testing. Overlapping windows can lose continuity. The contrast tests the pairing of records with endpoints, without isolating the benefit of history length.
- M9 retains the latest call values, and M10 removes all numeric values. Both preserve all masks. M2 disables the role vectors while keeping the nonlinear attention scorer. Interpret each contrast separately.
- Reference summaries average the five folds equally and then average seeds 42 and 123. Each deterministic trace method runs once per fold. Check the seed column in the summary when comparing runs.
