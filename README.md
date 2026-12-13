# Microservice Failure Prediction

Given five complete minutes of service telemetry and calls, **M3** estimates the risk of user-visible latency degradation in the next minute and ranks candidate root-cause services. The task includes ongoing degradation. It does not measure a guaranteed warning time before the first failure.

M3 encodes service histories and directed caller–callee histories separately. Current calls determine which services exchange messages. Call history and the role of the source service affect message content and attention. Two prediction heads share the updated service states.

## What is being tested?

A caller may invoke two downstream services. Swapping the two latency records can preserve the caller's aggregate telemetry and the active graph while changing which service looks suspicious. This project tests whether keeping each record attached to its own endpoints helps rank the service associated with next-minute degradation.

- [Protocol, adaptations and interpretation](PROTOCOL.md)
- [Reconstruction and trace specialist setup](specialists/README.md)
- [Test diagnostics by event phase](#event-phase-diagnostics)

## Quick start

The CPU tests use synthetic tensors and need no dataset or upstream model checkout. Run commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### Prepare the data

Obtain the original **RE2-OB** and **RE2-TT** archives from [RCAEval](https://github.com/phamquiluan/RCAEval). Provide the ZIP files with their original directory structure. The code reads local files only. It builds outcome labels, minute-level observations, service-pair histories and five deployment folds. Regeneration from raw traces can take a while.

```bash
python prepare.py ob data/RE2-OB.zip
python prepare.py tt data/RE2-TT.zip
```

The default output is `data/folds/`. Keep the generated `ob_outcomes.csv` and `tt_outcomes.csv` beside the folds for the specialist methods and event diagnostics. Regenerate older folds in a fresh directory if those files are absent. The expected numbers of held-out windows across five folds are 1,044 for OB and 990 for TT. See [the protocol](PROTOCOL.md) for label rules and array shapes.

### Train and score

```bash
# One epoch on OB, validation only
python run.py m3 --dataset ob --fold 0 --seed 42 --smoke --output runs/smoke

# Full training and validation
python run.py m3 --dataset tt --fold 0 --seed 42 --output runs/dev/tt-0-42

# Evaluate the selected checkpoint on test using the validation threshold
python run.py instantops --dataset ob --fold 0 --seed 42 --test --output runs/final/instantops-ob-0-42
```

Each run requires a fresh output directory. Neural runs write `best.pt`, validation scores and `metrics.json`. The optional `--test` flag adds test scores. Use `--data` to point to an alternate fold directory. Test and smoke modes are mutually exclusive.

## Comparators

The prediction table compares M3 with HistGBDT, AnoFusion, ART, Eadro, InstantOps and LTFP. The ranking table replaces the two risk-only methods with TraceRCA and MicroRank. Joint alert and ranking scores require both outputs. Architecture controls and perturbations are evaluated separately.

### Main methods

| CLI name | Method | Outputs |
| --- | --- | --- |
| `m3` | Role-aware service-pair model | Risk, ranking |
| `instantops` | InstantOps adaptation with fixed-graph service masking | Risk, attribution |
| `eadro` | Eadro encoder and heads adapted to the next-minute task | Risk, ranking |
| `ltfp` | LTFP with a train-only hybrid graph and one horizon | Risk, ranking |
| `gbdt` | Histogram gradient boosting on flattened telemetry | Risk |
| `art` | Autoregressive reconstruction, graph encoder and residual attribution | Risk, ranking |
| `anofusion` | Multimodal reconstruction with training-only channel relations | Risk |
| `tracerca` | Singleton association scores from historical invocations | Ranking |
| `microrank` | Trace PageRank and operation-level Ochiai scores | Ranking |

Use the [specialist runner](specialists/README.md) for TraceRCA and MicroRank. All other names are arguments to `run.py`.

### Controls and ablations

| CLI name | Method | Outputs |
| --- | --- | --- |
| `service_tcn` | Per-service temporal convolution | Risk, ranking |
| `gcn_gru` | Supervised graph convolution and GRU | Risk, ranking |
| `entry` | Current rolling entry score | Risk |
| `prior` | Root frequency in labeled training positives | Ranking |
| `self_only` | M3 with self messages only | Risk, ranking |
| `m2` | M3 with source-role vectors frozen at zero | Risk, ranking |
| `shuffle` | M3 retrained after mask-matched reassignment of pair histories | Risk, ranking |
| `m9` | M3 with only the latest call values and all five visibility masks | Risk, ranking |
| `m10` | M3 with visibility masks and no call values | Risk, ranking |

### External model code

The Eadro and LTFP adapters require separate checkouts. Review their upstream terms before use. The loader verifies the model file against [the pinned hashes](baselines/sources.json) before loading. Supply another parent directory using `--external` if necessary. Neither checkout is required for M3.

```bash
git clone https://github.com/mlk12333/LTFP.git external/ltfp
git -C external/ltfp checkout --detach be900faf4830dd4c5429d03eb8e7b279b75f11b7
python run.py ltfp --dataset ob --smoke --output runs/ltfp-smoke

git clone https://github.com/BEbillionaireUSD/Eadro.git external/eadro
git -C external/eadro checkout --detach 82ff9c9a7a58a9cd2b713aa78754a73c543a15db
python3.11 -m venv .venv-eadro
.venv-eadro/bin/python -m pip install -r requirements-eadro.txt
.venv-eadro/bin/python run.py eadro --dataset ob --smoke --output runs/eadro-smoke
```

### Five-fold evaluation

Run the full comparison only after fixing the protocol. The following example evaluates M3. Replace the model name and use the corresponding interpreter for each comparator. The deterministic entry and prior rules need only one pass per fold.

```bash
for ds in ob tt; do
  for fold in 0 1 2 3 4; do
    for seed in 42 123; do
      python run.py m3 --dataset "$ds" --fold "$fold" --seed "$seed" --test \
        --output "runs/matrix/m3-${ds}-${fold}-${seed}"
    done
  done
done
python summarize.py runs/matrix --split test
```

The summary is CSV on standard output, with proportions in [0, 1]. It requires all five folds for each included seed and skips smoke runs. This source repository excludes data, checkpoints, prediction files and manuscript drafts.

### Event phase diagnostics

After scoring complete runs, use the frozen thresholds to separate the first labeled minute of each event from subsequent affected minutes.

```bash
python diagnose.py runs/matrix > runs/phases.csv
```

The output covers joint models only. Each fold, seed and phase reports recall, Hit@1 and the four combinations of correct or incorrect top rank with an alert or a miss. For example, `miss_correct` is the fraction of eligible positives ranked first without an alert. Count each labeled window once across seeds when reporting sample sizes. First-minute recall measures whether the model alerted for the first affected minute. An injected fault may already have influenced the observation history.
