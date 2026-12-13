# Optional specialist methods

Run these commands from the repository root. Use CPU Python 3.11. Obtain the upstream projects separately under their own terms. The loader checks the selected files against [the source manifest](sources.json) before loading them. No raw archives, third-party repositories or trained weights are included.

```bash
python3.11 -m venv .venv-specialists
source .venv-specialists/bin/activate
python -m pip install -r requirements-specialists.txt
export CUDA_VISIBLE_DEVICES="" DGLBACKEND=pytorch
mkdir -p external
git clone https://github.com/bbyldebb/ART.git external/art
git -C external/art checkout --detach 5e177025e1b2c8908bfb906412601c047857ed98
git clone https://github.com/AIOps-Lab-NKU/AnoFusion.git external/anofusion
git -C external/anofusion checkout --detach ae3c4ea98509008844a3eecf7c0bd1529faaba67
git clone https://github.com/NetManAIOps/TraceRCA.git external/tracerca
git -C external/tracerca checkout --detach b9087c72d201fbb17d724114cd389de4854815ad
git clone https://github.com/IntelligentDDS/MicroRank.git external/microrank
git -C external/microrank checkout --detach efd85e8e6f0fad30f6f8aaf0555e3324d8f5f982
python -m unittest discover -s tests -v
```

Prepare the folds using [the main instructions](../README.md). Each system requires its generated outcomes CSV in the fold directory. Each command creates a new output directory. Omit `--test` for validation only.

```bash
python run.py art --dataset ob --fold 0 --seed 42 --test --output runs/matrix/art-ob-0-42
python run.py anofusion --dataset ob --fold 0 --seed 42 --test --output runs/matrix/anofusion-ob-0-42
python -m specialists.trace_eval data/RE2-OB.zip --dataset ob --fold 0 --test --output runs/matrix/trace-ob-0
```

Run both systems with folds 0 through 4. Repeat the two neural methods for seeds 42 and 123. The trace runner evaluates both ranking methods in one pass per fold. Switch the archive to RE2-TT.zip for TT. The summary command in the main README recognizes all four outputs. The trace files contain only eligible positive indices and a per-window availability flag.

The code uses task-specific adaptations. ART adjusts the batch axis, registers convolution modules and reshapes noncontiguous tensors. AnoFusion adjusts the feature count, batch graph handling, attention masks and initialization of relation weights. Trace methods use the upstream algorithm definitions without their database clients or CLI entry points. See [the evaluation protocol](../PROTOCOL.md) for supervision, thresholds and handling of ties.
