"""Risk-only comparators and a training-only root prior."""

import numpy as np


def fit(name, data, meta, train, seed):
    """Fit a comparator and return a function for the requested rows only."""
    x = data["X"].numpy()
    y = data["y"].numpy()
    if name == "entry":
        j = meta["feature_columns"].index("entry_degradation_score_rolling")

        def entry(ix):
            raw = (
                x[ix, -1, :, j] * meta["scaler"]["panel_scale"][j]
                + meta["scaler"]["panel_mean"][j]
            )
            v = np.maximum(raw.max(1), 0)
            return {"p": v / (1 + v)}

        return entry
    if name == "prior":
        roots = data["roots"][train].numpy()
        counts = np.bincount(roots[(y[train] > 0) & (roots >= 0)], minlength=x.shape[2])
        return lambda ix: {"q": np.broadcast_to(counts, (len(ix), len(counts)))}
    if name != "gbdt":
        raise ValueError(name)
    from sklearn.ensemble import HistGradientBoostingClassifier

    features = x.reshape(len(x), -1)
    model = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=31,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=seed,
    )
    model.fit(features[train], y[train])
    return lambda ix: {"p": model.predict_proba(features[ix])[:, 1]}
