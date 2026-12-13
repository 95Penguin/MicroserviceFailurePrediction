"""Author RCA algorithms over the same strictly historical RE2 windows."""

from __future__ import annotations

import math
from collections import defaultdict
from copy import deepcopy
from functools import lru_cache, reduce

import numpy as np
import pandas as pd

from .author_imports import author_symbols


class TraceRCAAuthor:
    def __init__(self, services):
        from loguru import logger
        from mlxtend.frequent_patterns import fpgrowth
        from mlxtend.preprocessing import TransactionEncoder

        # The author only scores singleton patterns in its default non-PRFL path.
        # Limit mining to singletons without changing those singleton supports.
        def singleton_patterns(*args, **kwargs):
            return fpgrowth(*args, **kwargs, max_len=1)

        self.api = author_symbols(
            "tracerca",
            "run_localization_association_rule_mining_20210516.py",
            ["ItemsetHandler", "TraceRCA"],
            {
                "np": np,
                "pd": pd,
                "defaultdict": defaultdict,
                "lru_cache": lru_cache,
                "reduce": reduce,
                "FrozenSet": frozenset,
                "List": list,
                "logger": logger,
                "fpgrowth": singleton_patterns,
                "TransactionEncoder": TransactionEncoder,
            },
        )
        self.services = services

    def __call__(self, invocations):
        if invocations.empty or not invocations.predict.any():
            return None
        ranks = self.api.TraceRCA()(
            invocations.copy(),
            min_support_rate=0.1,
            quiet=True,
            k=len(self.services),
            enable_PRFL=False,
        )
        if not ranks:
            return None
        # Recover scores lost when the original API converts ties to a sorted list.
        return singleton_scores(invocations, self.services, ranks)


class MicroRankAuthor:
    def __init__(self, services):
        self.services = services
        self.graph = author_symbols(
            "microrank",
            "preprocess_data.py",
            ["get_pagerank_graph"],
            {"deepcopy": deepcopy},
        )
        self.walk = author_symbols(
            "microrank",
            "pagerank.py",
            ["trace_pagerank", "normalization", "firstPr", "pageRank"],
            {"np": np},
        )
        self.spectrum = author_symbols(
            "microrank",
            "online_rca.py",
            ["calculate_spectrum_without_delay_list"],
            {"np": np, "math": math},
        )

    def __call__(self, spans, invocations):
        if invocations.empty:
            return None
        predicted = invocations.groupby("trace_id").predict.max()
        abnormal = list(predicted[predicted].index)
        normal = list(predicted[~predicted].index)
        if not abnormal or not normal:
            return None
        known = {(s["trace"], s["span"]) for s in spans}
        records = [
            {
                "_source": {
                    "traceID": s["trace"],
                    "spanID": s["span"],
                    "operationName": s["operation"],
                    "references": [{"spanID": s["parent"]}]
                    if (s["trace"], s["parent"]) in known
                    else [],
                    "process": {"tags": [{"key": "name", "value": s["service"]}]},
                    "tags": [],
                }
            }
            for s in sorted(spans, key=lambda s: (s["trace"], s["start"]))
        ]

        class IndexedTraceList(list):
            def __init__(self, values):
                super().__init__(values)
                self.members = set(values)

            def __contains__(self, item):
                return item in self.members

        # Keep the author's list order and indexed access, speed up membership
        # tests only. This changes no request graph or PageRank calculation.
        a = self.graph.get_pagerank_graph(IndexedTraceList(abnormal), records)
        n = self.graph.get_pagerank_graph(IndexedTraceList(normal), records)
        ar, ac = self.walk.trace_pagerank(*a, anomaly=True)
        nr, nc = self.walk.trace_pagerank(*n, anomaly=False)
        ranks, values = self.spectrum.calculate_spectrum_without_delay_list(
            ar, nr, len(abnormal), len(normal), len(ar) + len(nr), nc, ac, "ochiai"
        )
        scores = np.zeros(len(self.services))
        operation_services = {
            s["service"] + "_" + s["operation"]: s["service"] for s in spans
        }
        for name, value in zip(ranks, values):
            service = operation_services.get(name)
            if service in self.services and math.isfinite(float(value)):
                idx = self.services.index(service)
                scores[idx] = max(scores[idx], float(value))
        return scores if np.any(scores) else None


def singleton_scores(invocations, services, ranks):
    """Reconstruct pre-sort singleton scores so arbitrary ties cannot earn a hit."""
    seen, src, dst = defaultdict(set), defaultdict(set), defaultdict(set)
    abnormal = set()
    for tr, parent, svc, flag in zip(
        invocations.trace_id,
        invocations.source,
        invocations.target,
        invocations.predict,
    ):
        seen[svc].add(tr)
        seen[parent].add(tr)
        if flag:
            abnormal.add(tr)
            src[parent].add(tr)
            dst[svc].add(tr)
    if not abnormal:
        return None
    jaccard = {}
    for svc, present in seen.items():
        shared = len(present & abnormal)
        support = shared / len(abnormal)
        if support >= 0.1:
            confidence = shared / len(present)
            jaccard[svc] = 1 / (1 / max(support, 1e-4) + 1 / max(confidence, 1e-4) - 1)
    if not jaccard:
        return None
    boundary = sorted(set(jaccard.values()), reverse=True)[: len(services)][-1]
    scores = {svc: -1.0 for svc in seen}
    for svc, j in jaccard.items():
        if j >= boundary:
            scores[svc] = abs(len(dst[svc]) - len(src[svc])) * j
    if not any(svc in seen for svc in services):
        return None

    ordered = np.array([scores[name] for name in ranks if name in services])
    if np.any(np.diff(ordered) > 0):
        raise RuntimeError(
            "Recovered singleton scores disagree with the upstream ordering"
        )
    return np.array([scores.get(name, -2.0) for name in services])
