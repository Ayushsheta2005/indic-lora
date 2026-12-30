"""Macro-F1, accuracy and bootstrap intervals.

The method follows the evaluation code in Tributary (macro over the labels present in the gold data,
percentile bootstrap, paired bootstrap on the same items), with one change: MASSIVE's Hindi and Telugu
test rows are translations of each other. They are not independent, so we resample *sentence ids* and
take both translations together. Resampling rows instead would give intervals that are too narrow.
"""
import numpy as np

ITERS = 10_000


def _onehot(col, n_labels):
    m = np.zeros((len(col), n_labels))
    m[np.arange(len(col)), col] = 1
    return m


def _f1_from_counts(tp, gold, pred):
    """Macro-F1 over the last axis. F1 = 2TP / (gold + predicted). Labels absent from gold are left out."""
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(gold + pred > 0, 2 * tp / (gold + pred), 0.0)
    present = gold > 0
    return (f1 * present).sum(-1) / present.sum(-1)


def scores(gold, pred, labels):
    """Point scores. `gold` and `pred` are lists of label strings."""
    ix = {l: i for i, l in enumerate(labels)}
    g, p = np.array([ix[x] for x in gold]), np.array([ix[x] for x in pred])
    n = len(labels)
    tp = np.bincount(g[g == p], minlength=n).astype(float)
    gc, pc = np.bincount(g, minlength=n).astype(float), np.bincount(p, minlength=n).astype(float)
    per = {}
    for l, i in ix.items():
        if gc[i] or pc[i]:
            per[l] = {"support": int(gc[i]),
                      "precision": tp[i] / pc[i] if pc[i] else 0.0,
                      "recall": tp[i] / gc[i] if gc[i] else 0.0,
                      "f1": 2 * tp[i] / (gc[i] + pc[i])}
    return {"macro_f1": float(_f1_from_counts(tp, gc, pc)), "accuracy": float((g == p).mean()),
            "n": len(g), "per_class": per}


class Bootstrap:
    """Resamples the same clusters for every system, so differences are paired."""

    def __init__(self, ids, gold, labels, iters=ITERS, seed=0):
        self.ix = {l: i for i, l in enumerate(labels)}
        uniq, self.cluster = np.unique(np.asarray(ids), return_inverse=True)
        self.n_clusters = len(uniq)
        self.gold = np.array([self.ix[x] for x in gold])
        rng = np.random.default_rng(seed)
        # how many times each cluster is drawn, in each resample
        self.w = rng.multinomial(self.n_clusters, np.full(self.n_clusters, 1 / self.n_clusters),
                                 size=iters).astype(float)
        self.gold_counts = self.w @ self._by_cluster(_onehot(self.gold, len(labels)))

    def _by_cluster(self, m):
        out = np.zeros((self.n_clusters, m.shape[1]))
        np.add.at(out, self.cluster, m)
        return out

    def samples(self, preds, metric="macro_f1"):
        """The metric in every resample. `preds` is one prediction list, or one list per seed (averaged)."""
        runs = [preds] if isinstance(preds[0], str) else preds
        total = 0
        for run in runs:
            p = np.array([self.ix[x] for x in run])
            hit = _onehot(p, len(self.ix)) * (p == self.gold)[:, None]
            tp = self.w @ self._by_cluster(hit)
            if metric == "accuracy":
                total = total + tp.sum(1) / self.gold_counts.sum(1)
            else:
                pc = self.w @ self._by_cluster(_onehot(p, len(self.ix)))
                total = total + _f1_from_counts(tp, self.gold_counts, pc)
        return total / len(runs)

    def point(self, preds, metric="macro_f1"):
        runs = [preds] if isinstance(preds[0], str) else preds
        names = list(self.ix)
        gold = [names[i] for i in self.gold]
        return float(np.mean([scores(gold, r, names)[metric] for r in runs]))

    def ci(self, preds, metric="macro_f1"):
        s = self.samples(preds, metric)
        return {"point": self.point(preds, metric), "lo": float(np.percentile(s, 2.5)),
                "hi": float(np.percentile(s, 97.5))}

    def diff(self, new, old, metric="macro_f1"):
        """new minus old, on the same resamples."""
        s = self.samples(new, metric) - self.samples(old, metric)
        return {"point": self.point(new, metric) - self.point(old, metric),
                "lo": float(np.percentile(s, 2.5)), "hi": float(np.percentile(s, 97.5))}
