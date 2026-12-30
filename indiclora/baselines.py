"""Baselines that need no language model, plus the nearest-neighbour search used for few-shot prompts."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from . import EMBED_MODEL, EMBED_REVISION, ROOT
from .data import data_hash, normalise


def majority(train, rows):
    from collections import Counter
    top = Counter(r["intent"] for r in train).most_common(1)[0][0]
    return [top] * len(rows)


def tfidf(train, rows, C):
    """Character n-grams inside words. The usual word tokeniser breaks Hindi and Telugu words at vowel signs."""
    model = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), sublinear_tf=True, min_df=1),
                          LogisticRegression(C=C, max_iter=2000))
    model.fit([normalise(r["text"]) for r in train], [r["intent"] for r in train])
    return list(model.predict([normalise(r["text"]) for r in rows]))


def embed(rows):
    """multilingual-e5-small sentence vectors, cached on disk."""
    cache = ROOT / "runs" / "embeddings" / f"{data_hash(rows)}.npz"
    keys = [f"{r['lang']}-{r['id']}" for r in rows]
    if cache.exists():
        z = np.load(cache)
        at = {k: i for i, k in enumerate(z["keys"].tolist())}
        return z["x"][[at[k] for k in keys]]
    import torch
    from transformers import AutoModel, AutoTokenizer

    from .model import pick_device
    device = pick_device()
    tok = AutoTokenizer.from_pretrained(EMBED_MODEL, revision=EMBED_REVISION)
    net = AutoModel.from_pretrained(EMBED_MODEL, revision=EMBED_REVISION).to(device).eval()
    vecs = []
    with torch.inference_mode():
        for s in range(0, len(rows), 128):
            enc = tok(["query: " + r["text"] for r in rows[s:s + 128]], return_tensors="pt", padding=True,
                      truncation=True, max_length=128, pad_to_multiple_of=16).to(device)
            h = net(**enc).last_hidden_state
            m = enc.attention_mask[..., None]
            v = (h * m).sum(1) / m.sum(1)
            vecs.append(torch.nn.functional.normalize(v, dim=1).float().cpu().numpy())
    x = np.concatenate(vecs)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, x=x, keys=np.array(keys))
    return x


def e5_logreg(train, rows, C, xtrain=None, xrows=None):
    xtrain = embed(train) if xtrain is None else xtrain
    xrows = embed(rows) if xrows is None else xrows
    model = LogisticRegression(C=C, max_iter=2000).fit(xtrain, [r["intent"] for r in train])
    return list(model.predict(xrows))


def nearest(xtrain, xrows, k):
    """Indices of the k most similar training rows, least similar first (the best example sits closest to the question)."""
    sim = xrows @ xtrain.T
    return np.argsort(-sim, axis=1)[:, :k][:, ::-1]
