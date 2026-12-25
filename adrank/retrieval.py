"""Two-tower retrieval: candidate generation before GBDT ranking.

User tower inputs are the 16-category content-view share vector plus user
CTR and log-impression aggregates. Ad tower inputs are category one-hot, a
learned advertiser embedding, log bid, and ad CTR and log-impression
aggregates. Both towers are small MLPs ending in L2-normalized embeddings, so
inner product is cosine similarity.

Training uses clicked impressions as positives and the other ads in the same
batch as negatives (in-batch negatives), with a logQ correction: each logit
is reduced by log q(ad), where q is the ad's share of training-period
impressions. That approximates the logging policy's exposure probability, so
frequently shown ads are not treated as better merely for being shown. It is
an approximation, since the true logging propensity also depends on the
other candidates in each request.

Search is exact brute force over all ad embeddings, labelled exact. With
2,000 ads in the simulated inventory exact search is already fast, so an
approximate index (IVF, HNSW) would add recall loss to measure a tradeoff
that does not bind at this size. Exact search is the reference any future
ANN index must be graded against.

Cold entities fall back to priors: uniform view shares, global CTR, zero
log-impressions, matching the feature pipeline's smoothing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

N_CATEGORIES = 16
EMBED_DIM = 32
HIDDEN_DIM = 64
ADVERTISER_DIM = 8
USER_INPUT_DIM = N_CATEGORIES + 2
AD_INPUT_DIM = N_CATEGORIES + ADVERTISER_DIM + 3


def user_features(view_shares: np.ndarray, user_ctr: np.ndarray, user_log_imps: np.ndarray) -> np.ndarray:
    """Assemble user tower inputs. Rows with no views get uniform shares."""
    shares = np.asarray(view_shares, dtype=np.float64).copy()
    empty = shares.sum(axis=1) <= 0
    shares[empty] = 1.0 / N_CATEGORIES
    ctr = np.asarray(user_ctr, dtype=np.float64).reshape(-1, 1)
    log_imps = np.asarray(user_log_imps, dtype=np.float64).reshape(-1, 1) / 10.0
    return np.hstack([shares, ctr * 10.0, log_imps])


def ad_features(
    category: np.ndarray,
    log_bid: np.ndarray,
    ad_ctr: np.ndarray,
    ad_log_imps: np.ndarray,
) -> np.ndarray:
    """Assemble ad tower inputs minus the advertiser embedding (added inside)."""
    category = np.asarray(category).astype(int)
    one_hot = np.zeros((len(category), N_CATEGORIES))
    one_hot[np.arange(len(category)), category] = 1.0
    rest = np.column_stack(
        [
            np.asarray(log_bid, dtype=np.float64),
            np.asarray(ad_ctr, dtype=np.float64) * 10.0,
            np.asarray(ad_log_imps, dtype=np.float64) / 10.0,
        ]
    )
    return np.hstack([one_hot, rest])


@dataclass
class _Tower:
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray

    @classmethod
    def init(cls, input_dim: int, rng: np.random.Generator) -> "_Tower":
        return cls(
            rng.normal(0, np.sqrt(2.0 / input_dim), (input_dim, HIDDEN_DIM)),
            np.zeros(HIDDEN_DIM),
            rng.normal(0, np.sqrt(2.0 / HIDDEN_DIM), (HIDDEN_DIM, EMBED_DIM)),
            np.zeros(EMBED_DIM),
        )

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, tuple]:
        hidden = np.tanh(x @ self.w1 + self.b1)
        raw = hidden @ self.w2 + self.b2
        norm = np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
        return raw / norm, (x, hidden, raw, norm)

    def backward(self, grad_out: np.ndarray, cache: tuple) -> tuple[np.ndarray, dict]:
        x, hidden, raw, norm = cache
        emb = raw / norm
        grad_raw = (grad_out - emb * np.sum(grad_out * emb, axis=1, keepdims=True)) / norm
        grads = {
            "w2": hidden.T @ grad_raw,
            "b2": grad_raw.sum(axis=0),
        }
        grad_hidden = (grad_raw @ self.w2.T) * (1.0 - hidden**2)
        grads["w1"] = x.T @ grad_hidden
        grads["b1"] = grad_hidden.sum(axis=0)
        return grad_hidden @ self.w1.T, grads

    def params(self) -> dict:
        return {"w1": self.w1, "b1": self.b1, "w2": self.w2, "b2": self.b2}


@dataclass
class TwoTowerModel:
    n_advertisers: int
    user_tower: _Tower
    ad_tower: _Tower
    advertiser_embedding: np.ndarray
    temperature: float = 0.07
    history: list = field(default_factory=list)

    @classmethod
    def init(cls, n_advertisers: int, seed: int = 7) -> "TwoTowerModel":
        rng = np.random.default_rng(seed)
        return cls(
            n_advertisers=n_advertisers,
            user_tower=_Tower.init(USER_INPUT_DIM, rng),
            ad_tower=_Tower.init(AD_INPUT_DIM, rng),
            advertiser_embedding=rng.normal(0, 0.1, (n_advertisers, ADVERTISER_DIM)),
        )

    def embed_users(self, features: np.ndarray) -> np.ndarray:
        return self.user_tower.forward(np.asarray(features, dtype=np.float64))[0]

    def embed_ads(self, features: np.ndarray, advertiser_id: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=np.float64)
        adv = self.advertiser_embedding[np.asarray(advertiser_id).astype(int)]
        x = np.hstack([features[:, :N_CATEGORIES], adv, features[:, N_CATEGORIES:]])
        return self.ad_tower.forward(x)[0]

    def fit(
        self,
        user_feats: np.ndarray,
        ad_feats: np.ndarray,
        advertiser_id: np.ndarray,
        positive_users: np.ndarray,
        positive_ads: np.ndarray,
        log_q: np.ndarray,
        epochs: int = 30,
        batch_size: int = 512,
        lr: float = 3e-3,
        seed: int = 7,
    ) -> list[float]:
        """Train on clicked (user, ad) pairs with in-batch negatives and logQ.

        user_feats and ad_feats are the full feature tables (one row per user
        and ad); positive_users and positive_ads index into them. log_q is
        log exposure share per ad over the training period.
        """
        rng = np.random.default_rng(seed)
        params: dict[str, np.ndarray] = {}
        for name, arr in self.user_tower.params().items():
            params[f"user.{name}"] = arr
        for name, arr in self.ad_tower.params().items():
            params[f"ad.{name}"] = arr
        params["advertiser_embedding"] = self.advertiser_embedding
        m = {k: np.zeros_like(v) for k, v in params.items()}
        v = {k: np.zeros_like(v) for k, v in params.items()}
        step = 0
        n = len(positive_users)
        for _ in range(epochs):
            order = rng.permutation(n)
            epoch_loss, batches = 0.0, 0
            for start in range(0, n, batch_size):
                idx = order[start : start + batch_size]
                if len(idx) < 8:
                    continue
                users, ads = positive_users[idx], positive_ads[idx]
                u_emb, u_cache = self.user_tower.forward(user_feats[users])
                adv_ids = advertiser_id[ads]
                ad_x = np.hstack(
                    [ad_feats[ads, :N_CATEGORIES], self.advertiser_embedding[adv_ids], ad_feats[ads, N_CATEGORIES:]]
                )
                a_emb, a_cache = self.ad_tower.forward(ad_x)
                logits = (u_emb @ a_emb.T) / self.temperature - log_q[ads][None, :]
                logits -= logits.max(axis=1, keepdims=True)
                exp = np.exp(logits)
                probs = exp / exp.sum(axis=1, keepdims=True)
                epoch_loss += float(-np.log(np.maximum(np.diag(probs), 1e-12)).mean())
                batches += 1
                grad_logits = probs
                grad_logits[np.arange(len(idx)), np.arange(len(idx))] -= 1.0
                grad_logits /= len(idx) * self.temperature
                grad_u = grad_logits @ a_emb
                grad_a = grad_logits.T @ u_emb
                _, u_grads = self.user_tower.backward(grad_u, u_cache)
                grad_ad_x, a_grads = self.ad_tower.backward(grad_a, a_cache)
                grads = {f"user.{k}": g for k, g in u_grads.items()}
                grads.update({f"ad.{k}": g for k, g in a_grads.items()})
                adv_grad = np.zeros_like(self.advertiser_embedding)
                np.add.at(adv_grad, adv_ids, grad_ad_x[:, N_CATEGORIES : N_CATEGORIES + ADVERTISER_DIM])
                grads["advertiser_embedding"] = adv_grad
                step += 1
                for k, param in params.items():
                    g = grads[k] + 1e-5 * param
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v[k] = 0.999 * v[k] + 0.001 * g**2
                    m_hat = m[k] / (1 - 0.9**step)
                    v_hat = v[k] / (1 - 0.999**step)
                    param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            self.history.append(epoch_loss / max(batches, 1))
        return self.history


class ExactIndex:
    """Exact brute-force inner-product search over ad embeddings.

    This is not an approximate index. Every query scores every ad, so
    recall against itself is 1.0 by construction; the measured recall in
    the bench is against the true click model oracle, not against search.
    """

    def __init__(self, ad_embeddings: np.ndarray):
        self.ad_embeddings = np.asarray(ad_embeddings, dtype=np.float64)
        self.n_ads, self.dim = self.ad_embeddings.shape

    @property
    def size_bytes(self) -> int:
        return int(self.ad_embeddings.nbytes)

    def search(self, user_embeddings: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (ad ids, scores) of the exact top-k per user, best first."""
        scores = np.asarray(user_embeddings, dtype=np.float64) @ self.ad_embeddings.T
        k = min(k, self.n_ads)
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        top_scores = np.take_along_axis(scores, top, axis=1)
        order = np.argsort(-top_scores, axis=1, kind="stable")
        return np.take_along_axis(top, order, axis=1), np.take_along_axis(top_scores, order, axis=1)


def recall_at_k(retrieved: np.ndarray, oracle_top: np.ndarray) -> float:
    """Mean share of the oracle top-k present in retrieved top-k, same k."""
    k = oracle_top.shape[1]
    hits = [len(set(r.tolist()) & set(o.tolist())) for r, o in zip(retrieved[:, :k], oracle_top)]
    return float(np.mean(hits) / k)
