"""Track A (Sessions 7-10): Offline Word Embeddings Reproductions & Session 10 Forensic Lab Audit."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import heapq
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import gensim.downloader as api
from gensim.models import KeyedVectors, Word2Vec
from nltk.corpus import brown, movie_reviews
import numpy as np

_GLOVE50_CACHE: Dict[Path, KeyedVectors] = {}


def load_glove50_offline(cache_dir: Optional[Path] = None) -> KeyedVectors:
    """Load pre-cached glove-wiki-gigaword-50.gz strictly offline (0 remote calls, 0 api.load)."""
    base_dir = Path(cache_dir) if cache_dir is not None else Path(api.BASE_DIR)
    glove_path = base_dir / "glove-wiki-gigaword-50" / "glove-wiki-gigaword-50.gz"
    if not glove_path.exists():
        raise FileNotFoundError(
            f"Cached GloVe-50 not found at {glove_path}. "
            "Pre-download offline cache once before running offline benchmarks."
        )
    resolved = glove_path.resolve()
    cached = _GLOVE50_CACHE.get(resolved)
    if cached is not None:
        return cached
    kv = KeyedVectors.load_word2vec_format(str(glove_path), binary=False)
    if cache_dir is None:
        _GLOVE50_CACHE[resolved] = kv
    return kv


def cosine_sim_np(u: np.ndarray, v: np.ndarray) -> float:
    """Compute cosine similarity in pure NumPy with zero-norm guard."""
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu <= 1e-12 or nv <= 1e-12:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))


@dataclass
class S7GeometryResult:
    """Session 7 Q1-Q6 one-hot vs. dense sparsity and similarity/magnitude metrics."""

    onehot_sparsity_pct: float
    onehot_king_queen_cos: float
    dense_sparsity_pct: float
    dense_king_queen_cos: float
    dense_ranked_pairs: List[Tuple[str, float]]
    cat_dog_dot: float
    cat_dog_cos: float
    cat_dog_euclid: float
    a_vs_2a_cos: float
    a_vs_2a_euclid: float
    a_vs_2a_dot: float
    a_vs_neg_a_cos: float
    a_vs_neg_a_euclid: float
    a_vs_neg_a_dot: float


@dataclass
class S7GloveProbeResult:
    """Session 7 Q7-Q10 pre-trained GloVe-50 offline probes."""

    vocab_size: int
    vector_dim: int
    pair_cosines: List[Tuple[str, str, float, float, float]]  # (w1, w2, np_cos, kv_cos, abs_diff)
    computer_top5: List[Tuple[str, float]]
    happy_top5: List[Tuple[str, float]]
    king_man_woman_top5: List[Tuple[str, float]]


@dataclass
class S8ArchitectureResult:
    """Session 8 Q1-Q3 window pair count, memory accounting, CBOW grad check, and NS cost."""

    pairs_l7_w1: int
    pairs_l7_w2: int
    vocab_size: int
    embed_dim: int
    total_params: int
    total_bytes: int
    total_mb: float
    one_matrix_params: int
    one_matrix_bytes: int
    one_matrix_mb: float
    dim_ratio: float
    cbow_h: Tuple[float, float]
    cbow_loss_before: float
    cbow_loss_after: float
    cbow_new_p_movie: float
    grad_wout_0_3_analytic: float
    grad_wout_0_3_numeric: float
    grad_win_great_0_analytic: float
    grad_win_great_0_numeric: float
    grad_max_abs_diff: float
    ns_loss: float
    ns_full_ops: int
    ns_sampled_ops: int
    ns_cost_ratio: float


@dataclass
class S8MovieReviewsResult:
    """Session 8 Q4-Q5 NLTK movie_reviews subsampling and CBOW vs. Skip-gram comparison."""

    sentence_count: int
    total_tokens: int
    vocab_min5: int
    noise_dist_sum: float
    noise_top3: List[Tuple[str, float, float]]  # (word, empirical_prob, noise_075_prob)
    avg_keep_fraction: float
    cbow_train_s: float
    sg_train_s: float
    cbow_film_movie_np: float
    cbow_film_movie_kv: float
    sg_film_movie_np: float
    sg_film_movie_kv: float
    cbow_good_bad: float
    sg_good_bad: float
    cbow_good_top5: List[Tuple[str, float]]
    sg_good_top5: List[Tuple[str, float]]
    cbow_analogy_top3: List[Tuple[str, float]]
    sg_analogy_top3: List[Tuple[str, float]]


@dataclass
class S9TheoryResult:
    """Session 9 Q1-Q4 & Q8 complexity, Huffman coding, and PCA SVD."""

    complexity_rows: List[Tuple[int, int, int, int]]  # (V, full_O_V, hs_ceil_log2_V, ns_k_plus_1)
    huffman_codes: List[Tuple[str, int, str, int]]  # (word, count, bitstring, length)
    huffman_avg_len: float
    balanced_tree_len: float
    pca_words: List[str]
    pca_variance_explained_pct: List[float]
    pca_top2_total_pct: float
    pca_coords_2d: List[Tuple[str, str, float, float]]


@dataclass
class S9BrownResult:
    """Session 9 Q9-Q10 Brown Corpus Skip-gram Hierarchical Softmax vs. Negative Sampling."""

    sentence_count: int
    vocab_size: int
    hs_train_s: float
    ns_train_s: float
    hs_gov_top5: List[Tuple[str, float]]
    ns_gov_top5: List[Tuple[str, float]]
    hs_man_woman: float
    ns_man_woman: float
    hs_analogy_top3: List[Tuple[str, float]]
    ns_analogy_top3: List[Tuple[str, float]]


@dataclass
class S10ForensicMathResult:
    """Session 10 Q4-Q6 weighting spans, true Q5 gradient check, and Q6 SGD trajectory."""

    raw_span_orders: float
    log_span_units: float
    q5_pred: float
    q5_weight: float
    q5_loss: float
    q5_grad_wi0_analytic: float
    q5_grad_wi0_numeric: float
    q5_grad_max_abs_diff: float
    q6_loss_step0: float
    q6_loss_step1: float
    q6_loss_step6: float


@dataclass
class S10CoocAndGloveResult:
    """Session 10 Q1-Q3 & Q7-Q8 co-occurrence matrix, probability ratios, and 3-model comparison."""

    vocab_size: int
    nnz: int
    density_pct: float
    dense_mb: float
    nonzero_list_mb: float
    nonzero_pct_of_dense: float
    prob_ratios: Dict[str, Tuple[float, float, float]]  # word -> (P(k|actor), P(k|actress), ratio)
    glove_epochs: int
    glove_train_s: float
    glove_first_loss: float
    glove_final_loss: float
    glove_weighted_r2: float
    glove_unweighted_rmse: float
    glove_pred_corr: float
    cbow_train_s: float
    sg_train_s: float
    pair_comparisons: List[Tuple[str, str, float, float, float, float]]
    # (w1, w2, glove_cos, cbow_true_cos, sg_cos, buggy_leaked_cbow_cos)
    glove_analogy_top3: List[Tuple[str, float]]
    cbow_analogy_top3: List[Tuple[str, float]]
    sg_analogy_top3: List[Tuple[str, float]]


def run_s7_geometry_checks() -> S7GeometryResult:
    """Verify Session 7 Q1-Q6 sparsity, similarity metrics, and magnitude sensitivity."""
    onehot = np.eye(4, dtype=np.float64)
    onehot_zeros = int(np.sum(onehot == 0.0))
    onehot_sparsity_pct = float(onehot_zeros / onehot.size * 100.0)
    onehot_kq_cos = cosine_sim_np(onehot[0], onehot[1])

    # Exact 3D illustrative dense vectors from Session 7.pdf Q1-Q2
    dense_vecs = {
        "king": np.array([0.82, 0.36, 0.71], dtype=np.float64),
        "queen": np.array([0.80, 0.39, 0.69], dtype=np.float64),
        "man": np.array([0.71, 0.20, 0.63], dtype=np.float64),
        "woman": np.array([0.72, 0.23, 0.65], dtype=np.float64),
    }
    dense_mat = np.vstack(list(dense_vecs.values()))
    dense_sparsity_pct = float(np.sum(dense_mat == 0.0) / dense_mat.size * 100.0)
    dense_kq_cos = cosine_sim_np(dense_vecs["king"], dense_vecs["queen"])

    pair_defs = [
        ("man-woman", "man", "woman"),
        ("king-queen", "king", "queen"),
        ("king-woman", "king", "woman"),
        ("queen-man", "queen", "man"),
    ]
    ranked = sorted(
        [(label, cosine_sim_np(dense_vecs[a], dense_vecs[b])) for label, a, b in pair_defs],
        key=lambda item: item[1],
        reverse=True,
    )

    cat_a = np.array([1.0, 2.0], dtype=np.float64)
    dog_b = np.array([2.0, 3.0], dtype=np.float64)
    cat_dog_dot = float(np.dot(cat_a, dog_b))
    cat_dog_cos = cosine_sim_np(cat_a, dog_b)
    cat_dog_euclid = float(np.linalg.norm(cat_a - dog_b))

    two_a = 2.0 * cat_a
    neg_a = -1.0 * cat_a
    return S7GeometryResult(
        onehot_sparsity_pct=onehot_sparsity_pct,
        onehot_king_queen_cos=onehot_kq_cos,
        dense_sparsity_pct=dense_sparsity_pct,
        dense_king_queen_cos=dense_kq_cos,
        dense_ranked_pairs=ranked,
        cat_dog_dot=cat_dog_dot,
        cat_dog_cos=cat_dog_cos,
        cat_dog_euclid=cat_dog_euclid,
        a_vs_2a_cos=cosine_sim_np(cat_a, two_a),
        a_vs_2a_euclid=float(np.linalg.norm(cat_a - two_a)),
        a_vs_2a_dot=float(np.dot(cat_a, two_a)),
        a_vs_neg_a_cos=cosine_sim_np(cat_a, neg_a),
        a_vs_neg_a_euclid=float(np.linalg.norm(cat_a - neg_a)),
        a_vs_neg_a_dot=float(np.dot(cat_a, neg_a)),
    )


def run_s7_glove50_probes(kv: KeyedVectors) -> S7GloveProbeResult:
    """Execute Session 7 Q7-Q10 similarity, neighbor, and analogy probes on KeyedVectors."""
    pairs = [("cat", "dog"), ("cat", "car"), ("king", "queen")]
    pair_cosines: List[Tuple[str, str, float, float, float]] = []
    for w1, w2 in pairs:
        np_cos = cosine_sim_np(kv[w1], kv[w2])
        kv_cos = float(kv.similarity(w1, w2))
        pair_cosines.append((w1, w2, np_cos, kv_cos, abs(np_cos - kv_cos)))

    comp_top5 = [(w, float(s)) for w, s in kv.most_similar("computer", topn=5)]
    happy_top5 = [(w, float(s)) for w, s in kv.most_similar("happy", topn=5)]
    analogy_top5 = [
        (w, float(s))
        for w, s in kv.most_similar(positive=["king", "woman"], negative=["man"], topn=5)
    ]
    return S7GloveProbeResult(
        vocab_size=len(kv),
        vector_dim=int(kv.vector_size),
        pair_cosines=pair_cosines,
        computer_top5=comp_top5,
        happy_top5=happy_top5,
        king_man_woman_top5=analogy_top5,
    )


def count_skipgram_pairs(sentence_len: int, window_size: int) -> int:
    """Closed-form window pair count 2*w*L - w*(w+1) (Session 8 Q1)."""
    return int(2 * window_size * sentence_len - window_size * (window_size + 1))


def run_s8_architecture_and_grad_checks(eps: float = 1e-6) -> S8ArchitectureResult:
    """Verify Session 8 Q1 parameter/memory accounting, Q2 CBOW gradient check, and Q3 NS cost."""
    pairs_w1 = count_skipgram_pairs(7, 1)
    pairs_w2 = count_skipgram_pairs(7, 2)

    vocab_size = 14_547
    embed_dim = 100
    one_matrix_params = vocab_size * embed_dim
    one_matrix_bytes = one_matrix_params * 4
    one_matrix_mb = one_matrix_bytes / 1_000_000.0
    total_params = 2 * one_matrix_params
    total_bytes = total_params * 4
    total_mb = total_bytes / 1_000_000.0
    dim_ratio = vocab_size / float(embed_dim)

    # Session 8 Q2: Exact toy CBOW from Session 8.pdf:
    # vocab = ["bad", "great", "movie", "plot", "story"], context = ["great", "story"] (1, 4) -> center = "movie" (2)
    w_in = np.array(
        [
            [0.20, 0.10],  # 0: "bad"
            [0.40, 0.30],  # 1: "great"
            [0.10, 0.50],  # 2: "movie" (center)
            [0.30, 0.20],  # 3: "plot"
            [0.50, 0.40],  # 4: "story"
        ],
        dtype=np.float64,
    )
    w_out = np.array(
        [
            [0.10, 0.20, 0.30, 0.10, 0.40],
            [0.30, 0.10, 0.20, 0.50, 0.10],
        ],
        dtype=np.float64,
    )
    ctx_indices = [1, 4]
    target_idx = 2
    lr = 0.1

    def _cbow_loss(wi_mat: np.ndarray, wo_mat: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        h_vec = np.mean(wi_mat[ctx_indices], axis=0)
        logits = h_vec @ wo_mat
        shifted = logits - np.max(logits)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores)
        loss_val = float(-np.log(probs[target_idx]))
        return loss_val, h_vec, probs

    loss_before, h_vec, probs = _cbow_loss(w_in, w_out)
    y_onehot = np.zeros(5, dtype=np.float64)
    y_onehot[target_idx] = 1.0
    err = probs - y_onehot
    grad_w_out = np.outer(h_vec, err)
    grad_h = w_out @ err
    grad_w_in = np.zeros_like(w_in)
    for c_idx in ctx_indices:
        grad_w_in[c_idx] += grad_h / len(ctx_indices)

    # Numerical gradient check across ALL parameters with central difference eps=1e-6
    num_grad_w_out = np.zeros_like(w_out)
    for r in range(w_out.shape[0]):
        for c in range(w_out.shape[1]):
            wo_pos = w_out.copy()
            wo_neg = w_out.copy()
            wo_pos[r, c] += eps
            wo_neg[r, c] -= eps
            num_grad_w_out[r, c] = (_cbow_loss(w_in, wo_pos)[0] - _cbow_loss(w_in, wo_neg)[0]) / (
                2.0 * eps
            )

    num_grad_w_in = np.zeros_like(w_in)
    for r in range(w_in.shape[0]):
        for c in range(w_in.shape[1]):
            wi_pos = w_in.copy()
            wi_neg = w_in.copy()
            wi_pos[r, c] += eps
            wi_neg[r, c] -= eps
            num_grad_w_in[r, c] = (_cbow_loss(wi_pos, w_out)[0] - _cbow_loss(wi_neg, w_out)[0]) / (
                2.0 * eps
            )

    max_diff = float(
        max(
            np.max(np.abs(grad_w_out - num_grad_w_out)),
            np.max(np.abs(grad_w_in - num_grad_w_in)),
        )
    )

    w_in_updated = w_in - lr * grad_w_in
    w_out_updated = w_out - lr * grad_w_out
    loss_after, _, probs_after = _cbow_loss(w_in_updated, w_out_updated)

    # Session 8 Q3: Exact Negative Sampling vectors from Session 8.pdf
    v_c = np.array([0.50, -0.20], dtype=np.float64)
    u_pos = np.array([0.40, 0.10], dtype=np.float64)
    u_negs = np.array([[-0.30, 0.20], [0.10, 0.60]], dtype=np.float64)
    pos_dot = float(np.dot(u_pos, v_c))
    neg_dots = u_negs @ v_c
    ns_loss = float(
        -np.log(1.0 / (1.0 + np.exp(-pos_dot)))
        - np.sum(np.log(1.0 / (1.0 + np.exp(neg_dots))))
    )
    ns_full_ops = vocab_size * embed_dim  # 1,454,700
    ns_sampled_ops = (5 + 1) * embed_dim  # 600
    ns_cost_ratio = ns_full_ops / float(ns_sampled_ops)

    return S8ArchitectureResult(
        pairs_l7_w1=pairs_w1,
        pairs_l7_w2=pairs_w2,
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        total_params=total_params,
        total_bytes=total_bytes,
        total_mb=total_mb,
        one_matrix_params=one_matrix_params,
        one_matrix_bytes=one_matrix_bytes,
        one_matrix_mb=one_matrix_mb,
        dim_ratio=dim_ratio,
        cbow_h=(float(h_vec[0]), float(h_vec[1])),
        cbow_loss_before=loss_before,
        cbow_loss_after=loss_after,
        cbow_new_p_movie=float(probs_after[target_idx]),
        grad_wout_0_3_analytic=float(grad_w_out[0, 3]),
        grad_wout_0_3_numeric=float(num_grad_w_out[0, 3]),
        grad_win_great_0_analytic=float(grad_w_in[1, 0]),
        grad_win_great_0_numeric=float(num_grad_w_in[1, 0]),
        grad_max_abs_diff=max_diff,
        ns_loss=ns_loss,
        ns_full_ops=ns_full_ops,
        ns_sampled_ops=ns_sampled_ops,
        ns_cost_ratio=ns_cost_ratio,
    )


def load_movie_reviews_alpha_sentences() -> List[List[str]]:
    """Load NLTK movie_reviews lowercased alphabetic sentences of length >= 2 (66,030 sents)."""
    sentences: List[List[str]] = []
    for raw_sent in movie_reviews.sents():
        cleaned = [w.lower() for w in raw_sent if w.isalpha()]
        if len(cleaned) >= 2:
            sentences.append(cleaned)
    return sentences


def run_s8_movie_reviews_audit(
    sentences: Optional[List[List[str]]] = None,
    epochs: int = 20,
) -> S8MovieReviewsResult:
    """Execute Session 8 Q4-Q5 subsampling math and Gensim CBOW vs. Skip-gram on movie_reviews."""
    sents = sentences if sentences is not None else load_movie_reviews_alpha_sentences()
    counts = Counter(w for s in sents for w in s)
    total_tokens = int(sum(counts.values()))
    vocab_counts = {w: c for w, c in counts.items() if c >= 5}
    vocab_min5 = len(vocab_counts)

    words_ordered = sorted(vocab_counts.keys(), key=lambda k: (-vocab_counts[k], k))
    freq_arr = np.array([vocab_counts[w] for w in words_ordered], dtype=np.float64)
    emp_probs = freq_arr / float(np.sum(freq_arr))
    powered = np.power(freq_arr, 0.75)
    noise_probs = powered / float(np.sum(powered))
    noise_top3 = [
        (words_ordered[i], float(emp_probs[i]), float(noise_probs[i])) for i in range(3)
    ]

    t_thresh = 1e-3
    rel_freqs = freq_arr / float(total_tokens)
    keep_probs = np.minimum(1.0, (np.sqrt(rel_freqs / t_thresh) + 1.0) * (t_thresh / rel_freqs))
    avg_keep_fraction = float(np.sum(freq_arr * keep_probs) / np.sum(freq_arr))

    t0 = time.perf_counter()
    cbow_model = Word2Vec(
        sentences=sents,
        vector_size=100,
        window=5,
        min_count=5,
        sg=0,
        negative=5,
        epochs=epochs,
        workers=1,
        seed=1,
    )
    cbow_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    sg_model = Word2Vec(
        sentences=sents,
        vector_size=100,
        window=5,
        min_count=5,
        sg=1,
        negative=5,
        epochs=epochs,
        workers=1,
        seed=1,
    )
    sg_s = time.perf_counter() - t1

    cbow_fm_np = cosine_sim_np(cbow_model.wv["film"], cbow_model.wv["movie"])
    cbow_fm_kv = float(cbow_model.wv.similarity("film", "movie"))
    sg_fm_np = cosine_sim_np(sg_model.wv["film"], sg_model.wv["movie"])
    sg_fm_kv = float(sg_model.wv.similarity("film", "movie"))

    return S8MovieReviewsResult(
        sentence_count=len(sents),
        total_tokens=total_tokens,
        vocab_min5=vocab_min5,
        noise_dist_sum=float(np.sum(noise_probs)),
        noise_top3=noise_top3,
        avg_keep_fraction=avg_keep_fraction,
        cbow_train_s=cbow_s,
        sg_train_s=sg_s,
        cbow_film_movie_np=cbow_fm_np,
        cbow_film_movie_kv=cbow_fm_kv,
        sg_film_movie_np=sg_fm_np,
        sg_film_movie_kv=sg_fm_kv,
        cbow_good_bad=float(cbow_model.wv.similarity("good", "bad")),
        sg_good_bad=float(sg_model.wv.similarity("good", "bad")),
        cbow_good_top5=[(w, float(s)) for w, s in cbow_model.wv.most_similar("good", topn=5)],
        sg_good_top5=[(w, float(s)) for w, s in sg_model.wv.most_similar("good", topn=5)],
        cbow_analogy_top3=[
            (w, float(s))
            for w, s in cbow_model.wv.most_similar(
                positive=["actress", "man"], negative=["woman"], topn=3
            )
        ],
        sg_analogy_top3=[
            (w, float(s))
            for w, s in sg_model.wv.most_similar(
                positive=["actress", "man"], negative=["woman"], topn=3
            )
        ],
    )


def run_s9_huffman_and_pca_checks() -> S9TheoryResult:
    """Verify Session 9 Q1-Q4 complexity & Huffman coding (1.511 vs 3.000) and Q8 PCA SVD (98.6%)."""
    v_sizes = [8, 10_000, 100_000, 1_000_000]
    complexity_rows = [(v, v, int(math.ceil(math.log2(v))), 6) for v in v_sizes]

    # Exact 8 word counts from Session 9.pdf Q2 (avg path length = 1.511 vs 3.000)
    illustrative_counts: List[Tuple[str, int]] = [
        ("the", 5000),
        ("man", 400),
        ("woman", 350),
        ("dog", 150),
        ("cat", 140),
        ("king", 120),
        ("queen", 90),
        ("apple", 30),
    ]
    # Build canonical binary Huffman tree
    heap: List[Tuple[int, int, Dict[str, str]]] = [
        (cnt, idx, {word: ""}) for idx, (word, cnt) in enumerate(illustrative_counts)
    ]
    heapq.heapify(heap)
    next_uid = len(illustrative_counts)
    while len(heap) > 1:
        cnt_left, _, codes_left = heapq.heappop(heap)
        cnt_right, _, codes_right = heapq.heappop(heap)
        merged_codes: Dict[str, str] = {}
        for w, bits in codes_left.items():
            merged_codes[w] = "0" + bits
        for w, bits in codes_right.items():
            merged_codes[w] = "1" + bits
        heapq.heappush(heap, (cnt_left + cnt_right, next_uid, merged_codes))
        next_uid += 1

    final_codes = heap[0][2]
    total_freq = float(sum(c for _, c in illustrative_counts))
    huffman_rows = [
        (w, c, final_codes[w], len(final_codes[w])) for w, c in illustrative_counts
    ]
    avg_len = sum(c * len(final_codes[w]) for w, c in illustrative_counts) / total_freq
    balanced_len = math.log2(len(illustrative_counts))

    # Session 9 Q8: Exact 9 illustrative 4D words from Session 9.pdf ([80.4%, 18.2%] = 98.6%)
    pca_words_clusters = [
        ("king", "royalty"),
        ("queen", "royalty"),
        ("prince", "royalty"),
        ("dog", "pets"),
        ("cat", "pets"),
        ("puppy", "pets"),
        ("car", "vehicles"),
        ("bus", "vehicles"),
        ("truck", "vehicles"),
    ]
    x_4d = np.array(
        [
            [0.90, 0.80, 0.10, 0.00],
            [0.80, 0.90, 0.10, 0.10],
            [0.80, 0.70, 0.20, 0.10],
            [0.10, 0.00, 0.90, 0.80],
            [0.00, 0.10, 0.80, 0.90],
            [0.20, 0.10, 0.90, 0.70],
            [0.50, 0.00, 0.10, 0.00],
            [0.60, 0.10, 0.00, 0.10],
            [0.50, 0.10, 0.10, 0.10],
        ],
        dtype=np.float64,
    )
    x_centered = x_4d - np.mean(x_4d, axis=0, keepdims=True)
    _, s_vals, vt = np.linalg.svd(x_centered, full_matrices=False)
    var_explained = (s_vals ** 2) / float(np.sum(s_vals ** 2)) * 100.0
    coords_2d = x_centered @ vt[:2].T
    pca_coords = [
        (word, cluster, float(coords_2d[i, 0]), float(coords_2d[i, 1]))
        for i, (word, cluster) in enumerate(pca_words_clusters)
    ]

    return S9TheoryResult(
        complexity_rows=complexity_rows,
        huffman_codes=huffman_rows,
        huffman_avg_len=float(avg_len),
        balanced_tree_len=float(balanced_len),
        pca_words=[w for w, _ in pca_words_clusters],
        pca_variance_explained_pct=[float(v) for v in var_explained],
        pca_top2_total_pct=float(var_explained[0] + var_explained[1]),
        pca_coords_2d=pca_coords,
    )


def run_s9_brown_corpus_comparison(epochs: int = 5) -> S9BrownResult:
    """Train Skip-gram HS (hs=1) vs. NS (negative=5) on NLTK Brown corpus (57,340 sentences)."""
    brown_sents = [[w.lower() for w in sent] for sent in brown.sents()]

    t0 = time.perf_counter()
    hs_model = Word2Vec(
        sentences=brown_sents,
        vector_size=100,
        window=5,
        min_count=5,
        sg=1,
        hs=1,
        negative=0,
        epochs=epochs,
        workers=4,
        seed=42,
    )
    hs_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    ns_model = Word2Vec(
        sentences=brown_sents,
        vector_size=100,
        window=5,
        min_count=5,
        sg=1,
        hs=0,
        negative=5,
        epochs=epochs,
        workers=4,
        seed=42,
    )
    ns_s = time.perf_counter() - t1

    return S9BrownResult(
        sentence_count=len(brown_sents),
        vocab_size=len(hs_model.wv),
        hs_train_s=hs_s,
        ns_train_s=ns_s,
        hs_gov_top5=[(w, float(s)) for w, s in hs_model.wv.most_similar("government", topn=5)],
        ns_gov_top5=[(w, float(s)) for w, s in ns_model.wv.most_similar("government", topn=5)],
        hs_man_woman=float(hs_model.wv.similarity("man", "woman")),
        ns_man_woman=float(ns_model.wv.similarity("man", "woman")),
        hs_analogy_top3=[
            (w, float(s))
            for w, s in hs_model.wv.most_similar(
                positive=["king", "woman"], negative=["man"], topn=3
            )
        ],
        ns_analogy_top3=[
            (w, float(s))
            for w, s in ns_model.wv.most_similar(
                positive=["king", "woman"], negative=["man"], topn=3
            )
        ],
    )


def glove_weight(x_ij: float, x_max: float = 100.0, alpha: float = 0.75) -> float:
    """GloVe weighting function f(x) = min(1, (x / x_max)^alpha)."""
    if x_ij <= 0.0:
        return 0.0
    if x_ij >= x_max:
        return 1.0
    return float((x_ij / x_max) ** alpha)


def run_s10_forensic_grad_and_sgd_checks(eps: float = 1e-6) -> S10ForensicMathResult:
    """Verify Session 10 Q4 spans, True Q5 gradient check (Forensic Defect #1), and Q6 SGD."""
    # Q4: Exact count range [0.5, 1, 10, 100, 17943.3] from Session 10.pdf Solution 4 (4.55 orders vs 10.49 log span)
    q4_counts = np.array([0.5, 1.0, 10.0, 100.0, 17943.3], dtype=np.float64)
    raw_span_orders = float(math.log10(q4_counts[-1] / q4_counts[0]))
    log_span_units = float(math.log(q4_counts[-1]) - math.log(q4_counts[0]))

    # True Q5 (Session 10.pdf Question 5 problem statement & Explanation, fixing Defect #1):
    w_i = np.array([0.2, 0.1], dtype=np.float64)
    w_j = np.array([0.3, 0.4], dtype=np.float64)
    b_i = 0.1
    b_j = -0.1
    x_ij = 20.0
    f_val = glove_weight(x_ij, x_max=100.0, alpha=0.75)
    log_x = math.log(x_ij)

    def _pair_loss(wi_v: np.ndarray, wj_v: np.ndarray, bi_v: float, bj_v: float) -> float:
        pred_v = float(np.dot(wi_v, wj_v) + bi_v + bj_v)
        return float(f_val * ((pred_v - log_x) ** 2))

    q5_pred = float(np.dot(w_i, w_j) + b_i + b_j)
    q5_loss = _pair_loss(w_i, w_j, b_i, b_j)
    diff = q5_pred - log_x
    grad_wi = 2.0 * f_val * diff * w_j
    grad_wj = 2.0 * f_val * diff * w_i
    grad_bi = 2.0 * f_val * diff
    grad_bj = 2.0 * f_val * diff

    num_wi = np.zeros_like(w_i)
    num_wj = np.zeros_like(w_j)
    for k in range(2):
        wi_p, wi_m = w_i.copy(), w_i.copy()
        wi_p[k] += eps
        wi_m[k] -= eps
        num_wi[k] = (_pair_loss(wi_p, w_j, b_i, b_j) - _pair_loss(wi_m, w_j, b_i, b_j)) / (
            2.0 * eps
        )
        wj_p, wj_m = w_j.copy(), w_j.copy()
        wj_p[k] += eps
        wj_m[k] -= eps
        num_wj[k] = (_pair_loss(w_i, wj_p, b_i, b_j) - _pair_loss(w_i, wj_m, b_i, b_j)) / (
            2.0 * eps
        )
    num_bi = (_pair_loss(w_i, w_j, b_i + eps, b_j) - _pair_loss(w_i, w_j, b_i - eps, b_j)) / (
        2.0 * eps
    )
    num_bj = (_pair_loss(w_i, w_j, b_i, b_j + eps) - _pair_loss(w_i, w_j, b_i, b_j - eps)) / (
        2.0 * eps
    )
    max_diff = float(
        max(
            np.max(np.abs(grad_wi - num_wi)),
            np.max(np.abs(grad_wj - num_wj)),
            abs(grad_bi - num_bi),
            abs(grad_bj - num_bj),
        )
    )

    # Q6: Exact parameters from Session 10.pdf Solution 6 (w_i=[0.5, -0.2], w_j=[0.1, 0.4], b_i=0.2, b_j=-0.3, X_ij=8, lr=0.1)
    wi6 = np.array([0.5, -0.2], dtype=np.float64)
    wj6 = np.array([0.1, 0.4], dtype=np.float64)
    bi6, bj6 = 0.2, -0.3
    x6 = 8.0
    f6 = glove_weight(x6, x_max=100.0, alpha=0.75)
    log6 = math.log(x6)
    lr6 = 0.1
    losses6: List[float] = []
    for _ in range(7):
        p6 = float(np.dot(wi6, wj6) + bi6 + bj6)
        losses6.append(float(f6 * ((p6 - log6) ** 2)))
        g6 = 2.0 * f6 * (p6 - log6)
        wi6_next = wi6 - lr6 * g6 * wj6
        wj6_next = wj6 - lr6 * g6 * wi6
        bi6 -= lr6 * g6
        bj6 -= lr6 * g6
        wi6, wj6 = wi6_next, wj6_next

    return S10ForensicMathResult(
        raw_span_orders=raw_span_orders,
        log_span_units=log_span_units,
        q5_pred=q5_pred,
        q5_weight=f_val,
        q5_loss=q5_loss,
        q5_grad_wi0_analytic=float(grad_wi[0]),
        q5_grad_wi0_numeric=float(num_wi[0]),
        q5_grad_max_abs_diff=max_diff,
        q6_loss_step0=losses6[0],
        q6_loss_step1=losses6[1],
        q6_loss_step6=losses6[6],
    )


def _scatter_add_2d_pure_numpy(
    indices: np.ndarray,
    values: np.ndarray,
    num_rows: int,
) -> np.ndarray:
    """Fast 100% pure-NumPy 2D scatter-add via argsort + np.add.reduceat."""
    out = np.zeros((num_rows, values.shape[1]), dtype=values.dtype)
    if len(indices) == 0:
        return out
    order = np.argsort(indices, kind="quicksort")
    sorted_idx = indices[order]
    sorted_vals = values[order]
    change = np.empty(len(sorted_idx), dtype=bool)
    change[0] = True
    change[1:] = sorted_idx[1:] != sorted_idx[:-1]
    starts = np.flatnonzero(change)
    out[sorted_idx[starts]] = np.add.reduceat(sorted_vals, starts, axis=0)
    return out


def build_s10_cooccurrence(
    sentences: Sequence[Sequence[str]],
    top_k: int = 5000,
    window: int = 5,
) -> Tuple[List[str], Dict[str, int], np.ndarray, np.ndarray, np.ndarray]:
    """Build symmetric 1/d-weighted co-occurrence nonzero arrays on top_k words."""
    counts = Counter(w for s in sentences for w in s)
    vocab = [w for w, _ in counts.most_common(top_k)]
    w2i = {w: idx for idx, w in enumerate(vocab)}

    flat_r: List[np.ndarray] = []
    flat_c: List[np.ndarray] = []
    flat_v: List[np.ndarray] = []
    for sent in sentences:
        seq = [w2i[w] for w in sent if w in w2i]
        if len(seq) < 2:
            continue
        arr = np.asarray(seq, dtype=np.int64)
        max_d = min(window + 1, len(arr))
        for dist in range(1, max_d):
            left = arr[:-dist]
            right = arr[dist:]
            wgt = np.full(len(left), 1.0 / float(dist), dtype=np.float64)
            flat_r.append(left)
            flat_c.append(right)
            flat_v.append(wgt)
            flat_r.append(right)
            flat_c.append(left)
            flat_v.append(wgt)

    all_r = np.concatenate(flat_r)
    all_c = np.concatenate(flat_c)
    all_v = np.concatenate(flat_v)
    flat_keys = all_r * top_k + all_c
    order = np.argsort(flat_keys, kind="quicksort")
    sorted_keys = flat_keys[order]
    sorted_vals = all_v[order]
    change = np.empty(len(sorted_keys), dtype=bool)
    change[0] = True
    change[1:] = sorted_keys[1:] != sorted_keys[:-1]
    starts = np.flatnonzero(change)
    uniq_keys = sorted_keys[starts]
    summed_vals = np.add.reduceat(sorted_vals, starts)

    rows = (uniq_keys // top_k).astype(np.int32)
    cols = (uniq_keys % top_k).astype(np.int32)
    return vocab, w2i, rows, cols, summed_vals


def train_pure_numpy_glove(
    rows: np.ndarray,
    cols: np.ndarray,
    vals: np.ndarray,
    vocab_size: int = 5000,
    embed_dim: int = 50,
    lr: float = 0.05,
    batch_size: int = 16_384,
    epochs: int = 40,
    seed: int = 0,
    x_max: float = 100.0,
    alpha: float = 0.75,
) -> Tuple[np.ndarray, float, float, float, float, float]:
    """Train pure-NumPy GloVe (W + C) using Session 10.pdf vanilla float64 mini-batch SGD."""
    rng = np.random.default_rng(seed)
    w_main = rng.uniform(-0.5, 0.5, (vocab_size, embed_dim)) / float(embed_dim)
    w_ctx = rng.uniform(-0.5, 0.5, (vocab_size, embed_dim)) / float(embed_dim)
    b_main = np.zeros(vocab_size, dtype=np.float64)
    b_ctx = np.zeros(vocab_size, dtype=np.float64)

    vals_f64 = vals.astype(np.float64)
    log_x = np.log(vals_f64)
    f_x = np.minimum(1.0, np.power(vals_f64 / float(x_max), float(alpha)))
    n_pairs = len(vals_f64)

    def _eval_residuals() -> np.ndarray:
        return (
            np.sum(w_main[rows] * w_ctx[cols], axis=1)
            + b_main[rows]
            + b_ctx[cols]
            - log_x
        )

    d_init = _eval_residuals()
    first_loss = float(np.mean(f_x * (d_init ** 2)))

    for _ in range(1, epochs + 1):
        order = rng.permutation(n_pairs)
        for start in range(0, n_pairs, batch_size):
            k = order[start : start + batch_size]
            ri = rows[k]
            cj = cols[k]
            wi = w_main[ri]
            wj = w_ctx[cj]
            d = np.sum(wi * wj, axis=1) + b_main[ri] + b_ctx[cj] - log_x[k]
            g = f_x[k] * d

            gw = _scatter_add_2d_pure_numpy(ri, g[:, None] * wj, vocab_size)
            gc = _scatter_add_2d_pure_numpy(cj, g[:, None] * wi, vocab_size)
            gb = np.bincount(ri, weights=g, minlength=vocab_size)
            gbc = np.bincount(cj, weights=g, minlength=vocab_size)

            w_main -= lr * gw
            w_ctx -= lr * gc
            b_main -= lr * gb
            b_ctx -= lr * gbc

    d_final = _eval_residuals()
    pred_final = d_final + log_x
    final_loss = float(np.mean(f_x * (d_final ** 2)))
    weighted_mean_logx = float(np.sum(f_x * log_x) / max(1e-12, float(np.sum(f_x))))
    ss_res = float(np.sum(f_x * (d_final ** 2)))
    ss_tot = float(np.sum(f_x * ((log_x - weighted_mean_logx) ** 2)))
    weighted_r2 = float(1.0 - ss_res / max(1e-12, ss_tot))
    unweighted_rmse = float(np.sqrt(np.mean(d_final ** 2)))
    pred_corr = float(np.corrcoef(pred_final, log_x)[0, 1])

    combined = (w_main + w_ctx).astype(np.float64)
    return combined, first_loss, final_loss, weighted_r2, unweighted_rmse, pred_corr


def run_s10_cooc_and_glove_benchmark(
    sentences: Optional[List[List[str]]] = None,
    glove_epochs: int = 40,
    w2v_epochs: int = 20,
) -> S10CoocAndGloveResult:
    """Execute Session 10 Q1-Q3 co-occurrence + probability ratios & Q7-Q8 GloVe vs CBOW vs SG."""
    sents = sentences if sentences is not None else load_movie_reviews_alpha_sentences()
    vocab, w2i, rows, cols, vals = build_s10_cooccurrence(sents, top_k=5000, window=5)
    v_size = len(vocab)
    nnz = len(vals)
    density_pct = float(nnz / float(v_size * v_size) * 100.0)
    dense_mb = float(v_size * v_size * 8) / 1_000_000.0
    nonzero_list_mb = float(nnz * 16) / 1_000_000.0
    nonzero_pct = nonzero_list_mb / dense_mb * 100.0

    # Probability ratios P(k | actor) / P(k | actress)
    i_actor = w2i["actor"]
    i_actress = w2i["actress"]
    mask_actor = rows == i_actor
    mask_actress = rows == i_actress
    sum_actor = float(np.sum(vals[mask_actor]))
    sum_actress = float(np.sum(vals[mask_actress]))
    actor_row = {int(c): float(v) for c, v in zip(cols[mask_actor], vals[mask_actor])}
    actress_row = {int(c): float(v) for c, v in zip(cols[mask_actress], vals[mask_actress])}

    prob_ratios: Dict[str, Tuple[float, float, float]] = {}
    for probe_w in ("he", "she", "the", "funny"):
        ik = w2i[probe_w]
        p_actor = actor_row.get(ik, 0.0) / sum_actor
        p_actress = actress_row.get(ik, 0.0) / sum_actress
        prob_ratios[probe_w] = (p_actor, p_actress, p_actor / p_actress)

    t_g0 = time.perf_counter()
    (
        glove_emb,
        first_loss,
        final_loss,
        weighted_r2,
        unweighted_rmse,
        pred_corr,
    ) = train_pure_numpy_glove(
        rows=rows,
        cols=cols,
        vals=vals,
        vocab_size=v_size,
        embed_dim=50,
        lr=0.05,
        batch_size=16_384,
        epochs=glove_epochs,
        seed=0,
    )
    glove_s = time.perf_counter() - t_g0
    norms = np.maximum(1e-12, np.linalg.norm(glove_emb, axis=1, keepdims=True))
    glove_unit = glove_emb / norms

    models: Dict[str, Word2Vec] = {}
    t_c0 = time.perf_counter()
    models["CBOW"] = Word2Vec(
        sentences=sents,
        vector_size=50,
        window=5,
        min_count=24,
        sg=0,
        negative=5,
        epochs=w2v_epochs,
        workers=1,
        seed=1,
    )
    cbow_s = time.perf_counter() - t_c0

    t_s0 = time.perf_counter()
    models["Skip-gram"] = Word2Vec(
        sentences=sents,
        vector_size=50,
        window=5,
        min_count=24,
        sg=1,
        negative=5,
        epochs=w2v_epochs,
        workers=1,
        seed=1,
    )
    sg_s = time.perf_counter() - t_s0

    leaked_loop_name = "Skip-gram"  # Documents Session 10.pdf Solution 8 Defect #2
    eval_pairs = [("good", "bad"), ("good", "boring"), ("film", "movie"), ("actor", "actress")]
    pair_comparisons: List[Tuple[str, str, float, float, float, float]] = []
    for w1, w2 in eval_pairs:
        g_cos = float(np.dot(glove_unit[w2i[w1]], glove_unit[w2i[w2]]))
        c_true = float(models["CBOW"].wv.similarity(w1, w2))
        s_true = float(models["Skip-gram"].wv.similarity(w1, w2))
        c_buggy = float(models[leaked_loop_name].wv.similarity(w1, w2))
        pair_comparisons.append((w1, w2, g_cos, c_true, s_true, c_buggy))

    # GloVe analogy: actress + man - woman
    q_vec = (
        glove_unit[w2i["actress"]]
        + glove_unit[w2i["man"]]
        - glove_unit[w2i["woman"]]
    )
    q_vec = q_vec / max(1e-12, float(np.linalg.norm(q_vec)))
    sims = glove_unit @ q_vec
    excluded = {w2i["actress"], w2i["man"], w2i["woman"]}
    ranked_idx = [int(i) for i in np.argsort(-sims) if int(i) not in excluded][:3]
    glove_analogy = [(vocab[i], float(sims[i])) for i in ranked_idx]

    cbow_analogy = [
        (w, float(s))
        for w, s in models["CBOW"].wv.most_similar(
            positive=["actress", "man"], negative=["woman"], topn=3
        )
    ]
    sg_analogy = [
        (w, float(s))
        for w, s in models["Skip-gram"].wv.most_similar(
            positive=["actress", "man"], negative=["woman"], topn=3
        )
    ]

    return S10CoocAndGloveResult(
        vocab_size=v_size,
        nnz=nnz,
        density_pct=density_pct,
        dense_mb=dense_mb,
        nonzero_list_mb=nonzero_list_mb,
        nonzero_pct_of_dense=nonzero_pct,
        prob_ratios=prob_ratios,
        glove_epochs=glove_epochs,
        glove_train_s=glove_s,
        glove_first_loss=first_loss,
        glove_final_loss=final_loss,
        glove_weighted_r2=weighted_r2,
        glove_unweighted_rmse=unweighted_rmse,
        glove_pred_corr=pred_corr,
        cbow_train_s=cbow_s,
        sg_train_s=sg_s,
        pair_comparisons=pair_comparisons,
        glove_analogy_top3=glove_analogy,
        cbow_analogy_top3=cbow_analogy,
        sg_analogy_top3=sg_analogy,
    )


def render_embeddings_report(
    s7_geom: S7GeometryResult,
    s7_glove: S7GloveProbeResult,
    s8_arch: S8ArchitectureResult,
    s8_mr: S8MovieReviewsResult,
    s9_th: S9TheoryResult,
    s9_brown: S9BrownResult,
    s10_math: S10ForensicMathResult,
    s10_glove: S10CoocAndGloveResult,
) -> str:
    """Render reports/track_a_s7_10_embeddings_report.md with mandatory Forensic Lab Audit."""
    ranked_str = " > ".join(f"`{lbl}` (`{val:.4f}`)" for lbl, val in s7_geom.dense_ranked_pairs)
    comp_n = ", ".join(f"`{w}` (`{s:.4f}`)" for w, s in s7_glove.computer_top5)
    happy_n = ", ".join(f"`{w}` (`{s:.4f}`)" for w, s in s7_glove.happy_top5)
    kmw_n = ", ".join(f"`{w}` (`{s:.4f}`)" for w, s in s7_glove.king_man_woman_top5)

    lines: List[str] = [
        "# Track A (Sessions 7–10): Word Embeddings Reproduction & Forensic Lab Audit (`v0.3`)",
        "",
        "## 1. Session 7 — Vector Representations, Similarity Geometry & Offline `glove-wiki-gigaword-50`",
        "",
        f"- **Q1–Q2 (One-Hot vs. Dense Sparsity):** `4×4` One-Hot sparsity = `{s7_geom.onehot_sparsity_pct:.1f}%`, `king-queen` cosine = `{s7_geom.onehot_king_queen_cos:.4f}` vs. Illustrative Dense sparsity = `{s7_geom.dense_sparsity_pct:.1f}%`, `king-queen` cosine = `{s7_geom.dense_king_queen_cos:.4f}`.",
        f"- **Q2 Ranked Semantic Pairs:** {ranked_str}.",
        "",
        "| Vector Pair (Q3–Q6) | Dot Product | Cosine Similarity | Euclidean Distance | Geometric Implication for Track B2 RAG |",
        "| --- | ---: | ---: | ---: | --- |",
        f"| `Cat A=[1, 2]` vs. `Dog B=[2, 3]` | `{s7_geom.cat_dog_dot:.4f}` | `{s7_geom.cat_dog_cos:.4f}` | `{s7_geom.cat_dog_euclid:.4f}` | Aligned semantic direction (`cos = 0.9923`) |",
        f"| `A=[1, 2]` vs. `2A=[2, 4]` | `{s7_geom.a_vs_2a_dot:.4f}` | `{s7_geom.a_vs_2a_cos:.4f}` | `{s7_geom.a_vs_2a_euclid:.4f}` | **Magnitude doubles Dot (`5 -> 10`) while L2 Cosine stays invariant (`1.0000`) — basis of H1 Norm-Inflation** |",
        f"| `A=[1, 2]` vs. `-A=[-1, -2]` | `{s7_geom.a_vs_neg_a_dot:.4f}` | `{s7_geom.a_vs_neg_a_cos:.4f}` | `{s7_geom.a_vs_neg_a_euclid:.4f}` | Opposite orientation (`cos = -1.0000`) |",
        "",
        f"- **Q7–Q10 (Offline `glove-wiki-gigaword-50.gz` via `KeyedVectors.load_word2vec_format`):** `{s7_glove.vocab_size:,}` words × `{s7_glove.vector_dim}`d (`0` remote calls).",
        f"  - Top-5 neighbors of `\"computer\"`: {comp_n}",
        f"  - Top-5 neighbors of `\"happy\"`: {happy_n}",
        f"  - Analogy `king - man + woman` Top-5: {kmw_n}",
        "",
        "| Word Pair | NumPy Cosine | `KeyedVectors.similarity` | `|Diff|` |",
        "| --- | ---: | ---: | ---: |",
    ]
    for w1, w2, np_c, kv_c, diff in s7_glove.pair_cosines:
        lines.append(f"| `{w1}` – `{w2}` | `{np_c:.6f}` | `{kv_c:.6f}` | `{diff:.2e}` |")

    lines.extend(
        [
            "",
            "## 2. Session 8 — Word2Vec Architecture, CBOW Gradient Check & `movie_reviews` Subsampling",
            "",
            f"- **Q1 (Window Pairs `2*w*L - w*(w+1)` for `L=7`):** `w=1 -> {s8_arch.pairs_l7_w1}` pairs; `w=2 -> {s8_arch.pairs_l7_w2}` pairs.",
            "- **Q1 (Exact Parameter & Memory Accounting, `V=14,547, N=100, float32=4B`):**",
            f"  - `Total params (W_in + W_out) = 2 * V * N = {s8_arch.total_params:,}` (`{s8_arch.total_bytes:,}` bytes = `{s8_arch.total_mb:.1f} MB` float32).",
            f"  - `One matrix (W_in) = V * N = {s8_arch.one_matrix_params:,}` (`{s8_arch.one_matrix_bytes:,}` bytes = `{s8_arch.one_matrix_mb:.1f} MB` float32).",
            f"  - `One-hot vs. dense dimension ratio (V / N) = {s8_arch.dim_ratio:.2f}x`.",
            f"- **Q2 (CBOW Forward/Backward + Numerical Gradient Check `eps=1e-6`):** `h = [{s8_arch.cbow_h[0]:.2f}, {s8_arch.cbow_h[1]:.2f}]`, `Loss = {s8_arch.cbow_loss_before:.4f} -> {s8_arch.cbow_loss_after:.4f}`, `New p(movie) = {s8_arch.cbow_new_p_movie:.4f}`; `dL/dW_out[0,3] = {s8_arch.grad_wout_0_3_analytic:.6f}` (num `{s8_arch.grad_wout_0_3_numeric:.6f}`), `dL/dW_in[great,0] = {s8_arch.grad_win_great_0_analytic:.6f}` (num `{s8_arch.grad_win_great_0_numeric:.6f}`), `max |analytic - numeric| = {s8_arch.grad_max_abs_diff:.2e}`.",
            f"- **Q3 (Negative Sampling Cost):** Toy NS loss = `{s8_arch.ns_loss:.4f}`; per-step compute reduction (`K=5, N=100`): `{s8_arch.ns_full_ops:,}` vs. `{s8_arch.ns_sampled_ops:,}` = **`{s8_arch.ns_cost_ratio:,.1f}x`**.",
            f"- **Q4 (NLTK `movie_reviews` Noise Distribution & Subsampling):** `{s8_mr.sentence_count:,}` sentences, `{s8_mr.total_tokens:,}` tokens, `min_count=5 -> {s8_mr.vocab_min5:,}` vocab; `count^0.75` distribution sum = `{s8_mr.noise_dist_sum:.6f}`; subsampling (`t=1e-3`) average fraction kept = **`{s8_mr.avg_keep_fraction:.4f}`**.",
            "",
            "| Architecture (`movie_reviews`, `100`d, `epochs=20`) | Train Time (s) | `film`–`movie` (NumPy / Gensim) | `good`–`bad` Cosine (Antonym Collapse) | `actress + man - woman` Top-3 |",
            "| --- | ---: | :---: | ---: | --- |",
            (
                f"| Gensim CBOW (`sg=0`) | `{s8_mr.cbow_train_s:.2f}` | `{s8_mr.cbow_film_movie_np:.4f}` / `{s8_mr.cbow_film_movie_kv:.4f}` | "
                f"**`{s8_mr.cbow_good_bad:.4f}`** | "
                + ", ".join(f"`{w}` (`{s:.3f}`)" for w, s in s8_mr.cbow_analogy_top3)
                + " |"
            ),
            (
                f"| Gensim Skip-gram (`sg=1`) | `{s8_mr.sg_train_s:.2f}` | `{s8_mr.sg_film_movie_np:.4f}` / `{s8_mr.sg_film_movie_kv:.4f}` | "
                f"**`{s8_mr.sg_good_bad:.4f}`** | "
                + ", ".join(f"`{w}` (`{s:.3f}`)" for w, s in s8_mr.sg_analogy_top3)
                + " |"
            ),
            "",
            f"*Antonym Collapse Note: Distributional context sharing places antonyms (`good`–`bad`) at high cosine (`{s8_mr.cbow_good_bad:.4f}` CBOW, `{s8_mr.sg_good_bad:.4f}` Skip-gram), foreshadowing Track B1 Gen 2 (`StaticEmbeddingWAF`) ceiling on `allow`–`forbid` and `disclose`–`withhold`.*",
            "",
            "## 3. Session 9 — Hierarchical Softmax, Huffman Tree, PCA SVD & Brown Corpus",
            "",
            "- **Q1–Q4 (Softmax vs. Hierarchical Softmax vs. Negative Sampling Complexity):** "
            + ", ".join(
                f"`V={v:,}`: `O(V)={ov:,}` vs. `ceil(log2 V)={hs}` vs. `k+1={ns}`"
                for v, ov, hs, ns in s9_th.complexity_rows
            )
            + ".",
            f"- **Q4 (Huffman Binary Tree on 8 Illustrative Counts `the=5000 .. apple=30`):** Expected path length = **`{s9_th.huffman_avg_len:.3f}` bits** vs. balanced tree **`{s9_th.balanced_tree_len:.3f}` bits** (`{(1.0 - s9_th.huffman_avg_len / s9_th.balanced_tree_len) * 100.0:.1f}%` routing reduction).",
            f"- **Q8 (PCA via NumPy SVD on 9 Illustrative 4D Words — `royalty`, `pets`, `vehicles`):** Variance explained = `[{s9_th.pca_variance_explained_pct[0]:.1f}%, {s9_th.pca_variance_explained_pct[1]:.1f}%]` (**`{s9_th.pca_top2_total_pct:.1f}%` total** across PC1+PC2).",
            "",
            f"### Brown Corpus (`{s9_brown.sentence_count:,}` Sentences, Vocab = `{s9_brown.vocab_size:,}`, Skip-gram `100`d)",
            "",
            "| Objective | Train Time (s) | `similarity(\"man\", \"woman\")` | Top-5 Neighbors of `\"government\"` | `king - man + woman` Top-3 |",
            "| --- | ---: | ---: | --- | --- |",
            (
                f"| Hierarchical Softmax (`hs=1, negative=0`) | `{s9_brown.hs_train_s:.2f}` | `{s9_brown.hs_man_woman:.4f}` | "
                + ", ".join(f"`{w}` (`{s:.3f}`)" for w, s in s9_brown.hs_gov_top5)
                + " | "
                + ", ".join(f"`{w}` (`{s:.3f}`)" for w, s in s9_brown.hs_analogy_top3)
                + " |"
            ),
            (
                f"| Negative Sampling (`hs=0, negative=5`) | `{s9_brown.ns_train_s:.2f}` | `{s9_brown.ns_man_woman:.4f}` | "
                + ", ".join(f"`{w}` (`{s:.3f}`)" for w, s in s9_brown.ns_gov_top5)
                + " | "
                + ", ".join(f"`{w}` (`{s:.3f}`)" for w, s in s9_brown.ns_analogy_top3)
                + " |"
            ),
            "",
            "## 4. Session 10 — Co-occurrence Matrix, Probability Ratios & Pure-NumPy GloVe",
            "",
            f"- **Q1–Q2 (`5,000 × 5,000` Symmetric `1/d`-Weighted Co-occurrence on `movie_reviews`, `window=5`):** Nonzeros = **`{s10_glove.nnz:,}`**, density = **`{s10_glove.density_pct:.2f}%`**, dense `float64` = **`{s10_glove.dense_mb:.2f} MB`** vs. nonzero-list `(int32, int32, float64)` = **`{s10_glove.nonzero_list_mb:.2f} MB`** (**`{s10_glove.nonzero_pct_of_dense:.1f}%`** of dense).",
            "- **Q3 (Co-occurrence Probability Ratios `P(k | actor) / P(k | actress)`):** "
            + ", ".join(
                f"`{kw}`: `{s10_glove.prob_ratios[kw][2]:.2f}` (`{s10_glove.prob_ratios[kw][0]:.5f}` / `{s10_glove.prob_ratios[kw][1]:.5f}`)"
                for kw in ("he", "she", "the", "funny")
            )
            + ".",
            f"- **Q4–Q6 (Weighting & Gradient Checks):** Raw span = `{s10_math.raw_span_orders:.2f}` orders vs. log span = `{s10_math.log_span_units:.2f}`; **True Q5** (`X_ij=20`): `pred = {s10_math.q5_pred:.4f}`, `f(20) = {s10_math.q5_weight:.4f}`, `loss = {s10_math.q5_loss:.4f}`, `dJ/dw_i[0] = {s10_math.q5_grad_wi0_analytic:.4f}` (num `{s10_math.q5_grad_wi0_numeric:.4f}`, `max |diff| = {s10_math.q5_grad_max_abs_diff:.2e}`); **Q6 SGD** (`X_ij=8, lr=0.1`): `{s10_math.q6_loss_step0:.4f} -> {s10_math.q6_loss_step1:.4f} -> {s10_math.q6_loss_step6:.4f}`.",
            f"- **Q7–Q8 (Pure-NumPy Vanilla Mini-Batch SGD GloVe `W+C`, `float64`, `V=5000, N=50, lr=0.05, batch=16384, epochs={s10_glove.glove_epochs}, seed=0`):** Trained in `{s10_glove.glove_train_s:.2f}s` (weighted MSE **`{s10_glove.glove_first_loss:.4f} -> {s10_glove.glove_final_loss:.4f}`**, **`Weighted R2 = {s10_glove.glove_weighted_r2:.4f}`**, **`Unweighted RMSE = {s10_glove.glove_unweighted_rmse:.4f}`**, `corr(pred, ln X) = {s10_glove.glove_pred_corr:.4f}`). Analogy `actress + man - woman` Top-3: GloVe = "
            + ", ".join(f"`{w}` (`{s:.3f}`)" for w, s in s10_glove.glove_analogy_top3)
            + " | CBOW = "
            + ", ".join(f"`{w}` (`{s:.3f}`)" for w, s in s10_glove.cbow_analogy_top3)
            + " | Skip-gram = "
            + ", ".join(f"`{w}` (`{s:.3f}`)" for w, s in s10_glove.sg_analogy_top3)
            + ".",
            "",
            "| Word Pair (`movie_reviews`, `50`d) | Pure-NumPy GloVe (`W+C`) | Gensim CBOW (`models[\"CBOW\"]` — Corrected) | Gensim Skip-gram (`models[\"Skip-gram\"]`) | Lab Manual Leaked `models[name]` Bug |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for w1, w2, g_c, cb_c, sg_c, bug_c in s10_glove.pair_comparisons:
        lines.append(
            f"| `{w1}` – `{w2}` | `{g_c:.4f}` | **`{cb_c:.4f}`** | `{sg_c:.4f}` | `{bug_c:.4f}` *(overwrote CBOW with SG)* |"
        )

    cbow_corr_list = ", ".join(f"`{cb:.4f}`" for _, _, _, cb, _, _ in s10_glove.pair_comparisons)
    sg_leaked_list = ", ".join(f"`{bg:.4f}`" for _, _, _, _, _, bg in s10_glove.pair_comparisons)
    lines.extend(
        [
            "",
            "## Forensic Lab Audit (`Session 10.pdf`)",
            "",
            "| Defect ID | Source Location in `Session 10.pdf` | Root-Cause Defect in Lab Manual | Lab Manual Printed Output (Buggy) | Corrected Output Verified in Our Run |",
            "| --- | --- | --- | --- | --- |",
            (
                "| **Defect #1** | Solution 5 (pp. 15–16) | Solution 5's Code & Output blocks accidentally paste Solution 6 (`w_i=[0.5, -0.2], X_ij=8, lr=0.1`), contradicting Question 5 (`w_i=[0.2, 0.1], w_j=[0.3, 0.4], b_i=0.1, b_j=-0.1, X_ij=20`) and Solution 5's own Explanation. | "
                f"`Loss = 0.7343 -> 0.6297` (from Q6 `X_ij=8`) | **`pred = {s10_math.q5_pred:.1f}`**, **`loss = {s10_math.q5_loss:.4f}`**, **`dJ/dw_i[0] = {s10_math.q5_grad_wi0_analytic:.4f}`** (`analytic == numerical` within `{s10_math.q5_grad_max_abs_diff:.2e}`) |"
            ),
            (
                "| **Defect #2** | Solution 8 (pp. 23–24) | Loop `for name, sg in [(\"CBOW\", 0), (\"Skip-gram\", 1)]:` leaves `name == \"Skip-gram\"` in scope; print table calls `models[name].similarity(a, c)` for the CBOW column instead of `models[\"CBOW\"].similarity(a, c)`. | "
                f"CBOW column duplicated Skip-gram ({sg_leaked_list}) | Explicit `models[\"CBOW\"]` indexing restores true CBOW cosines ({cbow_corr_list}) vs. Skip-gram ({sg_leaked_list}) |"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def run_embeddings_benchmark(
    reports_dir: Path = Path("reports"),
    fast: bool = False,
    cache_dir: Optional[Path] = None,
) -> Path:
    """Run all offline Sessions 7-10 reproductions and write track_a_s7_10_embeddings_report.md."""
    glove_epochs = 5 if fast else 40
    w2v_epochs = 5 if fast else 20
    brown_epochs = 3 if fast else 5

    print("[Track A S7-S10] Running Session 7 geometry & offline GloVe-50 probes...")
    s7_geom = run_s7_geometry_checks()
    kv_glove50 = load_glove50_offline(cache_dir=cache_dir)
    s7_glove = run_s7_glove50_probes(kv_glove50)

    print("[Track A S7-S10] Running Session 8 architecture/gradient checks & movie_reviews Word2Vec...")
    s8_arch = run_s8_architecture_and_grad_checks()
    mr_sents = load_movie_reviews_alpha_sentences()
    s8_mr = run_s8_movie_reviews_audit(sentences=mr_sents, epochs=w2v_epochs)

    print("[Track A S7-S10] Running Session 9 Huffman/PCA SVD & Brown Corpus HS vs. NS...")
    s9_th = run_s9_huffman_and_pca_checks()
    s9_brown = run_s9_brown_corpus_comparison(epochs=brown_epochs)

    print(
        f"[Track A S7-S10] Running Session 10 co-occurrence, Forensic Q5/Q6 checks & pure-NumPy GloVe (epochs={glove_epochs})..."
    )
    s10_math = run_s10_forensic_grad_and_sgd_checks()
    s10_glove = run_s10_cooc_and_glove_benchmark(
        sentences=mr_sents,
        glove_epochs=glove_epochs,
        w2v_epochs=w2v_epochs,
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "track_a_s7_10_embeddings_report.md"
    report_md = render_embeddings_report(
        s7_geom=s7_geom,
        s7_glove=s7_glove,
        s8_arch=s8_arch,
        s8_mr=s8_mr,
        s9_th=s9_th,
        s9_brown=s9_brown,
        s10_math=s10_math,
        s10_glove=s10_glove,
    )
    report_path.write_text(report_md, encoding="utf-8")
    return report_path
