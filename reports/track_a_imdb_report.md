# Track A: IMDB Preprocessing, Normalization & Strict CV Benchmark

- **Dataset:** `data/IMDB Dataset.csv` (`5,000` reviews evaluated, stratified 50/50)
- **CV Protocol:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=0)`, `LogisticRegression(max_iter=2000)`
- **POS Full Corpus Mode:** `Executed`

## 1. Preprocessing Invariant & Order Sensitivity Audit (Session 2 & 3)

- **All Core Invariants Passed:** `True` (lowercasing, negation preservation `no/not/nor/neither/never`, non-greedy HTML `<.*?>`, empty whitespace handling)
- **Greedy vs. Non-Greedy HTML Pitfall:** greedy `<.*>` length `24` vs. non-greedy `<.*?>` length `36` on sample pitfall text
- **Stray `br` Token Audit (`5,000` reviews):** wrong order (punctuation before HTML) = `11,247` stray `br` tokens vs. correct order = `3`

## 2. Normalization Speed, Vocabulary Reduction & 5-Fold CV Comparison

| Normalization Method | Vocab Size | Vocab Reduction (%) | Speed (tokens/s) | Lab Shortcut Acc (mean ± std) | Strict Pipeline Acc (mean ± std) | Delta (pts) |
| --- | ---: | ---: | ---: | :---: | :---: | ---: |
| Lowercase only | 38,039 | 0.00% | 33,790,759 | 0.8522 ± 0.0037 | 0.8530 ± 0.0038 | +0.08 |
| Porter | 25,882 | 31.96% | 100,756 | 0.8566 ± 0.0048 | 0.8576 ± 0.0062 | +0.10 |
| Snowball | 25,513 | 32.93% | 219,175 | 0.8560 ± 0.0054 | 0.8560 ± 0.0054 | +0.00 |
| Lancaster | 21,234 | 44.18% | 94,682 | 0.8518 ± 0.0084 | 0.8534 ± 0.0068 | +0.16 |
| WordNet Lemma (no POS) | 33,977 | 10.68% | 302,456 | 0.8546 ± 0.0054 | 0.8546 ± 0.0042 | +0.00 |
| WordNet Lemma (POS-aware) | 31,747 | 16.54% | 28,621 | 0.8526 ± 0.0088 | 0.8540 ± 0.0089 | +0.14 |

*Note: `Delta (pts) = (Strict Pipeline Mean - Lab Shortcut Mean) × 100`.*

## 3. Conclusion: Why the WAF Drops Stemming & POS-Tagging

Under Strict Pipeline CV, `Lowercase only` achieved `0.8530 ± 0.0038`, while aggressive stemming/normalization changed accuracy by `+0.46` pts (`Porter`) down to `+0.04` pts (`Lancaster`), confirming no predictive gain from stemming. On the 500-review throughput benchmark, `WordNet Lemma (POS-aware)` ran at `28,621` tokens/s versus `302,456` tokens/s for `WordNet Lemma (no POS)` (~`10.6x` slower due to `averaged_perceptron_tagger_eng` overhead). Therefore, `HardenedWAF` drops stemming (to avoid over-merging without accuracy benefit) and drops POS-tagging (to eliminate CPU exhaustion / DoS latency risk while keeping TF-IDF n-grams fast and accurate).
