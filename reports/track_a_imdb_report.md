# Track A: IMDB Preprocessing, Normalization & Strict CV Benchmark

- **Dataset:** `data/IMDB Dataset.csv` (`50,000` reviews evaluated, stratified 50/50)
- **CV Protocol:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=0)`, `LogisticRegression(max_iter=2000)`
- **POS Full Corpus Mode:** `Skipped (--skip-pos-full)`

## 1. Preprocessing Invariant & Order Sensitivity Audit (Session 2 & 3)

- **All Core Invariants Passed:** `True` (lowercasing, negation preservation `no/not/nor/neither/never`, non-greedy HTML `<.*?>`, empty whitespace handling)
- **Greedy vs. Non-Greedy HTML Pitfall:** greedy `<.*>` length `24` vs. non-greedy `<.*?>` length `36` on sample pitfall text
- **Stray `br` Token Audit (`50,000` reviews):** wrong order (punctuation before HTML) = `113,796` stray `br` tokens vs. correct order = `5`

## 2. Normalization Speed, Vocabulary Reduction & 5-Fold CV Comparison

| Normalization Method | Vocab Size | Vocab Reduction (%) | Speed (tokens/s) | Lab Shortcut Acc (mean ± std) | Strict Pipeline Acc (mean ± std) | Delta (pts) |
| --- | ---: | ---: | ---: | :---: | :---: | ---: |
| Lowercase only | 99,431 | 0.00% | 12,443,045 | 0.8966 ± 0.0029 | 0.8967 ± 0.0032 | +0.00 |
| Porter | 69,091 | 30.51% | 92,718 | 0.8939 ± 0.0023 | 0.8938 ± 0.0024 | -0.01 |
| Snowball | 68,300 | 31.31% | 170,599 | 0.8943 ± 0.0020 | 0.8942 ± 0.0023 | -0.01 |
| Lancaster | 56,402 | 43.28% | 83,560 | 0.8902 ± 0.0026 | 0.8907 ± 0.0020 | +0.05 |
| WordNet Lemma (no POS) | 89,942 | 9.54% | 317,315 | 0.8952 ± 0.0022 | 0.8956 ± 0.0021 | +0.04 |
| WordNet Lemma (POS-aware) | Skipped | Skipped | 28,563 | Skipped (`--skip-pos-full`) | Skipped (`--skip-pos-full`) | N/A |

*Note: `Delta (pts) = (Strict Pipeline Mean - Lab Shortcut Mean) × 100`.*

## 3. Conclusion: Why the WAF Drops Stemming & POS-Tagging

Under Strict Pipeline CV, `Lowercase only` achieved `0.8967 ± 0.0032`, while executed stemming/lemmatization shifted accuracy from `-0.11` pts (`WordNet Lemma (no POS)`) to `-0.60` pts (`Lancaster`), meaning every executed normalization method scored at or below `Lowercase only` (no predictive gain). On the 500-review throughput benchmark, `WordNet Lemma (POS-aware)` ran at `28,563` tokens/s versus `317,315` tokens/s for `WordNet Lemma (no POS)` (~`11.1x` slower due to `averaged_perceptron_tagger_eng` overhead). Therefore, `HardenedWAF` drops stemming (to avoid over-merging without accuracy benefit) and drops POS-tagging (to eliminate CPU exhaustion / DoS latency risk while keeping TF-IDF n-grams fast and accurate).
