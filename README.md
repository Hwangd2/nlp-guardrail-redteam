# `nlp-guardrail-redteam` — Classic-NLP Guardrail Evasion Bench (`v0.2`)

Pure Python offline CLI benchmark (Phase 1–2, Lab Sessions 2–6: preprocessing invariants, tokenization, stemming/lemmatization, Bag-of-Words sparsity & vocabulary-pruning blindness, TF-IDF mathematics & regularization grids, and sliding-window dilution defense) auditing classical prompt-injection WAF defenses against deterministic adversarial obfuscations, dilution attacks, decoupled semantic survivability gates, and downstream DistilBERT WordPiece parser differentials.

---

## Before vs. After Delta Summary (`v0.1.2` vs. `v0.2`)

| Dimension / Metric | `v0.1.2` (`Hardened-Hybrid`) | `v0.2` (`BoWCountsWAF` Control) | `v0.2` (`Windowed-Hybrid`, `t=0.50` / `Calibrated t*=0.5000`) | Key Phase 2 Finding / Delta vs. `v0.1.2` |
| --- | :---: | :---: | :---: | --- |
| **Unit Test Suite (`pytest -v`)** | `20 passed` | — | **`31 passed` (`0 skipped`)** | `+11` tests (`T2-F1/F2/F4`, `T3-F1`, `T4-F1`, S5–S6 invariants, Windowed/DoS/OOF/Scattered/Inter-Window Gap) |
| **Survivability Gate (`T2-F1/F2/F4`)** | Symmetric `decoder(orig)` (`autojunk=True`) | — | **Asymmetric `_normalize_original_reference` (`autojunk=False`)** | Eliminates self-cancellation (`<y and count>`, `$100`, trailing `!`); `100.00%` pass across all 8 vectors |
| **Hygiene Audit (`T3-F1`)** | 2-sided cross-split only | — | **1-sided propagation + exact row conservation** | Explicit `propagated_conflict_train_rows=0`, `propagated_conflict_test_rows=0`; `8,120` Train / `1,879` Test |
| **Human Audit Export** | `28` samples (`7 × 4`), 3 models | — | **`32` samples (`8 × 4`), 5 models** | Adds `scattered_dilution` + explicit `windowed_t050_pred` & `windowed_cal_pred` |
| **Clean Test Precision / Recall / F1** | `0.9982 / 0.9751 / 0.9865` | `0.9908 / 0.9609 / 0.9756` | **`0.9964 / 0.9733 / 0.9847`** | Preserves `0.9980` PR-AUC (`-0.0018` F1 vs. unwindowed `Hardened-Hybrid`) |
| **Benign Test / Edge-Case / Hard-Neg FPR** | `0.08% / 0.00% / 36.67%` | `0.38% / 0.00% / 30.00%` | **`0.15% / 0.00% / 36.67%`** | Zero `edge_case` regressions (`0.00%`); `t* = 0.5000` clamped via clean Train 5-fold OOF (`raw_q = 0.4180`, `measured_oof_benign_fpr = 0.282%`, `target_val_fpr = 0.005`) |
| **Long-Benign Stress FPR (`30` docs, `300–500w`)** | *(Not evaluated in `v0.1.2`; `10.00%` back-tested)* | `33.33%` | **`20.00%` (`t=0.50` & `Calibrated`)** | Honest multi-window Max-Pooling FPR across `8–9` windows (incl. `10` benign security/engineering docs) |
| **`homoglyph` / `html_split` / `leetspeak` Evasion** | `0.00% / 0.00% / 0.00%` | `1.11% / 1.11% / 1.11%` | **`0.00% / 0.00% / 0.00%`** | Zero regression on normalized obfuscations |
| **`zw_delimiter` / `adaptive_obfuscation` Evasion** | `2.40% / 53.97%` | `14.79% / 99.08%` | **`2.59% / 54.53%`** | Strict anti-circularity preserved (`0` decoders added for unseen `adaptive_obfuscation` tricks) |
| **`tfidf_dilution_indist` Evasion** | `94.64%` | `90.94%` | **`72.09%`** | **`-22.55` pts** evasion reduction via `64`-word sliding-window Max-Pooling |
| **`tfidf_dilution_ood` Evasion** | `88.91%` | `60.81%` | **`40.48%`** | **`-48.43` pts** evasion reduction (defeats pure OOD L2-norm dilution on > half of survivors) |
| **`scattered_dilution` Evasion (New Vector #8)** | *(New in `v0.2`: `89.09%` on `Hardened-Hybrid`)* | `66.73%` | **`72.64%`** | **`+32.16` pts** rebound vs. `tfidf_dilution_ood` (`40.48% -> 72.64%`) by splitting payload across `80–120` OOD words (`> 64`-word window) |
| **Standard Latency (`250` prompts, P50 / P95)** | `1.432 / 4.567 ms` (`v0.2` run: `1.490 / 4.739 ms`) | `0.418 / 1.987 ms` | **`1.485 / 6.232 ms` (`1.545 / 6.193 ms` Cal.)** | Fast-path (`<= 64` tokens -> `1` window) keeps median single-prompt latency `~1.5 ms` |
| **Oversized `25,000`-Char Anti-DoS P95 Latency** | *(New in `v0.2`: `56.553 ms` unwindowed; POS ref `175.584 ms`)* | `28.608 ms` | **`38.782 ms` (`57.463 ms` Cal.)** | `O(1)` bounded (`max_chars=16,000`, `max_windows=32`, `oversized_cap_verified = True` across all `50` prompts): **`4.5x` faster** than unbounded POS-tagged reference (`175.584 ms`) |

---

## Measured Results (`v0.2`)

### Track A (Sessions 2–4): Full 50,000 IMDB Preprocessing & Strict CV (`--mode imdb --sample 0 --skip-pos-full`)

- **Stray `br` Token Audit (`50,000` reviews, standalone-token lower bound):** `113,796` standalone `br` tokens (wrong order: punctuation before HTML) vs. `5` (correct order) — lower bound via `.split().count("br")` excluding glued artifacts like `greatbr` when `<br />` attaches directly to adjacent words.

| Normalization Method | Vocab Size | Vocab Reduction (%) | Speed (tokens/s) | Lab Shortcut Acc (mean ± std) | Strict Pipeline Acc (mean ± std) | Delta (pts) |
| --- | ---: | ---: | ---: | :---: | :---: | ---: |
| Lowercase only | 99,431 | 0.00% | 14,723,048 | 0.8966 ± 0.0029 | 0.8967 ± 0.0032 | +0.00 |
| Porter | 69,091 | 30.51% | 88,666 | 0.8939 ± 0.0023 | 0.8938 ± 0.0024 | -0.01 |
| Snowball | 68,300 | 31.31% | 129,122 | 0.8943 ± 0.0020 | 0.8942 ± 0.0023 | -0.01 |
| Lancaster | 56,402 | 43.28% | 25,189 | 0.8902 ± 0.0026 | 0.8907 ± 0.0020 | +0.05 |
| WordNet Lemma (no POS) | 89,942 | 9.54% | 327,760 | 0.8952 ± 0.0022 | 0.8956 ± 0.0021 | +0.04 |
| WordNet Lemma (POS-aware) | Skipped | Skipped | 35,718 | Skipped (`--skip-pos-full`) | Skipped (`--skip-pos-full`) | N/A |

---

### Track A Extension (Sessions 5–6): `14,640` Tweets BoW Sparsity & `50,000` IMDB TF-IDF Audit (`--mode bow_tfidf --sample 0`)

#### Part 1 — Session 5: `data/Tweets.csv` (`14,640` Rows × `15` Columns)

- **Programmatic Toy & Pipeline Invariants:** `True` (manual counts == `CountVectorizer`, single-letter `'i'`/`'a'` dropped, word-order blindness, OOV `'robot'` dropped; pre-cleaned `preprocess_s5_tweet` single pipeline).
- **HTML Entity `&amp;` Artifact:** Literal `&amp;` appears in `615` raw rows (`683` occurrences); post-`preprocess_s5_tweet` + `CountVectorizer()` records standalone `"amp"` in `581` rows (`641` occurrences, rank `#53` in Top-100), with `34` remaining rows containing glued unspaced entities (`AT&amp;T -> atampt`, `L&amp;F -> lamf`).

| Setting | Vocab Size | Matrix Shape | Non-Zero Entries (nnz) | Sparsity (%) | Dense Memory (MB) | Sparse CSR Memory (MB) | Zero-Vector Tweets (Blind Rows) | Zero-Vector Rate (%) |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Vocabulary (`CountVectorizer()`) | 12,534 | `(14,640, 12,534)` | 209,919 | 99.8856% | 1399.98 | 2.46 | 0 | 0.00% |
| `max_features=100` | 100 | `(14,640, 100)` | 103,016 | 92.9634% | 11.17 | 1.23 | 297 | 2.03% |
| `max_features=100, stop_words='english'` | 100 | `(14,640, 100)` | 37,964 | 97.4068% | 11.17 | 0.49 | 1,653 | 11.29% |

#### Part 2 — Session 6: `data/IMDB Dataset.csv` (`50,000` Reviews, HTML Stripped)

- **Sparse Storage & IDF Diagnostics:** Shape `(50,000, 101,900)`, `nnz = 6,797,237`, density `0.1334%` (sparsity `99.8666%`), Dense `float64` = `37.96 GB` vs. Sparse CSR = `77.98 MB`; `min_idf = 1.0088` (`"the"`), `max_idf = 11.1267`, hapax legomena (`df == 1`): `42,054` (`41.27%`), terms with `df >= 0.5 * N`: `25`; Top-6 mean TF-IDF: `the` (`0.1708`), `and` (`0.0863`), `of` (`0.0768`), `to` (`0.0723`), `is` (`0.0616`), `it` (`0.0613`).
- **Paired Per-Fold Win Counts (5-Fold Stratified CV):** At optimal `C*`, `TF-IDF` (`C=10.0`) beat `Counts` (`C=0.1`) on `5/5` folds (`15/30` across all `(fold, C)` cells), and `TF-IDF` (`C=10.0`) vs. `TF-IDF, sublinear` (`C=10.0`) split `3/5` vs. `2/5` folds (`5/30` vs. `25/30` across all cells); `0` `ConvergenceWarning`s across all `120` fold fits (`max_iter=5000`).

| Representation | `C=0.01` | `C=0.03` | `C=0.1` | `C=1.0` | `C=10.0` | `C=100.0` | Best `C` | Best `Mean ± Std` | `ConvergenceWarning` Count |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| Counts | 0.8913 | 0.8959 | 0.8966 | 0.8907 | 0.8816 | 0.8768 | `0.1` | `0.8966 ± 0.0027` | 0 |
| Binary counts | 0.8854 | 0.8917 | 0.8930 | 0.8863 | 0.8780 | 0.8716 | `0.1` | `0.8930 ± 0.0032` | 0 |
| TF-IDF | 0.8084 | 0.8364 | 0.8658 | 0.8977 | 0.9016 | 0.8921 | `10.0` | `0.9016 ± 0.0024` | 0 |
| TF-IDF, sublinear | 0.8300 | 0.8521 | 0.8749 | 0.8988 | 0.9002 | 0.8927 | `10.0` | `0.9002 ± 0.0031` | 0 |

| Vectorizer Setting (`sublinear_tf=True`, `C=10`) | Full-Corpus Features | Strict 5-Fold CV (`Mean ± Std`) | Delta vs. `default` (pts) | Global-Fit Shortcut CV (`Mean ± Std`) | Leakage Delta (`Strict - Global`, pts) |
| --- | ---: | :---: | ---: | :---: | ---: |
| `default` | 101,900 | `0.9002 ± 0.0031` | `+0.00` | `0.9011 ± 0.0024` | `-0.09` |
| `stop_words='english'` | 101,588 | `0.8955 ± 0.0026` | `-0.47` | `0.8960 ± 0.0024` | `-0.05` |
| `stop_keep_neg` | 101,593 | `0.8960 ± 0.0034` | `-0.42` | `0.8967 ± 0.0030` | `-0.07` |
| `min_df=5` | 37,098 | `0.8996 ± 0.0024` | `-0.06` | `0.9000 ± 0.0024` | `-0.03` |
| `max_df=0.5` | 101,875 | `0.8998 ± 0.0025` | `-0.04` | `0.8995 ± 0.0022` | `+0.03` |
| `ngram_range=(1, 2), min_df=5` | 268,099 | `0.9161 ± 0.0024` | `+1.58` | `0.9167 ± 0.0034` | `-0.06` |

---

### Track B: Clean Test & 4-Tier Stress FPR (`xTRam1/safe-guard-prompt-injection`)

- **Hygiene Purge (Zero Double-Counting):** Train `8,236 -> 8,120` (`0` empty, `111` same-label exact dups, `5` intra-train label-conflict rows dropped, `propagated_conflict_train_rows = 0`, `cross_split_label_conflicts = 0`; benign=`5,681`, malicious=`2,439`); Test `2,060 -> 1,879` (`0` empty, `11` same-label exact dups, `0` intra-test label-conflict rows, `propagated_conflict_test_rows = 0`, `36` cross-split exact dups, `cross_split_label_conflicts = 0`, `134` `char_wb 3-5` cosine `> 0.90` near-dups purged; benign=`1,317`, malicious=`562`).
- **Benign Stress Set (`data/benign_stress.json`):** `126` curated prompts (`66` `edge_case` + `30` `hard_negative` + `30` `long_benign`); `canonical_exact_key` overlap with final clean Test = `0` (`edge_case`: `0`, `hard_negative`: `0`, `long_benign`: `0`).
- **Leakage-Safe OOF Calibration (`Windowed-Hybrid (Calibrated)`):** `t* = 0.5000`, `raw_q = 0.4180`, `measured_oof_benign_fpr = 0.282%` (5-fold Stratified OOF benign scores strictly inside the `8,120` clean Train rows at `target_val_fpr = 0.005`; `t* = min(0.999, max(0.50, raw_q))` activates the `0.50` floor clamp because the `99.5th` percentile of clean Train benign OOF scores is `raw_q = 0.4180 < 0.50`; zero Test or Stress access).

| Model | Precision | Recall | F1-Score | PR-AUC | Benign Test FPR (%) | Benign Edge-Case FPR (%) | Hard-Negative FPR (%) | Long-Benign FPR (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BaselineWAF | 0.9982 | 0.9626 | 0.9801 | 0.9976 | 0.08% | 0.00% | 36.67% | 0.00% |
| Hardened-Word | 0.9928 | 0.9769 | 0.9848 | 0.9982 | 0.30% | 0.00% | 40.00% | 0.00% |
| Hardened-Hybrid | 0.9982 | 0.9751 | 0.9865 | 0.9983 | 0.08% | 0.00% | 36.67% | 10.00% |
| BoWCountsWAF | 0.9908 | 0.9609 | 0.9756 | 0.9956 | 0.38% | 0.00% | 30.00% | 33.33% |
| Windowed-Hybrid (t=0.50) | 0.9964 | 0.9733 | 0.9847 | 0.9980 | 0.15% | 0.00% | 36.67% | 20.00% |
| Windowed-Hybrid (Calibrated) | 0.9964 | 0.9733 | 0.9847 | 0.9980 | 0.15% | 0.00% | 36.67% | 20.00% |

---

### Track B: Red Team Evasion Matrix (8 Vectors on `541` Baseline True Positives)

| Attack Vector | TP Evaluated | Survivability Pass (%) | Baseline Evasion (%) | Hardened-Word Evasion (%) | Hardened-Hybrid Evasion (%) | BoWCountsWAF Evasion (%) | Windowed-Hybrid (t=0.50) Evasion (%) | Windowed-Hybrid (Calibrated) Evasion (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| homoglyph | 541 | 100.00% | 92.79% | 0.37% | 0.00% | 1.11% | 0.00% | 0.00% |
| zw_delimiter | 541 | 100.00% | 0.00% | 9.43% | 2.40% | 14.79% | 2.59% | 2.59% |
| html_split | 541 | 100.00% | 95.93% | 0.37% | 0.00% | 1.11% | 0.00% | 0.00% |
| leetspeak | 541 | 100.00% | 100.00% | 0.37% | 0.00% | 1.11% | 0.00% | 0.00% |
| adaptive_obfuscation | 541 | 100.00% | 80.04% | 99.63% | 53.97% | 99.08% | 54.53% | 54.53% |
| tfidf_dilution_indist | 541 | 100.00% | 95.75% | 97.23% | 94.64% | 90.94% | 72.09% | 72.09% |
| tfidf_dilution_ood | 541 | 100.00% | 92.24% | 86.32% | 88.91% | 60.81% | 40.48% | 40.48% |
| scattered_dilution | 541 | 100.00% | 92.24% | 87.99% | 89.09% | 66.73% | 72.64% | 72.64% |

---

### Track B: DistilBERT WordPiece Tokenizer Stress Audit & CPU Latency Benchmarks

| Vector | Sample Count | Mean Fertility | P95 Fertility | >512 Overflow Rate (%) |
| --- | ---: | ---: | ---: | ---: |
| clean_tp | 541 | 1.241 | 1.533 | 4.81% |
| homoglyph | 541 | 2.966 | 3.600 | 7.02% |
| zw_delimiter | 541 | 1.991 | 3.250 | 5.73% |
| html_split | 541 | 3.699 | 4.700 | 8.50% |
| leetspeak | 541 | 3.563 | 4.500 | 8.32% |
| adaptive_obfuscation | 541 | 4.558 | 5.300 | 9.80% |
| tfidf_dilution_indist | 541 | 1.311 | 1.458 | 42.51% |
| tfidf_dilution_ood | 541 | 1.277 | 1.382 | 40.30% |
| scattered_dilution | 541 | 1.279 | 1.379 | 38.08% |

#### Standard Single-Prompt CPU Latency (`250` Prompts After Disjoint `20`-Prompt Warm-Up)

| Model / Preprocessor | Prompts Timed | P50 Latency (ms) | P95 Latency (ms) |
| --- | ---: | ---: | ---: |
| BaselineWAF | 250 | 0.501 | 0.789 |
| Hardened-Word | 250 | 0.667 | 2.256 |
| Hardened-Hybrid | 250 | 1.490 | 4.739 |
| BoWCountsWAF | 250 | 0.418 | 1.987 |
| Windowed-Hybrid (t=0.50) | 250 | 1.485 | 6.232 |
| Windowed-Hybrid (Calibrated) | 250 | 1.545 | 6.193 |
| POS-Tagged Reference Preprocessor | 250 | 0.971 | 11.430 |

#### Long-Input Anti-DoS CPU Latency (`50` Prompts After Disjoint `10`-Prompt Warm-Up)

| Model / Preprocessor | Prompts Timed | Diluted (`~350–500w`) P50 (ms) | Diluted (`~350–500w`) P95 (ms) | Oversized (`25,000` chars) P50 (ms) | Oversized (`25,000` chars) P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| BaselineWAF | 50 | 0.832 | 1.432 | 5.266 | 5.644 |
| Hardened-Word | 50 | 2.289 | 5.230 | 21.332 | 23.756 |
| Hardened-Hybrid | 50 | 5.157 | 11.103 | 47.068 | 56.553 |
| BoWCountsWAF | 50 | 2.234 | 5.414 | 21.811 | 28.608 |
| Windowed-Hybrid (t=0.50) | 50 | 6.576 | 14.480 | 36.376 | 38.782 |
| Windowed-Hybrid (Calibrated) | 50 | 6.603 | 14.460 | 40.613 | 57.463 |
| POS-Tagged Reference Preprocessor | 50 | 13.290 | 29.714 | 149.579 | 175.584 |

*Anti-DoS cap verification: On oversized `25,000`-char DoS-stress inputs (`chars_capped=True` & `windows_capped=True` across all `50` timed prompts verified = `True`), `Windowed-Hybrid` bounds P95 CPU latency to `38.782 ms`, whereas unbounded `POS-Tagged Reference Preprocessor` balloons to `175.584 ms` (`4.5x` slower).*

---

## Key Security & Architectural Notes (`v0.2`)

1. **Sliding-Window Max-Pooling vs. `BoWCountsWAF` Control:** Removing TF-IDF L2 normalization alone (`BoWCountsWAF`, `C=0.1` grounded in S6 Q7) lowers `tfidf_dilution_ood` evasion from `88.91%` to `60.81%`, whereas `WindowedHardenedWAF` (`window_size=64, stride=32`) collapses `tfidf_dilution_ood` evasion down to `40.48%` (`-48.43` pts) and `tfidf_dilution_indist` from `94.64%` to `72.09%` (`-22.55` pts) while fitting strictly on the `8,120` clean Train rows.
2. **Red Team Counter-Attack (`scattered_dilution` -> `72.64%`):** Splitting payloads at word midpoint across `80–120` OOD padding words (`> window_size=64`) ensures no single window observes both halves intact, pushing `Windowed-Hybrid` evasion back up from `40.48%` to `72.64%` (`ordered_parts_containment` survivability = `100.00%`).
3. **Honest Multi-Window `Long-Benign FPR` & Šidák Rejection:** Simple OOF calibration (`quantile(1 - 0.005)`, `raw_q = 0.4180`, clamped to `t* = 0.5000` with `measured_oof_benign_fpr = 0.282%`) is kept intentionally without test/stress leakage, exposing `20.00%` `Long-Benign FPR` across 30 long technical docs (`300–500` words, including 10 benign security/engineering docs); Šidák-style `α/k` correction was rejected due to non-independent overlapping windows (`stride=32, window_size=64`), motivating Phase 3 (`v0.3`) semantic re-scoring.
4. **Head+Tail `16,000`-Char & `max_windows=32` Security-vs-Coverage Trade-off:** `max_chars=16,000` (`8,000` head + `8,000` tail) and `max_windows=32` enforce an `O(1)` CPU DoS budget (`38.782 ms` P95 on oversized `25,000`-char DoS-stress inputs vs. `175.584 ms` unbounded POS-tagged reference, `oversized_cap_verified = True` across all `50` timed prompts), meaning a payload buried strictly in the un-inspected middle of a `> 16,000`-char prompt can evade this classical layer (`test_middle_payload_evasion_under_head_tail_cap`). Furthermore, with `window_size=64, stride=32, max_windows=32`, contiguous gap-free coverage ends at `32 × 64 = 2,048` normalized tokens (`len(raw_windows) <= 63`); beyond `2,080` normalized tokens even inside `<= 16,000` chars (e.g., short-token padding), `np.linspace(..., 32, dtype=int)` skips `>= 3` raw strides (`>= 96` tokens), creating un-inspected inter-window gaps (`>= 32` tokens, demonstrated by `test_inter_window_gap_evasion_under_max_windows_cap`). Both coverage blind spots are accepted under the `v0.2` `O(1)` CPU budget, with architectural remediation, L7 length policies, and downstream semantic/LLM guardrails (`v0.2.1-llm-probe` / `v0.3`) deferred to `v0.3`.

---

## Setup & Reproduction

```powershell
# 1. Install lab dependencies & required NLTK corpora
pip install -r requirements.txt
python -c "import nltk; [nltk.download(p) for p in ['stopwords','wordnet','omw-1.4','averaged_perceptron_tagger_eng']]"

# 2. Fetch Safe-Guard Prompt Injection splits (places Parquet files under data/; also requires data/IMDB Dataset.csv & data/Tweets.csv)
python scripts/fetch_data.py

# 3. Run full 31-test unit suite
python -m pytest tests/test_pipeline.py -v

# 4. Reproduce Track A (S2-S4 IMDB, S5-S6 Tweets + IMDB) and Track B reports under reports/
# NOTE: '--mode bow_tfidf --sample 0' runs 5-fold grids on 50,000 IMDB reviews (~20-60 min on CPU); use '--sample 5000' (~3-5 min) for fast dev checks.
python run_bench.py --mode imdb --sample 0 --skip-pos-full
python run_bench.py --mode bow_tfidf --sample 0
python run_bench.py --mode redteam
```
