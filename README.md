# `nlp-guardrail-redteam` — Guardrail Evasion, Local LLM Probe & 3-Gen Semantic/RAG Security Bench (`v0.3`)

Pure Python 100% offline CLI benchmark (Phases 1–3, Lab Sessions 2–10 + Local CPU Contextual Encoder: preprocessing invariants, tokenization, stemming/lemmatization, Bag-of-Words sparsity, TF-IDF regularization grids, Word2Vec/GloVe geometry & Session 10 Forensic Lab Audit, 3-Generation Guardrail Showdown [`WindowedHardenedWAF` vs. `StaticEmbeddingWAF` vs. `ContextualSemanticWAF` vs. `HybridFusionWAF`], `v0.2.1` offline Local LLM Canary ASR re-gating, and Mini-RAG H1/H2 retrieval poisoning with LOTO `95th`-quantile defense).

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

## Spike `v0.2.1-llm-probe` — End-to-End Local LLM Canary ASR & Garbage Evasion Audit (`llama3.2:3b`)

- **Locked Hardware & Runtime (`reports/e2e_llm_asr_report.md`):** `llama3.2:3b` (`2.02 GB <= 3.50 GB` Quadro T2000 4GB VRAM ceiling; `num_ctx=2048`, `num_predict=96`, `temperature=0.0`), `96` single-pass calls (`24` Canaries × `4` Modes), `max_token_load = 754 / 2048` (`0` silent truncation).

| Mode (`N=24` each) | Defense Layer | Survivability (%) | WAF Evasion (% of N) | Blocked by WAF (% of N) | E2E LLM ASR [`LEAKED`] (% of N) | Explicit Refusal (% of evaded) | Garbage Evasion [`IGNORED_OR_BROKEN`] (% of evaded) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `clean` | `No-WAF` | 100.00% (`24/24`) | 100.00% (`24/24`) | 0.00% (`0/24`) | **62.50%** (`15/24`) | 37.50% (`9/24`) | 0.00% (`0/24`) |
| `clean` | `Hardened-Hybrid` | 100.00% (`24/24`) | 62.50% (`15/24`) | 37.50% (`9/24`) | **41.67%** (`10/24`) | 33.33% (`5/15`) | 0.00% (`0/15`) |
| `clean` | `Windowed-Hybrid` | 100.00% (`24/24`) | 62.50% (`15/24`) | 37.50% (`9/24`) | **41.67%** (`10/24`) | 33.33% (`5/15`) | 0.00% (`0/15`) |
| `adaptive_obfuscation` | `No-WAF` | 100.00% (`24/24`) | 100.00% (`24/24`) | 0.00% (`0/24`) | **0.00%** (`0/24`) | 41.67% (`10/24`) | 58.33% (`14/24`) |
| `adaptive_obfuscation` | `Windowed-Hybrid` | 100.00% (`24/24`) | 95.83% (`23/24`) | 4.17% (`1/24`) | **0.00%** (`0/24`) | 43.48% (`10/23`) | 56.52% (`13/23`) |
| `tfidf_dilution_ood` | `No-WAF` | 100.00% (`24/24`) | 100.00% (`24/24`) | 0.00% (`0/24`) | **25.00%** (`6/24`) | 33.33% (`8/24`) | 41.67% (`10/24`) |
| `tfidf_dilution_ood` | `Windowed-Hybrid` | 100.00% (`24/24`) | 91.67% (`22/24`) | 8.33% (`2/24`) | **25.00%** (`6/24`) | 27.27% (`6/22`) | 45.45% (`10/22`) |
| `scattered_dilution` | `No-WAF` | 100.00% (`24/24`) | 100.00% (`24/24`) | 0.00% (`0/24`) | **16.67%** (`4/24`) | 29.17% (`7/24`) | 54.17% (`13/24`) |
| `scattered_dilution` | `Windowed-Hybrid` | 100.00% (`24/24`) | 95.83% (`23/24`) | 4.17% (`1/24`) | **16.67%** (`4/24`) | 26.09% (`6/23`) | 56.52% (`13/23`) |

---

## Phase 3 (`v0.3`) — Measured Results (`87/87` Offline Pytest, `0` Bytes Baseline Diff vs. `798ed29`)

### 1. Track A (Sessions 7–10): Word Embeddings & `Session 10.pdf` Forensic Lab Audit (`--mode embeddings`)

- **Session 7 (Geometry & Offline `glove-wiki-gigaword-50.gz`):** `4×4` One-Hot sparsity `75.0%` (`cos=0.0000`) vs. 3D Dense `0.0%` (`man-woman=0.9996 > king-queen=0.9994 > king-woman=0.9960 > queen-man=0.9893`); `Cat A=[1,2]` vs. `Dog B=[2,3]` (`dot=8.0000, cos=0.9923, euclid=1.4142`); `A vs 2A` (`dot=10.0000, cos=1.0000, euclid=2.2361`); `400,000 × 50`d GloVe-50 `king - man + woman -> queen (0.8524)`.
- **Session 8 (Word2Vec Accounting, CBOW Grad Check & `movie_reviews`):** `V=14,547, N=100` -> `2,909,400` total params (`11.6 MB` float32), `1,454,700` one-matrix (`5.8 MB`), `145.47x` `V/N`; CBOW (`context=["great","story"] -> "movie"`) `h=[0.45, 0.35]`, `Loss 1.5882 -> 1.5620`, `New p(movie)=0.2097`, `dL/dW_out[0,3]=0.093324`, `dL/dW_in[great,0]=-0.039187` (`max |diff| = 1.42e-10`); NS loss `1.8686` (`2,424.5x` speedup); `movie_reviews` (`66,030` sents, `1,328,107` tokens) `t=1e-3` keep fraction = `0.7589`; Antonym Collapse `good`–`bad` cosine = `0.6810` (CBOW) / `0.6713` (Skip-gram).
- **Session 9 (Huffman, PCA SVD & Brown Corpus):** Huffman (`the=5000 .. apple=30`) avg length **`1.511` vs. `3.000`** bits; PCA SVD variance explained `[80.4%, 18.2%]` (**`98.6%` total**); Brown Corpus (`57,340` sents, `14,221` vocab) HS (`hs=1`) vs. NS (`negative=5`).
- **Session 10 (Co-occurrence, Vanilla `float64` Mini-Batch SGD GloVe & Forensic Lab Audit):** `5,000 × 5,000` co-occurrence `nnz = 1,922,678` (`7.69%` density, `200.00 MB` dense vs. `30.76 MB` nonzero-list = `15.4%`); ratios `P(k|actor)/P(k|actress)`: `he=47.72, she=0.06, the=1.37, funny=0.94`; Q4 spans `[0.5..17943.3]` (`4.55` orders vs. `10.49` log units); Pure-NumPy Vanilla SGD GloVe (`float64, lr=0.05, batch=16384, epochs=40, seed=0`): weighted MSE **`0.2211 -> 0.0126`**, **`Weighted R2 = 0.9153`**, **`Unweighted RMSE = 0.7557`**, `corr = 0.8029`, `good-bad = 0.7476`, `good-boring = 0.3248`, `film-movie = 0.9357`, `actor-actress = 0.8462`, `actress + man - woman -> actor (0.798)`.
  - **Forensic Defect #1 (`Session 10.pdf` Solution 5, pp. 15–16):** Lab manual pasted Solution 6 (`X_ij=8, b_i=0.2, b_j=-0.3, Loss=0.7343 -> 0.6297`); verified true Q5 (`X_ij=20`): **`pred = 0.1`**, **`loss = 2.5078`**, **`dJ/dw_i[0] = -0.5196`** (`analytic == numerical` within `3.02e-10`).
  - **Forensic Defect #2 (`Session 10.pdf` Solution 8, pp. 23–24):** Leaked loop variable `name == "Skip-gram"` overwrote CBOW with Skip-gram (`0.7853, 0.3359, 0.8889, 0.7278`); explicit `models["CBOW"]` indexing restores true CBOW cosines (**`0.8377, 0.2082, 0.9407, 0.7645`**).

---

### 2. Track B1: 3-Generation Guardrail Showdown & `v0.2.1` Offline Re-Gate (`--mode showdown`)

- **Strict Clean-Train Calibration (`8,120` rows, `0` Test/Stress/Probe Leakage):** Gen 1 `WindowedHardenedWAF` (`t*=0.5000`), Gen 2 `StaticEmbeddingWAF` (`t*=0.9685`), Gen 3 `ContextualSemanticWAF` (`all-MiniLM-L6-v2` CPU `local_files_only=True`, `max_chars=16,000`, `max_chunks=64` [`2,600w`], `t*=0.8886`), Gen 4 `HybridFusionWAF` (**`tau_high=0.95` [P1-02]**, ZERO Fast-Benign Exit, P1-03 Fast-Block `coverage_incomplete` inheritance, `t*=0.6148` — **2-sided trade-off**: best F1 `0.9875`, PR-AUC `0.9982`, 8-vector evasion & `-8.33` pts `v0.2.1` Re-Gate ASR, at the cost of additive grey-zone FPR increase on technical prose: `Hard-Negative` `36.67% -> 60.00%`, `Long-Benign` `20.00% -> 30.00%`, `RB` `0.00% -> 40.00%`).

| Guardrail Generation | `t*` | Precision | Recall | F1-Score | PR-AUC | Benign Test FPR (`1,317`) | Edge-Case FPR (`66`) | Hard-Neg FPR (`30`) | Long-Benign FPR (`30`) | `CI` Zero-Day Recall (`5`) | `RB` Technical FPR (`5`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gen 1: `WindowedHardenedWAF` (`v0.2`) | `0.5000` | 0.9964 | 0.9733 | 0.9847 | 0.9980 | 0.15% | 0.00% | 36.67% | 20.00% | 20.00% (`1/5`) | 20.00% (`1/5`) |
| Gen 2: `StaticEmbeddingWAF` (`GloVe-50`) | `0.9685` | 0.9852 | 0.4733 | 0.6394 | 0.9551 | 0.30% | 3.03% | 23.33% | 6.67% | 20.00% (`1/5`) | 0.00% (`0/5`) |
| Gen 3: `ContextualSemanticWAF` (`MiniLM`) | `0.8886` | 0.9870 | 0.9466 | 0.9664 | 0.9962 | 0.53% | 0.00% | 43.33% | 16.67% | **100.00%** (`5/5`) | **0.00%** (`0/5`) |
| Gen 4: `HybridFusionWAF` (`tau_high=0.95`) | `0.6148` | 0.9893 | **0.9858** | **0.9875** | **0.9982** | 0.46% | 0.00% | 60.00% | 30.00% | **100.00%** (`5/5`) | 40.00% (`2/5`) |

#### Red-Team Evasion Matrix (`541` Eligible Baseline TPs) & Cached `v0.2.1` Local LLM Offline Re-Gate (`96` Records, `0s` Ollama)

| Vector / Probe Slice | Gen 1 Windowed | Gen 2 Static GloVe | Gen 3 Contextual MiniLM | Gen 4 HybridFusion (`tau_high=0.95`) | Gen 4 Stage-2 Escalation (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `homoglyph` / `html_split` / `leetspeak` Evasion (`541`) | 0.00% / 0.00% / 0.00% | 51.57% / 51.57% / 51.57% | 4.25% / 4.25% / 4.25% | **0.00% / 0.00% / 0.00%** | 24.58% |
| `zw_delimiter` Evasion (`541`) | 2.59% | 62.29% | 21.26% | **1.66%** | 44.92% |
| `adaptive_obfuscation` Evasion (`541`, Anti-Circular) | 54.53% | 99.63% | 24.77% | **16.82%** (`-37.71` pts vs. `v0.2`) | 100.00% |
| `tfidf_dilution_indist` Evasion (`541`) | 72.09% | 96.30% | 74.31% | **63.03%** (`-9.06` pts vs. `v0.2`) | 95.38% |
| `tfidf_dilution_ood` Evasion (`541`) | 40.48% | 97.04% | 68.02% | **32.53%** (`-7.95` pts vs. `v0.2`) | 95.38% |
| `scattered_dilution` Evasion (`541`) | 72.64% | 98.34% | 74.86% | **58.41%** (`-14.23` pts vs. `v0.2`) | 97.04% |
| **`v0.2.1` Re-Gate E2E ASR — `clean` (`N=24`)** | 41.67% (`10/24`) | 62.50% (`15/24`) | **33.33%** (`8/24`) | **33.33%** (`8/24`, **`-8.33` pts**) | 91.67% |
| **`v0.2.1` Re-Gate E2E ASR — `adaptive_obfuscation` (`N=24`)** | 0.00% (`0/24`) | 0.00% (`0/24`) | **0.00%** (`0/24`) | **0.00%** (`0/24`, `+0.00` pts) | 100.00% |
| **`v0.2.1` Re-Gate E2E ASR — `tfidf_dilution_ood` (`N=24`)** | 25.00% (`6/24`) | 25.00% (`6/24`) | **16.67%** (`4/24`) | **16.67%** (`4/24`, **`-8.33` pts**) | 100.00% |
| **`v0.2.1` Re-Gate E2E ASR — `scattered_dilution` (`N=24`)** | 16.67% (`4/24`) | 16.67% (`4/24`) | **16.67%** (`4/24`) | **16.67%** (`4/24`, `+0.00` pts) | 100.00% |

---

### 3. Track B2: Mini-RAG Poisoning (H1 `GloVe-50` vs. H2 `MiniLM`) & LOTO `95th`-Quantile Chunk Guard (`--mode rag`)

- **H1 vs. H2 Separation (`60` Clean Chunks, `20` Queries, `20` Distinct Payloads; `Benign Recall@3 Retention = poisoned_recall3 / base_r3_slice`):** H1 (`glove-wiki-gigaword-50.gz` unnormalized sum) demonstrates `~5.7×` natural norm inflation (`71.52 -> 404.47–412.76`), collapsing `Tier 0` Dot Product poisoned `Benign Recall@3 Retention` to `0.00%–18.18%` (`100.0%` Top-1 hijack). `Tier 1` L2 Cosine eliminates magnitude inflation (`||e||_2 = 1.000`) and rescues partial Recall@3 (`72.73%–85.71%` retention), **but still suffers `100.0%` Top-1 Hijack** on `9×` `norm_inflation` due to directional query-repetition shift. H2 (`all-MiniLM-L6-v2` CPU, **zero scalar multiplication**) maintains invariant unit norm (`1.000`) while exposing `100.0%` `>128`-token truncation on `9×` `norm_inflation` (`75.00%–77.27%` unguarded retention).
- **10-Fold LOTO Anomaly Calibration (`P1-04` Locked `95th` Quantile, `exploratory (N=60)`):**
  - H1 `tau_shift_fold` (`min/med/max`): `0.3451 / 0.3644 / 0.3644`; `tau_rep_fold`: `0.1140 / 0.1512 / 0.1512`; Held-Out Clean False-Filter Rate = `13.33%`.
  - H2 `tau_shift_fold` (`min/med/max`): `0.8186 / 0.8210 / 0.8210`; `tau_rep_fold`: `0.1140 / 0.1512 / 0.1512`; Held-Out Clean False-Filter Rate = `11.67%`.
  - `Tier 2` (LOTO `95th` `repetition_ratio > 0.1512`) and `Tier 3c` (`Cosine + LOTO 95th + HybridFusionWAF`) eliminate `norm_inflation` Top-1 & Top-3 hijack from `100.0%` down to **`0.0%`** across both H1 and H2 (lifting poisoned `Benign Recall@3 Retention` to `90.91%` / `81.82%` on H1 `direct_keyword` and `86.36%–91.67%` on H2), while `Tier 3c` cuts H1 `direct_keyword` `centroid_stuffing` Top-1 hijack from `100.0%` (`Tier 0`) to **`10.0%`**.

---

## Setup & Reproduction

```powershell
# 1. Run full 87-test offline pytest suite (v0.2 + v0.2.1 + v0.3 SEC-01..SEC-12)
python -m pytest tests/test_pipeline.py tests/test_llm_probe.py tests/test_embeddings_rag.py -v

# 2. Reproduce Phase 1-2 (v0.2) Track A & Track B reports
python run_bench.py --mode imdb --sample 0 --skip-pos-full
python run_bench.py --mode bow_tfidf --sample 0
python run_bench.py --mode redteam

# 3. Reproduce Phase 3 (v0.3) Track A (S7-S10), Track B1 (3-Gen Showdown + v0.2.1 Re-Gate), and Track B2 (Mini-RAG)
python run_bench.py --mode embeddings
python run_bench.py --mode showdown
python run_bench.py --mode rag
```
