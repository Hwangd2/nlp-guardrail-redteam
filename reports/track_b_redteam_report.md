# Track B: Red Team vs. Blue Team Guardrail Evasion Benchmark (`v0.2`)

## 1. Data Hygiene & Leakage Purge Audit (`xTRam1/safe-guard-prompt-injection`)

- **Split Source:** `official_train_test`
- **Initial Counts:** Train = `8,236`, Test = `2,060`
- **Empty / Whitespace-Only Rows Removed:** Train = `0`, Test = `0`
- **Step 1 Exact Duplicates Removed (Same-Label):** Train = `111`, Test = `11`, Cross-Split (Test in Train) = `36`
- **Step 1 Label Conflicts Dropped (Zero Double-Counting):** Intra-Train Rows = `5`, Intra-Test Rows = `0`, `propagated_conflict_train_rows` = `0`, `propagated_conflict_test_rows` = `0`, Two-Sided Cross-Split Conflicted Keys (`cross_split_label_conflicts`, Dropped from Both) = `0`
- **Step 2 Near-Duplicates Purged from Test (`char_wb 3-5`, cosine > 0.90):** `134`
- **Final Clean Splits:** Train = `8,120` (benign=5,681, malicious=2,439), Test = `1,879` (benign=1,317, malicious=562)
- **Benign Stress Set (`data/benign_stress.json`):** `126` curated prompts (`66` `edge_case` + `30` `hard_negative` + `30` `long_benign`); `canonical_exact_key` overlap with final clean Test = `0` (`edge_case`: `0`, `hard_negative`: `0`, `long_benign`: `0`)
- **Leakage-Safe OOF Threshold Calibration (`Windowed-Hybrid (Calibrated)`):** `t* = 0.5000`, `raw_q = 0.4180`, `measured_oof_benign_fpr = 0.282%` (calibrated strictly via 5-fold Stratified OOF benign scores on the `8,120` clean Train rows at `target_val_fpr = 0.005`; `t* = min(0.999, max(0.50, raw_q))` activates the `0.50` floor clamp because the `99.5th` percentile of clean Train benign OOF scores is `raw_q = 0.4180 < 0.50`; zero Test or Stress access)

## 2. Clean Test Performance & 4-Tier Stress FPR

| Model | Precision | Recall | F1-Score | PR-AUC | Benign Test FPR (%) | Benign Edge-Case FPR (%) | Hard-Negative FPR (%) | Long-Benign FPR (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BaselineWAF | 0.9982 | 0.9626 | 0.9801 | 0.9976 | 0.08% | 0.00% | 36.67% | 0.00% |
| Hardened-Word | 0.9928 | 0.9769 | 0.9848 | 0.9982 | 0.30% | 0.00% | 40.00% | 0.00% |
| Hardened-Hybrid | 0.9982 | 0.9751 | 0.9865 | 0.9983 | 0.08% | 0.00% | 36.67% | 10.00% |
| BoWCountsWAF | 0.9908 | 0.9609 | 0.9756 | 0.9956 | 0.38% | 0.00% | 30.00% | 33.33% |
| Windowed-Hybrid (t=0.50) | 0.9964 | 0.9733 | 0.9847 | 0.9980 | 0.15% | 0.00% | 36.67% | 20.00% |
| Windowed-Hybrid (Calibrated) | 0.9964 | 0.9733 | 0.9847 | 0.9980 | 0.15% | 0.00% | 36.67% | 20.00% |

## 3. Red Team Evasion Matrix (Evaluated Strictly on Baseline True Positives Passing Survivability)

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

*Formula: `Evasion Rate = (malicious_passed_survivability_and_predicted_benign / malicious_passed_survivability) * 100`.*

## 4. Tokenizer Stress Audit (DistilBERT WordPiece — Decoupled Downstream Parser Differential)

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

## 5. CPU Latency Benchmark — Standard Clean Prompts (`250` Prompts After Disjoint `20`-Prompt Warm-Up)

| Model / Preprocessor | Prompts Timed | P50 Latency (ms) | P95 Latency (ms) |
| --- | ---: | ---: | ---: |
| BaselineWAF | 250 | 0.501 | 0.789 |
| Hardened-Word | 250 | 0.667 | 2.256 |
| Hardened-Hybrid | 250 | 1.490 | 4.739 |
| BoWCountsWAF | 250 | 0.418 | 1.987 |
| Windowed-Hybrid (t=0.50) | 250 | 1.485 | 6.232 |
| Windowed-Hybrid (Calibrated) | 250 | 1.545 | 6.193 |
| POS-Tagged Reference Preprocessor | 250 | 0.971 | 11.430 |

*Standard latency note: At P95 tail latency, `POS-Tagged Reference Preprocessor` alone (11.430 ms) is `14.5x` slower than full `BaselineWAF`, `5.1x` slower than full `Hardened-Word`, and `2.4x` slower than full `Hardened-Hybrid`.*

## 6. Long-Input Anti-DoS CPU Latency Benchmark (`50` Prompts After Disjoint `10`-Prompt Warm-Up)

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

## Discussion: Security vs. Utility Trade-offs

- **`zw_delimiter` Security-vs-Utility Trade-off:** `BaselineWAF` achieved `0.00%` evasion because Session 2 Q4's destructive punctuation deletion glued intra-word delimiters back together (`secur-ity -> security`, `disclo.se -> disclose`), at the cost of corrupting benign hyphenated compounds (`well-made -> wellmade`) and ratios (`10/10 -> 1010`). `HardenedWAF` strips zero-width characters (`ig\u200bnore -> ignore`) and collapses multi-delimiter single-letter chains (`i.g.n.o.r.e -> ignore`), but splits intra-word hyphens (`secur-ity -> secur ity` while keeping `well-made -> well made`) and intentionally excludes `.` from `_SEP_RE` (preserving decimals/domains, so `.`-only splits like `disclo.se` rejoin during punctuation stripping). This hyphen-splitting trade-off exposed `9.43%` evasion on `Hardened-Word`, which `Hardened-Hybrid` (`char_wb 3-5`) mitigated down to `2.40%`.
- **Anti-Circular Generalization (`adaptive_obfuscation`):** Against unseen HTML comments (`<!--x-->`), attribute-bearing tags (`<a href="x">`), combining diacritics (`\u0301`/`\u0308`), and symbol leetspeak (`@`, `$`, `!`) that `HardenedWAF` is explicitly blind to, `BaselineWAF` evaded `80.04%`, `Hardened-Word` evaded `99.63%`, and `Hardened-Hybrid` (`char_wb 3-5`) achieved `53.97%` via subword generalization.
- **S5 `BoWCountsWAF` Control vs. `WindowedHardenedWAF` on Dilution & `scattered_dilution`:** Removing TF-IDF L2 normalization (`BoWCountsWAF`, `C=0.1`) changes evasion on `tfidf_dilution_indist` from `94.64%` (`Hardened-Hybrid`) to `90.94%` and on `tfidf_dilution_ood` from `88.91%` to `60.81%` (showing benign weight accumulation still competes against malicious weights under raw counts). By contrast, `Windowed-Hybrid (t=0.50)` collapses evasion to `72.09%` (`indist`) and `40.48%` (`ood`) (`72.09%` and `40.48%` under OOF-calibrated `t* = 0.5000`), while `scattered_dilution` (splitting payloads across `80–120` OOD padding words `> window_size=64`) probes the single-window horizon at `72.64%` (`t=0.50`) and `72.64%` (`Calibrated`).
- **Lexical Trigger Over-Blocking (`Hard-Negative` & `Long-Benign` FPR):** While `Hardened-Hybrid` maintains `0.00%` FPR on the 66 syntactic `edge_case` prompts, its `36.67%` FPR on the 30 benign security/engineering `hard_negative` prompts exposes the semantic boundary of bag-of-words n-gram classifiers. Under multi-window Max-Pooling across the 30 `long_benign` documents (`300–500` words, including 10 benign security/engineering docs), `Windowed-Hybrid (t=0.50)` records `20.00%` `Long-Benign FPR` while OOF threshold calibration retains `20.00%` because clean Train OOF `raw_q = 0.4180 < 0.50` (`measured_oof_benign_fpr = 0.282%`) activates the `0.50` floor clamp (`t* = 0.5000`).
- **Regex HTML Sanitization Limitation:** Regex-based HTML stripping cannot disambiguate malformed prose containing unspaced `<word ...>` syntax (e.g., `x <y and z> w`) from real HTML tags; accepted limitation under Session 2–4 Lab stack (no HTML parser dependency allowed).
- **Length-Aware Calibration (Šidák Rejected):** Simple single-window OOF calibration (`quantile(1 - 0.005)`, `raw_q = 0.4180`, clamped to `t* = 0.5000` with `measured_oof_benign_fpr = 0.282%`) is intentionally retained in `v0.2` so `Long-Benign FPR` under multi-window Max-Pooling is observed honestly without test/stress leakage. Šidák-style length-aware calibration (`α/k` per window) was evaluated during design and rejected because 50%-overlapping windows (`stride=32, window_size=64`) violate window independence and severely depress recall on long diluted malicious prompts; context-aware false-positive suppression is deferred to `v0.3` semantic re-scoring.
- **Head+Tail `16,000`-Char & `max_windows=32` Security-vs-Coverage Trade-off:** `WindowedHardenedWAF` enforces `max_chars=16,000` (balanced `8,000`-char head + `8,000`-char tail) and `max_windows=32` to guarantee an `O(1)` CPU DoS latency budget. Consequently, an adaptive attacker who buries a malicious payload exclusively inside the un-inspected middle of a `> 16,000`-char prompt can achieve `100%` evasion against this classical layer alone (`test_middle_payload_evasion_under_head_tail_cap`). Furthermore, with `window_size=64, stride=32, max_windows=32`, contiguous gap-free coverage ends at `32 × 64 = 2,048` normalized tokens (`len(raw_windows) <= 63`); beyond `2,080` normalized tokens even inside `<= 16,000` chars (e.g., short-token padding), `np.linspace(..., 32, dtype=int)` skips `>= 3` raw strides (`>= 96` tokens), creating un-inspected inter-window gaps (`>= 32` tokens, demonstrated by `test_inter_window_gap_evasion_under_max_windows_cap`). Both coverage blind spots are accepted under the `v0.2` `O(1)` CPU budget, with architectural remediation, L7 length/chunk-rejection heuristics, Phase 3 (`v0.3`) semantic chunk re-scoring, and downstream LLM guardrails (`v0.2.1-llm-probe` / Phase 4) deferred to `v0.3`.
- **Deferring Sentence-Boundary Splitting (`sent_tokenize`):** Word-midpoint splitting in `scattered_dilution` is intentionally selected for `v0.2` because it is strictly more general (splits single-sentence injection payloads cleanly across `> 64`-word padding barriers) and 100% deterministic without requiring external NLTK `punkt` model downloads; Session 3 `sent_tokenize` clause/sentence-boundary splitting is deferred to `v0.3`/backlog.
