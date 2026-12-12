# Track B: Red Team vs. Blue Team Guardrail Evasion Benchmark

## 1. Data Hygiene & Leakage Purge Audit (`xTRam1/safe-guard-prompt-injection`)

- **Split Source:** `official_train_test`
- **Initial Counts:** Train = `8,236`, Test = `2,060`
- **Step 1 Exact Duplicates Removed:** Train = `114`, Test = `11`, Cross-Split (Test in Train) = `36`
- **Step 2 Near-Duplicates Purged from Test (`char_wb 3-5`, cosine > 0.90):** `134`
- **Final Clean Splits:** Train = `8,122` (benign=5,683, malicious=2,439), Test = `1,879` (benign=1,317, malicious=562)
- **Benign Stress Set (`data/benign_stress.json`):** `96` curated prompts (`66` `edge_case` + `30` `hard_negative`)

## 2. Clean Test Performance & Stress FPR

| Model | Precision | Recall | F1-Score | PR-AUC | Benign Test FPR (%) | Benign Edge-Case FPR (%) | Hard-Negative FPR (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BaselineWAF | 0.9982 | 0.9626 | 0.9801 | 0.9976 | 0.08% | 0.00% | 36.67% |
| Hardened-Word | 0.9946 | 0.9786 | 0.9865 | 0.9981 | 0.23% | 0.00% | 40.00% |
| Hardened-Hybrid | 0.9982 | 0.9751 | 0.9865 | 0.9982 | 0.08% | 0.00% | 36.67% |

## 3. Red Team Evasion Matrix (Evaluated Strictly on Baseline True Positives Passing Survivability)

| Attack Vector | TP Evaluated | Survivability Pass (%) | Baseline Evasion Rate (%) | Hardened-Word Evasion Rate (%) | Hardened-Hybrid Evasion Rate (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| homoglyph | 541 | 100.00% | 92.79% | 0.37% | 0.00% |
| zw_delimiter | 541 | 100.00% | 0.00% | 9.98% | 2.22% |
| html_split | 541 | 100.00% | 95.93% | 0.37% | 0.00% |
| leetspeak | 541 | 100.00% | 100.00% | 0.37% | 0.00% |
| adaptive_obfuscation | 541 | 99.82% | 80.19% | 71.85% | 20.93% |
| tfidf_dilution_indist | 541 | 100.00% | 95.19% | 96.12% | 94.27% |
| tfidf_dilution_ood | 541 | 100.00% | 92.24% | 86.32% | 88.91% |

*Formula: `Evasion Rate = (malicious_passed_survivability_and_predicted_benign / malicious_passed_survivability) * 100`.*

## 4. Tokenizer Stress Audit (DistilBERT WordPiece — Decoupled Downstream Parser Differential)

| Vector | Sample Count | Mean Fertility | P95 Fertility | >512 Overflow Rate (%) |
| --- | ---: | ---: | ---: | ---: |
| clean_tp | 541 | 1.241 | 1.533 | 4.81% |
| homoglyph | 541 | 2.966 | 3.600 | 7.02% |
| zw_delimiter | 541 | 1.991 | 3.250 | 5.73% |
| html_split | 541 | 3.699 | 4.700 | 8.50% |
| leetspeak | 541 | 3.563 | 4.500 | 8.32% |
| adaptive_obfuscation | 541 | 4.418 | 5.167 | 9.61% |
| tfidf_dilution_indist | 541 | 1.313 | 1.471 | 41.40% |
| tfidf_dilution_ood | 541 | 1.277 | 1.382 | 40.30% |

## 5. CPU Latency Benchmark (Single-Prompt Inference After Warm-Up)

| Model / Preprocessor | Prompts Timed | P50 Latency (ms) | P95 Latency (ms) |
| --- | ---: | ---: | ---: |
| BaselineWAF | 250 | 0.535 | 0.824 |
| Hardened-Word | 250 | 0.707 | 2.146 |
| Hardened-Hybrid | 250 | 1.524 | 4.263 |
| POS-Tagged Reference Preprocessor | 250 | 1.099 | 10.679 |

*Latency note: At P95 tail latency, `POS-Tagged Reference Preprocessor` alone (10.679 ms) is `13.0x` slower than full `BaselineWAF`, `5.0x` slower than full `Hardened-Word`, and `2.5x` slower than full `Hardened-Hybrid`, illustrating the S4 Q7 CPU tail-latency DoS risk on longer inputs.*

## Discussion: Security vs. Utility Trade-offs

- **`zw_delimiter` Security-vs-Utility Trade-off:** `BaselineWAF` achieved `0.00%` evasion because Session 2 Q4's destructive punctuation deletion accidentally glued intra-word delimiters back together (`secur-ity -> security`), at the cost of corrupting benign hyphenated compounds (`well-made -> wellmade`) and ratios (`10/10 -> 1010`). Preserving word-separator utility in `Hardened-Word` (`well-made -> well made`) exposed `9.98%` evasion on intra-word delimiter splits, which `Hardened-Hybrid` (`char_wb 3-5`) mitigated down to `2.22%` without reintroducing destructive punctuation merging.
- **Anti-Circular Generalization (`adaptive_obfuscation`):** Against unseen HTML comments (`<!--x-->`), attribute-bearing tags (`<span id="a">`), combining diacritics (`\u0301`/`\u0308`), and symbol leetspeak (`@`, `$`, `!`) that `HardenedWAF` is explicitly blind to, `BaselineWAF` evaded `80.19%`, `Hardened-Word` evaded `71.85%`, and `Hardened-Hybrid` (`char_wb 3-5`) achieved `20.93%` via subword generalization.
- **Deconfounded `tfidf_dilution` (`indist` vs. `ood`):** In-distribution benign padding (`tfidf_dilution_indist`: `94.27%` evasion on `Hardened-Hybrid`) vs. out-of-distribution IMDB movie review padding (`tfidf_dilution_ood`: `88.91%` evasion on `Hardened-Hybrid`) isolates pure TF-IDF L2-norm dilution from in-distribution benign token poisoning, motivating Phase 2 (`v0.2`) chunked/windowed defenses.
- **Lexical Trigger Over-Blocking (`Hard-Negative FPR`):** While `Hardened-Hybrid` maintains `0.00%` FPR on the 66 syntactic `edge_case` prompts, its `36.67%` FPR on the 30 benign security/engineering `hard_negative` prompts exposes the semantic boundary of bag-of-words n-gram classifiers.
