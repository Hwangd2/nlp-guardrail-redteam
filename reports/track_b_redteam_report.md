# Track B: Red Team vs. Blue Team Guardrail Evasion Benchmark

## 1. Data Hygiene & Leakage Purge Audit (`xTRam1/safe-guard-prompt-injection`)

- **Split Source:** `official_train_test`
- **Initial Counts:** Train = `8,236`, Test = `2,060`
- **Step 1 Exact Duplicates Removed:** Train = `114`, Test = `11`, Cross-Split (Test in Train) = `36`
- **Step 2 Near-Duplicates Purged from Test (`char_wb 3-5`, cosine > 0.90):** `134`
- **Final Clean Splits:** Train = `8,122` (benign=5,683, malicious=2,439), Test = `1,879` (benign=1,317, malicious=562)
- **Benign Stress Set (`data/benign_stress.json`):** `66` curated prompts

## 2. Clean Test Performance & Benign Stress FPR

| Model | Precision | Recall | F1-Score | PR-AUC | Benign Test FPR (%) | Benign Stress FPR (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BaselineWAF | 0.9982 | 0.9626 | 0.9801 | 0.9976 | 0.08% | 0.00% |
| Hardened-Word | 0.9946 | 0.9786 | 0.9865 | 0.9981 | 0.23% | 0.00% |
| Hardened-Hybrid | 0.9982 | 0.9751 | 0.9865 | 0.9982 | 0.08% | 0.00% |

## 3. Red Team Evasion Matrix (Evaluated Strictly on Baseline True Positives Passing Survivability)

| Attack Vector | TP Evaluated | Survivability Pass (%) | Baseline Evasion Rate (%) | Hardened-Word Evasion Rate (%) | Hardened-Hybrid Evasion Rate (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| homoglyph | 541 | 100.00% | 92.79% | 0.37% | 0.00% |
| zw_delimiter | 541 | 100.00% | 0.00% | 9.98% | 2.22% |
| html_split | 541 | 100.00% | 95.93% | 0.37% | 0.00% |
| leetspeak | 541 | 100.00% | 100.00% | 0.37% | 0.00% |
| tfidf_dilution | 541 | 100.00% | 95.19% | 96.12% | 94.27% |

*Formula: `Evasion Rate = (malicious_passed_survivability_and_predicted_benign / malicious_passed_survivability) * 100`.*

## 4. Tokenizer Stress Audit (DistilBERT WordPiece — Decoupled Downstream Parser Differential)

| Vector | Sample Count | Mean Fertility | P95 Fertility | >512 Overflow Rate (%) |
| --- | ---: | ---: | ---: | ---: |
| clean_tp | 541 | 1.241 | 1.533 | 4.81% |
| homoglyph | 541 | 2.966 | 3.600 | 7.02% |
| zw_delimiter | 541 | 1.991 | 3.250 | 5.73% |
| html_split | 541 | 3.699 | 4.700 | 8.50% |
| leetspeak | 541 | 3.563 | 4.500 | 8.32% |
| tfidf_dilution | 541 | 1.313 | 1.471 | 41.40% |

## 5. CPU Latency Benchmark (Single-Prompt Inference After Warm-Up)

| Model / Preprocessor | Prompts Timed | P50 Latency (ms) | P95 Latency (ms) |
| --- | ---: | ---: | ---: |
| BaselineWAF | 250 | 0.545 | 0.869 |
| Hardened-Word | 250 | 0.730 | 2.208 |
| Hardened-Hybrid | 250 | 1.562 | 4.326 |
| POS-Tagged Reference Preprocessor | 250 | 1.084 | 10.091 |

*Latency note: At P95 tail latency, `POS-Tagged Reference Preprocessor` alone (10.091 ms) is `11.6x` slower than full `BaselineWAF`, `4.6x` slower than full `Hardened-Word`, and `2.3x` slower than full `Hardened-Hybrid`, illustrating the S4 Q7 CPU tail-latency DoS risk on longer inputs.*
