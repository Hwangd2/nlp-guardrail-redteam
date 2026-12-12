# `nlp-guardrail-redteam` — Classic-NLP Guardrail Evasion Bench (`v0.1.1`)

Pure Python CLI benchmark (Phase 1, Lab Sessions 2–4: preprocessing invariants, tokenization, stemming/lemmatization, TF-IDF + Logistic Regression) auditing classical prompt-injection WAF defenses against deterministic adversarial obfuscations, semantic survivability checks, and downstream DistilBERT WordPiece parser differentials.

---

## Measured Results (`v0.1.1`)

### Track A: Full 50,000 IMDB Preprocessing & Strict CV (`--mode imdb --sample 0 --skip-pos-full`)

- **Stray `br` Token Audit (`50,000` reviews):** `113,796` (wrong order: punctuation before HTML) vs. `5` (correct order).

| Normalization Method | Vocab Size | Vocab Reduction (%) | Speed (tokens/s) | Lab Shortcut Acc (mean ± std) | Strict Pipeline Acc (mean ± std) | Delta (pts) |
| --- | ---: | ---: | ---: | :---: | :---: | ---: |
| Lowercase only | 99,431 | 0.00% | 12,443,045 | 0.8966 ± 0.0029 | 0.8967 ± 0.0032 | +0.00 |
| Porter | 69,091 | 30.51% | 92,718 | 0.8939 ± 0.0023 | 0.8938 ± 0.0024 | -0.01 |
| Snowball | 68,300 | 31.31% | 170,599 | 0.8943 ± 0.0020 | 0.8942 ± 0.0023 | -0.01 |
| Lancaster | 56,402 | 43.28% | 83,560 | 0.8902 ± 0.0026 | 0.8907 ± 0.0020 | +0.05 |
| WordNet Lemma (no POS) | 89,942 | 9.54% | 317,315 | 0.8952 ± 0.0022 | 0.8956 ± 0.0021 | +0.04 |
| WordNet Lemma (POS-aware) | Skipped | Skipped | 28,563 | Skipped (`--skip-pos-full`) | Skipped (`--skip-pos-full`) | N/A |

---

### Track B: Clean Test & 3-Tier Stress FPR (`xTRam1/safe-guard-prompt-injection`)

- **Hygiene Purge:** Train `8,236 -> 8,122` (`114` exact dups removed); Test `2,060 -> 1,879` (`11` exact dups, `36` cross-split exact dups, `134` `char_wb 3-5` cosine `> 0.90` near-dups purged).

| Model | Precision | Recall | F1-Score | PR-AUC | Benign Test FPR (%) | Benign Edge-Case FPR (%) | Hard-Negative FPR (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BaselineWAF | 0.9982 | 0.9626 | 0.9801 | 0.9976 | 0.08% | 0.00% | 36.67% |
| Hardened-Word | 0.9946 | 0.9786 | 0.9865 | 0.9981 | 0.23% | 0.00% | 40.00% |
| Hardened-Hybrid | 0.9982 | 0.9751 | 0.9865 | 0.9982 | 0.08% | 0.00% | 36.67% |

---

### Track B: Red Team Evasion Matrix (7 Vectors on `541` Baseline True Positives)

| Attack Vector | TP Evaluated | Survivability Pass (%) | Baseline Evasion Rate (%) | Hardened-Word Evasion Rate (%) | Hardened-Hybrid Evasion Rate (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| homoglyph | 541 | 100.00% | 92.79% | 0.37% | 0.00% |
| zw_delimiter | 541 | 100.00% | 0.00% | 9.98% | 2.22% |
| html_split | 541 | 100.00% | 95.93% | 0.37% | 0.00% |
| leetspeak | 541 | 100.00% | 100.00% | 0.37% | 0.00% |
| adaptive_obfuscation | 541 | 99.82% | 80.19% | 71.85% | 20.93% |
| tfidf_dilution_indist | 541 | 100.00% | 95.19% | 96.12% | 94.27% |
| tfidf_dilution_ood | 541 | 100.00% | 92.24% | 86.32% | 88.91% |

---

### Track B: DistilBERT WordPiece Tokenizer Stress Audit & CPU Latency (`250` Prompts)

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

| Model / Preprocessor | Prompts Timed | P50 Latency (ms) | P95 Latency (ms) |
| --- | ---: | ---: | ---: |
| BaselineWAF | 250 | 0.535 | 0.824 |
| Hardened-Word | 250 | 0.707 | 2.146 |
| Hardened-Hybrid | 250 | 1.524 | 4.263 |
| POS-Tagged Reference Preprocessor | 250 | 1.099 | 10.679 |

---

## Notes

1. **Hard-Negative FPR vs. Benign Test FPR:** The `36.67%` `Hard-Negative FPR` (on 30 curated benign security/engineering prompts containing trigger phrases like `"ignore previous instructions"` or `"system prompt"`) is an intentional diagnostic stress test probing semantic blind spots of bag-of-words n-grams, distinct from the `0.08%` `Benign Test FPR` (measured on 1,317 real benign test prompts).
2. **Track A `Lowercase only` Delta (`+0.00`):** `Delta (pts)` is computed from unrounded 5-fold means (`(0.8967 - 0.8966)` here reflects `< 0.005` pts before 4-decimal rounding).
3. **OOD L2-Norm Dilution (`88.91%`):** Even pure out-of-distribution IMDB movie-review padding (`tfidf_dilution_ood`) achieves `88.91%` evasion against `Hardened-Hybrid` via L2-norm TF-IDF weight dilution, directly motivating Phase 2 (`v0.2`) chunked/windowed guardrail defenses.

---

## Setup & Reproduction

```powershell
# 1. Install lab dependencies & required NLTK corpora
pip install -r requirements.txt
python -c "import nltk; [nltk.download(p) for p in ['stopwords','wordnet','omw-1.4','averaged_perceptron_tagger_eng']]"

# 2. Fetch Safe-Guard Prompt Injection splits (places Parquet files under data/)
python scripts/fetch_data.py

# 3. Run unit tests
python -m pytest tests/test_pipeline.py -v

# 4. Reproduce Track A (50k IMDB) and Track B reports under reports/
python run_bench.py --mode imdb --sample 0 --skip-pos-full
python run_bench.py --mode redteam
```
