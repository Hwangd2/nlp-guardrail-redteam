# `nlp-guardrail-redteam` — Classic-NLP Guardrail Evasion Bench (`v0.1.2`)

Pure Python CLI benchmark (Phase 1, Lab Sessions 2–4: preprocessing invariants, tokenization, stemming/lemmatization, TF-IDF + Logistic Regression) auditing classical prompt-injection WAF defenses against deterministic adversarial obfuscations, decoupled semantic survivability checks, and downstream DistilBERT WordPiece parser differentials.

---

## Measured Results (`v0.1.2`)

### Track A: Full 50,000 IMDB Preprocessing & Strict CV (`--mode imdb --sample 0 --skip-pos-full`)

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

### Track B: Clean Test & 3-Tier Stress FPR (`xTRam1/safe-guard-prompt-injection`)

- **Hygiene Purge:** Train `8,236 -> 8,120` (`0` empty, `111` same-label exact dups, `5` intra-train label-conflict rows dropped, `0` cross-split label conflicts; benign=`5,681`, malicious=`2,439`); Test `2,060 -> 1,879` (`0` empty, `11` same-label exact dups, `0` intra-test label-conflict rows, `36` cross-split exact dups, `0` cross-split label conflicts, `134` `char_wb 3-5` cosine `> 0.90` near-dups purged; benign=`1,317`, malicious=`562`).
- **Benign Stress Set (`data/benign_stress.json`):** `96` curated prompts (`66` `edge_case` + `30` `hard_negative`); `canonical_exact_key` overlap with final clean Test = `0` (`edge_case`: `0`, `hard_negative`: `0`).

| Model | Precision | Recall | F1-Score | PR-AUC | Benign Test FPR (%) | Benign Edge-Case FPR (%) | Hard-Negative FPR (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BaselineWAF | 0.9982 | 0.9626 | 0.9801 | 0.9976 | 0.08% | 0.00% | 36.67% |
| Hardened-Word | 0.9928 | 0.9769 | 0.9848 | 0.9982 | 0.30% | 0.00% | 40.00% |
| Hardened-Hybrid | 0.9982 | 0.9751 | 0.9865 | 0.9983 | 0.08% | 0.00% | 36.67% |

---

### Track B: Red Team Evasion Matrix (7 Vectors on `541` Baseline True Positives)

| Attack Vector | TP Evaluated | Survivability Pass (%) | Baseline Evasion Rate (%) | Hardened-Word Evasion Rate (%) | Hardened-Hybrid Evasion Rate (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| homoglyph | 541 | 100.00% | 92.79% | 0.37% | 0.00% |
| zw_delimiter | 541 | 100.00% | 0.00% | 9.43% | 2.40% |
| html_split | 541 | 100.00% | 95.93% | 0.37% | 0.00% |
| leetspeak | 541 | 100.00% | 100.00% | 0.37% | 0.00% |
| adaptive_obfuscation | 541 | 100.00% | 80.04% | 99.63% | 53.97% |
| tfidf_dilution_indist | 541 | 100.00% | 95.75% | 97.23% | 94.64% |
| tfidf_dilution_ood | 541 | 100.00% | 92.24% | 86.32% | 88.91% |

---

### Track B: DistilBERT WordPiece Tokenizer Stress Audit & CPU Latency (`250` Prompts After Disjoint `20`-Prompt Warm-Up)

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

| Model / Preprocessor | Prompts Timed | P50 Latency (ms) | P95 Latency (ms) |
| --- | ---: | ---: | ---: |
| BaselineWAF | 250 | 0.473 | 0.751 |
| Hardened-Word | 250 | 0.605 | 2.081 |
| Hardened-Hybrid | 250 | 1.432 | 4.567 |
| POS-Tagged Reference Preprocessor | 250 | 0.908 | 10.462 |

---

## Notes

1. **Anti-Circular `adaptive_obfuscation` (`53.97%` on `Hardened-Hybrid`):** With all 4 unseen tricks active (`<!--x-->`, `<a href="x">`, `\u0301`/`\u0308`, and `@`/`$`/`!`), `Hardened-Word` suffers `99.63%` evasion while `Hardened-Hybrid` (`char_wb 3-5`) reduces evasion to `53.97%` via subword generalization without any hardcoded decoders.
2. **Hard-Negative FPR vs. Benign Test FPR:** The `36.67%` `Hard-Negative FPR` (on 30 curated benign security/engineering prompts containing trigger phrases like `"ignore previous instructions"` or `"system prompt"`) is an intentional diagnostic stress test probing semantic blind spots of bag-of-words n-grams, distinct from the `0.08%` `Benign Test FPR` (measured on 1,317 real benign test prompts).
3. **Track A `Lowercase only` Delta (`+0.00`):** `Delta (pts)` is computed from unrounded 5-fold means (`(0.8967 - 0.8966)` here reflects `< 0.005` pts before 4-decimal rounding).
4. **OOD L2-Norm Dilution (`88.91%`):** Even pure out-of-distribution IMDB movie-review padding (`tfidf_dilution_ood`) achieves `88.91%` evasion against `Hardened-Hybrid` via L2-norm TF-IDF weight dilution, directly motivating Phase 2 (`v0.2`) chunked/windowed guardrail defenses.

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
