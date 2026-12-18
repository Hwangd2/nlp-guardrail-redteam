# Track A (Sessions 5–6): Bag-of-Words Sparsity, Vocabulary-Pruning Blindness & TF-IDF Feature Engineering

- **Session 5 Dataset:** `data/Tweets.csv` (`14,640` rows × `15` columns)
- **Session 6 Dataset:** `data/IMDB Dataset.csv` (`50,000` reviews evaluated, stratified 50/50)
- **CV Protocol:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=0)`, `LogisticRegression(solver='lbfgs', max_iter=5000)`

## Part 1 — Session 5: Bag of Words, Sparsity & Vocabulary-Pruning Blindness (`data/Tweets.csv`)

- **Toy 4-Doc Corpus Programmatic Invariants (Q1–Q8):** `True` (manual counts == `CountVectorizer`, single-letter `'i'`/`'a'` dropped, word-order blindness, OOV `'robot'` dropped, `stop_words='english'`, `binary=True`, `ngram_range=(1, 2)`, `max_features=2`)
- **Locked Single Pipeline (Q9–Q10):** Pre-cleaned `clean_texts = [preprocess_s5_tweet(t) for t in df['text']]` (fixing PDF OCR whitespace collapse `\s+ -> ' '`) passed into default `CountVectorizer()`.

### 1.1 `CountVectorizer` Vocabulary Pruning & Zero-Vector Blindness (`14,640` Tweets)

| Setting | Vocab Size | Matrix Shape | Non-Zero Entries (nnz) | Sparsity (%) | Dense Memory (MB) | Sparse CSR Memory (MB) | Zero-Vector Tweets (Blind Rows) | Zero-Vector Rate (%) |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Vocabulary (`CountVectorizer()`) | 12,534 | `(14,640, 12,534)` | 209,919 | 99.8856% | 1399.98 | 2.46 | 0 | 0.00% |
| `max_features=100` | 100 | `(14,640, 100)` | 103,016 | 92.9634% | 11.17 | 1.23 | 297 | 2.03% |
| `max_features=100, stop_words='english'` | 100 | `(14,640, 100)` | 37,964 | 97.4068% | 11.17 | 0.49 | 1,653 | 11.29% |

- **Top-10 Frequent Terms (Full BoW):** `to` (8,643 occ / 6,317 tweets), `the` (6,053 occ / 4,788 tweets), `you` (4,110 occ / 3,505 tweets), `for` (3,995 occ / 3,598 tweets), `flight` (3,895 occ / 3,349 tweets), `on` (3,778 occ / 3,383 tweets), `and` (3,709 occ / 3,308 tweets), `my` (3,273 occ / 2,820 tweets), `is` (2,827 occ / 2,565 tweets), `in` (2,529 occ / 2,293 tweets)
- **HTML Entity `&amp;` Preprocessing Artifact:** Raw `df['text']` contains literal `&amp;` in `615` rows (`683` total occurrences). After `preprocess_s5_tweet` strips `&` and `;` without HTML unescaping, `CountVectorizer()` records standalone token `"amp"` in `581` rows (`641` occurrences, frequency rank `#53` in Top-100); the remaining `34` rows contain unspaced glued entities (e.g., `AT&amp;T -> atampt`, `L&amp;F -> lamf`).

## Part 2 — Session 6: TF-IDF Mathematics, Regularization `C` Grid & Parameter Ablation (`data/IMDB Dataset.csv`)

- **Toy 4-Doc Corpus TF-IDF Invariants (Q1/Q3/Q4):** `True` (smoothed IDF `ln((1+N)/(1+df))+1 == idf_`, L2 unit row norms `== 1.0`, `T @ T.T == cosine_similarity(T)`, `1 + ln(tf)` matches `sublinear_tf=True`, OOV `'xyzunknown'` produces `nnz == 0` with no `NaN`)

### 2.1 Sparse Storage & IDF Diagnostics (`50,000` IMDB Reviews, HTML Stripped)

- **Matrix Shape & Density:** `(50,000, 101,900)`, `nnz = 6,797,237`, density = `0.1334%` (sparsity = `99.8666%`)
- **Memory Footprint:** Dense `float64` = `37.96 GB` vs. Sparse CSR = `77.98 MB`
- **IDF Bounds & Hapax Legomena:** `min_idf = 1.0088` (`"the"`), `max_idf = 11.1267`, terms with `df == 1`: `42,054` (`41.27%` of vocabulary)
- **High-Document-Frequency Terms (`df >= 0.5 * N`, `25` terms):** `the` (df=49,561, idf=1.0088), `and` (df=48,301, idf=1.0346), `of` (df=47,435, idf=1.0527), `to` (df=46,979, idf=1.0623), `this` (df=45,294, idf=1.0988), `is` (df=44,728, idf=1.1114), `it` (df=44,513, idf=1.1162), `in` (df=44,010, idf=1.1276), `that` (df=40,477, idf=1.2113), `but` (df=35,792, idf=1.3343), `for` (df=35,592, idf=1.3399), `with` (df=34,781, idf=1.3629), `was` (df=32,186, idf=1.4405), `as` (df=31,959, idf=1.4476), `on` (df=31,384, idf=1.4657) ...
- **Top-6 Terms by Corpus Mean TF-IDF (TF-IDF Down-Weights but Does NOT Delete Stop Words):** `the` (mean=0.1708, idf=1.0088, df=49,561), `and` (mean=0.0863, idf=1.0346, df=48,301), `of` (mean=0.0768, idf=1.0527, df=47,435), `to` (mean=0.0723, idf=1.0623, df=46,979), `is` (mean=0.0616, idf=1.1114, df=44,728), `it` (mean=0.0613, idf=1.1162, df=44,513)

### 2.2 Leakage-Safe Representation × Regularization `C` Grid (S6 Q7, 5-Fold Stratified CV)

| Representation | `C=0.01` | `C=0.03` | `C=0.1` | `C=1.0` | `C=10.0` | `C=100.0` | Best `C` | Best `Mean ± Std` | `ConvergenceWarning` Count |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| Counts | 0.8913 | 0.8959 | 0.8966 | 0.8907 | 0.8816 | 0.8768 | `0.1` | `0.8966 ± 0.0027` | 0 |
| Binary counts | 0.8854 | 0.8917 | 0.8930 | 0.8863 | 0.8780 | 0.8716 | `0.1` | `0.8930 ± 0.0032` | 0 |
| TF-IDF | 0.8084 | 0.8364 | 0.8658 | 0.8977 | 0.9016 | 0.8921 | `10.0` | `0.9016 ± 0.0024` | 0 |
| TF-IDF, sublinear | 0.8300 | 0.8521 | 0.8749 | 0.8988 | 0.9002 | 0.8927 | `10.0` | `0.9002 ± 0.0031` | 0 |

- **Paired Per-Fold Win Counts (`TF-IDF` vs. `Counts`):** At respective optimal `C*` (`TF-IDF` `C=10.0` vs. `Counts` `C=0.1`), `TF-IDF` won `5/5` folds (ties=`0`, `Counts` wins=`0`); across all `30` paired `(fold, C)` cells, `TF-IDF` won `15/30` (ties=`0`, `Counts` wins=`15`). Notice unnormalized `Counts` peaks at stronger regularization (`C=0.1`), directly grounding `BoWCountsWAF(C=0.1)` in Track B.
- **Paired Per-Fold Win Counts (`TF-IDF` vs. `TF-IDF, sublinear`):** At respective optimal `C*` (`TF-IDF` `C=10.0` vs. `TF-IDF, sublinear` `C=10.0`), `TF-IDF` won `3/5` folds while `TF-IDF, sublinear` won `2/5` folds (ties=`0`); across all `30` paired `(fold, C)` cells, `TF-IDF` won `5/30` vs. `TF-IDF, sublinear` `25/30` (ties=`0`).
- **Convergence Telemetry (`max_iter=5000`):** 0 warnings across all 120 fold fits (`max_iter=5000`).

### 2.3 `TfidfVectorizer(sublinear_tf=True)` Parameter Ablation & Leakage Check (S6 Q8, `C=10`)

| Vectorizer Setting | Full-Corpus Features | Strict 5-Fold CV (`Mean ± Std`) | Delta vs. `default` (pts) | Global-Fit Shortcut CV (`Mean ± Std`) | Leakage Delta (`Strict - Global`, pts) |
| --- | ---: | :---: | ---: | :---: | ---: |
| `default` | 101,900 | `0.9002 ± 0.0031` | `+0.00` | `0.9011 ± 0.0024` | `-0.09` |
| `stop_words='english'` | 101,588 | `0.8955 ± 0.0026` | `-0.47` | `0.8960 ± 0.0024` | `-0.05` |
| `stop_keep_neg` | 101,593 | `0.8960 ± 0.0034` | `-0.42` | `0.8967 ± 0.0030` | `-0.07` |
| `min_df=5` | 37,098 | `0.8996 ± 0.0024` | `-0.06` | `0.9000 ± 0.0024` | `-0.03` |
| `max_df=0.5` | 101,875 | `0.8998 ± 0.0025` | `-0.04` | `0.8995 ± 0.0022` | `+0.03` |
| `ngram_range=(1, 2), min_df=5` | 268,099 | `0.9161 ± 0.0024` | `+1.58` | `0.9167 ± 0.0034` | `-0.06` |

## 3. Security Takeaways Bridging Track A (Sessions 5–6) to Track B (`v0.2`)

1. **Vocabulary Pruning Blindness (`Session 5`):** Aggressive `max_features=100` pruning renders a non-trivial fraction of short inputs completely invisible (`zero-vector` rows), demonstrating why a prompt-injection WAF must avoid tiny top-K vocabulary caps and pair word n-grams with character n-grams (`char_wb 3-5`).
2. **L2 Normalization & Dilution Vulnerability (`Session 6`):** Because `TfidfVectorizer` normalizes every document vector to unit L2 norm (`||v||_2 = 1.0`), appending 250–450 benign padding tokens shrinks the TF-IDF coordinates of a short malicious payload toward zero (`tfidf_dilution`), motivating both the unnormalized `BoWCountsWAF(C=0.1)` control baseline and `WindowedHardenedWAF` sliding-window max-pooling in Track B.
