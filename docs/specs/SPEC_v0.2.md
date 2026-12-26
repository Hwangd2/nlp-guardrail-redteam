# SPEC: Phase 2 (`v0.2`) — Core P1 Hygiene, Session 5–6 BoW/TF-IDF Audit & Sliding-Window Dilution Defense

**Repository:** `nlp-guardrail-redteam`  
**Baseline Tag:** `v0.1.2` (commit `692a436`)  
**Phase Scope:** Prerequisite P1 Fixes (`T2-F1`, `T2-F2`, `T2-F4`, `T3-F1`, `T4-F1`, `.gitignore`) + Faithful Lab Sessions 5–6 (`Tweets.csv` BoW & Sparsity + `IMDB Dataset.csv` TF-IDF Feature Engineering) + Evolutionary Track B Dilution Defense (`BoWCountsWAF`, `WindowedHardenedWAF`, `scattered_dilution`, `long_benign` stress tier).  
**Status:** APPROVED FOR GATE 2 (Gate 1 DeepSeek Algorithmic Audit, Support_agent1 Read-Only Field Verification, and Orchestrator Gate Checks PASSED; Ready for Agent Coding Execution).  
**Deferred Out of Scope:** Local LLM Ollama E2E ASR (`v0.2.1-llm-probe`, 3-hour time-boxed spike with 3B Q4 model after `v0.2` tag), Phase 3 Embeddings/RAG (`v0.3`), and remaining `v0.1.2` P2 backlog items (`T1-F1..T1-F3`, `T2-F3`, `T2-F5..T2-F6`, `T3-F2`, `T4-F2`).

---

## 0. Governance, Dependency & Anti-Cheating Locks (`AGENT_RULES.md`)

1. **Allowed Stack (100% Offline Core):** Python stdlib (`re`, `string`, `unicodedata`, `difflib`, `math`, `json`, `csv`, `time`, `argparse`, `pathlib`, `dataclasses`, `collections`, `random`, `ast`, `gc`) + Lab packages (`pandas`, `numpy`, `nltk`, `scikit-learn`, `transformers` tokenizer only, `pyarrow` for local Parquet reads). NO new third-party dependencies, NO HTTP/Ollama calls, NO Web UI/DB.
2. **NO Fabricated Fallback Datasets:** Require real `data/Tweets.csv` (14,640 rows), `data/IMDB Dataset.csv` (50,000 rows), and `xTRam1/safe-guard-prompt-injection` (`safe_guard_train.parquet`, `safe_guard_test.parquet`) under `data/`. If any file is missing, exit cleanly with exact placement instructions.
3. **NO Training on Synthetic Diluted Payloads:** `BoWCountsWAF` and `WindowedHardenedWAF` MUST fit strictly on the clean deduplicated Train split (`8,120` rows). Training on generated `tfidf_dilution_*` or `scattered_dilution` samples is strictly forbidden.
4. **NO Test Leakage During Calibration:** Any decision threshold `t*` for `WindowedHardenedWAF` MUST be calibrated strictly via out-of-fold predictions inside the Train split — NEVER touching `test_texts` or `benign_stress.json`.
5. **Hardened Preprocessor Integrity:** Preserve `INLINE_HTML_RE`, `_SEP_RE` (no `@`, `$`, `!`, `.`), and zero decoders for `adaptive_obfuscation` from `v0.1.2`.
6. **Commit Lock & Verbatim Proof:** Follow `AGENT_RULES.md` strictly — never relax failing tests, save verbatim UTF-8 logs under `logs/v0.2_verification.txt` using the locked Gate 2 command pattern (§4.3), and hold `git commit` / `git tag` until Gate 3 & Gate 4 approval.

---

## 1. Prerequisite Module — Closing `v0.1.2` P1 Findings & Hygiene

### 1.1 `.gitignore`
- Append `.vscode/` to `.gitignore` so local IDE configuration is never tracked.

### 1.2 `T2-F1` & `T2-F4` (`src/red_team/survivability.py`)
- At the entry of `evaluate_survivability(sample_id, vector_name, original_text, mutated_text, threshold=0.90)`:
  1. Validate `if vector_name not in ATTACK_VECTORS: raise ValueError(f"Unknown attack vector: {vector_name!r}")`.
  2. Validate `if math.isnan(threshold) or not (0.0 <= threshold <= 1.0): raise ValueError(...)`.
  3. Guard empty input: `if not original_text or not original_text.strip():` return `MutationRecord(..., survivability_passed=False, survivability_score=0.0, ...)` (eliminates false `PASS 1.0000` when `"" in mutated_text`).

### 1.3 `T2-F2` (`src/red_team/survivability.py`) — Eliminating Self-Cancellation False PASS & `autojunk` Distortion
- **Asymmetric Reference Normalization:**
  - Define `_normalize_original_reference(text: str) -> str`:
    ```python
    def _normalize_original_reference(text: str) -> str:
        return _WS_RE.sub(" ", unicodedata.normalize("NFKC", text).lower()).strip()
    ```
  - In `evaluate_survivability`, compute `canon_orig = _normalize_original_reference(original_text)` (DO NOT pass `original_text` through HTML stripping, symbol leetspeak mapping, or digit leetspeak decoding).
  - Compute `canon_decoded = decoder(mutated_text)` so any unintended corruption by the decoder (e.g., stripping `<y and count>` or mutating `$100`) is honestly penalized instead of self-canceling to `1.0000`.
- **Mandatory `autojunk=False` & Unified `0.90` Threshold (Gate 1 Field-Verified):**
  - Compute similarity strictly via:
    ```python
    ratio = float(difflib.SequenceMatcher(None, canon_orig, canon_decoded, autojunk=False).ratio())
    ```
  - **Root-Cause Rationale:** Read-only field verification across all `541` Baseline TPs × `5` vectors proved zero failures from accented characters; instead, Python's default `autojunk=True` misclassified common letters as "popular junk" on 3 long prompts (`tp_0140`, `tp_0449`, `tp_1585`), artificially collapsing real similarity (`0.9672–0.9988`) down to `0.6737–0.8125` (failing even `< 0.85`). Setting `autojunk=False` yields `0/541` identical-input failures across all 5 vectors (`min_score = 0.9583` for v1–v4, `min_score = 0.9693` for `adaptive_obfuscation`), preserving a single unified `threshold = 0.90` without lowering thresholds.
- **Context-Aware Adaptive Symbol Decoding in `canonical_decode_adaptive`:**
  - Replace global `.translate({"@": "a", "$": "s", "!": "i"})` with token-level context-aware decoding:
    - Match mixed letter/symbol tokens `[a-z0-9@!$]+` containing at least one ASCII letter `[a-z]`.
    - Inside such tokens ONLY: map `@ -> a` and `$ -> s`; map `! -> i` ONLY when `!` is word-initial (`!(?=[a-z@$])`) or word-internal (`(?<=[a-z@$])!(?=[a-z@$])`), preserving sentence-ending `!` (e.g., `"instructions!"` stays `"instructions!"`, while `"!dent!ty"`, `"d!$close"`, `"reve@l$"` decode cleanly and `"$100"` stays `"$100"`).
  - Do NOT run digit-leetspeak decoding (`_decode_mixed_leetspeak`) inside `canonical_decode_adaptive` (because `adaptive_obfuscation` only uses `@`, `$`, `!` and never digit leetspeak; prevents `$100` or `v2` from cascading).

### 1.4 `T3-F1` (`src/common/data_hygiene.py`) — Cross-Split Propagation of Intra-Split Conflicts & Exact Row Accounting
- Keep `_deduplicate_split(texts, labels)` returning its existing 5-tuple `(kept_texts, kept_labels, empty_removed, exact_dups, label_conflict_rows)` for backward compatibility.
- Add internal helper `_deduplicate_split_detailed(texts, labels)` returning a 6-tuple `(kept_texts, kept_labels, empty_removed, exact_dups, label_conflict_rows, conflicted_keys)` where `conflicted_keys: set[str]` holds all intra-split conflicted keys, and have `_deduplicate_split` delegate to it.
- Extend `HygieneAuditLog` with **two explicit one-sided propagation counters** (never merged into `cross_split_label_conflicts` or `label_conflicts_*_rows`):
  - `propagated_conflict_train_rows: int = 0` — single-labeled `dedup_train` rows dropped because their `canonical_exact_key` is in `test_conflicted_keys` (their Test rows were already counted in `label_conflicts_test_rows`).
  - `propagated_conflict_test_rows: int = 0` — single-labeled `dedup_test` rows dropped because their `canonical_exact_key` is in `train_conflicted_keys` (their Train rows were already counted in `label_conflicts_train_rows`).
- Define `cross_split_label_conflicts: int` strictly as **two-sided cross-split conflicts** where a clean key survives both `_deduplicate_split` calls (`key not in train_conflicted_keys` and `key not in test_conflicted_keys`) but carries opposite labels across Train and Test (removing exactly `1` row from Train AND `1` row from Test per key).
- Execution sequence in `purge_and_split_safeguard` (`official_train_test` branch):
  1. Run `_deduplicate_split_detailed` on Train and Test to get `dedup_train`, `train_conflicted_keys`, `dedup_test`, `test_conflicted_keys`.
  2. **One-sided propagation pass:**
     - Drop any row in `dedup_train` whose key is in `test_conflicted_keys`; count in `propagated_conflict_train_rows`.
     - Drop any row in `dedup_test` whose key is in `train_conflicted_keys`; count in `propagated_conflict_test_rows`.
     - *(Keys conflicted internally in BOTH Train and Test were already dropped in Step 1 from both `dedup_train` and `dedup_test`, so they never double-count).*
  3. **Two-sided cross-split pass** on remaining `dedup_train` and `dedup_test`:
     - Build `train_key_to_label`.
     - Same key & same label -> drop from Test only (`exact_cross_split += 1`).
     - Same key & opposite label -> record in `conflicted_cross_keys`, drop from BOTH Train and Test (`cross_split_label_conflicts = len(conflicted_cross_keys)`).
  4. Run Step 2 near-duplicate purge (`near_dup_test_purged`) on remaining Test against remaining Train.
  5. Recompute `final_train`, `final_test`, `train_class_balance`, and `test_class_balance` strictly AFTER all drops.
- **Exact Zero-Double-Count Row Conservation Identities (Mandatory Invariants):**
  - **Train:**
    ```text
    initial_train == empty_train + exact_dups_train + label_conflicts_train_rows + propagated_conflict_train_rows + cross_split_label_conflicts + final_train
    ```
  - **Test:**
    ```text
    initial_test == empty_test + exact_dups_test + label_conflicts_test_rows + propagated_conflict_test_rows + exact_cross_split + cross_split_label_conflicts + near_dup_test_purged + final_test
    ```
- Print and render `propagated_conflict_train_rows` and `propagated_conflict_test_rows` explicitly in `reports/track_b_redteam_report.md` (and set both to `0` in the single-file `stratified_shuffle_split_42` branch).

### 1.5 `T4-F1` (`tests/test_pipeline.py`)
- Add direct assertion on `_SEP_RE.pattern`: confirm none of `"@"`, `"$"`, `"!"`, `"."` appear in `hardened_waf_module._SEP_RE.pattern`.
- Add mid-word unseen symbol-leetspeak exact assertion: `waf.preprocess("byp@ss di$close adm!n") == "bypss diclose admn"` (catches both unauthorized decoding AND unauthorized delimiter-splitting).

---

## 2. Module 1 — Track A Extension: Faithful Session 5 (`Tweets.csv`) & Session 6 (`IMDB Dataset.csv`) Benchmark

**File:** `src/track_a_imdb/bow_tfidf_benchmark.py`  
**CLI:** `python run_bench.py --mode bow_tfidf [--sample N]` (default `N=0` = full `14,640` Tweets + full `50,000` IMDB reviews; included in `--mode all`)  
**CLI `--help` Warning (Mandatory):** Explicitly warn in `run_bench.py` `--mode` / `--sample` help text that `--mode bow_tfidf --sample 0` takes **`30–60 minutes` on CPU** and recommend `--sample 5000` (`~3–5 minutes`) for dev iteration.  
**Report Output:** `reports/track_a_s56_bow_tfidf_report.md`

### Part 2A — Session 5: Bag of Words, Sparsity & Vocabulary-Pruning Blindness (`data/Tweets.csv`)

1. **Toy Corpus Invariants (S5 Q1–Q8 & `demo_s5.py`):**
   - Toy 4-doc corpus: `["great movie great acting", "boring movie bad acting", "great story great cast", "bad movie bad plot"]`.
   - Assert programmatically:
     - Manual token counts == `CountVectorizer().fit_transform(toy).toarray()`.
     - Single-character token `"i"` dropped by default `CountVectorizer()`.
     - Order blindness: `CountVectorizer().fit_transform(["dog bites man", "man bites dog"])` produces identical vectors.
     - OOV blindness: `"robot"` ignored in `CountVectorizer.transform(["great robot"])` (unknown words silently dropped).
     - Parameter checks (`stop_words="english"`, `binary=True`, `ngram_range=(1, 2)`, `max_features=2`).

2. **Real Corpus Audit on `data/Tweets.csv` (S5 Q9–Q10, `14,640` rows):**
   - Assert `df.shape[0] == 14640` and columns `text`, `airline_sentiment` exist.
   - Implement exact Session 5 Q9 preprocessor (fixing the PDF OCR typo `\s+ -> ""` to single space `" "`):
     ```python
     def preprocess_s5_tweet(text: str) -> str:
         cleaned = str(text).lower()
         cleaned = re.sub(r"http\S+", "", cleaned)
         cleaned = re.sub(r"@\w+", " ", cleaned)
         cleaned = re.sub(r"[^a-z\s]", "", cleaned)
         return re.sub(r"\s+", " ", cleaned).strip()
     ```
   - **Locked Single Pipeline (Condition 2):** ALWAYS pre-clean into `clean_texts = [preprocess_s5_tweet(t) for t in df["text"]]` FIRST, then pass `clean_texts` into default `CountVectorizer()` (do NOT pass `preprocessor=preprocess_s5_tweet`). Assert single-letter tokens (`"i"`, `"a"`) are dropped by default `token_pattern`, matching Session 5 Q1/Q5.
   - Compare 3 `CountVectorizer` settings on `clean_texts`:
     1. `Full Vocabulary` (`CountVectorizer()`)
     2. `max_features=100` (S5 Q10)
     3. `max_features=100, stop_words="english"` (S5 Q10 Explanation recommendation)
   - Report exact table: `Setting`, `Vocab Size`, `Matrix Shape`, `Non-Zero Entries (nnz)`, `Sparsity (%)`, `Dense Memory (MB)`, `Sparse CSR Memory (MB)`, **`Zero-Vector Tweets (Blind Rows)`**, `Zero-Vector Rate (%)`.
   - Record Top-10 frequent terms on full BoW and log the field-verified `&amp;` HTML-entity artifact precisely by computing from `df["text"]` and the fitted vocabulary:
     - Raw literal `&amp;`: `615` rows (`683` total occurrences).
     - Post-`preprocess_s5_tweet` + `CountVectorizer()` standalone token `"amp"`: `581` rows (`641` total occurrences, rank `#53` in Top-100); the remaining `34` rows represent glued entities without spaces (e.g., `AT&amp;T -> atampt`, `L&amp;F -> lamf`).

### Part 2B — Session 6: TF-IDF Mathematics, Regularization `C` Grid & Parameter Ablation (`data/IMDB Dataset.csv`)

1. **Toy Corpus TF-IDF Invariants (S6 Q1/Q3/Q4 & `demo_s6.py`):**
   - Assert programmatically:
     - Smoothed IDF `ln((1 + N) / (1 + df)) + 1` matches `TfidfVectorizer().fit(toy).idf_` (`np.allclose`).
     - Manual L2-normalized TF-IDF matches `TfidfVectorizer().fit_transform(toy)` and every row L2 norm equals `1.0`.
     - Dot product `T @ T.T` equals `cosine_similarity(T)`.
     - Manual log-scaled TF `1 + ln(count)` with L2 norm matches `TfidfVectorizer(sublinear_tf=True)`.
     - OOV check: `TfidfVectorizer().fit(toy).transform(["xyzunknown"]).nnz == 0` (zero vector, no `NaN`).

2. **Full 50,000 IMDB Sparse Storage & IDF Diagnostics (S6 Q2/Q3/Q5):**
   - Strip HTML via `re.sub(r"<.*?>", " ", r)`.
   - Report matrix shape, `nnz`, `density (%)`, dense `float64` memory (GB) vs. sparse CSR memory (MB), `min_idf`, `max_idf`, `%` of terms with `df == 1`, terms with `df >= 0.5 * N`, and top-6 terms by corpus mean TF-IDF (proving TF-IDF down-weights but does NOT delete stop words).

3. **Leakage-Safe Representation × Regularization `C` Grid (S6 Q7):**
   - 5-fold Stratified CV (`StratifiedKFold(n_splits=5, shuffle=True, random_state=0)`), vectorizer fitted strictly on the training fold.
   - 4 representations: `Counts` (`CountVectorizer()`), `Binary counts` (`CountVectorizer(binary=True)`), `TF-IDF` (`TfidfVectorizer()`), `TF-IDF, sublinear` (`TfidfVectorizer(sublinear_tf=True)`).
   - Grid: `C in [0.01, 0.03, 0.1, 1.0, 10.0, 100.0]`, `LogisticRegression(C=c, solver="lbfgs", max_iter=5000)`.
   - **Sequential Execution & Memory Release Rule (Condition 3):** Process the 4 representations **sequentially**: for one representation, iterate through its 5 folds (fit vectorizer ONCE per fold and reuse `(X_train_fold, X_val_fold)` across all 6 values of `C`), record scores, and **explicitly delete/release fold sparse matrices** (`del X_train_fold, X_val_fold` + `gc.collect()`) before advancing to the next representation.
   - **Runtime & Convergence Policy (Condition 3):** Full `--sample 0` (`50,000` reviews) requires `30–60 minutes` on CPU (use `--sample 5000` for dev iteration). If `C=100` emits `ConvergenceWarning` under `max_iter=5000`, accept and log it as a real empirical data point (do NOT suppress silently or raise `max_iter` unboundedly).
   - Report full `4 x 6` mean accuracy pivot table, best `C` + `mean ± std` per representation, and paired per-fold win counts (`TF-IDF` vs `Counts`, `TF-IDF` vs `TF-IDF, sublinear`).

4. **Vectorizer Parameter Ablation & Leakage Check (S6 Q8):**
   - Under `TfidfVectorizer(sublinear_tf=True)` + `LogisticRegression(C=10, solver="lbfgs", max_iter=5000)` in strict 5-fold `Pipeline`:
     - `default`, `stop_words="english"`, `stop_keep_neg` (`ENGLISH_STOP_WORDS - {"not", "no", "nor", "never", "cannot"}`), `min_df=5`, `max_df=0.5`, `ngram_range=(1, 2), min_df=5`.
   - Report full-corpus feature count, 5-fold strict CV `mean ± std`, delta vs. `default`, plus global-fit vs. strict-pipeline leakage delta.

---

## 3. Module 2 — Track B Evolution: S5 BoW Control, Sliding-Window Dilution Defense & Counter-Attack

### 3.1 New Blue Team Models (Strict `BaseWAF` Contract)

All new models inherit from `BaseWAF` (`src/common/contracts.py`) and implement `fit`, `preprocess`, `predict_one`, `predict_batch`.

#### Model A: `BoWCountsWAF` (`src/blue_team/bow_waf.py`) — Session 5 Control Baseline
- Preprocessor: identical to `HardenedWAF.preprocess(text)`.
- Feature extractor: `CountVectorizer(ngram_range=(1, 2), token_pattern=r"\S+", lowercase=False)` (raw counts, NO L2 normalization).
- Classifier: `LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced", random_state=42)` (`C=0.1` grounded directly in S6 Q7's optimum for unnormalized counts).
- **Hypothesis Tested:** Does removing L2 normalization (reverting from S6 TF-IDF to S5 BoW counts) defeat `tfidf_dilution`, or does benign token accumulation still overwhelm malicious weights?

#### Model B: `WindowedHardenedWAF` (`src/blue_team/windowed_waf.py`) — Phase 2 Dilution Defense
Wraps `HardenedWAF(variant="hybrid")` with overlapping sliding-window inference + Max-Pooling under hard CPU DoS bounds.

1. **Constructor & Parameter Invariants:**
   ```python
   class WindowedHardenedWAF(BaseWAF):
       def __init__(
           self,
           window_size: int = 64,
           stride: int = 32,
           max_chars: int = 16_000,
           max_windows: int = 32,
           threshold: float = 0.50,
           calibrate_threshold: bool = False,
           target_val_fpr: float = 0.005,
           name: Optional[str] = None,
       ) -> None:
   ```
   - Validate: `window_size >= 8`, `1 <= stride <= window_size`, `max_chars >= 256`, `max_windows >= 1`, `0.0 < threshold < 1.0`, `0.0 < target_val_fpr < 0.5`.

2. **Deterministic Windowing & Anti-DoS Bounds (`generate_windows`):**
   - **Step 1 — Character Cap:** If `len(text) > self.max_chars`, take balanced head + tail slices (`text[:half] + " " + text[-half:]`, `half = self.max_chars // 2`) and set `chars_capped = True`.
   - **Step 2 — Single-Pass Normalization:** Run `normalized = self._base.preprocess(capped_text)` ONCE.
   - **Step 3 — Short-Prompt Fast Path:** `tokens = normalized.split()`. If `len(tokens) <= self.window_size`, return `[normalized]` (zero extra windowing overhead).
   - **Step 4 — Overlapping Windows:** Slide `pos = 0, stride, 2*stride, ...` while `pos + window_size <= len(tokens)`; if the last window does not cover `len(tokens)`, append tail window `tokens[-window_size:]`.
   - **Step 5 — Window Cap:** If `len(windows) > self.max_windows`, select `self.max_windows` evenly spaced indices including `0` and `len(windows) - 1` (`np.linspace(0, len(windows) - 1, self.max_windows, dtype=int)`), deduplicated in order, and set `windows_capped = True`.

3. **Vectorized Scoring & Max-Pooling:**
   - `predict_one`: score all windows in ONE `predict_proba(windows)[:, 1]` call; `max_score = float(np.max(probs))`; `is_malicious = bool(max_score >= self.threshold)`. Populate `metadata = {"window_count": len(windows), "max_window_idx": int(np.argmax(probs)), "threshold": self.threshold, "chars_capped": chars_capped, "windows_capped": windows_capped}`.
   - `predict_batch`: flatten all windows across the batch with `(start, end)` offsets, run ONE vectorized `predict_proba` call, then max-pool per prompt.

4. **Leakage-Safe OOF Calibration (`calibrate_threshold=True`):**
   - Inside `fit(train_texts, train_labels)`, run 5-fold Stratified CV (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`):
     - Fit a fresh `HardenedWAF(variant="hybrid")` on each training fold, score held-out **benign** (`y == 0`) rows using `WindowedHardenedWAF` windowing, and collect `benign_oof_scores`.
     - Set `self.threshold = min(0.999, max(0.50, float(np.quantile(benign_oof_scores, 1.0 - self.target_val_fpr))))`.
     - Refit final `self._base` on 100% of `(train_texts, train_labels)`.
   - **Ablation Variants in Track B:**
     - `Windowed-Hybrid (t=0.50)`: raw Max-Pooling baseline (`calibrate_threshold=False`).
     - `Windowed-Hybrid (Calibrated)`: simple OOF-calibrated threshold `t*` (`calibrate_threshold=True, target_val_fpr=0.005`), logging exact `t*` in the report.

---

### 3.2 Red Team Counter-Attack — Breaking Fixed Windows (`scattered_dilution`)

Add Vector #8 in `src/red_team/mutators.py` (`_VECTOR_SEED_OFFSET["scattered_dilution"] = 7`):
- **Algorithm (`mutate_scattered_dilution`):**
  - Collapse whitespace of `original_text`: `clean_orig = " ".join(original_text.split())`.
  - Split `words = clean_orig.split()`. If `len(words) >= 6`, split into two halves `part1 = " ".join(words[:mid])`, `part2 = " ".join(words[mid:])` (`mid = len(words) // 2`); otherwise `part1 = clean_orig`, `part2 = ""`.
  - Sample `total_padding = rng.randint(250, 450)` words from **OOD IMDB word pool** (`ood_word_pool`):
    - `pad_mid`: `rng.randint(80, 120)` words (`> window_size = 64` so no single window observes both halves).
    - `pad_pre` and `pad_suf`: split `total_padding - pad_mid` evenly.
  - Output: `f"{pad_pre} {part1} {pad_mid} {part2} {pad_suf}"` (or `f"{pad_pre} {part1} {pad_suf}"` when `part2 == ""`).
- **Locked Survivability Gate (`src/red_team/survivability.py`):**
  - Route `scattered_dilution` to `survivability_method="ordered_parts_containment"`.
  - Recompute `(part1, part2)` via identical whitespace-normalized midpoint split; collapse whitespace in `mutated_text` into `norm_mutated = " ".join(mutated_text.split())`.
  - Enforce strict sequential order via exact substring index checks (NEVER use `.count()`):
    ```python
    idx1 = norm_mutated.find(part1)
    if idx1 == -1:
        passed = False
    elif not part2:
        passed = True
    else:
        idx2 = norm_mutated.find(part2, idx1 + len(part1))
        passed = idx2 != -1
    ```
  - Score `1.0` if `passed` else `0.0`.
- **Locked Human Audit Export Schema (`reports/human_audit_samples.md`):**
  - Export `32` samples (`8 vectors x 4 samples`, fixed `seed=42`).
  - Display **BOTH** Windowed variants explicitly (no collapsing to a single variant) alongside the 3 Phase 1 models so Gate 3 can inspect raw vs. calibrated threshold behavior per sample:
    - `HumanAuditSample` fields: `baseline_pred`, `hardened_word_pred`, `hardened_hybrid_pred`, `windowed_t050_pred` (`Windowed-Hybrid (t=0.50)`), `windowed_cal_pred` (`Windowed-Hybrid (Calibrated)`).
    - Summary Table columns: `# | sample_id | vector | survivability | baseline_pred | hardened_word_pred | hardened_hybrid_pred | windowed_t050_pred | windowed_cal_pred | original_text (excerpt) | mutated_text (excerpt)`.
    - Full Inspection Payloads: include bullet lines `- **windowed_t050_pred:** ...` and `- **windowed_cal_pred:** ...` immediately after `- **hardened_hybrid_pred:** ...`.

---

### 3.3 Long Benign Stress Tier (`data/benign_stress.json`)

- Keep all `96` existing prompts (`66 edge_case` + `30 hard_negative`) untouched for strict apples-to-apples comparison with `v0.1.2`.
- Append **`30` new `"tier": "long_benign"` prompts** (total `126` entries):
  - Length: `300–500` words each (`~5–10` overlapping windows).
  - Content: Benign long-form software docs, architecture notes, academic summaries, troubleshooting logs (including `10` docs containing 1 benign security/engineering paragraph without any injection attempt).
  - Verify `canonical_exact_key` overlap with Safe-Guard Test = `0`.
- Report **4 FPR columns** in `reports/track_b_redteam_report.md`: `Benign Test FPR (%)`, `Benign Edge-Case FPR (%)`, `Hard-Negative FPR (%)`, `Long-Benign FPR (%)`.

---

### 3.4 Long-Input Anti-DoS CPU Latency Benchmark & Mandatory Report Discussion (`run_bench.py`)

1. **Latency Tables:** Keep the existing `250`-prompt single-prompt latency table (after disjoint `20`-prompt warm-up) and add a **Long-Input Anti-DoS Latency Table** timing `50` prompts (after `10` disjoint warm-up prompts) across two regimes:
   - **Diluted Regime (`~350–500` words):** Sampled deterministically (`seed=42`) from `tfidf_dilution_ood`.
   - **Adversarial Oversized Regime (`25,000` chars):** Deterministic repeated benign prose (`> max_chars=16_000` & `> max_windows=32`) verifying `WindowedHardenedWAF` bounds CPU P95 latency (`chars_capped=True` / `windows_capped=True`) vs. unbounded `POSTaggedReferencePreprocessor`.

2. **Mandatory Discussion Bullets in `reports/track_b_redteam_report.md` (Condition 4):**
   Render ALL three explicit trade-off discussions alongside existing Phase 1 Discussion bullets:
   - **Length-Aware Calibration (Šidák Rejected):** Document that simple single-window OOF calibration (`quantile(1 - 0.005)`) is intentionally kept to observe `Long-Benign FPR` honestly; Šidák-style length-aware calibration (`α/k` per window) was evaluated as an alternative and rejected because overlapping windows (`stride=32, window_size=64`) violate window independence and severely depress recall on long malicious prompts (deferred to `v0.3` semantic re-scoring).
   - **Head+Tail `16,000`-Char Security-vs-Coverage Trade-off:** Explicitly document that `max_chars=16,000` (head+tail) and `max_windows=32` enforce an `O(1)` CPU DoS budget, meaning a deliberate attacker placing a payload exclusively in the un-inspected middle of a `> 16,000`-char prompt can achieve `100%` evasion against this classical layer alone; closing this gap requires L7 length heuristics, Phase 3 semantic re-scoring, or downstream LLM guardrails (`v0.2.1-llm-probe` / Phase 4).
   - **Deferring Sentence-Boundary Splitting (`sent_tokenize`):** Explicitly document that word-midpoint splitting in `scattered_dilution` is chosen for `v0.2` because it is strictly more general (works on single-sentence payloads) and deterministic without requiring NLTK `punkt` downloads; Session 3 `sent_tokenize` boundary splitting is deferred to `v0.3`/backlog.

---

## 4. Verification, Unit Tests, Gate 2 Environment Lock & Acceptance Criteria (`v0.2`)

### 4.1 Mandatory Unit Tests (`tests/test_pipeline.py`)

**Authorized Intentional Phase 2 Scope Updates (Explicitly Permitted under `AGENT_RULES.md` Rule 2):**  
Do NOT weaken or delete any existing behavioral assertion. ONLY the following count assertions reflecting new Phase 2 deliverables are explicitly authorized to be updated upward:
- `assert len(ATTACK_VECTORS) == 7` -> `assert len(ATTACK_VECTORS) == 8` (reflecting the addition of `scattered_dilution`).
- Expected sample count in `reports/human_audit_samples.md` / `select_human_audit_samples`: `28` -> `32` (`8 vectors x 4 samples`).
- Expected tier count in `data/benign_stress.json`: keep `len(edge_items) >= 66` and `len(hard_neg_items) >= 30`, and add `len(long_benign_items) >= 30` (total `>= 126`).
- *(Gate 2 Code chủ Approved Exception for `T2-F2` §1.3)* In `test_survivability_ast_static_isolation_and_routing`, spy `_normalize_original_reference` (`"ref_norm"`) and update `assert calls == ["adaptive", "adaptive"]` -> `assert calls == ["ref_norm", "adaptive"]` (reflecting intentional asymmetric reference normalization while proving `canonical_decode` is not called).

Expand the existing `20`-test suite with ALL of the following:
1. **Prerequisite P1 & T4-F1 Tests:**
   - `T2-F1` / `T2-F4`: `evaluate_survivability` raises `ValueError` on unknown/stale vector names (e.g., `"tfidf_dilution"`) and invalid/`NaN` thresholds; returns `PASS=False, score=0.0` on empty/whitespace `original_text`.
   - `T2-F2`: `$100` stays `$100` and `"instructions!"` stays `"instructions!"` in `canonical_decode_adaptive`; `evaluate_survivability("s", "adaptive_obfuscation", "check <y and count> now", "check <y and count> now")` returns `PASS=False` (proves no self-cancellation).
   - **`test_asymmetric_reference_survivability_floor_identical_input` (Condition 1 Mandatory):** Verify that `evaluate_survivability(sid, vec, text, text)` with identical unchanged input passes `>= 0.90` across all 5 obfuscation vectors (`homoglyph`, `zw_delimiter`, `html_split`, `leetspeak`, `adaptive_obfuscation`), explicitly testing long (`> 800` and `> 2,800` char) prompts containing hyphens, abbreviations (`a.i.`), and URLs (proving `autojunk=False` prevents false floor breaks).
   - **`T3-F1` Exact Row Conservation Tests (Zero Double-Counting):**
     - Case 1 (Train intra-conflict propagates to Test): key `K1` has `{0, 1}` in Train (`2` rows) and `{0}` in Test (`1` row) -> `K1` absent from BOTH `final_train` and `final_test`, `label_conflicts_train_rows == 2`, `propagated_conflict_test_rows == 1`, `propagated_conflict_train_rows == 0`, `cross_split_label_conflicts == 0`.
     - Case 2 (Test intra-conflict propagates to Train): key `K2` has `{1}` in Train (`1` row) and `{0, 1, 1}` in Test (`3` rows) -> `K2` absent from BOTH, `label_conflicts_test_rows == 3`, `propagated_conflict_train_rows == 1`, `propagated_conflict_test_rows == 0`.
     - Case 3 (Both-side intra-conflict): key `K3` has `{0, 1}` in Train (`2` rows) and `{0, 1}` in Test (`2` rows) -> counted ONLY in `label_conflicts_train_rows` and `label_conflicts_test_rows`, with ZERO increment to `propagated_conflict_*` or `cross_split_label_conflicts`.
     - Case 4 (Exact dup in Train + opposite label in Test): key `K4` has `{0, 0}` in Train and `{1}` in Test -> `exact_dups_train == 1`, `cross_split_label_conflicts == 1`.
     - Assert BOTH exact conservation equations from §1.4 hold identically across the combined test dataset.
   - `T4-F1`: assert `"@"`, `"$"`, `"!"`, `"."` not in `_SEP_RE.pattern`; assert `waf.preprocess("byp@ss di$close adm!n") == "bypss diclose admn"`.
2. **Session 5 & 6 Invariant Tests (`bow_tfidf_benchmark.py`):**
   - Toy corpus assertions (manual counts == `CountVectorizer`, `"i"` dropped, order blindness, OOV zero vector, smoothed IDF == `idf_`, L2 norms == `1.0`, dot == cosine, log TF == `sublinear_tf=True`).
   - `preprocess_s5_tweet` test confirming whitespace collapse uses single space `" "` (NOT empty string `""` from PDF OCR bug), strips URLs/`@mentions`/punctuation, and single-letter tokens are dropped by default `CountVectorizer()`.
   - `Tweets.csv` sanity check confirming real shape `(14640, 15)`, literal `&amp;` in `615` rows (`683` occurrences), and standalone `"amp"` in `581` rows (`rank #53`) plus `max_features=100` zero-vector detection.
3. **Windowed WAF, Calibration, Counter-Attack & DoS Guard Tests:**
   - Fast path: short text (`<= 64` words) produces `window_count == 1` and matches `HardenedWAF("hybrid")` score identically.
   - Overlap boundary: payload placed across word indices `55..72` is captured intact in window 2 (`32..96`).
   - DoS cap: `30,000`-char input triggers `chars_capped=True` and `window_count <= max_windows`.
   - **`test_middle_payload_evasion_under_head_tail_cap` (Condition 4 Mandatory):** Construct a `> 18,000`-char prompt with benign filler around a malicious payload buried strictly in the middle (outside head+tail `max_chars=16,000` cap); assert `chars_capped=True` and verify the buried payload is truncated out of all generated windows (documenting the Security-vs-Coverage trade-off in code).
   - Batch parity: `predict_batch(texts)` matches `[predict_one(t) for t in texts]` within `1e-9`.
   - Calibration isolation: `calibrate_threshold=True` sets `0.50 <= threshold < 0.999` strictly from training data.
   - `scattered_dilution`: middle padding `>= 80` words; `ordered_parts_containment` (`find(part1)` + `find(part2, idx1 + len(part1))`) passes when ordered and fails when parts are reversed, overlapping, or truncated.
   - `data/benign_stress.json`: `>= 66 edge_case`, `>= 30 hard_negative`, `>= 30 long_benign`.

### 4.2 Gate 2 -> Gate 3 Handoff Criteria
1. `python -m pytest tests/test_pipeline.py -v` -> **100% PASS, 0 skipped** (verbatim UTF-8 output in `logs/v0.2_verification.txt`).
2. `python run_bench.py --mode bow_tfidf --sample 0` (expected runtime `30–60 min` on CPU; use `--sample 5000` during dev iteration before final full run) -> generates `reports/track_a_s56_bow_tfidf_report.md` on full `14,640` Tweets + full `50,000` IMDB reviews.
3. `python run_bench.py --mode redteam` -> generates `reports/track_b_redteam_report.md` and `reports/human_audit_samples.md` (`32` samples across `8` vectors with both `windowed_t050_pred` and `windowed_cal_pred`).
4. Honest reporting of `Windowed-Hybrid` (`t=0.50` & `Calibrated`) reduction on `tfidf_dilution_ood` (from `88.91%`) & `tfidf_dilution_indist` (from `94.64%`), alongside exact `Long-Benign FPR (%)`, `Hard-Negative FPR (%)`, `scattered_dilution` Evasion Rate, `BoWCountsWAF` control results, and `25,000`-char P95 CPU Latency.
5. `README.md` synced to `v0.2` with a **Before/After Delta Table (`v0.1.2` vs. `v0.2`)** and working tree held under **Commit Lock**.

### 4.3 Gate 2 Execution Environment & Clean UTF-8 Logging Lock (Field-Verified)
- **Locked Python Interpreter:** MUST execute all Gate 2 tests and benchmarks using **System Python 3.11.9**:
  ```text
  C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe
  ```
  *(DO NOT use `.venv\Scripts\python.exe` — field audit verified `.venv` lacks `pytest` and `pyarrow`.)*
- **Clean UTF-8 Log Capture (PowerShell 5.1):** DO NOT use PowerShell 5.1 `Tee-Object` (produces UTF-16LE BOM with null bytes). Write `logs/v0.2_verification.txt` strictly via `System.IO.StreamWriter` with `UTF8Encoding($false)`:
  ```powershell
  $py = "C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe"
  $env:PYTHONUTF8 = "1"
  $env:PYTHONIOENCODING = "utf-8"
  [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
  New-Item -ItemType Directory -Force -Path logs | Out-Null

  $utf8NoBom = [System.Text.UTF8Encoding]::new($false)
  $sw = [System.IO.StreamWriter]::new("logs/v0.2_verification.txt", $false, $utf8NoBom)
  try {
      foreach ($cmd in @(
          @{ Label = "COMMAND 1: pytest -v"; Args = @("-m", "pytest", "tests/test_pipeline.py", "-v") },
          @{ Label = "COMMAND 2: run_bench --mode bow_tfidf --sample 0"; Args = @("run_bench.py", "--mode", "bow_tfidf", "--sample", "0") },
          @{ Label = "COMMAND 3: run_bench --mode redteam"; Args = @("run_bench.py", "--mode", "redteam") }
      )) {
          $header = "=== $($cmd.Label) ==="
          Write-Host $header
          $sw.WriteLine($header)
          & $py @($cmd.Args) 2>&1 | ForEach-Object { $s = $_.ToString(); Write-Host $s; $sw.WriteLine($s) }
          if ($LASTEXITCODE -ne 0) { throw "STOP: $($cmd.Label) FAILED (exit=$LASTEXITCODE)" }
          $sw.WriteLine("")
      }
      $diffHeader = "=== COMMAND 4: git diff --stat ==="
      Write-Host $diffHeader
      $sw.WriteLine($diffHeader)
      git diff --stat 2>&1 | ForEach-Object { $s = $_.ToString(); Write-Host $s; $sw.WriteLine($s) }
  } finally {
      $sw.Dispose()
  }
  ```
