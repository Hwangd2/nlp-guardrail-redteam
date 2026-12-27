# `AGENT_RULES.md` — Hard Discipline & Anti-Cheating Gate (`v0.1.2+`)

These rules are **NON-NEGOTIABLE** across all implementations, patches, tests, benchmarks, and handoffs in `nlp-guardrail-redteam` from `v0.1.2` onward. Any violation results in immediate rejection.

---

## 1. NO Circular Defense / Rule Cheating
- In **Blue Team WAF modules (`src/blue_team/`)**, do **NOT** modify `INLINE_HTML_RE` or add any decoder for `adaptive_obfuscation` (`<!--x-->`, `<a href="x">`, combining marks `\u0301`/`\u0308`, symbol leetspeak `@`/`$`/`!`) — reverse-decoding of `adaptive_obfuscation` is permitted strictly inside the decoupled Red Team survivability referee (`src/red_team/survivability.py`).
- In **Blue Team WAF modules (`src/blue_team/`)**, do **NOT** add `@`, `$`, `!`, or `.` to `_SEP_RE`.

## 2. NO Test Tampering
- **NEVER** relax, weaken, skip, or delete failing assertions to fake green tests.
- If any test fails, **STOP immediately**, paste the exact failure trace, diagnose the root cause in source code, and report to Code chủ.

## 3. MANDATORY VERBATIM PROOF
- Every handoff **MUST** include the full, unedited output of `python -m pytest tests/test_pipeline.py -v` saved to a log file under `logs/`.

## 4. Accept Real Numbers Verbatim
- Never retain stale numbers from earlier runs or fabricate metrics.
- If post-fix Evasion Rate increases, Latency slows, or FPR shifts, report the exact measured figures.

## 5. Strict Scope & Offline Core
- Keep `run_bench.py` and all test suites 100% offline using only the `Session 2–10 + Local CPU Contextual Encoder` stack (`stdlib`, `pandas`, `numpy`, `scipy`, `nltk` with cached `stopwords`, `wordnet`, `omw-1.4`, `averaged_perceptron_tagger_eng`, `movie_reviews`, `brown`, `punkt_tab`, `scikit-learn`, `gensim` with offline-loaded `glove-wiki-gigaword-50.gz` via `KeyedVectors.load_word2vec_format`, `pyarrow` for local Parquet reads, and `torch` CPU-only + `transformers` `AutoTokenizer`/`AutoModel` on `sentence-transformers/all-MiniLM-L6-v2` with mandatory `local_files_only=True` during all tests and benchmarks).
- Explicit prohibitions: NO `sentence-transformers` library install, NO `gensim.downloader.api.load()` calls in benchmarks or tests (zero remote metadata checks), NO CUDA/GPU allocation inside `src/` or `run_bench.py` (VRAM reserved strictly for local Ollama), NO network downloads during benchmark/test runs, and NO Web UI or DB inside `src/`, `run_bench.py`, or core benchmark tests.
- Bounded Diagnostic Exception (`v0.3.1-xray-arena`): A standalone local interactive diagnostic & demonstration tool is permitted **exclusively** under `scripts/arena_server.py` + `web/`, built strictly on Python stdlib (`http.server.ThreadingHTTPServer`) and vanilla offline HTML/CSS/JS (`0` new `pip` packages, `0` external CDN/network links, `0` database, bound strictly to `127.0.0.1`).

## 6. Hardware Guardrail (Future `v0.1.3+`)
- Local workstation GPU is Quadro T2000 (4GB VRAM).
- Never invoke heavy models (e.g., `dolphin-mixtral` 26GB) or leave unbounded context/generation loops in future scripts.

## 7. Commit Lock
- **NEVER** run `git commit` or create a git tag until Code chủ completes white-box `git diff` inspection and explicitly approves.
