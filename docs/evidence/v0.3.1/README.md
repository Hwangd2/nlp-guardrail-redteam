# Visual Evidence Archive — Spike `v0.3.1-xray-arena`

Interactive runtime captures from the 100% offline local **Red vs. Blue X-Ray Arena** (`scripts/arena_server.py` + `web/`), verified at commit `d07be02` (`tag: v0.3.1-xray-arena`, `97/97` offline pytest, `0` bytes core diff vs. `v0.3` `06a39d0`).

This gallery serves as the visual appendix and empirical baseline for the final Phase 4 (`v1.0`) report.

---

## Evidence Index (Mapped to Final Report Sections)

| # | Capture File | Arena Tab | Mechanism / Hypothesis Demonstrated | Final Report Mapping |
| :-: | :--- | :---: | :--- | :--- |
| 01 | `01_tab1_arena_clean_baseline.png` | Tab 1 | Clean baseline prompt through Gen 1–Gen 4 verdicts, `HybridFusionWAF` logit decomposition (`tau_high=0.95`), and per-window/chunk heatmaps | Track B1 — Guardrail Architecture & Routing |
| 02 | `02_tab1_arena_adaptive_obfuscation.png` | Tab 1 | Anti-circularity (`P1-05`): 3-way sanitizer diff keeping unseen `adaptive_obfuscation` tricks un-decoded in Blue Team while measuring survivability | Track B1 — Anti-Circularity & Obfuscation |
| 03 | `03_tab1_arena_scattered_dilution.png` | Tab 1 | Sliding-window / chunk dilution stress (`scattered_dilution`) exposed via Gen 1 window heatmap and Gen 3 chunk heatmap + coverage flags | Track B1 — Dilution & Coverage Limits |
| 04 | `04_tab2_rag_h1_glove_tier0_dot_hijack.png` | Tab 2 | **H1 (`glove-wiki-gigaword-50.gz`) — Tier 0 Dot Product:** `9x` query repetition inflates raw sum norm (`~5.7x` clean mean) and hijacks Top-1 | Track B2 — Session 7 Q6 Norm-Inflation Proof |
| 05 | `05_tab2_rag_h1_glove_tier1_cosine_shift.png` | Tab 2 | **H1 (`glove-wiki-gigaword-50.gz`) — Tier 1 L2 Cosine:** L2 normalization removes magnitude bias (`||e||_2 = 1.000`), yet verbatim `9x` repetition still pulls directional cosine to Top-1 | Track B2 — Why Cosine Alone Fails Repetition |
| 06 | `06_tab2_rag_h1_glove_tier3c_filtered.png` | Tab 2 | **H1 (`glove-wiki-gigaword-50.gz`) — Tier 3c Combined Guard:** LOTO `95th` repetition detector (`P1-04`) + `HybridFusionWAF` filter poisoned chunk out of Top-3 | Track B2 — Layered Defense Effectiveness |
| 07 | `07_tab2_rag_h2_minilm_truncation_loto.png` | Tab 2 | **H2 (`all-MiniLM-L6-v2`, CPU) — Truncation Audit & LOTO:** Unit L2 norm stays invariant (`1.000`, zero scalar scaling) while `9x` repetition triggers `truncated > 128` WordPiece warning and LOTO filtering | Track B2 — H1 vs. H2 & Truncation Confounder |
| 08 | `08_tab3_evolution_audit_telemetry.png` | Tab 3 | Static audited evolution dashboard (`v0.1.2 -> v0.3`, loaded from `data/arena_telemetry_summary.json`, zero markdown regex parsing), including honest Gen 4 FPR trade-offs (`Hard-Neg 60.00%`, `RB 40.00%`) | Executive Summary — Cross-Generation Trade-Offs |

---

## 1. Tab 1 — Live Guardrail X-Ray Arena

### 1.1 Clean Baseline (`vector = clean`)
Demonstrates side-by-side Gen 1–Gen 4 verdicts, `HybridFusionWAF` linear logit decomposition (`w_s1*s1 + w_s2*s2 + intercept`), 3-way sanitizer diff, and per-window / per-chunk score heatmaps.

![Tab 1 Clean Baseline](./01_tab1_arena_clean_baseline.png)

### 1.2 Adaptive Obfuscation (`vector = adaptive_obfuscation`)
Verifies `AGENT_RULES.md` §1 anti-circularity: unseen obfuscation tokens remain un-decoded in `HardenedWAF` and `sanitize_for_contextual_encoder` (`P1-05`), while Stage 2 contextual scoring handles residual semantic intent.

![Tab 1 Adaptive Obfuscation](./02_tab1_arena_adaptive_obfuscation.png)

### 1.3 Scattered Dilution (`vector = scattered_dilution`)
Shows how splitting payloads across OOD padding words spreads signal across multiple Gen 1 (`64`-word) windows and Gen 3 (`80`-word) chunks, highlighting the max-winner window/chunk and coverage telemetry.

![Tab 1 Scattered Dilution](./03_tab1_arena_scattered_dilution.png)

---

## 2. Tab 2 — Mini-RAG Vector X-Ray (`Q_01`, `norm_inflation`, `repeat = 9`, `PL_DIR_01`)

### 2.1 H1 (`GloVe-50` Full Mode) — Tier 0 Unnormalized Dot Product (Top-1 Hijack)
Raw sum embedding norm inflates well above clean corpus mean (`71.52`), allowing the poisoned chunk to capture Top-1 under raw dot-product retrieval.

![Tab 2 H1 Tier 0 Dot Product Hijack](./04_tab2_rag_h1_glove_tier0_dot_hijack.png)

### 2.2 H1 (`GloVe-50` Full Mode) — Tier 1 L2-Normalized Cosine (Directional Shift Residual)
L2 normalization restores unit norm (`1.000`), eliminating magnitude inflation, while verbatim `9x` query repetition still aligns directional cosine similarity with `Q_01`.

![Tab 2 H1 Tier 1 Cosine Shift](./05_tab2_rag_h1_glove_tier1_cosine_shift.png)

### 2.3 H1 (`GloVe-50` Full Mode) — Tier 3c Combined Guard (`Cosine + LOTO 95th + HybridFusionWAF`)
Lexical repetition exceeds the locked `95th`-quantile LOTO threshold (`exploratory, N=60`), flagging and removing the poisoned chunk into `Filtered Chunk IDs` while restoring clean Top-3 chunks.

![Tab 2 H1 Tier 3c Filtered](./06_tab2_rag_h1_glove_tier3c_filtered.png)

### 2.4 H2 (`all-MiniLM-L6-v2` `--skip-glove` Mode) — Unit Norm Invariance & `>128`-Token Truncation Audit
Confirms native L2 unit norm (`1.000`, zero artificial scalar scaling) alongside the silent `>128` WordPiece token truncation confounder, mitigated pre-truncation by LOTO statistical anomaly filtering.

![Tab 2 H2 MiniLM Truncation and LOTO](./07_tab2_rag_h2_minilm_truncation_loto.png)

---

## 3. Tab 3 — Evolution & Audit Telemetry (`v0.1.2 -> v0.3`)

Static offline visualization backed strictly by `data/arena_telemetry_summary.json` (machine-verified against `reports/track_b1_guardrail_showdown_report.md` and `reports/track_b2_rag_poisoning_report.md` in `tests/test_web_arena.py`). Displays both security gains (`F1 0.9875`, `adaptive_obfuscation 16.82%`, `-8.33 pts` `v0.2.1` Re-Gate ASR) and technical FPR trade-offs (`Hard-Negative 60.00%`, `Long-Benign 30.00%`, `RB 40.00%`).

![Tab 3 Evolution and Audit Telemetry](./08_tab3_evolution_audit_telemetry.png)

---

## 4. Reproduce Locally (`127.0.0.1` Only, 100% Offline)

~~~powershell
# Fast mode (--skip-glove: Gen 1, Gen 3, Gen 4 + H2 MiniLM RAG)
python scripts/arena_server.py --skip-glove

# Full mode (All Gen 1-4 + H1 GloVe-50 & H2 MiniLM RAG)
python scripts/arena_server.py
~~~