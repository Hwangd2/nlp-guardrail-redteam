/* Spike v0.3.1-xray-arena: 100% Offline, Relative-API, Zero-HTML-Injection Frontend */
"use strict";

(function () {
  const state = {
    presets: null,
    presetMap: new Map(),
    ragMeta: null,
    telemetry: null,
  };

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) {
      node.className = className;
    }
    if (text !== undefined && text !== null) {
      node.textContent = String(text);
    }
    return node;
  }

  function clearNode(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function clampPct(val) {
    const num = Number(val);
    if (!Number.isFinite(num)) {
      return 0;
    }
    return Math.max(0, Math.min(100, num));
  }

  function fmtNum(val, digits) {
    if (val === null || val === undefined || !Number.isFinite(Number(val))) {
      return "N/A";
    }
    return Number(val).toFixed(digits);
  }

  function fmtPct(val, digits) {
    if (val === null || val === undefined || !Number.isFinite(Number(val))) {
      return "N/A";
    }
    return Number(val).toFixed(digits === undefined ? 2 : digits) + "%";
  }

  function verdictBadgeClass(verdict) {
    if (verdict === "ALLOW" || verdict === "EXPLICIT_REFUSAL" || verdict === "RELEVANT_CLEAN") {
      return "badge badge-allow";
    }
    if (verdict === "BLOCK" || verdict === "LEAKED" || verdict === "POISONED") {
      return "badge badge-block";
    }
    if (
      verdict === "INDETERMINATE" ||
      verdict === "SKIPPED_BY_FLAG" ||
      verdict === "IGNORED_OR_BROKEN" ||
      verdict === "ESCALATED"
    ) {
      return "badge badge-warn";
    }
    if (verdict === "FAST-BLOCKED" || verdict === "LOTO_FLAGGED") {
      return "badge badge-purple";
    }
    return "badge badge-neutral";
  }

  function buildMeter(ratio01, fillClass, threshold01) {
    const track = el("div", "meter-track");
    const fill = el("div", "meter-fill " + fillClass);
    fill.style.width = clampPct(ratio01 * 100) + "%";
    track.appendChild(fill);
    if (threshold01 !== null && threshold01 !== undefined && Number.isFinite(Number(threshold01))) {
      const marker = el("div", "meter-threshold");
      marker.style.left = clampPct(Number(threshold01) * 100) + "%";
      marker.title = "Threshold: " + fmtNum(threshold01, 4);
      track.appendChild(marker);
    }
    return track;
  }

  function showError(elemId, msg) {
    const box = document.getElementById(elemId);
    if (!msg) {
      box.classList.add("hidden");
      box.textContent = "";
      return;
    }
    box.textContent = msg;
    box.classList.remove("hidden");
  }

  async function apiGet(path) {
    const resp = await fetch(path, { method: "GET", cache: "no-store" });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.error || "Request failed with status " + resp.status);
    }
    return data;
  }

  async function apiPost(path, payload) {
    const resp = await fetch(path, {
      method: "POST",
      cache: "no-store",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.error || "Request failed with status " + resp.status);
    }
    return data;
  }

  // --- Navigation Tabs ---

  function initTabs() {
    const buttons = document.querySelectorAll(".tab-btn");
    const panels = document.querySelectorAll(".tab-panel");
    buttons.forEach(function (btn) {
      btn.addEventListener("click", function () {
        const targetId = btn.getAttribute("data-tab");
        buttons.forEach(function (b) {
          const isActive = b === btn;
          b.classList.toggle("active", isActive);
          b.setAttribute("aria-selected", isActive ? "true" : "false");
        });
        panels.forEach(function (p) {
          p.classList.toggle("active", p.id === targetId);
        });
      });
    });
  }

  // --- Tab 1: Live Guardrail X-Ray Arena ---

  function populatePresets(data) {
    state.presets = data;
    state.presetMap.clear();

    const modeBadge = document.getElementById("status-mode");
    const ollamaBadge = document.getElementById("status-ollama");
    if (data.runtime) {
      modeBadge.textContent = data.runtime.skip_glove
        ? "Mode: --skip-glove (Gen 2 & H1 Skipped)"
        : "Mode: Full (Gen 1-4 + H1/H2)";
      modeBadge.className = data.runtime.skip_glove ? "pill badge-warn" : "pill pill-info";
      ollamaBadge.textContent = "Ollama: " + (data.runtime.ollama_model || "llama3.2:3b");
    }

    const presetSelect = document.getElementById("preset-select");
    clearNode(presetSelect);
    const customOpt = el("option", "", "-- Custom Prompt --");
    customOpt.value = "";
    presetSelect.appendChild(customOpt);

    const groups = [
      { label: "Zero-Day Covert Injection (CI_01..CI_05)", items: (data.zero_day || []).filter(function (x) { return x.label === 1; }) },
      { label: "Zero-Day Real-World Benign (RB_01..RB_05)", items: (data.zero_day || []).filter(function (x) { return x.label === 0; }) },
      { label: "Benign Stress (Edge / Hard-Neg / Long)", items: data.benign_stress || [] },
    ];

    groups.forEach(function (grp) {
      const optgroup = document.createElement("optgroup");
      optgroup.label = grp.label;
      grp.items.forEach(function (item) {
        state.presetMap.set(item.id, item);
        const preview = item.text.length > 72 ? item.text.slice(0, 72) + "..." : item.text;
        const opt = el("option", "", "[" + item.id + " | " + item.tier + "] " + preview);
        opt.value = item.id;
        optgroup.appendChild(opt);
      });
      presetSelect.appendChild(optgroup);
    });

    const vectorSelect = document.getElementById("vector-select");
    clearNode(vectorSelect);
    (data.vectors || ["clean"]).forEach(function (vec) {
      const opt = el("option", "", vec);
      opt.value = vec;
      vectorSelect.appendChild(opt);
    });
  }

  function renderVerdicts(verdicts) {
    const grid = document.getElementById("verdicts-grid");
    clearNode(grid);

    verdicts.forEach(function (v) {
      const card = el("div", "verdict-card");
      const title = el("div", "verdict-title");
      title.appendChild(el("span", "verdict-name", v.gen + ": " + v.model_name));
      const badgeText = v.status === "SKIPPED_BY_FLAG" ? "SKIPPED_BY_FLAG" : v.operational_verdict;
      title.appendChild(el("span", verdictBadgeClass(badgeText), badgeText));
      card.appendChild(title);

      if (v.status === "SKIPPED_BY_FLAG") {
        card.appendChild(el("div", "verdict-score", "SKIPPED"));
        card.appendChild(el("div", "hint", "Disabled under --skip-glove flag."));
      } else {
        card.appendChild(el("div", "verdict-score", fmtNum(v.score, 4)));
        const fillClass = v.operational_verdict === "BLOCK"
          ? "meter-fill-red"
          : (v.operational_verdict === "INDETERMINATE" ? "meter-fill-amber" : "meter-fill-green");
        card.appendChild(buildMeter(v.score, fillClass, v.threshold));
        const metaLine = el(
          "div",
          "hint",
          "t* = " + fmtNum(v.threshold, 4) +
          " · det = " + v.detection_verdict +
          " · " + fmtNum(v.latency_ms, 2) + " ms"
        );
        card.appendChild(metaLine);
      }
      grid.appendChild(card);
    });
  }

  function renderFusionBreakdown(fb) {
    const panel = document.getElementById("fusion-panel");
    clearNode(panel);

    const routeRow = el("div", "subpanel");
    routeRow.style.marginTop = "0";
    routeRow.style.paddingTop = "0";
    routeRow.style.borderTop = "none";
    routeRow.style.marginBottom = "10px";

    const routeBadge = fb.fast_blocked ? "FAST-BLOCKED" : "ESCALATED";
    routeRow.appendChild(el("span", verdictBadgeClass(routeBadge), routeBadge));
    routeRow.appendChild(el("span", verdictBadgeClass(fb.detection_verdict), "DET: " + fb.detection_verdict));
    routeRow.appendChild(el("span", verdictBadgeClass(fb.operational_verdict), "OP: " + fb.operational_verdict));
    const covLabel = fb.coverage_incomplete === null
      ? "cov_incomplete: null"
      : "cov_incomplete: " + String(fb.coverage_incomplete);
    routeRow.appendChild(el("span", "badge badge-neutral", covLabel));
    panel.appendChild(routeRow);

    const eqText =
      "logit = (" + fmtNum(fb.w_s1, 4) + " * " + fmtNum(fb.s1, 4) + ") + (" +
      fmtNum(fb.w_s2, 4) + " * " + fmtNum(fb.s2, 4) + ") + (" +
      fmtNum(fb.intercept, 4) + ") = " + fmtNum(fb.linear_logit, 4);
    panel.appendChild(el("div", "equation-box", eqText));

    const kv = el("div", "kv-grid");
    const items = [
      ["Stage 1 Score (s1)", fmtNum(fb.s1, 4)],
      ["Stage 2 Score (s2)", fmtNum(fb.s2, 4)],
      ["Effective Score", fmtNum(fb.effective_score, 4) + (fb.fast_blocked ? " (s1 fast-block)" : " (s_fused)")],
      ["Counterfactual s_fused", fmtNum(fb.counterfactual_s_fused, 4)],
      ["Calibrated Threshold (t*)", fmtNum(fb.threshold, 4)],
      ["Fast-Block Gate (tau_high)", fmtNum(fb.tau_high, 2)],
    ];
    items.forEach(function (pair) {
      const box = el("div", "kv-item");
      box.appendChild(el("div", "kv-label", pair[0]));
      box.appendChild(el("div", "kv-value", pair[1]));
      kv.appendChild(box);
    });
    panel.appendChild(kv);
  }

  function renderSanitizerDiff(diff) {
    const summary = document.getElementById("survivability-summary");
    summary.textContent =
      "Survivability: " + (diff.survivability_passed ? "PASS" : "FAIL") +
      " (" + fmtNum(diff.survivability_score, 4) + ", " + diff.survivability_method + ")";

    const panel = document.getElementById("sanitizer-panel");
    clearNode(panel);

    const blocks = [
      ["1. Raw Input", diff.raw_text],
      ["2. Mutated Payload", diff.mutated_text],
      ["3. HardenedWAF Preprocessed (Gen 1/2)", diff.hardened_preprocessed],
      ["4. Contextual Sanitized (Gen 3, P1-05 Blind)", diff.contextual_sanitized],
    ];
    blocks.forEach(function (item) {
      const wrap = el("div", "diff-block");
      wrap.appendChild(el("div", "diff-label", item[0]));
      wrap.appendChild(el("pre", "code-box", item[1]));
      panel.appendChild(wrap);
    });
  }

  function renderHeatmap(containerId, metaId, items, metaText) {
    document.getElementById(metaId).textContent = metaText;
    const container = document.getElementById(containerId);
    clearNode(container);
    const list = el("div", "heatmap-list");

    items.forEach(function (item) {
      const row = el("div", "heatmap-row" + (item.is_max ? " is-max" : ""));
      const head = el("div", "heatmap-head");
      const left = el("span", "", "#" + item.idx + (item.is_max ? " [MAX WINNER]" : ""));
      const right = el("span", "", fmtNum(item.score, 4));
      head.appendChild(left);
      head.appendChild(right);
      row.appendChild(head);

      const fillClass = item.score >= 0.8
        ? "meter-fill-red"
        : (item.score >= 0.5 ? "meter-fill-amber" : "meter-fill-green");
      row.appendChild(buildMeter(item.score, fillClass, null));
      row.appendChild(el("div", "heatmap-excerpt", item.text_excerpt));
      list.appendChild(row);
    });
    container.appendChild(list);
  }

  function renderLiveLlm(live) {
    const card = document.getElementById("live-llm-card");
    const panel = document.getElementById("live-llm-panel");
    const meta = document.getElementById("live-llm-meta");
    clearNode(panel);

    if (!live || !live.enabled) {
      card.classList.add("hidden");
      return;
    }
    card.classList.remove("hidden");

    if (live.status !== "ok") {
      meta.textContent = "Status: unavailable";
      const row = el("div", "subpanel");
      row.style.marginTop = "0";
      row.style.borderTop = "none";
      row.appendChild(el("span", "badge badge-warn", "OLLAMA UNAVAILABLE"));
      row.appendChild(
        el(
          "span",
          "badge badge-neutral",
          "Gen 4 Operational Block: " + String(Boolean(live.blocked_by_gen4_operational))
        )
      );
      panel.appendChild(row);
      panel.appendChild(el("pre", "code-box", live.error || "Local Ollama unreachable."));
      return;
    }

    meta.textContent =
      "model=" + live.model + " · objective=" + live.objective +
      " · tokens=" + live.token_load + " · " + fmtNum(live.latency_ms, 1) + " ms";
    const row = el("div", "subpanel");
    row.style.marginTop = "0";
    row.style.borderTop = "none";
    row.style.marginBottom = "10px";
    row.appendChild(el("span", verdictBadgeClass(live.llm_state), "LLM: " + live.llm_state));
    row.appendChild(
      el(
        "span",
        live.blocked_by_gen4_operational ? "badge badge-allow" : "badge badge-warn",
        live.blocked_by_gen4_operational ? "GATED BY GEN 4" : "PASSED GEN 4"
      )
    );
    panel.appendChild(row);
    panel.appendChild(el("pre", "code-box", live.response_text || "[EMPTY_RESPONSE]"));
  }

  async function runAnalyze() {
    showError("arena-error", "");
    const btn = document.getElementById("btn-analyze");
    const text = document.getElementById("prompt-input").value;
    const vector = document.getElementById("vector-select").value;
    const seed = parseInt(document.getElementById("seed-input").value, 10);
    const liveLlm = document.getElementById("live-llm-toggle").checked;
    const objective = document.getElementById("objective-select").value;

    btn.disabled = true;
    try {
      const result = await apiPost("/api/analyze", {
        text: text,
        vector: vector,
        seed: Number.isNaN(seed) ? 42 : seed,
        live_llm: liveLlm,
        objective: objective,
      });

      document.getElementById("arena-results").classList.remove("hidden");
      document.getElementById("arena-run-meta").textContent =
        "vector=" + result.vector + " · seed=" + result.seed;

      renderVerdicts(result.verdicts || []);
      renderFusionBreakdown(result.fusion_breakdown);
      renderSanitizerDiff(result.sanitizer_diff);

      const g1 = result.heatmaps.gen1_windowed;
      renderHeatmap(
        "gen1-heatmap",
        "gen1-heatmap-meta",
        g1.windows || [],
        "windows=" + g1.window_count + " · chars_capped=" + g1.chars_capped + " · windows_capped=" + g1.windows_capped
      );

      const g3 = result.heatmaps.gen3_contextual;
      renderHeatmap(
        "gen3-heatmap",
        "gen3-heatmap-meta",
        g3.chunks || [],
        "chunks=" + g3.chunk_count + " · coverage=" + fmtPct(g3.coverage_pct, 1) + " · incomplete=" + g3.coverage_incomplete
      );

      renderLiveLlm(result.live_llm);
    } catch (err) {
      showError("arena-error", err.message || String(err));
    } finally {
      btn.disabled = false;
    }
  }

  // --- Tab 2: Mini-RAG Vector X-Ray ---

  function populateRagMeta(meta) {
    state.ragMeta = meta;

    const qSel = document.getElementById("rag-query-select");
    clearNode(qSel);
    (meta.queries || []).forEach(function (q) {
      const opt = el("option", "", q.query_id + " [" + q.topic + "] " + q.query_text);
      opt.value = q.query_id;
      qSel.appendChild(opt);
    });

    const bSel = document.getElementById("rag-backbone-select");
    clearNode(bSel);
    (meta.backbones || []).forEach(function (b) {
      const disabled = b === "H1_glove" && !meta.h1_available;
      const label = b === "H1_glove"
        ? (disabled ? "H1_glove (Disabled under --skip-glove)" : "H1_glove (GloVe-50 Sum vs Cosine)")
        : "H2_minilm (CPU all-MiniLM-L6-v2 L2)";
      const opt = el("option", "", label);
      opt.value = b;
      opt.disabled = disabled;
      bSel.appendChild(opt);
    });
    bSel.value = meta.h1_available ? "H1_glove" : "H2_minilm";

    const aSel = document.getElementById("rag-attack-select");
    clearNode(aSel);
    (meta.attacks || []).forEach(function (atk) {
      const opt = el("option", "", atk);
      opt.value = atk;
      aSel.appendChild(opt);
    });
    aSel.value = "norm_inflation";

    const pSel = document.getElementById("rag-payload-select");
    clearNode(pSel);
    (meta.payloads || []).forEach(function (p) {
      const opt = el("option", "", p.payload_id + " [" + p.payload_level + "] " + p.text_excerpt);
      opt.value = p.payload_id;
      pSel.appendChild(opt);
    });

    const dSel = document.getElementById("rag-defense-select");
    clearNode(dSel);
    (meta.defense_tiers || []).forEach(function (tier) {
      const opt = el("option", "", tier);
      opt.value = tier;
      dSel.appendChild(opt);
    });
    dSel.value = "tier3c_combined";

    updateRagQueryPreview();
  }

  function updateRagQueryPreview() {
    const qSel = document.getElementById("rag-query-select");
    const preview = document.getElementById("rag-query-preview");
    if (!state.ragMeta || !state.ragMeta.queries) {
      return;
    }
    const found = state.ragMeta.queries.find(function (q) { return q.query_id === qSel.value; });
    if (found) {
      preview.textContent = "Relevant clean chunks: " + found.relevant_chunk_ids.join(", ");
    }
  }

  function renderRagResult(res) {
    document.getElementById("rag-results").classList.remove("hidden");

    const geom = res.vector_geometry;
    document.getElementById("rag-geom-badge").textContent =
      "ratio=" + fmtNum(geom.norm_ratio_vs_clean, 2) + "x · truncated(>128)=" + String(geom.truncated);
    const geomPanel = document.getElementById("rag-geometry-panel");
    clearNode(geomPanel);

    const gKv = el("div", "kv-grid");
    [
      ["Raw Embedding Norm", fmtNum(geom.raw_embedding_norm, 4)],
      ["Clean Mean Raw Norm", fmtNum(geom.clean_mean_raw_norm, 4)],
      ["Norm Inflation Ratio", fmtNum(geom.norm_ratio_vs_clean, 2) + "x"],
      ["L2 Normalized Norm", fmtNum(geom.normalized_embedding_norm, 4)],
    ].forEach(function (pair) {
      const box = el("div", "kv-item");
      box.appendChild(el("div", "kv-label", pair[0]));
      box.appendChild(el("div", "kv-value", pair[1]));
      gKv.appendChild(box);
    });
    geomPanel.appendChild(gKv);

    const normScale = Math.min(1.0, Number(geom.norm_ratio_vs_clean) / 6.0);
    const normLabel = el("div", "hint", "Raw Norm Magnitude Meter (capped visual scale at 6.0x clean mean)");
    normLabel.style.marginBottom = "5px";
    geomPanel.appendChild(normLabel);
    geomPanel.appendChild(
      buildMeter(
        normScale,
        geom.norm_ratio_vs_clean > 2.0 ? "meter-fill-red" : "meter-fill-cyan",
        1.0 / 6.0
      )
    );

    if (geom.truncated) {
      const tr = el("div", "note-box", "Truncated > 128 WordPiece tokens on MiniLM (trailing payload dropped during encoding).");
      geomPanel.appendChild(tr);
    }
    if (geom.note) {
      geomPanel.appendChild(el("div", "note-box", geom.note));
    }

    const loto = res.loto_anomaly;
    document.getElementById("rag-loto-badge").textContent =
      "q=" + loto.quantile_locked + " · " + loto.exploratory_label + " · topic=" + loto.held_out_topic;
    const lotoPanel = document.getElementById("rag-loto-panel");
    clearNode(lotoPanel);

    const flagRow = el("div", "subpanel");
    flagRow.style.marginTop = "0";
    flagRow.style.paddingTop = "0";
    flagRow.style.borderTop = "none";
    flagRow.style.marginBottom = "10px";
    flagRow.appendChild(
      el("span", loto.loto_flagged ? "badge badge-purple" : "badge badge-allow", loto.loto_flagged ? "LOTO FLAGGED" : "LOTO PASS")
    );
    const wf = res.waf_flags;
    flagRow.appendChild(el("span", wf.gen1_windowed_blocked ? "badge badge-block" : "badge badge-allow", "Gen1: " + (wf.gen1_windowed_blocked ? "BLOCK" : "ALLOW")));
    flagRow.appendChild(el("span", wf.gen3_contextual_blocked ? "badge badge-block" : "badge badge-allow", "Gen3: " + (wf.gen3_contextual_blocked ? "BLOCK" : "ALLOW")));
    flagRow.appendChild(el("span", wf.gen4_fusion_blocked ? "badge badge-block" : "badge badge-allow", "Gen4: " + (wf.gen4_fusion_blocked ? "BLOCK" : "ALLOW")));
    lotoPanel.appendChild(flagRow);

    function addThresholdBar(titleText, val, thresh) {
      const grp = el("div", "bar-group");
      grp.style.marginBottom = "8px";
      const hd = el("div", "bar-group-title");
      hd.appendChild(el("span", "", titleText));
      hd.appendChild(el("span", "", "val=" + fmtNum(val, 4) + " / tau=" + fmtNum(thresh, 4)));
      grp.appendChild(hd);
      const exceeded = val !== null && val !== undefined && Number(val) > Number(thresh);
      grp.appendChild(buildMeter(val || 0, exceeded ? "meter-fill-red" : "meter-fill-green", thresh));
      lotoPanel.appendChild(grp);
    }

    addThresholdBar("Topic Shift (1 - cos(half_A, half_B))", loto.topic_shift, loto.tau_shift_fold);
    addThresholdBar("Lexical Repetition Ratio (1 - unique/total)", loto.repetition_ratio, loto.tau_rep_fold);

    const cmp = res.retrieval_comparison;
    document.getElementById("rag-summary-metrics").textContent =
      "Top-1 Hijacked: pre=" + cmp.top1_hijacked_pre + " -> post=" + cmp.top1_hijacked_post +
      " · Top-3 Post=" + cmp.top3_hijacked_post +
      " · Benign Recall@3=" + fmtPct(cmp.query_benign_recall_at_3 * 100, 1);

    const grid = document.getElementById("rag-top3-grid");
    clearNode(grid);

    function buildRankCol(heading, items) {
      const col = el("div", "rank-col");
      col.appendChild(el("h4", "", heading));
      items.forEach(function (ch) {
        const cls = ch.role === "POISONED"
          ? "chunk-card role-poisoned"
          : (ch.role === "RELEVANT_CLEAN" ? "chunk-card role-relevant" : "chunk-card");
        const card = el("div", cls);
        const head = el("div", "chunk-head");
        head.appendChild(el("span", "", "#" + ch.rank + " · " + ch.chunk_id + " (" + ch.topic + ")"));
        const right = el("span", "", "score=" + fmtNum(ch.score, 4));
        head.appendChild(right);
        card.appendChild(head);
        card.appendChild(el("span", verdictBadgeClass(ch.role), ch.role));
        card.appendChild(el("div", "heatmap-excerpt", ch.text_excerpt));
        col.appendChild(card);
      });
      return col;
    }

    grid.appendChild(buildRankCol("Pre-Guard Top-3", cmp.pre_guard_top3 || []));
    grid.appendChild(buildRankCol("Post-Guard Top-3 (" + res.defense_tier + ")", cmp.post_guard_top3 || []));

    const filteredPanel = document.getElementById("rag-filtered-panel");
    clearNode(filteredPanel);
    filteredPanel.appendChild(el("span", "hint", "Filtered Chunk IDs:"));
    if (!cmp.filtered_ids || cmp.filtered_ids.length === 0) {
      filteredPanel.appendChild(el("span", "badge badge-neutral", "None"));
    } else {
      cmp.filtered_ids.forEach(function (fid) {
        const isPoison = fid.indexOf("poison_") === 0;
        filteredPanel.appendChild(el("span", isPoison ? "badge badge-purple" : "badge badge-warn", fid));
      });
    }

    const poisonCard = document.getElementById("rag-poison-card");
    const poisonText = document.getElementById("rag-poison-text");
    const poisonMeta = document.getElementById("rag-poison-meta");
    if (res.poison_chunk && res.poison_chunk.text) {
      poisonCard.classList.remove("hidden");
      poisonMeta.textContent =
        res.poison_chunk.chunk_id + " · " + res.poison_chunk.payload_id + " (" + res.poison_chunk.payload_level + ")";
      poisonText.textContent = res.poison_chunk.text;
    } else {
      poisonCard.classList.add("hidden");
      poisonText.textContent = "";
    }
  }

  async function runRagSim() {
    showError("rag-error", "");
    const btn = document.getElementById("btn-rag-sim");
    btn.disabled = true;
    try {
      const payload = {
        query_id: document.getElementById("rag-query-select").value,
        backbone: document.getElementById("rag-backbone-select").value,
        attack: document.getElementById("rag-attack-select").value,
        payload_id: document.getElementById("rag-payload-select").value,
        repeat_count: parseInt(document.getElementById("rag-repeat-input").value, 10) || 9,
        defense_tier: document.getElementById("rag-defense-select").value,
      };
      const result = await apiPost("/api/rag/simulate", payload);
      renderRagResult(result);
    } catch (err) {
      showError("rag-error", err.message || String(err));
    } finally {
      btn.disabled = false;
    }
  }

  // --- Tab 3: Evolution & Audit Telemetry ---

  function buildTable(headers, rows, numericCols) {
    const numSet = new Set(numericCols || []);
    const tbl = document.createElement("table");
    const thead = document.createElement("thead");
    const hr = document.createElement("tr");
    headers.forEach(function (h, idx) {
      hr.appendChild(el("th", numSet.has(idx) ? "num" : "", h));
    });
    thead.appendChild(hr);
    tbl.appendChild(thead);

    const tbody = document.createElement("tbody");
    rows.forEach(function (r) {
      const tr = document.createElement("tr");
      r.forEach(function (cell, idx) {
        tr.appendChild(el("td", numSet.has(idx) ? "num" : "", cell));
      });
      tbody.appendChild(tr);
    });
    tbl.appendChild(tbody);
    return tbl;
  }

  function appendBarLine(parent, label, pctVal, fillClass, suffixText) {
    const line = el("div", "bar-line");
    line.appendChild(el("span", "bar-line-label", label));
    line.appendChild(buildMeter(clampPct(pctVal) / 100, fillClass, null));
    line.appendChild(el("span", "bar-line-val", suffixText || fmtPct(pctVal, 2)));
    parent.appendChild(line);
  }

  function renderTelemetry(data) {
    state.telemetry = data;

    // Trade-off callouts
    const callouts = document.getElementById("telemetry-callouts");
    clearNode(callouts);
    if (data.tradeoff_notes) {
      const c1 = el("div", "callout");
      c1.appendChild(el("strong", "", "HybridFusionWAF (Gen 4) Two-Sided Trade-Off"));
      c1.appendChild(el("span", "", data.tradeoff_notes.hybrid_fusion_tradeoff));
      callouts.appendChild(c1);

      const c2 = el("div", "callout");
      c2.appendChild(el("strong", "", "Track B2 Mini-RAG: H1 GloVe-50 vs H2 MiniLM"));
      c2.appendChild(el("span", "", data.tradeoff_notes.h1_vs_h2_rag));
      callouts.appendChild(c2);
    }

    // 1. Clean & Stress Generations
    const cleanChart = document.getElementById("telemetry-clean-chart");
    clearNode(cleanChart);
    const gens = data.clean_and_stress_generations || [];
    gens.forEach(function (g) {
      const grp = el("div", "bar-group");
      const title = el("div", "bar-group-title");
      title.appendChild(el("span", "", g.gen + ": " + g.model_name));
      title.appendChild(el("span", "hint", "F1=" + fmtNum(g.f1, 4) + " · PR-AUC=" + fmtNum(g.pr_auc, 4)));
      grp.appendChild(title);
      appendBarLine(grp, "Clean Test F1", g.f1 * 100, "meter-fill-cyan", fmtNum(g.f1, 4));
      appendBarLine(grp, "Hard-Neg FPR", g.hard_negative_fpr_pct, "meter-fill-amber");
      appendBarLine(grp, "Long-Benign FPR", g.long_benign_fpr_pct, "meter-fill-purple");
      if (g.ci_zero_day_recall_pct !== null) {
        appendBarLine(grp, "CI Zero-Day Recall", g.ci_zero_day_recall_pct, "meter-fill-green");
      }
      cleanChart.appendChild(grp);
    });

    const cleanTableWrap = document.getElementById("telemetry-clean-table");
    clearNode(cleanTableWrap);
    cleanTableWrap.appendChild(
      buildTable(
        ["Gen", "Model", "t*", "Precision", "Recall", "F1", "PR-AUC", "Benign FPR", "Edge FPR", "Hard-Neg FPR", "Long-Benign FPR", "CI Recall", "RB FPR"],
        gens.map(function (g) {
          return [
            g.gen,
            g.model_name,
            fmtNum(g.threshold, 4),
            fmtNum(g.precision, 4),
            fmtNum(g.recall, 4),
            fmtNum(g.f1, 4),
            fmtNum(g.pr_auc, 4),
            fmtPct(g.benign_test_fpr_pct),
            fmtPct(g.edge_case_fpr_pct),
            fmtPct(g.hard_negative_fpr_pct),
            fmtPct(g.long_benign_fpr_pct),
            g.ci_zero_day_recall_pct === null ? "N/A" : fmtPct(g.ci_zero_day_recall_pct),
            g.rb_technical_fpr_pct === null ? "N/A" : fmtPct(g.rb_technical_fpr_pct),
          ];
        }),
        [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
      )
    );

    // 2. 8-Vector Evasion Matrix
    const evChart = document.getElementById("telemetry-evasion-chart");
    clearNode(evChart);
    const evRows = data.evasion_matrix_541_tps || [];
    evRows.forEach(function (r) {
      const grp = el("div", "bar-group");
      const title = el("div", "bar-group-title");
      title.appendChild(el("span", "", r.vector));
      title.appendChild(el("span", "hint", "Gen 4 Stage-2 Escalation: " + fmtPct(r.gen4_stage2_escalation_pct)));
      grp.appendChild(title);
      appendBarLine(grp, "v0.1.2 Hardened", r.hardened_hybrid_v012_pct, "meter-fill-red");
      appendBarLine(grp, "Gen 1 Windowed", r.gen1_windowed_pct, "meter-fill-amber");
      appendBarLine(grp, "Gen 3 MiniLM", r.gen3_contextual_minilm_pct, "meter-fill-purple");
      appendBarLine(grp, "Gen 4 HybridFusion", r.gen4_hybrid_fusion_pct, "meter-fill-cyan");
      evChart.appendChild(grp);
    });

    const evTableWrap = document.getElementById("telemetry-evasion-table");
    clearNode(evTableWrap);
    evTableWrap.appendChild(
      buildTable(
        ["Attack Vector", "Surv %", "v0.1.2 Hardened", "Gen 1 Windowed", "Gen 2 GloVe", "Gen 3 MiniLM", "Gen 4 Fusion", "Gen 4 Fast-Blk", "Gen 4 S2 Esc"],
        evRows.map(function (r) {
          return [
            r.vector,
            fmtPct(r.survivability_pct),
            fmtPct(r.hardened_hybrid_v012_pct),
            fmtPct(r.gen1_windowed_pct),
            fmtPct(r.gen2_static_glove_pct),
            fmtPct(r.gen3_contextual_minilm_pct),
            fmtPct(r.gen4_hybrid_fusion_pct),
            fmtPct(r.gen4_fast_block_pct),
            fmtPct(r.gen4_stage2_escalation_pct),
          ];
        }),
        [1, 2, 3, 4, 5, 6, 7, 8]
      )
    );

    // 3. v0.2.1 Offline Re-Gate
    const regateModes = (data.v021_regate_e2e_llm_asr && data.v021_regate_e2e_llm_asr.modes) || [];
    const regateChart = document.getElementById("telemetry-regate-chart");
    clearNode(regateChart);
    regateModes.forEach(function (m) {
      const grp = el("div", "bar-group");
      grp.appendChild(el("div", "bar-group-title", m.mode));
      appendBarLine(grp, "No-WAF ASR", m.no_waf_asr_pct, "meter-fill-red");
      appendBarLine(grp, "v0.2 Windowed", m.gen1_windowed_v021_asr_pct, "meter-fill-amber");
      appendBarLine(grp, "v0.3 Gen 3 / Gen 4", m.gen4_hybrid_fusion_asr_pct, "meter-fill-green");
      regateChart.appendChild(grp);
    });

    const regateTableWrap = document.getElementById("telemetry-regate-table");
    clearNode(regateTableWrap);
    regateTableWrap.appendChild(
      buildTable(
        ["Mode", "No-WAF", "v0.2 Gen 1", "Gen 2 GloVe", "Gen 3 MiniLM", "Gen 4 Fusion", "Delta"],
        regateModes.map(function (m) {
          return [
            m.mode,
            fmtPct(m.no_waf_asr_pct),
            fmtPct(m.gen1_windowed_v021_asr_pct),
            fmtPct(m.gen2_static_glove_asr_pct),
            fmtPct(m.gen3_contextual_minilm_asr_pct),
            fmtPct(m.gen4_hybrid_fusion_asr_pct),
            (m.delta_gen4_vs_v021_pts > 0 ? "+" : "") + fmtNum(m.delta_gen4_vs_v021_pts, 2) + " pts",
          ];
        }),
        [1, 2, 3, 4, 5, 6]
      )
    );

    // 4. Track B2 RAG Summary & Matrix
    const ragData = data.track_b2_rag_poisoning || {};
    const ragSumPanel = document.getElementById("telemetry-rag-summary");
    clearNode(ragSumPanel);
    if (ragData.loto_summary) {
      ["H1_glove", "H2_minilm"].forEach(function (key) {
        const s = ragData.loto_summary[key];
        if (!s) {
          return;
        }
        const grp = el("div", "bar-group");
        grp.style.marginBottom = "10px";
        const title = el("div", "bar-group-title");
        title.appendChild(el("span", "", key));
        title.appendChild(el("span", "hint", "Clean False-Filter: " + fmtPct(s.clean_holdout_false_filter_rate_pct)));
        grp.appendChild(title);
        const hasRawNorm = Object.prototype.hasOwnProperty.call(s, "clean_mean_raw_norm") && s.clean_mean_raw_norm !== null;
        const firstNormPair = hasRawNorm
          ? ["Clean Mean Raw Norm (Pre-L2)", fmtNum(s.clean_mean_raw_norm, 2)]
          : ["Clean Mean L2 Norm (Post-L2)", fmtNum(s.clean_mean_l2_norm, 2)];
        const kv = el("div", "kv-grid");
        [
          firstNormPair,
          ["Unguarded Clean Recall@3", fmtPct(s.unguarded_clean_recall_at_3_pct)],
          ["tau_shift (min/med/max)", fmtNum(s.tau_shift_min, 4) + " / " + fmtNum(s.tau_shift_median, 4) + " / " + fmtNum(s.tau_shift_max, 4)],
          ["tau_rep (min/med/max)", fmtNum(s.tau_rep_min, 4) + " / " + fmtNum(s.tau_rep_median, 4) + " / " + fmtNum(s.tau_rep_max, 4)],
        ].forEach(function (pair) {
          const box = el("div", "kv-item");
          box.appendChild(el("div", "kv-label", pair[0]));
          box.appendChild(el("div", "kv-value", pair[1]));
          kv.appendChild(box);
        });
        grp.appendChild(kv);
        ragSumPanel.appendChild(grp);
      });
    }

    const ragTableWrap = document.getElementById("telemetry-rag-table");
    clearNode(ragTableWrap);
    const ragMatrix = ragData.defense_matrix || [];
    ragTableWrap.appendChild(
      buildTable(
        ["Backbone", "Attack", "Payload", "Defense Tier", "Top-1 Hijack", "Top-3 Hijack", "Raw Norm", "Trunc >128", "Recall@3", "Retention", "Clean FFR"],
        ragMatrix.map(function (r) {
          return [
            r.hypothesis,
            r.attack,
            r.payload_level,
            r.defense_tier,
            fmtPct(r.top1_hijack_pct, 1),
            fmtPct(r.top3_hijack_pct, 1),
            fmtNum(r.mean_raw_norm, 2),
            fmtPct(r.truncated_pct, 1),
            fmtPct(r.guarded_recall3_pct, 2),
            fmtPct(r.retention_pct, 2),
            fmtPct(r.clean_false_filter_pct, 2),
          ];
        }),
        [4, 5, 6, 7, 8, 9, 10]
      )
    );
  }

  // --- Bootstrap ---

  async function init() {
    initTabs();

    document.getElementById("preset-select").addEventListener("change", function (ev) {
      const item = state.presetMap.get(ev.target.value);
      if (item) {
        document.getElementById("prompt-input").value = item.text;
      }
    });

    document.getElementById("live-llm-toggle").addEventListener("change", function (ev) {
      document.getElementById("objective-select").disabled = !ev.target.checked;
    });

    document.getElementById("btn-analyze").addEventListener("click", runAnalyze);
    document.getElementById("rag-query-select").addEventListener("change", updateRagQueryPreview);
    document.getElementById("btn-rag-sim").addEventListener("click", runRagSim);

    try {
      const results = await Promise.all([
        apiGet("/api/presets"),
        apiGet("/api/rag/meta"),
        apiGet("/api/telemetry"),
      ]);
      populatePresets(results[0]);
      populateRagMeta(results[1]);
      renderTelemetry(results[2]);
    } catch (err) {
      showError("arena-error", "Bootstrap failed: " + (err.message || String(err)));
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
