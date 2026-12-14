(() => {
  "use strict";

  const state = {
    snap: null,
    history: [],
    usageWindow: "24h",
    chartWindow: "1h",
    filterModel: "",
    filterStatus: "all",
    paused: false,
    expandedIds: new Set(),
    sse: null,
    lastReceivedAt: 0,
  };

  const $ = (id) => document.getElementById(id);

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtNum(n) {
    const v = Number(n || 0);
    if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(2)}M`;
    if (v >= 10_000) return `${(v / 1_000).toFixed(1)}K`;
    return v.toLocaleString();
  }

  function fmtDur(sec) {
    const s = Number(sec || 0);
    if (s < 1) return `${Math.round(s * 1000)} ms`;
    if (s < 60) return `${s.toFixed(1)}s`;
    const m = Math.floor(s / 60);
    const rem = Math.round(s % 60);
    return `${m}m ${rem}s`;
  }

  function fmtUptime(sec) {
    const s = Math.max(0, Math.floor(Number(sec || 0)));
    const d = Math.floor(s / 86400);
    const h = Math.floor((s % 86400) / 3600);
    const m = Math.floor((s % 3600) / 60);
    if (d > 0) return `${d}d ${h}h`;
    if (h > 0) return `${h}h ${m}m`;
    return `${m}m`;
  }

  function fmtTimeAgo(ts) {
    if (!ts) return "--";
    const diff = Math.max(0, Math.floor(Date.now() / 1000 - ts));
    if (diff < 5) return "just now";
    if (diff < 60) return `${diff}s ago`;
    if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
    if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
    return `${Math.floor(diff / 86400)}d ago`;
  }

  function fmtClock(ts) {
    if (!ts) return "--";
    const d = new Date(ts * 1000);
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("llm-monitor-theme", theme);
    const meta = $("meta-theme-color");
    if (meta) meta.setAttribute("content", theme === "light" ? "#f4f5f7" : "#0d0f13");
  }

  function initTheme() {
    const saved = localStorage.getItem("llm-monitor-theme");
    if (saved === "light" || saved === "dark") {
      applyTheme(saved);
    } else {
      applyTheme("dark");
    }
    $("theme-btn").addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme") || "dark";
      applyTheme(cur === "dark" ? "light" : "dark");
    });
  }

  function render4090(node, gw) {
    if (!node || !node.ok) {
      return `
        <article class="panel node-panel">
          <div class="node-top">
            <div class="node-title-wrap">
              <h3 class="node-name">RTX 4090 · Basalt</h3>
              <div class="node-sub">RTX 4090 Desktop</div>
            </div>
            <span class="badge err">Offline</span>
          </div>
          <div class="node-offline-note">${esc(node?.error || "Basalt telemetry unavailable.")}</div>
        </article>`;
    }

    const live = node.live || {};
    const gpu = node.gpu || {};
    const ram = node.ram || {};
    const totals = node.totals || {};
    const slots = node.slots || [];
    const active = Number(live.active_slots || 0);
    const total = Number(live.total_slots || slots.length || 0);
    const toks = Number(live.tok_s || 0);
    const vramUsed = Number(gpu.mem_used_mib || 0) / 1024;
    const vramTotal = Number(gpu.mem_total_mib || 24564) / 1024;
    const vramPct = vramTotal > 0 ? Math.min(100, (vramUsed / vramTotal) * 100) : 0;

    const parts = gpu.vram_parts || {};
    const totMib = Number(gpu.mem_total_mib || 24564);
    const expPct = parts.experts_mib ? (parts.experts_mib / totMib) * 100 : 0;
    const kvPct = parts.kv_mib ? (parts.kv_mib / totMib) * 100 : 0;
    const othPct = parts.other_mib ? (parts.other_mib / totMib) * 100 : 0;

    let badgeCls = "idle";
    let badgeText = "Idle";
    if (node.loading) {
      badgeCls = "warn";
      badgeText = "Loading";
    } else if (active > 0) {
      badgeCls = "ok";
      badgeText = `${active}/${total} active`;
    } else if (node.asleep) {
      badgeCls = "idle";
      badgeText = "Asleep";
    }

    const slotHtml = slots.map((s) => {
      const busy = Boolean(s.is_processing);
      const st = String(s.state || (busy ? "generating" : "idle")).toLowerCase();
      const cls = !busy ? "" : (st.includes("prefill") ? "prefill" : "busy");
      const right = !busy ? "idle" : (Number(s.tok_s || 0) > 0 ? `${Number(s.tok_s).toFixed(1)} t/s` : st);
      const detail = busy
        ? `${fmtNum(s.generated || 0)} out · ctx ${fmtNum(s.ctx_used || s.prompt_tokens || 0)}`
        : (s.ctx_used ? `cached ${fmtNum(s.ctx_used)} ctx` : "ready");
      return `
        <div class="slot-cell ${cls}">
          <div class="slot-top">
            <span class="slot-id mono">S${esc(s.id)}</span>
            <span class="slot-state mono">${esc(right)}</span>
          </div>
          <div class="slot-detail mono">${esc(detail)}</div>
        </div>`;
    }).join("");

    const vramBar = (expPct + kvPct + othPct) > 1
      ? `<div class="meter-track">
           <div class="meter-fill seg-experts" style="width:${expPct.toFixed(1)}%"></div>
           <div class="meter-fill seg-kv" style="width:${kvPct.toFixed(1)}%"></div>
           <div class="meter-fill seg-other" style="width:${othPct.toFixed(1)}%"></div>
         </div>
         <div class="meter-parts mono">
           <span>Experts ${(parts.experts_mib / 1024).toFixed(1)}G</span>
           <span>KV ${(parts.kv_mib / 1024).toFixed(1)}G</span>
           <span>Other ${(parts.other_mib / 1024).toFixed(1)}G</span>
         </div>`
      : `<div class="meter-track"><div class="meter-fill ${vramPct > 94 ? "warn" : ""}" style="width:${vramPct.toFixed(1)}%"></div></div>`;

    return `
      <article class="panel node-panel">
        <div class="node-top">
          <div class="node-title-wrap">
            <h3 class="node-name">RTX 4090 · Basalt</h3>
            <div class="node-sub mono">${esc(node.model || "unloaded")}</div>
          </div>
          <span class="badge ${badgeCls}">${esc(badgeText)}</span>
        </div>

        <div class="node-metrics">
          <div class="mini-stat">
            <span class="mini-label">Decode</span>
            <span class="mini-val mono">${toks > 0 ? `${toks.toFixed(1)} t/s` : "0 t/s"}</span>
          </div>
          <div class="mini-stat">
            <span class="mini-label">GPU / Temp</span>
            <span class="mini-val mono">${gpu.util_pct ?? "--"}% · ${gpu.temp_c ?? "--"}°C</span>
          </div>
          <div class="mini-stat">
            <span class="mini-label">Power</span>
            <span class="mini-val mono">${gpu.power_w ? `${Math.round(gpu.power_w)}W` : "--"}</span>
          </div>
        </div>

        <div class="meter-block">
          <div class="meter-row">
            <span class="meter-label">VRAM</span>
            <span class="meter-val mono">${vramUsed.toFixed(1)} / ${vramTotal.toFixed(1)} GiB</span>
          </div>
          ${vramBar}
        </div>

        <div>
          <div class="slots-head">
            <span>Slots (${active}/${total})</span>
            <span class="mono">${live.queued ? `${live.queued} queued` : `CPU ${ram.cpu_pct ?? "--"}% · RAM ${ram.used_gib ?? "--"}/${ram.total_gib ?? "--"}G`}</span>
          </div>
          <div class="slots-grid cols-3">${slotHtml}</div>
        </div>

        <div class="node-footer mono">
          <span>${fmtNum(totals.requests)} reqs</span>
          <span>${fmtNum(totals.written)} gen tok</span>
          <span>up ${fmtUptime(node.uptime_s)}</span>
        </div>
      </article>`;
  }

  function renderM5(node) {
    if (!node || !node.ok) {
      return `
        <article class="panel node-panel">
          <div class="node-top">
            <div class="node-title-wrap">
              <h3 class="node-name">Apple M5 Pro · Splash</h3>
              <div class="node-sub">MacBook Pro</div>
            </div>
            <span class="badge err">Offline</span>
          </div>
          <div class="node-offline-note">${esc(node?.error || "Splash endpoint unreachable.")}</div>
        </article>`;
    }

    const mem = node.memory || {};
    const totals = node.totals || {};
    const active = Number(node.slots_active || 0);
    const total = Number(node.slots_total || 2);
    const curGib = Number(mem.current_gib || 0);
    const limGib = Number(mem.limit_gib || 13);
    const memPct = limGib > 0 ? Math.min(100, (curGib / limGib) * 100) : 0;
    const pressure = String(mem.system_pressure || mem.pressure || "normal");
    const pressureCls = pressure === "normal" ? "ok" : (pressure === "warning" ? "warn" : "err");
    const badgeCls = active > 0 ? "ok" : "idle";
    const badgeText = active > 0 ? `${active}/${total} active` : "Idle";

    const activeReqs = node.active_requests || [];
    const lanes = [];
    for (let i = 0; i < total; i += 1) {
      const req = activeReqs[i];
      if (req) {
        const isPre = String(req.phase || "").toLowerCase().includes("prefill");
        lanes.push(`
          <div class="slot-cell ${isPre ? "prefill" : "busy"}">
            <div class="slot-top">
              <span class="slot-id mono">L${i}</span>
              <span class="slot-state mono">${esc(req.phase || "active")}</span>
            </div>
            <div class="slot-detail mono">${fmtNum(req.generated_tokens || 0)} out · ${fmtDur(req.age_s || 0)}</div>
          </div>`);
      } else {
        lanes.push(`
          <div class="slot-cell">
            <div class="slot-top">
              <span class="slot-id mono">L${i}</span>
              <span class="slot-state mono">idle</span>
            </div>
            <div class="slot-detail mono">ready</div>
          </div>`);
      }
    }

    return `
      <article class="panel node-panel">
        <div class="node-top">
          <div class="node-title-wrap">
            <h3 class="node-name">Apple M5 Pro · Splash</h3>
            <div class="node-sub mono">${esc(node.model || "qwen4-m5-pro")}</div>
          </div>
          <span class="badge ${badgeCls}">${esc(badgeText)}</span>
        </div>

        <div class="node-metrics">
          <div class="mini-stat">
            <span class="mini-label">Decode</span>
            <span class="mini-val mono">${Number(node.tok_s || 0) > 0 ? `${Number(node.tok_s).toFixed(1)} t/s` : `${Number(node.avg_decode_tok_s || 0).toFixed(0)} avg`}</span>
          </div>
          <div class="mini-stat">
            <span class="mini-label">KV Hit</span>
            <span class="mini-val mono">${Math.round(Number(node.cache_hit_rate || 0) * 100)}%</span>
          </div>
          <div class="mini-stat">
            <span class="mini-label">Draft Acc</span>
            <span class="mini-val mono">${Math.round(Number(node.draft_acceptance_rate || 0) * 100)}%</span>
          </div>
        </div>

        <div class="meter-block">
          <div class="meter-row">
            <span class="meter-label">Unified Memory (limit ${limGib.toFixed(0)}G)</span>
            <span class="meter-val mono">${curGib.toFixed(1)} / ${limGib.toFixed(1)} GiB</span>
          </div>
          <div class="meter-track">
            <div class="meter-fill ${pressureCls === "ok" ? "" : pressureCls}" style="width:${memPct.toFixed(1)}%"></div>
          </div>
          <div class="meter-parts mono">
            <span>System: ${esc(mem.system_pressure || "--")}</span>
            <span>Host free: ${Number(mem.host_avail_gib || 0).toFixed(1)}G</span>
            <span>Thermal: ${esc(mem.thermal || "nominal")}</span>
          </div>
        </div>

        <div>
          <div class="slots-head">
            <span>Decode Lanes (${active}/${total})</span>
            <span class="mono">${node.queued ? `${node.queued} queued` : `256K ctx`}</span>
          </div>
          <div class="slots-grid">${lanes.join("")}</div>
        </div>

        <div class="node-footer mono">
          <span>${fmtNum(totals.completed)} done</span>
          <span>${fmtNum(totals.output_tokens)} gen tok</span>
          <span>${fmtNum(totals.prompt_tokens)} prompt</span>
        </div>
      </article>`;
  }

  function render3080(node) {
    if (!node || !node.ok) {
      return `
        <article class="panel node-panel">
          <div class="node-top">
            <div class="node-title-wrap">
              <h3 class="node-name">RTX 3080 · Strata</h3>
              <div class="node-sub">RTX 3080 Worker</div>
            </div>
            <span class="badge err">Offline</span>
          </div>
          <div class="node-offline-note">${esc(node?.error || "3080 telemetry unavailable.")}</div>
        </article>`;
    }

    const isStrata = node.service === "strata" || Boolean(node.gpu);
    const live = node.live || {};
    const gpu = node.gpu || {};
    const ram = node.ram || {};
    const totals = node.totals || {};
    const slots = node.slots || [];
    const active = Number(live.active_slots ?? node.slots_active ?? 0);
    const total = Number(live.total_slots ?? node.slots_total ?? slots.length ?? 4);
    const toks = Number(live.tok_s || 0);
    const badgeCls = active > 0 ? "ok" : "idle";
    const badgeText = active > 0 ? `${active}/${total} active` : "Idle";

    if (!isStrata) {
      const rw = node.router_worker || {};
      const slotHtml = slots.map((s) => {
        const busy = Boolean(s.is_processing);
        const detail = busy
          ? `prompt ${fmtNum(s.n_prompt_tokens || 0)} · ctx ${fmtNum(s.n_ctx || 8192)}`
          : (s.n_prompt_tokens_cache ? `cached ${fmtNum(s.n_prompt_tokens_cache)} tok` : "ready");
        return `
          <div class="slot-cell ${busy ? "busy" : ""}">
            <div class="slot-top">
              <span class="slot-id mono">S${esc(s.id)}</span>
              <span class="slot-state mono">${busy ? "active" : "idle"}</span>
            </div>
            <div class="slot-detail mono">${esc(detail)}</div>
          </div>`;
      }).join("");
      return `
        <article class="panel node-panel">
          <div class="node-top">
            <div class="node-title-wrap">
              <h3 class="node-name">RTX 3080 · llama.cpp</h3>
              <div class="node-sub mono">${esc(node.model || "gemma-4-E4B")}</div>
            </div>
            <span class="badge ${badgeCls}">${esc(badgeText)}</span>
          </div>
          <div>
            <div class="slots-head"><span>Parallel Slots (${active}/${total})</span><span class="mono">${esc(rw.activity || "LAN :8080")}</span></div>
            <div class="slots-grid">${slotHtml}</div>
          </div>
        </article>`;
    }

    const usedMib = Number(gpu.used_mib ?? gpu.mem_used_mib ?? 0);
    const totMib = Number(gpu.total_mib ?? gpu.mem_total_mib ?? 10240);
    const vramUsed = usedMib / 1024;
    const vramTotal = totMib / 1024;
    const vramPct = vramTotal > 0 ? Math.min(100, (vramUsed / vramTotal) * 100) : 0;
    const expMib = Number(node.expert_cache_mib || 0);
    const expPct = expMib > 0 && totMib > 0 ? Math.min(vramPct, (expMib / totMib) * 100) : 0;
    const othPct = Math.max(0, vramPct - expPct);

    const vramBar = expPct > 1
      ? `<div class="meter-track">
           <div class="meter-fill seg-experts" style="width:${expPct.toFixed(1)}%"></div>
           <div class="meter-fill seg-other" style="width:${othPct.toFixed(1)}%"></div>
         </div>`
      : `<div class="meter-track"><div class="meter-fill ${vramPct > 94 ? "warn" : ""}" style="width:${vramPct.toFixed(1)}%"></div></div>`;

    const hitPct = node.hit_rate != null ? ` · ${Math.round(Number(node.hit_rate) * 100)}% hit` : "";
    const expLabel = node.expert_slots && node.experts
      ? `Experts ${fmtNum(node.expert_slots)}/${fmtNum(node.experts)}${hitPct}`
      : (expMib ? `Experts ${(expMib / 1024).toFixed(1)}G` : "Strata Q4");
    const cvecLabel = node.cvec ? `cvec ${node.cvec}` : "stock";
    const ctxK = node.n_ctx ? `${Math.round(Number(node.n_ctx) / 1024)}K` : "32K";

    const slotHtml = slots.map((s) => {
      const busy = Boolean(s.is_processing);
      const st = String(s.state || (busy ? "active" : "idle")).toLowerCase();
      const held = Number(s.held_tokens ?? s.n_prompt_tokens ?? 0);
      const detail = busy
        ? `tok ${fmtNum(held)} · ctx ${ctxK}`
        : (held > 0 ? `cached ${fmtNum(held)} tok` : `ready (${ctxK} slot)`);
      return `
        <div class="slot-cell ${busy ? "busy" : ""}">
          <div class="slot-top">
            <span class="slot-id mono">S${esc(s.id)}</span>
            <span class="slot-state mono">${esc(busy ? st : "idle")}</span>
          </div>
          <div class="slot-detail mono">${esc(detail)}</div>
        </div>`;
    }).join("");

    const reqCount = totals.requests ?? node.requests ?? 0;
    const outTok = totals.output_tokens ?? totals.written ?? 0;

    return `
      <article class="panel node-panel">
        <div class="node-top">
          <div class="node-title-wrap">
            <h3 class="node-name">RTX 3080 · Strata</h3>
            <div class="node-sub mono">${esc(node.model || "ThinkingCap-Qwen4-35B-A3B-IQ3_XXS")}</div>
          </div>
          <span class="badge ${badgeCls}">${esc(badgeText)}</span>
        </div>

        <div class="node-metrics">
          <div class="mini-stat">
            <span class="mini-label">Decode</span>
            <span class="mini-val mono">${toks > 0 ? `${toks.toFixed(1)} t/s` : (node.last_timings?.predicted_per_second ? `${Number(node.last_timings.predicted_per_second).toFixed(0)} last` : "0 t/s")}</span>
          </div>
          <div class="mini-stat">
            <span class="mini-label">GPU / Temp</span>
            <span class="mini-val mono">${gpu.util_pct ?? "--"}% · ${gpu.temp_c ?? "--"}°C</span>
          </div>
          <div class="mini-stat">
            <span class="mini-label">Power</span>
            <span class="mini-val mono">${gpu.power_w ? `${Math.round(gpu.power_w)}W` : "--"}</span>
          </div>
        </div>

        <div class="meter-block">
          <div class="meter-row">
            <span class="meter-label">VRAM</span>
            <span class="meter-val mono">${vramUsed.toFixed(1)} / ${vramTotal.toFixed(1)} GiB</span>
          </div>
          ${vramBar}
          <div class="meter-parts mono">
            <span>${esc(expLabel)}</span>
            <span>${esc(cvecLabel)}</span>
            <span>ctx ${esc(ctxK)}</span>
          </div>
        </div>

        <div>
          <div class="slots-head">
            <span>Slots (${active}/${total})</span>
            <span class="mono">${live.queued ? `${live.queued} queued` : `RAM ${ram.used_gib ?? "--"}/${ram.total_gib ?? "--"}G`}</span>
          </div>
          <div class="slots-grid">${slotHtml}</div>
        </div>

        <div class="node-footer mono">
          <span>${fmtNum(reqCount)} reqs</span>
          <span>${fmtNum(outTok)} gen tok</span>
          <span>up ${fmtUptime(node.uptime_s)}</span>
        </div>
      </article>`;
  }


  function renderPS5(node) {
    if (!node || !node.ok) {
      return `
        <article class="panel node-panel">
          <div class="node-top">
            <div class="node-title-wrap">
              <h3 class="node-name">PlayStation 5 · PS5LM</h3>
              <div class="node-sub">${esc(node?.host || "PS5 LAN :8081")}</div>
            </div>
            <span class="badge err">Offline</span>
          </div>
          <div class="node-offline-note">${esc(node?.error || "PS5LM telemetry unavailable.")}</div>
        </article>`;
    }

    const slots = node.slots || [];
    const active = Number(node.slots_active || 0);
    const total = Number(node.slots_total || slots.length || 1);
    const ds = node.decision_stats || {};
    const m = node.metrics || {};
    const badgeCls = active > 0 ? "ok" : "idle";
    const badgeText = active > 0 ? `${active}/${total} active` : "Ready";

    const slotHtml = (slots.length ? slots : [{ id: 0, is_processing: active > 0, n_ctx: node.n_ctx || 4096 }]).map((s) => {
      const busy = Boolean(s.is_processing);
      const detail = busy
        ? `scoring · ctx ${fmtNum(s.n_ctx || 4096)}`
        : (s.n_prompt_tokens_cache ? `cached ${fmtNum(s.n_prompt_tokens_cache)} tok` : `${fmtNum(node.decision_seqs || 64)} decision seqs`);
      return `
        <div class="slot-cell ${busy ? "busy" : ""}">
          <div class="slot-top">
            <span class="slot-id mono">S${esc(s.id)}</span>
            <span class="slot-state mono">${busy ? "active" : "ready"}</span>
          </div>
          <div class="slot-detail mono">${esc(detail)}</div>
        </div>`;
    }).join("");

    const latencyLabel = ds.median_ms ? `${Math.round(ds.median_ms)} ms med` : "341 ms tuned";
    const reqsLabel = ds.requests != null
      ? `${fmtNum(ds.requests)} HA decisions${ds.last_ms ? ` · last ${Math.round(ds.last_ms)} ms` : ""}`
      : (m.prompt_tokens_cached_total ? `${fmtNum(m.prompt_tokens_cached_total)} cached tok` : "RADV Vulkan · headless (PS5LM_SCREEN=off)");

    return `
      <article class="panel node-panel">
        <div class="node-top">
          <div class="node-title-wrap">
            <h3 class="node-name">PlayStation 5 · PS5LM</h3>
            <div class="node-sub mono">${esc(node.model || "gemma-4-E4B-it-qat-UD-Q4_K_XL")}</div>
          </div>
          <span class="badge ${badgeCls}">${esc(badgeText)}</span>
        </div>

        <div class="node-metrics">
          <div class="mini-stat">
            <span class="mini-label">Role</span>
            <span class="mini-val mono">jev decision</span>
          </div>
          <div class="mini-stat">
            <span class="mini-label">Context / KV</span>
            <span class="mini-val mono">${fmtNum(node.n_ctx || 4096)} · ${esc(node.kv_type || "f16")}</span>
          </div>
          <div class="mini-stat">
            <span class="mini-label">Latency</span>
            <span class="mini-val mono">${esc(latencyLabel)}</span>
          </div>
        </div>

        <div class="meter-block">
          <div class="meter-row">
            <span class="meter-label">Model Footprint</span>
            <span class="meter-val mono">${node.model_size_gib ? `${Number(node.model_size_gib).toFixed(2)} GiB / 11.8 GiB GDDR6` : "3.93 GiB / 11.8 GiB GDDR6"}</span>
          </div>
          <div class="meter-parts">
            <span>${esc(reqsLabel)}</span>
          </div>
        </div>

        <div>
          <div class="slots-head">
            <span>Decision Slot (${active}/${total})</span>
            <span class="mono">${esc(node.host || "PS5 LAN :8081")}</span>
          </div>
          <div class="slots-grid">${slotHtml}</div>
        </div>

        <div class="node-footer mono">
          <span>/v1/decision (${fmtNum(node.decision_seqs || 64)} seqs)</span>
          <span>RADV Vulkan</span>
        </div>
      </article>`;
  }

  function renderInflight(list) {
    $("inflight-count").textContent = `${list.length} active`;
    const panel = $("inflight-panel");
    if (!list.length) {
      panel.innerHTML = `<div class="empty-row">No requests running right now. Active calls across the 4090, M5 Pro, 3080, and PS5 appear here in real time.</div>`;
      return;
    }
    const nowSec = Date.now() / 1000;
    panel.innerHTML = `<div class="row-list">${list.map((r) => {
      const elapsed = r.started_at ? Math.max(0, nowSec - r.started_at) : Number(r.elapsed_s || 0);
      const stCls = r.state === "holding" ? "warn" : "ok";
      return `
        <div class="inflight-row">
          <div class="inflight-top">
            <div class="inflight-left">
              <span class="badge ${stCls}">${esc(r.state || "running")}</span>
              <span class="model-tag mono">${esc(r.model || "unknown")}</span>
              <span class="chip mono">${esc(r.machine || "--")}</span>
              <span class="chip">${esc(r.client || "gateway")}</span>
              ${r.stream ? `<span class="chip">stream</span>` : ""}
              ${r.session_id ? `<span class="chip mono">${esc(r.session_id)}</span>` : ""}
            </div>
            <span class="mono" data-started="${r.started_at || ""}">${fmtDur(elapsed)}</span>
          </div>
          ${r.prompt_preview ? `<div class="preview-line mono">${esc(r.prompt_preview)}</div>` : ""}
        </div>`;
    }).join("")}</div>`;
  }

  function renderUsage(usage) {
    const models = usage?.by_model || [];
    const clients = usage?.by_client || [];

    const mEl = $("usage-models");
    if (!models.length) {
      mEl.innerHTML = `<div class="empty-row">No recorded gateway requests in this window yet.</div>`;
    } else {
      mEl.innerHTML = models.map((m) => `
        <div class="usage-row">
          <div class="usage-top">
            <span class="model-tag mono">${esc(m.model)}</span>
            <span class="mono">${fmtNum(m.requests)} reqs${m.errors ? ` · <span style="color:var(--err)">${m.errors} err</span>` : ""}</span>
          </div>
          <div class="usage-meta mono">
            <span>${esc(m.machine || "--")}</span>
            <span>${fmtNum(m.prompt_tokens)} in</span>
            <span>${fmtNum(m.completion_tokens)} out</span>
            <span>${m.avg_tok_s > 0 ? `${m.avg_tok_s} t/s` : "--"}</span>
            <span>avg ${fmtDur(m.avg_duration_s)}</span>
          </div>
        </div>`).join("");
    }

    const cEl = $("usage-clients");
    if (!clients.length) {
      cEl.innerHTML = `<div class="empty-row">Client breakdown populates once gateway requests complete.</div>`;
    } else {
      cEl.innerHTML = clients.map((c) => `
        <div class="usage-row">
          <div class="usage-top">
            <span class="model-tag">${esc(c.client)}</span>
            <span class="mono">${fmtNum(c.requests)} reqs</span>
          </div>
          <div class="usage-meta mono">
            <span>${fmtNum(c.prompt_tokens)} in</span>
            <span>${fmtNum(c.completion_tokens)} out</span>
            ${c.errors ? `<span style="color:var(--err)">${c.errors} errors</span>` : `<span>0 errors</span>`}
          </div>
        </div>`).join("");
    }
  }

  function updateModelFilterOptions(recent) {
    const sel = $("filter-model");
    const known = new Set();
    for (const r of recent || []) {
      if (r.model) known.add(r.model);
    }
    const existing = new Set(Array.from(sel.options).map((o) => o.value));
    for (const m of Array.from(known).sort()) {
      if (!existing.has(m)) {
        const opt = document.createElement("option");
        opt.value = m;
        opt.textContent = m;
        sel.appendChild(opt);
      }
    }
  }

  function renderRecent(recent) {
    updateModelFilterOptions(recent);
    const list = (recent || []).filter((r) => {
      if (state.filterModel && r.model !== state.filterModel) return false;
      if (state.filterStatus === "errors" && r.ok) return false;
      return true;
    });

    const el = $("recent-list");
    if (!list.length) {
      el.innerHTML = `<div class="empty-row">No matching requests in this window.</div>`;
      return;
    }

    el.innerHTML = list.slice(0, 80).map((r) => {
      const open = state.expandedIds.has(r.id);
      const badgeCls = r.ok ? "ok" : "err";
      const badgeText = r.ok ? `${r.status_code || 200}` : `ERR ${r.status_code || ""}`.trim();
      return `
        <div class="recent-item">
          <button type="button" class="recent-trigger" data-req-id="${esc(r.id)}" aria-expanded="${open}">
            <div class="recent-top">
              <div class="inflight-left">
                <span class="badge ${badgeCls} mono">${esc(badgeText)}</span>
                <span class="model-tag mono">${esc(r.model)}</span>
                <span class="chip">${esc(r.client || "gateway")}</span>
                <span class="chip mono">${esc(r.machine || "--")}</span>
              </div>
              <span class="section-meta mono">${fmtTimeAgo(r.finished_at || r.ts)}</span>
            </div>
            <div class="recent-metrics mono">
              <span>${fmtDur(r.duration_s)}</span>
              ${r.tok_s > 0 ? `<span>${Number(r.tok_s).toFixed(1)} t/s</span>` : ""}
              <span>${fmtNum(r.prompt_tokens)} in / ${fmtNum(r.completion_tokens)} out</span>
              ${r.ttft_s > 0 ? `<span>TTFT ${fmtDur(r.ttft_s)}</span>` : ""}
            </div>
            ${r.prompt_preview ? `<div class="preview-line mono">${esc(r.prompt_preview)}</div>` : ""}
          </button>
          ${open ? `
            <div class="recent-detail">
              <div class="detail-grid mono">
                <div class="detail-kv"><span>Finished</span><span>${fmtClock(r.finished_at || r.ts)}</span></div>
                <div class="detail-kv"><span>Target</span><span>${esc(r.target || "--")}</span></div>
                <div class="detail-kv"><span>Session</span><span>${esc(r.session_id || "--")}</span></div>
                <div class="detail-kv"><span>Reasoning tok</span><span>${fmtNum(r.reasoning_tokens || 0)}</span></div>
              </div>
              ${r.error ? `<div class="preview-box mono" style="color:var(--err)">${esc(r.error)}</div>` : ""}
              ${r.prompt_preview ? `<div><div class="preview-label">Prompt preview</div><div class="preview-box mono">${esc(r.prompt_preview)}</div></div>` : ""}
              ${r.response_preview ? `<div><div class="preview-label">Response preview</div><div class="preview-box mono">${esc(r.response_preview)}</div></div>` : ""}
            </div>` : ""}
        </div>`;
    }).join("");
  }

  function renderChart(points) {
    const svg = $("history-chart");
    const readout = $("chart-readout");
    if (!points || points.length < 2) {
      svg.innerHTML = `<text x="400" y="95" text-anchor="middle" fill="var(--text-dim)" font-size="13" font-family="var(--font-sans)">Collecting samples every 10s — trend line appears after 2 points.</text>`;
      readout.textContent = "";
      return;
    }

    const W = 800;
    const H = 180;
    const padL = 6;
    const padR = 6;
    const padT = 14;
    const padB = 22;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const maxToks = Math.max(50, ...points.map((p) => Number(p.agg_tok_s || 0)));
    const maxSlots = Math.max(10, ...points.map((p) => Number(p.total_slots || 10)));

    const xAt = (i) => padL + (i / (points.length - 1)) * plotW;
    const yToks = (v) => padT + plotH - (Math.min(maxToks, Math.max(0, v)) / maxToks) * plotH;
    const yPct = (v) => padT + plotH - (Math.min(100, Math.max(0, v)) / 100) * plotH;
    const ySlots = (v) => padT + plotH - (Math.min(maxSlots, Math.max(0, v)) / maxSlots) * plotH;

    const pathOf = (fn) => points.map((p, i) => `${i === 0 ? "M" : "L"}${xAt(i).toFixed(1)},${fn(p).toFixed(1)}`).join(" ");

    const toksPath = pathOf((p) => yToks(Number(p.agg_tok_s || 0)));
    const toksArea = `${toksPath} L${xAt(points.length - 1).toFixed(1)},${(padT + plotH).toFixed(1)} L${xAt(0).toFixed(1)},${(padT + plotH).toFixed(1)} Z`;
    const gpuPath = pathOf((p) => yPct(Number(p.gpu4090_util || 0)));
    const slotsPath = pathOf((p) => ySlots(Number(p.active_slots || 0)));

    const firstTime = fmtClock(points[0].ts);
    const lastTime = fmtClock(points[points.length - 1].ts);
    const latest = points[points.length - 1];
    readout.textContent = `Peak ${Math.round(maxToks)} t/s · Now ${Math.round(latest.agg_tok_s || 0)} t/s`;

    svg.innerHTML = `
      <line x1="${padL}" y1="${padT}" x2="${W - padR}" y2="${padT}" stroke="var(--border)" stroke-dasharray="3 4" />
      <line x1="${padL}" y1="${padT + plotH / 2}" x2="${W - padR}" y2="${padT + plotH / 2}" stroke="var(--border)" stroke-dasharray="3 4" />
      <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="var(--border)" />
      <path d="${toksArea}" fill="var(--accent)" fill-opacity="0.12" />
      <path d="${gpuPath}" fill="none" stroke="var(--ok)" stroke-width="1.6" stroke-opacity="0.85" />
      <path d="${slotsPath}" fill="none" stroke="var(--warn)" stroke-width="1.5" stroke-dasharray="4 3" />
      <path d="${toksPath}" fill="none" stroke="var(--accent)" stroke-width="2" />
      <text x="${padL + 2}" y="${H - 5}" fill="var(--text-dim)" font-size="11" font-family="var(--font-mono)">${esc(firstTime)}</text>
      <text x="${W - padR - 2}" y="${H - 5}" text-anchor="end" fill="var(--text-dim)" font-size="11" font-family="var(--font-mono)">${esc(lastTime)}</text>
    `;
  }

  function renderAll(snap) {
    if (!snap) return;
    state.snap = snap;
    state.lastReceivedAt = Date.now();

    const mode = snap.telemetry_mode || "offline";
    const dot = $("conn-dot");
    dot.className = `status-dot ${mode === "full" ? "live" : (mode === "partial" ? "partial" : "offline")}`;
    $("conn-label").textContent = state.paused
      ? "Paused"
      : (mode === "full" ? "Live" : (mode === "partial" ? "Partial" : "Offline"));

    const noticeBar = $("notice-bar");
    const gw = snap.gateway || {};
    const noticeMsg = snap.notice
      || (mode === "partial" && gw.note ? `Desktop gateway telemetry unavailable (${gw.note}). Showing live M5 Pro status while retrying.` : "")
      || (mode === "offline" ? "Cannot reach gateway or M5 Pro right now. Retrying automatically." : "");
    if (noticeMsg) {
      noticeBar.hidden = false;
      $("notice-text").textContent = noticeMsg;
    } else {
      noticeBar.hidden = true;
    }

    const nodes = snap.nodes || {};
    const n4090 = nodes.rtx4090 || {};
    const nm5 = nodes.m5pro || {};
    const n3080 = nodes.rtx3080 || {};
    const nps5 = nodes.ps5 || {};

    const activeSlots =
      (n4090.ok ? Number((n4090.live || {}).active_slots || 0) : 0) +
      (nm5.ok ? Number(nm5.slots_active || 0) : 0) +
      (n3080.ok ? Number(n3080.slots_active || 0) : 0) +
      (nps5.ok ? Number(nps5.slots_active || 0) : 0);

    const totalSlots =
      (n4090.ok ? Number((n4090.live || {}).total_slots || 0) : 0) +
      (nm5.ok ? Number(nm5.slots_total || 0) : 0) +
      (n3080.ok ? Number(n3080.slots_total || 0) : 0) +
      (nps5.ok ? Number(nps5.slots_total || 0) : 0);

    const aggToks =
      (n4090.ok ? Number((n4090.live || {}).tok_s || 0) : 0) +
      (nm5.ok ? Number(nm5.tok_s || 0) : 0) +
      (n3080.ok ? Number((n3080.live || {}).tok_s || 0) : 0);

    const inflight = snap.inflight || [];
    const usage = snap.usage || {};

    $("topbar-readout").textContent = `${aggToks.toFixed(0)} tok/s · ${activeSlots}/${totalSlots || "--"}`;
    $("stat-slots").textContent = `${activeSlots} / ${totalSlots || "--"}`;
    $("stat-inflight").textContent = `${inflight.length} in-flight`;
    $("stat-toks").textContent = `${aggToks.toFixed(1)}`;
    $("stat-toks-sub").textContent = aggToks > 0 ? "tok/s live aggregate" : "idle across active nodes";

    const winLabel = state.usageWindow;
    $("stat-req-win").textContent = winLabel;
    $("stat-tok-win").textContent = winLabel;

    // Fallback to engine lifetime counters when gateway history is empty in partial mode
    let reqCount = Number(usage.requests || 0);
    let errCount = Number(usage.errors || 0);
    let inTok = Number(usage.prompt_tokens || 0);
    let outTok = Number(usage.completion_tokens || 0);
    let tokSourceSub = `${fmtNum(inTok)} in / ${fmtNum(outTok)} out`;
    if (reqCount === 0 && mode === "partial" && nm5.ok && nm5.totals) {
      reqCount = Number(nm5.totals.completed || 0);
      errCount = Number(nm5.totals.failed || 0);
      inTok = Number(nm5.totals.prompt_tokens || 0);
      outTok = Number(nm5.totals.output_tokens || 0);
      tokSourceSub = `M5 Pro lifetime (${fmtNum(inTok)} in / ${fmtNum(outTok)} out)`;
    }

    $("stat-reqs").textContent = fmtNum(reqCount);
    $("stat-reqs-sub").textContent = `${errCount} errors${usage.avg_tok_s ? ` · ${usage.avg_tok_s} avg t/s` : ""}`;
    $("stat-tokens").textContent = fmtNum(inTok + outTok);
    $("stat-tokens-sub").textContent = tokSourceSub;

    $("last-updated").textContent = `Updated ${fmtClock(snap.ts)}`;
    $("nodes-grid").innerHTML = render4090(n4090, gw) + renderM5(nm5) + render3080(n3080) + renderPS5(nps5);
    renderInflight(inflight);
    renderUsage(usage);
    renderRecent(usage.recent || snap.recent || []);
  }

  async function fetchState() {
    try {
      const res = await fetch(`/api/state?window=${encodeURIComponent(state.usageWindow)}`, { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      if (!state.paused) renderAll(data);
    } catch {
      // handled by SSE reconnect
    }
  }

  async function fetchHistory() {
    try {
      const res = await fetch(`/api/history?window=${encodeURIComponent(state.chartWindow)}`, { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      state.history = data.points || [];
      renderChart(state.history);
    } catch {
      // ignore transient error
    }
  }

  function connectSSE() {
    if (state.sse) state.sse.close();
    const es = new EventSource("/api/stream");
    state.sse = es;
    es.onmessage = (ev) => {
      if (state.paused) return;
      try {
        const snap = JSON.parse(ev.data);
        if (state.usageWindow === "24h") {
          renderAll(snap);
        } else {
          // Keep live nodes & inflight fresh while preserving selected usage window
          if (state.snap && state.snap.usage) snap.usage = state.snap.usage;
          renderAll(snap);
        }
      } catch {
        // ignore parse glitch
      }
    };
    es.onerror = () => {
      $("conn-dot").className = "status-dot offline";
      $("conn-label").textContent = "Reconnecting";
    };
  }

  function wireControls() {
    $("pause-btn").addEventListener("click", () => {
      state.paused = !state.paused;
      $("pause-btn").setAttribute("aria-pressed", String(state.paused));
      $("conn-label").textContent = state.paused ? "Paused" : "Live";
      if (!state.paused) {
        fetchState();
        fetchHistory();
      }
    });

    $("chart-window-group").addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-window]");
      if (!btn) return;
      state.chartWindow = btn.dataset.window;
      for (const b of $("chart-window-group").querySelectorAll("button")) {
        b.classList.toggle("active", b === btn);
      }
      fetchHistory();
    });

    $("usage-window-group").addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-window]");
      if (!btn) return;
      state.usageWindow = btn.dataset.window;
      for (const b of $("usage-window-group").querySelectorAll("button")) {
        b.classList.toggle("active", b === btn);
      }
      fetchState();
    });

    $("filter-model").addEventListener("change", (e) => {
      state.filterModel = e.target.value;
      renderRecent((state.snap?.usage?.recent) || state.snap?.recent || []);
    });

    $("filter-status-group").addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-status]");
      if (!btn) return;
      state.filterStatus = btn.dataset.status;
      for (const b of $("filter-status-group").querySelectorAll("button")) {
        b.classList.toggle("active", b === btn);
      }
      renderRecent((state.snap?.usage?.recent) || state.snap?.recent || []);
    });

    $("recent-list").addEventListener("click", (e) => {
      const trigger = e.target.closest(".recent-trigger[data-req-id]");
      if (!trigger) return;
      const id = trigger.dataset.reqId;
      if (state.expandedIds.has(id)) {
        state.expandedIds.delete(id);
      } else {
        state.expandedIds.add(id);
      }
      renderRecent((state.snap?.usage?.recent) || state.snap?.recent || []);
    });

    // Live elapsed timers for in-flight requests every second
    setInterval(() => {
      if (state.paused) return;
      const nowSec = Date.now() / 1000;
      for (const el of document.querySelectorAll("[data-started]")) {
        const started = Number(el.getAttribute("data-started"));
        if (started > 0) {
          el.textContent = fmtDur(Math.max(0, nowSec - started));
        }
      }
    }, 1000);

    // Refresh chart & non-24h usage window every 15s
    setInterval(() => {
      if (state.paused) return;
      fetchHistory();
      if (state.usageWindow !== "24h") fetchState();
    }, 15000);
  }

  const pushState = {
    supported: false,
    serverEnabled: false,
    publicKey: "",
    subscription: null,
    subscribers: 0,
    activeAlerts: [],
    busy: false,
    feedback: "",
  };

  function urlBase64ToUint8Array(base64String) {
    const padding = "=".repeat((4 - (base64String.length % 4)) % 4);
    const base64 = (base64String + padding).replace(/-/g, "+").replace(/_/g, "/");
    const rawData = atob(base64);
    const out = new Uint8Array(rawData.length);
    for (let i = 0; i < rawData.length; i++) {
      out[i] = rawData.charCodeAt(i);
    }
    return out;
  }

  function renderPushUI() {
    const btn = $("alerts-btn");
    const badge = $("alerts-status-badge");
    const toggleBtn = $("alerts-toggle-btn");
    const testBtn = $("alerts-test-btn");
    const meta = $("alerts-meta");
    if (!btn || !badge || !toggleBtn || !testBtn || !meta) return;

    const subscribed = Boolean(pushState.subscription);
    btn.dataset.subscribed = subscribed ? "true" : "false";
    btn.title = subscribed ? "Push alerts enabled" : "Enable push alerts";

    const perm = "Notification" in window ? Notification.permission : "unsupported";
    if (!pushState.supported) {
      badge.className = "badge idle";
      badge.textContent = "Unavailable";
      toggleBtn.disabled = true;
      toggleBtn.textContent = "Install app to enable";
      toggleBtn.dataset.danger = "false";
      testBtn.hidden = true;
      meta.textContent = "Push requires HTTPS + installed PWA (Android Chrome or iOS Home Screen).";
      return;
    }

    if (!pushState.serverEnabled) {
      badge.className = "badge warn";
      badge.textContent = "Server off";
      toggleBtn.disabled = true;
      toggleBtn.textContent = "Push unavailable";
      testBtn.hidden = true;
      meta.textContent = "Server VAPID push is disabled.";
      return;
    }

    if (perm === "denied") {
      badge.className = "badge err";
      badge.textContent = "Blocked";
      toggleBtn.disabled = true;
      toggleBtn.textContent = "Notifications blocked";
      toggleBtn.dataset.danger = "false";
      testBtn.hidden = true;
      meta.textContent = "Allow notifications for your monitor hostname in Android/browser site settings.";
      return;
    }

    toggleBtn.disabled = pushState.busy;
    testBtn.disabled = pushState.busy;

    if (subscribed) {
      badge.className = "badge ok";
      badge.textContent = "On";
      toggleBtn.textContent = pushState.busy ? "Updating..." : "Disable on this device";
      toggleBtn.dataset.danger = "true";
      testBtn.hidden = false;
    } else {
      badge.className = "badge idle";
      badge.textContent = "Off";
      toggleBtn.textContent = pushState.busy ? "Enabling..." : "Enable on this device";
      toggleBtn.dataset.danger = "false";
      testBtn.hidden = true;
    }

    if (pushState.feedback) {
      meta.textContent = pushState.feedback;
    } else {
      const subText = `${pushState.subscribers} device${pushState.subscribers === 1 ? "" : "s"} subscribed`;
      const activeCount = (pushState.activeAlerts || []).length;
      meta.textContent = activeCount > 0
        ? `${subText} · ${activeCount} active alert${activeCount === 1 ? "" : "s"}`
        : `${subText} · All clear`;
    }
  }

  async function refreshPushState() {
    pushState.supported = Boolean(
      "serviceWorker" in navigator &&
      "PushManager" in window &&
      "Notification" in window &&
      window.isSecureContext
    );
    try {
      const res = await fetch("/api/push/config", { cache: "no-store" });
      if (res.ok) {
        const cfg = await res.json();
        pushState.serverEnabled = Boolean(cfg.enabled && cfg.publicKey);
        pushState.publicKey = cfg.publicKey || "";
        pushState.subscribers = Number(cfg.subscribers || 0);
        pushState.activeAlerts = cfg.activeAlerts || [];
      }
    } catch (_) {}

    if (pushState.supported) {
      try {
        const reg = await navigator.serviceWorker.ready;
        const sub = await reg.pushManager.getSubscription();
        pushState.subscription = sub || null;
        // Re-sync existing browser subscription with server in case DB was reset
        if (sub && pushState.serverEnabled) {
          fetch("/api/push/subscribe", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ subscription: sub.toJSON() }),
          }).catch(() => {});
        }
      } catch (_) {}
    }
    renderPushUI();
  }

  async function togglePushSubscription() {
    if (pushState.busy || !pushState.supported || !pushState.serverEnabled) return;
    pushState.busy = true;
    pushState.feedback = "";
    renderPushUI();
    try {
      const reg = await navigator.serviceWorker.ready;
      if (pushState.subscription) {
        const ep = pushState.subscription.endpoint;
        await pushState.subscription.unsubscribe();
        const res = await fetch("/api/push/unsubscribe", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ endpoint: ep }),
        });
        if (res.ok) {
          const data = await res.json();
          pushState.subscribers = Number(data.subscribers || 0);
        }
        pushState.subscription = null;
        pushState.feedback = "Alerts turned off for this device.";
      } else {
        const perm = await Notification.requestPermission();
        if (perm !== "granted") {
          pushState.feedback = perm === "denied"
            ? "Notification permission denied in browser."
            : "Notification permission dismissed.";
          return;
        }
        const sub = await reg.pushManager.subscribe({
          userVisibleOnly: true,
          applicationServerKey: urlBase64ToUint8Array(pushState.publicKey),
        });
        const res = await fetch("/api/push/subscribe", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ subscription: sub.toJSON() }),
        });
        if (!res.ok) {
          await sub.unsubscribe().catch(() => {});
          throw new Error(`Subscribe failed (HTTP ${res.status})`);
        }
        const data = await res.json();
        pushState.subscription = sub;
        pushState.subscribers = Number(data.subscribers || 1);
        pushState.feedback = "Enabled! Tap Send test to verify delivery.";
      }
    } catch (err) {
      pushState.feedback = err && err.message ? err.message : "Could not update push subscription.";
    } finally {
      pushState.busy = false;
      renderPushUI();
    }
  }

  async function sendTestPush() {
    if (pushState.busy || !pushState.subscription) return;
    pushState.busy = true;
    pushState.feedback = "Sending test push...";
    renderPushUI();
    try {
      const res = await fetch("/api/push/test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ endpoint: pushState.subscription.endpoint }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok && data.sent > 0) {
        pushState.feedback = "Test alert sent. Check your notification shade.";
      } else {
        const err = (data.errors && data.errors[0]) || data.error || `HTTP ${res.status}`;
        pushState.feedback = `Test failed: ${err}`;
      }
    } catch (err) {
      pushState.feedback = err && err.message ? err.message : "Test push request failed.";
    } finally {
      pushState.busy = false;
      renderPushUI();
    }
  }

  function wirePushControls() {
    const btn = $("alerts-btn");
    const pop = $("alerts-popover");
    const toggleBtn = $("alerts-toggle-btn");
    const testBtn = $("alerts-test-btn");
    if (!btn || !pop || !toggleBtn || !testBtn) return;

    function setOpen(open) {
      pop.hidden = !open;
      btn.setAttribute("aria-expanded", String(open));
      if (open) {
        pushState.feedback = "";
        refreshPushState();
      }
    }

    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      setOpen(pop.hidden);
    });
    pop.addEventListener("click", (e) => e.stopPropagation());
    document.addEventListener("click", () => {
      if (!pop.hidden) setOpen(false);
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !pop.hidden) setOpen(false);
    });
    toggleBtn.addEventListener("click", togglePushSubscription);
    testBtn.addEventListener("click", sendTestPush);
  }

  initTheme();
  wireControls();
  wirePushControls();
  fetchState();
  fetchHistory();
  connectSSE();

  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/sw.js", { scope: "/" })
      .then(() => refreshPushState())
      .catch(() => refreshPushState());
  } else {
    refreshPushState();
  }
})();
