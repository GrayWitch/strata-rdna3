// serve/web/hub.js — Strata RDNA3 Web Control Center (Model Library, Launcher, Live Console, RDNA3 Telemetry, GGUF Import)
"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));

  const hub = {
    state: null,
    selected: {
      model: "",
      ctx: "128K",
      drafter: "dflash2",
      spec: 8,
      prefill: 6144,
      effort: "xhigh",
      suffix_draft: true,
      vision: true,
      kv: "int8",
      alias: "",
    },
    initializedSelection: false,
    lastEngineState: null,
    logSeq: 0,
    logLines: [],
    onTab(t) {
      if (t === "models") renderAll();
      if (t === "monitor") renderRdna3Strip();
    },
  };
  window.StrataHub = hub;

  function notify(kind, title, text = "", ms = 3600) {
    if (window.StrataApp && window.StrataApp.toast) window.StrataApp.toast(kind, title, text, ms);
  }

  async function hubFetch(url, opts = {}) {
    const r = await fetch(url, opts);
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
    return data;
  }

  function currentModelObj() {
    if (!hub.state || !hub.state.models) return null;
    return hub.state.models.find((m) => m.key === hub.selected.model) || hub.state.models[0] || null;
  }

  function sameAsActive() {
    const a = hub.state && hub.state.active;
    if (!a || (hub.state.state !== "ready" && hub.state.state !== "starting")) return false;
    return (
      a.model === hub.selected.model &&
      a.ctx === hub.selected.ctx &&
      a.drafter === hub.selected.drafter &&
      Number(a.prefill) === Number(hub.selected.prefill) &&
      a.effort === hub.selected.effort &&
      Boolean(a.suffix_draft) === Boolean(hub.selected.suffix_draft) &&
      Boolean(a.vision) === Boolean(hub.selected.vision && hub.state.vision_ready) &&
      (a.kv || "int8") === (hub.selected.kv || "int8") &&
      String(a.alias || "").trim() === String(hub.selected.alias || "").trim()
    );
  }

  function setSeg(containerId, val) {
    const el = $(containerId);
    if (!el) return;
    const sv = String(val);
    for (const b of el.querySelectorAll("button")) {
      b.setAttribute("aria-checked", String(b.dataset.v === sv));
    }
  }

  function bindSeg(containerId, onPick) {
    const el = $(containerId);
    if (!el) return;
    el.addEventListener("click", (ev) => {
      const b = ev.target.closest("button[data-v]");
      if (!b || b.disabled) return;
      onPick(b.dataset.v);
      renderControls();
      renderHero();
    });
  }

  const PRESETS = [
    {
      id: "daily",
      title: "日常对话与写代码",
      badge: "推荐",
      desc: "兼顾极速响应、高智商与低内存，日常 90% 场景直接选它。",
      spec: "128K (≈9万字) · DFlash2 · 深度思考",
      cfg: {ctx: "128K", drafter: "dflash2", prefill: 6144, effort: "xhigh", suffix_draft: true},
    },
    {
      id: "longdoc",
      title: "长文档 / 整库分析",
      badge: "256K",
      desc: "一次读入整篇论文、合同或整个代码仓库，长文检索汇总极快。",
      spec: "256K (≈18万字) · DFlash2 · 6144",
      cfg: {ctx: "256K", drafter: "dflash2", prefill: 6144, effort: "xhigh", suffix_draft: true},
    },
    {
      id: "ultra512",
      title: "超长资料极限模式",
      badge: "512K",
      desc: "一次装入约 36 万汉字超长资料，推荐 Swift IQ3_S / IQ3_XXS（均实测 512K 零门铃满分）。",
      spec: "512K (≈36万字) · DFlash2 · 推荐 Swift IQ3_S",
      cfg: {ctx: "512K", drafter: "dflash2", prefill: 6144, effort: "xhigh", suffix_draft: true},
      preferModel: "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-Q8_0",
    },
    {
      id: "light",
      title: "轻量省内存 / 多开",
      badge: "省内存",
      desc: "大幅降低内存占用，适合同时开浏览器、游戏或重型 IDE。",
      spec: "64K (≈4.5万字) · 2048 块 · 标准思考",
      cfg: {ctx: "64K", drafter: "dflash2", prefill: 2048, effort: "high", suffix_draft: true},
    },
    {
      id: "compat",
      title: "传统原味兼容",
      badge: "MTP",
      desc: "使用模型自带的传统 MTP 草稿层，适合对照测试或保守兼容。",
      spec: "128K · MTP 传统 · 4096 块 · xhigh",
      cfg: {ctx: "128K", drafter: "mtp", prefill: 4096, effort: "xhigh", suffix_draft: true},
    },
  ];

  const CTX_WORDS = {
    "32K": "约 2 万字",
    "64K": "约 4.5 万字",
    "96K": "约 6.5 万字",
    "104K": "约 7.5 万字",
    "128K": "约 9 万字",
    "256K": "约 18 万字",
    "512K": "约 36 万字",
  };

  function modelBlurb(m) {
    const nm = m.name || "";
    if (m.profile === "gsq") {
      if (nm.toLowerCase().includes("abliterated")) return "无额外限制版本，速度与显存表现与 IQ3_XXS 主力一致。";
      return "显存余量最大：全部专家常驻零门铃，实测 512K 满分（270.7 tok/s）。";
    }
    if (m.profile === "swift") return "综合极速主力：100/100 满分，512K 实测 10,240 零门铃 300.2 tok/s、20/20 满分。";
    if (m.profile === "kquants") return "Q4 档速度最高：512K 实测 243.6 tok/s、20/20 满分（注意后台别占太多显存）。";
    if (m.profile === "xl") return "高精度 Q4_K_XL，适合复杂分析；32 GB 内存下建议日常 256K。";
    if (nm.includes("ThinkingCap") && nm.includes("Q4_K_M")) return "Q4 高精度新主力：100/100 满分、推理凝练，512K 实测 205.8 tok/s（建议少开重型后台）。";
    if (nm.includes("Swift") && nm.includes("Q4_K_M")) return "Q4 备选模型：短题略快（181 tok/s），实际内容 99/100。";
    if (nm.includes("IQ4_XS")) return "轻量 4-bit 量化，占用空间更小、内存更宽裕。";
    return "导入的 Qwen4 模型，已自动启用统一 RDNA3 AVX-512 + DFlash2 + 尾缓存 v2。";
  }

  function matchedPreset() {
    for (const p of PRESETS) {
      const c = p.cfg;
      if (
        hub.selected.ctx === c.ctx &&
        hub.selected.drafter === c.drafter &&
        Number(hub.selected.prefill) === Number(c.prefill) &&
        hub.selected.effort === c.effort &&
        Boolean(hub.selected.suffix_draft) === Boolean(c.suffix_draft)
      ) return p;
    }
    return null;
  }

  function renderPresets() {
    const el = $("hub-presets");
    if (!el) return;
    const active = matchedPreset();
    const status = $("hub-preset-status");
    if (status) {
      status.textContent = active
        ? `当前模板：${active.title}（如需微调，可展开下方「高级参数微调」）`
        : "当前为自定义参数（可点击上方任意场景模板一键恢复推荐组合）";
    }
    el.innerHTML = PRESETS.map((p) => {
      const checked = active && active.id === p.id;
      return `<button type="button" class="pcard" role="radio" aria-checked="${checked}" data-preset="${esc(p.id)}">
        <div class="pcard__top"><span class="pcard__title">${esc(p.title)}</span><span class="pcard__badge">${esc(p.badge)}</span></div>
        <div class="pcard__desc">${esc(p.desc)}</div>
        <div class="pcard__spec">${esc(p.spec)}</div>
      </button>`;
    }).join("");
  }

  function modelInitials(m) {
    const t = (m.title || m.key || "Q4").toUpperCase();
    if (t.includes("SWIFT")) return "SW";
    if (t.includes("Q4_K_S")) return "KS";
    if (t.includes("XL")) return "XL";
    if (t.includes("IQ4")) return "I4";
    if (t.includes("ABLI")) return "AB";
    if (t.includes("GSQ")) return "GSQ";
    return t.slice(0, 2);
  }

  function renderHero() {
    const s = hub.state;
    if (!s) return;
    const m = currentModelObj();
    const active = s.active;
    const st = s.state;

    // Header model quick-chip & quick-stop
    const chip = $("hub-model-chip");
    const qstop = $("hub-quick-stop");
    if (active && (st === "ready" || st === "starting")) {
      chip.dataset.active = "true";
      chip.textContent = `${active.title} · ${active.ctx} · ${active.drafter.toUpperCase()}`;
      qstop.hidden = false;
    } else {
      chip.dataset.active = "false";
      chip.textContent = m ? `已选：${m.title}` : "未加载模型";
      qstop.hidden = true;
    }

    // Hero badge
    const badge = $("hub-hero-badge");
    const badgeMap = {
      stopped: ["", "未启动"],
      starting: ["st-badge--reading", "正在加载…"],
      ready: ["st-badge--generating", "运行中 · 已就绪"],
      stopping: ["st-badge--queued", "正在停止…"],
      importing: ["st-badge--reading", s.import_step || "导入中…"],
      probing: ["st-badge--reading", s.probe_step || "自检中…"],
      error: ["st-badge--error", "异常"],
    };
    const [bcls, btxt] = badgeMap[st] || ["", st];
    badge.className = `st-badge ${bcls}`;
    badge.textContent = btxt;

    if (m) {
      $("hub-hero-title").textContent = m.title;
      $("hub-hero-detail").textContent = m.detail || m.name;
      $("hub-hero-profile").textContent = m.resident_tag || "统一 AVX-512 RDNA3 引擎";
      if (st === "ready" && active && active.model === m.key) {
        const hl = s.highlights || {};
        const extra = [
          hl.expert_slots ? `专家 ${hl.expert_slots} 槽` : null,
          hl.zero_doorbell ? "100% 零门铃" : null,
          hl.drafter_kind === "dflash2" ? `DFlash2 (${hl.drafter_vram_mib || 550} MiB)` : active.drafter.toUpperCase(),
          hl.wmma_layers ? `WMMA ${hl.wmma_layers} 层` : null,
        ].filter(Boolean).join(" · ");
        $("hub-hero-sub").textContent = `当前正在运行（${active.ctx} · prefill ${active.prefill} · ${active.effort}）${extra ? " — " + extra : ""}`;
      } else if (st === "starting" || st === "probing") {
        $("hub-hero-sub").textContent = s.state_message || "正在加载权重并捕获 HIP 图…";
      } else if (st === "error" && s.last_error) {
        $("hub-hero-sub").textContent = s.last_error;
      } else {
        $("hub-hero-sub").textContent = m.profile_reason || `${m.name} · ${m.size_gib} GiB · 推荐上限 ${m.max_ctx_rec}`;
      }
    }

    // Action buttons
    const startBtn = $("hub-start-btn");
    const startLbl = $("hub-start-label");
    const chatBtn = $("hub-chat-btn");
    const stopBtn = $("hub-stop-btn");
    const impBtn = $("hub-import-btn");
    const probeBtn = $("hub-probe-btn");

    const busyTransition = st === "starting" || st === "stopping" || st === "importing" || st === "probing";
    startBtn.disabled = busyTransition || !m;
    impBtn.disabled = busyTransition;
    impBtn.title = st === "ready" ? "打开导入向导（可先校验文件，导入前需先停止当前模型）" : "导入原始 Qwen4 GGUF 模型";
    if (probeBtn) {
      probeBtn.disabled = busyTransition || st === "ready" || !m;
      probeBtn.title = st === "ready" ? "运行自检前请先停止当前模型" : "自动探测当前模型在当前硬件下支持的最佳上下文与速度（约 1 分钟）";
    }
    stopBtn.hidden = !(st === "ready" || st === "starting" || st === "probing");
    stopBtn.disabled = st === "stopping";
    chatBtn.hidden = st !== "ready";

    if (st === "starting") {
      startLbl.textContent = "加载中…";
    } else if (st === "ready" && sameAsActive()) {
      startLbl.textContent = "重新加载";
    } else if (st === "ready") {
      startLbl.textContent = "切换并启动";
    } else {
      startLbl.textContent = "启动模型";
    }

    // Chat empty quick-start card
    const quick = $("chat-quick");
    if (quick) {
      const showQuick = st !== "ready";
      quick.hidden = !showQuick;
      if (showQuick && m) {
        $("chat-quick-msg").textContent =
          st === "starting"
            ? `${s.state_message || "模型正在加载中"}，就绪后自动可聊。`
            : `当前未启动模型。点击下方按钮一键启动 ${m.title}（${hub.selected.ctx} · ${hub.selected.drafter.toUpperCase()}）。`;
        $("chat-quick-start").disabled = busyTransition;
        $("chat-quick-start").textContent = st === "starting" ? "正在加载…" : `一键启动 ${m.title} (${hub.selected.ctx})`;
      }
    }
  }

  let adviceAction = null;

  function renderControls() {
    const s = hub.state;
    const m = currentModelObj();
    renderPresets();
    setSeg("hub-ctx-seg", hub.selected.ctx);
    setSeg("hub-drafter-seg", hub.selected.drafter);
    setSeg("hub-prefill-seg", hub.selected.prefill);
    setSeg("hub-effort-seg", hub.selected.effort);
    setSeg("hub-kv-seg", hub.selected.kv || "int8");
    const aliasInput = $("hub-alias-input");
    if (aliasInput) {
      const running = Boolean(s && (s.state === "ready" || s.state === "starting"));
      aliasInput.disabled = running;
      aliasInput.title = running ? "模型运行中不可修改，停止模型后可编辑" : "";
      if (document.activeElement !== aliasInput) {
        aliasInput.value = hub.selected.alias || "";
      }
    }
    $("hub-suffix-toggle").setAttribute("aria-checked", String(Boolean(hub.selected.suffix_draft)));
    const visTog = $("hub-vision-toggle");
    if (visTog && s) {
      const vr = Boolean(s.vision_ready);
      visTog.disabled = !vr;
      visTog.setAttribute("aria-checked", String(vr && Boolean(hub.selected.vision)));
      const vlbl = $("hub-vision-label");
      if (vlbl) vlbl.textContent = vr ? "视觉识图（CPU 零显存）" : "视觉识图（缺少 mmproj）";
    }

    // Plain-Chinese summary on collapsible Advanced bar
    const advSum = $("hub-adv-sum");
    if (advSum) {
      const drLabel = hub.selected.drafter === "dflash2" ? "极速加速 (DFlash2)" : hub.selected.drafter === "mtp" ? "传统加速 (MTP)" : "关闭加速";
      const efLabel = hub.selected.effort === "xhigh" ? "完整深度思考" : "标准思考";
      const words = CTX_WORDS[hub.selected.ctx] || "";
      const visOn = Boolean(s && s.vision_ready && hub.selected.vision);
      const kvTag = hub.selected.kv === "q4_0" ? " · Q4 KV" : "";
      advSum.textContent = `${hub.selected.ctx}${words ? ` (${words})` : ""} · ${drLabel} · 读文块 ${hub.selected.prefill} · ${efLabel}${kvTag}${visOn ? " · 视觉识图开" : ""}`;
    }

    // Disable DFlash2 button if pack missing
    const dfBtn = $("hub-drafter-seg")?.querySelector('button[data-v="dflash2"]');
    if (dfBtn && s) {
      dfBtn.disabled = !s.dflash2_ready;
      $("hub-drafter-hint").textContent = s.dflash2_ready
        ? `DFlash2 草稿包已就绪（${s.dflash2_mib} MiB，零智商损失且更省显存）`
        : "未检测到 DFlash2 草稿包，将使用传统 MTP";
    }

    // Smart contextual advice + optional 1-click fix action
    const adv = $("hub-advice");
    const advText = $("hub-advice-text");
    const advBtn = $("hub-advice-act");
    let tone = "ok";
    let msg = "";
    adviceAction = null;
    const ctx = hub.selected.ctx;
    const pf = Number(hub.selected.prefill);
    const prof = m ? m.profile : "generic";
    const SWIFT_KEY = "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-Q8_0";
    const hasSwift = Boolean(s && (s.models || []).some((x) => x.key === SWIFT_KEY));

    const CTX_RANK = {"32K": 32, "64K": 64, "96K": 96, "104K": 104, "128K": 128, "256K": 256, "512K": 512};
    const probeRec = m && m.probe && m.probe.recommended ? m.probe.recommended : null;
    if (probeRec && (CTX_RANK[ctx] || 0) > (CTX_RANK[probeRec.ctx] || 0)) {
      tone = "warn";
      msg = `自检提示：当前所选 ${ctx} 高于本机实测推荐上限 ${probeRec.ctx}（${probeRec.reason}）。`;
      adviceAction = {label: `套用推荐 ${probeRec.ctx}`, run: () => { hub.selected.ctx = probeRec.ctx; renderControls(); renderHero(); }};
    } else if (probeRec && ctx === probeRec.ctx) {
      tone = probeRec.safe ? "ok" : "warn";
      msg = `${probeRec.reason}（测于 ${m.probe.timestamp || "近期"}）。`;
    } else if (ctx === "512K" && (prof === "xl")) {
      tone = "warn";
      msg = `提示：${m ? m.title : "当前模型"}在 512K 下 32 GB 物理内存接近满载，建议日常使用 256K，或切到 Swift IQ3_S / IQ3_XXS。`;
      if (hasSwift) {
        adviceAction = {label: "一键切到 Swift IQ3_S", run: () => { hub.selected.model = SWIFT_KEY; renderAll(); }};
      }
    } else if (pf === 8192 && (ctx === "256K" || ctx === "512K") && (prof === "xl" || prof === "kquants")) {
      tone = "warn";
      msg = `提示：256K/512K 下 8192 分块在大体积模型上会吃掉较多系统提交内存，建议改用 6144（速度几乎一致且零警告）。`;
      adviceAction = {label: "改为推荐 6144", run: () => { hub.selected.prefill = 6144; renderControls(); renderHero(); }};
    } else if (ctx === "512K" && (prof === "swift" || prof === "gsq")) {
      tone = "ok";
      msg = prof === "swift"
        ? `已就绪：Swift IQ3_S + 512K（约 36 万汉字）实测 10,240 零门铃，读取 4,423 tok/s、生成 300.2 tok/s、检索满分 20/20。`
        : `已就绪：IQ3_XXS + 512K（约 36 万汉字）实测 10,240 零门铃，读取 3,519 tok/s、生成 270.7 tok/s、检索满分 20/20。`;
    } else if (ctx === "512K") {
      tone = "ok";
      msg = `已就绪：512K 可正常加载；Q4_K_S / ThinkingCap Q4_K_M 均已实测 205–244 tok/s、20/20 满分，注意少开重型后台软件。`;
    } else if (hub.selected.kv === "q4_0") {
      tone = "warn";
      msg = `已选 Q4 省显存 KV：在 Q4 档 256K/512K 下可多省显存装热专家；IQ3_S/IQ3_XXS 已全驻留无需开启。长文精确细节可能略有折损。`;
      adviceAction = {label: "恢复无损 INT8", run: () => { hub.selected.kv = "int8"; renderControls(); renderHero(); }};
    } else {
      const words = CTX_WORDS[ctx] || ctx;
      const dr = hub.selected.drafter === "dflash2" ? "DFlash2 极速加速" : hub.selected.drafter === "mtp" ? "传统 MTP 加速" : "无加速";
      msg = `当前将启动「${m ? m.title : "-"}」：单次可容纳 ${ctx}（${words}），启用 ${dr} 与${hub.selected.effort === "xhigh" ? "完整深度思考" : "标准思考"}，无损 INT8 记忆缓存。`;
    }
    adv.dataset.tone = tone;
    advText.textContent = msg;
    if (advBtn) {
      advBtn.hidden = !adviceAction;
      if (adviceAction) advBtn.textContent = adviceAction.label;
    }

    // Live hardware pills
    if (s && s.hardware) {
      const hw = s.hardware;
      const hl = s.highlights || {};
      const pills = [];
      const liveFreeMib = (s.state === "ready" && hl.free_vram_mib != null) ? hl.free_vram_mib : hw.free_vram_mib;
      if (liveFreeMib != null && hw.gpu_mib) {
        pills.push(`<span>空闲显存 <strong>${(liveFreeMib / 1024).toFixed(2)}</strong> / ${(hw.gpu_mib / 1024).toFixed(0)} GB</span>`);
      }
      if (hw.ram_avail_gib != null && hw.ram_total_gib != null) {
        pills.push(`<span>可用内存 <strong>${hw.ram_avail_gib}</strong> / ${hw.ram_total_gib} GB</span>`);
      }
      if (hw.commit_avail_gib != null && hw.commit_total_gib != null) {
        pills.push(`<span>系统提交余量 <strong>${hw.commit_avail_gib}</strong> / ${hw.commit_total_gib} GB</span>`);
      }
      $("hub-hw-pills").innerHTML = pills.join("");
    }
  }

  function renderModels() {
    const s = hub.state;
    if (!s) return;
    const list = s.models || [];
    $("hub-model-count").textContent = `共 ${list.length} 个本地模型 · 原始 GGUF 导入即享自动调优`;
    const activeKey = s.active && (s.state === "ready" || s.state === "starting") ? s.active.model : null;

    $("hub-model-grid").innerHTML = list.map((m) => {
      const sel = m.key === hub.selected.model;
      const running = m.key === activeKey;
      const runBadge = running
        ? `<span class="st-badge ${s.state === "ready" ? "st-badge--generating" : "st-badge--reading"}">${s.state === "ready" ? "运行中" : "加载中"}</span>`
        : `<span class="mcard__tag">${m.probe && m.probe.recommended ? "已测 · " : ""}推荐 ≤ ${esc(m.max_ctx_rec)}</span>`;
      return `<div class="mcard" data-key="${esc(m.key)}" data-selected="${sel}" tabindex="0" role="button">
        <div class="mcard__head">
          <div class="mcard__icon" data-theme="${esc(m.theme)}">${esc(modelInitials(m))}</div>
          <div class="mcard__meta">
            <div class="mcard__title">${esc(m.title)}</div>
            <div class="mcard__detail">${esc(m.detail || m.key)}</div>
          </div>
          ${runBadge}
        </div>
        <div class="mcard__blurb">${esc(modelBlurb(m))}</div>
        <div class="mcard__tags">
          <span class="mcard__tag mcard__tag--accent">${esc(m.resident_tag)}</span>
          ${m.ple_type ? `<span class="mcard__tag">PLE ${esc(m.ple_type)}</span>` : ""}
          <span class="mcard__tag">${esc(m.size_gib)} GB</span>
        </div>
        <div class="mcard__foot">
          <span>Profile: ${esc(m.profile)}</span>
          <button type="button" class="st-btn ${running ? "st-btn--secondary" : "st-btn--primary"} st-btn--xs" data-quick-launch="${esc(m.key)}">
            ${running ? (s.state === "ready" ? "去聊天" : "加载中…") : "选择并启动"}
          </button>
        </div>
      </div>`;
    }).join("");
  }

  function renderRdna3Strip() {
    const s = hub.state;
    const grid = $("rdna3-grid");
    if (!s || !grid) return;
    const a = s.active;
    const hl = s.highlights || {};
    const hw = s.hardware || {};

    $("rdna3-strip-sub").textContent = a && s.state === "ready"
      ? `${a.title} · ${a.ctx} · 统一 AVX-512 引擎运行中`
      : s.state_message || "未启动模型（仅显示本机硬件余量）";

    const items = [
      {
        k: "投机草稿引擎",
        v: a ? (a.drafter === "dflash2" ? `DFlash2 · spec ${a.spec}` : a.drafter === "mtp" ? `MTP · spec ${a.spec}` : "已关闭") : "未启动",
        s: hl.drafter_vram_mib
          ? `显存 ${hl.drafter_vram_mib} MiB${hl.drafter_capture_ms ? ` · 捕获 ${hl.drafter_capture_ms} ms` : ""}`
          : s.dflash2_ready ? `DFlash2 包已就绪 (${s.dflash2_mib} MiB)` : "MTP 可用",
      },
      {
        k: "专家驻留与门铃",
        v: hl.expert_slots ? `${hl.expert_slots} 槽${hl.zero_doorbell ? " · 零门铃" : ""}` : (a ? "加载中…" : "空闲"),
        s: hl.zero_doorbell === true
          ? "100% VRAM 零门铃图"
          : hl.pcie_mode ? `PCIe ${hl.pcie_mode}${hl.pin_by_need ? ` · 锁页 ${hl.pin_by_need}` : ""}` : "自动弹性专家缓存",
      },
      {
        k: "Prefill 与视觉",
        v: a ? `分块 ${a.prefill}${a.vision ? " · 识图开" : ""}` : "默认 6144",
        s: `${hl.wmma_layers ? `FP16 WMMA (${hl.wmma_layers})` : "FP16 WMMA + AVX-512"}${a && a.vision ? " · CPU 识图" : ""}`,
      },
      {
        k: "KV 与空闲显存",
        v: hl.min_free_vram_mib != null
          ? `余 ${(hl.min_free_vram_mib / 1024).toFixed(2)} GB`
          : (hw.free_vram_mib != null ? `余 ${(hw.free_vram_mib / 1024).toFixed(1)} GB` : "–"),
        s: `${hl.kv_mode === "Q4_0" ? "Q4_0 KV" : "无损 INT8 KV"}${hl.kv_hit_pct != null ? ` · 显存命中 ${hl.kv_hit_pct}%` : ""}`,
      },
      {
        k: "Windows 提交余量",
        v: hw.commit_avail_gib != null ? `${hw.commit_avail_gib} / ${hw.commit_total_gib} GB` : "–",
        s: hw.ram_avail_gib != null ? `物理内存可用 ${hw.ram_avail_gib} / ${hw.ram_total_gib} GB` : "",
      },
    ];
    grid.innerHTML = items.map((it) => `
      <div class="rdna3-item">
        <span class="rdna3-item__k">${esc(it.k)}</span>
        <span class="rdna3-item__v">${esc(it.v)}</span>
        <span class="rdna3-item__s">${esc(it.s)}</span>
      </div>`).join("");
  }

  function renderLogs() {
    const pre = $("hub-console-pre");
    if (!pre) return;
    const atBottom = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 48;
    if (!hub.logLines.length) {
      pre.textContent = "等待引擎日志输出…";
      return;
    }
    pre.innerHTML = hub.logLines.slice(-260).map((it) => {
      const cleaned = it.msg.replace(/\bno error\b/gi, "");
      const cls = /(失败|异常|\bERR\b|\berror\b|Traceback)/i.test(cleaned)
        ? " log-err"
        : /(WARNING|\bWARN\b)/i.test(cleaned) ? " log-warn" : "";
      return `<div><span class="log-t">${esc(it.t)}</span><span class="log-src log-src--${esc(it.src)}">[${esc(it.src)}]</span><span class="${cls}">${esc(it.msg)}</span></div>`;
    }).join("");
    $("hub-console-meta").textContent = `${hub.logLines.length} 行 · 最新 ${hub.logLines[hub.logLines.length - 1].t}`;
    if (atBottom) pre.scrollTop = pre.scrollHeight;
  }

  function renderAll() {
    renderHero();
    renderControls();
    renderModels();
    renderRdna3Strip();
    if (hub.state && $("hub-admin-url")) $("hub-admin-url").textContent = hub.state.hub_url || location.origin;
  }

  async function syncState() {
    try {
      const s = await hubFetch("/hub/state");
      const prev = hub.lastEngineState;
      hub.state = s;
      if (s.api_key && window.StrataApp) window.StrataApp.setLocalKey(s.api_key);

      if (!hub.initializedSelection) {
        const src = s.active || s.prefs || {};
        if (src.model) hub.selected.model = src.model;
        else if (s.models && s.models.length) hub.selected.model = s.models[0].key;
        if (src.ctx) hub.selected.ctx = src.ctx;
        if (src.drafter) hub.selected.drafter = src.drafter;
        if (src.prefill) hub.selected.prefill = Number(src.prefill);
        if (src.effort) hub.selected.effort = src.effort;
        if (src.suffix_draft != null) hub.selected.suffix_draft = Boolean(src.suffix_draft);
        if (src.vision != null) hub.selected.vision = Boolean(src.vision);
        if (src.kv) hub.selected.kv = src.kv;
        if (src.alias != null) hub.selected.alias = String(src.alias);
        hub.initializedSelection = true;
        // If a model is already ready and URL has no hash, keep user on chat or models nicely
        if (!location.hash && s.state === "ready" && window.StrataApp) {
          window.StrataApp.showTab("chat");
        }
      }

      // Auto-open console during loading / importing / error
      if ((s.state === "starting" || s.state === "importing" || s.state === "error") && prev !== s.state) {
        const c = $("hub-console");
        if (c) c.open = true;
      }

      // Transition to ready -> reload health & notify!
      if (prev && prev !== "ready" && s.state === "ready") {
        notify("success", "模型已就绪", `${s.active.title} · ${s.active.ctx} (${s.active.drafter.toUpperCase()})`);
        if (window.StrataApp) {
          window.StrataApp.reloadHealth();
          window.StrataApp.rerender();
        }
      } else if (prev && prev !== "error" && s.state === "error") {
        notify("error", "任务执行异常", s.last_error || "请展开实时引擎日志查看详情", 6000);
      }
      hub.lastEngineState = s.state;
      renderAll();
    } catch (e) {
      // Hub unavailable (e.g. direct serve/server.py without web_hub) -> hide hub-only controls gracefully
      if (!hub.state) {
        const mTab = $("tab-btn-models");
        if (mTab) mTab.hidden = true;
        const chip = $("hub-model-chip");
        if (chip) chip.hidden = true;
        const strip = $("rdna3-strip");
        if (strip) strip.hidden = true;
        const admin = $("hub-admin-card");
        if (admin) admin.hidden = true;
        if (window.StrataApp && window.StrataApp.getTab() === "models") window.StrataApp.showTab("chat");
        return;
      }
    }
    setTimeout(syncState, hub.state && (hub.state.state === "starting" || hub.state.state === "importing") ? 1000 : 2500);
  }

  async function syncLogs() {
    if (!hub.state) {
      setTimeout(syncLogs, 1200);
      return;
    }
    try {
      const data = await hubFetch(`/hub/logs?after=${hub.logSeq}`);
      if (data.lines && data.lines.length) {
        hub.logLines.push(...data.lines);
        if (hub.logLines.length > 500) hub.logLines.splice(0, hub.logLines.length - 500);
        hub.logSeq = data.seq;
        renderLogs();
      }
    } catch (e) { /* ignore transient */ }
    setTimeout(syncLogs, hub.state && (hub.state.state === "starting" || hub.state.state === "importing") ? 600 : 1800);
  }

  async function doStart(overrideModel = null) {
    if (overrideModel) hub.selected.model = overrideModel;
    const m = currentModelObj();
    if (!m) { notify("warn", "没有可用模型", "请先导入一个 GGUF 模型"); return; }
    const spec = hub.selected.drafter === "dflash2" ? 8 : hub.selected.drafter === "mtp" ? 4 : 1;
    try {
      $("hub-console").open = true;
      await hubFetch("/hub/start", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          model: m.key,
          ctx: hub.selected.ctx,
          drafter: hub.selected.drafter,
          spec,
          prefill: Number(hub.selected.prefill),
          effort: hub.selected.effort,
          suffix_draft: Boolean(hub.selected.suffix_draft),
          vision: Boolean(hub.selected.vision),
          kv: hub.selected.kv || "int8",
          alias: String(hub.selected.alias || "").trim(),
        }),
      });
      notify("info", "正在加载模型", `${m.title} · ${hub.selected.ctx} · ${hub.selected.drafter.toUpperCase()}`);
      syncState();
    } catch (e) {
      notify("error", "启动失败", String(e.message || e), 6000);
    }
  }

  async function doStop() {
    try {
      await hubFetch("/hub/stop", {method: "POST", headers: {"Content-Type": "application/json"}, body: "{}"});
      notify("info", "已停止模型", "显存与内存已释放。");
      if (window.StrataApp) window.StrataApp.reloadHealth();
      syncState();
    } catch (e) {
      notify("error", "停止失败", String(e.message || e), 5000);
    }
  }

  // Bind scenario presets
  $("hub-presets").addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-preset]");
    if (!btn) return;
    const p = PRESETS.find((x) => x.id === btn.dataset.preset);
    if (!p) return;
    const c = p.cfg;
    hub.selected.ctx = c.ctx;
    hub.selected.drafter = (c.drafter === "dflash2" && hub.state && !hub.state.dflash2_ready) ? "mtp" : c.drafter;
    hub.selected.prefill = c.prefill;
    hub.selected.effort = c.effort;
    hub.selected.suffix_draft = c.suffix_draft;
    if (p.preferModel && hub.state && (hub.state.models || []).some((m) => m.key === p.preferModel) && hub.selected.model !== p.preferModel) {
      hub.selected.model = p.preferModel;
      notify("info", `已套用「${p.title}」`, `已自动为你选中最适配 512K 的 ${p.preferModel} 模型，点「启动模型」即可生效。`);
    } else {
      notify("info", `已套用「${p.title}」`, p.spec, 2400);
    }
    renderAll();
  });

  $("hub-advice-act").onclick = () => { if (adviceAction && adviceAction.run) adviceAction.run(); };

  // Guide modal
  const openGuide = (on) => { $("guide-modal").hidden = !on; };
  $("hub-guide-btn").onclick = () => openGuide(true);
  $("guide-close").onclick = () => openGuide(false);
  $("guide-ok").onclick = () => openGuide(false);
  $("guide-modal").addEventListener("click", (ev) => { if (ev.target === $("guide-modal")) openGuide(false); });
  document.addEventListener("keydown", (ev) => { if (ev.key === "Escape" && !$("guide-modal").hidden) openGuide(false); });

  // Bind controls
  bindSeg("hub-ctx-seg", (v) => { hub.selected.ctx = v; });
  bindSeg("hub-drafter-seg", (v) => { hub.selected.drafter = v; });
  bindSeg("hub-prefill-seg", (v) => { hub.selected.prefill = Number(v); });
  bindSeg("hub-effort-seg", (v) => { hub.selected.effort = v; });
  bindSeg("hub-kv-seg", (v) => { hub.selected.kv = v; });
  const aliasInput = $("hub-alias-input");
  if (aliasInput) {
    aliasInput.addEventListener("input", () => {
      hub.selected.alias = aliasInput.value;
      renderHero();
    });
  }

  $("hub-suffix-toggle").onclick = () => {
    hub.selected.suffix_draft = !hub.selected.suffix_draft;
    renderControls();
  };
  $("hub-vision-toggle").onclick = () => {
    if ($("hub-vision-toggle").disabled) return;
    hub.selected.vision = !hub.selected.vision;
    renderControls();
    renderHero();
  };
  $("hub-model-chip").onclick = () => window.StrataApp && window.StrataApp.showTab("models");
  $("hub-start-btn").onclick = () => doStart();
  $("hub-stop-btn").onclick = () => doStop();
  const probeBtnEl = $("hub-probe-btn");
  if (probeBtnEl) {
    probeBtnEl.onclick = async () => {
      const m = currentModelObj();
      if (!m) return;
      try {
        await hubFetch("/hub/probe", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({model: m.key}),
        });
        notify("info", "已开始快速自检", `正在探测 ${m.title} 的上下文上限与速度，可在下方日志查看实时进度。`, 4500);
        syncState();
      } catch (e) {
        notify("error", "无法启动自检", String(e.message || e), 5000);
      }
    };
  }
  $("hub-quick-stop").onclick = () => doStop();
  $("hub-chat-btn").onclick = () => window.StrataApp && window.StrataApp.showTab("chat");
  $("chat-quick-start").onclick = () => doStart();
  $("chat-quick-models").onclick = () => window.StrataApp && window.StrataApp.showTab("models");

  $("hub-refresh-btn").onclick = async () => {
    try {
      await hubFetch("/hub/refresh-models", {method: "POST", headers: {"Content-Type": "application/json"}, body: "{}"});
      await syncState();
      notify("success", "已刷新模型列表");
    } catch (e) {
      notify("error", "刷新失败", String(e.message || e));
    }
  };

  $("hub-model-grid").addEventListener("click", (ev) => {
    const qbtn = ev.target.closest("[data-quick-launch]");
    if (qbtn) {
      ev.stopPropagation();
      const key = qbtn.dataset.quickLaunch;
      if (hub.state && hub.state.state === "ready" && hub.state.active && hub.state.active.model === key) {
        window.StrataApp && window.StrataApp.showTab("chat");
      } else {
        doStart(key);
      }
      return;
    }
    const card = ev.target.closest(".mcard[data-key]");
    if (!card) return;
    hub.selected.model = card.dataset.key;
    renderAll();
  });

  // Console actions (stop summary toggle when clicking inner buttons)
  for (const id of ["hub-log-copy", "hub-log-clear", "hub-log-folder"]) {
    $(id).addEventListener("click", (ev) => { ev.preventDefault(); ev.stopPropagation(); });
  }
  $("hub-log-copy").onclick = async () => {
    const txt = hub.logLines.map((x) => `[${x.t}] [${x.src}] ${x.msg}`).join("\n");
    try { await navigator.clipboard.writeText(txt); notify("success", "已复制日志"); } catch (e) { /* ignore */ }
  };
  $("hub-log-clear").onclick = async () => {
    hub.logLines = [];
    renderLogs();
    await hubFetch("/hub/logs/clear", {method: "POST", headers: {"Content-Type": "application/json"}, body: "{}"}).catch(() => {});
  };
  const openFolder = (target) => hubFetch("/hub/open-folder", {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({target}),
  }).catch((e) => notify("error", "打开目录失败", String(e.message || e)));
  $("hub-log-folder").onclick = () => openFolder("logs");
  $("hub-open-models-btn").onclick = () => openFolder("models");
  $("about-open-models").onclick = () => openFolder("models");
  $("about-open-logs").onclick = () => openFolder("logs");

  $("about-shutdown-hub").onclick = async () => {
    if (!confirm("确定停止当前推理服务并退出 Strata 网页后台吗？\n之后随时双击 Strata.exe 可重新打开。")) return;
    try {
      await hubFetch("/hub/shutdown", {method: "POST", headers: {"Content-Type": "application/json"}, body: "{}"});
      notify("info", "Strata 后台已退出", "现在可以关闭此浏览器标签页。", 8000);
    } catch (e) {
      notify("error", "退出失败", String(e.message || e));
    }
  };

  // Import GGUF modal
  const openModal = (on) => {
    $("import-modal").hidden = !on;
    if (on) {
      const box = $("imp-inspect-box");
      if (hub.state && hub.state.state === "ready") {
        box.hidden = false;
        box.dataset.tone = "";
        box.textContent = "提示：当前有模型正在运行，你可以先选择并校验 GGUF 文件；点击「开始导入」前请先停止当前模型。";
        $("imp-go-btn").disabled = true;
      } else {
        box.hidden = true;
        $("imp-go-btn").disabled = false;
      }
    }
  };
  $("hub-import-btn").onclick = () => openModal(true);
  $("import-close").onclick = () => openModal(false);
  $("import-modal").addEventListener("click", (ev) => { if (ev.target === $("import-modal")) openModal(false); });
  document.addEventListener("keydown", (ev) => { if (ev.key === "Escape" && !$("import-modal").hidden) openModal(false); });

  async function pickInto(inputId, title) {
    try {
      const cur = $(inputId).value.trim() || $("imp-main").value.trim();
      const initDir = cur ? cur.replace(/[\\/][^\\/]+$/, "") : "";
      const res = await hubFetch("/hub/pick-file", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({title, initial_dir: initDir}),
      });
      if (res.path) $(inputId).value = res.path;
    } catch (e) {
      notify("error", "无法打开文件选择框", String(e.message || e));
    }
  }
  $("imp-pick-main").onclick = () => pickInto("imp-main", "选择 Qwen4-35B-A3B 第一分片（00001）");
  $("imp-pick-ple").onclick = () => pickInto("imp-ple", "选择配套的第二分片（00002）或 ngram-Q8.gguf");

  $("imp-check-btn").onclick = async () => {
    const box = $("imp-inspect-box");
    box.hidden = false;
    box.dataset.tone = "";
    box.textContent = "正在校验 GGUF 结构与磁盘空间…";
    try {
      const info = await hubFetch("/hub/inspect-gguf", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({main: $("imp-main").value, ple: $("imp-ple").value}),
      });
      box.dataset.tone = info.enough_space ? "ok" : "error";
      box.textContent = `校验通过！PLE 类型：${info.ple_type}${info.shared_ple ? "（可硬链接复用 GSQ Q8 PLE，节省空间）" : ""} · 需要约 ${info.need_gib} GiB，当前磁盘剩余 ${info.free_gib} GiB。`;
    } catch (e) {
      box.dataset.tone = "error";
      box.textContent = `校验未通过：${e.message || e}`;
    }
  };

  $("imp-go-btn").onclick = async () => {
    try {
      await hubFetch("/hub/import", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({main: $("imp-main").value, ple: $("imp-ple").value}),
      });
      openModal(false);
      $("hub-console").open = true;
      notify("info", "已开始导入 GGUF", "请在下方实时日志中查看 1/5 ~ 5/5 进度。", 5000);
      syncState();
    } catch (e) {
      const box = $("imp-inspect-box");
      box.hidden = false;
      box.dataset.tone = "error";
      box.textContent = `无法开始导入：${e.message || e}`;
    }
  };

  // Start polling
  syncState();
  syncLogs();
})();
