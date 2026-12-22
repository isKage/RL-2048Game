/* ==========================================================================
   RL-2048Game · Post-Decision TD — Interactive showcase logic
   Completely separate from the online 2048 game engine in online/js/.
   ========================================================================== */
(function () {
  "use strict";

  const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ------------------------------------------------------------------------
   * 1. Sticky header solid state + scrollspy
   * ------------------------------------------------------------------------ */
  const nav = document.getElementById("site-nav");
  const navLinks = Array.from(document.querySelectorAll(".nav-links a[href^='#']"));
  const sections = navLinks
    .map((a) => document.querySelector(a.getAttribute("href")))
    .filter(Boolean);

  function onScroll() {
    if (nav) nav.classList.toggle("is-solid", window.scrollY > 24);
    const y = window.scrollY + 110;
    let activeId = sections[0] ? sections[0].id : "";
    for (const sec of sections) {
      if (sec.offsetTop <= y) activeId = sec.id;
    }
    for (const a of navLinks) {
      a.classList.toggle("active", a.getAttribute("href") === "#" + activeId);
    }
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  /* ------------------------------------------------------------------------
   * 2. Scroll reveal animations
   * ------------------------------------------------------------------------ */
  const reveals = Array.from(document.querySelectorAll(".reveal"));
  if ("IntersectionObserver" in window && !reduced) {
    const io = new IntersectionObserver(
      (entries) => {
        for (const e of entries) {
          if (e.isIntersecting) {
            e.target.classList.add("in-view");
            io.unobserve(e.target);
          }
        }
      },
      { threshold: 0.12, rootMargin: "0px 0px -30px 0px" }
    );
    reveals.forEach((el) => io.observe(el));
  } else {
    reveals.forEach((el) => el.classList.add("in-view"));
  }

  /* ------------------------------------------------------------------------
   * 3. Hero animated dual-color particle canvas (SADL-inspired)
   * ------------------------------------------------------------------------ */
  const canvas = document.getElementById("hero-canvas");
  if (canvas && !reduced) {
    const ctx = canvas.getContext("2d");
    const colors = ["#4db8ff", "#ff7a66", "#34d399", "#f5b942"];
    let w = 0, h = 0, dpr = 1;
    let particles = [];
    const mouse = { x: -9999, y: -9999 };

    function resize() {
      const rect = canvas.parentElement.getBoundingClientRect();
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      w = rect.width;
      h = rect.height;
      canvas.width = w * dpr;
      canvas.height = h * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const count = Math.max(36, Math.min(82, Math.floor((w * h) / 14500)));
      particles = Array.from({ length: count }, (_, i) => ({
        x: Math.random() * w,
        y: Math.random() * h,
        vx: (Math.random() - 0.5) * 0.38,
        vy: (Math.random() - 0.5) * 0.38,
        r: 1.5 + Math.random() * 2.1,
        c: colors[i % colors.length],
        a: 0.35 + Math.random() * 0.45,
      }));
    }

    canvas.parentElement.addEventListener("pointermove", (e) => {
      const r = canvas.getBoundingClientRect();
      mouse.x = e.clientX - r.left;
      mouse.y = e.clientY - r.top;
    });
    canvas.parentElement.addEventListener("pointerleave", () => {
      mouse.x = -9999;
      mouse.y = -9999;
    });

    function tick() {
      ctx.clearRect(0, 0, w, h);
      for (let i = 0; i < particles.length; i++) {
        const p = particles[i];
        const dx = p.x - mouse.x;
        const dy = p.y - mouse.y;
        const dist = Math.hypot(dx, dy);
        if (dist > 0 && dist < 110) {
          const f = (110 - dist) / 110;
          p.x += (dx / dist) * f * 1.4;
          p.y += (dy / dist) * f * 1.4;
        }
        p.x += p.vx;
        p.y += p.vy;
        if (p.x < -10) p.x = w + 10;
        if (p.x > w + 10) p.x = -10;
        if (p.y < -10) p.y = h + 10;
        if (p.y > h + 10) p.y = -10;

        for (let j = i + 1; j < particles.length; j++) {
          const q = particles[j];
          const d = Math.hypot(p.x - q.x, p.y - q.y);
          if (d < 120) {
            ctx.beginPath();
            ctx.moveTo(p.x, p.y);
            ctx.lineTo(q.x, q.y);
            ctx.strokeStyle = `rgba(148, 163, 184, ${(1 - d / 120) * 0.14})`;
            ctx.lineWidth = 0.8;
            ctx.stroke();
          }
        }

        ctx.beginPath();
        ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
        ctx.fillStyle = p.c;
        ctx.globalAlpha = p.a;
        ctx.fill();
        ctx.globalAlpha = 1;
      }
      requestAnimationFrame(tick);
    }

    resize();
    window.addEventListener("resize", resize);
    requestAnimationFrame(tick);
  }

  /* ------------------------------------------------------------------------
   * 4. Interactive 2048 Two-Phase Step Simulator (#idea)
   * ------------------------------------------------------------------------ */
  const bS = document.getElementById("board-s");
  const bSp = document.getElementById("board-sp");
  const bSpp = document.getElementById("board-spp");
  const simReward = document.getElementById("sim-reward");
  const simEmpty = document.getElementById("sim-empty");
  const simActionLabel = document.getElementById("sim-action-label");
  const dirBtns = Array.from(document.querySelectorAll(".dir-btn[data-dir]"));

  if (bS && bSp && bSpp) {
    let curBoard = [
      2, 2, 4, 0,
      8, 0, 4, 0,
      0, 2, 0, 0,
      0, 0, 0, 0,
    ];
    let lastDir = "left";
    let lastNext = null;
    let lastSpawn = -1;

    function slideLine(line) {
      const nums = line.filter((v) => v !== 0);
      const out = [];
      let gain = 0;
      for (let i = 0; i < nums.length; i++) {
        if (i + 1 < nums.length && nums[i] === nums[i + 1]) {
          const m = nums[i] * 2;
          out.push(m);
          gain += m;
          i++;
        } else {
          out.push(nums[i]);
        }
      }
      while (out.length < 4) out.push(0);
      return { line: out, gain };
    }

    function applyMove(board, dir) {
      const next = new Array(16).fill(0);
      let gain = 0;
      for (let k = 0; k < 4; k++) {
        let line;
        if (dir === "left") line = [board[k * 4], board[k * 4 + 1], board[k * 4 + 2], board[k * 4 + 3]];
        else if (dir === "right") line = [board[k * 4 + 3], board[k * 4 + 2], board[k * 4 + 1], board[k * 4]];
        else if (dir === "up") line = [board[k], board[k + 4], board[k + 8], board[k + 12]];
        else line = [board[k + 12], board[k + 8], board[k + 4], board[k]];

        const res = slideLine(line);
        gain += res.gain;
        const l = res.line;
        if (dir === "left") { for (let c = 0; c < 4; c++) next[k * 4 + c] = l[c]; }
        else if (dir === "right") { for (let c = 0; c < 4; c++) next[k * 4 + 3 - c] = l[c]; }
        else if (dir === "up") { for (let r = 0; r < 4; r++) next[r * 4 + k] = l[r]; }
        else { for (let r = 0; r < 4; r++) next[(3 - r) * 4 + k] = l[r]; }
      }
      const changed = next.some((v, i) => v !== board[i]);
      return { board: next, gain, changed };
    }

    function spawnRandom(board) {
      const empty = [];
      board.forEach((v, i) => { if (v === 0) empty.push(i); });
      if (!empty.length) return { board: board.slice(), idx: -1, emptyCount: 0 };
      const idx = empty[Math.floor(Math.random() * empty.length)];
      const out = board.slice();
      out[idx] = Math.random() < 0.9 ? 2 : 4;
      return { board: out, idx, emptyCount: empty.length };
    }

    function renderMiniBoard(el, board, spawnIdx) {
      el.innerHTML = "";
      board.forEach((v, i) => {
        const d = document.createElement("div");
        d.className = "tile" + (v ? " v" + Math.min(v, 128) : "") + (i === spawnIdx ? " spawn" : "");
        d.textContent = v || "";
        el.appendChild(d);
      });
    }

    const dirNames = { left: "左 ←", up: "上 ↑", right: "右 →", down: "下 ↓" };

    function updateSim(dir) {
      lastDir = dir;
      const m = applyMove(curBoard, dir);
      const sp = spawnRandom(m.board);
      lastNext = sp.board;
      lastSpawn = sp.idx;

      renderMiniBoard(bS, curBoard, -1);
      renderMiniBoard(bSp, m.board, -1);
      renderMiniBoard(bSpp, sp.board, sp.idx);

      dirBtns.forEach((b) => b.classList.toggle("active", b.dataset.dir === dir));
      if (simActionLabel) simActionLabel.textContent = m.changed ? `a = ${dirNames[dir]}` : `无效动作`;
      if (simReward) simReward.textContent = `+${m.gain}`;
      if (simEmpty) simEmpty.textContent = `${sp.emptyCount} 格`;
    }

    dirBtns.forEach((b) => b.addEventListener("click", () => updateSim(b.dataset.dir)));
    const resampleBtn = document.getElementById("sim-resample");
    if (resampleBtn) resampleBtn.addEventListener("click", () => updateSim(lastDir));
    const advanceBtn = document.getElementById("sim-advance");
    if (advanceBtn) {
      advanceBtn.addEventListener("click", () => {
        if (lastNext) curBoard = lastNext;
        updateSim(lastDir);
      });
    }
    const resetBtn = document.getElementById("sim-reset");
    if (resetBtn) {
      resetBtn.addEventListener("click", () => {
        curBoard = [
          2, 2, 4, 0,
          8, 0, 4, 0,
          0, 2, 0, 0,
          0, 0, 0, 0,
        ];
        updateSim("left");
      });
    }
    updateSim("left");
  }

  /* ------------------------------------------------------------------------
   * 5. Interactive Bellman Reordering Toggle (#theory)
   * ------------------------------------------------------------------------ */
  const bellBtns = Array.from(document.querySelectorAll("[data-bellman]"));
  const bellEq = document.getElementById("bellman-eq");
  const bellStatus = document.getElementById("bellman-status");
  const bellExplain = document.getElementById("bellman-explain");
  if (bellBtns.length && bellEq && bellStatus && bellExplain) {
    const modes = {
      pre: {
        statusClass: "bellman-status bad",
        statusText: "max ∘ 𝔼 · 未知 P 卡在决策内层",
        eq: `V*(s) = max<sub>a∈𝒜(s)</sub> { r<sub>det</sub>(s,a) + <span class="c-coral">𝔼<sub>s″∼P(·|f(s,a))</sub> [ r<sub>sto</sub>(f(s,a), s″) + γ V*(s″) ]</span> }`,
        explain: "即使给出精确的 V*(s)，由于外生转移分布 P(·|s′) 未知，内层期望无法计算，智能体在决策时刻无法完成 argmax_a，因此传统 TD-State 在黑盒随机环境下直接失败。",
      },
      post: {
        statusClass: "bellman-status good",
        statusText: "𝔼 ∘ max · 单样本即可无偏逼近",
        eq: `U*(s′) = <span class="c-sky">𝔼<sub>s″∼P(·|s′)</sub></span> [ r<sub>sto</sub>(s′, s″) + γ max<sub>a′∈𝒜(s″)</sub> { r<sub>det</sub>(s″, a′) + U*(f(s″, a′)) } ]`,
        explain: "定义 U*(s′) 把未知期望整体打包并消去 V* 后，期望 𝔼 移到最外层。环境给出的一次 (r_sto, s″) 就是外层期望的无偏样本；内层 max 只依赖已知规则 f 与当前 U，无需知道 P。",
      },
    };
    bellBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.dataset.bellman;
        const m = modes[key];
        bellBtns.forEach((b) => b.classList.toggle("active", b === btn));
        bellStatus.className = m.statusClass;
        bellStatus.textContent = m.statusText;
        bellEq.innerHTML = m.eq;
        bellExplain.textContent = m.explain;
      });
    });
  }

  /* ------------------------------------------------------------------------
   * 6. Interactive Lookup-Cost Slider (#method)
   * ------------------------------------------------------------------------ */
  const actionSlider = document.getElementById("slider-actions");
  const emptySlider = document.getElementById("slider-empty");
  const actionVal = document.getElementById("val-actions");
  const emptyVal = document.getElementById("val-empty");
  const barState = document.getElementById("bar-state");
  const barAfter = document.getElementById("bar-after");
  const barDual = document.getElementById("bar-dual");
  const numState = document.getElementById("num-state");
  const numAfter = document.getElementById("num-after");
  const numDual = document.getElementById("num-dual");
  const savingNote = document.getElementById("lookup-saving");

  function updateLookups() {
    if (!actionSlider || !emptySlider) return;
    const A = parseInt(actionSlider.value, 10);
    const k = parseInt(emptySlider.value, 10);
    actionVal.textContent = `${A}`;
    emptyVal.textContent = `${k}`;

    const cState = A * 2 * k + 1;
    const cAfter = A + A;
    const cDual = A + 1;
    const maxVal = Math.max(cState, cAfter, cDual, 1);

    barState.style.width = `${Math.max(4, (cState / maxVal) * 100)}%`;
    barAfter.style.width = `${Math.max(4, (cAfter / maxVal) * 100)}%`;
    barDual.style.width = `${Math.max(4, (cDual / maxVal) * 100)}%`;

    numState.textContent = `${cState} 次`;
    numAfter.textContent = `${cAfter} 次`;
    numDual.textContent = `${cDual} 次`;

    const pct = Math.round(((cAfter - cDual) / cAfter) * 100);
    savingNote.innerHTML = `相比 Post-Decision TD（算法 1），Coupled-Dual TD 将单步查表从 <strong>${cAfter}</strong> 降到 <strong>${cDual}</strong>，节省 <strong>${pct}%</strong>（学习阶段从 ${A} 次前瞻降为 1 次 V(s″)）。`;
  }
  if (actionSlider && emptySlider) {
    actionSlider.addEventListener("input", updateLookups);
    emptySlider.addEventListener("input", updateLookups);
    updateLookups();
  }

  /* ------------------------------------------------------------------------
   * 7. Results Chart / Table Toggle & Curve Tabs (#results)
   * ------------------------------------------------------------------------ */
  const viewBtns = Array.from(document.querySelectorAll("[data-res-view]"));
  const viewChart = document.getElementById("res-chart-view");
  const viewTable = document.getElementById("res-table-view");
  viewBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.resView;
      viewBtns.forEach((b) => b.classList.toggle("active", b === btn));
      viewChart.classList.toggle("hidden", mode !== "chart");
      viewTable.classList.toggle("hidden", mode !== "table");
    });
  });

  const figBtns = Array.from(document.querySelectorAll("[data-fig-tab]"));
  const figRepro = document.getElementById("fig-repro");
  const figPds = document.getElementById("fig-pds");
  figBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.figTab;
      figBtns.forEach((b) => b.classList.toggle("active", b === btn));
      figRepro.classList.toggle("hidden", tab !== "repro");
      figPds.classList.toggle("hidden", tab !== "pds");
    });
  });

  /* ------------------------------------------------------------------------
   * 8. BibTeX Copy Button
   * ------------------------------------------------------------------------ */
  const copyBtn = document.getElementById("copy-bib");
  const bibText = document.getElementById("bib-text");
  if (copyBtn && bibText) {
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(bibText.textContent.trim());
        copyBtn.textContent = "Copied ✓";
        copyBtn.classList.add("copied");
        setTimeout(() => {
          copyBtn.textContent = "Copy";
          copyBtn.classList.remove("copied");
        }, 1800);
      } catch (err) {
        copyBtn.textContent = "Select & Copy";
      }
    });
  }
})();
