"use strict";
(() => {
  const $ = id => document.getElementById(id);
  if (!window.PANEL) return;
  const titles = {ref:"参考图", S0:"S0", E3:"原 E3", Repair:"末段 1.25", Start:"起始 0.80"};
  const descriptions = {ref:"原始 PNG", S0:"静态基线", E3:"风格 1.00 → 1.15", Repair:"风格 1.00 → 1.25", Start:"风格 0.80 → 1.15"};
  const digits = (x, n = 3) => x.toFixed(n);
  const signed = (x, n) => (x > 0 ? "+" : x < 0 ? "−" : "") + digits(Math.abs(x), n);
  const tone = x => x > 0 ? "up" : x < 0 ? "down" : "";
  const label = x => x.replaceAll("_", " ");
  const hit = x => x ? "命中" : "未命中";
  const change = x => x > 0 ? "新增" : x < 0 ? "丢失" : "不变";
  const match = (c, s, y, t) => c.source === s && c.style === y && c.tag === t;
  const rows = window.PANEL;
  const unique = k => [...new Set(rows.map(c => c[k]))];
  let arms, cell, base = "E3", zoomArm;
  const diff = c => c.scores.Start.csd - c.scores[base].csd;
  function options(id, values, formatter = label) {
    $(id).replaceChildren(...values.map(x => new Option(formatter(x), x)));
  }

  function actions(id, values, formatter, onClick) {
    $(id).replaceChildren(...values.map(x => {
      const b = document.createElement("button");
      b.textContent = formatter(x);
      b.value = x;
      b.onclick = () => onClick(x);
      return b;
    }));
  }

  function mark(id, value) {
    for (const b of $(id).querySelectorAll("button")) {
      b.setAttribute("aria-pressed", String(b.value === value));
    }
  }

  function path(arm) {
    return "data/" + (arm === "ref" ? cell.source + ".png" : cell.scores[arm].file);
  }

  function zoom(arm) {
    zoomArm = arm;
    $("zoom-title").textContent = cell.source + " · " + label(cell.style) + " · " + cell.tag + " · " + titles[arm];
    $("large").src = $("open").href = path(arm);
    $("large").alt = $("zoom-title").textContent;
    mark("arms", arm);
    if (!$("zoom").open) $("zoom").showModal();
  }

  function card(arm) {
    const article = document.createElement("article");
    const metrics = cell.scores[arm], baseline = cell.scores[base];
    const ref = arm === "ref";
    const row = (title, value, delta = "", color = "", valueColor = "") =>
      '<div class="metric"><span>' + title + '</span><strong class="' + valueColor + '">' +
      value + '</strong><em class="' + color + '">' + delta + '</em></div>';
    function score(title, field, n) {
      const d = metrics[field] - baseline[field];
      const csd = field === "csd";
      const value = csd ? hit(metrics[field]) : digits(metrics[field], n);
      const text = arm === base ? "基准" : csd ? change(d) : signed(d, n);
      return row(title, value, text, tone(d), csd ? (metrics[field] ? "hit" : "miss") : "");
    }
    if (arm === "Start") article.className = "candidate";
    article.innerHTML = '<div class="caption"><strong>' + titles[arm] + '</strong><span>' +
      descriptions[arm] + '</span></div><button class="frame"><img></button><div class="metrics">' +
      (ref ? row("图像尺寸", "读取中") + row("安装 bpp", digits(cell.installed, 6)) +
             row("首次使用 bpp", digits(cell.first, 6))
           : score("PSNR · dB", "psnr", 3) + score("R03", "r03", 4) + score("CSD", "csd")) +
      '</div>';
    const button = article.querySelector("button");
    const img = button.querySelector("img");
    button.setAttribute("aria-label", "放大" + titles[arm]);
    button.onclick = () => zoom(arm);
    img.alt = cell.source + " · " + titles[arm];
    if (ref) img.onload = () => {
      if (article.isConnected) {
        $("grid").classList.toggle("portrait", img.naturalHeight > img.naturalWidth);
        article.querySelector(".metric strong").textContent = img.naturalWidth + " × " + img.naturalHeight;
      }
    };
    img.onerror = () => { img.alt = "未找到图片，请检查 data 目录"; };
    img.src = path(arm);
    return article;
  }

  function render(selected) {
    cell = selected;
    $("source").value = cell.source;
    $("style").value = cell.style;
    $("baseline").value = base;
    mark("tags", cell.tag);
    mark("jump", String(rows.indexOf(cell)));
    $("count").textContent = (rows.indexOf(cell) + 1) + " / " + rows.length;
    $("title").textContent = cell.source + "  /  " + label(cell.style) + "  /  " + cell.tag;
    $("bits").textContent = "同参考图、同码包　·　表中差值为各方案减 " + titles[base];
    $("grid").replaceChildren(...arms.map(card));
    const {Start, E3} = cell.scores;
    $("note").textContent = "本格起始 0.80 相对原 E3 的 R03 " + signed(Start.r03 - E3.r03, 4) +
      "，CSD " + hit(E3.csd) + " → " + hit(Start.csd) + "。相对 Early 的 PSNR " +
      signed(Start.psnr - cell.earlyPSNR, 3) + " dB。";
  }

  function select(tag = cell.tag) {
    render(rows.find(c => match(c, $("source").value, $("style").value, tag)));
  }
  function move(step) {
    render(rows[(rows.indexOf(cell) + step + rows.length) % rows.length]);
  }

  function changeLinks() {
    const jump = $("jump"), changes = rows.filter(diff);
    const heading = document.createElement("strong");
    const hits = arm => rows.reduce((n,c) => n + c.scores[arm].csd, 0);
    heading.textContent = "CSD 命中　" + titles[base] + " " + hits(base) + "/24 → 起始 0.80 " + hits("Start") + "/24";
    jump.replaceChildren(heading);
    if (!changes.length) jump.append("24 格均无命中翻转。");
    for (const c of changes) {
      const button = document.createElement("button");
      const badge = document.createElement("b");
      badge.className = tone(diff(c));
      badge.textContent = change(diff(c));
      button.value = String(rows.indexOf(c));
      button.append(badge, c.source.slice(-2) + " · " + label(c.style) + " · " + c.tag);
      button.onclick = () => render(c);
      jump.append(button);
    }
    return changes;
  }

  function enter(second) {
    mark("modes", second);
    arms = ["ref", second, "E3", "Start"];
    if (base !== "E3") base = second;
    options("baseline", ["E3", second], a => titles[a]);
    actions("arms", arms, a => titles[a], zoom);
    const changes = changeLinks();
    render(cell || changes[0] || rows[0]);
  }

  options("source", unique("source"));
  options("style", unique("style"));
  actions("tags", unique("tag"), t => t, select);
  for (const b of $("modes").children) b.onclick = () => enter(b.value);
  $("source").onchange = $("style").onchange = () => select();
  $("baseline").onchange = () => { base = $("baseline").value; changeLinks(); render(cell); };
  $("prev").onclick = () => move(-1);
  $("next").onclick = () => move(1);
  $("close").onclick = () => $("zoom").close();
  $("zoom").onclick = e => { if (e.target === $("zoom")) $("zoom").close(); };
  document.addEventListener("keydown", e => {
    if (e.altKey || e.metaKey || e.ctrlKey || e.target.tagName === "SELECT") return;
    const step = e.key === "ArrowLeft" ? -1 : e.key === "ArrowRight" ? 1 : 0;
    if ($("zoom").open && /^[1-4]$/.test(e.key)) zoom(arms[Number(e.key) - 1]);
    if (!step) return;
    e.preventDefault();
    if ($("zoom").open) zoom(arms[(arms.indexOf(zoomArm) + step + arms.length) % arms.length]);
    else move(step);
  });
  enter("S0");
  $("app").hidden = false;
  $("loading").hidden = true;
})();
