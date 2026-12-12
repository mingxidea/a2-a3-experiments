"use strict";
(() => {
  const rows = window.CENTRES;
  if (!rows) return;
  const $ = id => document.getElementById(id);
  const arms = ["S0","Early","E3"];
  const unique = key => [...new Set(rows.map(c => c[key]))];
  const fmt = x => x.toFixed(5);
  const signed = x => (x < 0 ? "−" : "+") + fmt(Math.abs(x));
  const human = s => s.replaceAll("_"," ");
  let current, limit = 3;
  function node(tag,text,cls) {
    const n = document.createElement(tag);
    if (text !== undefined) n.textContent = text;
    if (cls) n.className = cls;
    return n;
  }
  function button(parent,text,value,callback) {
    const el = node("button", text);
    el.value = value;
    el.onclick = callback;
    parent.append(el);
    return el;
  }
  function mark(id,value) {
    for (const b of $(id).querySelectorAll("button")) {
      b.setAttribute("aria-pressed", String(b.value === String(value)));
    }
  }
  function locationOf(c) { return c.source + " · " + human(c.style) + " · " + c.tag; }
  const small = matchMedia("(max-width:1120px)");
  $("changes").open = !small.matches;
  small.addEventListener("change", () => { $("changes").open = !small.matches; });
  for (const sign of [-1,1]) {
    const section = node("div"), links = node("div");
    const changed = rows.filter(c => c.diff===sign);
    const title = (sign<0 ? "丢失" : "新增") + " · " + changed.length;
    section.append(node("h2",title, sign<0 ? "loss" : "gain"), links);
    const groups = new Map();
    for (const c of changed) {
      const key = c.source + " · " + human(c.style);
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(c);
    }
    for (const [key,items] of [...groups].sort((a,b) => b[1].length-a[1].length)) {
      const row = node("div", undefined, "links");
      links.append(node("h3",key),row);
      for (const c of items) {
        const b = button(row,c.tag,rows.indexOf(c),() => {
          render(c);
          if (small.matches) $("changes").open = false;
        });
        b.setAttribute("aria-label",key+" "+c.tag);
        b.title = "E3 首位 · " + human(c.arms.E3.order[0][0]);
      }
    }
    $("links").append(section);
  }
  function chart(value) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg","svg");
    svg.setAttribute("viewBox","0 0 200 9");
    svg.setAttribute("preserveAspectRatio","none");
    svg.setAttribute("aria-hidden","true");
    function rect(x,y,width,height,color) {
      const part = document.createElementNS(svg.namespaceURI,"rect");
      for (const [k,v] of Object.entries({x,y,width,height,fill:color})) part.setAttribute(k,v);
      svg.append(part);
    }
    rect(0,2,200,5,"#edf1f6");
    rect(99.6,0,0.8,9,"#a1abb9");
    rect(100+Math.min(0,value)*100,2,Math.abs(value)*100,5,"currentColor");
    return svg;
  }
  function card(c, arm) {
    const score = c.arms[arm], win = score.rank === 1;
    const card = node("article"), title = node("div",undefined,"card-title");
    title.append(node("strong",arm), node("span","目标第 " + score.rank + " / 22 名",win?"":"miss"));
    const metrics = node("div",undefined,"metric-grid");
    ["PSNR · dB ↑","DINO_mix ↑","LPIPS ↓","R03 ↑"].forEach((name,i) => {
      const el = node("div",name);
      el.append(node("strong",score.metrics[i].toFixed(i===0?3:4)));
      metrics.append(el);
    });
    const margin = node("div",undefined,"margin");
    margin.append(node("b",(win?"领先 ":"落后 ") + fmt(Math.abs(score.margin)),win?"":"miss"),
                  "最强对手 · " + human(score.rival));
    const ranks = node("div",undefined,"ranks");
    function rankLine(rank,style,value) {
      const kind = style===c.style ? "target" : style===score.rival ? "rival" : "";
      const line = node("div", undefined, "row "+kind+(rank>limit?" extra":""));
      line.append(node("span",rank),node("span",human(style)),node("span",fmt(value)));
      line.append(chart(value));
      ranks.append(line);
    }
    score.order.slice(0,limit).forEach(([style,value],i) => rankLine(i+1,style,value));
    if (score.rank>limit) rankLine(score.rank,c.style,score.target);
    card.append(title,margin,metrics,ranks);
    return card;
  }
  function render(c) {
    current = c;
    const index = rows.indexOf(c);
    $("source").value = c.source;
    $("style").value = c.style;
    mark("rates",c.tag);
    mark("limits",limit);
    mark("links",index);
    $("count").textContent = (index+1)+" / "+rows.length;
    $("current").textContent = locationOf(c);
    $("cards").replaceChildren(...arms.map(a => card(c,a)));
    const {E3,S0} = c.arms;
    const rivals = S0.rival===E3.rival ? "最强对手不变" :
      "最强对手由 " + human(S0.rival) + " 变为 " + human(E3.rival);
    const result = c.diff<0 ? "丢失命中" : c.diff>0 ? "新增命中" : E3.rank===1 ? "均命中" : "均未命中";
    $("delta").textContent = "S0 → E3　" + result + "。目标相似度 " + signed(E3.target-S0.target) +
      "，最强对手相似度 " + signed(E3.peak-S0.peak) + "，分差变化 " + signed(E3.margin-S0.margin) + "。" + rivals + "。";
  }
  function select(tag) {
    render(rows.find(c => c.source===$("source").value && c.style===$("style").value && c.tag===tag));
  }
  function move(step) { render(rows[(rows.indexOf(current)+step+rows.length)%rows.length]); }
  for (const id of ["source","style"]) {
    $(id).replaceChildren(...unique(id).map(x => new Option(human(x),x)));
    $(id).onchange = () => select(current.tag);
  }
  for (const tag of unique("tag")) button($("rates"),tag,tag,() => select(tag));
  for (const n of [3,5,10,22]) {
    button($("limits"),n===22 ? "全部 22 名" : "前 "+n+" 名",n,() => {
      limit = n;
      render(current);
    });
  }
  $("prev").onclick = () => move(-1);
  $("next").onclick = () => move(1);

  document.addEventListener("keydown",e => {
    if (e.altKey || e.metaKey || e.ctrlKey || e.target.tagName==="SELECT") return;
    const step = e.key==="ArrowRight" ? 1 : e.key==="ArrowLeft" ? -1 : 0;
    if (!step) return;
    e.preventDefault();
    move(step);
  });
  render(rows.find(c => c.source==="kodim15" && c.style==="Vector" && c.tag==="R160"));
  $("loading").hidden = true;
  $("app").hidden = false;
})();
