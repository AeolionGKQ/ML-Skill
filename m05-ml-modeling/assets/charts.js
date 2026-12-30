/* 报告里的交互图表。不依赖任何外部库，断网也能用。数据来自页面里 id 为 data 的 JSON。 */
(function () {
  "use strict";
  var holder = document.getElementById("data");
  var D = holder ? JSON.parse(holder.textContent) : {};
  var U = D.unit ? " " + D.unit : "";
  var $ = function (id) { return document.getElementById(id); };

  /* ---------- 基础工具 ---------- */
  function num(v, digits) {
    if (v === null || v === undefined || !isFinite(v)) return "—";
    if (v === 0) return "0";
    var places = Math.min(Math.max(0, (digits || 3) - 1 - Math.floor(Math.log10(Math.abs(v)))), 8);
    return v.toLocaleString("en-US", { minimumFractionDigits: places, maximumFractionDigits: places }).replace("-", "−");
  }
  function trim(v) { var t = num(v, 4); return t.indexOf(".") < 0 ? t : t.replace(/0+$/, "").replace(/\.$/, ""); }
  function signed(v) { return (v > 0 ? "+" : "") + num(v); }
  function pct(v) { return Math.round(v * 100) + "%"; }
  function show(v, digits) { return typeof v === "number" ? num(v, digits || 4) : v === null || v === undefined ? "—" : v; }
  function el(tag, attrs, text) {
    var n = document.createElement(tag);
    for (var k in attrs || {}) n.setAttribute(k, attrs[k]);
    if (text !== undefined) n.textContent = text;
    return n;
  }
  function svg(tag, attrs, text) {
    var n = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (var k in attrs || {}) n.setAttribute(k, attrs[k]);
    if (text !== undefined) n.textContent = text;
    return n;
  }
  function clear(n) { while (n.firstChild) n.removeChild(n.firstChild); return n; }
  function canvas(box, height, label) {
    var width = Math.max(260, box.clientWidth);
    var s = svg("svg", { viewBox: "0 0 " + width + " " + height, height: height, role: "img", "aria-label": label });
    clear(box).appendChild(s);
    s.add = function (tag, attrs, text) { var n = svg(tag, attrs, text); s.appendChild(n); return n; };
    s.w = width;
    return s;
  }
  function ticks(low, high, count) {
    var span = high - low, step = Math.pow(10, Math.floor(Math.log10(span / count)));
    if (!(span > 0)) return [low];
    [1, 2, 5, 10].some(function (m) { if (span / (step * m) <= count) { step *= m; return true; } });
    var found = [];
    for (var k = Math.ceil(low / step - 1e-9); k <= high / step + 1e-9; k++) found.push(k * step);
    return found;
  }
  function scale(a, b, from, to) { return function (v) { return from + (v - a) / ((b - a) || 1) * (to - from); }; }
  function clip(text, size) { text = String(text); return text.length > size ? text.slice(0, size - 1) + "…" : text; }
  function wide(text) { var n = 0; for (var i = 0; i < text.length; i++) n += text.charCodeAt(i) > 255 ? 13 : 7.4; return n; }

  var tip = $("tip");
  function say(text, x, y) {
    tip.textContent = text; tip.style.opacity = 1;
    var w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = Math.max(8, Math.min(x + 14, innerWidth - w - 8)) + "px";
    tip.style.top = (y + h + 24 > innerHeight ? y - h - 12 : y + 16) + "px";
  }
  function hush() { tip.style.opacity = 0; }
  function hover(node, text) {
    node.addEventListener("pointermove", function (e) { say(typeof text === "function" ? text() : text, e.clientX, e.clientY); });
    node.addEventListener("pointerleave", hush);
  }
  function segment(box, names, chosen, pick) {
    clear(box).setAttribute("role", "group");
    names.forEach(function (name, i) {
      var b = el("button", { type: "button", "aria-pressed": i === chosen }, name);
      b.addEventListener("click", function () {
        Array.prototype.forEach.call(box.children, function (c) { c.setAttribute("aria-pressed", c === b); });
        pick(i);
      });
      box.appendChild(b);
    });
  }
  var drawings = [];
  function live(draw) { drawings.push(draw); draw(); }
  var waiting, lastWidth = innerWidth;
  addEventListener("resize", function () {
    if (innerWidth === lastWidth) return;
    lastWidth = innerWidth; clearTimeout(waiting);
    waiting = setTimeout(function () { drawings.forEach(function (d) { d(); }); }, 120);
  });

  /* 服务器端画好的条形，补上提示 */
  Array.prototype.forEach.call(document.querySelectorAll(".track"), function (t) {
    hover(t, t.getAttribute("data-tip"));
    t.addEventListener("focus", function () { var r = t.getBoundingClientRect(); say(t.getAttribute("data-tip"), r.left, r.bottom - 8); });
    t.addEventListener("blur", hush);
  });

  /* ---------- 可排序、可搜索的表 ---------- */
  function grid(box, columns, rows, options) {
    var state = { sort: options.sort, down: options.down !== false, limit: options.limit || 10, find: "", keep: null };
    var table = el("table"), head = el("thead"), line = el("tr"), body = el("tbody"), more = el("button", { type: "button", "class": "more" });
    var count = el("p", { "class": "hint", style: "margin:10px 0 0" });
    columns.forEach(function (c, i) {
      var th = el("th", c.sort === false ? {} : { "data-sort": i, tabindex: 0 }, c.name);
      if (c.number) th.className = "n";
      if (c.sort !== false) {
        var turn = function () { state.down = state.sort === i ? !state.down : !!c.number; state.sort = i; draw(); };
        th.addEventListener("click", turn);
        th.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); turn(); } });
      }
      line.appendChild(th);
    });
    head.appendChild(line); table.appendChild(head); table.appendChild(body);
    clear(box).appendChild(table);
    box.parentNode.insertBefore(more, box.nextSibling); box.parentNode.insertBefore(count, more);
    more.addEventListener("click", function () { state.limit += 30; draw(); });
    function draw() {
      var found = rows.filter(function (r) { return (!state.keep || state.keep(r)) && (!state.find || options.text(r).toLowerCase().indexOf(state.find) >= 0); });
      if (state.sort !== undefined && state.sort !== null) {
        var key = columns[state.sort].key || columns[state.sort].get;
        found = found.map(function (r, i) { return [key(r), i, r]; }).sort(function (a, b) {
          var x = a[0], y = b[0], d = x === y ? 0 : x === null || x === undefined ? 1 : y === null || y === undefined ? -1
            : typeof x === "number" && typeof y === "number" ? (x - y) * (state.down ? -1 : 1) : String(x).localeCompare(String(y), "zh") * (state.down ? -1 : 1);
          return d || a[1] - b[1];
        }).map(function (t) { return t[2]; });
      }
      Array.prototype.forEach.call(line.children, function (th, i) { th.setAttribute("aria-sort", state.sort === i ? (state.down ? "descending" : "ascending") : "none"); });
      clear(body);
      found.slice(0, state.limit).forEach(function (r) {
        var tr = el("tr");
        columns.forEach(function (c) {
          var td = el("td", c.number ? { "class": "n" } : c.plain ? { "class": "plain" } : {}), v = c.get(r);
          if (v && v.nodeType) td.appendChild(v); else td.textContent = c.show ? c.show(v, r) : show(v);
          tr.appendChild(td);
        });
        body.appendChild(tr);
      });
      count.textContent = found.length ? "显示 " + Math.min(state.limit, found.length) + " / " + found.length + " 条" : "没有符合条件的记录";
      more.hidden = found.length <= state.limit; more.textContent = "再显示 " + Math.min(30, found.length - state.limit) + " 条";
    }
    draw();
    return { set: function (change) { for (var k in change) state[k] = change[k]; state.limit = options.limit || 10; draw(); } };
  }

  /* ---------- 训练报告：模型对比 ---------- */
  function compare(box) {
    var M = D.models, regression = D.task === "regression", low = 0, high = Math.max.apply(null, M.map(function (m) { return m.high; }));
    if (!regression) high = Math.min(1, high * 1.05);
    live(function () {
      var name = Math.min(150, Math.max.apply(null, M.map(function (m) { return wide(m.label); })) + 16), step = 40, top = 30;
      var s = canvas(box, top + M.length * step + 46, "各模型" + D.what + "对比"), right = s.w - 64, x = scale(low, high * 1.04, name, right), bottom = top + M.length * step;
      ticks(low, high, s.w < 480 ? 4 : 7).forEach(function (t) {
        s.add("line", { "class": "grid", x1: x(t), x2: x(t), y1: top, y2: bottom });
        s.add("text", { x: x(t), y: bottom + 18, "text-anchor": "middle" }, trim(t));
      });
      s.add("line", { "class": "axis", x1: name, x2: right, y1: bottom, y2: bottom });
      s.add("text", { x: name, y: bottom + 40 }, D.what + (D.unit ? "（" + D.unit + "）" : "") + (regression ? "，越靠左越准" : "，越靠右越准"));
      var base = M.filter(function (m) { return m.baseline; })[0];
      s.add("line", { "class": "ideal", x1: x(base.loss), x2: x(base.loss), y1: top - 6, y2: bottom });
      s.add("text", { x: x(base.loss), y: top - 13, "text-anchor": x(base.loss) > s.w * .7 ? "end" : x(base.loss) < s.w * .35 ? "start" : "middle" }, "不用模型的水平");
      M.forEach(function (m, i) {
        var y = top + i * step + step / 2, kind = m.baseline ? " base" : "";
        s.add("text", { "class": m.recommended ? "strong" : "", x: 0, y: y + 4 }, m.label);
        s.add("line", { "class": "range" + kind, x1: x(m.low), x2: x(m.high), y1: y, y2: y });
        s.add("circle", { "class": "dot" + kind, cx: x(m.loss), cy: y, r: m.recommended ? 8 : 6 });
        s.add("text", { "class": "strong", x: right + 8, y: y + 4 }, num(m.loss, regression ? 3 : 2));
        hover(s.add("rect", { "class": "hit", x: 0, y: y - step / 2, width: s.w, height: step }),
          m.label + (m.recommended ? "（推荐）" : "") + "\n" + D.what + " " + num(m.loss, regression ? 3 : 2) + U + "\n换一批样品，大约在 " + num(m.low, regression ? 3 : 2) + " 至 " + num(m.high, regression ? 3 : 2) + " 之间");
      });
    });
  }

  /* ---------- 训练报告：实测与预测对照 ---------- */
  function scatter(box) {
    var P = D.points, names = D.models.filter(function (m) { return !m.baseline; }), model = 0, kind = -1, pinned = null;
    names.forEach(function (m, i) { if (m.recommended) model = i; });
    var all = []; P.forEach(function (p) { all.push(p.y); p.p.forEach(function (v) { all.push(v); }); });
    var low = Math.min.apply(null, all), high = Math.max.apply(null, all), pad = (high - low) * .04 || 1; low -= pad; high += pad;
    var line = $("scatter-say"), card = $("scatter-card"), select = $("scatter-kind"), dots = [], draw;
    D.kinds.forEach(function (k, i) { select.appendChild(el("option", { value: i }, (k.weak ? "容易失准：" : "") + k.label + "（" + k.rows + " 条）")); });
    function inside(i) { return kind < 0 || D.kinds[kind].member.indexOf(i) >= 0; }
    function text(p) {
      return D.block + " " + p.b + "\n实测 " + num(p.y, 4) + U + "，" + names[model].label + "预测 " + num(p.p[model], 4) + "\n误差 " + signed(p.p[model] - p.y) + "（" + (p.p[model] < p.y ? "预测偏低" : "预测偏高") + "）";
    }
    function detail(p) {
      clear(card); if (!p) { card.appendChild(el("span", { "class": "plain" }, "点一下图上的某个点，在这里看它的来源、预测值和输入。")); return; }
      card.appendChild(el("b", {}, D.block + " " + p.b));
      var list = el("dl"), put = function (a, b) { list.appendChild(el("dt", {}, a)); list.appendChild(el("dd", {}, b)); };
      put("来源行", p.r); if (p.s) put(D.source, p.s);
      put("实测值", num(p.y, 4) + U);
      names.forEach(function (m, i) { put(m.label + "预测", num(p.p[i], 4) + U + "，误差 " + signed(p.p[i] - p.y)); });
      D.inputs.forEach(function (n, i) { put(n, show(p.x[i])); });
      card.appendChild(list);
    }
    function words() {
      var m = names[model], k = kind < 0 ? null : D.kinds[kind], value = k ? k.errors[model] : m.loss, whole = m.loss;
      line.textContent = (k ? "“" + k.label + "”共 " + k.rows + " 条，" : "全部 " + D.total + " 条，") + m.label + "的平均误差是 " + num(value) + U
        + (k ? (value > whole * 1.02 ? "，比整体（" + num(whole) + "）大。" : value < whole * .98 ? "，比整体（" + num(whole) + "）小。" : "，和整体差不多。") : "。");
    }
    draw = function () {
      var size = Math.min(560, Math.max(260, box.clientWidth) - 64), left = 58, top = 10, s = canvas(box, size + 64, "实测值与预测值对照图，点越靠近斜线预测越准");
      var x = scale(low, high, left, left + size), y = scale(low, high, top + size, top), m = names[model], half = m.p90;
      var clipId = "area"; var defs = s.add("defs"), cp = svg("clipPath", { id: clipId }); cp.appendChild(svg("rect", { x: left, y: top, width: size, height: size })); defs.appendChild(cp);
      s.add("polygon", { "class": "band", "clip-path": "url(#" + clipId + ")", points: [[low, low + half], [high, high + half], [high, high - half], [low, low - half]].map(function (q) { return x(q[0]) + "," + y(q[1]); }).join(" ") });
      ticks(low, high, size < 340 ? 4 : 6).forEach(function (t) {
        s.add("line", { "class": "grid", x1: x(t), x2: x(t), y1: top, y2: top + size }); s.add("line", { "class": "grid", x1: left, x2: left + size, y1: y(t), y2: y(t) });
        s.add("text", { x: x(t), y: top + size + 18, "text-anchor": "middle" }, trim(t)); s.add("text", { x: left - 7, y: y(t) + 4, "text-anchor": "end" }, trim(t));
      });
      s.add("line", { "class": "axis", x1: left, x2: left + size, y1: top + size, y2: top + size });
      s.add("line", { "class": "ideal", x1: x(low), y1: y(low), x2: x(high), y2: y(high) });
      s.add("text", { x: left + size / 2, y: top + size + 42, "text-anchor": "middle" }, "实测值" + U);
      s.add("text", { x: 13, y: top + size / 2, "text-anchor": "middle", transform: "rotate(-90 13 " + (top + size / 2) + ")" }, "预测值" + U);
      if (D.threshold > low && D.threshold < high) {
        s.add("line", { "class": "limit", x1: x(D.threshold), x2: x(D.threshold), y1: top, y2: top + size });
        s.add("text", { x: x(D.threshold) + (x(D.threshold) > left + size * .7 ? -6 : 6), y: top + size - 8, "text-anchor": x(D.threshold) > left + size * .7 ? "end" : "start" }, D.word + "界线 " + trim(D.threshold));
      }
      s.add("text", { "class": "strong", x: left + 10, y: top + 20 }, "斜线上方：预测偏高"); s.add("text", { "class": "strong", x: left + size - 10, y: top + size - 28, "text-anchor": "end" }, "斜线下方：预测偏低");
      dots = [];
      P.map(function (p, i) { return i; }).sort(function (a, b) { return inside(a) - inside(b); }).forEach(function (i) {
        var p = P[i], c = s.add("circle", { "class": "dot" + (inside(i) ? "" : " dim") + (pinned === i ? " on" : ""), cx: x(p.y), cy: y(p.p[model]), r: 4.5 });
        dots.push({ i: i, x: x(p.y), y: y(p.p[model]), node: c });
      });
      function near(e) {
        var r = s.getBoundingClientRect(), k = s.w / r.width, px = (e.clientX - r.left) * k, py = (e.clientY - r.top) * k, best = null, gap = 26;
        dots.forEach(function (d) { if (!inside(d.i)) return; var g = Math.hypot(d.x - px, d.y - py); if (g < gap) { gap = g; best = d; } });
        return best;
      }
      var last = null;
      s.addEventListener("pointermove", function (e) {
        var d = near(e); if (last && last.i !== pinned) last.node.classList.remove("on");
        last = d; if (d) { d.node.classList.add("on"); say(text(P[d.i]), e.clientX, e.clientY); } else hush();
      });
      s.addEventListener("pointerleave", function () { if (last && last.i !== pinned) last.node.classList.remove("on"); hush(); });
      s.addEventListener("click", function (e) { var d = near(e); pinned = d ? d.i : null; detail(d ? P[d.i] : null); draw(); hush(); });
      words();
    };
    segment($("scatter-model"), names.map(function (m) { return m.label; }), model, function (i) { model = i; draw(); });
    select.addEventListener("change", function () { kind = +select.value; draw(); });
    Array.prototype.forEach.call(document.querySelectorAll(".track[data-kind]"), function (t) {
      var go = function () { kind = +t.getAttribute("data-kind"); select.value = kind; draw(); $("compare-points").scrollIntoView({ behavior: "smooth" }); };
      t.addEventListener("click", go); t.addEventListener("keydown", function (e) { if (e.key === "Enter") go(); });
    });
    detail(null); live(draw);
  }

  /* ---------- 训练报告：能接受多大误差 ---------- */
  function tolerance(box) {
    var M = D.models, input = $("tolerance-input"), line = $("tolerance-say"), base = M.filter(function (m) { return m.baseline; })[0];
    var main = M.filter(function (m) { return m.recommended; })[0], top = Math.max(base.errors[90], main.errors[95]), raw = Math.pow(10, Math.floor(Math.log10(top / 100)));
    var step = [1, 2, 5, 10].map(function (k) { return k * raw; }).filter(function (v) { return top / v <= 200; })[0];
    input.max = Math.ceil(top / step) * step; input.min = 0; input.step = step; input.value = Math.round(main.loss / step) * step;
    function share(m, limit) {
      var e = m.errors, n = e.length - 1; if (limit >= e[n]) return 1; if (limit < e[0]) return 0;
      for (var i = 0; i < n; i++) if (limit < e[i + 1]) return (i + (limit - e[i]) / ((e[i + 1] - e[i]) || 1)) / n;
      return 1;
    }
    live(function () {
      var limit = +input.value, name = Math.min(150, Math.max.apply(null, M.map(function (m) { return wide(m.label); })) + 16), row = 34;
      var s = canvas(box, M.length * row + 8, "允许误差内的比例"), x = scale(0, 1, name, s.w - 56);
      M.forEach(function (m, i) {
        var v = share(m, limit), y = i * row + 6;
        s.add("text", { "class": m.recommended ? "strong" : "", x: 0, y: y + 15 }, m.label);
        s.add("line", { "class": "grid", x1: name, x2: x(1), y1: y + 11, y2: y + 11 });
        var w = Math.max(2, x(v) - name), r = Math.min(4, w / 2);
        s.add("path", { d: "M" + name + " " + (y + 3) + "h" + (w - r) + "a" + r + " " + r + " 0 0 1 " + r + " " + r + "v" + (16 - 2 * r) + "a" + r + " " + r + " 0 0 1 " + (-r) + " " + r + "h" + (r - w) + "z", style: "fill:var(" + (m.baseline ? "--quiet" : "--series-1") + ")" });
        s.add("text", { "class": "strong", x: x(1) + 10, y: y + 15 }, pct(v));
      });
      clear(line);
      line.appendChild(document.createTextNode("允许误差在 ")); line.appendChild(el("b", {}, "±" + trim(limit) + U));
      line.appendChild(document.createTextNode(" 以内时，" + main.label + "有 ")); line.appendChild(el("b", {}, pct(share(main, limit))));
      line.appendChild(document.createTextNode(" 的预测达标，" + base.label + "是 " + pct(share(base, limit)) + "。"));
      input.setAttribute("aria-valuetext", trim(limit) + U);
    });
    input.addEventListener("input", drawings[drawings.length - 1]);
  }

  /* ---------- 训练报告：因素怎样影响预测 ---------- */
  function effects(box) {
    var E = D.effects, k = 0, c = 0, classes = E[0].classes ? Object.keys(E[0].classes) : null, draw;
    var values = function (e) { return classes ? e.classes[classes[c]] : e.y; };
    draw = function () {
      var e = E[k], v = values(e), every = classes ? [0, 1] : [].concat.apply([], E.map(function (q) { return q.y; }));
      var low = Math.min.apply(null, every), high = Math.max.apply(null, every), pad = classes ? 0 : (high - low) * .08 || 1; low -= pad; high += pad;
      var fmt = classes ? pct : function (t) { return trim(t); }, what = classes ? "判断为“" + classes[c] + "”的比例" : "平均预测值" + U;
      if (e.kind === "categorical") {
        var name = Math.min(170, Math.max.apply(null, e.x.map(function (t) { return wide(clip(t, 14)); })) + 14), row = 32, s = canvas(box, e.x.length * row + 52, e.feature + "对预测的影响"), x = scale(low, high, name, s.w - 60), bottom = e.x.length * row + 4;
        ticks(low, high, s.w < 480 ? 4 : 6).forEach(function (t) { s.add("line", { "class": "grid", x1: x(t), x2: x(t), y1: 0, y2: bottom }); s.add("text", { x: x(t), y: bottom + 18, "text-anchor": "middle" }, fmt(t)); });
        s.add("text", { x: name, y: bottom + 40 }, what);
        e.x.forEach(function (t, i) {
          var y = i * row + 18; s.add("text", { x: 0, y: y + 4 }, clip(t, 14)); s.add("circle", { "class": "dot", cx: x(v[i]), cy: y, r: 7 }); s.add("text", { "class": "strong", x: s.w - 50, y: y + 4 }, classes ? pct(v[i]) : num(v[i]));
          hover(s.add("rect", { "class": "hit", x: 0, y: y - row / 2, width: s.w, height: row }), e.feature + "为“" + t + "”时\n" + what + " " + (classes ? pct(v[i]) : num(v[i], 4)));
        });
        return;
      }
      var g = canvas(box, 330, e.feature + "对预测的影响"), left = 62, right = g.w - 14, top = 26, bot = 268, X = scale(e.x[0], e.x[e.x.length - 1], left, right), Y = scale(low, high, bot, top);
      ticks(low, high, 5).forEach(function (t) { g.add("line", { "class": "grid", x1: left, x2: right, y1: Y(t), y2: Y(t) }); g.add("text", { x: left - 7, y: Y(t) + 4, "text-anchor": "end" }, fmt(t)); });
      ticks(e.x[0], e.x[e.x.length - 1], g.w < 480 ? 4 : 7).forEach(function (t) { g.add("text", { x: X(t), y: bot + 26, "text-anchor": "middle" }, trim(t)); });
      g.add("line", { "class": "axis", x1: left, x2: right, y1: bot, y2: bot });
      e.marks.forEach(function (t) { if (t >= e.x[0] && t <= e.x[e.x.length - 1]) g.add("line", { "class": "rug", x1: X(t), x2: X(t), y1: bot - 9, y2: bot }); });
      g.add("text", { x: left, y: 14 }, what); g.add("text", { x: (left + right) / 2, y: bot + 50, "text-anchor": "middle" }, e.feature);
      g.add("path", { "class": "curve", d: e.x.map(function (t, i) { return (i ? "L" : "M") + X(t) + " " + Y(v[i]); }).join("") });
      var cross = g.add("line", { "class": "cross", y1: top, y2: bot, visibility: "hidden" }), dot = g.add("circle", { "class": "dot", r: 5, visibility: "hidden" });
      var hit = g.add("rect", { "class": "hit", x: left, y: top, width: right - left, height: bot - top });
      hit.addEventListener("pointermove", function (ev) {
        var r = g.getBoundingClientRect(), px = (ev.clientX - r.left) * g.w / r.width, best = 0;
        e.x.forEach(function (t, i) { if (Math.abs(X(t) - px) < Math.abs(X(e.x[best]) - px)) best = i; });
        cross.setAttribute("x1", X(e.x[best])); cross.setAttribute("x2", X(e.x[best])); dot.setAttribute("cx", X(e.x[best])); dot.setAttribute("cy", Y(v[best]));
        cross.setAttribute("visibility", "visible"); dot.setAttribute("visibility", "visible");
        say(e.feature + " = " + trim(e.x[best]) + "\n" + what + " " + (classes ? pct(v[best]) : num(v[best], 4)), ev.clientX, ev.clientY);
      });
      hit.addEventListener("pointerleave", function () { cross.setAttribute("visibility", "hidden"); dot.setAttribute("visibility", "hidden"); hush(); });
    };
    segment($("effect-pick"), E.map(function (e) { return e.feature; }), 0, function (i) { k = i; draw(); });
    if (classes) {
      var pick = $("effect-class"); classes.forEach(function (n, i) { pick.appendChild(el("option", { value: i }, n)); });
      pick.addEventListener("change", function () { c = +pick.value; draw(); });
    }
    live(draw);
  }

  /* ---------- 训练报告：混淆矩阵 ---------- */
  function matrix(box, table) {
    var names = D.models.filter(function (m) { return !m.baseline; }), model = 0, cell = null;
    names.forEach(function (m, i) { if (m.recommended) model = i; });
    function draw() {
      var m = names[model], L = m.labels, t = el("table", { "class": "matrix" }), head = el("tr"), body = el("tbody"), thead = el("thead");
      head.appendChild(el("th", {}, "真实 \\ 判断为")); L.forEach(function (l) { head.appendChild(el("th", { scope: "col" }, l)); }); thead.appendChild(head); t.appendChild(thead);
      m.matrix.forEach(function (row, i) {
        var tr = el("tr"), sum = row.reduce(function (a, b) { return a + b; }, 0); tr.appendChild(el("th", { scope: "row" }, L[i]));
        row.forEach(function (n, j) {
          var share = n / Math.max(sum, 1), td = el("td", { style: "background:rgb(var(--tint) / " + (share * .45).toFixed(2) + ")" }), b = el("button", { type: "button", "aria-label": "真实" + L[i] + "，判断为" + L[j] + "，" + n + " 条" });
          b.appendChild(document.createTextNode(n)); b.appendChild(el("div", { "class": "plain" }, pct(share)));
          if (cell && cell[0] === i && cell[1] === j) td.className = "on";
          b.addEventListener("click", function () { cell = cell && cell[0] === i && cell[1] === j ? null : [i, j]; draw(); });
          hover(b, "真实是“" + L[i] + "”的 " + sum + " 条里，\n有 " + n + " 条被判断为“" + L[j] + "”"); td.appendChild(b); tr.appendChild(td);
        });
        body.appendChild(tr);
      });
      t.appendChild(body); clear(box).appendChild(t);
      table.set({ keep: cell ? function (p) { return p.y === L[cell[0]] && p.p[model] === L[cell[1]]; } : function (p) { return p.y !== p.p[model]; } });
      $("records-title").textContent = cell ? "真实是“" + L[cell[0]] + "”、判断为“" + L[cell[1]] + "”的记录" : names[model].label + "认错的记录";
    }
    segment($("matrix-model"), names.map(function (m) { return m.label; }), model, function (i) { model = i; cell = null; draw(); });
    draw();
  }

  /* ---------- 训练报告：逐条记录 ---------- */
  function records(box) {
    var names = D.models.filter(function (m) { return !m.baseline; }), main = 0, regression = D.task === "regression";
    names.forEach(function (m, i) { if (m.recommended) main = i; });
    var columns = [{ name: D.block, get: function (p) { return p.b; } }, { name: "来源行", plain: true, get: function (p) { return p.r; } }, { name: regression ? "实测值" : "真实类别", number: regression, get: function (p) { return p.y; } }];
    names.forEach(function (m, i) { columns.push({ name: m.label + (regression ? "预测" : "判断"), number: regression, get: function (p) { return p.p[i]; } }); });
    if (regression) columns.push({ name: names[main].label + "误差", number: true, get: function (p) { return p.p[main] - p.y; }, key: function (p) { return Math.abs(p.p[main] - p.y); }, show: signed });
    D.inputs.slice(0, 4).forEach(function (n, i) { columns.push({ name: n, number: D.points.length > 0 && typeof D.points[0].x[i] === "number", get: function (p) { return p.x[i]; } }); });
    var table = grid(box, columns, D.points, { sort: regression ? 3 + names.length : null, limit: 10, text: function (p) { return [p.b, p.r, p.s || "", p.y].concat(p.x).join(" "); } });
    $("records-find").addEventListener("input", function () { table.set({ find: this.value.trim().toLowerCase() }); });
    return table;
  }

  /* ---------- 预测报告：每个样品的预测和范围 ---------- */
  function forecasts(box) {
    var R = D.rows, state = { sort: 0, only: 0, limit: 40 }, more = $("forecast-more"), draw;
    var every = []; R.forEach(function (r) { every.push(r.low, r.high, r.pred); if (typeof r.actual === "number") every.push(r.actual); });
    var low = Math.min.apply(null, every), high = Math.max.apply(null, every), pad = (high - low) * .03 || 1; low -= pad; high += pad;
    draw = function () {
      var rows = R.filter(function (r) { return state.only === 0 || (r.advice === "谨慎") === (state.only === 2); });
      if (state.sort) rows = rows.slice().sort(function (a, b) { return state.sort === 1 ? b.pred - a.pred : a.pred - b.pred; });
      var shown = rows.slice(0, state.limit), row = 28, top = 34;
      var name = Math.min(box.clientWidth * .34, Math.max.apply(null, [60].concat(shown.map(function (r) { return wide(clip(r.name, 18)); }))) + 14), s = canvas(box, top + shown.length * row + 30, "每个新样品的预测值和范围"), right = s.w - 62, x = scale(low, high, name, right), bottom = top + shown.length * row;
      if (D.known.values) {
        var a = Math.max(low, D.known.values[4]), b = Math.min(high, D.known.values[36]);
        if (b > a) { s.add("rect", { "class": "band", x: x(a), y: top - 6, width: x(b) - x(a), height: bottom - top + 6 }); s.add("text", { x: (x(a) + x(b)) / 2, y: 12, "text-anchor": "middle" }, "已有样品大多在这一段"); }
      }
      ticks(low, high, s.w < 480 ? 3 : 7).forEach(function (t) { s.add("line", { "class": "grid", x1: x(t), x2: x(t), y1: top - 6, y2: bottom }); s.add("text", { x: x(t), y: bottom + 20, "text-anchor": "middle" }, trim(t)); });
      shown.forEach(function (r, i) {
        var y = top + i * row + row / 2 - 3, kind = r.advice === "谨慎" ? " careful" : "";
        s.add("text", { x: 0, y: y + 4 }, clip(r.name, Math.max(6, Math.floor(name / 8.5))));
        s.add("line", { "class": "range" + kind, x1: x(r.low), x2: x(r.high), y1: y, y2: y }); s.add("circle", { "class": "dot" + kind, cx: x(r.pred), cy: y, r: 6 });
        if (typeof r.actual === "number") s.add("rect", { "class": "measured", x: x(r.actual) - 4, y: y - 4, width: 8, height: 8, transform: "rotate(45 " + x(r.actual) + " " + y + ")" });
        s.add("text", { "class": "strong", x: right + 8, y: y + 4 }, num(r.pred));
        var text = r.name + "\n预测 " + num(r.pred, 4) + U + "，范围 " + num(r.low) + " 至 " + num(r.high)
          + D.other_models.map(function (n, j) { return "\n" + n + "预测 " + num(r.others[j], 4); }).join("") + (typeof r.actual === "number" ? "\n实测 " + num(r.actual, 4) : "")
          + "\n最像的已有样品：" + r.like + "，实测 " + num(r.like_actual, 4) + r.reasons.map(function (q) { return "\n注意：" + q[1]; }).join("");
        hover(s.add("rect", { "class": "hit", x: 0, y: y - row / 2, width: s.w, height: row }), text);
      });
      more.hidden = rows.length <= state.limit; more.textContent = "再显示 " + Math.min(40, rows.length - state.limit) + " 个（共 " + rows.length + " 个）";
    };
    segment($("forecast-sort"), ["原来的顺序", "从高到低", "从低到高"], 0, function (i) { state.sort = i; state.limit = 40; draw(); });
    if ($("forecast-only")) segment($("forecast-only"), ["全部", "可参考", "谨慎"], 0, function (i) { state.only = i; state.limit = 40; draw(); });
    more.addEventListener("click", function () { state.limit += 40; draw(); });
    live(draw);
  }

  function forecastTable(box) {
    var regression = D.task === "regression", sample = { name: D.id_name, get: function (r) { return r.name; } };
    var badge = function (r) { return el("span", { "class": "tag" + (r.advice === "谨慎" ? " careful" : "") }, r.advice); };
    var columns = [sample, { name: "预测", number: regression, get: function (r) { return r.pred; } }];
    if (regression) columns.push({ name: "范围", number: true, get: function (r) { return r.high - r.low; }, show: function (v, r) { return num(r.low) + " 至 " + num(r.high); } });
    else columns.push({ name: "以往这样判断时的正确率", number: true, get: function (r) { return r.share; }, show: pct });
    if (D.checked) columns.push({ name: "实测", number: regression, get: function (r) { return r.actual === undefined ? null : r.actual; } });
    columns.push({ name: "使用建议", get: badge, key: function (r) { return r.advice; } });
    columns.push({ name: "要留意什么", plain: true, sort: false, get: function (r) { return r.reasons.map(function (q) { return q[1]; }).join("；"); } });
    D.other_models.forEach(function (n, j) { columns.push({ name: n, number: regression, get: function (r) { return r.others[j]; } }); });
    columns.push({ name: "最像的已有样品", plain: true, get: function (r) { return r.like + "（实测 " + show(r.like_actual) + "）"; } });
    var table = grid(box, columns, D.rows, { limit: 20, down: false, text: function (r) { return [r.name, r.pred, r.advice, r.like].concat(r.reasons.map(function (q) { return q[1]; })).join(" "); } });
    $("forecast-find").addEventListener("input", function () { table.set({ find: this.value.trim().toLowerCase() }); });
  }

  if (D.models && $("compare")) compare($("compare"));
  if ($("scatter")) scatter($("scatter"));
  if ($("tolerance")) tolerance($("tolerance"));
  if ($("effects")) effects($("effects"));
  if ($("records")) { var list = records($("records")); if ($("matrix")) matrix($("matrix"), list); }
  if ($("forecast")) forecasts($("forecast"));
  if ($("forecast-table")) forecastTable($("forecast-table"));
})();
