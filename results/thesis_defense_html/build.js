// 卒業研究発表のスライド（HTML 版）を生成する → index.html
// テイストは Figma の展望スライドと同じ（白背景・図が主・文字は少なく・3色）。DESIGN.md の色と規則に従う
// 本編 13 枚は短い版の論文（results/paper_asj7_short），補足は 9 ページ版（results/paper_asj7）に沿う
// 数値の出典は results/thesis_defense/slides.js の先頭のコメントと同じ
// 作り方: node results/thesis_defense_html/build.js
// 操作: →/Space 次，← 前，N 発表者ノート，F 全画面，P で全ページ表示（印刷・PDF 用）
const fs = require("fs");
const path = require("path");

const C = { primary: "#1F4E79", accent: "#2E75B6", alert: "#C55A11", body: "#2D2D2D", muted: "#777777", rule: "#CCCCCC", grey: "#BFBFBF", light: "#D9D9D9" };
const esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const br = s => esc(s).replace(/\n/g, "<br>");

// ---------------- 小さな部品 ----------------
const slides = [];
function slide(html, notes = "", opts = {}) { slides.push({ html, notes, opts }); }
const title = t => `<h1>${br(t)}</h1>`;
const cite = t => `<div class="cite">${br(t)}</div>`;
const em = (t, c = C.primary) => `<b style="color:${c}">${esc(t)}</b>`;

// SVG アイコン（viewBox 0 0 100 100，線で描く）
const svg = (inner, size = 100, vb = "0 0 100 100", extra = "") => `<svg width="${size}" height="${size}" viewBox="${vb}" ${extra} fill="none" stroke-linecap="round" stroke-linejoin="round">${inner}</svg>`;
const icon = {
  mic: (c = C.primary, s = 100) => svg(`<rect x="34" y="6" width="32" height="54" rx="16" stroke="${c}" stroke-width="6"/><path d="M20 46 C20 74 80 74 80 46" stroke="${c}" stroke-width="6"/><path d="M50 72 V90 M32 92 H68" stroke="${c}" stroke-width="6"/>`, s),
  throat: (c = C.primary, s = 100) => svg(`<path d="M30 4 C30 30 26 60 18 96 M70 4 C70 30 74 60 82 96" stroke="${C.grey}" stroke-width="5"/><rect x="38" y="44" width="24" height="18" rx="5" fill="${c}" stroke="${c}" stroke-width="3"/><path d="M28 53 H38 M62 53 H72" stroke="${c}" stroke-width="4"/><path d="M14 44 C8 50 8 58 14 64 M86 44 C92 50 92 58 86 64" stroke="${C.accent}" stroke-width="4"/>`, s),
  warn: (c = C.alert, s = 80) => svg(`<path d="M50 8 L94 88 H6 Z" stroke="${c}" stroke-width="6"/><path d="M50 36 V60" stroke="${c}" stroke-width="7"/><circle cx="50" cy="74" r="4" fill="${c}" stroke="${c}"/>`, s),
  question: (c = C.accent, s = 80) => svg(`<circle cx="50" cy="50" r="42" stroke="${c}" stroke-width="6"/><path d="M36 38 C36 20 64 20 64 38 C64 50 50 50 50 62" stroke="${c}" stroke-width="7"/><circle cx="50" cy="76" r="4" fill="${c}" stroke="${c}"/>`, s),
  check: (c = C.primary, s = 60) => svg(`<path d="M12 52 L40 80 L90 20" stroke="${c}" stroke-width="10"/>`, s),
  cross: (c = C.alert, s = 60) => svg(`<path d="M16 16 L84 84 M84 16 L16 84" stroke="${c}" stroke-width="10"/>`, s),
  list: (c = C.primary, s = 100) => svg(`<rect x="14" y="8" width="72" height="86" rx="6" stroke="${c}" stroke-width="5"/><path d="M28 32 L34 38 L44 26 M52 32 H74 M28 54 L34 60 L44 48 M52 54 H74 M28 76 L34 82 L44 70 M52 76 H74" stroke="${c}" stroke-width="5"/>`, s),
  merge: (c = C.primary, s = 100) => {
    const w = (y, a, col) => { let d = ""; for (let k = 0; k <= 30; k++) { const t = k / 30; d += (k ? " L" : "M") + (6 + t * 44).toFixed(1) + " " + (y + Math.sin(t * Math.PI * 3 + a) * 8).toFixed(1); } return `<path d="${d}" stroke="${col}" stroke-width="4"/>`; };
    return svg(`${w(26, 0, C.grey)}${w(74, 1.5, C.accent)}<path d="M52 26 C66 26 66 50 76 50 M52 74 C66 74 66 50 76 50 M76 50 H94" stroke="${c}" stroke-width="5"/>`, s);
  },
  envelope: (c = C.primary, s = 100, w = 100, h = 100) => {
    const env = t => 0.35 + 0.55 * Math.exp(-Math.pow((t - 0.18) / 0.08, 2)) + 0.4 * Math.exp(-Math.pow((t - 0.45) / 0.1, 2)) + 0.25 * Math.exp(-Math.pow((t - 0.75) / 0.08, 2)) - 0.25 * t;
    let comb = ""; for (let k = 1; k <= 18; k++) { const t = k / 19, hh = env(t) * 80; comb += `<path d="M${(t * 100).toFixed(1)} 96 V${(96 - hh).toFixed(1)}" stroke="${C.grey}" stroke-width="2.4"/>`; }
    let d = ""; for (let k = 0; k <= 50; k++) { const t = 0.02 + 0.96 * k / 50; d += (k ? " L" : "M") + (t * 100).toFixed(1) + " " + (96 - env(t) * 80 - 4).toFixed(1); }
    return `<svg width="${w}" height="${h}" viewBox="0 0 100 100" preserveAspectRatio="none" fill="none">${comb}<path d="${d}" stroke="${c}" stroke-width="3.5" vector-effect="non-scaling-stroke"/><path d="M0 96 H100" stroke="${C.muted}" stroke-width="1.5" vector-effect="non-scaling-stroke"/></svg>`;
  },
  wave: (c = C.grey, w = 260, h = 90, noisy = false) => {
    let seed = 7; const rnd = () => (seed = (seed * 9301 + 49297) % 233280) / 233280;
    let d = ""; for (let k = 0; k <= 80; k++) { const t = k / 80; const y = 50 + Math.sin(t * Math.PI * 5) * 30 * Math.sin(t * Math.PI) + (noisy ? (rnd() - 0.5) * 40 : 0); d += (k ? " L" : "M") + (t * 100).toFixed(1) + " " + y.toFixed(1); }
    return `<svg width="${w}" height="${h}" viewBox="0 0 100 100" preserveAspectRatio="none" fill="none"><path d="${d}" stroke="${c}" stroke-width="3" vector-effect="non-scaling-stroke"/></svg>`;
  },
  db: (c = C.primary, s = 90) => svg(`<ellipse cx="50" cy="16" rx="38" ry="11" stroke="${c}" stroke-width="5"/><path d="M12 16 V82 C12 97 88 97 88 82 V16 M12 49 C12 64 88 64 88 49" stroke="${c}" stroke-width="5"/>`, s),
  magnifier: (c = C.primary, s = 90) => svg(`<circle cx="40" cy="40" r="30" stroke="${c}" stroke-width="7"/><path d="M62 62 L92 92" stroke="${c}" stroke-width="9"/>`, s),
};
// 小さなスペクトログラム（入力の形を表す）
function miniSpec(seed = 1, w = 150, h = 56) {
  let s = seed, cells = ""; const rnd = () => (s = (s * 9301 + 49297) % 233280) / 233280;
  for (let r = 0; r < 4; r++) for (let c = 0; c < 9; c++) cells += `<rect x="${c * 11}" y="${r * 13}" width="10" height="12" fill="${C.primary}" opacity="${(0.15 + rnd() * 0.8).toFixed(2)}"/>`;
  return `<svg width="${w}" height="${h}" viewBox="0 0 99 52">${cells}</svg>`;
}
// 認識器の箱（Whisper と Zipformer の図）
function modelBox(name, sub, color) {
  return `<div class="model" style="border-color:${color}"><b style="color:${color}">${esc(name)}</b><span>${esc(sub)}</span></div>`;
}

// ---------------- グラフ ----------------
// 横棒（行ごとに複数系列）。rows: [{label, values:[], note?}]，series: [{name,color}]
function hbar({ rows, series, max, width = 1080, rowH = 66, labelW = 250, fmt = v => v.toFixed(3), legend = true, ticks = [] }) {
  const n = series.length, bh = Math.min(18, (rowH - 16) / n), plotW = width - labelW - 90;
  const H = rows.length * rowH + 40;
  let g = "";
  ticks.forEach(t => { const x = labelW + plotW * t / max; g += `<line x1="${x}" y1="0" x2="${x}" y2="${H - 40}" stroke="#EEEEEE" stroke-width="1.5"/><text x="${x}" y="${H - 12}" font-size="20" fill="${C.muted}" text-anchor="middle">${t}</text>`; });
  rows.forEach((r, i) => {
    const y0 = i * rowH + (rowH - n * bh - (n - 1) * 3) / 2;
    g += `<text x="${labelW - 16}" y="${i * rowH + rowH / 2 + 9}" font-size="26" fill="${r.color || C.body}" text-anchor="end" font-weight="${r.bold ? 700 : 400}">${esc(r.label)}</text>`;
    r.values.forEach((v, j) => {
      if (v == null) return;
      const y = y0 + j * (bh + 3), w = plotW * Math.min(v, max) / max;
      g += `<rect x="${labelW}" y="${y}" width="${w}" height="${bh}" fill="${series[j].color}"/>`;
      if (series[j].label !== false) g += `<text x="${labelW + w + 8}" y="${y + bh - 2}" font-size="19" fill="${C.body}">${fmt(v)}</text>`;
    });
  });
  g += `<line x1="${labelW}" y1="0" x2="${labelW}" y2="${H - 40}" stroke="${C.muted}" stroke-width="2"/>`;
  const leg = legend ? `<div class="legend">${series.map(s => `<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join("")}</div>` : "";
  return `${leg}<svg width="${width}" height="${H}" viewBox="0 0 ${width} ${H}" font-family="inherit">${g}</svg>`;
}
// 縦棒（0 を基準に上下）。cats: [], series: [{name,color,values}]
function vbar({ cats, series, min, max, width = 1080, height = 560, unit = "%", step = 2, fmt = v => (v > 0 ? "+" : "") + v.toFixed(1), axisLabel = "" }) {
  const left = 70, bottom = 50, top = 16, plotH = height - bottom - top, plotW = width - left - 10;
  const Y = v => top + plotH * (max - v) / (max - min);
  const cw = plotW / cats.length, n = series.length, bw = Math.min(56, (cw - 30) / n);
  let g = "";
  for (let v = Math.ceil(min / step) * step; v <= max; v += step) g += `<line x1="${left}" y1="${Y(v)}" x2="${width - 10}" y2="${Y(v)}" stroke="${v === 0 ? C.muted : "#EEEEEE"}" stroke-width="${v === 0 ? 2 : 1.5}"/><text x="${left - 10}" y="${Y(v) + 7}" font-size="19" fill="${C.muted}" text-anchor="end">${v}</text>`;
  cats.forEach((c, i) => {
    const x0 = left + i * cw + (cw - n * bw - (n - 1) * 4) / 2;
    series.forEach((s, j) => {
      const v = s.values[i]; if (v == null) return;
      const x = x0 + j * (bw + 4), y = Math.min(Y(v), Y(0)), h = Math.abs(Y(v) - Y(0));
      g += `<rect x="${x}" y="${y}" width="${bw}" height="${Math.max(h, 1)}" fill="${s.color}"/>`;
      g += `<text x="${x + bw / 2}" y="${v < 0 ? Y(v) + 22 : Y(v) - 8}" font-size="17" fill="${C.body}" text-anchor="middle">${fmt(v)}</text>`;
    });
    g += `<text x="${left + i * cw + cw / 2}" y="${height - 14}" font-size="24" fill="${C.body}" text-anchor="middle">${esc(c)}</text>`;
  });
  const leg = `<div class="legend">${series.map(s => `<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join("")}</div>`;
  const ax = axisLabel ? `<div class="axis">${esc(axisLabel)}</div>` : "";
  return `${leg}${ax}<svg width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">${g}</svg>`;
}
// 表
function table(head, rows, opts = {}) {
  const th = head.map((h, j) => `<th style="${opts.align && opts.align[j] ? `text-align:${opts.align[j]}` : ""}">${br(h)}</th>`).join("");
  const tr = rows.map(r => `<tr>${r.map((c, j) => {
    const o = typeof c === "object" && c !== null ? c : { t: c };
    const st = [opts.align && opts.align[j] ? `text-align:${opts.align[j]}` : "", o.color ? `color:${o.color}` : "", o.bold ? "font-weight:700" : ""].join(";");
    return `<td style="${st}">${br(o.t)}</td>`;
  }).join("")}</tr>`).join("");
  return `<table class="tbl" style="font-size:${opts.size || 28}px;${opts.width ? `width:${opts.width}px` : ""}"><thead><tr>${th}</tr></thead><tbody>${tr}</tbody></table>`;
}
const f3 = v => (typeof v === "number" ? v.toFixed(3) : v);

// ================= 本編 =================

// 1. 表紙
slide(`<div class="cover">
  <div class="cover-title">喉マイク音声の認識には，<br>どんな前処理が効くのか</div>
  <div class="cover-sub">事前学習済み生成モデルの適応と Whisper 用音声強調の役割</div>
  <div class="cover-name">春日 裕次</div>
  <div class="cover-aff">明治大学 総合数理学部 先端メディアサイエンス学科　卒業研究発表</div>
</div>`, "春日です。喉マイク音声の認識に，どんな前処理が効くのかを調べました。", { noNum: true });

// 2. 背景
slide(`${title("喉マイクは騒音に強いが，認識の誤りは気導マイクの2.5〜3.5倍になる")}
<div class="row" style="gap:70px;margin-top:40px">
  <div class="col" style="width:600px;gap:50px">
    <div class="iconrow">${icon.throat()}<div><b class="big">喉マイク</b><p>首の振動を拾う</p><p>${em("騒音に強い")}，${em("高域が弱い", C.alert)}</p></div></div>
    <div class="iconrow">${icon.mic(C.muted)}<div><b class="big" style="color:${C.muted}">気導マイク</b><p>空気を伝わる音を拾う</p><p>高域まで拾うが，騒音も拾う</p></div></div>
  </div>
  <div>${hbar({ rows: [{ label: "Whisper-small", values: [0.447, 0.126] }, { label: "Whisper-turbo", values: [0.257, 0.103] }, { label: "Qwen3-ASR", values: [0.243, 0.072] }],
    series: [{ name: "喉マイク", color: C.alert }, { name: "気導マイク（同じ発話）", color: C.grey }], max: 0.5, width: 1080, rowH: 120, labelW: 240, ticks: [0, 0.1, 0.2, 0.3, 0.4, 0.5] })}
    <div class="note">文字誤り率（CER）。低いほど良い</div></div>
</div>
${cite("TAPS test（韓国語，10話者・1,000発話）[1]。TAPS の喉マイクは 8 kHz で収録")}`,
`喉マイクは，首に当てて皮膚の振動を拾うマイクです。口から空気を伝わる音を拾う普通のマイク，気導マイクと比べて，周りの騒音を拾いにくいという特性があります。
ただ，振動が首の組織を伝わる間に高い周波数が弱まるので，こもった音になります。韓国語の喉マイクと気導マイクを同時に収録した TAPS というデータで，Whisper にそのまま入れると，誤り率は 0.447 で，同じ発話の気導マイクの 3 倍以上になります。ほかの認識器でも 2.5 倍から 3.5 倍です。`);

// 3. 先行研究
slide(`${title("前処理は認識を悪化させることがあり，どの認識器で効くかは未解明")}
<div class="row" style="gap:0;margin-top:40px">
  <div class="col half">
    <div class="label">分かっていること</div>
    <div class="iconrow">${icon.warn(C.alert, 70)}<p>音声強調は品質を上げても，<b>認識を悪化させうる</b> [2]</p></div>
    <div class="iconrow">${icon.warn(C.alert, 70)}<p>喉マイクでも，汎用の帯域拡張や声質変換は悪化 [3]</p></div>
    <div class="iconrow">${icon.check(C.primary, 70)}<p>生成型の復元モデルの適応で誤りが減った<br><span class="muted">ただし音素認識器 1 種だけ [4]</span></p></div>
  </div>
  <div class="vrule"></div>
  <div class="col half">
    <div class="label">分かっていないこと</div>
    <div class="iconrow">${icon.question(C.accent, 70)}<p>入力の形や学習の仕方が違う<br>認識器でも効くか</p></div>
    <div class="iconrow">${icon.question(C.accent, 70)}<p>認識の損失で学習した強調と<br>組み合わせると，何が加わるか</p></div>
  </div>
</div>
${cite("[2] Ochiai et al., IEEE/ACM TASLP 2024　[3] 山中 他, 音講論 2026 秋　[4] Hauret et al., WASPAA 2025")}`,
`認識の前に音声を変換する処理を，ここでは前処理と呼びます。代表は音声強調ですが，信号の品質を上げても，処理の歪みのせいで認識を悪化させることが知られています。喉マイクでも，汎用の帯域拡張や声質変換は誤りを増やしたと報告されています。
一方，Hauret らは，事前学習済みの生成型の音声復元モデルを喉マイクで追加学習し，誤りが減ったと報告しました。ただし評価は 1 種類の音素認識器だけです。認識器の作りが違っても効くのか，認識の損失で学習した強調と組み合わせると何が加わるのかは，分かっていません。`);

// 4. 目的
slide(`${title("本研究では，3つの問いを調べる")}
<div class="cols3" style="margin-top:60px">
  <div class="c3">${icon.list(C.primary, 120)}<div class="qn">問い1</div><div class="qt">喉マイク音声に，<br>前処理はいつ効くか</div></div>
  <div class="c3">${icon.merge(C.primary, 120)}<div class="qn">問い2</div><div class="qt">認識の損失で学習した<br>強調を混ぜると，<br>何が加わるか</div></div>
  <div class="c3"><div style="height:120px;display:flex;align-items:flex-end">${icon.envelope(C.primary, 0, 170, 110)}</div><div class="qn">問い3</div><div class="qt">その改善は，<br>スペクトルのどの成分<br>から来るか</div></div>
</div>
${cite("評価: 9種の認識器（TAPS，韓国語）と7種の認識器（VibraVox，仏語）")}`,
`そこで，3 つのことを調べました。1 つ目は，喉マイク音声に対して前処理が認識を助ける条件です。2 つ目は，認識の損失で学習した音声強調を生成モデルの出力に混ぜたときに，何が加わるかです。3 つ目は，その改善がスペクトルの大まかな形と細かい凹凸のどちらから来るかです。評価には，作りの違う 9 種類の認識器を使い，仏語の別のデータでも繰り返しました。`);

// 5. 方法
{
  const chips = ["small", "base", "medium", "turbo", "FT", "Qwen3"].map(t => `<span class="chip" style="color:${C.primary};border-color:${C.primary}">${t}</span>`).join("") +
    ["XLSR", "MMS", "Zipformer"].map(t => `<span class="chip" style="color:${C.accent};border-color:${C.accent}">${t}</span>`).join("");
  slide(`${title("喉マイク音声を2つの前処理に通し，振幅を混ぜてから認識する")}
<div class="flow">
  <div class="fnode" style="left:0;top:250px;width:200px;text-align:center">${icon.throat(C.primary, 110)}<div class="flab">喉マイク音声</div></div>
  <div class="fbox" style="left:330px;top:90px;width:560px;border-color:${C.primary}"><b style="color:${C.primary}">生成モデル</b><span>4.3億パラメータ（NVIDIA 公開）[5]<br>喉マイクと気導マイクの対で適応<br>4回生成して振幅を平均＝生成×4</span></div>
  <div class="fbox" style="left:330px;top:460px;width:560px;border-color:${C.accent}"><b style="color:${C.accent}">Whisper 用の強調</b><span>CE-SE：TAPS 公開の強調器 [6] を<br>Whisper-small の損失で追加学習</span></div>
  <div class="fbox" style="left:1010px;top:270px;width:300px;border-color:${C.primary}"><b style="color:${C.primary}">振幅の融合</b><span>半々で平均<br>位相は生成側</span></div>
  <div class="fnode" style="left:1400px;top:220px;width:350px"><div class="flab" style="margin-bottom:14px">9種の認識器</div><div class="chips">${chips}</div></div>
  <svg class="farrows" width="1750" height="720" viewBox="0 0 1750 720">
    <defs><marker id="ah" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="${C.muted}"/></marker></defs>
    <path d="M200 330 C260 330 260 180 325 180" stroke="${C.muted}" stroke-width="4" fill="none" marker-end="url(#ah)"/>
    <path d="M200 350 C260 350 260 530 325 530" stroke="${C.muted}" stroke-width="4" fill="none" marker-end="url(#ah)"/>
    <path d="M895 180 C960 180 950 330 1005 330" stroke="${C.muted}" stroke-width="4" fill="none" marker-end="url(#ah)"/>
    <path d="M895 530 C960 530 950 370 1005 370" stroke="${C.muted}" stroke-width="4" fill="none" marker-end="url(#ah)"/>
    <path d="M1315 350 L1395 350" stroke="${C.muted}" stroke-width="4" fill="none" marker-end="url(#ah)"/>
  </svg>
</div>
${cite("[5] Ku et al., ICASSP 2025　[6] Kim & Seo, Interspeech 2021。融合: Y = {(1−w)|G| + w|C|} exp(j∠G)，w = 0.5")}`,
`方法です。喉マイク音声を 2 つの前処理に通します。
上は NVIDIA が公開している生成型の音声復元モデルで，パラメータは 4.3 億です。喉マイクと気導マイクを同時に収録した対データで追加学習し，これを適応と呼びます。生成結果は乱数で変わるので，4 回生成して振幅を平均します。これを生成×4 と呼びます。
下は TAPS で公開されている音声強調器を，Whisper-small の交差エントロピー損失で追加学習したもので，CE-SE と呼びます。
最後に 2 つの出力の振幅を半分ずつ平均し，位相は生成モデルのものを使います。これを融合と呼びます。`);
}

// 6. 評価
slide(`${title("評価は作りの違う9種の認識器で行い，話者単位で検定する")}
<div class="row" style="gap:80px;margin-top:50px">
  <div class="col" style="width:900px;gap:40px">
    <div><div class="label">Whisper 系（Whisper と同じ対数メルを入力）</div>
      <div class="chips big">${["Whisper-small*", "base", "medium", "large-v3-turbo", "FT Whisper", "Qwen3-ASR"].map(t => `<span class="chip" style="color:${C.primary};border-color:${C.primary}">${t}</span>`).join("")}</div></div>
    <div><div class="label" style="color:${C.accent}">系統の異なる認識器</div>
      <div class="chips big">${[["XLSR", "波形・CTC"], ["MMS-1B", "波形・CTC"], ["Zipformer", "fbank・transducer"]].map(([t, s]) => `<span class="chip" style="color:${C.accent};border-color:${C.accent}">${t}<small>${s}</small></span>`).join("")}</div></div>
    <p class="muted">FT Whisper = 喉マイク音声で追加学習した Whisper-small</p>
  </div>
  <div class="col" style="gap:34px;width:760px">
    <div class="iconrow">${icon.check(C.primary, 50)}<p>損失と設定の選択は<br><b>Whisper-small* だけ</b></p></div>
    <div class="iconrow">${icon.check(C.primary, 50)}<p>CER：句読点を除き，<br>発話ごとに 1.0 で打ち切って平均</p></div>
    <div class="iconrow">${icon.check(C.primary, 50)}<p>話者ごとの平均 CER で Wilcoxon，<br>Holm 補正（最小の p は 0.018）</p></div>
  </div>
</div>
${cite("TAPS test の 10 話者は学習と重ならない")}`,
`評価には 9 種類の認識器を使いました。上の 6 種は Whisper と同じ対数メルを入力にするもので，Whisper 系と呼びます。喉マイクで追加学習した FT Whisper も入れています。下の 3 種は，波形や fbank を入力にする，作りの違う認識器です。
損失の計算と設定の選択には Whisper-small だけを使い，残りの 8 種は評価だけに使っています。誤り率は句読点を除いた文字誤り率で，検定は話者ごとの平均で行いました。`);

// 7. 結果1
slide(`${title("適応した生成モデルは，9種すべての認識器で誤りを減らした")}
<div class="row" style="gap:40px;margin-top:10px">
  <div>${hbar({ rows: [
      { label: "Whisper-small*", values: [0.447, 0.230, 0.169] }, { label: "Whisper-base", values: [0.655, 0.273, 0.205] }, { label: "Whisper-medium", values: [0.337, 0.196, 0.150] },
      { label: "Whisper-turbo", values: [0.257, 0.170, 0.131] }, { label: "FT Whisper", values: [0.138, 0.146, 0.100], bold: true }, { label: "Qwen3-ASR", values: [0.243, 0.136, 0.097] },
      { label: "XLSR", values: [0.584, 0.222, 0.161], color: C.accent }, { label: "MMS-1B", values: [0.497, 0.350, 0.284], color: C.accent }, { label: "Zipformer", values: [0.997, 0.542, 0.433], color: C.accent }],
    series: [{ name: "処理なし", color: C.light }, { name: "従来の強調（TAPS SE）", color: C.grey }, { name: "生成×4", color: C.primary }], max: 1.0, width: 1180, rowH: 78, labelW: 270, ticks: [0, 0.2, 0.4, 0.6, 0.8, 1.0] })}</div>
  <div class="col" style="width:520px;gap:36px;padding-top:80px">
    <div class="callout"><b>9種すべて</b>で，生成×4 は<br>従来の強調より低い</div>
    <div class="callout" style="border-color:${C.alert}">FT Whisper では従来の強調が<br><b style="color:${C.alert}">悪化</b>（0.138 → 0.146）</div>
    <div class="callout">生成×4 なら FT Whisper も<br><b>0.100</b> に下がる</div>
  </div>
</div>
${cite("TAPS test の CER。青字の 3 種が系統の異なる認識器。*: 損失・選択に使用")}`,
`1 つ目の問いの結果です。薄い灰色が処理なし，灰色が TAPS が公開している従来の音声強調，紺が生成×4 です。
生成×4 は，作りの違う認識器も含めた 9 種すべてで，従来の強調より誤りを減らしました。
特に見てほしいのは，喉マイクで追加学習した FT Whisper の行です。従来の強調を通すと，0.138 から 0.146 に悪化しました。先行研究の，強調が認識を悪化させうるという報告と同じ向きです。一方，生成×4 では 0.100 まで下がりました。`);

// 8. 結果1 対照
slide(`${title("事前学習か，対象の喉マイクでの適応が欠けると，処理なしより悪化した")}
<div class="row" style="gap:50px;margin-top:40px">
  <div>${hbar({ rows: [{ label: "事前学習＋TAPSで適応", values: [0.180], bold: true }, { label: "処理なし", values: [0.447] }, { label: "乱数初期値から学習", values: [0.551], color: C.alert }, { label: "VibraVoxで適応したまま", values: [0.628], color: C.alert }],
    series: [{ name: "CER", color: C.primary }], max: 0.7, width: 1150, rowH: 130, labelW: 330, legend: false, ticks: [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7] })}
    <div class="note">CER（Whisper-small，1回の生成）</div></div>
  <div class="col" style="width:520px;gap:36px;padding-top:30px">
    <div class="iconrow">${icon.cross(C.alert, 46)}<p>事前学習なし：同じ構造・同じ2万回の更新でも悪化</p></div>
    <div class="iconrow">${icon.cross(C.alert, 46)}<p>別の喉マイク（仏語）で適応したモデルは，そのままでは悪化</p></div>
    <p class="muted">事前学習ありで適応しない条件は未評価</p>
  </div>
</div>
${cite("比較をそろえるため，生成×4 ではなく 1 回の生成の値")}`,
`では，何があれば効くのか。対照を 2 つ置きました。
同じ構造のモデルを，事前学習なしで，同じ回数だけ学習すると，誤り率は 0.551 で，処理なしより悪くなりました。また，仏語の別の喉マイクで適応したモデルを，そのまま TAPS に使うと 0.628 でした。
事前学習済みのモデルを，対象の喉マイクで適応したときだけ，大きく下がりました。ただし，事前学習ありで適応しない条件は評価していないので，両方が必要とまでは言えません。`);

// 9. 結果2
slide(`${title("Whisper 用の強調を混ぜると，Whisper 系の誤りがさらに減った")}
<div class="row" style="gap:40px;margin-top:10px">
  <div>${vbar({ cats: ["small*", "medium", "turbo", "FT", "Qwen3"], series: [
      { name: "+従来の強調", color: C.light, values: [1.84, -0.46, -0.90, -0.72, 2.43] },
      { name: "+再構成だけ（λ=0）", color: C.grey, values: [2.28, 0.11, -1.48, -1.74, 3.11] },
      { name: "+SSL-MSE", color: C.accent, values: [-0.61, -2.54, -2.62, -5.53, -0.42] },
      { name: "+CE-SE（融合）", color: C.primary, values: [-3.13, -4.60, -4.87, -8.00, -3.25] }],
    min: -10, max: 4, width: 1180, height: 640, axisLabel: "生成×4 からの CER の変化 [%]（下ほど良い）" })}</div>
  <div class="col" style="width:520px;gap:30px;padding-top:90px">
    <div class="callout">CE-SE との融合で，Whisper 系<br>6 種が<b>さらに 1.8〜8.0% 減</b></div>
    <div class="callout">small・medium・turbo・FT は<br><b>3回の学習すべて</b>で有意</div>
    <div class="callout" style="border-color:${C.grey}">CE 損失なしの強調では<br>改善と悪化が混在</div>
    <p class="muted">SSL-MSE でも turbo・FT は有意<br>→ CE 損失は必須ではない</p>
  </div>
</div>
${cite("TAPS test，元の学習。どれも生成×4 と同じ方法で振幅を融合。base と Qwen3 の融合は有意でない")}`,
`2 つ目の問いです。生成×4 に，どの強調を混ぜると誤りが減るかを比べました。縦軸は生成×4 からの変化で，下に行くほど良くなります。
一番右の紺の棒が CE-SE との融合で，Whisper 系では 1.8 から 8.0% 減りました。small，medium，turbo，FT Whisper では，学習を 3 回やり直しても毎回有意でした。
一方，灰色の，認識の損失を使わずに学習した強調を混ぜても，改善と悪化が混在しました。つまり，単に 2 つの出力を平均した効果ではありません。
ただし，SSL-MSE でも turbo と FT Whisper では有意に下がったので，CE 損失が必須とまでは言えません。`);

// 10. 結果3
slide(`${title("上乗せの多くは，フレームごとに変わるスペクトルの大まかな形から来る")}
<div class="row" style="gap:40px;margin-top:10px">
  <div>${vbar({ cats: ["small*", "medium", "turbo", "FT"], series: [
      { name: "発話ごとの固定の補正（EQ）", color: C.light, values: [0.94, 0.24, 0.23, 0.07] },
      { name: "細部だけ", color: C.grey, values: [0.14, 0.41, 0.28, -1.09] },
      { name: "包絡だけ", color: C.accent, values: [-1.59, -2.98, -4.33, -3.88] },
      { name: "融合（全部）", color: C.primary, values: [-3.13, -4.60, -4.87, -8.00] }],
    min: -10, max: 2, width: 1120, height: 640, axisLabel: "生成×4 からの CER の変化 [%]（下ほど良い）" })}</div>
  <div class="col" style="width:580px;gap:26px;padding-top:70px">
    <div style="display:flex;gap:20px;align-items:center">${icon.envelope(C.primary, 0, 220, 120)}<p class="small">融合で変わった分を<br><b style="color:${C.accent}">包絡</b>と<b style="color:${C.muted}">細部</b>に分けて<br>1つずつ足す</p></div>
    <div class="callout">固定の補正と細部では<br><b>戻らない</b></div>
    <div class="callout">包絡だけで上乗せの<br><b>約5〜9割</b>（medium・turbo・FT）</div>
    <p class="muted">直接比較：包絡は EQ より 4 種で有意に良い。<br>細部より有意に良いのは medium・turbo</p>
  </div>
</div>
${cite("包絡: 融合と生成×4 の対数振幅の差を，ケプストラムの低次（0〜29点）に限ったもの。細部: 残り。元の学習の TAPS test")}`,
`3 つ目の問いです。融合で生成×4 から変わった分，つまり対数振幅の差を，その一部だけ生成×4 に足しました。
薄い灰色は，差を発話の中で時間平均したもので，発話ごとの固定のイコライザに当たります。灰色は，スペクトルの細かい凹凸だけ。青は，フレームごとの大まかな形，つまり包絡だけです。
固定のイコライザと細部だけでは，ほとんど戻りませんでした。包絡だけを足すと，medium，turbo，FT Whisper で，融合の上乗せの 5 割から 9 割が戻りました。
包絡を他と直接比べても，固定のイコライザよりは 4 種で有意に良く，細部より良いのは medium と turbo でした。上乗せの多くは，時間とともに動く包絡の変化から来ていると考えています。`);

// 11. Zipformer
slide(`${title("同じ包絡の成分は，系統の異なる Zipformer では誤りを増やした")}
<div class="row" style="gap:60px;margin-top:40px">
  <div class="col" style="width:640px;gap:20px">
    <div class="label" style="text-align:center">同じ包絡の変化を足すと</div>
    <div class="row" style="gap:60px;justify-content:center">
      <div class="mcol">${miniSpec(3)}<span class="tiny">対数メル</span><div class="arrowdown"></div>${modelBox("Whisper", "encoder-decoder", C.primary)}<div class="res" style="color:${C.primary}">↓ 誤り減</div></div>
      <div class="mcol">${miniSpec(11)}<span class="tiny">fbank</span><div class="arrowdown"></div>${modelBox("Zipformer", "transducer", C.alert)}<div class="res" style="color:${C.alert}">↑ 誤り増</div></div>
    </div>
  </div>
  <div>${vbar({ cats: ["EQ", "細部だけ", "包絡だけ", "融合"], series: [{ name: "Zipformer", color: C.alert, values: [-3.56, 2.56, 17.73, 11.65] }], min: -6, max: 20, step: 5, width: 960, height: 560, axisLabel: "生成×4 からの CER の変化 [%]" })}</div>
</div>
<p class="foot">学習し直した 2 回では，融合の悪化は +1.2%・+1.6% で有意でない → この主張は Zipformer・元の学習に限る</p>
${cite("Zipformer は韓国語の自発音声 KsponSpeech で学習された公開モデル")}`,
`ただし，同じ包絡の成分は，作りの違う Zipformer では逆に働きました。包絡だけを足すと 17.7%，融合では 11.7% 誤りが増えています。固定のイコライザなら少し良くなりました。
Whisper に合わせた包絡の変化が，別の作りの認識器には合わない，ということだと考えています。ただし，学習をやり直した 2 回では，Zipformer の悪化は 1〜2% で有意ではなかったので，この主張は元の学習の Zipformer に限っています。`);

// 12. VibraVox
slide(`${title("仏語の VibraVox でも，適応し直せば7種すべてで70〜82%減った")}
<div class="row" style="gap:40px;margin-top:10px">
  <div>${hbar({ rows: [
      { label: "Whisper-small", values: [0.422, 0.559, 0.087] }, { label: "Whisper-base", values: [0.536, 0.594, 0.123] }, { label: "Whisper-medium", values: [0.366, 0.542, 0.067] },
      { label: "Whisper-turbo", values: [0.269, 0.497, 0.053] }, { label: "Qwen3-ASR", values: [0.242, 0.454, 0.046] }, { label: "XLSR（仏語）", values: [0.275, null, 0.063], color: C.accent }, { label: "MMS-1B（仏語）", values: [0.258, null, 0.076], color: C.accent }],
    series: [{ name: "処理なし", color: C.light }, { name: "TAPSで適応したまま", color: C.alert }, { name: "VibraVoxで適応し直した生成×4", color: C.primary }], max: 0.7, width: 1180, rowH: 86, labelW: 240, ticks: [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7] })}</div>
  <div class="col" style="width:520px;gap:36px;padding-top:90px">
    <div class="callout" style="border-color:${C.alert}">他のデータで適応したままでは<br><b style="color:${C.alert}">悪化</b></div>
    <div class="callout">適応し直すと<br><b>70〜82% 減</b></div>
    <div class="callout">融合でさらに 3〜15% 減<br>（base 以外で有意）。<br>XLSR・MMS も改善</div>
  </div>
</div>
${cite("VibraVox speech_clean test（21話者・3,064発話）[7]。λ，w，N は TAPS の値に固定。XLSR・MMS の「適応したまま」は未評価")}`,
`最後に，仏語の別の喉マイクのデータ，VibraVox で同じ手順を繰り返しました。
TAPS で適応した生成モデルをそのまま使うと，どの認識器でも処理なしより悪化しました。一方，VibraVox の対データで適応し直すと，生成×4 で誤りが 70〜82% 減り，融合でさらに減りました。TAPS と違い，ここでは作りの違う XLSR と MMS も融合で改善しています。
つまり，作り方は別のデータでも再現しますが，モデルは喉マイクごとに適応し直す必要があります。`);

// 13. まとめ
slide(`${title("まとめ：適応した生成モデルが土台で，Whisper 用の強調が上乗せする")}
<div class="cols3" style="margin-top:40px">
  <div class="c3 left"><div class="qn">問い1　いつ効くか</div><div class="ans">事前学習済み生成モデルを<br>対象の喉マイクで適応すると，<br><b>9種すべて</b>で誤りが減る</div></div>
  <div class="c3 left"><div class="qn">問い2　何が加わるか</div><div class="ans">Whisper 用の強調を<br>混ぜると，Whisper 系で<br><b>さらに 1.8〜8.0% 減る</b></div></div>
  <div class="c3 left"><div class="qn">問い3　どこから来るか</div><div class="ans">多くは<br><b>フレームごとの包絡</b>から。<br><span style="color:${C.alert}">Zipformer には逆に働く</span></div></div>
</div>
<div class="limits"><b>限界</b>　喉マイクごとに対データでの適応が必要／騒音下は未評価／生成に約 4.1 秒（約 9 秒の発話 1 つ）／TAPS 上の分析は探索的</div>
${cite("春日 裕次（明治大学 総合数理学部）")}`,
`まとめです。1 つ目，事前学習済みの生成モデルを対象の喉マイクで適応すると，作りの違う 9 種すべての認識器で誤りが減りました。2 つ目，Whisper の損失で学習した強調を混ぜると，Whisper 系でさらに 1.8〜8.0% 減りました。3 つ目，その上乗せの多くはフレームごとの包絡の変化から来ており，作りの違う Zipformer には逆に働きました。
限界として，喉マイクごとに対データでの適応が必要なこと，騒音下では評価していないこと，生成に時間がかかることがあります。以上です。`);

// ================= 補足 =================
slide(`<div class="cover"><div class="cover-title">補足資料</div><div class="cover-sub" style="color:${C.muted}">参考文献／データと設定／主結果の詳細／上乗せの分析／9ページ版の補足分析／VibraVox／位置づけ</div></div>`, "ここから下は質疑用。番号で呼び出す。");

slide(`${title("参考文献")}<ol class="refs">
<li>Y. Kim, Y. Song, Y. Chung, “Throat and Acoustic Paired Speech Dataset for Deep Learning-Based Speech Enhancement,” Scientific Data, 13, 911, 2026.</li>
<li>T. Ochiai et al., “Rethinking Processing Distortions: Disentangling the Impact of Speech Enhancement Errors on Speech Recognition Performance,” IEEE/ACM TASLP, 32, 2024.</li>
<li>山中 涼雅 他, “Zero-shot音声変換を用いた咽喉マイク音声の気導音復元に関する初期検討,” 日本音響学会 2026年秋季研究発表会講演論文集, 2026.</li>
<li>J. Hauret, T. Joubaud, É. Bavu, “Real-Time Speech Enhancement in Noise for Throat Microphone Using Neural Audio Codec,” Proc. WASPAA, 2025.</li>
<li>P.-J. Ku et al., “Generative Speech Foundation Model Pretraining for High-Quality Speech Extraction and Restoration,” Proc. ICASSP, 2025.</li>
<li>E. Kim, H. Seo, “SE-Conformer: Time-Domain Speech Enhancement Using Conformer,” Proc. Interspeech, 2021.</li>
<li>J. Hauret et al., “Vibravox: A Dataset of French Speech Captured with Body-Conduction Audio Sensors,” Speech Communication, 172, 2025.</li>
<li>A. Radford et al., “Robust Speech Recognition via Large-Scale Weak Supervision,” Proc. ICML, 2023.</li>
<li>Y. Dissen et al., “Enhanced ASR Robustness to Packet Loss with a Front-End Adaptation Network,” Proc. Interspeech, 2024.</li>
<li>H. Shi et al., “Diffusion-Based Speech Enhancement with Joint Generative and Predictive Decoders,” Proc. ICASSP, 2024.</li>
<li>H. Sato et al., “Generic Speech Enhancement with Self-Supervised Representation Space Loss,” Frontiers in Signal Processing, 2025.</li>
<li>S. Chen et al., “WavLM,” IEEE JSTSP, 2022.　[13] Y. Lipman et al., “Flow Matching for Generative Modeling,” Proc. ICLR, 2023.</li>
<li value="14">V. Pratap et al., “Scaling Speech Technology to 1,000+ Languages,” JMLR, 2024.　[15] Z. Yao et al., “Zipformer,” Proc. ICLR, 2024.</li>
<li value="16">X. Shi et al., “Qwen3-ASR Technical Report,” 2026.　[17] A. Conneau et al., “Unsupervised Cross-Lingual Representation Learning for Speech Recognition,” Proc. Interspeech, 2021.</li>
</ol>`, "書誌情報は results/paper_asj7/refs.bib から。");

slide(`${title("データ：どちらも喉マイクと気導マイクの同時収録")}
${table(["", "TAPS [1]", "VibraVox [7]"], [
  [{ t: "言語・内容", bold: true, color: C.primary }, "韓国語の読み上げ（ニュース文・日常文）", "仏語の読み上げ（speech_clean）"],
  [{ t: "喉マイク", bold: true, color: C.primary }, "加速度センサ，8 kHz 収録", "体表の複数センサの1つ"],
  [{ t: "train", bold: true, color: C.primary }, "40 話者・4,000 対（約10.2時間）", "20,981 対（約26時間）"],
  [{ t: "dev", bold: true, color: C.primary }, "10 話者・1,000 発話", "2,523 発話"],
  [{ t: "test", bold: true, color: C.primary }, "10 話者・1,000 発話（約2.6時間）", "21 話者・3,064 発話"],
  [{ t: "処理", bold: true, color: C.primary }, "すべて 16 kHz で扱う", "CER は小文字化も行う"]], { width: 1748 })}
${cite("TAPS は各話者 100 発話，平均約 9 秒。8 kHz 収録のため 4 kHz 以上は最初から無い")}`,
"TAPS の喉マイクは加速度センサで 8 kHz 収録，16 kHz にアップサンプリングして配布。4 kHz 以上は欠落ではなく最初から不在。test の 10 話者：p00, p02, p04, p21, p24, p26, p32, p38, p41, p56");

slide(`${title("学習の設定：生成モデルは2万回更新，CE-SE は dev の損失で打ち切る")}
${table(["項目", "生成モデルの適応", "CE-SE の学習"], [
  ["データ", "train セット 4,000 対", "同左，15 秒超は除く"], ["バッチ", "6.14 秒の切り出し 8 個", "4 発話"], ["学習率", "1e-4", "3e-4"],
  ["学習の長さ", "2 万回更新", "最大 50 エポック"], ["モデルの選択", "最終ステップ", "dev 損失が最小"], ["打ち切り", "なし", "5 エポック改善なしで停止"],
  ["損失", "flow matching [13]（ASR の損失なし）", "L1 波形 + 多重解像度 STFT + λ × Whisper-small の CE"]].map(r => [{ t: r[0], bold: true, color: C.primary }, r[1], r[2]]), { width: 1748 })}
${cite("生成: Euler 法 20 ステップ，N = 4 サンプルの振幅を平均（位相は 1 つ目）。Whisper-small は凍結し，勾配だけを SE に伝える")}`,
"生成モデル：NVIDIA の sr_ssl_flowmatching_16k_430m。複素 STFT 上の 24 層 Transformer，英語約 6 万時間でマスク区間の復元により事前学習。CE-SE：TAPS 公開の SE-Conformer（約 1,210 万パラメータ）が初期値。");

slide(`${title("λ と w は Whisper-small の dev セットの CER だけで選んだ")}
<div class="row" style="gap:120px;margin-top:30px">
${table(["λ（CE-SE 単体）", "dev CER"], [["TAPS SE（追加学習なし）", 0.265], ["λ = 0", 0.265], ["λ = 1", 0.244], ["λ = 2", 0.231], ["λ = 5", 0.232], [{ t: "λ = 10（採用）", bold: true, color: C.primary }, { t: "0.227", bold: true, color: C.primary }]].map(r => [r[0], f3(r[1])]), { align: [null, "center"], width: 760 })}
${table(["w（融合の CE-SE 側）", "dev CER"], [["w = 0.25", "0.202"], [{ t: "w = 0.5（採用）", bold: true, color: C.primary }, { t: "0.196", bold: true, color: C.primary }], ["w = 0.75", "0.198"]], { align: [null, "center"], width: 760 })}
</div>
${cite("λ の候補は {0, 0.1, 0.5, 1, 2, 5, 10}（表は一部）。λ = 2〜10 は dev でほぼ横ばい。VibraVox でも λ，w，N は TAPS の値に固定")}`,
"λ=0 は TAPS SE から変わらない。改善は CE 損失から来ている。w は Whisper-small の dev だけを見て選んだ。融合を採用するかは test の他の認識器も見て決めたので，TAPS 上の分析は探索的。");

slide(`${title("認識器：損失と選択には Whisper-small だけを使った")}
${table(["認識器", "中身", "デコード"], [
  ["Whisper small / base / medium / large-v3-turbo [8]", "faster-whisper，言語を韓国語に指定", "ビーム幅 5"],
  ["FT Whisper", "Whisper-small を TAPS train の喉マイクで全パラメータ学習（lr 1e-5，バッチ 16，dev 最良エポック）", "ビーム幅 5"],
  ["Qwen3-ASR-1.7B [16]", "Whisper と同じ形式の対数メル入力", "言語を指定"],
  ["XLSR [17]", "XLSR-53 を韓国語で FT した公開モデル（波形，CTC）", "貪欲法"],
  ["MMS-1B [14]", "韓国語アダプタ（波形，CTC）", "貪欲法"],
  ["Zipformer [15]", "KsponSpeech で学習した transducer（fbank）", "貪欲法"]].map(r => [{ t: r[0], bold: true, color: C.primary }, r[1], r[2]]), { width: 1748, size: 25 })}
${cite("VibraVox では韓国語だけの FT Whisper と Zipformer を除き，XLSR と MMS-1B を仏語版に替えた 7 種")}`,
"FT Whisper は気導マイクを使っていない。XLSR：kresnik/wav2vec2-large-xlsr-korean。仏語は jonatasgrosman/wav2vec2-large-xlsr-53-french。");

slide(`${title("CER と検定：話者ごとの平均で Wilcoxon，Holm 補正")}
<div class="col" style="gap:30px;margin-top:40px">
${["CER：句読点を除き，空白も 1 文字。韓国語はハングル音節 1 文字が 1 文字", "発話ごとの CER を 1.0 で打ち切ってから全発話で平均",
  "同じ話者の発話は独立でないので，話者ごとの平均 CER で両側 Wilcoxon 符号順位検定", "条件の対ごとに，9 種の p 値をまとめて Holm 補正。有意水準は補正後 0.05",
  "10 話者では最小の p は約 0.002，補正後は 0.018（10 人全員が同じ向き）", "補正は試した条件の全体に対するものではない → TAPS 上の分析は探索的"].map(t => `<div class="iconrow">${icon.check(C.primary, 40)}<p>${esc(t)}</p></div>`).join("")}
</div>`, "総編集距離÷総文字数の通常の CER でも主な傾向は同じ（scripts/88 の cer_variants）。");

slide(`${title("全条件の CER：融合後も，気導マイク音声との差は残る")}
${table(["認識器", "処理なし", "TAPS SE", "CE-SE", "生成×4", "融合", "気導"], [
  ["Whisper-small*", 0.447, 0.230, 0.196, 0.169, 0.163, 0.126], ["Whisper-base", 0.655, 0.273, 0.267, 0.205, 0.201, "--"], ["Whisper-medium", 0.337, 0.196, 0.169, 0.150, 0.144, "--"],
  ["Whisper-turbo", 0.257, 0.170, 0.141, 0.131, 0.125, 0.103], ["FT Whisper", 0.138, 0.146, 0.121, 0.100, 0.092, "--"], ["Qwen3-ASR", 0.243, 0.136, 0.114, 0.097, 0.094, 0.072],
  ["XLSR", 0.584, 0.222, 0.279, 0.161, 0.163, "--"], ["MMS-1B", 0.497, 0.350, 0.354, 0.284, 0.285, "--"], ["Zipformer", 0.997, 0.542, 0.791, 0.433, 0.483, "--"]].map((r, i) => [{ t: r[0], color: i >= 6 ? C.accent : C.body }, ...r.slice(1).map(f3)]),
  { align: [null, "center", "center", "center", "center", "center", "center"], width: 1748, size: 26 })}
${cite("TAPS test。気導 = 同じ発話の気導マイク音声をそのまま認識した参考値（3 種のみ測定）。*: 損失・選択に使用")}`,
"生成×4 は 1 回の生成でも TAPS SE より 15〜24% 低く，10 話者全員で下がった。FT Whisper では融合が処理なしより 33% 低い。");

slide(`${title("CE-SE 単体は XLSR と Zipformer を TAPS SE より悪化させた")}
<div class="row" style="gap:40px">
<div>${vbar({ cats: ["small*", "base", "medium", "turbo", "FT", "Qwen3", "XLSR", "MMS", "Zipf."], series: [{ name: "CE-SE（TAPS SE からの変化）", color: C.primary, values: [-14.8, -2.2, -13.8, -17.1, -17.1, -16.2, 25.7, 1.1, 45.9] }],
  min: -25, max: 50, step: 10, width: 1180, height: 640, axisLabel: "TAPS SE からの CER の変化 [%]" })}</div>
<div class="col" style="width:520px;gap:30px;padding-top:100px">
  <div class="callout">base 以外の Whisper 系 5 種は<br>有意に改善</div>
  <div class="callout" style="border-color:${C.alert}">XLSR <b style="color:${C.alert}">+26%</b>，Zipformer <b style="color:${C.alert}">+46%</b><br>（学習し直し 2 回では約 +11〜12%）</div>
  <p class="muted">処理なしと比べると，どちらも改善</p>
</div></div>
${cite("TAPS test，元の学習。値は全条件の CER の表から計算（CE-SE ÷ TAPS SE − 1）")}`,
"CE-SE は Whisper-small の損失だけで学習したので，Whisper に合わせた変換が作りの違う認識器には合わない。提案手法として押さず分析にした理由の 1 つ。");

{
  const R = [["Whisper-small*", [0.169, 0.163, "0.020"], [0.169, 0.162, "0.018"], [0.169, 0.162, "0.018"]], ["Whisper-base", [0.205, 0.201, "0.422"], [0.205, 0.201, "0.029"], [0.204, 0.200, "0.137"]],
    ["Whisper-medium", [0.150, 0.144, "0.018"], [0.151, 0.143, "0.018"], [0.150, 0.142, "0.018"]], ["Whisper-turbo", [0.131, 0.125, "0.018"], [0.132, 0.125, "0.018"], [0.132, 0.124, "0.018"]],
    ["FT Whisper", [0.100, 0.092, "0.018"], [0.100, 0.091, "0.018"], [0.099, 0.091, "0.018"]], ["Qwen3-ASR", [0.097, 0.094, "0.422"], [0.100, 0.097, "0.480"], [0.099, 0.099, "1.000"]],
    ["XLSR", [0.161, 0.163, "0.422"], [0.163, 0.164, "0.480"], [0.162, 0.163, "1.000"]], ["MMS-1B", [0.284, 0.285, "0.625"], [0.285, 0.283, "0.336"], [0.284, 0.284, "1.000"]],
    ["Zipformer", [0.433, 0.483, "0.018"], [0.432, 0.437, "0.770"], [0.431, 0.438, "0.336"]]];
  slide(`${title("学習のばらつき：融合の上乗せは4種で3回とも有意")}
${table(["認識器", "元の学習\n生成×4", "\n融合", "\np", "学習し直し1\n生成×4", "\n融合", "\np", "学習し直し2\n生成×4", "\n融合", "\np"],
    R.map((r, i) => [{ t: r[0], color: i >= 6 ? C.accent : C.body }, ...r.slice(1).flatMap(t => t.map((v, j) => j === 2 && parseFloat(v) < 0.05 ? { t: v, bold: true, color: i === 8 ? C.alert : C.primary } : f3(v)))]),
    { align: [null, ...Array(9).fill("center")], width: 1748, size: 23 })}
${cite("p: 生成×4 との話者単位 Wilcoxon，Holm 補正後。太字は p < 0.05。学習し直しは CE-SE と生成モデルの両方を，乱数のシードと計算環境を変えて学習")}`,
  "同じ回どうしの CE-SE と生成モデルを融合。Zipformer の悪化（+11.7%）は元の学習だけで有意。");
}

slide(`${title("融合の対照：CE 損失なしの強調との融合より有意に良い")}
${table(["認識器", "対 +TAPS SE", "対 +λ=0", "対 +SSL-MSE"], [["Whisper-small*", -4.88, -5.29, -2.54], ["Whisper-base", -4.13, -4.67, -0.74], ["Whisper-medium", -4.16, -4.70, -2.11],
  ["Whisper-turbo", -4.01, -3.44, -2.31], ["FT Whisper", -7.33, -6.38, -2.62], ["Qwen3-ASR", -5.55, -6.17, -2.84]].map((r, i) => {
    const sig = [[1, 1, 1], [1, 1, 0], [1, 1, 0], [1, 1, 1], [1, 1, 0], [1, 1, 0]][i];
    return [r[0], ...r.slice(1).map((v, j) => sig[j] ? { t: `${v.toFixed(1)}%`, bold: true, color: C.primary } : { t: `${v.toFixed(1)}%`, color: C.muted })];
  }), { align: [null, "center", "center", "center"], width: 1200 })}
<p class="foot">太字は補正後 p &lt; 0.05。SSL-MSE との融合より良いのは small と turbo だけ</p>
${cite("値は CE-SE との融合の CER の，各対照の融合からの変化。SSL-MSE: WavLM-Large [12] の全層の表現の MSE を再構成損失に加えて学習（[11] を参考）")}`,
"SSL-MSE の係数は，SSL の項が再構成損失の約 13〜14 倍になるように決めた（CE-SE の λ=10 と同じ比）。SSL-MSE でも turbo と FT では生成×4 より有意に下がった → CE 損失は上乗せの必要条件ではない。");

slide(`${title("D と包絡：融合で変わった分を，なめらかな外形と細かい凹凸に分ける")}
<div class="row" style="gap:80px;margin-top:40px">
  <div class="col" style="gap:10px;align-items:center">${icon.envelope(C.primary, 0, 760, 420)}
    <div class="legend"><span><i style="background:${C.primary}"></i>包絡（なめらかな外形）</span><span><i style="background:${C.grey}"></i>細部（倍音の凹凸）</span></div></div>
  <div class="col" style="gap:30px;width:860px;padding-top:20px">
    <div class="iconrow"><b class="mono">D</b><p>D(t, f) = log|Y| − log|G|<br><span class="muted">融合で各時刻・各周波数が何 dB 変わったか</span></p></div>
    <div class="iconrow"><b class="mono" style="color:${C.accent}">包絡</b><p>D のケプストラムの低次（0〜29 点）だけ</p></div>
    <div class="iconrow"><b class="mono" style="color:${C.muted}">細部</b><p>D − 包絡</p></div>
    <div class="iconrow"><b class="mono" style="color:${C.muted}">EQ</b><p>無音以外で D を時間平均し，全フレームに足す</p></div>
  </div>
</div>
${cite("Y: 融合，G: 生成×4 の STFT（512 点，シフト 128 点）。1.9 ms は 400 Hz 以下のピッチ周期より短いので，包絡に倍音の凹凸が入りにくい。位相は生成×4 に固定")}`,
"ケプストラム：対数振幅スペクトルを逆フーリエ変換したもの。その時間に当たる軸をケフレンシーと呼び，小さい成分ほどスペクトルの大まかな形を表す。包絡と細部を両方足すと融合に戻る。");

slide(`${title("包絡の直接比較：細部より良いのは medium と turbo だけ")}
${table(["認識器", "対 細部だけ", "p", "対 発話別EQ", "p"], [["Whisper-small*", -1.73, 0.137, -2.51, 0.023], ["Whisper-medium", -3.37, 0.035, -3.21, 0.029], ["Whisper-turbo", -4.60, 0.018, -4.55, 0.018],
  ["FT Whisper", -2.82, 0.137, -3.95, 0.018], ["Qwen3-ASR", -1.87, 0.863, 1.23, 0.846], ["Zipformer", 14.79, 0.018, 22.07, 0.018]].map((r, i) => {
    const cell = (v, p, pct) => p < 0.05 ? { t: pct ? `${v > 0 ? "+" : ""}${v.toFixed(1)}%` : v.toFixed(3), bold: true, color: i === 5 ? C.alert : C.primary } : { t: pct ? `${v > 0 ? "+" : ""}${v.toFixed(1)}%` : v.toFixed(3), color: C.muted };
    return [r[0], cell(r[1], r[2], true), cell(r[2], r[2], false), cell(r[3], r[4], true), cell(r[4], r[4], false)];
  }), { align: [null, "center", "center", "center", "center"], width: 1300 })}
<p class="foot">論文の表はどれも生成×4 との比較。「有意／有意でない」の差は検定していないので，直接比べた</p>
${cite("値は包絡だけの CER の，各条件からの変化。話者単位 Wilcoxon，9 種で Holm 補正。scripts/98_envelope_direct_stats.py")}`,
"small と FT でも包絡は細部より低いが，有意でない。差は小さい（medium で 0.151→0.146）。10 話者，元の学習 1 回，探索的。");

slide(`${title("無音の閾値 40 dB は，フレームのパワー分布の2つの山の間にある")}
<div class="row" style="gap:50px;margin-top:20px"><img src="../threshold/frame_level_hist.png" style="width:1150px">
<div class="col" style="gap:28px;width:540px;padding-top:40px">
  <div class="callout">声のあるフレーム：<br>最大から約 10 dB 下に山</div>
  <div class="callout" style="border-color:${C.grey}">無音：約 57〜64 dB 下に山</div>
  <p>40 dB（破線）はその間。<br><span class="muted">谷（約 50〜54 dB）そのものではない</span></p>
</div></div>
${cite("フレームのパワー = |STFT|² の和（512 点，シフト 128 点，Hann）。点線は 30 dB と 50 dB。scripts/97_frame_level_hist.py")}`,
"無音のフレームでは雑音どうしの比になるので，声のあるフレームだけを使うための閾値。40 dB はパワーで 1 万分の 1。閾値の感度（30 / 50 dB）で結果が変わるかは調べていない。");

slide(`${title("平均ゲインは Whisper 系で効かず，Zipformer だけ改善した")}
${table(["認識器", "dev で求めた", "フレームの種類別", "発話別EQ"], [["Whisper-small*", 0.37, 1.52, 0.94], ["Whisper-medium", -0.26, -0.61, 0.24], ["Whisper-turbo", 0.12, 0.21, 0.23],
  ["FT Whisper", 0.13, -0.68, 0.07], ["Qwen3-ASR", -0.78, 1.28, -0.91], ["Zipformer", -3.05, -1.23, -3.56]].map((r, i) => [r[0], ...r.slice(1).map((v, j) => ({ t: `${v > 0 ? "+" : ""}${v.toFixed(1)}%`, ...(i === 5 && j !== 1 ? { bold: true, color: C.primary } : { color: C.muted }) }))]),
  { align: [null, "center", "center", "center"], width: 1300 })}
<p class="foot">Whisper 系は ±2% 以内でどれも有意でない。Zipformer は dev と発話別で 10 話者全員が改善</p>
${cite("生成×4 からの CER の変化。太字は補正後 p < 0.05。フレームの種類: 無音・推定有声・無声")}`,
"平均ゲイン：D を無音以外のフレームで時間平均した周波数ごとの値を，生成×4 の対数振幅に加える。発話別EQ は同じ発話の融合から求めるので，実際には使えない上限。");

slide(`${title("推定有声フレームだけの融合も効くが，位置をずらしても同じ")}
${table(["認識器", "推定有声のみ", "p", "巡回シフト", "p"], [["Whisper-small*", -2.63, 0.018, -1.88, 0.068], ["Whisper-medium", -3.18, 0.023, -3.25, 0.018], ["Whisper-turbo", -4.28, 0.018, -4.16, 0.018],
  ["FT Whisper", -5.07, 0.029, -4.75, 0.018], ["Qwen3-ASR", -4.51, 0.039, -2.17, 0.930], ["Zipformer", 12.93, 0.018, 12.20, 0.018]].map((r, i) => {
    const c = (v, p, pct) => ({ t: pct ? `${v > 0 ? "+" : ""}${v.toFixed(1)}%` : v.toFixed(3), ...(p < 0.05 ? { bold: true, color: i === 5 ? C.alert : C.primary } : { color: C.muted }) });
    return [r[0], c(r[1], r[2], true), c(r[2], r[2], false), c(r[3], r[4], true), c(r[4], r[4], false)];
  }), { align: [null, "center", "center", "center", "center"], width: 1300 })}
<p class="foot">推定有声フレームは全体の約 83%。同じ割合のマスクを時間方向にずらしても同程度 → 有声区間に集まるとは言えない</p>
${cite("生成×4 からの CER の変化。推定有声: 無音でなく 2 kHz 未満のパワーの割合が 0.5 超（気導マイクの pYIN との一致率 0.88）。9ページ版のみ")}`,
"巡回シフト：融合を使う割合を変えずに位置だけずらす対照。推定有声と巡回シフトの差は，どの認識器でも有意でなかった。");

slide(`${title("融合は高域と傾斜を気導に近づけたが，誤りの減り方と連動しない")}
${table(["特徴量", "生成×4", "融合", "気導", "CER 変化との |ρ|（Whisper 系）"], [["4 kHz 以上のずれ（気導との差）", "0.205", "0.176", "0", "≤ 0.06"], ["スペクトル傾斜（/kHz）", "−0.206", "−0.190", "−0.177", "≤ 0.08"],
  ["第1フォルマント帯域幅（Hz）", "166", "193", "167", "≤ 0.06"], ["第3フォルマント帯域幅（Hz）", "256", "338", "247", "≤ 0.06"]], { align: [null, "center", "center", "center", "center"], width: 1748 })}
<p class="foot">高域のずれと傾斜は気導に近づき，帯域幅は広がった。Whisper 系では発話ごとの変化と CER の変化がほぼ無相関 → 「気導に近づいたから」とは言えない</p>
${cite("test 1,000 発話。|ρ| はスピアマン順位相関（Whisper-small・medium・FT・Qwen3）。Zipformer では約 0.2 の量もあった。scripts/91_acoustic_analysis.py")}`,
"包絡のどの特徴が効いているかは未解明。修士で伸ばしたい点。");

slide(`${title("生成×4 は欠けた高域を補い，融合は振幅を細かく上げ下げする")}
<img src="../figures/spectrogram_gen_fusion_wide.png" style="height:800px;display:block;margin:0 auto">
${cite("TAPS test の 1 発話（話者 p00）の冒頭 4 秒。上から喉マイク，生成×4，融合，融合と生成×4 の差（dB），気導マイク。破線は 4 kHz")}`,
"差の段：変化の正負は時間と周波数で入れ替わる → 固定のイコライザでは再現できない，という結果と合う。");

slide(`${title("平均の周波数特性と帯域の狭さだけなら，認識はほぼ気導並みに戻る")}
<div class="row" style="gap:60px;margin-top:30px">
<div>${hbar({ rows: [{ label: "Whisper-small", values: [0.130, 0.126, 0.448] }, { label: "Whisper-turbo", values: [0.103, 0.103, 0.258] }, { label: "Qwen3-ASR", values: [0.077, 0.072, 0.243] }],
  series: [{ name: "疑似喉マイク", color: C.primary }, { name: "気導マイク", color: C.grey }, { name: "本物の喉マイク", color: C.alert }], max: 0.5, width: 1100, rowH: 150, labelW: 240, ticks: [0, 0.1, 0.2, 0.3, 0.4, 0.5] })}</div>
<div class="col" style="width:560px;gap:28px;padding-top:60px">
  <div class="callout">疑似喉マイク：気導マイク音声に<br>平均の振幅比をかけ，4 kHz 以上を 0 に</div>
  <div class="callout">気導との差は <b>0.003</b>（本物は 0.322）</div>
  <p>→ 難しさは平均的な特性以外にある</p>
</div></div>
${cite("TAPS test。振幅比は train の最大 1,000 対の，声のあるフレーム（最大から 40 dB 以内）で求めた。9ページ版のみ")}`,
"音量は二乗平均平方根を train の喉マイク音声の中央値にそろえた。時間で変わる特性や，子音の手がかりの欠落が残りの原因の候補。");

slide(`${title("生成×4 は字母の誤りを大きく減らしたが，激音が最も残った")}
${table(["字母の種類", "字母数", "処理なし", "生成×4", "気導", "残り r"], [["母音", "14,104", 0.282, 0.050, 0.021, "13%"], ["鼻音", "1,151", 0.321, 0.045, 0.017, "9%"], ["平音", "5,112", 0.277, 0.034, 0.010, "10%"],
  [{ t: "激音", bold: true, color: C.alert }, "1,067", 0.423, 0.094, 0.023, { t: "18%", bold: true, color: C.alert }], ["摩擦音", "2,712", 0.225, 0.054, 0.021, "19%"]].map(r => r.map(f3)),
  { align: [null, "center", "center", "center", "center", "center"], width: 1300 })}
<p class="foot">r：処理なしと気導の差のうち，生成×4 で残った割合。激音 18% &gt; 平音 10%（small と turbo で有意）。比較は結果を見て選んだ → 探索的</p>
${cite("Whisper-small，数字とラテン文字が出なかった 309 発話。激音: 強い息を伴う子音（ㅋㅌㅍㅊ），平音: 同じ調音位置で息の弱い子音（ㄱㄷㅂㅈ）。9ページ版のみ")}`,
"字母誤り率：ハングル音節を初声・中声・終声の字母に分解し，置換か脱落になった正解の字母の割合。正書法上の誤りで，発音された音の誤りとは一致しない。");

slide(`${title("5ステップ・1サンプルで約10倍速いが，系統の異なる認識器は悪化")}
${table(["ステップ×サンプル", "時間", "W-small", "W-base", "W-medium", "FT", "XLSR", "Zipformer"], [
  [{ t: "20×4（本研究）", bold: true, color: C.primary }, "405 s", 0.163, 0.201, 0.144, 0.092, 0.163, 0.483], ["5×4", "115 s", 0.162, 0.202, 0.142, 0.091, 0.167, 0.522],
  ["5×1", "41 s", 0.164, { t: "0.206", bold: true, color: C.alert }, 0.144, 0.095, { t: "0.170", bold: true, color: C.alert }, { t: "0.536", bold: true, color: C.alert }]].map(r => r.map(f3)),
  { align: [null, "center", "center", "center", "center", "center", "center", "center"], width: 1748 })}
<p class="foot">時間：同じ 100 発話の生成（読み込み込み，RTX PRO 6000）。5×1 は Whisper 系で −0.03〜+3.6%，有意な悪化は base だけ。XLSR +4.3%，Zipformer +11.0%</p>
${cite("融合の CER，元の学習，TAPS test 1,000 発話。平均発話長は約 9 秒。逐次処理の遅延は測っていない。9ページ版のみ")}`,
"20×4 で 1 発話あたり約 4.1 秒，5×1 で約 0.41 秒。5×4 でも XLSR と Zipformer は 20×4 より有意に悪化。");

slide(`${title("VibraVox の全条件：そのままでは悪化し，適応し直すと改善")}
${table(["条件", "W-small", "W-base", "W-medium", "W-turbo", "Qwen3", "XLSR", "MMS"], [
  ["処理なし", 0.422, 0.536, 0.366, 0.269, 0.242, 0.275, 0.258], ["TAPS SE", 0.711, 0.755, 0.718, 0.654, 0.594, 0.501, 0.577], ["生成×4（TAPS）", 0.559, 0.594, 0.542, 0.497, 0.454, "--", "--"],
  ["再構成のみ", 0.256, 0.313, 0.212, 0.163, 0.154, 0.163, 0.187], ["CE-SE", 0.153, 0.226, 0.114, 0.081, 0.081, 0.128, 0.131], ["生成×4", 0.087, 0.123, 0.067, 0.053, 0.046, 0.063, 0.076],
  ["融合", 0.079, 0.119, 0.059, 0.045, 0.041, 0.058, 0.067]].map((r, i) => [{ t: r[0], color: i < 3 ? C.muted : C.primary, bold: i === 6 }, ...r.slice(1).map(v => ({ t: f3(v), color: i === 1 || i === 2 ? C.alert : i === 6 ? C.primary : C.body, bold: i === 6 }))]),
  { align: [null, "center", "center", "center", "center", "center", "center", "center"], width: 1748, size: 25 })}
${cite("上 3 行: TAPS で学習したまま。下 4 行: VibraVox で適応。再構成のみ: TAPS SE を再構成損失だけで VibraVox に合わせたもの。音量と帯域を TAPS にそろえても上 3 行は処理なしより悪いまま")}`,
"融合は生成×4 より 3〜15%，base 以外の 6 種で有意。言語と機器が同時に変わっているので，どちらが原因で悪化したかは分けていない。");

slide(`${title("約1.3時間の対データでも，全データでの改善の約86%が得られた")}
<div class="row" style="gap:50px;margin-top:20px">
<div>${hbar({ rows: [{ label: "処理なし", values: [0.422] }, { label: "200 対（約15分）", values: [0.272] }, { label: "1,000 対（約1.3時間）", values: [0.148], bold: true }, { label: "5,000 対（約6.3時間）", values: [0.131] }, { label: "全データ（約26時間）", values: [0.102] }],
  series: [{ name: "CER", color: C.primary }], max: 0.5, width: 1150, rowH: 110, labelW: 320, legend: false, ticks: [0, 0.1, 0.2, 0.3, 0.4, 0.5] })}</div>
<div class="col" style="width:540px;gap:28px;padding-top:60px">
  <div class="callout">86% = (0.422 − 0.148) ÷ (0.422 − 0.102)</div>
  <p>train から無作為に選んだ対で生成モデルだけを適応。一部の対は 1 万回，全データは 2 万回の更新。乱数は 1 通り，各 1 試行</p>
</div></div>
${cite("VibraVox，Whisper-small，1回の生成。9ページ版のみ")}`,
"新しい喉マイクに使うときの収録コストの目安。ただし学習量も違うので，データ量だけの効果ではない。");

slide(`${title("位置づけ：手法の提案ではなく，前処理が効く条件と理由の分析")}
${table(["先行研究", "していること", "本研究との違い"], [["Hauret et al. [4]", "生成型の復元モデルを喉マイクで追加学習", "評価は音素認識器 1 種 → 本研究は 9 種＋対照"],
  ["Dissen et al. [9]", "凍結した ASR の損失で前処理を学習", "喉マイクではない。本研究は CE-SE を生成モデルと組み合わせて分析"],
  ["Shi et al. [10]", "生成型と予測型の SE の出力を組み合わせる", "認識器をまたいだ評価と成分の切り分けはしていない"],
  ["Ochiai et al. [2]", "SE の歪みが認識を悪化させることを分析", "気導マイクの SE。喉マイクでも同じ向き（TAPS SE で FT Whisper が悪化）"]].map(r => [{ t: r[0], bold: true, color: C.primary }, r[1], r[2]]), { width: 1748, size: 26 })}
${cite("生成モデルは既存のもの [5]，融合は振幅を平均するだけ。新しさは，作りの違う認識器での比較と，上乗せの成分の切り分け")}`,
"手法の新しさは主張しない。実用はまだ（喉マイクごとの適応，騒音下は未評価，生成に約 4 秒）。FT Whisper にも上乗せできた（0.138→0.092）。前処理は認識器の重みを変えられない場合にも使える。");

// ---------------- HTML を組み立てる ----------------
const css = `
*{box-sizing:border-box;margin:0;padding:0}
html,body{background:#E9E9E9;font-family:"Hiragino Sans","Hiragino Kaku Gothic ProN","Noto Sans JP","Yu Gothic",sans-serif;color:${C.body}}
#stage{position:fixed;inset:0;display:flex;align-items:center;justify-content:center;overflow:hidden}
.slide{width:1920px;height:1080px;background:#fff;position:absolute;padding:64px 86px 0;display:none;transform-origin:center center;overflow:hidden}
.slide.on{display:block}
h1{font-size:52px;line-height:1.3;color:${C.primary};font-weight:700;min-height:68px;margin-bottom:24px}
p{font-size:34px;line-height:1.5}
.cite{position:absolute;left:86px;right:200px;bottom:34px;font-size:22px;color:${C.muted};line-height:1.45}
.num{position:absolute;right:86px;bottom:34px;font-size:22px;color:${C.muted}}
.row{display:flex;align-items:flex-start}.col{display:flex;flex-direction:column}
.half{width:810px;gap:40px}.vrule{width:2px;align-self:stretch;background:${C.rule};margin:0 64px}
.label{font-size:30px;font-weight:700;color:${C.primary};margin-bottom:8px}
.iconrow{display:flex;gap:28px;align-items:center}.iconrow p{font-size:32px}
.big{font-size:40px;color:${C.primary};display:block;margin-bottom:6px}
.muted{color:${C.muted}}.small{font-size:28px}.tiny{font-size:20px;color:${C.muted}}
.note{font-size:22px;color:${C.muted};margin-top:6px}
.foot{font-size:28px;color:${C.muted};margin-top:30px}
.legend{display:flex;gap:34px;font-size:24px;color:${C.body};margin:6px 0 14px;flex-wrap:wrap}
.legend i{display:inline-block;width:22px;height:22px;margin-right:10px;vertical-align:-3px}
.axis{font-size:22px;color:${C.muted};margin-bottom:4px}
.callout{border-left:6px solid ${C.primary};padding:6px 0 6px 22px;font-size:31px;line-height:1.45}
.cols3{display:grid;grid-template-columns:repeat(3,1fr);gap:0}
.c3{display:flex;flex-direction:column;align-items:center;text-align:center;gap:22px;padding:0 40px;border-right:2px solid ${C.rule}}
.c3:last-child{border-right:none}.c3.left{align-items:flex-start;text-align:left}
.qn{font-size:30px;font-weight:700;color:${C.accent}}
.qt{font-size:38px;font-weight:700;line-height:1.45}
.ans{font-size:36px;line-height:1.55}.ans b{color:${C.primary}}
.limits{position:absolute;left:86px;right:86px;top:820px;border-top:1.5px solid ${C.rule};padding-top:26px;font-size:28px;color:${C.muted}}
.limits b{color:${C.primary};margin-right:12px}
.chips{display:flex;flex-wrap:wrap;gap:14px}.chip{border:2.5px solid;border-radius:10px;padding:8px 18px;font-size:26px;font-weight:700;display:inline-flex;flex-direction:column;line-height:1.2}
.chip small{font-size:18px;font-weight:400;color:${C.muted}}.chips.big .chip{font-size:30px;padding:12px 22px}
.flow{position:relative;height:720px;margin-top:20px}
.fbox{position:absolute;border:3px solid;border-radius:14px;padding:22px 28px;display:flex;flex-direction:column;gap:10px;background:#fff;z-index:1}
.fbox b{font-size:36px}.fbox span{font-size:27px;line-height:1.5;color:${C.body}}
.fnode{position:absolute;z-index:1}.flab{font-size:30px;font-weight:700}
.farrows{position:absolute;left:0;top:0}
.mcol{display:flex;flex-direction:column;align-items:center;gap:10px}
.arrowdown{width:3px;height:36px;background:${C.muted};position:relative}
.arrowdown:after{content:"";position:absolute;left:-8px;bottom:-4px;border:9px solid transparent;border-top:12px solid ${C.muted}}
.model{border:3px solid;border-radius:12px;padding:14px 26px;display:flex;flex-direction:column;align-items:center;min-width:230px}
.model b{font-size:34px}.model span{font-size:21px;color:${C.muted}}
.res{font-size:34px;font-weight:700;margin-top:6px}
.mono{font-size:34px;min-width:90px;color:${C.primary}}
.tbl{border-collapse:collapse;margin-top:16px}
.tbl th{color:${C.primary};font-weight:700;text-align:left;padding:10px 14px;border-bottom:3px solid ${C.primary};font-size:0.9em;line-height:1.3;vertical-align:bottom}
.tbl td{padding:12px 14px;border-bottom:1.5px solid ${C.rule};line-height:1.4}
.refs{font-size:21px;line-height:1.5;padding-left:50px;color:${C.body}}.refs li{margin-bottom:6px}
.cover{position:absolute;left:130px;top:280px;right:130px}
.cover-title{font-size:68px;font-weight:700;color:${C.primary};line-height:1.3}
.cover-sub{font-size:38px;color:${C.primary};margin-top:28px}
.cover-name{font-size:40px;font-weight:700;margin-top:120px}
.cover-aff{font-size:28px;color:${C.muted};margin-top:16px}
#notes{position:fixed;left:0;right:0;bottom:0;max-height:40vh;overflow:auto;background:rgba(255,255,255,.97);border-top:2px solid ${C.rule};padding:16px 28px;font-size:18px;line-height:1.7;display:none;white-space:pre-wrap;z-index:10}
#notes.on{display:block}
@media print{
  @page{size:1920px 1080px;margin:0}
  html,body{background:#fff}#stage{position:static;display:block}#notes{display:none!important}
  .slide{display:block!important;position:relative;transform:none!important;page-break-after:always;break-after:page}
}
body.all #stage{position:static;display:block}body.all .slide{display:block;position:relative;transform:none!important;margin:0 auto 20px}
`;
const js = `
const S=[...document.querySelectorAll('.slide')];let i=0;
const N=document.getElementById('notes');
function fit(){const s=Math.min(innerWidth/1920,innerHeight/1080);S.forEach(e=>e.style.transform=document.body.classList.contains('all')?'none':'scale('+s+')');}
function show(k){i=Math.max(0,Math.min(S.length-1,k));S.forEach((e,j)=>e.classList.toggle('on',j===i));N.textContent=S[i].dataset.notes||'';history.replaceState(null,'','#'+(i+1));}
addEventListener('keydown',e=>{if(['ArrowRight','PageDown',' '].includes(e.key)){show(i+1);e.preventDefault();}
 else if(['ArrowLeft','PageUp'].includes(e.key))show(i-1);else if(e.key==='n'||e.key==='N')N.classList.toggle('on');
 else if(e.key==='f'||e.key==='F'){document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();}
 else if(e.key==='p'||e.key==='P'){document.body.classList.toggle('all');fit();}
 else if(e.key==='Home')show(0);else if(e.key==='End')show(S.length-1);});
addEventListener('click',e=>{if(e.target.closest('#notes'))return;show(e.clientX>innerWidth/3?i+1:i-1);});
addEventListener('resize',fit);fit();show((parseInt(location.hash.slice(1))||1)-1);
`;
let n = 0;
const body = slides.map(s => { n++; const num = s.opts.noNum ? "" : `<div class="num">${n}</div>`; return `<section class="slide" data-notes="${esc(s.notes)}">${s.html}${num}</section>`; }).join("\n");
const html = `<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>卒業研究発表 春日裕次</title><style>${css}</style></head><body>
<div id="stage">${body}</div><div id="notes"></div><script>${js}</script></body></html>`;
fs.writeFileSync(path.join(__dirname, "index.html"), html);
console.log("wrote", path.join(__dirname, "index.html"), slides.length, "slides");
