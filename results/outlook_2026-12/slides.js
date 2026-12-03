// ゼミ（2026-12-04）で相談する，修士の研究の方向のスライド → outlook.pptx
// Figma Slides 版（https://www.figma.com/slides/h2W8KvpLXrv3tPzH9qFYNy）を作ったときの配置をそのまま移した（9枚）
// 座標は Figma の 1920×1080 px で書き，1 px = 1/144 in，文字は px の半分の pt に換算する
// Figma 上で本人が手で直した図や，消したスライドの中身は反映できていない（Figma 側を正とする）
// DESIGN.md の規則（白背景・1書体・3色・見出しは結論の1文・カード/色帯なし）に従う。書体は Yu Gothic
// 作り方: cd results/outlook_2026-12 && NODE_PATH=$(npm root -g) node slides.js
const pptxgen = require("pptxgenjs");
const pptx = new pptxgen();
pptx.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in = 1920 x 1080 px
pptx.title = "修士の研究の方向（相談）";

const FONT = "Yu Gothic";
const C = { bg: "FFFFFF", primary: "1F4E79", accent: "2E75B6", alert: "C55A11", body: "2D2D2D", muted: "777777", rule: "CCCCCC", grey: "BFBFBF" };
const M = 86, W = 1920 - 2 * M, colW = 540, gap = 64, xs = [M, M + colW + gap, M + 2 * (colW + gap)];
const P = v => v / 144; // px -> in

// ---------- drawing helpers (px coordinates) ----------
function text(s, chars, x, y, w, size, o = {}) {
  const lh = o.lh || 140;
  const lines = chars.split("\n").reduce((n, l) => n + Math.max(1, Math.ceil((l.length * size * 0.95) / w)), 0);
  const h = lines * size * lh / 100 + 6;
  s.addText(chars, { x: P(x), y: P(y), w: P(w), h: P(h), fontFace: FONT, fontSize: size / 2, color: o.color || C.body, bold: !!o.bold,
    align: (o.align || "left").toLowerCase(), valign: "top", margin: 0, lineSpacingMultiple: lh / 120, fit: "none" });
}
function rect(s, x, y, w, h, color, opacity = 1) {
  if (h < 0) { y += h; h = -h; }
  s.addShape(pptx.ShapeType.rect, { x: P(x), y: P(y), w: P(Math.max(w, 0.5)), h: P(Math.max(h, 0.5)),
    fill: { color, transparency: Math.round((1 - opacity) * 100) }, line: { type: "none" } });
}
const noFill = () => ({ color: "FFFFFF", transparency: 100 });
function box(s, x, y, w, h, stroke, weight = 3, radius = 0) {
  s.addShape(radius ? pptx.ShapeType.roundRect : pptx.ShapeType.rect, { x: P(x), y: P(y), w: P(w), h: P(h), fill: noFill(),
    line: { color: stroke, width: weight / 2 }, ...(radius ? { rectRadius: P(radius) } : {}) });
}
function ellipse(s, x, y, w, h, stroke, weight = 4) {
  s.addShape(pptx.ShapeType.ellipse, { x: P(x), y: P(y), w: P(w), h: P(h), fill: noFill(), line: { color: stroke, width: weight / 2 } });
}
// a small SVG-like path (M, L, C, Z with absolute coordinates) placed at (ox, oy)
function path(s, d, ox, oy, color, weight = 4) {
  const tok = d.replace(/([MLCZ])/g, " $1 ").trim().split(/[\s,]+/);
  const cmds = []; let i = 0, cmd = null;
  while (i < tok.length) {
    if (/^[MLCZ]$/.test(tok[i])) cmd = tok[i++];
    if (cmd === "Z") { cmds.push({ close: true }); cmd = null; continue; }
    const n = cmd === "C" ? 6 : 2, v = tok.slice(i, i + n).map(Number); i += n;
    if (cmd === "M") { cmds.push({ m: true, x: v[0], y: v[1] }); cmd = "L"; }
    else if (cmd === "L") cmds.push({ x: v[0], y: v[1] });
    else cmds.push({ c: true, x1: v[0], y1: v[1], x2: v[2], y2: v[3], x: v[4], y: v[5] });
  }
  const xs_ = [], ys_ = [];
  cmds.forEach(c => { if (!c.close) { xs_.push(c.x); ys_.push(c.y); if (c.c) { xs_.push(c.x1, c.x2); ys_.push(c.y1, c.y2); } } });
  const minx = Math.min(...xs_), miny = Math.min(...ys_);
  const w = Math.max(Math.max(...xs_) - minx, 1), h = Math.max(Math.max(...ys_) - miny, 1);
  const X = v => P(v - minx), Y = v => P(v - miny);
  const points = cmds.map(c => c.close ? { close: true }
    : c.c ? { x: X(c.x), y: Y(c.y), curve: { type: "cubic", x1: X(c.x1), y1: Y(c.y1), x2: X(c.x2), y2: Y(c.y2) } }
    : { x: X(c.x), y: Y(c.y), ...(c.m ? { moveTo: true } : {}) });
  s.addShape(pptx.ShapeType.custGeom, { x: P(ox + minx), y: P(oy + miny), w: P(w), h: P(h), points, fill: noFill(),
    line: { color, width: weight / 2, cap: "round" } });
}
const poly = pts => pts.map((p, k) => `${k ? "L" : "M"} ${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(" ");
function arrow(s, x1, y1, x2, y2, color, weight = 5) {
  const ang = Math.atan2(y2 - y1, x2 - x1), hl = 22;
  const ax = x2 - hl * Math.cos(ang - 0.45), ay = y2 - hl * Math.sin(ang - 0.45);
  const bx = x2 - hl * Math.cos(ang + 0.45), by = y2 - hl * Math.sin(ang + 0.45);
  path(s, `M ${x1} ${y1} L ${x2} ${y2} M ${ax} ${ay} L ${x2} ${y2} L ${bx} ${by}`, 0, 0, color, weight);
}
function vArrow(s, x, y1, y2, color, weight = 5) {
  const L = Math.abs(y2 - y1), d = y2 > y1 ? `M 12 0 L 12 ${L} M 0 ${L - 14} L 12 ${L} L 24 ${L - 14}` : `M 12 ${L} L 12 0 M 0 14 L 12 0 L 24 14`;
  path(s, d, x - 12, Math.min(y1, y2), color, weight);
}
const newSlide = () => { const s = pptx.addSlide(); s.background = { color: C.bg }; return s; };
const title = (s, t) => text(s, t, M, 64, W, 54, { bold: true, color: C.primary, lh: 130 });
const num = (s, n) => text(s, String(n), 1920 - M - 80, 1024, 80, 24, { color: C.muted, align: "right" });
const cite = (s, t) => text(s, t, M, 1000, W - 140, 24, { color: C.muted });
const divider = (s, x, y, h) => rect(s, x, y, 2, h, C.rule);

// ---------- icons (about 100 x 100 px, top-left at x, y) ----------
const icon = {
  mic(s, x, y, c) { box(s, x + 30, y, 40, 66, c, 5, 20); path(s, "M 0 0 C 0 36 70 36 70 0", x + 15, y + 42, c, 5); path(s, "M 0 0 L 0 24 M -20 24 L 20 24", x + 50, y + 74, c, 5); },
  table(s, x, y, c) { box(s, x, y + 10, 100, 80, c, 4); path(s, "M 0 27 L 100 27 M 0 53 L 100 53 M 33 0 L 33 80 M 67 0 L 67 80", x, y + 10, c, 3); },
  db(s, x, y, c) { ellipse(s, x + 10, y, 80, 26, c, 5); path(s, "M 0 13 L 0 83 C 0 100 80 100 80 83 L 80 13 M 0 48 C 0 65 80 65 80 48", x + 10, y, c, 5); },
  magnifier(s, x, y, c) { ellipse(s, x + 5, y + 5, 64, 64, c, 6); path(s, "M 0 0 L 30 30", x + 62, y + 62, c, 8); },
  bars(s, x, y, c) { rect(s, x + 10, y + 60, 22, 40, c); rect(s, x + 42, y + 35, 22, 65, c); rect(s, x + 74, y + 5, 22, 95, c); },
  wrench(s, x, y, c) { box(s, x + 10, y + 10, 80, 80, c, 5, 6); text(s, "</>", x + 10, y + 30, 80, 30, { bold: true, color: c, align: "center", lh: 100 }); },
  ruler(s, x, y, c) { box(s, x, y + 30, 100, 40, c, 5); path(s, "M 15 0 L 15 18 M 35 0 L 35 12 M 55 0 L 55 18 M 75 0 L 75 12", x, y + 30, c, 3); },
  scale(s, x, y, c) { path(s, "M 50 10 L 50 95 M 25 95 L 75 95 M 10 25 L 90 25 M 10 25 L 0 55 L 20 55 Z M 90 25 L 80 55 L 100 55 Z", x, y, c, 5); },
  headphones(s, x, y, c) { path(s, "M 10 70 L 10 50 C 10 0 90 0 90 50 L 90 70", x, y + 5, c, 6); rect(s, x, y + 60, 22, 36, c); rect(s, x + 78, y + 60, 22, 36, c); },
  bulb(s, x, y, c) { ellipse(s, x + 20, y, 60, 60, c, 5); path(s, "M 0 0 L 0 22 L 30 22 L 30 0 M 4 34 L 26 34", x + 35, y + 60, c, 5); },
  doc(s, x, y, c) { box(s, x + 15, y, 70, 95, c, 5, 4); path(s, "M 0 0 L 40 0 M 0 20 L 40 20 M 0 40 L 25 40", x + 30, y + 25, c, 4); },
  envelopeEdit(s, x, y, c) {
    const pts = []; for (let k = 0; k <= 40; k++) { const t = k / 40; pts.push([t * 100, 60 - 35 * Math.exp(-Math.pow((t - 0.3) / 0.15, 2)) - 20 * Math.exp(-Math.pow((t - 0.7) / 0.12, 2))]); }
    path(s, poly(pts), x, y + 10, c, 5); arrow(s, x + 30, y + 95, x + 30, y + 55, C.accent, 4); arrow(s, x + 70, y + 55, x + 70, y + 95, C.accent, 4);
  },
};

// ===== 1. 表紙 =====
{
  const s = newSlide();
  text(s, "修士の研究の方向（相談）", 130, 300, 1660, 72, { bold: true, color: C.primary, lh: 120 });
  text(s, "まだ決めていません。いま考えていることを，そのまま書きました", 130, 420, 1660, 44, { color: C.primary });
  text(s, "春日 裕次", 130, 640, 1660, 44, { bold: true });
  text(s, "ゼミ 2026年12月4日", 130, 720, 1660, 36, { color: C.muted });
  s.addNotes("- 喉マイクを続けるか，別の研究をするかもまだ決まっていない\n- 今日は，いま考えていることをそのまま出して，意見をもらいたい");
}

// ===== 2. 卒論の3つの問いと答え =====
{
  const s = newSlide();
  title(s, "卒論の3つの問いには，こう答えが出た");
  const Q = ["前処理はいつ効く？", "Whisper 用 SE を混ぜると？", "その改善はどこから来る？"];
  const A = ["適応した生成モデルで\n9種すべての誤りが減った", "Whisper 系で\nさらに 1.8〜8.0% 減った", "スペクトルの大まかな形\n（包絡）の変化から"];
  xs.forEach((x, i) => {
    text(s, `問い${i + 1}`, x, 215, colW, 30, { bold: true, color: C.accent });
    text(s, Q[i], x, 262, colW, 38, { bold: true });
    text(s, A[i], x, 735, colW, 38, { bold: true, color: C.primary, lh: 135 });
    if (i < 2) divider(s, x + colW + gap / 2, 230, 690);
  });
  { // 問い1: 9種の認識器の CER（処理なし vs 生成×4）
    const x0 = xs[0], base = 680, H = 230, pw = colW / 9;
    const none = [0.447, 0.655, 0.337, 0.257, 0.138, 0.243, 0.584, 0.497, 0.997], gen = [0.169, 0.205, 0.150, 0.131, 0.100, 0.097, 0.161, 0.284, 0.433];
    none.forEach((v, k) => { rect(s, x0 + k * pw + 6, base - v * H, 20, v * H, C.grey); rect(s, x0 + k * pw + 28, base - gen[k] * H, 20, gen[k] * H, C.primary); });
    rect(s, x0, base, colW, 2, C.muted);
    rect(s, x0, 360, 18, 18, C.grey); text(s, "処理なし", x0 + 26, 352, 160, 24, { color: C.muted });
    rect(s, x0 + 170, 360, 18, 18, C.primary); text(s, "生成モデル", x0 + 196, 352, 200, 24, { color: C.muted });
    text(s, "誤り率（9種の認識器）", x0, 690, colW, 22, { color: C.muted });
  }
  { // 問い2: 生成×4 からの CER の変化（Whisper 系5種）
    const x0 = xs[1], zero = 420, S = 26, pw = colW / 5, vals = [-3.1, -4.6, -4.9, -8.0, -3.3], labs = ["small", "medium", "turbo", "FT", "Qwen3"];
    text(s, "生成モデル単体", x0, 368, colW, 24, { color: C.muted });
    rect(s, x0, zero, colW, 2, C.muted);
    vals.forEach((v, k) => {
      rect(s, x0 + k * pw + 24, zero + 2, 60, -v * S, C.primary);
      text(s, `${v.toFixed(1)}%`, x0 + k * pw, zero + 2 - v * S + 6, pw, 22, { align: "center" });
      text(s, labs[k], x0 + k * pw, 676, pw, 22, { color: C.muted, align: "center" });
    });
  }
  { // 問い3: 倍音の櫛と包絡
    const x0 = xs[2] + 20, base = 680, w = colW - 40, h = 280;
    const env = t => 0.35 + 0.55 * Math.exp(-Math.pow((t - 0.18) / 0.08, 2)) + 0.4 * Math.exp(-Math.pow((t - 0.45) / 0.1, 2)) + 0.25 * Math.exp(-Math.pow((t - 0.75) / 0.08, 2)) - 0.25 * t;
    for (let k = 1; k <= 22; k++) { const t = k / 23, hh = env(t) * h * 0.85; rect(s, x0 + t * w - 2, base - hh, 4, hh, C.grey); }
    const pts = []; for (let k = 0; k <= 60; k++) { const t = 0.02 + 0.96 * k / 60; pts.push([t * w, h - env(t) * h * 0.85 - 6]); }
    path(s, poly(pts), x0, base - h, C.primary, 5);
    rect(s, x0, base, w, 2, C.muted);
    text(s, "包絡", x0 + w * 0.13 - 70, base - h - 36, 120, 26, { bold: true, color: C.primary });
    text(s, "周波数 →", x0 + w - 150, base + 6, 150, 22, { color: C.muted, align: "right" });
    text(s, "ただし Zipformer では逆効果", xs[2], 840, colW, 30, { color: C.alert });
  }
  cite(s, "卒論: TAPS（韓国語）で9種，VibraVox（仏語）で7種の認識器を評価");
  num(s, 2);
  s.addNotes("- 卒論では3つの問いを立てた\n- 問い1: 生成モデルを対象の喉マイクで適応すると，作りの違う9種すべてで誤りが減った\n- 問い2: Whisper の損失で学習した強調を混ぜると，Whisper 系でさらに 1.8〜8.0% 減った\n- 問い3: その多くは，フレームごとに変わるスペクトルの大まかな形（包絡）から。ただし Zipformer には逆に働いた");
}

// ===== 3. 残った問い =====
{
  const s = newSlide();
  title(s, "一方で，3つの問いが残った");
  const RQ = ["なぜ認識器によって\n逆に働くのか", "騒音の中でも効くのか", "対データなしで，新しい\n喉マイクに対応できるか"];
  const RN = ["包絡のどの特徴が効くのかも\nまだ分からない", "静かな環境で収録した\n音声でしか評価していない", "VibraVox では，TAPS のモデルは\nそのままでは悪化し，適応し直すと改善"];
  xs.forEach((x, i) => {
    text(s, RQ[i], x, 640, colW, 40, { bold: true, lh: 135 });
    text(s, RN[i], x, 790, colW, 30, { color: C.muted });
    if (i < 2) divider(s, x + colW + gap / 2, 230, 690);
  });
  // 問い1: Whisper と Zipformer の小さな図
  text(s, "同じ包絡の変化を足すと", M, 238, colW, 24, { color: C.muted, align: "center" });
  const model = (x0, name, sub, inputLabel, shades, good) => {
    const gx = x0 + 52, gy = 290, col = good ? C.primary : C.alert;
    for (let r = 0; r < 4; r++) for (let c = 0; c < 8; c++) rect(s, gx + c * 17, gy + r * 13, 15, 11, C.primary, shades[(r * 8 + c) % shades.length]);
    text(s, inputLabel, x0, gy + 56, 240, 20, { color: C.muted, align: "center" });
    vArrow(s, x0 + 120, 378, 400, C.muted, 3);
    box(s, x0 + 20, 405, 200, 88, col, 4, 10);
    text(s, name, x0 + 20, 414, 200, 28, { bold: true, color: col, align: "center", lh: 120 });
    text(s, sub, x0 + 20, 452, 200, 20, { color: C.muted, align: "center", lh: 120 });
    vArrow(s, x0 + 80, good ? 515 : 590, good ? 590 : 515, col, 5);
    text(s, good ? "誤り減" : "誤り増", x0 + 100, 535, 120, 28, { bold: true, color: col });
  };
  model(106, "Whisper", "encoder-decoder", "対数メル", [0.9, 0.5, 0.3, 0.7, 0.2, 0.6], true);
  model(366, "Zipformer", "transducer", "fbank", [0.4, 0.8, 0.2, 0.6, 0.9, 0.3], false);
  // 問い2: 騒音の波形
  { const x0 = 730, w = 460; let seed = 7; const rnd = () => (seed = (seed * 9301 + 49297) % 233280) / 233280; const pts = [];
    for (let k = 0; k <= 90; k++) { const t = k / 90; pts.push([t * w, 90 + Math.sin(t * Math.PI * 6) * 55 * Math.sin(t * Math.PI) + (rnd() - 0.5) * 70]); }
    path(s, poly(pts), x0, 330, C.grey, 3);
    text(s, "騒音", 900, 290, 120, 30, { bold: true, color: C.muted, align: "center" });
    text(s, "未評価", 880, 560, 160, 28, { color: C.alert, align: "center" }); }
  // 問い3: TAPS で適応 → 別の喉マイク（×）
  ellipse(s, 1324, 340, 170, 170, C.primary, 5);
  text(s, "TAPS で\n適応", 1324, 390, 170, 28, { bold: true, color: C.primary, align: "center", lh: 120 });
  arrow(s, 1514, 425, 1614, 425, C.muted, 5);
  ellipse(s, 1634, 340, 170, 170, C.muted, 5);
  text(s, "別の\n喉マイク", 1634, 390, 170, 28, { bold: true, color: C.muted, align: "center", lh: 120 });
  path(s, "M 0 0 L 40 40 M 40 0 L 0 40", 1544, 450, C.alert, 6);
  text(s, "VibraVox で確認済み", 1294, 535, colW, 24, { color: C.alert, align: "center" });
  num(s, 3);
  s.addNotes("- 1つ目: 同じ包絡の変化が，Whisper では誤りを減らし，Zipformer では増やした。理由はまだ分からない\n- 2つ目: 喉マイクを使う一番の理由は騒音に強いことなのに，騒音下では評価していない\n- 3つ目: TAPS で適応したモデルを VibraVox の喉マイクにそのまま使うと悪化した。適応し直すと改善した。対データなしで対応できるかは分からない\n- 続ける場合は，このどれかが出発点になる");
}

// ===== 4. 満たしたい条件 =====
{
  const s = newSlide();
  title(s, "修士では，確実に成果になる「データ」か「分析」の型を柱にしたい");
  text(s, "満たしたい条件", M, 340, 560, 30, { bold: true, color: C.accent });
  text(s, "2年で確実に\n成果を残す", M, 400, 560, 46, { bold: true, color: C.primary, lh: 130 });
  arrow(s, M + 560, 470, M + 700, 470, C.muted, 6);
  const rx = M + 760;
  { const ix = rx, iy = 270; // マイクと表
    box(s, ix + 20, iy, 56, 96, C.primary, 5, 28);
    path(s, "M 0 0 C 0 50 96 50 96 0", ix, iy + 60, C.primary, 5);
    path(s, "M 0 0 L 0 34 M -26 34 L 26 34", ix + 48, iy + 110, C.primary, 5);
    box(s, ix + 130, iy + 18, 130, 110, C.primary, 4);
    path(s, "M 0 37 L 130 37 M 0 73 L 130 73 M 43 0 L 43 110 M 87 0 L 87 110", ix + 130, iy + 18, C.primary, 3);
    text(s, "自分でデータを集めて評価する", rx + 300, iy + 40, 690, 42, { bold: true }); }
  { const ix = rx, iy = 520; // 波形と虫眼鏡
    const pts = []; for (let k = 0; k <= 60; k++) { const t = k / 60; pts.push([t * 250, 55 + Math.sin(t * Math.PI * 5) * 40 * Math.sin(t * Math.PI)]); }
    path(s, poly(pts), ix, iy, C.grey, 4);
    ellipse(s, ix + 70, iy + 5, 100, 100, C.primary, 6);
    path(s, "M 0 0 L 45 45", ix + 158, iy + 93, C.primary, 8);
    text(s, "自分で分析対象を作って分析する", rx + 300, iy + 30, 690, 42, { bold: true }); }
  text(s, "どちらも，無難な進め方だと考えている", rx + 300, 730, 690, 30, { color: C.muted });
  rect(s, M, 830, W, 1.5, C.rule);
  text(s, "手法の提案は柱にしない：既存の方法に勝てないと論文にならない", M, 860, W, 32, { color: C.muted });
  num(s, 4);
  s.addNotes("- 修士では確実に成果を残したい\n- そのための進め方として，データを集めて評価するか，分析対象を自分で作って分析するのが，無難だと考えている\n- 手法の提案は勝てないと論文にならないので，柱にはしない");
}

// ===== 5. なぜ無難か =====
{
  const s = newSlide();
  title(s, "データや分析の型は，結果がどう出ても論文になるので無難");
  const tree = (cx, head, root, leaves, outs) => {
    text(s, head, cx - 400, 230, 800, 34, { bold: true, color: C.primary, align: "center" });
    box(s, cx - 190, 300, 380, 80, C.primary, 3, 10);
    text(s, root, cx - 190, 320, 380, 30, { bold: true, align: "center" });
    [cx - 200, cx + 200].forEach((x, i) => {
      path(s, `M ${cx} 382 L ${x} 462`, 0, 0, C.muted, 3);
      box(s, x - 160, 466, 320, 76, C.muted, 3, 10);
      text(s, leaves[i], x - 160, 484, 320, 28, { align: "center" });
      path(s, `M ${x} 546 L ${x} 596`, 0, 0, C.muted, 3);
      const [txt, ok] = outs[i];
      if (ok) path(s, "M 0 14 L 12 28 L 34 0", x - 110, 622, C.primary, 6);
      else path(s, "M 0 0 L 28 28 M 28 0 L 0 28", x - 106, 622, C.alert, 6);
      text(s, txt, x - 64, 612, 260, 32, { bold: true, color: ok ? C.primary : C.alert });
    });
  };
  tree(480, "データ・分析の型", "問いを立てて測る", ["差が出た", "差が出なかった"], [["論文になる", true], ["論文になる", true]]);
  divider(s, 959, 230, 460);
  tree(1440, "手法提案", "新しい手法を作る", ["既存より良い", "良くない"], [["論文になる", true], ["なりにくい", false]]);
  rect(s, M, 760, W, 1.5, C.rule);
  text(s, "ただし：データの型は収録に時間がかかる。分析の型は，問いが面白くないと価値が出にくい", M, 790, W, 30, { color: C.muted });
  num(s, 5);
  s.addNotes("- 研究の進め方として，データの型と分析の型は無難だと考えている\n- 問いと手順を自分で決めて測るので，差が出ても出なくても，それ自体が結果として報告できる\n- 手法提案は，既存の方法より良くないと論文になりにくい\n- ただし，データの型は収録に時間がかかり，分析の型は問いの面白さで価値が決まる\n- この考え方で合っているか，意見をうかがいたい");
}

// ===== 6. 論文の型 =====
{
  const s = newSlide();
  title(s, "音声系の論文は，何を新しく持ち込むかで型が分かれる");
  text(s, "確実さ：低〜中", M, 220, 700, 32, { bold: true, color: C.muted });
  [["手法提案", "より良いやり方", "bars"], ["ツール", "研究の道具", "wrench"], ["評価指標・ベンチマーク", "測り方，比べる場", "ruler"]].forEach(([n, d, ic], i) => {
    const y = 300 + i * 175;
    icon[ic](s, M, y, C.grey);
    text(s, n, M + 140, y + 4, 560, 36, { bold: true, color: C.muted });
    text(s, d, M + 140, y + 56, 560, 28, { color: C.muted });
  });
  divider(s, M + 760, 230, 690);
  const rx = M + 830;
  text(s, "確実さ：高", rx, 220, 900, 32, { bold: true, color: C.accent });
  [["データ・コーパス", "まだない種類のデータ", "db"], ["分析・実証", "なぜそうなるか", "magnifier"], ["比較・再評価", "通説が成り立つ範囲", "scale"], ["知覚・聴取実験", "人はどう聞いているか", "headphones"]].forEach(([n, d, ic], i) => {
    const y = 290 + i * 150;
    icon[ic](s, rx, y, C.primary);
    text(s, n, rx + 140, y + 4, 520, 36, { bold: true, color: C.primary });
    text(s, d, rx + 140, y + 56, 520, 28);
    if (i === 1 || i === 2) text(s, "← 卒論", rx + 660, y + 20, 200, 30, { bold: true, color: C.alert });
  });
  cite(s, "研究例は発表者ノートに記載（使う前に原典で確認する）");
  num(s, 6);
  s.addNotes("- 何を新しく持ち込んだかで分けると，この7つ\n- 確実に成果になりやすいのは右の4つ。卒論は分析と比較・再評価の組み合わせ\n- 手法提案は，既存の方法に勝てないと論文にならない\n- 例（要確認）: 手法 Conformer (Gulati, Interspeech 2020), SpecAugment (Park, Interspeech 2019) / データ LibriSpeech (Panayotov, ICASSP 2015), JSUT (Sonobe, 2017), TAPS / ツール Kaldi (Povey, ASRU 2011), ESPnet (Watanabe, Interspeech 2018), WORLD (Morise, IEICE Trans. 2016) / 指標 PESQ (Rix, ICASSP 2001), STOI (Taal, TASLP 2011), SUPERB (Yang, Interspeech 2021) / 分析 Ochiai (TASLP 2024), Pasad (ASRU 2021) / 再評価 Mawalim (Interspeech 2024) / 聴取 Shannon (Science 1995)");
}

// ===== 7. 軸1 =====
{
  const s = newSlide();
  title(s, "軸1：続けるなら，データを集めるか，仕組みを分析するか");
  [["1a", "データを集める", "日本語の喉マイク音声を\n騒音条件つきで収録し評価", "確実さ 高", "要るもの：機材・倫理審査・話者", false],
   ["1b", "仕組みを分析する", "包絡を操作した音で\n認識器ごとの反応を測る", "確実さ 高", "計算機だけで回せる", false],
   ["1c", "手法を提案する", "どの認識器にも効く\n喉マイク用の前処理", "確実さ 低", "柱にはしない", true]].forEach(([id, name, desc, sure, note, dim], i) => {
    const x = xs[i], c = dim ? C.grey : C.primary;
    text(s, id, x, 230, 120, 40, { bold: true, color: dim ? C.muted : C.accent });
    if (i === 0) { icon.mic(s, x + 140, 300, c); path(s, "M 0 30 C 10 0 20 60 30 30 C 40 0 50 60 60 30", x + 270, 330, C.grey, 4); }
    if (i === 1) icon.envelopeEdit(s, x + 140, 300, c);
    if (i === 2) icon.bulb(s, x + 190, 300, c);
    text(s, name, x, 470, colW, 42, { bold: true, color: dim ? C.muted : C.body });
    text(s, desc, x, 545, colW, 32, { color: dim ? C.muted : C.body });
    text(s, sure, x, 680, colW, 32, { bold: true, color: dim ? C.alert : C.primary });
    text(s, note, x, 735, colW, 26, { color: C.muted });
    if (i < 2) divider(s, x + colW + gap / 2, 230, 600);
  });
  rect(s, M, 860, W, 1.5, C.rule);
  text(s, "続ける利点：評価の仕組み（9種の認識器，2つのコーパス，生成モデルの適応）がすでにある", M, 885, W, 30, { color: C.primary });
  num(s, 7);
  s.addNotes("- 1a: 日本語の喉マイク音声を騒音条件つきで集めて評価。卒論の限界（騒音下，機器）にそのまま答えられる。同じようなコーパスが既にあるかは未調査\n- 1b: 卒論で一番面白かった観察（同じ包絡が Whisper には効き Zipformer には逆）の理由を，自分で操作した音で調べる\n- 1c: 手法の提案は柱にしない\n- 続ける一番の利点は，評価の仕組みがもうそろっていること");
}

// ===== 8. 軸2 =====
{
  const s = newSlide();
  title(s, "軸2：別の研究なら，分野より先に論文の型を決める手もある");
  [["2a", "データ論文", "まだない音声を集めて公開し，\n基準となる評価をつける", "db"],
   ["2b", "分析論文", "既存の大きなモデルを，\n自分で作った刺激で調べる", "magnifier"],
   ["2c", "比較・再評価の論文", "多くの手法を比べ直し，\n通説が成り立つ範囲を示す", "scale"]].forEach(([id, name, desc, ic], i) => {
    const x = xs[i];
    text(s, id, x, 230, 120, 40, { bold: true, color: C.accent });
    icon[ic](s, x + 200, 290, C.primary);
    text(s, name, x, 450, colW, 42, { bold: true });
    text(s, desc, x, 525, colW, 32);
    if (i < 2) divider(s, x + colW + gap / 2, 230, 450);
  });
  rect(s, M, 720, W, 1.5, C.rule);
  text(s, "分野はまだ決めていない", M, 750, W, 34, { bold: true, color: C.primary });
  text(s, "卒論で身につけた評価と検定のやり方は，どの型にも使える。立ち上げには半年ほどかかる見込み", M, 810, W, 30, { color: C.muted });
  num(s, 8);
  s.addNotes("- 分野はまだ決めていない。分野より先に，確実な論文の型を決める考え方もある\n- 2a データ，2b 自分で作った刺激で既存モデルを調べる分析，2c 比較と再評価\n- 卒論の評価と検定のやり方（多くの認識器，対照，話者単位の検定）はどの型でも使える\n- 新しい分野の立ち上げには半年ほどかかる見込み");
}

// ===== 9. 比較（2年の時間軸） =====
{
  const s = newSlide();
  title(s, "続けると早く始められ，別の研究にすると問いを選び直せる");
  const tx = M + 300, tw = W - 300, mx = m => tx + tw * m / 24;
  rect(s, tx, 470, tw, 2, C.muted);
  [0, 6, 12, 18, 24].forEach(m => { rect(s, mx(m) - 1, 462, 2, 18, C.muted); text(s, `${m}か月`, mx(m) - 60, 485, 120, 22, { color: C.muted, align: "center" }); });
  text(s, "修士1年", mx(0), 520, mx(12) - mx(0), 26, { color: C.muted, align: "center" });
  text(s, "修士2年", mx(12), 520, mx(24) - mx(12), 26, { color: C.muted, align: "center" });
  text(s, "軸1 続ける", M, 262, 280, 34, { bold: true, color: C.primary });
  rect(s, mx(0), 255, mx(24) - mx(0), 56, C.primary);
  text(s, "研究", mx(0) + 20, 262, 300, 30, { bold: true, color: C.bg });
  text(s, "軸2 別の研究", M, 362, 280, 34, { bold: true, color: C.primary });
  rect(s, mx(0), 355, mx(6) - mx(0), 56, C.grey);
  text(s, "立ち上げ", mx(0) + 20, 362, 300, 30, { bold: true });
  rect(s, mx(6) + 4, 355, mx(24) - mx(6) - 4, 56, C.accent);
  text(s, "研究", mx(6) + 24, 362, 300, 30, { bold: true, color: C.bg });
  const half = (W - 80) / 2, cx2 = M + half + 80;
  divider(s, M + half + 40, 645, 290);
  text(s, "軸1", M, 605, 200, 28, { bold: true, color: C.accent });
  text(s, "軸2", cx2, 605, 200, 28, { bold: true, color: C.accent });
  const pc = (x, plus, minus) => {
    text(s, "＋", x, 655, 50, 36, { bold: true, color: C.primary });
    text(s, plus, x + 60, 657, half - 60, 32);
    text(s, "－", x, 805, 50, 36, { bold: true, color: C.alert });
    text(s, minus, x + 60, 807, half - 60, 32);
  };
  pc(M, "評価の仕組みがある。\n卒論から続く問いがある", "喉マイクは研究者が少なく，\n読む人も少ない");
  pc(cx2, "自分が面白いと思う問いを\n選び直せる", "分野の知識がない状態から\n始める");
  cite(s, "立ち上げの半年は見込みで，分野によって変わる");
  num(s, 9);
  s.addNotes("- 一番の違いは時間。続ければすぐ始められるが，別の研究は立ち上げに半年ほどかかる見込み\n- 一方，別の研究なら，自分が面白いと思う問いを選び直せる\n- 喉マイクは研究者が少なく，読む人も少ないことが気になっている");
}

pptx.writeFile({ fileName: __dirname + "/outlook.pptx" }).then(f => console.log("wrote", f));
