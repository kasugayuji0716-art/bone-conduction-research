// 卒業研究発表のスライド（本編 約7〜8分 ＋ 質疑用の補足）→ thesis_defense.pptx
// DESIGN.md と academic-pptx スキルの規則で作成（白背景・1書体・3色・見出しは結論の1文・1枚1図・カード/色帯なし）
// 本編は短い版の論文（results/paper_asj7_short/main.tex）、補足は9ページ版（results/paper_asj7/main.tex）に沿う
// 数値の出典: 上の2本の表と本文、results/review_response/stats_taps.csv（scripts/88）、
//   results/review_response/envelope_direct/stats_taps.csv（scripts/98）、results/acoustic/report.md・mask_stats.md（scripts/91）
// 作り方: cd results/thesis_defense && NODE_PATH=$(npm root -g) node slides.js
const pptxgen = require("pptxgenjs");
const pptx = new pptxgen();
pptx.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pptx.title = "喉マイク音声の認識には，どんな前処理が効くのか";

const FONT = "Yu Gothic";
const C = { bg: "FFFFFF", primary: "1F4E79", accent: "2E75B6", alert: "C55A11", body: "2D2D2D", muted: "777777", rule: "CCCCCC", grey: "A6A6A6", light: "D9D9D9" };
const M = 0.6, W = 13.333 - 2 * M;
const FIG = __dirname + "/../figures";

const T = (s, t, o) => s.addText(t, { fontFace: FONT, color: C.body, valign: "top", margin: 0, ...o });
const newSlide = () => {
  const s = pptx.addSlide();
  s.background = { color: C.bg };
  s.slideNumber = { x: 12.35, y: 6.95, w: 0.5, h: 0.3, fontFace: FONT, fontSize: 12, color: C.muted, align: "right" };
  return s;
};
const title = (s, t) => T(s, t, { x: M, y: 0.35, w: W, h: 1.05, fontSize: 27, bold: true, color: C.primary, valign: "middle" });
const cite = (s, t) => T(s, t, { x: M, y: 6.85, w: W - 0.7, h: 0.4, fontSize: 12, color: C.muted, valign: "bottom" });
// 箇条書き。要素は文字列、または [文字列 | {b: 強調, c: 色}] の配列
const bullets = (items, base = {}) => items.map((it, i) => {
  const parts = Array.isArray(it) ? it : [it];
  return parts.map((p, j) => ({
    text: typeof p === "string" ? p : p.b,
    options: { ...base, ...(typeof p === "string" ? {} : { bold: true, ...(p.c ? { color: p.c } : {}) }),
               ...(j === 0 ? { bullet: { indent: 20 } } : {}), ...(j === parts.length - 1 && i < items.length - 1 ? { breakLine: true } : {}) },
  }));
}).flat();
const body = (s, items, o = {}) => T(s, bullets(items, { fontSize: o.fontSize || 20 }),
  { x: o.x, y: o.y || 1.6, w: o.w, h: o.h || 5.0, paraSpaceAfter: o.gap || 14, lineSpacingMultiple: 1.1 });
const hdr = (t, o = {}) => ({ text: t, options: { bold: true, color: C.primary, fontSize: 16, border: [{ type: "none" }, { type: "none" }, { pt: 1.5, color: C.primary }, { type: "none" }], ...o } });
const cell = (t, o = {}) => ({ text: t, options: { fontSize: 16, color: C.body, border: [{ type: "none" }, { type: "none" }, { pt: 0.75, color: C.rule }, { type: "none" }], ...o } });
const table = (s, rows, o) => s.addTable(rows, { fontFace: FONT, valign: "middle", margin: [3, 6, 3, 6], ...o });
const f3 = v => (typeof v === "number" ? v.toFixed(3) : v);
const vline = (s, x, y, h) => s.addShape(pptx.ShapeType.line, { x, y, w: 0, h, line: { color: C.rule, width: 1 } });
// 生成×4 からの相対変化（%）の棒グラフ
const relChart = (s, labels, series, o) => s.addChart(pptx.charts.BAR, series.map(([name, values]) => ({ name, labels, values })), {
  x: o.x, y: o.y || 1.55, w: o.w, h: o.h || 5.1, barDir: "col", barGapWidthPct: 55, chartColors: o.colors,
  catAxisLabelFontFace: FONT, catAxisLabelFontSize: 15, catAxisLabelColor: C.body, catAxisLabelPos: "low",
  valAxisMinVal: o.min, valAxisMaxVal: o.max, valAxisMajorUnit: o.unit || 2, valAxisLabelFontSize: 13, valAxisLabelColor: C.muted,
  valAxisLabelFormatCode: "0", valAxisLabelFontFace: FONT,
  valGridLine: { color: "E6E6E6", size: 0.5 }, catGridLine: { style: "none" },
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", dataLabelFontSize: 12, dataLabelColor: C.body, dataLabelFontFace: FONT,
  showLegend: true, legendPos: "t", legendFontFace: FONT, legendFontSize: 15, legendColor: C.body,
  showValAxisTitle: true, valAxisTitle: o.axis || "生成×4 からのCERの変化 [%]", valAxisTitleFontSize: 14, valAxisTitleColor: C.muted, valAxisTitleFontFace: FONT,
});

// ════════════════════════════ 本編 ════════════════════════════

// 1. 表紙
{
  const s = pptx.addSlide();
  s.background = { color: C.bg };
  T(s, "喉マイク音声の認識には，どんな前処理が効くのか", { x: 0.9, y: 1.8, w: 11.5, h: 0.9, fontSize: 36, bold: true, color: C.primary });
  T(s, "事前学習済み生成モデルの適応と Whisper 用音声強調の役割", { x: 0.9, y: 2.75, w: 11.5, h: 0.6, fontSize: 24, color: C.primary });
  T(s, "春日 裕次", { x: 0.9, y: 4.3, w: 11.5, h: 0.5, fontSize: 22, bold: true });
  T(s, "明治大学 総合数理学部 先端メディアサイエンス学科", { x: 0.9, y: 4.85, w: 11.5, h: 0.5, fontSize: 18, color: C.muted });
  T(s, "卒業研究発表", { x: 0.9, y: 5.35, w: 11.5, h: 0.5, fontSize: 18, color: C.muted });
  s.addNotes("【台本】（約10秒）\n春日です。喉マイク音声の認識に、どんな前処理が効くのかを調べました。");
}

// 2. 背景: 喉マイクの問題
{
  const s = newSlide();
  title(s, "喉マイクは騒音に強いが，そのまま認識すると誤りが気導マイクの2.5〜3.5倍になる");
  const labels = ["Whisper-small", "Whisper-turbo", "Qwen3-ASR"];
  s.addChart(pptx.charts.BAR, [
    { name: "喉マイク", labels, values: [0.447, 0.257, 0.243] },
    { name: "気導マイク（同じ発話）", labels, values: [0.126, 0.103, 0.072] },
  ], {
    x: M, y: 1.55, w: 7.2, h: 5.1, barDir: "col", barGapWidthPct: 60, chartColors: [C.alert, C.grey],
    catAxisLabelFontFace: FONT, catAxisLabelFontSize: 15, catAxisLabelColor: C.body,
    valAxisMinVal: 0, valAxisMaxVal: 0.5, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", valAxisLabelFontSize: 13, valAxisLabelColor: C.muted,
    valGridLine: { color: "E6E6E6", size: 0.5 }, catGridLine: { style: "none" },
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 13, dataLabelColor: C.body,
    showLegend: true, legendPos: "t", legendFontFace: FONT, legendFontSize: 15, legendColor: C.body,
    showValAxisTitle: true, valAxisTitle: "文字誤り率（CER）", valAxisTitleFontSize: 14, valAxisTitleColor: C.muted,
  });
  body(s, [
    ["首に当てて", { b: "皮膚の振動" }, "を拾う"],
    ["周りの騒音を拾いにくい"],
    ["振動が首を伝わる間に", { b: "高域が弱まる" }],
    ["そのまま認識すると誤りが", { b: "2.5〜3.5倍", c: C.alert }],
  ], { x: M + 7.7, w: W - 7.7, y: 1.75 });
  cite(s, "TAPS test（韓国語，10話者・1,000発話）。TAPS の喉マイクは 8 kHz で収録 [1]");
  s.addNotes("【台本】（約35秒）\n喉マイクは、首に当てて皮膚の振動を拾うマイクです。口から空気を伝わる音を拾う普通のマイク、気導マイクと比べて、周りの騒音を拾いにくいという特性があります。\nただ、振動が首の組織を伝わる間に高い周波数が弱まるので、こもった音になります。韓国語の喉マイクと気導マイクを同時に収録した TAPS というデータで、Whisper にそのまま入れると、誤り率は 0.447 で、同じ発話の気導マイクの 3 倍以上になります。ほかの認識器でも 2.5 倍から 3.5 倍です。\n\n【質問されたら】データの詳細 → 補足「データ」。8 kHz 収録なので 4 kHz 以上は最初から無い");
}

// 3. 先行研究と課題
{
  const s = newSlide();
  title(s, "前処理は認識を悪化させることがあり，どの認識器で効くかは分かっていない");
  const lw = 6.4;
  T(s, "分かっていること", { x: M, y: 1.6, w: lw, h: 0.45, fontSize: 21, bold: true, color: C.primary });
  body(s, [
    ["音声強調は品質を上げても，", { b: "認識を悪化させうる" }, " [2]"],
    ["喉マイクでも，汎用の帯域拡張や声質変換は悪化 [3]"],
    ["生成型の復元モデルを喉マイクで追加学習すると，", { b: "1種の音素認識器" }, "で誤りが減った [4]"],
  ], { x: M, y: 2.2, w: lw, h: 4.4 });
  vline(s, M + 6.75, 1.7, 4.8);
  const rx = M + 7.1, rw = W - 7.1;
  T(s, "分かっていないこと", { x: rx, y: 1.6, w: rw, h: 0.45, fontSize: 21, bold: true, color: C.primary });
  body(s, [
    ["入力の特徴量や学習方法が違う認識器でも効くか"],
    ["認識の損失で学習した強調と組み合わせると，何が加わるか"],
  ], { x: rx, y: 2.2, w: rw, h: 4.4 });
  cite(s, "[2] Ochiai et al., IEEE/ACM TASLP 2024　[3] 山中 他, 音講論 2026 秋　[4] Hauret et al., WASPAA 2025");
  s.addNotes("【台本】（約35秒）\n認識の前に音声を変換する処理を、ここでは前処理と呼びます。代表は音声強調ですが、信号の品質を上げても、処理の歪みのせいで認識を悪化させることが知られています。喉マイクでも、汎用の帯域拡張や声質変換は誤りを増やしたと報告されています。\n一方、Hauret らは、事前学習済みの生成型の音声復元モデルを喉マイクで追加学習し、誤りが減ったと報告しました。ただし評価は 1 種類の音素認識器だけです。認識器の作りが違っても効くのか、認識の損失で学習した強調と組み合わせると何が加わるのかは、分かっていません。\n\n【質問されたら】先行研究との違い → 補足「位置づけ」");
}

// 4. 目的
{
  const s = newSlide();
  title(s, "本研究では，次の3つを調べる");
  const qs = [
    ["1", "喉マイク音声に対して，前処理が認識を助ける条件"],
    ["2", "認識の損失で学習した音声強調を，生成モデルの出力に混ぜたときに加わる改善"],
    ["3", "その改善が，スペクトルの大まかな形と細かい凹凸のどちらから来るか"],
  ];
  qs.forEach(([n, q], i) => {
    const y = 1.85 + i * 1.35;
    T(s, n, { x: M + 0.2, y, w: 0.7, h: 0.8, fontSize: 40, bold: true, color: C.accent, valign: "middle" });
    T(s, q, { x: M + 1.1, y, w: W - 1.4, h: 0.8, fontSize: 24, valign: "middle" });
  });
  cite(s, "評価: 9種の認識器（TAPS，韓国語）と7種の認識器（VibraVox，仏語）");
  s.addNotes("【台本】（約25秒）\nそこで、3 つのことを調べました。1 つ目は、喉マイク音声に対して前処理が認識を助ける条件です。2 つ目は、認識の損失で学習した音声強調を生成モデルの出力に混ぜたときに、何が加わるかです。3 つ目は、その改善がスペクトルの大まかな形と細かい凹凸のどちらから来るかです。評価には、作りの違う 9 種類の認識器を使い、仏語の別のデータでも繰り返しました。");
}

// 5. 方法
{
  const s = newSlide();
  title(s, "喉マイク音声を2つの前処理に通し，振幅を混ぜてから認識する");
  // 図（枠線だけの箱と矢印）
  const box = (x, y, w, h, head, sub, col) => {
    s.addShape(pptx.ShapeType.rect, { x, y, w, h, fill: { color: C.bg }, line: { color: col, width: 1.5 } });
    T(s, [{ text: head, options: { bold: true, color: col, fontSize: 19, breakLine: true } }, { text: sub, options: { fontSize: 15, color: C.body } }],
      { x: x + 0.15, y: y + 0.12, w: w - 0.3, h: h - 0.24, align: "center", valign: "middle", lineSpacingMultiple: 1.05 });
  };
  const arrow = (x1, y1, x2, y2) => s.addShape(pptx.ShapeType.line, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1),
    flipV: y2 < y1, line: { color: C.muted, width: 1.5, endArrowType: "triangle" } });
  T(s, "喉マイク\n音声", { x: M, y: 3.45, w: 1.2, h: 0.9, fontSize: 18, bold: true, align: "center", valign: "middle" });
  box(2.3, 1.7, 3.6, 1.55, "生成モデル", "対データで適応\n4回生成して振幅を平均", C.primary);
  box(2.3, 4.55, 3.6, 1.55, "Whisper 用の強調", "Whisper-small の\n損失で学習（CE-SE）", C.accent);
  box(6.6, 3.0, 1.9, 1.8, "振幅の融合", "半々で平均\n位相は生成側", C.primary);
  T(s, "認識器\n9種", { x: 9.0, y: 3.45, w: 1.1, h: 0.9, fontSize: 18, bold: true, align: "center", valign: "middle" });
  arrow(1.8, 3.6, 2.3, 2.5); arrow(1.8, 4.2, 2.3, 5.3);
  arrow(5.9, 2.5, 6.6, 3.5); arrow(5.9, 5.3, 6.6, 4.3); arrow(8.5, 3.9, 9.0, 3.9);
  T(s, "生成×4", { x: 5.85, y: 2.1, w: 1.0, h: 0.35, fontSize: 14, color: C.muted });
  body(s, [
    [{ b: "生成モデル" }, "：NVIDIA 公開，4.3億パラメータ [5]"],
    [{ b: "CE-SE" }, "：TAPS 公開の強調器 [6] を初期値に追加学習"],
    ["どちらも気導マイク音声を目標にする"],
  ], { x: 10.3, w: W - 9.7, y: 1.75, fontSize: 18 });
  cite(s, "[5] Ku et al., ICASSP 2025　[6] Kim & Seo, Interspeech 2021。融合: Y = {(1−w)|G| + w|C|} exp(j∠G)，w = 0.5");
  s.addNotes("【台本】（約50秒）\n方法です。喉マイク音声を 2 つの前処理に通します。\n上は NVIDIA が公開している生成型の音声復元モデルで、パラメータは 4.3 億です。喉マイクと気導マイクを同時に収録した対データで追加学習し、これを適応と呼びます。生成結果は乱数で変わるので、4 回生成して振幅を平均します。これを生成×4 と呼びます。\n下は TAPS で公開されている音声強調器を、Whisper-small の交差エントロピー損失で追加学習したもので、CE-SE と呼びます。\n最後に 2 つの出力の振幅を半分ずつ平均し、位相は生成モデルのものを使います。これを融合と呼びます。\n\n【質問されたら】学習の設定、λ と w の選び方 → 補足「学習の設定」「λ と w」");
}

// 6. 評価
{
  const s = newSlide();
  title(s, "評価は作りの違う9種の認識器で行い，話者単位で検定する");
  const rows = [
    ["Whisper 系", "Whisper-small*，base，medium，large-v3-turbo", "対数メル"],
    ["", "FT Whisper（喉マイクで追加学習した small）", "対数メル"],
    ["", "Qwen3-ASR-1.7B", "対数メル"],
    ["系統の異なる認識器", "XLSR，MMS-1B（CTC）", "波形"],
    ["", "Zipformer（transducer）", "fbank"],
  ];
  table(s, [[hdr("グループ"), hdr("認識器"), hdr("入力")],
    ...rows.map((r, i) => [cell(r[0], { bold: true, color: i >= 3 ? C.accent : C.primary }), cell(r[1]), cell(r[2])])],
    { x: M, y: 1.6, w: 8.6, colW: [2.4, 4.9, 1.3], rowH: 0.6 });
  body(s, [
    ["損失と設定の選択は", { b: "Whisper-small だけ" }],
    ["CER：句読点を除き，発話ごとに 1.0 で打ち切って平均"],
    ["検定：話者ごとの平均 CER で Wilcoxon，Holm 補正"],
  ], { x: M + 9.0, w: W - 9.0, y: 1.7, fontSize: 18 });
  cite(s, "*: 損失・選択に使用。TAPS test の 10 話者は学習と重ならない。10 話者では補正後の p の最小値は 0.018");
  s.addNotes("【台本】（約35秒）\n評価には 9 種類の認識器を使いました。上の 6 種は Whisper と同じ対数メルを入力にするもので、Whisper 系と呼びます。喉マイクで追加学習した FT Whisper も入れています。下の 3 種は、波形や fbank を入力にする、作りの違う認識器です。\n損失の計算と設定の選択には Whisper-small だけを使い、残りの 8 種は評価だけに使っています。誤り率は句読点を除いた文字誤り率で、検定は話者ごとの平均で行いました。\n\n【質問されたら】各認識器の詳細 → 補足「認識器」。検定の詳細 → 補足「CER と検定」");
}

// 7. 結果1: 9種すべてで改善
{
  const s = newSlide();
  title(s, "適応した生成モデルは，9種すべての認識器で誤りを減らした");
  const rows = [
    ["Whisper-small*", 0.447, 0.230, 0.169, 0.163], ["Whisper-base", 0.655, 0.273, 0.205, 0.201], ["Whisper-medium", 0.337, 0.196, 0.150, 0.144],
    ["Whisper-turbo", 0.257, 0.170, 0.131, 0.125], ["FT Whisper", 0.138, 0.146, 0.100, 0.092], ["Qwen3-ASR", 0.243, 0.136, 0.097, 0.094],
    ["XLSR", 0.584, 0.222, 0.161, 0.163], ["MMS-1B", 0.497, 0.350, 0.284, 0.285], ["Zipformer", 0.997, 0.542, 0.433, 0.483],
  ];
  table(s, [[hdr("認識器"), hdr("処理なし", { align: "center" }), hdr("従来の強調", { align: "center" }), hdr("生成×4", { align: "center" }), hdr("融合", { align: "center" })],
    ...rows.map((r, i) => [cell(r[0], i >= 6 ? { color: C.accent } : i === 4 ? { bold: true } : {}),
      ...r.slice(1).map((v, j) => cell(f3(v), { align: "center",
        ...(j === 2 ? { bold: true, color: C.primary } : {}),
        ...(i === 4 && j === 1 ? { bold: true, color: C.alert } : {}) }))])],
    { x: M, y: 1.5, w: 8.4, colW: [2.6, 1.45, 1.45, 1.45, 1.45], rowH: 0.48 });
  body(s, [
    ["生成×4 は", { b: "9種すべて" }, "で従来の強調より低い"],
    ["FT Whisper では従来の強調が", { b: "悪化", c: C.alert }, "（0.138→0.146）"],
    ["生成×4 なら FT Whisper も 0.100"],
  ], { x: M + 8.8, w: W - 8.8, y: 1.7, fontSize: 19 });
  cite(s, "TAPS test の CER。従来の強調 = TAPS 公開の SE-Conformer（TAPS SE）。下の 3 行が系統の異なる認識器。*: 損失・選択に使用");
  s.addNotes("【台本】（約45秒）\n1 つ目の問いの結果です。左から、処理なし、TAPS が公開している従来の音声強調、生成×4、融合です。\n生成×4 は、作りの違う認識器も含めた 9 種すべてで、従来の強調より誤りを減らしました。\n特に見てほしいのは、喉マイクで追加学習した FT Whisper の行です。従来の強調を通すと、0.138 から 0.146 に悪化しました。先行研究の、強調が認識を悪化させうるという報告と同じ向きです。一方、生成×4 では 0.100 まで下がりました。\n\n【質問されたら】気導マイクとの比較、CE-SE 単体 → 補足「全条件の CER」「CE-SE 単体」。1 回の生成でも従来の強調より 15〜24% 低い");
}

// 8. 結果1: 対照
{
  const s = newSlide();
  title(s, "事前学習か，対象の喉マイクでの適応が欠けると，処理なしより悪化した");
  const labels = ["事前学習＋TAPSで適応", "処理なし", "乱数初期値から学習", "VibraVoxで適応したまま"];
  s.addChart(pptx.charts.BAR, [{ name: "CER", labels, values: [0.180, 0.447, 0.551, 0.628] }], {
    x: M, y: 1.5, w: 7.8, h: 5.1, barDir: "bar", barGapWidthPct: 45, chartColors: [C.primary, C.grey, C.alert, C.alert],
    catAxisLabelFontFace: FONT, catAxisLabelFontSize: 15, catAxisLabelColor: C.body, catAxisOrientation: "maxMin",
    valAxisMinVal: 0, valAxisMaxVal: 0.7, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", valAxisLabelFontSize: 13, valAxisLabelColor: C.muted,
    valGridLine: { color: "E6E6E6", size: 0.5 }, catGridLine: { style: "none" },
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 14, dataLabelColor: C.body,
    showLegend: false, showValAxisTitle: true, valAxisTitle: "CER（Whisper-small，1回の生成）", valAxisTitleFontSize: 14, valAxisTitleColor: C.muted,
  });
  body(s, [
    ["乱数初期値：同じ構造・同じ2万回の更新"],
    ["別の喉マイク（仏語）で適応したモデルはそのままでは使えない"],
    ["事前学習ありで適応しない条件は", { b: "未評価" }],
  ], { x: M + 8.3, w: W - 8.3, y: 1.7, fontSize: 19 });
  cite(s, "TAPS test，Whisper-small。比較をそろえるため，生成×4 ではなく 1 回の生成の値");
  s.addNotes("【台本】（約35秒）\nでは、何があれば効くのか。対照を 2 つ置きました。\n同じ構造のモデルを、事前学習なしで、同じ回数だけ学習すると、誤り率は 0.551 で、処理なしより悪くなりました。また、仏語の別の喉マイクで適応したモデルを、そのまま TAPS に使うと 0.628 でした。\n事前学習済みのモデルを、対象の喉マイクで適応したときだけ、大きく下がりました。ただし、事前学習ありで適応しない条件は評価していないので、両方が必要とまでは言えません。");
}

// 9. 結果2: CE-SE との融合の上乗せ
{
  const s = newSlide();
  title(s, "Whisper の損失で学習した強調を混ぜると，Whisper 系でさらに誤りが減った");
  relChart(s, ["small*", "medium", "turbo", "FT", "Qwen3"], [
    ["+従来の強調", [1.84, -0.46, -0.90, -0.72, 2.43]],
    ["+再構成だけ（λ=0）", [2.28, 0.11, -1.48, -1.74, 3.11]],
    ["+SSL-MSE", [-0.61, -2.54, -2.62, -5.53, -0.42]],
    ["+CE-SE（融合）", [-3.13, -4.60, -4.87, -8.00, -3.25]],
  ], { x: M, w: 8.3, min: -10, max: 4, colors: [C.light, C.grey, C.accent, C.primary] });
  body(s, [
    ["CE-SE との融合：Whisper 系 6 種で", { b: "1.8〜8.0% 減" }],
    ["small・medium・turbo・FT は", { b: "3回の学習すべて" }, "で有意"],
    ["CE 損失なしの強調では改善と悪化が混在"],
    ["SSL-MSE でも turbo・FT は有意 → CE は必須ではない"],
  ], { x: M + 8.7, w: W - 8.7, y: 1.6, fontSize: 18, gap: 12 });
  cite(s, "TAPS test，元の学習。どれも生成×4 と同じ方法で振幅を融合。Qwen3 と base は有意でない（base は本文のみ）");
  s.addNotes("【台本】（約50秒）\n2 つ目の問いです。生成×4 に、どの強調を混ぜると誤りが減るかを比べました。縦軸は生成×4 からの変化で、下に行くほど良くなります。\n一番右の濃い棒が CE-SE との融合で、Whisper 系では 1.8 から 8.0% 減りました。small、medium、turbo、FT Whisper では、学習を 3 回やり直しても毎回有意でした。\n一方、灰色の、認識の損失を使わずに学習した強調を混ぜても、改善と悪化が混在しました。つまり、単に 2 つの出力を平均した効果ではありません。\nただし、自己教師あり学習の表現を合わせる SSL-MSE でも、turbo と FT Whisper では有意に下がったので、CE 損失が必須とまでは言えません。\n\n【質問されたら】3 回の学習 → 補足「学習のばらつき」。対照どうしの直接比較 → 補足「融合の対照」");
}

// 10. 結果3: 包絡
{
  const s = newSlide();
  title(s, "上乗せの多くは，フレームごとに変わるスペクトルの大まかな形（包絡）から来る");
  relChart(s, ["small*", "medium", "turbo", "FT"], [
    ["発話別EQ", [0.94, 0.24, 0.23, 0.07]],
    ["細部だけ", [0.14, 0.41, 0.28, -1.09]],
    ["包絡だけ", [-1.59, -2.98, -4.33, -3.88]],
    ["融合", [-3.13, -4.60, -4.87, -8.00]],
  ], { x: M, w: 8.3, min: -10, max: 2, colors: [C.light, C.grey, C.accent, C.primary] });
  body(s, [
    ["D = 融合 − 生成×4（対数振幅）の一部だけを足す"],
    ["発話ごとの固定の補正（EQ）と細部では", { b: "戻らない" }],
    ["包絡だけで上乗せの", { b: "約5〜9割" }, "（medium・turbo・FT）"],
    ["包絡は EQ より 4 種で有意に良い。細部より良いのは medium・turbo"],
  ], { x: M + 8.7, w: W - 8.7, y: 1.6, fontSize: 18, gap: 12 });
  cite(s, "包絡: D をケプストラムの低次（0〜29点）に限ったもの。細部: 残り。どれも元の学習の TAPS test");
  s.addNotes("【台本】（約55秒）\n3 つ目の問いです。融合で生成×4 から変わった分、つまり対数振幅の差を D として、その一部だけを生成×4 に足しました。\n薄い灰色は、D を発話の中で時間平均したもので、発話ごとの固定のイコライザに当たります。灰色は、スペクトルの細かい凹凸だけ。青は、フレームごとの大まかな形、つまり包絡だけです。\n固定のイコライザと細部だけでは、ほとんど戻りませんでした。包絡だけを足すと、medium、turbo、FT Whisper で、融合の上乗せの 5 割から 9 割が戻りました。\n包絡を他と直接比べても、固定のイコライザよりは 4 種で有意に良く、細部より良いのは medium と turbo でした。上乗せの多くは、時間とともに動く包絡の変化から来ていると考えています。\n\n【質問されたら】D と包絡の定義 → 補足「D と包絡」。直接比較 → 補足「包絡の直接比較」。40 dB → 補足「無音の閾値」。どの特徴が効いているか → 補足「音響特徴量」（相関はほぼない）");
}

// 11. Zipformer では逆
{
  const s = newSlide();
  title(s, "同じ包絡の成分は，系統の異なる Zipformer では誤りを増やした");
  s.addChart(pptx.charts.BAR, [{ name: "Zipformer", labels: ["発話別EQ", "細部だけ", "包絡だけ", "融合"], values: [-3.56, 2.56, 17.73, 11.65] }], {
    x: M, y: 1.55, w: 7.6, h: 5.1, barDir: "col", barGapWidthPct: 60, chartColors: [C.grey, C.grey, C.alert, C.alert],
    catAxisLabelFontFace: FONT, catAxisLabelFontSize: 15, catAxisLabelColor: C.body, catAxisLabelPos: "low",
    valAxisMinVal: -6, valAxisMaxVal: 20, valAxisMajorUnit: 5, valAxisLabelFormatCode: "0", valAxisLabelFontSize: 13, valAxisLabelColor: C.muted,
    valGridLine: { color: "E6E6E6", size: 0.5 }, catGridLine: { style: "none" },
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "+0.0;-0.0", dataLabelFontSize: 14, dataLabelColor: C.body,
    showLegend: false, showValAxisTitle: true, valAxisTitle: "生成×4 からのCERの変化 [%]", valAxisTitleFontSize: 14, valAxisTitleColor: C.muted,
  });
  body(s, [
    ["Whisper 系と", { b: "逆向き", c: C.alert }],
    ["固定の補正（EQ）なら少し改善"],
    ["学習し直した2回では，融合の悪化は +1.2%，+1.6% で有意でない"],
    ["→ 主張は Zipformer・元の学習に限る"],
  ], { x: M + 8.1, w: W - 8.1, y: 1.7, fontSize: 19 });
  cite(s, "TAPS test，元の学習。Zipformer は韓国語の自発音声 KsponSpeech で学習された公開モデル（fbank 入力）");
  s.addNotes("【台本】（約35秒）\nただし、同じ包絡の成分は、作りの違う Zipformer では逆に働きました。包絡だけを足すと 17.7%、融合では 11.7% 誤りが増えています。固定のイコライザなら少し良くなりました。\nWhisper に合わせた包絡の変化が、別の作りの認識器には合わない、ということだと考えています。ただし、学習をやり直した 2 回では、Zipformer の悪化は 1〜2% で有意ではなかったので、この主張は元の学習の Zipformer に限っています。");
}

// 12. VibraVox
{
  const s = newSlide();
  title(s, "仏語の別の喉マイク（VibraVox）でも，適応し直せば7種すべてで誤りが70〜82%減った");
  const rows = [
    ["Whisper-small", 0.422, 0.559, 0.087, 0.079], ["Whisper-base", 0.536, 0.594, 0.123, 0.119], ["Whisper-medium", 0.366, 0.542, 0.067, 0.059],
    ["Whisper-turbo", 0.269, 0.497, 0.053, 0.045], ["Qwen3-ASR", 0.242, 0.454, 0.046, 0.041], ["XLSR（仏語）", 0.275, "--", 0.063, 0.058], ["MMS-1B（仏語）", 0.258, "--", 0.076, 0.067],
  ];
  table(s, [[hdr("認識器"), hdr("処理なし", { align: "center" }), hdr("TAPSで\n適応したまま", { align: "center" }), hdr("適応後\n生成×4", { align: "center" }), hdr("適応後\n融合", { align: "center" })],
    ...rows.map((r, i) => [cell(r[0], i >= 5 ? { color: C.accent } : {}),
      ...r.slice(1).map((v, j) => cell(f3(v), { align: "center", ...(j === 1 && v !== "--" ? { color: C.alert } : {}), ...(j === 3 ? { bold: true, color: C.primary } : {}) }))])],
    { x: M, y: 1.55, w: 8.6, colW: [2.6, 1.45, 1.65, 1.45, 1.45], rowH: 0.55 });
  body(s, [
    ["他のデータで適応したままでは", { b: "悪化", c: C.alert }],
    ["適応し直すと生成×4 で", { b: "70〜82% 減" }],
    ["融合はさらに 3〜15%。base 以外は有意"],
    ["TAPS と違い，XLSR と MMS も改善"],
  ], { x: M + 9.0, w: W - 9.0, y: 1.7, fontSize: 19 });
  cite(s, "VibraVox speech_clean test（21話者・3,064発話）[7]。λ，w，N は TAPS の値に固定。--: 未評価");
  s.addNotes("【台本】（約40秒）\n最後に、仏語の別の喉マイクのデータ、VibraVox で同じ手順を繰り返しました。\nTAPS で適応した生成モデルをそのまま使うと、どの認識器でも処理なしより悪化しました。一方、VibraVox の対データで適応し直すと、生成×4 で誤りが 70〜82% 減り、融合でさらに減りました。TAPS と違い、ここでは作りの違う XLSR と MMS も融合で改善しています。\nつまり、作り方は別のデータでも再現しますが、モデルは喉マイクごとに適応し直す必要があります。\n\n【質問されたら】VibraVox の詳細、少ない対データでの適応 → 補足「VibraVox の全条件」「少ない対データ」");
}

// 13. まとめ
{
  const s = newSlide();
  title(s, "まとめ：適応した生成モデルが土台で，Whisper 用の強調は包絡を通して上乗せする");
  const lw = 6.6;
  T(s, "分かったこと", { x: M, y: 1.55, w: lw, h: 0.45, fontSize: 21, bold: true, color: C.primary });
  body(s, [
    ["1. 事前学習済み生成モデルを対象の喉マイクで適応すると，", { b: "9種すべて" }, "で誤りが減る"],
    ["2. Whisper の損失で学習した強調を混ぜると，Whisper 系で", { b: "さらに 1.8〜8.0%" }],
    ["3. その多くは", { b: "フレームごとの包絡" }, "から。Zipformer には逆に働く"],
  ], { x: M, y: 2.1, w: lw, h: 4.4, fontSize: 19 });
  vline(s, M + 6.95, 1.65, 4.8);
  const rx = M + 7.3, rw = W - 7.3;
  T(s, "限界と今後", { x: rx, y: 1.55, w: rw, h: 0.45, fontSize: 21, bold: true, color: C.primary });
  body(s, [
    ["喉マイクごとに対データでの適応が必要"],
    ["騒音下では未評価"],
    ["生成に約 4.1 秒（約 9 秒の発話 1 つ）"],
    ["TAPS 上の分析は探索的"],
  ], { x: rx, y: 2.1, w: rw, h: 4.4, fontSize: 19 });
  cite(s, "春日 裕次（明治大学 総合数理学部）");
  s.addNotes("【台本】（約35秒）\nまとめです。1 つ目、事前学習済みの生成モデルを対象の喉マイクで適応すると、作りの違う 9 種すべての認識器で誤りが減りました。2 つ目、Whisper の損失で学習した強調を混ぜると、Whisper 系でさらに 1.8〜8.0% 減りました。3 つ目、その上乗せの多くはフレームごとの包絡の変化から来ており、作りの違う Zipformer には逆に働きました。\n限界として、喉マイクごとに対データでの適応が必要なこと、騒音下では評価していないこと、生成に時間がかかることがあります。以上です。");
}

// ════════════════════════════ 補足（質疑用） ════════════════════════════

// 区切り
{
  const s = newSlide();
  T(s, "補足資料", { x: 0.9, y: 2.6, w: 11.5, h: 0.9, fontSize: 36, bold: true, color: C.primary });
  T(s, "参考文献 / データと設定 / 主結果の詳細 / 上乗せの分析 / 9ページ版の補足分析 / VibraVox / 位置づけ", { x: 0.9, y: 3.6, w: 11.5, h: 0.6, fontSize: 18, color: C.muted });
  s.addNotes("ここから下は質疑用。番号で呼び出す。");
}

// 参考文献
{
  const s = newSlide();
  title(s, "参考文献");
  const refs = [
    "[1] Y. Kim, Y. Song, Y. Chung, “Throat and Acoustic Paired Speech Dataset for Deep Learning-Based Speech Enhancement,” Scientific Data, 13, 911, 2026.",
    "[2] T. Ochiai et al., “Rethinking Processing Distortions: Disentangling the Impact of Speech Enhancement Errors on Speech Recognition Performance,” IEEE/ACM TASLP, 32, 2024.",
    "[3] 山中 涼雅 他, “Zero-shot音声変換を用いた咽喉マイク音声の気導音復元に関する初期検討,” 日本音響学会 2026年秋季研究発表会講演論文集, 2026.",
    "[4] J. Hauret, T. Joubaud, É. Bavu, “Real-Time Speech Enhancement in Noise for Throat Microphone Using Neural Audio Codec,” Proc. WASPAA, 2025.",
    "[5] P.-J. Ku et al., “Generative Speech Foundation Model Pretraining for High-Quality Speech Extraction and Restoration,” Proc. ICASSP, 2025.",
    "[6] E. Kim, H. Seo, “SE-Conformer: Time-Domain Speech Enhancement Using Conformer,” Proc. Interspeech, 2021.",
    "[7] J. Hauret et al., “Vibravox: A Dataset of French Speech Captured with Body-Conduction Audio Sensors,” Speech Communication, 172, 2025.",
    "[8] A. Radford et al., “Robust Speech Recognition via Large-Scale Weak Supervision,” Proc. ICML, 2023.",
    "[9] Y. Dissen et al., “Enhanced ASR Robustness to Packet Loss with a Front-End Adaptation Network,” Proc. Interspeech, 2024.",
    "[10] H. Shi et al., “Diffusion-Based Speech Enhancement with Joint Generative and Predictive Decoders,” Proc. ICASSP, 2024.",
    "[11] H. Sato et al., “Generic Speech Enhancement with Self-Supervised Representation Space Loss,” Frontiers in Signal Processing, 2025.",
    "[12] S. Chen et al., “WavLM,” IEEE JSTSP, 2022.　[13] Y. Lipman et al., “Flow Matching for Generative Modeling,” Proc. ICLR, 2023.",
    "[14] V. Pratap et al., “Scaling Speech Technology to 1,000+ Languages,” JMLR, 2024.　[15] Z. Yao et al., “Zipformer,” Proc. ICLR, 2024.",
    "[16] X. Shi et al., “Qwen3-ASR Technical Report,” 2026.　[17] A. Conneau et al., “Unsupervised Cross-Lingual Representation Learning for Speech Recognition,” Proc. Interspeech, 2021.",
  ];
  T(s, refs.map((r, i) => ({ text: r, options: { breakLine: i < refs.length - 1 } })), { x: M, y: 1.45, w: W, h: 5.4, fontSize: 12, paraSpaceAfter: 4, lineSpacingMultiple: 1.0 });
  s.addNotes("書誌情報は results/paper_asj7/refs.bib から。");
}

// データ
{
  const s = newSlide();
  title(s, "データ：どちらも喉マイクと気導マイクの同時収録で，test の話者は学習と重ならない");
  table(s, [[hdr(""), hdr("TAPS [1]"), hdr("VibraVox [7]")],
    ...[["言語・内容", "韓国語の読み上げ（ニュース文・日常文）", "仏語の読み上げ（speech_clean）"],
      ["喉マイク", "加速度センサ，8 kHz 収録", "喉マイク（体表の複数センサの1つ）"],
      ["train", "40 話者・4,000 対（約10.2時間）", "20,981 対（約26時間）"],
      ["dev", "10 話者・1,000 発話", "2,523 発話"],
      ["test", "10 話者・1,000 発話（約2.6時間）", "21 話者・3,064 発話"],
      ["処理", "すべて 16 kHz で扱う", "CER は小文字化も行う"]].map(r => [cell(r[0], { bold: true, color: C.primary }), cell(r[1]), cell(r[2])])],
    { x: M, y: 1.6, w: W, colW: [2.0, 5.4, 4.7], rowH: 0.6 });
  cite(s, "TAPS は各話者 100 発話，平均約 9 秒。8 kHz 収録のため 4 kHz 以上は最初から無い");
  s.addNotes("【質問されたら】\n・TAPS の喉マイクは加速度センサで 8 kHz 収録、16 kHz にアップサンプリングして配布。4 kHz 以上は欠落ではなく最初から不在\n・TAPS test の 10 話者：p00, p02, p04, p21, p24, p26, p32, p38, p41, p56");
}

// 学習の設定
{
  const s = newSlide();
  title(s, "学習の設定：生成モデルは2万回更新，CE-SE は dev の損失で打ち切る");
  table(s, [[hdr("項目"), hdr("生成モデルの適応"), hdr("CE-SE の学習")],
    ...[["データ", "train セット 4,000 対", "同左，15 秒超は除く"],
      ["バッチ", "6.14 秒の切り出し 8 個", "4 発話"],
      ["学習率", "1e-4", "3e-4"],
      ["学習の長さ", "2 万回更新", "最大 50 エポック"],
      ["モデルの選択", "最終ステップ", "dev 損失が最小"],
      ["打ち切り", "なし", "5 エポック改善なしで停止"],
      ["損失", "flow matching [13]（ASR の損失は使わない）", "L1 波形 + 多重解像度 STFT + λ × Whisper-small の CE"]].map(r => [cell(r[0], { bold: true, color: C.primary }), cell(r[1]), cell(r[2])])],
    { x: M, y: 1.6, w: W, colW: [2.0, 4.6, 5.5], rowH: 0.58 });
  cite(s, "生成: Euler 法 20 ステップ，N = 4 サンプルの振幅を平均（位相は 1 つ目）。Whisper-small は凍結し，勾配だけを SE に伝える");
  s.addNotes("【質問されたら】\n・生成モデル：NVIDIA の sr_ssl_flowmatching_16k_430m（Ku et al.）。複素 STFT 上の 24 層 Transformer、英語約 6 万時間でマスク区間の復元により事前学習。RTX PRO 6000 で 2 万回更新に約 3.5 時間\n・CE-SE：TAPS 公開の SE-Conformer（約 1,210 万パラメータ）が初期値。Whisper と同じ対数メルを微分可能に計算し、正解トークンを教師強制で与えて CE を求める");
}

// λ と w
{
  const s = newSlide();
  title(s, "λ と w は Whisper-small の dev セットの CER だけで選んだ");
  table(s, [[hdr("λ（CE-SE 単体）"), hdr("dev CER", { align: "center" })],
    ...[["TAPS SE（追加学習なし）", 0.265], ["λ = 0", 0.265], ["λ = 1", 0.244], ["λ = 2", 0.231], ["λ = 5", 0.232], ["λ = 10（採用）", 0.227]]
      .map((r, i) => [cell(r[0], i === 5 ? { bold: true, color: C.primary } : {}), cell(f3(r[1]), { align: "center", ...(i === 5 ? { bold: true, color: C.primary } : {}) })])],
    { x: M, y: 1.6, w: 5.6, colW: [3.8, 1.8], rowH: 0.55 });
  table(s, [[hdr("w（融合の CE-SE 側）"), hdr("dev CER", { align: "center" })],
    ...[["w = 0.25", 0.202], ["w = 0.5（採用）", 0.196], ["w = 0.75", 0.198]]
      .map((r, i) => [cell(r[0], i === 1 ? { bold: true, color: C.primary } : {}), cell(f3(r[1]), { align: "center", ...(i === 1 ? { bold: true, color: C.primary } : {}) })])],
    { x: M + 6.4, y: 1.6, w: 5.6, colW: [3.8, 1.8], rowH: 0.55 });
  cite(s, "λ の候補は {0, 0.1, 0.5, 1, 2, 5, 10}（表は一部）。λ = 2〜10 は dev でほぼ横ばい。VibraVox でも λ，w，N は TAPS の値に固定");
  s.addNotes("【質問されたら】\n・λ=0 は TAPS SE から変わらない（再構成損失だけ）。改善は CE 損失から来ている\n・w は Whisper-small の dev だけを見て選んだ。test の他の認識器は選択に使っていない。ただし、融合を採用するかどうかは test の他の認識器も見て決めたので、TAPS 上の分析は探索的と書いている");
}

// 認識器
{
  const s = newSlide();
  title(s, "認識器：損失と選択に使ったのは Whisper-small だけで，他の8種は評価専用");
  table(s, [[hdr("認識器"), hdr("中身"), hdr("デコード")],
    ...[["Whisper small / base / medium / large-v3-turbo [8]", "faster-whisper，言語を韓国語に指定", "ビーム幅 5"],
      ["FT Whisper", "Whisper-small を TAPS train の喉マイクで全パラメータ学習（lr 1e-5，バッチ 16，dev 最良エポック）", "ビーム幅 5"],
      ["Qwen3-ASR-1.7B [16]", "Whisper と同じ形式の対数メル入力", "言語を指定"],
      ["XLSR [17]", "XLSR-53 を韓国語で FT した公開モデル（波形，CTC）", "貪欲法"],
      ["MMS-1B [14]", "韓国語アダプタ（波形，CTC）", "貪欲法"],
      ["Zipformer [15]", "KsponSpeech で学習した transducer（fbank）", "貪欲法"]].map(r => [cell(r[0], { bold: true, color: C.primary, fontSize: 15 }), cell(r[1], { fontSize: 15 }), cell(r[2], { fontSize: 15 })])],
    { x: M, y: 1.6, w: W, colW: [3.6, 6.6, 1.9], rowH: 0.7 });
  cite(s, "VibraVox では韓国語だけの FT Whisper と Zipformer を除き，XLSR と MMS-1B を仏語版に替えた 7 種");
  s.addNotes("【質問されたら】\n・FT Whisper は気導マイクを使っていない。喉マイクの生音声が得意（0.138）なので、従来の強調を通すと学習時と違う音になり悪化（0.146）\n・XLSR：kresnik/wav2vec2-large-xlsr-korean。仏語は jonatasgrosman/wav2vec2-large-xlsr-53-french");
}

// CER と検定
{
  const s = newSlide();
  title(s, "CER と検定：話者ごとの平均で Wilcoxon を行い，認識器をまたいで Holm 補正した");
  body(s, [
    ["CER：句読点を除き，空白も 1 文字。韓国語はハングル音節 1 文字が 1 文字"],
    ["発話ごとの CER を 1.0 で打ち切ってから全発話で平均"],
    ["同じ話者の発話は独立でないので，", { b: "話者ごとの平均 CER" }, "で両側 Wilcoxon 符号順位検定"],
    ["条件の対ごとに，9 種の p 値をまとめて Holm 補正。有意水準は補正後 0.05"],
    ["10 話者では最小の p は約 0.002，補正後は ", { b: "0.018" }, "（10 人全員が同じ向き）"],
    ["補正は試した条件の全体に対するものではない → TAPS 上の分析は探索的"],
  ], { x: M, y: 1.6, w: W, fontSize: 19, gap: 12 });
  s.addNotes("【質問されたら】\n・総編集距離÷総文字数の通常の CER でも主な傾向は同じ（scripts/88 の cer_variants）\n・Pretrained Whisper は句読点を出すので、句読点を除かないと比較に句読点の差が混ざる");
}

// 全条件の CER
{
  const s = newSlide();
  title(s, "全条件の CER：融合後も，気導マイク音声との差は残る");
  const rows = [
    ["Whisper-small*", 0.447, 0.230, 0.196, 0.169, 0.163, 0.126], ["Whisper-base", 0.655, 0.273, 0.267, 0.205, 0.201, "--"],
    ["Whisper-medium", 0.337, 0.196, 0.169, 0.150, 0.144, "--"], ["Whisper-turbo", 0.257, 0.170, 0.141, 0.131, 0.125, 0.103],
    ["FT Whisper", 0.138, 0.146, 0.121, 0.100, 0.092, "--"], ["Qwen3-ASR", 0.243, 0.136, 0.114, 0.097, 0.094, 0.072],
    ["XLSR", 0.584, 0.222, 0.279, 0.161, 0.163, "--"], ["MMS-1B", 0.497, 0.350, 0.354, 0.284, 0.285, "--"], ["Zipformer", 0.997, 0.542, 0.791, 0.433, 0.483, "--"],
  ];
  table(s, [[hdr("認識器"), ...["処理なし", "TAPS SE", "CE-SE", "生成×4", "融合", "気導"].map(h => hdr(h, { align: "center" }))],
    ...rows.map((r, i) => [cell(r[0], i >= 6 ? { color: C.accent } : {}), ...r.slice(1).map((v, j) => cell(f3(v), { align: "center", ...(j === 5 ? { color: C.muted } : {}) }))])],
    { x: M, y: 1.5, w: W, colW: [3.0, 1.5, 1.5, 1.5, 1.5, 1.5, 1.6], rowH: 0.5 });
  cite(s, "TAPS test。気導 = 同じ発話の気導マイク音声をそのまま認識した参考値（3 種のみ測定）。*: 損失・選択に使用");
  s.addNotes("【質問されたら】\n・生成×4 は 1 回の生成でも TAPS SE より 15〜24% 低く、10 話者全員で下がった\n・FT Whisper では融合が処理なしより 33% 低く、10 話者全員で下がった");
}

// CE-SE 単体
{
  const s = newSlide();
  title(s, "CE-SE 単体は Whisper 系を改善したが，XLSR と Zipformer は TAPS SE より悪化させた");
  relChart(s, ["small*", "base", "medium", "turbo", "FT", "Qwen3", "XLSR", "MMS", "Zipformer"], [
    ["CE-SE（TAPS SE からの変化）", [-14.8, -2.2, -13.8, -17.1, -17.1, -16.2, 25.7, 1.1, 45.9]],
  ], { x: M, w: 8.6, min: -25, max: 50, unit: 10, colors: [C.primary], axis: "TAPS SE からのCERの変化 [%]" });
  body(s, [
    ["base 以外の Whisper 系 5 種は有意に改善"],
    ["XLSR +26%，Zipformer +46%（元の学習）"],
    ["学習し直した 2 回では約 +11〜12%"],
    ["処理なしと比べると，どちらも改善"],
  ], { x: M + 9.0, w: W - 9.0, y: 1.7, fontSize: 18 });
  cite(s, "TAPS test，元の学習。値は全条件の CER の表から計算（CE-SE ÷ TAPS SE − 1）");
  s.addNotes("【質問されたら】\n・CE-SE は Whisper-small の損失だけで学習したので、Whisper に合わせた変換が作りの違う認識器には合わない。この点が、提案手法として押さず分析にした理由の 1 つ");
}

// 学習のばらつき
{
  const s = newSlide();
  title(s, "学習のばらつき：融合の上乗せは small・medium・turbo・FT で3回とも有意だった");
  const rows = [
    ["Whisper-small*", [0.169, 0.163, "0.020"], [0.169, 0.162, "0.018"], [0.169, 0.162, "0.018"]],
    ["Whisper-base", [0.205, 0.201, "0.422"], [0.205, 0.201, "0.029"], [0.204, 0.200, "0.137"]],
    ["Whisper-medium", [0.150, 0.144, "0.018"], [0.151, 0.143, "0.018"], [0.150, 0.142, "0.018"]],
    ["Whisper-turbo", [0.131, 0.125, "0.018"], [0.132, 0.125, "0.018"], [0.132, 0.124, "0.018"]],
    ["FT Whisper", [0.100, 0.092, "0.018"], [0.100, 0.091, "0.018"], [0.099, 0.091, "0.018"]],
    ["Qwen3-ASR", [0.097, 0.094, "0.422"], [0.100, 0.097, "0.480"], [0.099, 0.099, "1.000"]],
    ["XLSR", [0.161, 0.163, "0.422"], [0.163, 0.164, "0.480"], [0.162, 0.163, "1.000"]],
    ["MMS-1B", [0.284, 0.285, "0.625"], [0.285, 0.283, "0.336"], [0.284, 0.284, "1.000"]],
    ["Zipformer", [0.433, 0.483, "0.018"], [0.432, 0.437, "0.770"], [0.431, 0.438, "0.336"]],
  ];
  const sub = ["生成×4", "融合", "p"];
  table(s, [
    [hdr(""), hdr("元の学習", { align: "center", colspan: 3 }), hdr("学習し直し 1", { align: "center", colspan: 3 }), hdr("学習し直し 2", { align: "center", colspan: 3 })],
    [hdr("認識器", { fontSize: 14 }), ...[0, 1, 2].flatMap(() => sub.map(h => hdr(h, { align: "center", fontSize: 14 })))],
    ...rows.map((r, i) => [cell(r[0], { fontSize: 14, ...(i >= 6 ? { color: C.accent } : {}) }),
      ...r.slice(1).flatMap(t => t.map((v, j) => cell(f3(v), { align: "center", fontSize: 14,
        ...(j === 2 && parseFloat(v) < 0.05 ? { bold: true, color: i === 8 ? C.alert : C.primary } : {}) })))])],
    { x: M, y: 1.45, w: W, colW: [2.4, ...Array(9).fill((W - 2.4) / 9)], rowH: 0.45 });
  cite(s, "p: 生成×4 との話者単位 Wilcoxon，Holm 補正後。学習し直しは CE-SE と生成モデルの両方を，乱数のシードと計算環境を変えて学習");
  s.addNotes("【質問されたら】\n・同じ回どうしの CE-SE と生成モデルを融合\n・Zipformer の悪化（+11.7%）は元の学習だけで有意。学習し直した 2 回では +1.2%、+1.6% で有意でない");
}

// 融合の対照の直接比較
{
  const s = newSlide();
  title(s, "融合の対照：CE-SE との融合は，CE 損失を使わない強調との融合より有意に良い");
  const rows = [
    ["Whisper-small*", -4.88, -5.29, -2.54], ["Whisper-base", -4.13, -4.67, -0.74], ["Whisper-medium", -4.16, -4.70, -2.11],
    ["Whisper-turbo", -4.01, -3.44, -2.31], ["FT Whisper", -7.33, -6.38, -2.62], ["Qwen3-ASR", -5.55, -6.17, -2.84],
  ];
  const sig = [[1, 1, 1], [1, 1, 0], [1, 1, 0], [1, 1, 1], [1, 1, 0], [1, 1, 0]];
  table(s, [[hdr("認識器"), hdr("対 +TAPS SE", { align: "center" }), hdr("対 +λ=0", { align: "center" }), hdr("対 +SSL-MSE", { align: "center" })],
    ...rows.map((r, i) => [cell(r[0]), ...r.slice(1).map((v, j) => cell(`${v.toFixed(1)}%`, { align: "center", ...(sig[i][j] ? { bold: true, color: C.primary } : { color: C.muted }) }))])],
    { x: M, y: 1.55, w: 8.4, colW: [2.7, 1.9, 1.9, 1.9], rowH: 0.55 });
  body(s, [
    ["太字は補正後 p < 0.05"],
    ["TAPS SE・λ=0 との融合より", { b: "6種すべて" }, "で良い"],
    ["SSL-MSE との融合より良いのは small と turbo だけ"],
  ], { x: M + 8.8, w: W - 8.8, y: 1.7, fontSize: 18 });
  cite(s, "値は CE-SE との融合の CER の，各対照の融合からの変化。SSL-MSE: WavLM-Large [12] の全層の表現の MSE を再構成損失に加えて学習（[11] を参考）");
  s.addNotes("【質問されたら】\n・SSL-MSE の係数は、SSL の項が再構成損失の約 13〜14 倍になるように決めた（CE-SE の λ=10 と同じ比。dev の各エポックで CE-SE 12.2〜14.1 倍、SSL-MSE 12.2〜14.3 倍）\n・SSL-MSE でも turbo と FT では生成×4 より有意に下がった → CE 損失は上乗せの必要条件ではない");
}

// D と包絡の定義
{
  const s = newSlide();
  title(s, "D と包絡：融合で変わった分を，なめらかな外形と細かい凹凸に分ける");
  // スペクトルと包絡の模式図
  const ox = M + 0.2, oy = 5.9, sx = 6.2, sy = 3.6;
  s.addShape(pptx.ShapeType.line, { x: ox, y: oy, w: sx, h: 0, line: { color: C.muted, width: 1 } });
  s.addShape(pptx.ShapeType.line, { x: ox, y: oy - sy, w: 0, h: sy, line: { color: C.muted, width: 1 } });
  const env = t => 0.35 + 0.55 * Math.exp(-Math.pow((t - 0.18) / 0.08, 2)) + 0.4 * Math.exp(-Math.pow((t - 0.45) / 0.1, 2)) + 0.25 * Math.exp(-Math.pow((t - 0.75) / 0.08, 2)) - 0.25 * t;
  for (let k = 1; k <= 24; k++) {
    const t = k / 25, h = env(t) * sy * 0.85;
    s.addShape(pptx.ShapeType.line, { x: ox + t * sx, y: oy - h, w: 0, h, line: { color: C.grey, width: 2 } });
  }
  const pts = []; for (let k = 0; k <= 40; k++) { const t = 0.03 + 0.94 * k / 40; pts.push({ x: t * sx, y: sy * 0.85 * (1 - env(t)) + sy * 0.15 }); }
  for (let k = 0; k < pts.length - 1; k++) {
    const a = pts[k], b = pts[k + 1];
    s.addShape(pptx.ShapeType.line, { x: ox + Math.min(a.x, b.x), y: oy - sy + Math.min(a.y, b.y), w: Math.abs(b.x - a.x), h: Math.max(0.001, Math.abs(b.y - a.y)), flipV: b.y < a.y, line: { color: C.primary, width: 2.5 } });
  }
  T(s, "包絡（なめらかな外形）", { x: ox + 1.6, y: oy - sy - 0.1, w: 3.5, h: 0.4, fontSize: 15, bold: true, color: C.primary });
  T(s, "細部（倍音の凹凸）", { x: ox + 3.9, y: oy - 0.9, w: 2.4, h: 0.4, fontSize: 15, color: C.muted });
  T(s, "周波数 →", { x: ox + sx - 1.3, y: oy + 0.05, w: 1.3, h: 0.35, fontSize: 14, color: C.muted, align: "right" });
  body(s, [
    ["D(t, f) = log|Y| − log|G|：融合で各時刻・各周波数が何 dB 変わったか"],
    ["包絡：D をケプストラムの 0〜29 点（約 1.9 ms）だけに絞る"],
    ["細部：D − 包絡"],
    ["発話別EQ：無音以外で D を時間平均し，全フレームに足す"],
  ], { x: M + 7.0, w: W - 7.0, y: 1.6, fontSize: 18, gap: 12 });
  cite(s, "Y: 融合，G: 生成×4 の STFT（512 点，シフト 128 点）。1.9 ms は 400 Hz 以下のピッチ周期より短いので，包絡に倍音の凹凸が入りにくい。位相は生成×4 に固定");
  s.addNotes("【質問されたら】\n・ケプストラム：対数振幅スペクトルを逆フーリエ変換したもの。その時間に当たる軸をケフレンシーと呼び、小さい成分ほどスペクトルの大まかな形を表す\n・包絡と細部を両方足すと融合に戻る");
}

// 包絡の直接比較
{
  const s = newSlide();
  title(s, "包絡の直接比較：EQ より4種で良いが，細部より良いと言えるのは medium と turbo だけ");
  const rows = [
    ["Whisper-small*", -1.73, 0.137, -2.51, 0.023], ["Whisper-medium", -3.37, 0.035, -3.21, 0.029],
    ["Whisper-turbo", -4.60, 0.018, -4.55, 0.018], ["FT Whisper", -2.82, 0.137, -3.95, 0.018],
    ["Qwen3-ASR", -1.87, 0.863, 1.23, 0.846], ["Zipformer", 14.79, 0.018, 22.07, 0.018],
  ];
  table(s, [[hdr("認識器"), hdr("対 細部だけ", { align: "center" }), hdr("p", { align: "center" }), hdr("対 発話別EQ", { align: "center" }), hdr("p", { align: "center" })],
    ...rows.map((r, i) => [cell(r[0]),
      ...[r[1], r[2], r[3], r[4]].map((v, j) => {
        const isP = j % 2 === 1, p = isP ? v : (j === 0 ? r[2] : r[4]);
        const txt = isP ? v.toFixed(3) : `${v > 0 ? "+" : ""}${v.toFixed(1)}%`;
        return cell(txt, { align: "center", ...(p < 0.05 ? { bold: true, color: i === 5 ? C.alert : C.primary } : { color: C.muted }) });
      })])],
    { x: M, y: 1.55, w: 8.8, colW: [2.6, 1.7, 1.2, 1.9, 1.4], rowH: 0.55 });
  body(s, [
    ["論文の表は，どれも生成×4 との比較"],
    ["「有意 / 有意でない」の差は検定していないので，直接比べた"],
    ["Zipformer では包絡が最も悪い"],
  ], { x: M + 9.2, w: W - 9.2, y: 1.7, fontSize: 18 });
  cite(s, "値は包絡だけの CER の，各条件からの変化。話者単位 Wilcoxon，9 種で Holm 補正。scripts/98_envelope_direct_stats.py");
  s.addNotes("【質問されたら】\n・small と FT でも包絡は細部より低いが、有意でない\n・差は小さい（medium で 0.151→0.146）。10 話者、元の学習 1 回、探索的");
}

// 40 dB
{
  const s = newSlide();
  title(s, "無音の閾値 40 dB は，フレームのパワー分布の2つの山の間にある");
  s.addImage({ path: `${__dirname}/../threshold/frame_level_hist.png`, x: M, y: 1.5, w: 8.4, h: 8.4 * 450 / 900 });
  body(s, [
    ["声のあるフレーム：最大から約 10 dB 下に山"],
    ["無音：約 57〜64 dB 下に山"],
    ["40 dB（破線）はその間"],
    ["谷（約 50〜54 dB）そのものではない"],
  ], { x: M + 8.8, w: W - 8.8, y: 1.7, fontSize: 18 });
  cite(s, "フレームのパワー = |STFT|² の和（512 点，シフト 128 点，Hann）。点線は 30 dB と 50 dB。scripts/97_frame_level_hist.py");
  s.addNotes("【質問されたら】\n・無音のフレームでは雑音どうしの比になるので、声のあるフレームだけを使うための閾値\n・40 dB はパワーで 1 万分の 1\n・閾値の感度（30 / 50 dB）で結果が変わるかは調べていない");
}

// 平均ゲイン 3 通り
{
  const s = newSlide();
  title(s, "平均ゲインは3通りとも Whisper 系で効かず，Zipformer だけを改善した");
  const rows = [
    ["Whisper-small*", 0.37, 1.52, 0.94], ["Whisper-medium", -0.26, -0.61, 0.24], ["Whisper-turbo", 0.12, 0.21, 0.23],
    ["FT Whisper", 0.13, -0.68, 0.07], ["Qwen3-ASR", -0.78, 1.28, -0.91], ["Zipformer", -3.05, -1.23, -3.56],
  ];
  const sig = (i, j) => i === 5 && j !== 1;
  table(s, [[hdr("認識器"), hdr("dev で求めた", { align: "center" }), hdr("フレームの種類別", { align: "center" }), hdr("発話別EQ", { align: "center" })],
    ...rows.map((r, i) => [cell(r[0]), ...r.slice(1).map((v, j) => cell(`${v > 0 ? "+" : ""}${v.toFixed(1)}%`, { align: "center", ...(sig(i, j) ? { bold: true, color: C.primary } : { color: C.muted }) }))])],
    { x: M, y: 1.55, w: 8.6, colW: [2.6, 2.0, 2.0, 2.0], rowH: 0.55 });
  body(s, [
    ["Whisper 系は ±2% 以内，どれも有意でない"],
    ["Zipformer は dev と発話別で 10 話者全員が改善"],
  ], { x: M + 9.0, w: W - 9.0, y: 1.7, fontSize: 18 });
  cite(s, "生成×4 からの CER の変化。太字は補正後 p < 0.05。フレームの種類: 無音・推定有声・無声");
  s.addNotes("【質問されたら】\n・平均ゲイン：D を無音以外のフレームで時間平均した周波数ごとの値を、生成×4 の対数振幅に加える\n・発話別EQ は同じ発話の融合から求めるので、実際には使えない上限");
}

// 推定有声フレーム
{
  const s = newSlide();
  title(s, "有声と推定したフレームだけに融合を使っても効いたが，位置をずらしても差はなかった");
  const rows = [
    ["Whisper-small*", -2.63, 0.018, -1.88, 0.068], ["Whisper-medium", -3.18, 0.023, -3.25, 0.018], ["Whisper-turbo", -4.28, 0.018, -4.16, 0.018],
    ["FT Whisper", -5.07, 0.029, -4.75, 0.018], ["Qwen3-ASR", -4.51, 0.039, -2.17, 0.930], ["Zipformer", 12.93, 0.018, 12.20, 0.018],
  ];
  table(s, [[hdr("認識器"), hdr("推定有声のみ", { align: "center" }), hdr("p", { align: "center" }), hdr("巡回シフト", { align: "center" }), hdr("p", { align: "center" })],
    ...rows.map((r, i) => [cell(r[0]), ...[1, 2, 3, 4].map(j => {
      const p = j <= 2 ? r[2] : r[4], v = r[j];
      return cell(j % 2 ? `${v > 0 ? "+" : ""}${v.toFixed(1)}%` : v.toFixed(3), { align: "center", ...(p < 0.05 ? { bold: true, color: i === 5 ? C.alert : C.primary } : { color: C.muted }) });
    })])],
    { x: M, y: 1.55, w: 8.8, colW: [2.6, 1.9, 1.2, 1.7, 1.4], rowH: 0.55 });
  body(s, [
    ["推定有声フレームは全体の約 83%"],
    ["同じ割合のマスクを時間方向にずらしても同程度"],
    ["→ 有声区間に集まるとは言えない"],
  ], { x: M + 9.2, w: W - 9.2, y: 1.7, fontSize: 18 });
  cite(s, "生成×4 からの CER の変化。推定有声: 無音でなく 2 kHz 未満のパワーの割合が 0.5 超（気導マイクの pYIN との一致率 0.88）。9ページ版のみ");
  s.addNotes("【質問されたら】\n・巡回シフト：融合を使う割合を変えずに位置だけずらす対照。発話ごとに乱数で選んだ量だけシフト、3 フレームの移動平均でなめらかにした\n・推定有声と巡回シフトの差は、どの認識器でも有意でなかった");
}

// 音響特徴量
{
  const s = newSlide();
  title(s, "融合は高域と傾斜を気導マイクに近づけたが，その変化は誤りの減り方と連動しない");
  table(s, [[hdr("特徴量"), hdr("生成×4", { align: "center" }), hdr("融合", { align: "center" }), hdr("気導", { align: "center" }), hdr("CER 変化との |ρ|（Whisper 系）", { align: "center" })],
    ...[["4 kHz 以上のずれ（気導との差）", "0.205", "0.176", "0", "≤ 0.06"],
      ["スペクトル傾斜（/kHz）", "−0.206", "−0.190", "−0.177", "≤ 0.08"],
      ["第1フォルマント帯域幅（Hz）", "166", "193", "167", "≤ 0.06"],
      ["第3フォルマント帯域幅（Hz）", "256", "338", "247", "≤ 0.06"]].map(r => [cell(r[0]), ...r.slice(1).map(v => cell(v, { align: "center" }))])],
    { x: M, y: 1.6, w: W, colW: [4.0, 1.6, 1.6, 1.6, 3.3], rowH: 0.6 });
  body(s, [
    ["高域のずれと傾斜は気導マイクに近づき，帯域幅は広がった"],
    ["Whisper 系では発話ごとの変化と CER の変化がほぼ無相関 → 「気導に近づいたから」とは言えない"],
  ], { x: M, y: 4.85, w: W, h: 1.8, fontSize: 18 });
  cite(s, "test 1,000 発話。|ρ| はスピアマン順位相関（Whisper-small・medium・FT・Qwen3）。Zipformer では約 0.2 の量もあった。scripts/91_acoustic_analysis.py");
  s.addNotes("【質問されたら】\n・高域のずれ：4 kHz 以上の対数メルの、気導マイク音声との平均絶対差\n・傾斜：気導の pYIN で有声と判定した区間で、4 kHz 未満の対数メルに当てはめた回帰直線の傾き\n・帯域幅：8 kHz に下げ、プリエンファシス 0.97、25 ms 窓で 10 次の線形予測。90〜3800 Hz、帯域幅 600 Hz 未満の極を低い順に 3 つ\n・包絡のどの特徴が効いているかは未解明。修士で伸ばしたい点");
}

// スペクトログラム
{
  const s = newSlide();
  title(s, "生成×4 は欠けた高域を補い，融合はその上で時間と周波数ごとに振幅を上げ下げする");
  s.addImage({ path: `${FIG}/spectrogram_gen_fusion_wide.png`, x: M + 0.6, y: 1.4, w: W - 1.2, h: (W - 1.2) * 0.42 });
  cite(s, "TAPS test の 1 発話（話者 p00）の冒頭 4 秒。上から喉マイク，生成×4，融合，融合と生成×4 の差（dB），気導マイク。破線は 4 kHz");
  s.addNotes("【質問されたら】\n・生成×4 の 4 kHz 以上の成分は、多くの区間で気導マイクと時間的な配置が対応して見える\n・差の段：変化の正負は時間と周波数で入れ替わる → 固定のイコライザでは再現できない、という結果と合う");
}

// 疑似喉マイク
{
  const s = newSlide();
  title(s, "平均的な周波数特性と帯域の狭さだけなら，認識はほぼ気導マイク並みに戻る");
  table(s, [[hdr("認識器"), hdr("疑似喉マイク", { align: "center" }), hdr("気導マイク", { align: "center" }), hdr("本物の喉マイク", { align: "center" })],
    ...[["Whisper-small", 0.130, 0.126, 0.448], ["Whisper-turbo", 0.103, 0.103, 0.258], ["Qwen3-ASR", 0.077, 0.072, 0.243]]
      .map(r => [cell(r[0]), ...r.slice(1).map((v, j) => cell(f3(v), { align: "center", ...(j === 2 ? { color: C.alert, bold: true } : {}) }))])],
    { x: M, y: 1.6, w: 8.4, colW: [2.7, 1.9, 1.9, 1.9], rowH: 0.6 });
  body(s, [
    ["疑似喉マイク：気導マイク音声に喉/気導の平均振幅比をかけ，4 kHz 以上を 0 に"],
    ["気導との差は 0.003（本物は 0.322）"],
    ["→ 難しさは平均的な特性以外にある"],
  ], { x: M + 8.8, w: W - 8.8, y: 1.7, fontSize: 18 });
  cite(s, "TAPS test。振幅比は train の最大 1,000 対の，声のあるフレーム（最大から 40 dB 以内）で求めた。9ページ版のみ");
  s.addNotes("【質問されたら】\n・音量は二乗平均平方根を train の喉マイク音声の中央値にそろえた\n・時間で変わる特性や、子音の手がかりの欠落が残りの原因の候補（字母誤り率のスライドへ）");
}

// 字母誤り率
{
  const s = newSlide();
  title(s, "生成×4 は全種類の字母の誤りを約4分の1以下にしたが，激音の誤りが最も残った");
  table(s, [[hdr("字母の種類"), hdr("字母数", { align: "center" }), hdr("処理なし", { align: "center" }), hdr("生成×4", { align: "center" }), hdr("気導", { align: "center" }), hdr("残り r", { align: "center" })],
    ...[["母音", "14,104", 0.282, 0.050, 0.021, "13%"], ["鼻音", "1,151", 0.321, 0.045, 0.017, "9%"], ["平音", "5,112", 0.277, 0.034, 0.010, "10%"],
      ["激音", "1,067", 0.423, 0.094, 0.023, "18%"], ["摩擦音", "2,712", 0.225, 0.054, 0.021, "19%"]]
      .map((r, i) => [cell(r[0], i === 3 ? { bold: true, color: C.alert } : {}), ...r.slice(1).map((v, j) => cell(f3(v), { align: "center", ...(i === 3 && j === 4 ? { bold: true, color: C.alert } : {}) }))])],
    { x: M, y: 1.55, w: 8.6, colW: [1.9, 1.3, 1.35, 1.35, 1.35, 1.35], rowH: 0.55 });
  body(s, [
    ["r：処理なしと気導の差のうち，生成×4 で残った割合"],
    ["激音 18% > 平音 10%（small と turbo で有意）"],
    ["比較は結果を見て選んだ → 探索的"],
  ], { x: M + 9.0, w: W - 9.0, y: 1.7, fontSize: 18 });
  cite(s, "Whisper-small，数字とラテン文字が出なかった 309 発話。激音: 強い息を伴う子音（ㅋㅌㅍㅊ），平音: 同じ調音位置で息の弱い子音（ㄱㄷㅂㅈ）。9ページ版のみ");
  s.addNotes("【質問されたら】\n・字母誤り率：ハングル音節を初声・中声・終声の字母に分解し、置換か脱落になった正解の字母の割合。正書法上の誤りで、発音された音の誤りとは一致しない\n・対応づけを逆にする、共通の 283 発話に限る、全 1,000 発話で集計する、のいずれでも small の差は有意のまま。turbo は有意でなくなった\n・息の手がかり（高域の摩擦性の成分）が喉マイクで弱いことと合う、という解釈");
}

// 計算量
{
  const s = newSlide();
  title(s, "5ステップ・1サンプルにすると生成時間は約1/10になるが，系統の異なる認識器は悪化する");
  const rows = [["20×4（本研究）", "405 s", 0.163, 0.201, 0.144, 0.092, 0.163, 0.483], ["5×4", "115 s", 0.162, 0.202, 0.142, 0.091, 0.167, 0.522], ["5×1", "41 s", 0.164, 0.206, 0.144, 0.095, 0.170, 0.536]];
  table(s, [[hdr("ステップ×サンプル"), ...["時間", "W-small", "W-base", "W-medium", "FT", "XLSR", "Zipformer"].map(h => hdr(h, { align: "center" }))],
    ...rows.map((r, i) => [cell(r[0], i === 0 ? { bold: true, color: C.primary } : {}), ...r.slice(1).map((v, j) => cell(f3(v), { align: "center", ...(i === 2 && (j === 2 || j === 6 || j === 7) ? { color: C.alert, bold: true } : {}) }))])],
    { x: M, y: 1.6, w: W, colW: [2.5, 1.2, 1.4, 1.4, 1.5, 1.2, 1.3, 1.6], rowH: 0.6 });
  body(s, [
    ["時間：同じ 100 発話の生成（読み込み込み，RTX PRO 6000）"],
    ["5×1 は Whisper 系で −0.03〜+3.6%，有意な悪化は base だけ"],
    ["XLSR +4.3%，Zipformer +11.0%（どちらも有意）"],
  ], { x: M, y: 4.3, w: W, h: 2.3, fontSize: 18 });
  cite(s, "融合の CER，元の学習，TAPS test 1,000 発話。平均発話長は約 9 秒。逐次処理の遅延は測っていない。9ページ版のみ");
  s.addNotes("【質問されたら】\n・20×4 で 1 発話あたり約 4.1 秒、5×1 で約 0.41 秒\n・5×4 でも XLSR と Zipformer は 20×4 より有意に悪化");
}

// VibraVox の全条件
{
  const s = newSlide();
  title(s, "VibraVox の全条件：TAPS のモデルはそのままでは悪化し，適応し直すとどれも改善した");
  const rows = [
    ["処理なし", 0.422, 0.536, 0.366, 0.269, 0.242, 0.275, 0.258], ["TAPS SE", 0.711, 0.755, 0.718, 0.654, 0.594, 0.501, 0.577], ["生成×4（TAPS）", 0.559, 0.594, 0.542, 0.497, 0.454, "--", "--"],
    ["再構成のみ", 0.256, 0.313, 0.212, 0.163, 0.154, 0.163, 0.187], ["CE-SE", 0.153, 0.226, 0.114, 0.081, 0.081, 0.128, 0.131], ["生成×4", 0.087, 0.123, 0.067, 0.053, 0.046, 0.063, 0.076], ["融合", 0.079, 0.119, 0.059, 0.045, 0.041, 0.058, 0.067],
  ];
  table(s, [[hdr("条件"), ...["W-small", "W-base", "W-medium", "W-turbo", "Qwen3", "XLSR", "MMS"].map(h => hdr(h, { align: "center" }))],
    ...rows.map((r, i) => [cell(r[0], { ...(i >= 3 ? { color: C.primary } : { color: C.muted }), ...(i === 6 ? { bold: true } : {}) }),
      ...r.slice(1).map(v => cell(f3(v), { align: "center", ...(i === 1 || i === 2 ? { color: C.alert } : {}), ...(i === 6 ? { bold: true, color: C.primary } : {}) }))])],
    { x: M, y: 1.5, w: W, colW: [2.6, ...Array(7).fill((W - 2.6) / 7)], rowH: 0.52 });
  cite(s, "上 3 行: TAPS で学習したまま。下 4 行: VibraVox で適応。再構成のみ: TAPS SE を再構成損失だけで VibraVox に合わせたもの。XLSR・MMS は仏語版。音量と帯域を TAPS にそろえても上 3 行は処理なしより悪いまま");
  s.addNotes("【質問されたら】\n・融合は生成×4 より 3〜15%、base 以外の 6 種で有意（補正後 p ≤ 0.007、base は 0.055）\n・気導マイクの dev CER：small 0.032、turbo 0.016、Qwen3 0.014\n・言語と機器が同時に変わっているので、どちらが原因で悪化したかは分けていない");
}

// 少ない対データ
{
  const s = newSlide();
  title(s, "約1.3時間の対データでも，全データでの改善の約86%が得られた");
  s.addChart(pptx.charts.BAR, [{ name: "CER", labels: ["処理なし", "200対（約15分）", "1,000対（約1.3時間）", "5,000対（約6.3時間）", "全データ（約26時間）"], values: [0.422, 0.272, 0.148, 0.131, 0.102] }], {
    x: M, y: 1.5, w: 8.2, h: 5.1, barDir: "col", barGapWidthPct: 50, chartColors: [C.grey, C.accent, C.primary, C.accent, C.accent],
    catAxisLabelFontFace: FONT, catAxisLabelFontSize: 13, catAxisLabelColor: C.body,
    valAxisMinVal: 0, valAxisMaxVal: 0.5, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", valAxisLabelFontSize: 13, valAxisLabelColor: C.muted,
    valGridLine: { color: "E6E6E6", size: 0.5 }, catGridLine: { style: "none" },
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 13, dataLabelColor: C.body,
    showLegend: false, showValAxisTitle: true, valAxisTitle: "CER（VibraVox，Whisper-small，1回の生成）", valAxisTitleFontSize: 13, valAxisTitleColor: C.muted,
  });
  body(s, [
    ["train から無作為に選んだ対で生成モデルだけを適応"],
    ["一部の対は 1 万回，全データは 2 万回の更新"],
    ["乱数は 1 通り，各 1 試行"],
  ], { x: M + 8.6, w: W - 8.6, y: 1.7, fontSize: 18 });
  cite(s, "86% = (0.422 − 0.148) ÷ (0.422 − 0.102)。9ページ版のみ");
  s.addNotes("【質問されたら】\n・新しい喉マイクに使うときの収録コストの目安。ただし学習量も違うので、データ量だけの効果ではない\n・今後：乱数を変えた繰り返し、少ない話者で集めた場合");
}

// 位置づけ
{
  const s = newSlide();
  title(s, "位置づけ：新しい手法の提案ではなく，前処理が効く条件と理由の分析である");
  table(s, [[hdr("先行研究"), hdr("していること"), hdr("本研究との違い")],
    ...[["Hauret et al. [4]", "生成型の復元モデルを喉マイクで追加学習", "評価は音素認識器 1 種 → 本研究は 9 種＋対照"],
      ["Dissen et al. [9]", "凍結した ASR の損失で前処理を学習", "喉マイクではない。本研究は CE-SE を生成モデルと組み合わせて分析"],
      ["Shi et al. [10]", "生成型と予測型の SE の出力を組み合わせる", "認識器をまたいだ評価と成分の切り分けはしていない"],
      ["Ochiai et al. [2]", "SE の歪みが認識を悪化させることを分析", "気導マイクの SE。喉マイクでも同じ向き（TAPS SE で FT Whisper が悪化）"]]
      .map(r => [cell(r[0], { bold: true, color: C.primary, fontSize: 15 }), cell(r[1], { fontSize: 15 }), cell(r[2], { fontSize: 15 })])],
    { x: M, y: 1.6, w: W, colW: [2.6, 4.4, 5.1], rowH: 0.8 });
  cite(s, "生成モデルは既存のもの [5]，融合は振幅を平均するだけ。新しさは，作りの違う認識器での比較と，上乗せの成分の切り分け");
  s.addNotes("【質問されたら：手法の新しさは？】\n・手法としての新しさは主張しない。分析として、作りの違う 9 種の認識器と対照で、どの条件で効くかと、上乗せがどの成分から来るかを示した\n\n【質問されたら：実用できるか】\n・まだ。喉マイクごとに対データで適応が要る、騒音下は未評価、生成に約 4 秒かかる\n\n【質問されたら：FT すればよいのでは】\n・FT Whisper にも上乗せできた（0.138→0.092）。前処理は認識器の重みを変えられない場合（クラウドの API など）にも使える");
}

pptx.writeFile({ fileName: __dirname + "/thesis_defense.pptx" }).then(f => console.log("wrote", f));
