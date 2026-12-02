// ゼミ（2026-12-04）で相談する，修士の研究の方向のスライド → outlook.pptx
// まだ何も決まっていない状態で，いま考えていることをそのまま書く。議論の材料にする
// DESIGN.md と academic-pptx スキルの規則で作成（白背景・1書体・3色・見出しは結論の1文・カード/色帯なし）
// 論文の型の研究例は記憶にもとづくので，論文などに使う前に原典で確認する
// 作り方: cd results/outlook_2026-12 && NODE_PATH=$(npm root -g) node slides.js
const pptxgen = require("pptxgenjs");
const pptx = new pptxgen();
pptx.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pptx.title = "修士の研究の方向（相談）";

const FONT = "Yu Gothic";
const C = { bg: "FFFFFF", primary: "1F4E79", accent: "2E75B6", alert: "C55A11", body: "2D2D2D", muted: "777777", rule: "CCCCCC" };
const M = 0.6, W = 13.333 - 2 * M;

const T = (s, t, o) => s.addText(t, { fontFace: FONT, color: C.body, valign: "top", margin: 0, ...o });
const newSlide = () => {
  const s = pptx.addSlide();
  s.background = { color: C.bg };
  s.slideNumber = { x: 12.35, y: 6.95, w: 0.5, h: 0.3, fontFace: FONT, fontSize: 12, color: C.muted, align: "right" };
  return s;
};
const title = (s, t) => T(s, t, { x: M, y: 0.35, w: W, h: 1.05, fontSize: 27, bold: true, color: C.primary, valign: "middle" });
const cite = (s, t) => T(s, t, { x: M, y: 6.85, w: W - 0.7, h: 0.4, fontSize: 12, color: C.muted, valign: "bottom" });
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
const vline = (s, x, y, h) => s.addShape(pptx.ShapeType.line, { x, y, w: 0, h, line: { color: C.rule, width: 1 } });
const twoCols = (s, lt, litems, rt, ritems, fs = 19) => {
  const lw = 6.4, rx = M + 7.1, rw = W - 7.1;
  T(s, lt, { x: M, y: 1.6, w: lw, h: 0.45, fontSize: 21, bold: true, color: C.primary });
  body(s, litems, { x: M, y: 2.2, w: lw, h: 4.4, fontSize: fs });
  vline(s, M + 6.75, 1.7, 4.8);
  T(s, rt, { x: rx, y: 1.6, w: rw, h: 0.45, fontSize: 21, bold: true, color: C.primary });
  body(s, ritems, { x: rx, y: 2.2, w: rw, h: 4.4, fontSize: fs });
};

// 1. 表紙
{
  const s = pptx.addSlide();
  s.background = { color: C.bg };
  T(s, "修士の研究の方向（相談）", { x: 0.9, y: 2.0, w: 11.5, h: 0.9, fontSize: 36, bold: true, color: C.primary });
  T(s, "まだ決めていません。いま考えていることを，そのまま書きました", { x: 0.9, y: 2.95, w: 11.5, h: 0.6, fontSize: 22, color: C.primary });
  T(s, "春日 裕次", { x: 0.9, y: 4.4, w: 11.5, h: 0.5, fontSize: 22, bold: true });
  T(s, "ゼミ 2026年12月4日", { x: 0.9, y: 4.95, w: 11.5, h: 0.5, fontSize: 18, color: C.muted });
  s.addNotes("修士で喉マイクの研究を続けるか，まったく別の研究をするかも，まだ決まっていません。今日は，いま考えていることをそのまま出して，意見をいただきたいです。");
}

// 2. 卒論で分かったことと残った問い
{
  const s = newSlide();
  title(s, "卒論では前処理が効く条件を示したが，「なぜ」と「実環境」は残った");
  twoCols(s, "分かったこと", [
    ["適応した生成モデルは", { b: "9種すべて" }, "の認識器で誤りを減らす"],
    ["Whisper 用の強調を混ぜると，Whisper 系でさらに 1.8〜8.0%"],
    ["その多くはフレームごとの包絡から来る"],
  ], "残った問い", [
    ["同じ包絡が，なぜ Zipformer では", { b: "逆に働く", c: C.alert }, "のか"],
    ["包絡のどの特徴が効いているのか"],
    ["騒音下でも効くのか（未評価）"],
    ["喉マイクごとに対データでの適応が要る"],
  ]);
  cite(s, "卒論: 喉マイク音声の認識には，どんな前処理が効くのか（TAPS 9種，VibraVox 7種の認識器で評価）");
  s.addNotes("卒論では，前処理が効く条件までは示せました。一方で，なぜ認識器によって逆に働くのか，騒音下でも効くのか，という点は残っています。続ける場合は，ここが出発点になります。");
}

// 3. 修士で満たしたい条件
{
  const s = newSlide();
  title(s, "修士では，確実に成果になる「データ」か「分析」の型を柱にしたい");
  twoCols(s, "満たしたい条件", [
    ["修士の2年で", { b: "確実に" }, "成果を残す"],
    ["数字を少し良くするより，", { b: "「なぜ」に答える" }, "研究をしたい"],
  ], "そこから考えたこと", [
    [{ b: "自分でデータを集めて評価する" }],
    [{ b: "自分で分析対象を作って分析する" }],
    ["どちらも，結果がどう出ても論文になる"],
    ["手法の提案は，既存の方法に勝てないと論文にならないので，柱にはしない"],
  ]);
  s.addNotes("修士では確実に成果を残したいので，自分でデータを集めて評価するか，自分で分析対象を作って分析するのが，一番オーソドックスで確実だと考えています。どちらも，問いと手順を自分で決められるので，結果がどう出ても論文になります。手法の提案は，既存の方法に勝てないと論文にならないので，柱にはしない方がよいと考えています。");
}

// 4. 論文の型
{
  const s = newSlide();
  title(s, "音声系の論文は，何を新しく持ち込むかで型が分かれる");
  const rows = [
    ["手法提案", "より良いやり方", "低", "Conformer，SpecAugment"],
    ["データ・コーパス", "まだない種類のデータ", "高", "LibriSpeech，JSUT，TAPS"],
    ["ツール", "研究の道具", "中", "Kaldi，ESPnet，WORLD"],
    ["評価指標・ベンチマーク", "良し悪しの測り方，比べる場", "中", "PESQ，STOI，SUPERB，CHiME"],
    ["分析・実証", "なぜそうなるか", "高", "SE の歪みと認識の関係，自己教師ありモデルの層の分析"],
    ["比較・再評価", "通説が成り立つ範囲", "高", "最新の SE は実環境の雑音で使えるか"],
    ["知覚・聴取実験", "人はどう聞いているか", "高", "周波数の情報を落とした音の聞き取り"],
  ];
  const focus = [1, 4, 5, 6];
  table(s, [[hdr("型"), hdr("持ち込むもの"), hdr("確実さ", { align: "center" }), hdr("例")],
    ...rows.map((r, i) => {
      const f = focus.includes(i);
      return [cell(r[0], { bold: true, color: f ? C.primary : C.muted }), cell(r[1], f ? {} : { color: C.muted }),
        cell(r[2], { align: "center", bold: f, color: r[2] === "低" ? C.alert : f ? C.primary : C.muted }), cell(r[3], { fontSize: 14, color: C.muted })];
    })],
    { x: M, y: 1.5, w: W, colW: [3.0, 3.3, 1.2, 4.6], rowH: 0.62 });
  cite(s, "太字は今回の候補に関わる型。卒論は「分析・実証」と「比較・再評価」の組み合わせ。例の書誌は使う前に原典で確認する");
  s.addNotes("音声系の論文を，何を新しく持ち込んだかで分けると，このようになります。確実に成果になりやすいのは，データ，分析，比較・再評価，聴取実験の型です。卒論は，分析と比較・再評価の組み合わせでした。\n\n【例の出典（要確認）】Conformer: Gulati et al., Interspeech 2020。SpecAugment: Park et al., Interspeech 2019。LibriSpeech: Panayotov et al., ICASSP 2015。JSUT: Sonobe et al., 2017。Kaldi: Povey et al., ASRU 2011。ESPnet: Watanabe et al., Interspeech 2018。WORLD: Morise et al., IEICE Trans. 2016。PESQ: Rix et al., ICASSP 2001。STOI: Taal et al., TASLP 2011。SUPERB: Yang et al., Interspeech 2021。SE の歪み: Ochiai et al., TASLP 2024。層の分析: Pasad et al., ASRU 2021。実環境の SE: Mawalim et al., Interspeech 2024。聞き取り: Shannon et al., Science 1995");
}

// 5. 軸1: 続ける
{
  const s = newSlide();
  title(s, "軸1：喉マイクを続けるなら，データを集めるか，仕組みを分析するかの2案がある");
  const rows = [
    ["1a", "データを集める", "日本語の喉マイクと気導マイクを，騒音条件つきで同時収録し，前処理×認識器で評価", "高（時間は読みにくい）", "機材，倫理審査，話者の募集"],
    ["1b", "仕組みを分析する", "包絡などを自分で操作した音を作り，認識器ごとの反応を測る。なぜ Zipformer で逆に働くかに答える", "高", "計算機だけで回せる"],
    ["1c", "手法を提案する", "どの認識器にも効く喉マイク用の前処理", "低", "柱にはせず，余力で"],
  ];
  table(s, [[hdr(""), hdr("型"), hdr("内容"), hdr("確実さ", { align: "center" }), hdr("必要なもの")],
    ...rows.map((r, i) => [cell(r[0], { bold: true, color: i === 2 ? C.muted : C.accent, fontSize: 20 }), cell(r[1], { bold: true, color: i === 2 ? C.muted : C.primary }),
      cell(r[2], i === 2 ? { color: C.muted } : {}), cell(r[3], { align: "center", color: i === 2 ? C.alert : C.body }), cell(r[4], { color: C.muted, fontSize: 15 })])],
    { x: M, y: 1.55, w: W, colW: [0.6, 2.2, 5.2, 2.0, 2.1], rowH: 1.15 });
  body(s, [
    ["利点：評価の仕組み（9種の認識器，2つのコーパス，生成モデルの適応）がすでにある"],
  ], { x: M, y: 5.5, w: W, h: 0.8, fontSize: 18 });
  cite(s, "日本語の喉マイクの同時収録コーパスが既にあるかは，まだ調べていない");
  s.addNotes("続ける場合は 2 つの案があります。1a は，日本語の喉マイク音声を騒音条件つきで集めて評価するもので，卒論の限界にそのまま答えられます。1b は，卒論で一番面白かった観察，同じ包絡が Whisper には効いて Zipformer には逆に働く理由を，自分で操作した音で調べるものです。手法の提案は，柱にはしないつもりです。\n続ける一番の利点は，評価の仕組みがもうそろっていることです。");
}

// 6. 軸2: 別の研究
{
  const s = newSlide();
  title(s, "軸2：別の研究をするなら，分野より先に論文の型を決める考え方もある");
  const rows = [
    ["2a", "データ論文", "まだない種類の音声やデータを集めて公開し，基準となる評価をつける"],
    ["2b", "分析論文", "既存の大きなモデル（認識器，音声の基盤モデルなど）を，自分で作った刺激や条件で調べる"],
    ["2c", "比較・再評価の論文", "同じ条件で多くの手法を比べ直し，通説が成り立つ範囲を示す"],
  ];
  table(s, [[hdr(""), hdr("型"), hdr("内容")],
    ...rows.map(r => [cell(r[0], { bold: true, color: C.accent, fontSize: 20 }), cell(r[1], { bold: true, color: C.primary }), cell(r[2])])],
    { x: M, y: 1.55, w: W, colW: [0.6, 3.0, 8.5], rowH: 1.0 });
  body(s, [
    ["分野は", { b: "まだ決めていない" }],
    ["卒論の分析の技術（多くの認識器での評価，対照の置き方，話者単位の検定）はどの型にも使える"],
    ["立ち上げに半年ほどかかると見込んでいる"],
  ], { x: M, y: 5.0, w: W, h: 1.8, fontSize: 18, gap: 8 });
  s.addNotes("別の研究をする場合，分野はまだ決めていません。そこで，分野より先に，確実な論文の型を決めるという考え方もあると思っています。2a はデータ論文，2b は既存の大きなモデルを自分で作った刺激で調べる分析論文，2c は比較と再評価の論文です。卒論で身につけた評価と検定のやり方は，どの型でも使えます。ただ，新しい分野の立ち上げには半年ほどかかると思っています。");
}

// 7. 比較
{
  const s = newSlide();
  title(s, "続けると早く始められ，別の研究にすると問いを選び直せる");
  const rows = [
    ["土台", "評価の仕組みとデータがある", "一から作る"],
    ["立ち上げ", "すぐ始められる", "半年ほど"],
    ["問い", "卒論の続きの問いがある（なぜ逆に働くか，騒音下）", "自分が面白いと思う問いを選び直せる"],
    ["確実さ", "1a・1b なら高い", "型の選び方しだい"],
    ["気になる点", "喉マイクは研究者が少なく，読者も少ない", "分野の知識がない状態から始める"],
  ];
  table(s, [[hdr(""), hdr("軸1 続ける", { align: "center" }), hdr("軸2 別の研究", { align: "center" })],
    ...rows.map(r => [cell(r[0], { bold: true, color: C.primary }), cell(r[1]), cell(r[2])])],
    { x: M, y: 1.6, w: W, colW: [2.2, 5.0, 4.9], rowH: 0.85 });
  s.addNotes("2 つを比べると，続ける方は早く始められて，別の研究の方は問いを選び直せる，という違いになると思います。喉マイクは研究者が少なく，読む人も少ないことは気になっています。");
}

// 8. 相談したいこと
{
  const s = newSlide();
  title(s, "相談したいこと：方向を決める前に，次の3点をうかがいたい");
  const qs = [
    ["1", "研究室で音声を収録できますか（機材，倫理審査，話者の募集）"],
    ["2", "修士の成果として，どの形を期待されますか（学会発表の回数，査読論文，時期）"],
    ["3", "続ける場合と別の研究の場合，それぞれどの型がよいと思われますか"],
  ];
  qs.forEach(([n, q], i) => {
    const y = 1.85 + i * 1.35;
    T(s, n, { x: M + 0.2, y, w: 0.7, h: 0.8, fontSize: 40, bold: true, color: C.accent, valign: "middle" });
    T(s, q, { x: M + 1.1, y, w: W - 1.4, h: 0.8, fontSize: 22, valign: "middle" });
  });
  cite(s, "1 が可能なら 1a・2a（データを集める型）が選べる。不可能なら 1b・2b（分析の型）が中心になる");
  s.addNotes("方向を決める前に，3 点うかがいたいです。1 つ目は，研究室で音声を収録できるかです。これで，データを集める型を選べるかが決まります。2 つ目は，修士の成果としてどの形を期待されるかです。3 つ目は，続ける場合と別の研究の場合で，それぞれどの型がよいと思われるかです。");
}

pptx.writeFile({ fileName: __dirname + "/outlook.pptx" }).then(f => console.log("wrote", f));
