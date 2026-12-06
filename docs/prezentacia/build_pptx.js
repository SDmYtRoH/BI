// Upraviteľná PowerPoint verzia prezentácie (RehaPiano_prezentacia.pptx).
// Obsah zodpovedá snímkam v slides/*.html. Spustenie z priečinka docs/prezentacia:
//     node build_pptx.js
// Súradnice sú v pixeloch snímky 1920 × 1080 (rovnako ako v HTML) a prepočítajú sa na palce.
const path = require("path");
const pptxgen = require("pptxgenjs");

const HERE = __dirname;
const IMG = (name) => path.join(HERE, "img", name);
const X = (px) => px / 144; // 1920 px = 13.333 in
const F = (px) => px / 2; // 1920 px = 960 pt

const COL = {
  bg: "FCFCFB", bg2: "F2F1EC", ink: "1F2328", body: "44494F", muted: "62666C", line: "E1DFD8",
  healthy: "2A78D6", healthyText: "1F62B5", patient: "EB6834", patientText: "B8461A", ef: "7F56C2",
  left: "2F6F9F", right: "B07A2A", darkText: "F4F2EC", darkBody: "D8DCE1", lilac: "C9B3F0", dot: "D6D4CE",
};
const FONT = "Calibri";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "Analýza dát zo zariadenia RehaPiano";
pres.author = "Maksym Kuznietsov, Dmytro Sholtys, Mykyta Holovchyk";
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };

const num = (color) => ({ x: X(1664), y: X(1000), w: X(128), h: X(40), fontFace: FONT, fontSize: F(24),
  color, align: "right" });
pres.defineSlideMaster({ title: "SVETLA", background: { color: COL.bg }, slideNumber: num(COL.muted) });
pres.defineSlideMaster({ title: "BEZOVA", background: { color: COL.bg2 }, slideNumber: num(COL.muted) });
pres.defineSlideMaster({ title: "TMAVA", background: { color: COL.ink }, slideNumber: num("9AA1A9") });

// ------------------------------------------------------------------ helpers
function text(slide, str, px, opts = {}) {
  const { x, y, w, h, size = 32, color = COL.body, bold = false, align = "left", valign = "top", ...rest } = opts;
  slide.addText(str, { isTextBox: true, x: X(x), y: X(y), w: X(w), h: X(h), fontFace: FONT, fontSize: F(size),
    color, bold, align, valign, margin: 0, paraSpaceAfter: 0, ...rest });
}
function title(slide, str, dark = false) {
  text(slide, str.toUpperCase(), null, { x: 128, y: 112, w: 1664, h: 90, size: 64, bold: true,
    color: dark ? COL.darkText : COL.ink, charSpacing: 2, objectName: "nadpis" });
}
function subtitle(slide, str, y = 222) {
  text(slide, str, null, { x: 128, y, w: 1664, h: 50, size: 32, color: COL.ink });
}
function card(slide, x, y, w, h, border, fill = COL.bg) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: X(x), y: X(y), w: X(w), h: X(h), rectRadius: X(20),
    fill: { color: fill }, line: { color: border, width: 1.5 } });
}
function label(slide, str, x, y, w, color) {
  text(slide, str, null, { x, y, w, h: 34, size: 24, bold: true, color, charSpacing: 1.5 });
}
function image(slide, file, x, y, w, h, altText) {
  slide.addImage({ path: IMG(file), x: X(x), y: X(y), w: X(w), h: X(h), altText });
}
// rich text: [["normal "], ["bold", {bold:true, color:..}]]
function runs(parts, base = {}) {
  return parts.map(([t, o = {}]) => ({ text: t, options: { ...base, ...o } }));
}

// ------------------------------------------------------------------ 1 cover
{
  const s = pres.addSlide({ masterName: "SVETLA" });
  text(s, "PROJEKTOVÁ PRÁCA · FEI TUKE 2026", null, { x: 128, y: 300, w: 1000, h: 36, size: 24, bold: true,
    color: COL.ef, charSpacing: 2 });
  text(s, "Analýza dát zo zariadenia RehaPiano", null, { x: 128, y: 350, w: 1050, h: 220, size: 96, bold: true,
    color: COL.ink, objectName: "nadpis" });
  text(s, "Cvičenia Exact Force a Rhythm: rozdiely medzi zdravými a pacientmi, normálne hodnoty a klasifikátor",
    null, { x: 128, y: 600, w: 1000, h: 110, size: 36 });
  text(s, "Maksym Kuznietsov · Dmytro Sholtys · Mykyta Holovchyk", null, { x: 128, y: 740, w: 1000, h: 46,
    size: 32, bold: true, color: COL.ink });
  // ten sensor bars: left hand blue, right hand brown
  const left = [220, 280, 250, 170, 120], right = [130, 180, 260, 290, 210];
  const baseY = 640, bw = 44, gap = 18;
  left.forEach((h, i) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: X(1240 + i * (bw + gap)), y: X(baseY - h),
    w: X(bw), h: X(h), rectRadius: X(6), fill: { color: COL.left }, line: { color: COL.left, width: 0 } }));
  right.forEach((h, i) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: X(1594 + i * (bw + gap)), y: X(baseY - h),
    w: X(bw), h: X(h), rectRadius: X(6), fill: { color: COL.right }, line: { color: COL.right, width: 0 } }));
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: X(1220), y: X(baseY + 20), w: X(600), h: X(14), rectRadius: X(7),
    fill: { color: COL.line }, line: { color: COL.line, width: 0 } });
  text(s, "ľavá ruka", null, { x: 1240, y: 690, w: 300, h: 34, size: 24, color: COL.muted, align: "center" });
  text(s, "pravá ruka", null, { x: 1594, y: 690, w: 300, h: 34, size: 24, color: COL.muted, align: "center" });
  text(s, "10 snímačov sily · 1000 meraní za sekundu", null, { x: 1220, y: 740, w: 600, h: 34, size: 24,
    color: COL.muted, align: "center" });
  s.addNotes("Dobrý deň. Predstavíme projekt analýzy dát zo zariadenia RehaPiano. RehaPiano je rehabilitačné zariadenie, ktoré meria, akou silou človek tlačí každým z desiatich prstov – päť snímačov pre každú ruku, tisíc meraní za sekundu. Analyzovali sme dve cvičenia: Exact Force a Rhythm.");
}

// ------------------------------------------------------------------ 2 cieľ
{
  const s = pres.addSlide({ masterName: "TMAVA" });
  title(s, "Cieľ práce", true);
  const base = { fontFace: FONT, fontSize: F(52), color: COL.darkText };
  s.addText(runs([["Stanoviť "], ["normálne hodnoty", { bold: true, color: COL.lilac }],
    [" zdravých ľudí pre cvičenia Exact Force a Rhythm."]], base),
  { isTextBox: true, x: X(128), y: X(380), w: X(1500), h: X(150), margin: 0, valign: "top" });
  s.addText(runs([["Vytvoriť "], ["klasifikátor", { bold: true, color: COL.lilac }],
    [", ktorý z meraní predikuje, či je človek zdravý alebo pacient."]], base),
  { isTextBox: true, x: X(128), y: X(580), w: X(1500), h: X(150), margin: 0, valign: "top" });
  s.addNotes("Cieľ práce mal dve hlavné časti. Prvou bolo stanoviť normálne hodnoty zdravých ľudí pre cvičenia Exact Force a Rhythm, teda aké výsledky sú pre zdravého človeka daného veku bežné. Druhou bolo vytvoriť klasifikátor, ktorý z meraní predikuje, či je človek zdravý alebo pacient. Na ceste k tomu sme otestovali hypotézy o rozdieloch medzi skupinami a porovnali obe cvičenia.");
}

// ------------------------------------------------------------------ 3 dáta
{
  const s = pres.addSlide({ masterName: "SVETLA" });
  title(s, "Popis dát");
  const y = 270, h = 500;
  card(s, 128, y, 420, h, COL.healthy);
  label(s, "ZDRAVÍ", 164, y + 32, 360, COL.healthyText);
  text(s, "138", null, { x: 164, y: y + 80, w: 360, h: 90, size: 72, bold: true, color: COL.healthyText });
  text(s, "zo 167 meraných: bez ochorenia a ťažkostí s rukami podľa dotazníka", null,
    { x: 164, y: y + 190, w: 350, h: 180, size: 32 });
  text(s, "medián veku 57 rokov", null, { x: 164, y: y + 400, w: 350, h: 34, size: 24, color: COL.muted });
  card(s, 588, y, 420, h, COL.patient);
  label(s, "PACIENTI", 624, y + 32, 360, COL.patientText);
  text(s, "46", null, { x: 624, y: y + 80, w: 360, h: 90, size: 72, bold: true, color: COL.patientText });
  text(s, "z nemocnice, s parézou ruky podľa lekárskeho dotazníka", null,
    { x: 624, y: y + 190, w: 350, h: 180, size: 32 });
  text(s, "medián veku 66,5 roka", null, { x: 624, y: y + 400, w: 350, h: 34, size: 24, color: COL.muted });
  card(s, 1048, y, 744, 180, COL.ef);
  label(s, "EXACT FORCE · 4 × 16 s", 1084, y + 32, 680, COL.ef);
  text(s, "Držať všetkými prstami rovnomernú silu", null, { x: 1084, y: y + 80, w: 680, h: 80, size: 32,
    color: COL.ink });
  card(s, 1048, y + 210, 744, 180, COL.patient);
  label(s, "RHYTHM · 4 × 31 s", 1084, y + 242, 680, COL.patientText);
  text(s, "Rovnomerné stláčanie oboch rúk", null, { x: 1084, y: y + 290, w: 680, h: 80, size: 32, color: COL.ink });
  text(s, "1. pokus je nácvik, analyzujeme pokusy 2 až 4", null, { x: 1048, y: y + 420, w: 744, h: 34, size: 24,
    color: COL.muted });
  s.addNotes("Analyzovali sme 138 zdravých ľudí. Meraných bolo 167, ale do analýzy sme zahrnuli len tých, ktorí v dotazníku neuviedli žiadne ochorenie ani ťažkosti s rukami. Pacientov je 46, sú z nemocnice a majú parézu ruky. Pacienti sú v priemere starší – medián veku 66,5 oproti 57 rokom – preto každý rozdiel overujeme aj pri rovnakom veku. Každý človek urobil dve cvičenia: v Exact Force drží všetkými prstami rovnomernú silu, v Rhythm rovnomerne stláča obe ruky. Každé má štyri pokusy, prvý je nácvik, preto analyzujeme pokusy dva až štyri.");
}

// ------------------------------------------------------------------ 4 spracovanie signálu
{
  const s = pres.addSlide({ masterName: "BEZOVA" });
  title(s, "Spracovanie signálu");
  subtitle(s, "Čo meriame v každom cvičení");
  const y = 300, w = 812, h = 640;
  [[128, COL.ef, COL.ef, "EXACT FORCE", "ef_signal.png",
    "Sila jedného prsta počas 3 až 15 sekúnd cvičenia Exact Force",
    "Úloha: udržať silu prstov na zadanej úrovni.",
    [["Sila sa od nej odchyľuje: pomaly "], ["kolíše", { bold: true }], [" a rýchlo sa "], ["chveje", { bold: true }], ["."]],
    "→ kolísanie sily, tras"],
  [980, COL.patient, COL.patientText, "RHYTHM", "rytmus_stlacenia.png",
    "Súčet síl oboch rúk v cvičení Rhythm, body označujú nájdené stlačenia",
    "Úloha: rytmicky stláčať obe ruky.",
    [["Každý vrchol súčtu síl oboch rúk = jedno "], ["stlačenie", { bold: true }], ["."]],
    "→ tempo, rovnováha rúk, oneskorenie medzi rukami"]].forEach(([x, border, lc, lab, img, alt, t1, t2, t3]) => {
    card(s, x, y, w, h, border);
    label(s, lab, x + 36, y + 30, w - 72, lc);
    image(s, img, x + 36, y + 76, 740, 312, alt);
    text(s, t1, null, { x: x + 36, y: y + 410, w: 740, h: 46, size: 30, color: COL.ink });
    s.addText(runs(t2, { fontFace: FONT, fontSize: F(30), color: COL.ink }),
      { isTextBox: true, x: X(x + 36), y: X(y + 460), w: X(740), h: X(90), margin: 0, valign: "top" });
    text(s, t3, null, { x: x + 36, y: y + 570, w: 740, h: 34, size: 24, color: COL.muted });
  });
  s.addNotes("Vľavo je signál z cvičenia Exact Force. Človek má udržať silu prstov na zadanej úrovni, ale sila nie je úplne rovná – pomaly kolíše, ako ju človek dorovnáva, a rýchlo sa chveje. Z toho vypočítame kolísanie sily a tras. Vpravo je cvičenie Rhythm: človek rytmicky stláča obe ruky a každý vrchol súčtu síl oboch rúk je jedno stlačenie. Z nich vypočítame tempo, rovnováhu rúk – teda silu slabšej ruky v pomere k silnejšej – a oneskorenie medzi rukami. Ako oddelíme kolísanie od trasu, ukáže ďalší snímok.");
}

// ------------------------------------------------------------------ 5 Fourier
{
  const s = pres.addSlide({ masterName: "SVETLA" });
  title(s, "Fourierova transformácia");
  subtitle(s, "Rozdelí signál sily podľa toho, ako rýchlo sa mení: pomalé kolísanie sily a rýchly tras");
  image(s, "fourier_rozklad.png", 128, 310, 540, 405, "Signál sily prsta rozložený na pomalé zmeny a rýchle chvenie");
  text(s, "signál = pomalé zmeny + rýchle chvenie", null, { x: 128, y: 730, w: 540, h: 34, size: 24,
    color: COL.muted });
  image(s, "fourier_spektrum.png", 708, 310, 540, 405, "Spektrum signálu: 0 až 4 Hz kolísanie sily, 4 až 15 Hz tras");
  text(s, "spektrum: koľko je v signáli každej frekvencie", null, { x: 708, y: 730, w: 540, h: 34, size: 24,
    color: COL.muted });
  const b = { fontFace: FONT, fontSize: F(28), color: COL.body };
  s.addText([
    ...runs([["Frekvencia = koľkokrát za sekundu sa zmena zopakuje (Hz).", { breakLine: true }]], b),
    ...runs([[" ", { breakLine: true }]], b),
    ...runs([["V grafe sily sú pomalé a rýchle zmeny "], ["zmiešané", { bold: true }], [".", { breakLine: true }]], b),
    ...runs([[" ", { breakLine: true }]], b),
    ...runs([["Transformácia ich "], ["oddelí", { bold: true }], [":", { breakLine: true }]], b),
    ...runs([["0–4 Hz", { bold: true, color: COL.ef }], [" kolísanie sily,", { breakLine: true }]], b),
    ...runs([["4–15 Hz", { bold: true, color: COL.patientText }], [" tras.", { breakLine: true }]], b),
    ...runs([[" ", { breakLine: true }]], b),
    ...runs([["Z jedného signálu tak dostaneme "], ["dva parametre", { bold: true }], ["."]], { ...b, color: COL.ink }),
  ], { isTextBox: true, x: X(1288), y: X(310), w: X(504), h: X(560), margin: 0, valign: "top" });
  s.addNotes("Každý signál sa dá zložiť z vĺn s rôznou frekvenciou – frekvencia hovorí, koľkokrát za sekundu sa zmena zopakuje. Fourierova transformácia nám povie, koľko je v signáli pomalých a koľko rýchlych vĺn. Vľavo vidíte, že signál sily prsta je súčtom pomalých zmien a rýchleho chvenia. V grafe sily sa tieto dve zložky miešajú, ale transformácia ich oddelí: pomalé korekcie sily sú do 4 hertzov, tras od 4 do 15 hertzov. Z jedného signálu tak dostaneme dva parametre – kolísanie sily a tras. Technicky: okno 5 sekúnd, každý prst zvlášť, úsek od 3. do 15. sekundy.");
}

// ------------------------------------------------------------------ 6 parametre
{
  const s = pres.addSlide({ masterName: "BEZOVA" });
  title(s, "Sledované parametre");
  const lists = [
    [128, COL.ef, COL.ef, "EXACT FORCE", ["kolísanie sily", "tras (priemer rúk a horšia ruka)", "podiel trasu",
      "frekvencia trasu", "rytmickosť trasu", "sila prstov", "rovnováha rúk (sila a tras)", "rozdiely medzi prstami"]],
    [980, COL.patient, COL.patientText, "RHYTHM", ["tempo", "pravidelnosť rytmu",
      "sila stlačenia (silnejšia a slabšia ruka)", "rovnováha rúk", "stálosť sily", "oneskorenie medzi rukami",
      "uvoľnenie", "únava (pokles sily a tempa)"]],
  ];
  lists.forEach(([x, border, lc, lab, items]) => {
    card(s, x, 260, 812, 680, border);
    label(s, lab, x + 36, 292, 740, lc);
    s.addText(items.map((t, i) => ({ text: t, options: { breakLine: i < items.length - 1 } })),
      { isTextBox: true, x: X(x + 36), y: X(345), w: X(740), h: X(560), margin: 0, valign: "top", fontFace: FONT,
        fontSize: F(32), color: COL.ink, paraSpaceAfter: 9 });
  });
  s.addNotes("Pre každé cvičenie sme vypočítali desať parametrov. Príbuzné parametre, napríklad sila silnejšej a slabšej ruky, tvoria spolu jeden faktor, takže každé cvičenie má osem faktorov. Pri každom parametri sme testovali, či sa líši medzi zdravými a pacientmi, aj pri rovnakom veku. Rozdiel považujeme za potvrdený, ak je významný pri porovnaní všetkých ľudí aj pri porovnaní v rovnakej vekovej dekáde, po Holmovej korekcii.");
}

// ------------------------------------------------------------------ 7 výsledky EF
{
  const s = pres.addSlide({ masterName: "SVETLA" });
  title(s, "Výsledky · Exact Force");
  subtitle(s, "Pacienti držia silu menej stabilne");
  [["2,6×", "väčšie kolísanie sily", "medián: zdraví 5,4 · pacienti 14,1"],
    ["+67 %", "silnejší tras", "medián: zdraví 0,81 · pacienti 1,35"],
    ["−5 %", "menšia sila prstov", "medián: zdraví 20,0 · pacienti 18,9"]].forEach(([n, t, m], i) => {
    const y = 310 + i * 170;
    text(s, n, null, { x: 128, y, w: 700, h: 80, size: 72, bold: true, color: COL.ef });
    text(s, t, null, { x: 128, y: y + 82, w: 700, h: 44, size: 32, bold: true, color: COL.ink });
    text(s, m, null, { x: 128, y: y + 126, w: 700, h: 34, size: 24, color: COL.muted });
  });
  text(s, "amplitúda v relatívnych jednotkách snímača (×10⁻⁵, sila ×10⁻³)\ntras horšej ruky = tras ruky, ktorá sa chveje viac",
    null, { x: 128, y: 830, w: 760, h: 80, size: 24, color: COL.muted });
  image(s, "obr_ef_parametre.png", 912, 300, 880, 592, "Cvičenie Exact Force: kolísanie sily, tras, tras horšej ruky a sila prstov u zdravých a pacientov");
  s.addNotes("V cvičení Exact Force majú pacienti približne 2,6-krát väčšie kolísanie sily, asi o dve tretiny silnejší tras a o niečo menšiu silu prstov, približne o 5 percent. Snímače nemerajú v newtonoch, ale v relatívnych jednotkách zariadenia, preto uvádzame hlavne pomer medzi skupinami. Tras horšej ruky je tras tej ruky, ktorá sa chveje viac. Každý bod na grafe je jedna osoba, čiara je medián skupiny; kolísanie a tras majú logaritmickú os. Všetky tieto rozdiely platia aj pri porovnaní rovnako starých ľudí. Keď porovnáme ľudí s rovnakou silou prstov, kolísanie sily zostáva u pacientov väčšie.");
}

// ------------------------------------------------------------------ 8 výsledky Rhythm
{
  const s = pres.addSlide({ masterName: "BEZOVA" });
  title(s, "Výsledky · Rhythm");
  subtitle(s, "Pacienti stláčajú pomalšie a nerovnomerne");
  [["1,5 / s", "pomalšie tempo", "zdraví 2,5 → pacienti 1,5 stlačenia za sekundu"],
    ["0,61", "horšia rovnováha rúk", "zdraví 0,84 → pacienti 0,61"],
    ["32,5 ms", "väčšie oneskorenie rúk", "zdraví 20 → pacienti 32,5 ms"]].forEach(([n, t, m], i) => {
    const x = 290 + i * 447;
    text(s, n, null, { x, y: 300, w: 447, h: 80, size: 72, bold: true, color: COL.patientText, align: "center" });
    text(s, t, null, { x, y: 382, w: 447, h: 44, size: 32, bold: true, color: COL.ink, align: "center" });
    text(s, m, null, { x, y: 426, w: 447, h: 34, size: 24, color: COL.muted, align: "center" });
  });
  image(s, "obr_rytmus_parametre.png", 290, 490, 1340, 427, "Cvičenie Rhythm: tempo, rovnováha rúk a oneskorenie medzi rukami u zdravých a pacientov");
  s.addNotes("V cvičení Rhythm pacienti stláčajú pomalšie – jeden a pol stlačenia za sekundu oproti dvom a pol u zdravých. Ich slabšia ruka tlačí v pomere k silnejšej výrazne menej: rovnováha rúk je 0,61 oproti 0,84. A ruky stláčajú menej súčasne: oneskorenie medzi rukami je 32,5 milisekundy oproti 20. Všetky tri rozdiely platia aj pri rovnakom veku. Rovnováha rúk a oneskorenie zostávajú aj vtedy, keď porovnáme ľudí s rovnakým tempom – najspoľahlivejším rozdielom je rovnováha rúk.");
}

// ------------------------------------------------------------------ 9 normy
{
  const s = pres.addSlide({ masterName: "SVETLA" });
  title(s, "Normálne hodnoty");
  subtitle(s, "Normy podľa vekových dekád");
  image(s, "obr_normy.png", 128, 300, 830, 616, "Normálny rozsah zdravých v každej vekovej dekáde a hodnoty pacientov");
  text(s, "25 zo 46", null, { x: 1014, y: 300, w: 778, h: 130, size: 120, bold: true, color: COL.patientText });
  text(s, "pacientov má rovnováhu rúk pod normou", null, { x: 1014, y: 435, w: 778, h: 46, size: 32, bold: true,
    color: COL.ink });
  s.addText(runs([["Norma = rozsah, do ktorého patrí "], ["95 % zdravých", { bold: true }], [" danej dekády."]],
    { fontFace: FONT, fontSize: F(32), color: COL.body }),
  { isTextBox: true, x: X(1014), y: X(515), w: X(778), h: X(90), margin: 0, valign: "top" });
  s.addText(runs([["Ďalej je mimo normy "], ["22 zo 46", { bold: true }],
    [" pacientov pri oneskorení rúk (dlhšie ako norma) a "], ["19 zo 46", { bold: true }],
    [" pri sile prstov (slabšia ako norma)."]], { fontFace: FONT, fontSize: F(32), color: COL.body }),
  { isTextBox: true, x: X(1014), y: X(625), w: X(778), h: X(180), margin: 0, valign: "top" });
  text(s, "V dekádach 30–59 a 80–89 rokov je málo zdravých, ich normy sú len orientačné.", null,
    { x: 1014, y: 830, w: 778, h: 80, size: 24, color: COL.muted });
  s.addNotes("Normálne hodnoty sme určili pre každú vekovú dekádu zvlášť. Modré pásmo je rozsah, do ktorého patrí 95 percent zdravých danej dekády, oranžové body sú pacienti. Najviac pacientov je mimo normy pri rovnováhe rúk – 25 zo 46 je pod normou. Ďalej pri oneskorení medzi rukami a pri sile prstov. Treba povedať, že mimo normy je z definície aj 5 percent zdravých, a v dekádach 30 až 59 a 80 až 89 rokov je zdravých málo, preto sú tieto normy len orientačné. Rovnováha rúk a tras sa s vekom u zdravých nemenia, takže rozdiel u pacientov nie je spôsobený vekom.");
}

// ------------------------------------------------------------------ 10 ROC
{
  const s = pres.addSlide({ masterName: "BEZOVA" });
  title(s, "ROC krivka a AUC");
  subtitle(s, "Ako čítať výsledok klasifikátora");
  image(s, "roc_histogram.png", 128, 300, 540, 375, "Histogram pravdepodobnosti pacienta podľa modelu");
  s.addText(runs([["1. ", { bold: true }], ["Model dá každému pravdepodobnosť, že je pacient. Nad hranicou povie „pacient“."]],
    { fontFace: FONT, fontSize: F(24), color: COL.muted }),
  { isTextBox: true, x: X(128), y: X(690), w: X(540), h: X(80), margin: 0, valign: "top" });
  image(s, "roc_krivka.png", 716, 300, 400, 386, "ROC krivka a plocha pod ňou (AUC)");
  s.addText(runs([["2. ", { bold: true }], ["Každá hranica = jeden bod. Všetky hranice = ROC krivka."]],
    { fontFace: FONT, fontSize: F(24), color: COL.muted }),
  { isTextBox: true, x: X(716), y: X(700), w: X(400), h: X(80), margin: 0, valign: "top" });
  const b = { fontFace: FONT, fontSize: F(28), color: COL.body };
  s.addText([
    ...runs([["citlivosť", { bold: true }], [" = koľko pacientov nájdeme", { breakLine: true }]], b),
    ...runs([[" ", { breakLine: true }]], b),
    ...runs([["špecificita", { bold: true }], [" = koľko zdravých správne označíme", { breakLine: true }]], b),
    ...runs([[" ", { breakLine: true }]], b),
    ...runs([["AUC", { bold: true }], [" = plocha pod krivkou = pravdepodobnosť, že náhodný pacient dostane vyššie skóre ako náhodný zdravý"]], { ...b, color: COL.ink }),
  ], { isTextBox: true, x: X(1164), y: X(300), w: X(628), h: X(420), margin: 0, valign: "top" });
  const cells = [["0,5", "náhoda"], ["0,7", "slušné"], ["0,8", "dobré"], ["0,9", "veľmi dobré · naše 0,89"], ["1", "dokonalé"]];
  cells.forEach(([v, t], i) => {
    const x = 128 + i * 333;
    s.addShape(pres.shapes.RECTANGLE, { x: X(x), y: X(820), w: X(333), h: X(8),
      fill: { color: i === 3 ? COL.healthy : COL.line }, line: { color: i === 3 ? COL.healthy : COL.line, width: 0 } });
    text(s, v, null, { x, y: 842, w: 333, h: 44, size: 32, bold: true, color: COL.ink, align: "center" });
    text(s, t, null, { x, y: 888, w: 333, h: 34, size: 24, color: COL.muted, align: "center" });
  });
  s.addNotes("Predtým, ako ukážeme výsledky klasifikátora, vysvetlíme, ako ich čítať. Model dá každému človeku pravdepodobnosť, že je pacient – vľavo vidíte, že zdraví sú väčšinou vľavo a pacienti vpravo, ale čiastočne sa prekrývajú. Keď zvolíme hranicu, napríklad 0,5, dostaneme citlivosť – koľko pacientov sme našli – a špecificitu – koľko zdravých sme správne označili. ROC krivka ukazuje tieto dve hodnoty pre všetky možné hranice naraz. Čím je krivka bližšie k ľavému hornému rohu, tým lepší model; diagonála je náhoda. AUC je plocha pod krivkou. Dá sa chápať aj tak: je to pravdepodobnosť, že náhodný pacient dostane vyššie skóre ako náhodný zdravý. 0,5 znamená náhodu, 1 dokonalé rozlíšenie. Naše AUC 0,89 znamená, že v 89 zo 100 dvojíc pacient–zdravý model správne určí, kto je pacient.");
}

// ------------------------------------------------------------------ 11 klasifikátor
{
  const s = pres.addSlide({ masterName: "SVETLA" });
  title(s, "Klasifikátor a ablácia");
  subtitle(s, "Obe cvičenia spolu: AUC 0,89");
  image(s, "obr_klasifikator.png", 128, 300, 860, 480, "AUC logistickej regresie: Exact Force 0,79, Rhythm 0,88, obe cvičenia 0,89; model iba z veku 0,68");
  text(s, "logistická regresia · krížová validácia 5 častí × 20 opakovaní · čiara = model iba z veku", null,
    { x: 128, y: 795, w: 860, h: 70, size: 24, color: COL.muted });
  text(s, "Ablácia: AUC z jediného faktora", null, { x: 1044, y: 300, w: 748, h: 50, size: 36, bold: true,
    color: COL.ink });
  [["Exact Force: kolísanie sily", COL.ef, COL.ef, 297, "0,83"], ["Rhythm: sila stlačenia", COL.patientText, COL.patient, 288, "0,82"],
    ["Rhythm: rovnováha rúk", COL.patientText, COL.patient, 261, "0,79"], ["Rhythm: tempo", COL.patientText, COL.patient, 261, "0,79"]]
    .forEach(([lab, lc, bc, w, v], i) => {
      const y = 380 + i * 115;
      text(s, lab, null, { x: 1044, y, w: 748, h: 40, size: 28, bold: true, color: lc });
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: X(1044), y: X(y + 46), w: X(w * 1.4), h: X(44), rectRadius: X(8),
        fill: { color: bc }, line: { color: bc, width: 0 } });
      text(s, v, null, { x: 1044 + w * 1.4 + 20, y: y + 46, w: 160, h: 44, size: 32, bold: true, color: COL.ink,
        valign: "middle" });
    });
  s.addNotes("Teraz už vieme, čo znamená AUC. Na rozlíšenie zdravých a pacientov sme použili logistickú regresiu, lebo je jednoduchá a dá sa vysvetliť, a hodnotili sme ju krížovou validáciou – vždy na ľuďoch, ktorých model pri učení nevidel. Cvičenie Exact Force dosahuje AUC 0,79, cvičenie Rhythm 0,88 a obe spolu 0,89. Samotný vek dosiahne len 0,68, takže úspešnosť nevyplýva z veku. Aj medzi ľuďmi nad 50 rokov, kde sú skupiny rovnako staré, sú výsledky podobné. Random forest dosiahol porovnateľné výsledky. Vpravo je ablačná analýza: AUC modelu, ktorý používa iba jeden faktor. Najsilnejšie sú kolísanie sily z Exact Force a sila stlačenia, rovnováha rúk a tempo z Rhythm. Ak vynecháme jeden faktor, AUC klesne len málo, lebo ostatné ho nahradia.");
}

// ------------------------------------------------------------------ 12 porovnanie
{
  const s = pres.addSlide({ masterName: "BEZOVA" });
  title(s, "Porovnanie cvičení");
  subtitle(s, "Cvičenia zachytia iné prejavy a dopĺňajú sa");
  text(s, "46 pacientov podľa toho, ktoré cvičenie ich rozpozná", null, { x: 128, y: 300, w: 760, h: 34, size: 24,
    color: COL.muted });
  const groups = [[26, COL.ink], [9, COL.patient], [5, COL.ef], [6, COL.dot]];
  let k = 0;
  groups.forEach(([n, color]) => {
    for (let i = 0; i < n; i++, k++) {
      const cx = 128 + (k % 12) * 56, cy = 350 + Math.floor(k / 12) * 56;
      s.addShape(pres.shapes.OVAL, { x: X(cx), y: X(cy), w: X(40), h: X(40), fill: { color },
        line: { color, width: 0 } });
    }
  });
  [["obe: 26", COL.ink, 128, 590], ["len Rhythm: 9", COL.patientText, 480, 590],
    ["len Exact Force: 5", COL.ef, 128, 630], ["ani jedno: 6", COL.muted, 480, 630]].forEach(([t, c, x, y]) => {
    s.addText(runs([["■ ", { color: c }], [t, { color: COL.body }]], { fontFace: FONT, fontSize: F(26) }),
      { isTextBox: true, x: X(x), y: X(y), w: X(340), h: X(36), margin: 0 });
  });
  text(s, "40 zo 46", null, { x: 128, y: 700, w: 760, h: 130, size: 120, bold: true, color: COL.ink });
  s.addText(runs([["rozpozná aspoň jedno cvičenie", { bold: true, color: COL.ink }], [" (samostatne 31 a 35)"]],
    { fontFace: FONT, fontSize: F(32), color: COL.body }),
  { isTextBox: true, x: X(128), y: X(835), w: X(800), h: X(46), margin: 0 });
  [[COL.ef, COL.ef, "EXACT FORCE", "nestabilná sila, tras, menšia sila prstov", null],
    [COL.patient, COL.patientText, "RHYTHM", "spomalenie, nerovnováha a nesúčasnosť rúk", null],
    [COL.healthy, COL.healthyText, "OPAKOVATEĽNOSŤ", "najlepšia: rovnováha rúk (ICC 0,88)", "31 pacientov meraných dvakrát"]]
    .forEach(([border, lc, lab, t, small], i) => {
      const y = 300 + i * 200;
      card(s, 1000, y, 792, small ? 200 : 170, border);
      label(s, lab, 1036, y + 28, 720, lc);
      text(s, t, null, { x: 1036, y: y + 72, w: 720, h: 50, size: 32, color: COL.ink });
      if (small) text(s, small, null, { x: 1036, y: y + 130, w: 720, h: 34, size: 24, color: COL.muted });
    });
  s.addNotes("Obe cvičenia zachytávajú odlišné prejavy ochorenia. Exact Force odhalí nestabilnú silu a tras, Rhythm spomalenie a nerovnováhu rúk. Výsledky jedného cvičenia takmer nesúvisia s výsledkami druhého. Preto sa klasifikátory mýlia na rôznych ľuďoch a navzájom sa dopĺňajú: aspoň jedno cvičenie rozpozná 40 zo 46 pacientov, každé samostatne len 31 a 35. Daňou za to je, že aspoň jedno cvičenie označí za pacienta aj 47 zo 138 zdravých. Pri druhom meraní 31 pacientov sa najlepšie zopakuje rovnováha rúk, ICC 0,88 – preto je najvhodnejšia na sledovanie pacienta v čase.");
}

// ------------------------------------------------------------------ 13 záver
{
  const s = pres.addSlide({ masterName: "SVETLA" });
  title(s, "Záver");
  subtitle(s, "Čo sme zistili");
  const items = [
    [["Pacienti sa líšia v oboch cvičeniach "], ["aj pri rovnakom veku", { bold: true }], ["."]],
    [["Cvičenia sa dopĺňajú: spolu rozlišujú najlepšie, "], ["AUC 0,89", { bold: true }], ["."]],
    [["Na sledovanie v čase: "], ["rovnováha rúk", { bold: true }], [" z cvičenia Rhythm."]],
  ];
  items.forEach((parts, i) => {
    const y = 320 + i * 100;
    s.addShape(pres.shapes.OVAL, { x: X(128), y: X(y), w: X(48), h: X(48), fill: { color: COL.healthy },
      line: { color: COL.healthy, width: 0 } });
    text(s, "✓", null, { x: 128, y, w: 48, h: 48, size: 30, bold: true, color: "FFFFFF", align: "center",
      valign: "middle" });
    s.addText(runs(parts, { fontFace: FONT, fontSize: F(36), color: COL.ink }),
      { isTextBox: true, x: X(200), y: X(y - 2), w: X(1590), h: X(52), margin: 0, valign: "middle" });
  });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: X(128), y: X(660), w: X(1664), h: X(220), rectRadius: X(20),
    fill: { color: COL.bg2 }, line: { color: COL.bg2, width: 0 } });
  label(s, "OBMEDZENIA", 164, 692, 1600, COL.muted);
  text(s, "Málo zdravých vo veku 30–59 a 80–89 rokov · mladší a starší zdraví boli zmeraní na rôznych miestach · klasifikátor nie je overený na nezávislých dátach",
    null, { x: 164, y: 740, w: 1590, h: 120, size: 32 });
  s.addNotes("Na záver: pacienti sa od zdravých líšia v oboch cvičeniach aj pri rovnakom veku – v Exact Force väčším kolísaním sily, silnejším trasom a menšou silou prstov, v Rhythm pomalším tempom, horšou rovnováhou rúk a väčším oneskorením. Cvičenia sa dopĺňajú a spolu rozlišujú skupiny najlepšie, s AUC 0,89. Na sledovanie pacienta v čase je najvhodnejšia rovnováha rúk, ktorá sa pri opakovanom meraní zopakuje najlepšie. Hlavné obmedzenia sú malý počet zdravých v niektorých vekových skupinách a to, že mladší a starší zdraví boli zmeraní na rôznych miestach.");
}

// ------------------------------------------------------------------ 14 ďakujeme
{
  const s = pres.addSlide({ masterName: "TMAVA" });
  text(s, "Ďakujeme za pozornosť", null, { x: 128, y: 380, w: 1664, h: 120, size: 96, bold: true,
    color: COL.darkText, align: "center", objectName: "nadpis" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: X(900), y: X(530), w: X(120), h: X(4), rectRadius: X(2),
    fill: { color: COL.lilac }, line: { color: COL.lilac, width: 0 } });
  text(s, "Maksym Kuznietsov · Dmytro Sholtys · Mykyta Holovchyk", null, { x: 128, y: 570, w: 1664, h: 46, size: 32,
    bold: true, color: COL.darkBody, align: "center" });
  text(s, "Fakulta elektrotechniky a informatiky TUKE · 2026", null, { x: 128, y: 630, w: 1664, h: 40, size: 28,
    color: "9AA1A9", align: "center" });
  s.addNotes("Ďakujeme za pozornosť.");
}

pres.writeFile({ fileName: path.join(HERE, "RehaPiano_prezentacia.pptx") }).then((f) => console.log("uložené:", f));
