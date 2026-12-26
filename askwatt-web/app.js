{
const R = AskWattRepeats, I = AskWattImport, $ = id => document.getElementById(id);
const LINK = window.AskWattLink;                     // set only in the browser panel, which works beside one real Claude chat
const STORE = LINK ? `askwatt:${LINK.chat}` : "askwatt2";
const box = $("text"), doc = $("doc"), pop = $("pop");
const LIMIT = 240000, KEEP = 5;                     // bytes Claude can read at once; deletions kept in the archive
const bytes = s => new TextEncoder().encode(s).length;
const count = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`, about = n => `about ${count(n, "token")}`, size = s => Math.round(s.length / 4);
const el = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };
const icon = (id, label, onclick) => { const b = el("button", { className: "icon", title: label, onclick }); b.setAttribute("aria-label", label);
  b.innerHTML = `<svg><use href="#i-${id}"/></svg>`; return b; };
const say = (bold, ...rest) => $("status").replaceChildren(...(bold ? [el("b", { textContent: bold }), " ", ...rest] : []));
const link = (text, onclick) => el("button", { textContent: text, onclick });

const MODELS = [["claude-fable-5-2", "Fable 5.2", "For the most demanding reasoning"], ["claude-opus-5-6", "Opus 5.6", "For long, complex work"],
  ["claude-sonnet-5-6", "Sonnet 5.6", "Speed and intelligence together"], ["claude-haiku-5-5", "Haiku 5.5", "Fastest, for simple tasks"]];
const EFFORTS = { low: "Low", medium: "Medium", high: "High" };
const modelName = id => MODELS.find(m => m[0] === id)?.[1];

// ---------- what is remembered, only in this browser ----------
let S = { mode: "choose", look: "match", model: "claude-sonnet-5-6", effort: "medium", chats: [], cur: 0, plugins: [], cuts: [], tests: [], log: [] };
let full = false;
function keep() {
  try { localStorage[STORE] = JSON.stringify(S); full = false; }
  catch { if (!full) say("This browser can't save more.", "Delete old chats to make room. This chat works until you close the page."); full = true; }
}
const fresh = () => ({ id: Date.now() + Math.random(), name: "", turns: [] });
let chat = fresh();                                  // the open chat; it joins the list with its first message
const open = c => { chat = c; S.cur = c.id; };

// ---------- switches ----------
function seg(id, value, pick) {
  const paint = v => { for (const b of $(id).children) { b.setAttribute("role", "radio"); b.setAttribute("aria-checked", b.dataset.v === v); } };
  $(id).onclick = e => { const v = e.target.dataset?.v; if (v) { paint(v); pick(v); keep(); } };
  paint(value);
}
function look(v) { S.look = v; v === "match" ? delete document.documentElement.dataset.look : document.documentElement.dataset.look = v; }

// ---------- finding and deleting repeats ----------
let found = null, on = null, spans, cut = [], checked = "", replaceFrom = null;
let past = [], entry = null, closed = true;          // past: one step for Undo per deletion; entry: what was deleted from this text; closed: the user pressed Done
const MOST = 200;                                   // sentences compared by meaning, so a long text does not keep the computer busy

function editing(yes) {
  if (yes) { shut(); found = null; }
  box.hidden = !yes; doc.hidden = $("review").hidden = yes; $("reduce").disabled = !yes;
}
function reduce() {
  if (!box.value.trim()) return say("Nothing to reduce.", "Paste or type your text first.");
  closed = false;
  const sure = S.mode === "auto" ? R.find(box.value) : [];
  if (sure.length) del(sure.map(f => ({ ...f, save: R.tokens([f]) })));
  suggest(sure.length);
}
// Shows the copies at once, then adds sentences that only mean the same. The user decides about each of them.
async function suggest(deleted) {
  const text = box.value, list = R.unique(text), add = l => l.map(f => ({ ...f, save: R.tokens([f]) }));
  const copies = add(R.find(text, true));
  if (copies.length) { found = copies; review(); } else if (!deleted) say("Looking for reworded sentences…");
  const like = list.length > 1 && list.length <= MOST ? add(await reworded(list)) : [];
  if (busy || closed) return;                         // the user moved on
  if (box.value !== text) return past.length && box.value === checked ? suggest(true) : undefined;     // something was deleted meanwhile: look again
  if (like.length) { const open = on; shut(); found = copies.concat(like).sort((a, b) => a.start - b.start); review(); if (open) show(open); }
  else if (!copies.length && !deleted) say("Nothing to reduce.", list.length > MOST ? `No sentence appears twice. Texts over ${MOST} sentences are checked only for exact copies.` : "No repeated or reworded sentences.");
}
async function reworded(list) {
  const s = await compare({ all: list.map(x => x.text) }), stay = [], out = [];
  if (!s) return out;
  list.forEach((x, i) => {
    const near = stay.reduce((b, j) => b < 0 || s[i][j] > s[i][b] ? j : b, -1);
    // short sentences score lower even when they mean the same; both cutoffs were chosen by hand
    if (near >= 0 && s[i][near] >= (x.text.split(" ").length <= 8 ? 0.65 : 0.8) && AskWattRules(list[near].text, x.text)) out.push({ ...x, first: list[near], like: true });
    else stay.push(i);
  });
  return out;
}
const deletedNow = () => entry ? `Deleted ${count(entry.items.length, "repeat")}, ${about(entry.save)} saved.` : "";
function tally() {
  const all = found.length;
  $("apply").textContent = all > 1 ? `Delete all ${all}` : "Delete it";
  say(deletedNow() || `${count(all, "repeat")} found.`, (entry ? `${all} left. ` : "") + `Click one to look at it, or press Done to keep ${all > 1 ? "them" : "it"}.`
    + (found.some(f => f.like) ? " A dashed box only means about the same, so read it first." : ""));
}
function review(stay) {                              // stay: keep the place in the text
  const top = doc.scrollTop;
  const text = box.value, hits = new Set(found.map(f => f.start)), firsts = new Map(found.filter(f => !hits.has(f.first.start)).map(f => [f.first.start, f.first]));
  let pos = 0; spans = new Map(); doc.replaceChildren();
  for (const p of [...found, ...firsts.values()].sort((a, b) => a.start - b.start)) {
    const end = p.start + text.slice(p.start, p.end).trimEnd().length, s = el("span", { textContent: text.slice(p.start, end), className: !p.first ? "first" : `hit${p.like ? " like" : ""}` });
    doc.append(text.slice(pos, p.start), s); spans.set(p.start, s); pos = end;
    if (!p.first) continue;
    s.tabIndex = 0; s.setAttribute("role", "button"); s.title = `Saves ${about(p.save)}`;
    s.onclick = e => { e.stopPropagation(); on === p ? shut() : show(p); };
    s.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); s.click(); } };
  }
  doc.append(text.slice(pos)); editing(false); tally();
  doc.scrollTop = stay ? top : doc.querySelector(".hit").getBoundingClientRect().top - doc.getBoundingClientRect().top - 50;
}
const light = (f, yes) => { spans.get(f.start).classList.toggle("on", yes); spans.get(f.first.start).classList.toggle("ref", yes); };
function shut() { if (on) light(on, false); on = null; pop.classList.remove("open"); }
function show(f) {
  if (on) light(on, false);                          // one popup at a time
  on = f; light(f, true);
  const x = icon("x", "Close", shut); x.className = "x";
  pop.replaceChildren(x, el("b", { textContent: `Saves ${about(f.save)}` }),
    el("p", { textContent: f.like ? "Means about the same as an earlier sentence. Check that you lose nothing." : "Exact copy of a sentence earlier in your text." }),
    el("button", { textContent: "Delete it", onclick: () => del([f]) }), " ",
    el("button", { textContent: "See first", onclick: () => spans.get(f.first.start).scrollIntoView({ block: "center", behavior: "smooth" }) }));
  place(); pop.classList.add("open");
}
// beside the message box when there is room, otherwise above or below it, so it never covers another highlight
function place() {
  if (!on) return;
  const b = $("box").getBoundingClientRect(), room = (innerWidth > 1239 ? $("save").getBoundingClientRect().left : innerWidth) - b.right - 18, side = room >= 184;
  pop.style.width = side ? `${Math.min(222, room)}px` : "";
  const d = doc.getBoundingClientRect(), r = spans.get(on.start).getClientRects()[0], h = pop.offsetHeight;
  const y = side ? Math.min(Math.max(r.top, d.top), d.bottom) - 8 : b.top - h - 8 < 8 ? b.bottom + 8 : b.top - h - 8;
  pop.style.left = `${side ? b.width + 10 : Math.max(0, Math.min(r.left - b.left, b.width - pop.offsetWidth))}px`;
  pop.style.top = `${Math.max(8, Math.min(y, innerHeight - h - 8)) - b.top}px`;
}
doc.onscroll = place; addEventListener("resize", () => { if (on) place(); else pop.style.left = 0; });

// Deletes at once. The other suggestions stay on screen, and Undo steps back through the deletions.
function del(list) {
  const old = box.value, gone = f => list.find(d => d.start === f.start), move = n => n - list.reduce((sum, d) => sum + (d.end <= n ? d.end - d.start : 0), 0);
  const left = (found || []).filter(f => !gone(f)).map(f => {
    let { first, like } = f;
    for (let d; (d = gone(first)); first = d.first) like ||= d.like;             // its earlier sentence is gone too: point to the one before
    return { ...f, like, start: move(f.start), end: move(f.end), first: { ...first, start: move(first.start), end: move(first.end) } };
  });
  past.push({ text: old, found, cut, items: entry?.items || [], save: entry?.save || 0 });
  if (!entry) { S.cuts.unshift(entry = { at: Date.now() }); S.cuts.length = Math.min(S.cuts.length, KEEP); }
  cut = cut.concat(list);
  entry.items = past.at(-1).items.concat(list.map(f => ({ text: f.text.slice(0, 600), save: f.save }))); entry.save = R.tokens(cut);
  shut(); box.value = checked = R.remove(old, list);
  if (left.length) { found = left; review(true); doc.focus({ preventScroll: true }); } else { editing(true); say(deletedNow()); }
  showCuts(); kept();
}
function undo() {
  const p = past.pop();
  shut(); box.value = checked = p.text; cut = p.cut; Object.assign(entry, { items: p.items, save: p.save });
  if (entry.items.length) showCuts(); else { S.cuts = S.cuts.filter(c => c !== entry); entry = null; $("cuts").hidden = true; }
  if (p.found) { closed = false; found = p.found; review(); } else { closed = true; editing(true); }
  if (!past.length) say("Your original text is back.", p.found ? "Click a repeat to look at it, or press Done." : "");
  kept();
}
function done() {                                    // leaves the suggestions; the text stays here and nothing is sent
  closed = true; shut(); past.forEach(p => { p.found = null; }); editing(true); checked = box.value;
  say(deletedNow() || "Nothing deleted.", LINK ? "Nothing was sent. Keep editing, or press Put in chat when you are ready." : "Nothing was sent. You can edit or send your text."); box.focus();
}
const kept = () => { $("undo").hidden = !past.length; if (LINK) S.draft = box.value; keep(); };
const forget = () => { past = []; entry = null; closed = true; $("undo").hidden = true; settled = ""; moving = null; if (LINK) { $("check").hidden = true; $("send").disabled = false; } };     // the text changed, so the steps no longer fit
// the newest deletion, with up to four older ones folded away
function showCuts(jump) {
  const items = c => el("ul", {}, ...c.items.map(i => el("li", {}, i.text + " ", el("span", { textContent: `${i.save} tokens` }))));
  const [now, ...old] = S.cuts;
  if (!now) return say("Nothing deleted yet.");
  const x = icon("x", "Close", () => { $("cuts").hidden = true; });
  const top = el("div", { className: "top" }, el("b", { textContent: `Deleted ${count(now.items.length, "repeat")}, ${about(now.save)} saved` }));
  top.append(x);
  $("cuts").replaceChildren(top, items(now));
  if (old.length) $("cuts").append(el("details", {}, el("summary", { textContent: `Earlier deletions (${old.length})` }),
    ...old.map(c => el("div", {}, el("p", { textContent: `${new Date(c.at).toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" })}, ${about(c.save)}` }), items(c)))));
  $("cuts").hidden = false; if (jump) $("cuts").scrollIntoView({ block: "center" });
}

// ---------- overthink less: the lowest effort level that passed shared tests ----------
const NEED = 29, CUTOFF = 0.55, LEVELS = ["low", "medium", "high", "extra", "max"];   // 29 tests: Section 3.3 of the paper; the cutoff was chosen by hand
const NAME = { low: "Low", medium: "Medium", high: "High", extra: "Extra", max: "Max" };
// questions about health, law and safety keep their setting
const CAREFUL = /\b(health|medic\w*|medicine|doctor|nurse|hospital|patients?|pills?|dos(e|es|age)|drugs?|tablets?|mg|vaccin\w*|symptom\w*|diagnos\w*|disease|infection|allerg\w*|asthma|insulin|diabet\w*|cancer|heart|blood|pain|fever|pregnan\w*|baby|surgery|therapy|depress\w*|anxi\w*|suicid\w*|self-harm|overdose|poison\w*|toxic|bleach|chemicals?|legal\w*|laws?|lawyer|attorney|court|sue|lawsuit|contract|lease|visa|immigration|arrest\w*|police|crime|criminal|rights|tax(es)?|custody|divorce|safe|safety|danger\w*|emergency|injur\w*|burn\w*|chok\w*|electric shock|gas leak|carbon monoxide|fire|weapon|gun|warning|hazard\w*|infant|newborn|formula|highway|driving|trailer|tow(ing)?|brak(e|es|ing)|tires?|construction|harness\w*|hard hats?|space heater)\b/i;
const allTests = () => AskWattTasks.concat(S.tests);

// Only the question is compared, because a long article would hide what the user is really asking.
function question(text) {
  const short = s => s && s.split(/\s+/).length <= 60, t = text.trim();
  if (short(t)) return t;
  const parts = t.split(/\n+/).map(s => s.trim()).filter(Boolean), ends = [parts.at(-1), parts[0]].filter(short);
  return ends.find(s => s.endsWith("?")) || ends[0] || "";
}
let worker, asked = 0, work = 0;                     // work: seconds AskWatt itself has computed since the last message
const waiting = new Map();
const scores = text => compare({ text, tasks: allTests().map(t => t.task) });
function compare(question) {
  try {
    if (!worker) {
      worker = new Worker("match.js");
      worker.onmessage = ({ data: d }) => { work += d.seconds || 0; waiting.get(d.id)?.(d.scores || null); waiting.delete(d.id); };
      worker.onerror = () => { for (const done of waiting.values()) done(null); waiting.clear(); };
    }
    return new Promise(done => { waiting.set(++asked, done); worker.postMessage({ id: asked, ...question }); });
  } catch { return Promise.resolve(null); }
}
// What the list says about this message: {level, type, task, right, tests, auto}, {careful} or null when nothing is similar
async function match(text, from) {
  const q = question(text);
  if (!q || from === "low") return null;
  const s = await scores(q), list = allTests();
  if (!s) return null;
  const best = s.indexOf(Math.max(...s));
  if (s[best] < CUTOFF || !list[best]) return null;
  const { type, task } = list[best], same = list.filter(t => t.type === type);
  for (const level of LEVELS.slice(0, LEVELS.indexOf(from))) {        // lowest first, and never above the user's own level
    const runs = same.map(t => t.levels[level]).filter(Boolean), tests = runs.reduce((n, r) => n + r.tests, 0), right = runs.reduce((n, r) => n + r.right, 0);
    if (tests && right === tests) return CAREFUL.test(text) ? { careful: true } : { level, type, task, tests, right, auto: tests >= NEED };
  }
  return null;
}
let tip = null, tipText = "", tipTimer;              // the suggestion for the text in the box; tip.use when the user took it
const alone = m => m.auto && S.mode === "auto" && !LINK;   // chosen without asking; in the panel the user presses a button first
// For questions unlike any tested task: a short one with no sign of hard work gets "medium", Claude's own default, anything else keeps its level. Rule chosen by hand.
const HARD = /\b(pro(ve|of)|deriv\w*|debug\w*|code|coding|program\w*|script|function|algorithm|software|python|java\w*|sql|analy[sz]\w*|essay|thesis|report|research\w*|compar\w*|contrast|evaluat\w*|critique|assess\w*|design\w*|strateg\w*|plan\w*|step.by.step|optimi[sz]\w*|solve|equation\w*|integral\w*|theorem|probabilit\w*|statistic\w*|physics|chemistry|apps?|games?|websites?|build\w*|3d|invest\w*|financ\w*|mortgage|compound\w*|explain|why|justify|argu\w*|every|each|all|both|then|after|before|if|unless|without|exactly|respectively)\b|```|https?:/i;
const simple = text => { const t = text.trim(); return t.split(/\s+/).length <= 20 && !t.includes("\n") && (t.match(/\d[\d.,]*/g) || []).length <= 2 && !HARD.test(t); };
// The level for this message. Without "Start at max" it is never above Claude's own level. With it, each message starts from max.
const from4 = () => LINK && S.top ? "max" : S.effort;
function goal(m, text, at) {
  if (!at || !S.top && ["low", "medium"].includes(at)) return at;
  const top = S.top ? "max" : at;
  return m?.careful ? top : m ? (HARD.test(question(text)) ? top : m.level) : simple(text) ? "medium" : top;
}
function hint() {
  const h = $("hint"), low = LINK && S.back && !S.top;        // low: the panel lowered this chat, and it stays low until the user goes back
  h.hidden = !low && (!tip && !LINK || S.mode === "off") || !!busy;
  if (h.hidden) return;
  const use = level => el("button", { textContent: `Use ${level} effort`, onclick: () => LINK.change(level) });
  if (low) return h.replaceChildren(el("span", {}, el("b", { textContent: `${NAME[S.effort]} effort` }), " is on in Claude for your next messages too. Go back for harder questions."),
    el("button", { textContent: `Back to ${S.back}`, onclick: () => LINK.change(S.back) }));
  if (LINK?.level && S.top) {
    const at = LINK.level, text = box.value.trim(), looked = text.length >= 8 && tipText === box.value, g = looked && goal(tip, text, at);
    h.replaceChildren(looked ? el("span", {}, el("b", { textContent: `We recommend ${g} effort.` }), g === at ? " Claude is already on it." : g === "max" ? " This may be a hard or sensitive question." : " This looks like an easy question.")
      : el("span", {}, "Claude is on ", el("b", { textContent: `${NAME[at]} effort` }), text.length < 8 ? ". Each message starts from max, and AskWatt lowers it when less may be enough." : ". Checking your question…"));
    if (looked && g !== at) h.append(use(g));
    return;
  }
  if (LINK?.level === "medium") return h.replaceChildren(el("span", {}, el("b", { textContent: "We recommend medium effort." }), " Claude is already on it. In our tests, low effort saved almost nothing more."));
  if (tip?.careful) return h.replaceChildren(el("span", { textContent: "This may be a health, legal or safety question, so AskWatt leaves your effort level alone." }));
  const at = LINK?.level, text = box.value.trim(), looked = text.length >= 8 && tipText === box.value;
  const we = level => el("b", { textContent: `We recommend ${level} effort.` });
  if (LINK && at !== "low" && looked && (tip ? HARD.test(question(text)) : at && !simple(text)))        // similar words do not make a hard question easy
    return h.replaceChildren(at ? el("span", {}, we(at), " Claude is already on it.") : el("span", { textContent: "This looks like a harder question, so keep your effort level." }));
  if (!tip) {                                        // the panel always says where Claude's level stands
    h.replaceChildren(!at ? el("span", { textContent: "AskWatt sees no effort level for the Claude model in this chat, so there is nothing to lower." })
      : at === "low" ? el("span", {}, "Claude is on ", el("b", { textContent: "Low effort" }), ", its lowest level.")
      : looked ? el("span", {}, we("medium"), " This looks like a short, simple question.")
      : el("span", {}, "Claude is on ", el("b", { textContent: `${NAME[at]} effort` }), text.length < 8 ? ". Write your message to get a recommendation." : ". Checking your question…"));
    if (looked && at && at !== "low") h.append(use("medium"));
    return;
  }
  const line = el("span"), tests = `${tip.right} of ${tip.tests} shared ${tip.tests === 1 ? "test was" : "tests were"} correct`;
  if (tip.use) line.append(el("b", { textContent: `${NAME[tip.level]} effort` }), " will be used for this message.");
  else if (alone(tip)) line.append(el("b", { textContent: `${NAME[tip.level]} effort` }), ` will be chosen automatically. ${tests}.`);
  else line.append(we(tip.level), ` Similar to “${tip.task}” (${tests}${tip.auto || LINK ? "" : `, and it needs ${NEED} to be chosen automatically`}).`);
  h.replaceChildren(line);
  if (LINK && !LINK.level) line.append(" If this chat is set higher, lower it in Claude's own menu.");
  if (LINK?.level) h.append(use(tip.level));
  if (!alone(tip) && !LINK) h.append(el("button", { textContent: tip.use ? "Undo" : `Use ${tip.level} effort`, onclick: () => { tip.use = !tip.use; hint(); } }));
}
// The last look before a message goes to the chat: is Claude on a higher level than it needs? If so, the user decides first.
let settled = "", moving = null;                     // settled: the text whose level the user chose; moving: puts it in the chat once Claude's level has changed
async function checked4(content) {
  const text = box.value, at = LINK.level, box4 = $("check"), stop = () => { box4.hidden = true; $("send").disabled = false; };
  clearTimeout(tipTimer); $("send").disabled = true; box4.hidden = false;
  box4.replaceChildren(el("span", {}, el("b", { textContent: "Checking the effort level…" })));
  const [m] = await Promise.all([!S.top && ["low", "medium"].includes(at) ? null : advice(text, from4()), new Promise(r => setTimeout(r, 700))]);     // long enough to read
  if (box.value !== text || LINK.level !== at) return stop();
  const level = goal(m, text, at), up = LEVELS.indexOf(level) > LEVELS.indexOf(at);
  tip = m; tipText = text; hint();
  if (level === at) { stop(); return hand(content); }
  const go = f => () => { stop(); settled = text; f(); };
  box4.replaceChildren(el("span", {}, el("b", { textContent: `We recommend ${level} effort.` }), up ? ` Claude is on ${NAME[at]}. This may be a hard or sensitive question. Warning: max can use 4 times or more of your Claude usage, and more electricity.` : ` Claude is on ${NAME[at]}, which may use more electricity than this question needs.`),
    el("button", { className: "yes", textContent: `Use ${level} and put in chat`, onclick: go(() => { moving = () => hand(content); say(`Changing Claude to ${level}…`); LINK.change(level); }) }),
    el("button", { textContent: `Keep ${at}`, onclick: go(() => hand(content)) }));
}
function hand(content) {
  S.wait = { read: R.tokens(cut), wrote: S.back && !S.top && S.low === box.value ? fewer(S.type, S.back, S.effort) : 0 }; keep();
  say("Putting it in your chat…"); LINK.put(content);
}
const advice = async (text, from) => await match(text, from) || (LINK && CAREFUL.test(question(text)) ? { careful: true } : null);
function look4() {                                   // a moment after the user stops typing
  clearTimeout(tipTimer);
  const text = box.value;
  if (text !== tipText) { tip = null; tipText = ""; hint(); }
  if (S.mode === "off" || text.trim().length < 8 || !S.top && ["low", "medium"].includes(LINK?.level)) return;     // nothing left to save, so no work either
  tipTimer = setTimeout(async () => { const from = from4(), m = await advice(text, from); if (box.value === text && from4() === from) { tip = m; tipText = text; hint(); } }, 500);
}

// ---------- estimated savings ----------
const watt = e => e.read * 0.8 / 3600 + e.wrote * 0.0006 - e.own * 15 / 3600;                        // watt-hours
function fewer(type, from, level) {                  // tokens not written, from the tests of this type of task
  const mean = l => { const n = AskWattTasks.filter(t => t.type === type && t.levels[l]).map(t => t.levels[l].tokens); return n.length ? n.reduce((a, b) => a + b) / n.length : NaN; };
  return Math.max(0, Math.round(mean(from === "high" || from === "extra" ? "max" : from) - mean(level))) || 0;
}
function savings() {
  const monday = new Date(); monday.setHours(0, 0, 0, 0); monday.setDate(monday.getDate() - (monday.getDay() + 6) % 7);
  const sum = l => l.reduce((a, e) => ({ read: a.read + e.read, wrote: a.wrote + e.wrote, own: a.own + e.own }), { read: 0, wrote: 0, own: 0 });
  const energy = w => { const a = Math.abs(w), s = w < 0 ? "−" : ""; return a >= 1000 ? `${s}${(a / 1000).toFixed(1)} kWh` : `${s}${a === 0 ? 0 : a < 0.095 ? Number(a.toPrecision(1)) : a.toFixed(1)} Wh`; };
  const put = (id, e, n = 1) => { const t = (e.read + e.wrote) * n; $("s" + id).textContent = `${t < 0 ? "−" : ""}${count(Math.abs(t), "token").replace(/\d+/, d => Number(d).toLocaleString())}`; $("e" + id).textContent = energy(watt(e) * n); };
  const week = sum(S.log.filter(e => e.at >= +monday));
  put("Now", sum(S.log.slice(-1))); put("Week", week); put("Group", week, 500);
}
function record(e) { S.log = S.log.filter(x => x.at > Date.now() - 14 * 864e5).concat({ at: Date.now(), read: 0, wrote: 0, own: work, ...e }); work = 0; savings(); }

// ---------- the chat ----------
let pics = [], busy = null;                          // busy: {chat, ctl, text} while Claude answers

function render(node, text) {
  if (window.marked && window.DOMPurify) {
    node.className = "ai";
    node.innerHTML = DOMPurify.sanitize(marked.parse(text), { FORBID_TAGS: ["style", "form", "input", "button", "textarea", "select", "img", "video", "audio", "svg"], FORBID_ATTR: ["style", "class", "id"] });
    for (const a of node.querySelectorAll("a")) { if (!/^https?:/i.test(a.getAttribute("href") || "")) a.removeAttribute("href"); a.target = "_blank"; a.rel = "noopener"; }
  } else { node.className = "ai plain"; node.textContent = text; }
}
async function copy(text, b) {
  try { await navigator.clipboard.writeText(text); b.title = "Copied"; say("Copied."); } catch { say("Copying was blocked.", "Select the text and press Ctrl+C."); }
}
function draw() {
  const list = $("chat"), last = chat.turns.length - 1, idle = !busy;
  list.replaceChildren();
  chat.turns.forEach((t, i) => {
    const act = el("div", { className: t.role === "user" ? "act r" : "act" }), n = el("div");
    if (t.role === "user") {
      n.className = "me"; n.textContent = t.content;
      const facts = [t.pics && count(t.pics, "picture"), t.saved && `${about(t.saved)} saved`].filter(Boolean).join(", ");
      if (facts) act.append(el("span", { textContent: facts }));
      if (idle) act.append(icon("edit", "Edit this message", () => edit(i)));
    } else {
      render(n, t.content);
      if (t.sources?.length) { n.append(el("p", { className: "src" }, ...t.sources.filter(s => /^https?:/i.test(s.url)).map(s => el("a", { href: s.url, target: "_blank", rel: "noopener", textContent: s.title || s.url })))); }
    }
    act.append(icon("copy", "Copy", e => copy(t.content, e.currentTarget)));
    if (t.role === "assistant") {
      if (idle && i === last && i > 0) act.append(icon("retry", "Try again", () => again()));
      if (t.by) act.append(el("span", { textContent: t.by }));
    }
    list.append(n);
    if (t.low) {
      const { level, from, auto, right, tests } = t.low, card = el("div", { className: "effort" }, el("div", {}, el("b", { textContent: `${NAME[level]} effort` }), auto ? " was chosen automatically" : " was used, as you chose",
        el("span", { textContent: `${right} of ${tests} shared ${tests === 1 ? "test was" : "tests were"} correct` })));
      if (idle && i === last) card.append(el("button", { textContent: "Try harder", title: `Ask again at ${from} effort`, onclick: () => harder(t) }));
      list.append(card);
    }
    list.append(act);
  });
  if (busy?.chat === chat) { busy.node = el("div"); busy.text ? render(busy.node, busy.text) : Object.assign(busy.node, { className: "ai wait", textContent: "Thinking…" }); list.append(busy.node); }
  $("intro").hidden = !!chat.turns.length;
  $("title").textContent = chat.name || "New chat";
  const saved = chat.turns.reduce((n, t) => n + (t.saved || 0), 0);
  $("saved").hidden = !S.cuts.length && !LINK; $("saved").textContent = LINK ? "Deleted text" : saved ? `${saved} tokens saved` : "Recent deletions";
  $("send").hidden = !idle; $("stop").hidden = idle; hint();
  sidebar();
}
function sidebar() {
  $("list").replaceChildren(...S.chats.map(c => {
    const row = el("div", { className: c === chat ? "chat now" : "chat" });
    const name = el("button", { textContent: c.name, title: c.name, onclick: () => { document.body.classList.remove("nav"); if (c !== chat) { clear(); open(c); draw(); bottom(); keep(); } } });
    row.append(name, icon("edit", "Rename", () => {
      const f = el("input", { value: c.name, onkeydown: e => { if (e.key === "Enter") f.blur(); if (e.key === "Escape") { f.value = c.name; f.blur(); } },
        onblur: () => { c.name = f.value.trim() || c.name; keep(); draw(); } });
      f.setAttribute("aria-label", "Chat name"); row.replaceChildren(f); f.select();
    }), icon("bin", "Delete chat", () => {
      const at = S.chats.indexOf(c); S.chats.splice(at, 1);
      if (busy?.chat === c) busy.ctl.abort();
      if (c === chat) { clear(); open(fresh()); }
      keep(); draw(); say("Chat deleted.", link("Undo", () => { S.chats.splice(at, 0, c); open(c); keep(); draw(); say(); }));
    }));
    return row;
  }));
}
const bottom = () => { $("main").scrollTop = $("main").scrollHeight; };
const near = () => $("main").scrollHeight - $("main").scrollTop - $("main").clientHeight < 90;
function clear() { editing(true); box.value = ""; checked = ""; forget(); cut = []; replaceFrom = null; pics = []; thumbs(); say(); $("cuts").hidden = true; tip = null; tipText = ""; hint(); }
function edit(i) {
  clear(); box.value = checked = chat.turns[i].content; replaceFrom = i; box.focus();
  say("Editing your message.", "Sending replaces it and everything after it. ", link("Cancel", clear));
}

const ready = window.claude?.use ? window.claude.use("sample").catch(() => null) : Promise.resolve(null);
let limits = null;
ready.then(async s => { limits = await s?.limits?.().catch(() => null); $("web").hidden = !limits?.webSearch; });
const WHY = { rate_limited: "Your Claude account has reached a limit. Try again later.", session_expired: "Please sign in to Claude again.", refused: "Claude declined this message. Try changing it.",
  prompt_too_large: "This text is too long to send at once.", empty_completion: "Claude had no answer. Try a simpler question.", images_unavailable: "Pictures can't be sent from here.", image_rejected: "Claude can't read this picture. Try another one." };
const OFF = "Claude's replies are not available here. Open this page on claude.ai, sign in and allow it to use Claude. You can still reduce and copy your text.";

// Everything Claude needs to read: plugins that are on, then the chat, newest parts first if it is too long
function talk(c) {
  const rules = S.plugins.filter(p => p.on).map(p => `# ${p.name}\n${p.text}`).join("\n\n");
  let list = c.turns.map(t => ({ role: t.role, content: (t.full || t.content) + (t.pics ? `\n\n(${count(t.pics, "picture")} attached)` : "") }));
  const lead = rules ? [{ role: "user", content: `Follow these instructions, which I turned on, whenever they fit my message:\n\n${rules}` }] : [];
  while (list.length > 1 && bytes(lead.concat(list).map(t => t.content).join("")) > LIMIT) list.shift();
  if (list[0].role !== "user" && !lead.length) list.unshift({ role: "user", content: "(Our earlier chat continues here.)" });
  return { list: lead.concat(list), shortened: list.length < c.turns.length };
}
async function ask(c, undoTurns, draft, images, plan = {}) {
  const ctl = new AbortController(), me = busy = { chat: c, ctl, text: "" }, web = $("web").getAttribute("aria-pressed") === "true";
  draw(); bottom();
  const { list, shortened } = talk(c), want = S.model, mine = c.turns.at(-1);
  let low = null;
  const end = (text, r) => { c.turns.push({ role: "assistant", content: text, sources: r?.sources, ...(low && { low }), by: r ? (r.modelApplied ? modelName(r.modelApplied) || r.modelApplied : `${modelName(want)} was not available, so Claude's standard model answered`) : "" }); };
  let message = null;
  try {
    const sample = await ready;
    if (!sample) throw { code: "not_granted" };
    let level = plan.level || S.effort;
    if (!plan.level && S.mode !== "off") {           // a match that takes too long is skipped, and the user's own level stays
      const m = plan.tip !== undefined ? plan.tip : await Promise.race([match(mine.content, level), new Promise(r => setTimeout(r, 1500, null))]);
      if (m?.level && (m.use || alone(m))) { low = { level: m.level, from: level, type: m.type, right: m.right, tests: m.tests, auto: !m.use }; level = m.level; }
      if (ctl.signal.aborted) throw { code: "cancelled" };
    }
    const r = await sample(list, { model: want, effort: level, cache: false, signal: ctl.signal, ...(web && { webSearch: true }), ...(images.length && { images }),
      onText: ({ text }) => { me.text = text; if (chat === c && me.node) { const n = near(); render(me.node, text); if (n) bottom(); } } });
    end(r.text, r);
    record({ read: plan.level ? 0 : mine.saved || 0, wrote: (plan.lost || 0) + (low ? fewer(low.type, low.from, low.level) : 0) });
    if (r.truncated) message = ["The answer was cut short.", "Ask Claude to continue."];
    else if (shortened) message = ["This chat is very long.", "Claude read only the newest part."];
  } catch (e) {
    if (e?.text && e.code !== "refused") { end(e.text); message = [e.code === "cancelled" ? "Stopped." : "The answer was interrupted."]; }
    else {                                           // nothing came back: undo the send
      c.turns = undoTurns;
      if (!c.turns.length) S.chats = S.chats.filter(x => x !== c);
      if (draft && chat === c && !box.value) { box.value = checked = draft; pics = images; thumbs(); }
      message = e?.code === "cancelled" ? ["Stopped.", draft ? "Your message is back in the box." : ""] : ["Not sent.", WHY[e?.code] || (/^(not_|sampling_|capability_)/.test(e?.code) ? OFF : "Something went wrong. Please try again.")];
    }
  }
  busy = null; keep();
  const n = near(); draw(); if (n) bottom();
  if (message) say(...message);
}
// Back to the original level. The first answer was then extra work, so it counts against the savings.
function harder(t) { again({ level: t.low.from, lost: -fewer(t.low.type, t.low.from, t.low.level) - size(t.content) }); }
function again(plan) {
  const old = chat.turns.slice(); let i = chat.turns.length - 1;
  while (i > 0 && chat.turns[i].role === "assistant") i--;
  chat.turns = chat.turns.slice(0, i + 1); say(); ask(chat, old, "", [], plan);
}
// "/name request" uses one plugin once
function expand(text) {
  const m = text.match(/^\/([\w:-]+)\s*([\s\S]*)$/), p = m && S.plugins.find(p => p.name === m[1].toLowerCase());
  return p ? (p.text.includes("$ARGUMENTS") ? p.text.replaceAll("$ARGUMENTS", () => m[2]) : `${p.text}\n\n${m[2]}`) : "";
}
function send() {
  if (busy || LINK && !$("check").hidden) return;      // the effort question waits for an answer
  let popped = false;
  if (found) { closed = true; shut(); editing(true); }     // the suggestions that are left stay in the text
  else if (S.mode !== "off" && box.value !== checked && R.find(box.value, S.mode === "choose").length) {
    const list = R.find(box.value, S.mode === "choose").map(f => ({ ...f, save: R.tokens([f]) }));
    if (S.mode === "choose") { found = list; closed = false; review(); checked = box.value; return say(`${count(found.length, "repeat")} found.`, "Delete the ones you want, then press send again."); }
    del(list);
    popped = true;
  }
  const content = box.value.trim() || (pics.length ? "What is in this picture?" : "");
  if (!content) return say("Write a message first.");
  if (bytes(content) > LIMIT) return say("Not sent.", WHY.prompt_too_large);
  if (LINK) {                                        // the panel hands the text to the real chat, where the user presses Send
    return S.mode === "off" || settled === box.value ? hand(content) : checked4(content);
  }
  const undoTurns = chat.turns, draft = box.value, images = pics, full = expand(content), plan = tip && tipText === box.value ? { tip } : {};
  chat.turns = chat.turns.slice(0, replaceFrom ?? undefined).concat({ role: "user", content, ...(full && { full }), ...(images.length && { pics: images.length }), ...(cut.length && { saved: R.tokens(cut) }) });
  if (!S.chats.includes(chat)) { S.chats.unshift(chat); S.cur = chat.id; }
  chat.name ||= content.replace(/\s+/g, " ").slice(0, 90);
  clear(); if (popped) showCuts();
  keep(); ask(chat, undoTurns, draft, images, plan);
}

// ---------- files and pictures ----------
function thumbs() {
  $("pics").hidden = !pics.length;
  $("pics").replaceChildren(...pics.map(p => { const src = URL.createObjectURL(p); return el("div", {}, el("img", { src, alt: p.name || "Picture", onload: () => URL.revokeObjectURL(src) }), icon("x", "Remove picture", () => { pics = pics.filter(q => q !== p); thumbs(); })); }));
}
async function add(files) {
  for (const f of files) {
    if (/^image\/(png|jpeg|webp|gif)$/.test(f.type)) { if (limits?.images && pics.length < limits.images.maxCount) pics = pics.concat(f); else say("Pictures can't be sent from here."); continue; }
    if (f.size > LIMIT || !/^text\/|json|javascript|x-tex/.test(f.type) && !/\.(txt|md|csv|json|html|py|js|tex|log)$/i.test(f.name)) { say(`${f.name} can't be added.`, "Use a picture or a text file under 240 KB."); continue; }
    editing(true); box.value += `${box.value.trim() ? "\n\n" : ""}${await f.text()}\n`; say(`${f.name} added.`, "Press Reduce to look for repeats.");
  }
  thumbs();
}

// ---------- importing ----------
function bring(c) {
  clear(); const made = { ...fresh(), name: c.name, turns: c.turns };
  open(made); if (c.turns.length) S.chats.unshift(made);
  box.value = c.draft || ""; keep(); draw(); bottom(); $("importBox").close(); $("importText").value = ""; $("importNote").textContent = ""; $("importList").replaceChildren(); $("importFind").hidden = true;
  say(`Imported ${count(c.turns.length, "message")}.`, `Claude reads the whole chat with each new message, ${about(c.turns.reduce((n, t) => n + size(t.content), 0))} so far.`);
}
function offer(chats) {
  if (!chats.length) return $("importNote").textContent = "No chat found. Start each message with a name and a colon, such as You: and Claude:";
  if (chats.length === 1) return bring(chats[0]);
  const paint = () => { const q = $("importFind").value.toLowerCase(); $("importList").replaceChildren(...chats.filter(c => c.name.toLowerCase().includes(q)).slice(0, 200).map(c => el("button", { textContent: c.name, onclick: () => bring(c) }))); };
  $("importNote").textContent = `${chats.length} chats found. Pick one.`; $("importFind").hidden = false; $("importFind").oninput = paint; paint();
}
$("importGo").onclick = () => { const t = $("importText").value.trim(); if (/^https?:\S+$/.test(t)) $("importNote").textContent = "This page can't open links. Copy the chat's text and paste it instead."; else offer(I.chats(t)); };
$("importFile").onclick = () => $("importPick").click();
$("importPick").onchange = async e => {
  $("importNote").textContent = "Reading…";
  try { const all = await I.files(e.target.files[0], /conversations[^/]*\.json$/i); offer(all.flatMap(([, t]) => I.chats(t))); } catch (x) { $("importNote").textContent = `That file could not be read. ${x.message || ""}`; }
  e.target.value = "";
};

function plugins() {
  const on = S.plugins.filter(p => p.on);
  $("plugCount").textContent = on.length ? `${on.length} on` : "";
  $("pluginList").replaceChildren(...S.plugins.map(p => {
    const t = el("input", { type: "checkbox", checked: p.on, onchange: () => { p.on = t.checked; keep(); plugins(); } }); t.setAttribute("role", "switch"); t.setAttribute("aria-label", `Use ${p.name} in every message`);
    return el("div", { className: "plug" }, el("div", {}, el("b", { textContent: `/${p.name}` }), el("small", { textContent: p.about }), el("small", { textContent: `Adds ${about(size(p.text))} to each message while on` })), t,
      icon("bin", `Remove ${p.name}`, () => { S.plugins = S.plugins.filter(q => q !== p); keep(); plugins(); }));
  }));
}
$("pluginFile").onclick = () => $("pluginPick").click();
$("pluginPick").onchange = async e => {
  let n = 0, bad = "";
  for (const f of e.target.files) try {
    const single = /\.md$/i.test(f.name);
    for (const [path, text] of await I.files(f, /\.md$/i)) {
      const p = (single || I.isPlugin(path)) && I.plugin(path, text);
      if (p) { S.plugins = S.plugins.filter(q => q.name !== p.name).concat(p); n++; }
    }
  } catch (x) { bad = ` ${f.name} could not be read. ${x.message || ""}`; }
  $("pluginNote").textContent = (n ? `Added ${count(n, "skill")}. Switch on the ones you want.` : "No skills found in there.") + bad;
  e.target.value = ""; keep(); plugins();
};

// ---------- the shared task list, and adding a test ----------
function taskTable() {
  $("taskList").replaceChildren(...allTests().map(t => { const mine = S.tests.includes(t), first = el("td", {}, t.task, el("small", { textContent: mine ? `${t.type}, your test` : t.type }));
    if (mine) first.append(el("button", { textContent: "Remove", onclick: () => { S.tests = S.tests.filter(x => x !== t); keep(); taskTable(); } }));
    return el("tr", {}, first, ...LEVELS.map(l => el("td", {}, ...(t.levels[l] ? [t.levels[l].right ? "Correct" : "Wrong", el("small", { textContent: `${mine ? "about " : ""}${t.levels[l].tokens} tokens` })] : ["Not tested"])))); }));
  const was = $("taskType").value;
  $("taskType").replaceChildren(...[...new Set(allTests().map(t => t.type).concat("Other"))].map(t => el("option", { textContent: t }))); if (was) $("taskType").value = was;
  $("taskCopy").hidden = !S.tests.length;
}
$("taskRun").onclick = async () => {
  const task = $("taskText").value.trim(), type = $("taskType").value, sample = await ready;
  if (!task || bytes(task) > 4000) return $("taskNote").textContent = "Write a short task first.";
  if (allTests().some(t => t.task.toLowerCase() === task.toLowerCase())) return $("taskNote").textContent = "This task is already on the list. A new test needs a different question.";
  if (!sample) return $("taskNote").textContent = OFF;
  $("taskRun").disabled = true; $("taskNote").textContent = "Asking Claude at low, medium and high effort…"; $("taskTry").replaceChildren();
  try {
    const got = await Promise.all(["low", "medium", "high"].map(async l => [l, await sample(task, { model: S.model, effort: l, cache: false })])), levels = {};
    $("taskNote").textContent = "Is each answer correct? Check it yourself.";
    $("taskTry").replaceChildren(...got.map(([l, r]) => {
      const mark = right => el("button", { textContent: right ? "Correct" : "Wrong", onclick: e => {
        for (const b of e.target.parentNode.children) b.setAttribute("aria-pressed", b === e.target);
        levels[l] = { tests: 1, right: +right, tokens: size(r.text) };
        if (Object.keys(levels).length < 3) return;
        S.tests.push({ type, task, model: modelName(got[0][1].modelApplied) || "Claude", levels }); keep(); taskTable();
        $("taskTry").replaceChildren(); $("taskText").value = ""; $("taskNote").textContent = "Saved. A wrong answer stays on the list too, because it shows when a stronger level is needed.";
      } });
      return el("div", { className: "try" }, el("b", { textContent: `${NAME[l]} effort` }), el("p", { textContent: r.text }), el("div", { className: "row" }, mark(true), mark(false)));
    }));
  } catch (e) { $("taskNote").textContent = WHY[e?.code] || "The test did not finish. Please try again."; }
  $("taskRun").disabled = false;
};
$("taskCopy").onclick = async () => { try { await navigator.clipboard.writeText(JSON.stringify(S.tests, null, 1)); $("taskNote").textContent = "Copied. Send it to the AskWatt team, who check each new entry."; } catch { $("taskNote").textContent = "Copying was blocked."; } };

// ---------- model menu ----------
function models() {
  $("model").firstElementChild.textContent = `${modelName(S.model)}, ${EFFORTS[S.effort].toLowerCase()} effort`;
  $("models").replaceChildren(...MODELS.map(([id, name, use]) => { const b = el("button", { onclick: () => { S.model = id; keep(); models(); menu(false); $("model").focus(); } }, el("b", { textContent: name }), el("small", { textContent: use })); b.setAttribute("role", "radio"); b.setAttribute("aria-checked", id === S.model); return b; }),
    el("p", { textContent: "Effort: how much Claude thinks. Less uses less energy." }), Object.assign(el("div", { className: "seg", id: "effort" }), { innerHTML: Object.entries(EFFORTS).map(([v, n]) => `<button data-v="${v}">${n}</button>`).join("") }));
  seg("effort", S.effort, v => { S.effort = v; models(); tipText = ""; look4(); });
}
function menu(yes) { $("models").hidden = !yes; $("model").setAttribute("aria-expanded", yes); }

// ---------- buttons and keys ----------
$("model").onclick = e => { e.stopPropagation(); menu($("models").hidden); };
$("models").onclick = e => e.stopPropagation();
addEventListener("click", () => menu(false));
addEventListener("keydown", e => { if (e.key !== "Escape") return; menu(false); document.body.classList.remove("nav", "save"); if (on) { const s = spans.get(on.start); shut(); s.focus(); } });
$("box").onclick = e => { if (!pop.contains(e.target)) shut(); };
$("reduce").onclick = reduce; $("apply").onclick = () => del(found); $("undo").onclick = undo; $("edit").onclick = done;
$("send").onclick = send; $("stop").onclick = () => busy?.ctl.abort();
$("saved").onclick = () => $("cuts").hidden ? showCuts(true) : $("cuts").hidden = true;
$("web").onclick = () => $("web").setAttribute("aria-pressed", $("web").getAttribute("aria-pressed") !== "true");
$("new").onclick = () => { document.body.classList.remove("nav"); clear(); open(fresh()); keep(); draw(); box.focus(); };
$("example").onclick = () => { clear(); box.value = $("example").firstElementChild.textContent.trim() + "\n\nHow long did the bridge take to build, and what color is it?"; reduce(); };
$("example2").onclick = () => { clear(); box.value = $("example2").firstChild.textContent; look4(); box.focus(); };
$("menu").onclick = () => document.body.classList.add("nav"); $("veil").onclick = $("hideSave").onclick = () => document.body.classList.remove("nav", "save");
$("showSave").onclick = () => document.body.classList.add("save");
$("openTasks").onclick = () => { document.body.classList.remove("nav"); taskTable(); $("taskBox").showModal(); };
$("openImport").onclick = () => { document.body.classList.remove("nav"); $("importBox").showModal(); $("importText").focus(); };
$("openPlugins").onclick = () => { document.body.classList.remove("nav"); plugins(); $("pluginBox").showModal(); };
for (const d of document.querySelectorAll("dialog")) { d.querySelector(".x").onclick = () => d.close(); d.onclick = e => { if (e.target === d) d.close(); }; }
$("file").onclick = () => $("picker").click(); $("picker").onchange = e => { add([...e.target.files]); e.target.value = ""; };
$("box").ondragover = e => e.preventDefault(); $("box").ondrop = e => { if (e.dataTransfer.files.length) { e.preventDefault(); add([...e.dataTransfer.files]); } };
box.oninput = () => { forget(); if (!box.value.trim()) { cut = []; checked = ""; } if (replaceFrom === null) say(); look4(); };
box.onkeydown = e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); } };
box.onpaste = e => {
  if (e.clipboardData.files.length) { e.preventDefault(); return add([...e.clipboardData.files]); }
};

// ---------- beside a real chat ----------
if (LINK) {
  const change = LINK.change; let asked4 = S.effort;  // asked4: the level when a button here was pressed
  LINK.change = level => { asked4 = S.effort; change(level); };
  $("send").title = "Put in chat"; $("send").setAttribute("aria-label", "Put in chat");
  LINK.placed = ok => { if (ok) { clear(); S.draft = ""; keep(); } say(...ok ? ["It's in your chat.", "Check it, then press Claude's send button."] : ["Not moved.", "Click in Claude's message box, then try again."]); };
  LINK.sent = () => { if (S.wait) record(S.wait); S.wait = null; keep(); say("Sent.", "Claude's answer appears in your chat."); };
  LINK.taken = text => { editing(true); box.value = [box.value.trim(), text].filter(Boolean).join("\n\n"); box.oninput(); if (S.mode !== "off") reduce(); };
  LINK.hasText = yes => { $("take").hidden = !yes; };
  $("take").onclick = LINK.take;
  LINK.effort = (level, set) => {                    // Claude's level, whenever it changes; set: the answer to a button here
    const from = set ? asked4 : S.effort, next = moving; LINK.level = level;
    if (set !== undefined) moving = null;
    if (set === false) return say("Not changed.", "Choose the level in Claude's own menu" + (next ? ", or press Put in chat again to keep it." : "."));
    if (!level || level === from) { hint(); return set && next?.(); }     // Claude's button can be gone for a moment while a chat loads
    S.effort = level; $("check").hidden = true; $("send").disabled = false;
    if (S.back && LEVELS.indexOf(S.effort) >= LEVELS.indexOf(S.back)) S.back = null;
    else if (set && LEVELS.indexOf(level) < LEVELS.indexOf(from)) { S.back = from; S.low = box.value; S.type = tip?.type; }
    keep(); tip = null; tipText = ""; hint(); look4();
    if (set) next?.();
  };
  $("top").onchange = () => { S.top = $("top").checked; keep(); $("check").hidden = true; $("send").disabled = false; settled = ""; tip = null; tipText = ""; hint(); look4(); };
  box.addEventListener("input", () => { S.draft = box.value; keep(); });
}

// ---------- start ----------
function start(d) {
  try { const old = JSON.parse(localStorage.askwatt || "{}"); Object.assign(S, { mode: old.mode || S.mode, look: old.look || S.look }, JSON.parse(localStorage[STORE] || "{}")); } catch {}
  if (d?.S && !S.chats.length) S = d.S;
  if (LINK) $("top").checked = !!S.top;
  if (LINK) S.effort = LINK.level || S.back && S.effort || "high";         // when Claude shows no level, any tested lower level is worth a hint
  if (LINK?.level && S.back && LEVELS.indexOf(S.effort) >= LEVELS.indexOf(S.back)) S.back = null;
  if (!modelName(S.model)) S.model = "claude-sonnet-5-6";
  chat = S.chats.find(c => c.id === S.cur) || chat;
  if (d?.draft || LINK && S.draft) box.value = d?.draft || S.draft;
  look(S.look); seg("looks", S.look, look);
  seg("modes", S.mode, v => { S.mode = v; if (v !== "off") look4(); hint(); say(...{ auto: ["Automatic:", LINK ? "repeats are deleted for you when you put a message in the chat." : "repeats are deleted for you, and effort levels that passed enough tests are chosen for you."], choose: ["Suggest only:", "AskWatt shows repeats and effort levels, and you decide."], off: ["Off:", "messages go to Claude unchanged."] }[v]); });
  models(); plugins(); taskTable(); savings(); draw(); bottom();
  hint(); LINK?.ready();
}
const hot = window.claude?.hot;                      // keep everything when a new version of the page loads
hot?.snapshot?.(() => ({ S: { ...S, chats: S.chats.map(c => c === busy?.chat ? { ...c, turns: c.turns.slice(0, -1) } : c) }, draft: box.value }));
hot?.ready ? hot.ready(start) : start(hot?.data);
}
