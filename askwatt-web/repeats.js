// Finds exact copies of sentences. Same rules as ecoprompt/text.py: the first copy stays, and code, links,
// quotations and very short sentences are never removed. No AI model and no network.
// "loose" is for repeats that the user looks at first: it also takes two-word sentences and ones that start in lower case.
const AskWattRepeats = (() => {
  const FENCE = /```[\s\S]*?(?:```|$)/g;
  const INLINE_CODE = /`[^`\n]+`/;
  const URL_PATH = /https?:\/\/\S+|www\.\S+|[A-Za-z]:\\\S+|(?:[\p{L}\p{N}_.\-]+\/){2,}/u;
  const QUOTE = /"[^"\n]{3,}"|“[^”\n]{3,}”/;
  const ABBR = ["Mr", "Mrs", "Ms", "Dr", "St", "Jr", "Sr", "vs", "No", "Fig", "al", "Vol", "pp", "Coll", "c", "b", "d",
    "e\\.g", "i\\.e", "etc", "Prof", "Inc", "Co", "Ltd", "Gen", "Sec", "Eq", "Ref", "approx", "[A-Z]"].join("|");
  const SENT_END = new RegExp(
    `(?<=[.!?])(?<!(?<![\\p{L}\\p{N}_])(?:${ABBR})\\.)["')\\]]?\\s+(?=["'(\\[A-Z0-9])|\\n+`, "gu");
  const LOOSE_END = new RegExp(SENT_END.source.replace(/\(\?=\[.*?\]\)/, "(?=\\S)"), "gu");
  const MIN_WORDS = 3, MAX_WORDS = 380 / 1.4;

  const norm = s => s.replace(/\s+/g, " ").trim();

  function sentences(block, start, out, loose) {
    let last = 0;
    const first = out.length;
    const add = (a, b) => {
      const text = block.slice(a, b), core = text.trim();
      if (!text) return;
      if (!core && out.length > first) { out[out.length - 1].end = start + b; return; }
      const words = core ? core.split(/\s+/).length : 0;
      out.push({ start: start + a, end: start + b, ok: words >= (loose ? 2 : MIN_WORDS) && words <= MAX_WORDS &&
        !INLINE_CODE.test(core) && !URL_PATH.test(core) && !QUOTE.test(core) });
    };
    for (const m of block.matchAll(loose ? LOOSE_END : SENT_END)) { add(last, m.index + m[0].length); last = m.index + m[0].length; }
    add(last, block.length);
  }

  function segment(text, loose) {
    const out = [];
    let pos = 0;
    for (const m of text.matchAll(FENCE)) {
      sentences(text.slice(pos, m.index), pos, out, loose);
      pos = m.index + m[0].length;
      out.push({ start: m.index, end: pos, ok: false });
    }
    sentences(text.slice(pos), pos, out, loose);
    return out;
  }

  // [{start, end, text, first}] for every later copy, in order; first is where the copy that stays begins and ends
  function find(text, loose) {
    const seen = new Map(), found = [];
    for (const s of segment(text, loose)) {
      if (!s.ok) continue;
      const key = norm(text.slice(s.start, s.end));
      if (seen.has(key)) found.push({ start: s.start, end: s.end, text: key, first: seen.get(key) });
      else seen.set(key, s);
    }
    return found;
  }

  // the different sentences that may be compared by meaning
  function unique(text) {
    const copies = new Set(find(text, true).map(f => f.start));
    return segment(text, true).filter(s => s.ok && !copies.has(s.start)).map(s => ({ start: s.start, end: s.end, text: norm(text.slice(s.start, s.end)) }));
  }

  function remove(text, found) {
    let out = "", pos = 0;
    for (const f of found) { out += text.slice(pos, f.start); pos = f.end; }
    return out + text.slice(pos);
  }

  const tokens = found => Math.round(found.reduce((n, f) => n + f.end - f.start, 0) / 4); // about 4 letters each
  return { find, unique, remove, tokens, norm };
})();
