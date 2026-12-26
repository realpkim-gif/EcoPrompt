// Safety rules for reworded repeats, from ecoprompt/vetoes.py: the later sentence may go only if it adds no number, unit,
// name, code word or limit, and both or neither are negative. The one-word rule at the end is new here.
// The rules find conflicts, not proof, so the user still decides.
const AskWattRules = (() => {
  const set = s => new Set(s.split(/\s+/)), all = (s, re) => [...s.matchAll(re)].map(m => m[0]);
  const UNITS = set(`mg g kg lb lbs oz ml l km m cm mm mi ft in s ms sec secs second seconds min mins minute minutes h hr hrs hour hours day days
    week weeks month months year years % percent usd $ € £ gb mb kb tb ghz mhz w kw kwh mw twh v °c °f celsius fahrenheit px pt tokens token
    lines line words characters bytes`);
  const NEGATIONS = set(`not no never none nobody nothing neither nor without cannot can't don't doesn't didn't won't isn't aren't wasn't weren't
    shouldn't mustn't n't unless except avoid`);
  const LIMITS = [..."must should shall may might can could only always every all any some before after exactly maximum minimum max min required optional first last earlier later above below increase decrease higher lower larger smaller".split(" "),
    "at least", "at most", "more than", "less than", "fewer than"];
  const SAME = { might: "may", could: "can", shall: "must", minimum: "min", maximum: "max", earlier: "before", later: "after", larger: "higher", smaller: "lower" };
  const STOP = set(`The A An This That These Those It In On At For And But Or If When While As To Of By With From He She They We You I His Her Their Our
    Its There Please Note Also However Then So After Before During Although Because Since Each Every Some Many Most All Make Use Do Don't Be Can
    Could Would Should Must What Which Who Where Why How Here Yes No Not Let My Your Me Us One Two Is Are Was Were`);
  const OPENERS = new Set(`again recall nevertheless however moreover furthermore additionally therefore thus hence also still yet instead meanwhile
    finally first second third then now here overall indeed similarly likewise notably importantly specifically essentially basically enhance make
    ensure create add remove use keep try check write run fix update change consider include provide show give find get set put let follow apply
    avoid start stop open close move build test read generate rewrite describe explain note recently previously later earlier initially originally
    unlike like despite whereas although though given based according due as so such both either`.split(/\s+/).map(w => w[0].toUpperCase() + w.slice(1)));
  // JavaScript's \b and \w know only plain letters, so the edges are spelled out as in Python
  const W = "[\\p{L}\\p{N}_]", B = `(?:(?<=${W})(?!${W})|(?<!${W})(?=${W}))`;
  const NUM = new RegExp(`(?<!${W}|\\.)[-+]?\\d+(?:[.,]\\d+)*(?:\\.\\d+)?%?`, "gu"), NUM_UNIT = /[$€£]\s?\d|\d[\d.,]*\s?(%|[A-Za-z°µ]+)/g;
  const IDENT = new RegExp(`${B}(?:[A-Za-z]+[_.][A-Za-z0-9_.]+|[a-z]+[A-Z]${W}*|[A-Z]{2,}\\d*|${W}*\\d+${W}*)${B}`, "gu");
  const CAPS = new RegExp(`${B}[A-Z](?:${W}|['’-])*`, "gu"), TOKENS = new RegExp(`(?:${W}|['’-])+`, "gu");
  const bare = w => w.toLowerCase().replace(/^['’]+|['’]+$/g, ""), words = s => all(s, /[A-Za-z][A-Za-z'’-]*/g).map(w => w.toLowerCase());

  const numbers = s => all(s, NUM).map(n => n.replaceAll(",", "").replace(/\.+$/, ""));
  const units = s => [...s.matchAll(NUM_UNIT)].map(m => (m[1] || "$").toLowerCase()).filter(u => UNITS.has(u) || u === "$");
  const negative = s => words(s).some(w => NEGATIONS.has(w)) || /n't/i.test(s) || new RegExp(`${B}non-?${W}`, "iu").test(s);
  const limits = s => { const t = ` ${words(s).join(" ")} `; return LIMITS.filter(c => t.includes(` ${c} `)).map(c => SAME[c] || c); };
  const codes = s => all(s, IDENT).map(w => w.toLowerCase());
  function names(s, other = "") {
    const start = s.search(/[A-Za-z]/), low = other.toLowerCase();
    return [...s.matchAll(CAPS)].filter(m => !STOP.has(m[0]) && !/^I['’](m|ve|ll|d)$/.test(m[0]) &&
      !(m.index === start && (STOP.has(m[0]) || OPENERS.has(m[0]) || low.includes(m[0].toLowerCase())))).map(m => bare(m[0]));
  }
  const adds = (a, b) => { const have = new Set(b); return a.some(x => !have.has(x)); };
  // "Open the door" and "Close the door" differ only in one swapped word, and that word is usually the point
  function swapped(a, b) {
    const x = all(a, TOKENS).map(bare).filter(Boolean), y = all(b, TOKENS).map(bare).filter(Boolean);
    return x.length === y.length && x.filter((w, i) => w !== y[i]).length === 1;
  }
  // true when no rule objects to deleting `later` because `first` stays
  return (first, later) => !swapped(first, later) && !adds(numbers(later), numbers(first)) && !adds(units(later), units(first)) && negative(later) === negative(first) &&
    !adds(limits(later), limits(first)) && !adds(names(later, first), names(first).concat(all(first, TOKENS).map(bare))) && !adds(codes(later), codes(first));
})();
