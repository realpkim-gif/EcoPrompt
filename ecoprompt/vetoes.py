"""Hard rule vetoes (paper 3.2): any mismatch -> retain the candidate.

Compares numbers, units, negations, identifiers, named entities and constraint markers
between the retained reference (premise) and the candidate (hypothesis). The NLI model
and the learned risk score can never override a veto: "10 mg" vs "20 mg" are both kept.

Direction: the candidate may be deleted only if it adds nothing. So every fact-bearing
token of the CANDIDATE must appear in the REFERENCE, and polarity/constraints must agree.
"""
import re

NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:[.,]\d+)*(?:\.\d+)?%?")
UNITS = {
    "mg", "g", "kg", "lb", "lbs", "oz", "ml", "l", "km", "m", "cm", "mm", "mi", "ft", "in",
    "s", "ms", "sec", "secs", "second", "seconds", "min", "mins", "minute", "minutes", "h",
    "hr", "hrs", "hour", "hours", "day", "days", "week", "weeks", "month", "months", "year",
    "years", "%", "percent", "usd", "$", "€", "£", "gb", "mb", "kb", "tb", "ghz", "mhz",
    "w", "kw", "kwh", "mw", "twh", "v", "°c", "°f", "celsius", "fahrenheit", "px", "pt",
    "tokens", "token", "lines", "line", "words", "characters", "bytes",
}
NEGATIONS = {"not", "no", "never", "none", "nobody", "nothing", "neither", "nor", "without",
             "cannot", "can't", "don't", "doesn't", "didn't", "won't", "isn't", "aren't",
             "wasn't", "weren't", "shouldn't", "mustn't", "n't", "unless", "except", "avoid"}
CONSTRAINTS = {"must", "should", "shall", "may", "might", "can", "could", "only", "always",
               "every", "all", "any", "some", "at least", "at most", "more than", "less than",
               "fewer than", "before", "after", "exactly", "maximum", "minimum", "max", "min",
               "required", "optional", "first", "last", "earlier", "later", "above", "below",
               "increase", "decrease", "higher", "lower", "larger", "smaller"}
WORD = re.compile(r"[A-Za-z][A-Za-z'’-]*")
IDENT = re.compile(r"\b(?:[A-Za-z]+[_.][A-Za-z0-9_.]+|[a-z]+[A-Z]\w*|[A-Z]{2,}\d*|\w*\d+\w*)\b")
STOP_CAPS = {"The", "A", "An", "This", "That", "These", "Those", "It", "In", "On", "At", "For",
             "And", "But", "Or", "If", "When", "While", "As", "To", "Of", "By", "With", "From",
             "He", "She", "They", "We", "You", "I", "His", "Her", "Their", "Our", "Its", "There",
             "Please", "Note", "Also", "However", "Then", "So", "After", "Before", "During",
             "Although", "Because", "Since", "Each", "Every", "Some", "Many", "Most", "All",
             "Make", "Use", "Do", "Don't", "Be", "Can", "Could", "Would", "Should", "Must",
             "What", "Which", "Who", "Where", "Why", "How", "Here", "Yes", "No", "Not", "Let",
             "My", "Your", "Me", "Us", "One", "Two", "Its", "Is", "Are", "Was", "Were"}


def numbers(s: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in NUM.findall(s)}


def _words(s: str) -> list[str]:
    return [w.lower() for w in WORD.findall(s)]


def negations(s: str) -> int:
    low = s.lower()
    n = sum(1 for w in _words(low) if w in NEGATIONS)
    n += low.count("n't") - sum(1 for w in _words(low) if w.endswith("n't") and w in NEGATIONS)
    return n


def units(s: str) -> set[str]:
    toks = re.findall(r"[A-Za-z°$€£%]+", s.lower())
    return {t for t in toks if t in UNITS}


def constraints(s: str) -> set[str]:
    low = " " + " ".join(_words(s)) + " "
    return {c for c in CONSTRAINTS if f" {c} " in low}


def entities(s: str) -> set[str]:
    """Capitalized tokens not at sentence start and not stopwords (heuristic NER)."""
    toks = re.findall(r"\b[A-Z][\w'’-]*", s)
    out = set()
    for idx, t in enumerate(toks):
        if t in STOP_CAPS:
            continue
        # skip a capitalized first word of the sentence unless it recurs elsewhere capitalized
        if s.lstrip().startswith(t) and idx == 0 and t.lower() in s.lower()[len(t):].split():
            continue
        out.add(t.lower().strip("'’"))
    return out


def identifiers(s: str) -> set[str]:
    return {m.lower() for m in IDENT.findall(s)}


def check_v1(reference: str, candidate: str) -> tuple[bool, list[str]]:
    """Original rules (kept for the ablation in e04). passes=False means VETO."""
    reasons = []
    if not numbers(candidate) <= numbers(reference):
        reasons.append("number")
    if not units(candidate) <= units(reference):
        reasons.append("unit")
    if (negations(candidate) > 0) != (negations(reference) > 0):
        reasons.append("negation")
    if constraints(candidate) != constraints(reference):
        reasons.append("constraint")
    if not entities(candidate) <= entities(reference) | {w for w in _words(reference)}:
        reasons.append("entity")
    if not identifiers(candidate) <= identifiers(reference):
        reasons.append("identifier")
    return (len(reasons) == 0, reasons)


# ---------------------------------------------------------------------------------------------
# v2 rules (revised after error analysis on the TRAIN split only; see experiments/e03_features.py)
#  * units count only when attached to a number ("10 mg", "5%", "$3")
#  * a sentence-initial capitalized word is an entity only if it is not a common discourse /
#    imperative word and does not occur in the reference
#  * constraints are DIRECTIONAL: veto only if the candidate ADDS a constraint marker (dropping one
#    makes the candidate less specific, i.e. still entailed); modal synonyms are canonicalized
#  * "non-" / "un-able" style negation is recognised for the polarity check
# ---------------------------------------------------------------------------------------------
NUM_UNIT = re.compile(r"(?:[$€£]\s?\d)|(?:\d[\d.,]*\s?(%|[A-Za-z°µ]+))")
COMMON_INITIAL = STOP_CAPS | {w.capitalize() for w in """again recall nevertheless however moreover furthermore
additionally therefore thus hence also still yet instead meanwhile finally first second third then now
here overall indeed similarly likewise notably importantly specifically essentially basically
enhance make ensure create add remove use keep try check write run fix update change consider include
provide show give find get set put let follow apply avoid start stop open close move build test read
generate rewrite describe explain note recently previously later earlier initially originally
unlike like despite whereas although though given based according due as so such both either""".split()}
MODAL_CANON = {"might": "may", "could": "can", "shall": "must", "minimum": "min", "maximum": "max",
               "earlier": "before", "later": "after", "larger": "higher", "smaller": "lower"}


def units_v2(s: str) -> set[str]:
    out = set()
    for m in NUM_UNIT.finditer(s):
        u = (m.group(1) or "$").lower()
        if u in UNITS or u == "$":
            out.add(u)
    return out


def negated(s: str) -> bool:
    return negations(s) > 0 or bool(re.search(r"\bnon-?\w", s.lower()))


def entities_v2(s: str, other: str = "") -> set[str]:
    toks = list(re.finditer(r"\b[A-Z][\w'’-]*", s))
    other_low = other.lower()
    out = set()
    first_word = re.search(r"[A-Za-z]", s)
    for m in toks:
        t = m.group(0)
        if t in STOP_CAPS:
            continue
        if first_word and m.start() == first_word.start():
            if t in COMMON_INITIAL or t.lower() in other_low:
                continue
        out.add(t.lower().strip("'’"))
    return out


def constraints_v2(s: str) -> set[str]:
    return {MODAL_CANON.get(c, c) for c in constraints(s)}


def check(reference: str, candidate: str) -> tuple[bool, list[str]]:
    """v2 rules. Return (passes, reasons). passes=False means VETO (retain candidate)."""
    reasons = []
    if not numbers(candidate) <= numbers(reference):
        reasons.append("number")
    if not units_v2(candidate) <= units_v2(reference):
        reasons.append("unit")
    if negated(candidate) != negated(reference):
        reasons.append("negation")
    if constraints_v2(candidate) - constraints_v2(reference):
        reasons.append("constraint")
    ref_words = {w.lower().strip("'’") for w in re.findall(r"[\w'’-]+", reference)}
    if entities_v2(candidate, reference) - entities_v2(reference) - ref_words:
        reasons.append("entity")
    if not identifiers(candidate) <= identifiers(reference):
        reasons.append("identifier")
    return (len(reasons) == 0, reasons)
