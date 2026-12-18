"""Structure-aware segmentation, protection and exact-duplicate removal (paper 3.1).

A prompt is split into segments that keep their ORIGINAL text (including trailing
whitespace) so retained spans can be reconstructed in order. Each segment is either
eligible for semantic deduplication or protected (code, inline code, URLs/paths,
quotations, the question/instruction field, very short or overlong fragments).
"""
import hashlib
import re
from dataclasses import dataclass

FENCE = re.compile(r"```.*?(?:```|$)", re.S)
INLINE_CODE = re.compile(r"`[^`\n]+`")
URL_PATH = re.compile(r"(https?://\S+|www\.\S+|[A-Za-z]:\\\S+|(?:\.{0,2}/)?(?:[\w.-]+/){2,}[\w.-]*)")
QUOTE = re.compile(r"\"[^\"\n]{3,}\"|“[^”\n]{3,}”")
# sentence boundary: . ! ? followed by space(s) + capital/quote/digit, or newline(s).
# The abbreviation guards look behind the terminating period itself (e.g. "Mr." "Fig." "No.").
_ABBRS = ["Mr", "Mrs", "Ms", "Dr", "St", "Jr", "Sr", "vs", "No", "Fig", "al", "Vol", "pp", "Coll", "c", "b", "d",
          "e.g", "i.e", "etc", "Prof", "Inc", "Co", "Ltd", "Gen", "Sec", "Eq", "Ref", "approx"]
_ABBR = "".join(rf"(?<!\b{re.escape(a)}\.)" for a in _ABBRS)
SENT_END = re.compile(r"(?<=[.!?])" + _ABBR + r"(?<!\b[A-Z]\.)[\"')\]]?\s+(?=[\"'(\[A-Z0-9])|\n+")

MIN_WORDS = 3
MAX_TOKENS_EST = 380   # MPNet max_seq_length is 384 word pieces; longer segments are protected


@dataclass
class Segment:
    text: str          # original text, including trailing whitespace
    eligible: bool
    reason: str = ""   # why protected

    @property
    def core(self) -> str:
        return self.text.strip()


def normalize_ws(s: str) -> str:
    """Nonsemantic whitespace normalization only (used for hashing / comparison)."""
    return re.sub(r"\s+", " ", s).strip()


def _split_sentences(block: str) -> list[str]:
    out, last = [], 0
    for m in SENT_END.finditer(block):
        end = m.end()
        out.append(block[last:end])
        last = end
    if last < len(block):
        out.append(block[last:])
    return [s for s in out if s]


def segment(text: str, protect_all: bool = False) -> list[Segment]:
    """Split text into sentences; code fences are kept whole and protected."""
    segs: list[Segment] = []
    pos = 0
    for m in FENCE.finditer(text):
        if m.start() > pos:
            segs += _sentences_to_segments(text[pos:m.start()], protect_all)
        segs.append(Segment(m.group(0), False, "code_block"))
        pos = m.end()
    if pos < len(text):
        segs += _sentences_to_segments(text[pos:], protect_all)
    return segs


def _sentences_to_segments(block: str, protect_all: bool) -> list[Segment]:
    segs = []
    for s in _split_sentences(block):
        core = s.strip()
        if not core:
            # pure whitespace: attach to previous segment to preserve layout
            if segs:
                segs[-1].text += s
            else:
                segs.append(Segment(s, False, "whitespace"))
            continue
        reason = ""
        if protect_all:
            reason = "protected_field"
        elif INLINE_CODE.search(core):
            reason = "inline_code"
        elif URL_PATH.search(core):
            reason = "url_or_path"
        elif QUOTE.search(core):
            reason = "quotation"
        elif len(core.split()) < MIN_WORDS:
            reason = "too_short"
        elif len(core.split()) * 1.4 > MAX_TOKENS_EST:
            reason = "overlong"
        segs.append(Segment(s, reason == "", reason))
    return segs


def reconstruct(segs: list[Segment], keep: list[bool]) -> str:
    return "".join(s.text for s, k in zip(segs, keep) if k)


def exact_dedup(segs: list[Segment]) -> list[bool]:
    """Remove exact duplicate ELIGIBLE segments (after whitespace normalization).

    Hash table + string equality confirmation. First occurrence is kept; protected
    segments are never removed (intentional repetition in code/quotes is preserved)."""
    seen: dict[str, list[str]] = {}
    keep = [True] * len(segs)
    for i, s in enumerate(segs):
        if not s.eligible:
            continue
        norm = normalize_ws(s.text)
        h = hashlib.sha1(norm.encode("utf-8")).hexdigest()
        bucket = seen.setdefault(h, [])
        if any(norm == prev for prev in bucket):   # equality confirmation
            keep[i] = False
        else:
            bucket.append(norm)
    return keep
