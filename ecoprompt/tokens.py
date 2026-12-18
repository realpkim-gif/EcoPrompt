"""Token counting. Claude's tokenizer is not public offline, so we use tiktoken's
cl100k_base as a documented PROXY for input tokens. Relative savings (1 - T'/T) are what
we report; absolute counts will differ from Claude's billing."""
from functools import lru_cache


@lru_cache(maxsize=1)
def _enc():
    import tiktoken
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_enc().encode(text, disallowed_special=())) if text else 0
