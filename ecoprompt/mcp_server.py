"""EcoPrompt MCP server (stdio). Tools: compress_text, compress_file, savings_report.

Runs fully locally: the frozen encoder / NLI models are downloaded once from Hugging Face, and no text ever
leaves the machine. The ledger stores token counts only.
"""
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from .api import compress_text as _compress
from .api import savings_report as _report

server = MCPServer(
    name="ecoprompt",
    instructions=("Removes sentences that are verified to be redundant from long natural-language context "
                  "(documents, retrieved passages, logs, transcripts) before it is used, so fewer tokens are "
                  "processed. Code, URLs, quotes and the instruction itself are never changed."),
)


def _summary(r: dict, full: bool) -> dict:
    keep = {k: r[k] for k in ("tokens_in", "tokens_out", "tokens_saved", "reduction_pct", "seconds", "skipped",
                              "mode")}
    keep["semantic_deletions"] = r["semantic_deletions"] if full else len(r["semantic_deletions"])
    keep["exact_duplicates_removed"] = len(r["exact_duplicates_removed"])
    for k in ("estimated_energy_saved_Wh", "energy_note"):
        if k in r:
            keep[k] = r[k]
    return keep


@server.tool()
def compress_text(text: str, mode: str = "eco", is_rag: bool = False, show_deletions: bool = True) -> dict:
    """Compress natural-language context with the full verified pipeline. Set is_rag=True when the text is
    retrieved RAG context (retrieved chunks or passages, especially overlapping ones). mode='eco' (default,
    best for the environment) removes exact duplicates from any text and runs the full check only on RAG
    context; mode='super' runs the full check on every prompt: maximum token and API cost savings, but more
    total electricity on non-RAG prompts, so use it only when the user asks for super mode or to minimize cost.
    Returns the compressed text plus token savings and (optionally) every deleted sentence with the kept
    sentence that covers it."""
    r = _compress(text, mode=mode, is_rag=is_rag)
    return {"compressed_text": r["text"], **_summary(r, show_deletions)}


@server.tool()
def compress_file(path: str, output_path: str = "", mode: str = "eco", is_rag: bool = False) -> dict:
    """Compress a UTF-8 text/markdown file. Writes the result to output_path (default: <name>.eco<ext>
    next to the input; the input is never overwritten) and returns savings and the deletions."""
    p = Path(path).expanduser()
    r = _compress(p.read_text(encoding="utf-8"), mode=mode, is_rag=is_rag)
    out = Path(output_path).expanduser() if output_path else p.with_name(p.stem + ".eco" + p.suffix)
    if out.resolve() == p.resolve():
        raise ValueError("output_path must differ from the input file")
    out.write_text(r["text"], encoding="utf-8")
    return {"output_path": str(out), **_summary(r, True)}


@server.tool()
def savings_report(price_per_mtok: float = 4.0) -> dict:
    """Cumulative tokens, dollars (at price_per_mtok USD per million input tokens) and estimated energy saved
    by EcoPrompt on this machine."""
    return _report(price_per_mtok)


def main():
    server.run("stdio")


if __name__ == "__main__":
    main()
