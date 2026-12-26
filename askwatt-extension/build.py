"""Build the browser panel from the website's own files, so the two cannot drift apart.

Run from the repository root after askwatt-web/make_model.py: python askwatt-extension/build.py
Then load askwatt-extension/build in the browser (see README.md).
"""
import re
import shutil
from pathlib import Path

HERE = Path(__file__).parent
WEB, OUT = HERE.parent / "askwatt-web", HERE / "build"
OUT.mkdir(exist_ok=True)
for f in ("style.css", "app.js", "import.js", "repeats.js", "rules.js", "tasks.js", "match.js", "minilm-words.json", "minilm-layers.json"):
    shutil.copy(WEB / f, OUT)
for f in ("manifest.json", "background.js", "content.js", "link.js", "panel.css"):
    shutil.copy(HERE / f, OUT)

html = (WEB / "index.html").read_text(encoding="utf8")


def swap(old, new, regex=False):
    global html
    n = len(re.findall(old, html, re.S)) if regex else html.count(old)
    if n != 1:
        raise SystemExit(f"index.html changed: found {n} of {old!r}")
    html = re.sub(old, lambda m: new, html, flags=re.S) if regex else html.replace(old, new)


swap(r'<meta name="claude:search".*?>\n', "", True)
swap(r'<link rel="stylesheet" href="https://fonts[^>]*>\n', "", True)        # the panel loads nothing from the internet
html = re.sub(r'<script defer src="https://[^>]*></script>\n', "", html)
swap("<claude-share></claude-share>", "")
swap("<title>AskWatt chat</title>", "<title>AskWatt</title>")
swap('<link rel="stylesheet" href="style.css">', '<link rel="stylesheet" href="style.css">\n<link rel="stylesheet" href="panel.css">')
swap("<header>\n", '<header>\n    <strong>AskWatt</strong>\n')
swap('<button id="reduce">Reduce</button>', '<button id="reduce">Reduce</button>\n        <button id="take" hidden title="Move the text in Claude\'s message box here">Get my text</button>')
swap('placeholder="Message Claude, or paste long text to reduce"', 'placeholder="Write or paste your message here"')
swap('<svg><use href="#i-up"/></svg></button>\n', "Put in chat</button>\n")
swap("<span>You, this week</span>", "<span>This chat, this week</span>")
swap('    <button id="saved" hidden title="See what was deleted"></button>\n', "")
swap("<span>This answer</span>", "<span>Last message</span>")
swap('<div class="sum"><span>500', '<div class="sum only-site"><span>500')
swap("<p>Tokens not written come from", '<p class="only-site">Tokens not written come from')
swap(r'  <button id="openTasks">.*?</button>\n', "", True)
swap("</aside>", '</aside>\n<button id="saved" title="See the last five deletions in this chat">Deleted text</button>\n<button id="openTasks" class="only-site"></button>\n'
     '<div id="offline" role="status" hidden><b>No Claude chat here</b>Open or reload a chat on claude.ai in this tab.</div>')
swap('<script src="app.js"></script>', '<script src="link.js"></script>')
if "https://" in html:
    raise SystemExit("panel.html still loads something from the internet")
(OUT / "panel.html").write_text(html, encoding="utf8", newline="\n")
