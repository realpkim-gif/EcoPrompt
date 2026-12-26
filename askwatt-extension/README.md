# The AskWatt panel (optional browser extension)

The [AskWatt website](../askwatt-web/README.md) is the main product and needs no installation. This panel is an extra for
people who want to stay in their normal Claude chat. It adds an **AskWatt** button to claude.ai that opens the same tool
beside the open chat.

## How it works

1. Press **AskWatt** by Claude's message box. The panel opens beside that chat.
2. Write or paste your message in the panel. If you already typed it in Claude's box, press **Get my text**.
3. Press **Reduce** and delete the repeats you don't need. If a similar task passed at a lower effort level than
   your chat uses, press **Use low effort** to change it in Claude. It stays low until you press **Back to medium**.
4. Press **Put in chat**, then press **Claude's own Send button**. The answer appears in your real chat.

Each chat has its own mode, draft, deletions and savings. **Deleted text** at the bottom shows the last five deletions.

## Install (Chrome or Edge on a computer)

The panel is built from the website's files:

```
python askwatt-web/make_model.py
python askwatt-extension/build.py
```

Then open `chrome://extensions` (or `edge://extensions`), turn on **Developer mode**, click **Load unpacked** and pick the
`askwatt-extension/build` folder. Reload any open Claude tabs.

## Good to know

- AskWatt never presses Send and never copies Claude's answers. Anthropic's terms do not allow controlling claude.ai
  with a script, so the user stays in charge of every message.
- It reads only the message box and your own sent messages, to see whether your text was sent. Everything stays in your
  browser, and the panel loads nothing from the internet.
- It changes Claude's effort level only when you press the button, by clicking Claude's own menu. This needs Claude in
  English. Claude's terms limit automated use and do not mention a button like this, so it never acts by itself.
- A long text may become an attachment in Claude, as with a normal paste.
- It does not work in the Claude desktop or phone apps. If Claude changes its website, the panel may need an update.
- Tested in Edge on a stand-in for claude.ai. It opens on the real site, but **Put in chat** is not confirmed there yet.
