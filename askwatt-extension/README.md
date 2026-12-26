# The AskWatt side panel

AskWatt opens beside your normal Claude chat and cuts wasted AI work. It finds repeated sentences before you send them, and
suggests a lower effort level when a similar task passed our tests. It is free, and everything runs on your own computer.

## Install (Chrome or Edge on a computer)

1. [Download askwatt-panel.zip](https://github.com/realpkim-gif/EcoPrompt/releases/latest/download/askwatt-panel.zip).
2. Unzip it into a folder that you will keep. On Windows, right-click it and choose **Extract All**.
3. Open `chrome://extensions` (in Edge, `edge://extensions`) and turn on **Developer mode**.
4. Click **Load unpacked** and pick the unzipped folder, the one with `manifest.json` in it.
5. Open or reload [claude.ai](https://claude.ai). The **AskWatt** button is by the message box.

To update, download the new zip, replace the files in the same folder and press the reload icon on the extensions page.
School or work computers may not allow Developer mode.

## How it works

1. Press **AskWatt** by Claude's message box. The panel opens beside that chat.
2. Write or paste your message in the panel. If you already typed it in Claude's box, press **Get my text**.
3. Press **Reduce**, click a repeat and press **Delete it**. It is gone at once, and **Undo** puts it back. **Done** closes the
   suggestions without sending anything. A dashed box only means about the same, so read it first.
   The panel always shows Claude's effort level. If Claude is on High, Extra or Max and a similar task passed at a lower
   level, press **Use low effort** to change it in Claude. For other questions, a simple rule recommends medium effort only
   when the question is short and looks easy, and otherwise recommends staying where you are. The level stays until you
   press **Back to max** (or whichever level you had). On Medium there is no button, because low saved almost nothing more
   in our tests.
4. Press **Put in chat**. AskWatt checks the effort level once more, and if another level is better it asks you first. Then
   press **Claude's own Send button**. The answer appears in your real chat.

**Start each message at max** (off by default): each message starts from Max, and AskWatt recommends less when less may be
enough. Warning: Max can use 4 times or more of your Claude usage, and more electricity.

**Modes:** *Suggest only* (the start setting) leaves every choice to you. *Automatic* deletes exact copies when you put a
message in the chat, never reworded ones. *Off* leaves your text alone. Each chat has its own mode, draft, deletions and
savings. **Deleted text** at the bottom shows the last five deletions.

## Good to know

- AskWatt never presses Send and never copies Claude's answers. Anthropic's terms do not allow controlling claude.ai
  with a script, so the user stays in charge of every message.
- It changes Claude's effort level only when you press the button, by clicking Claude's own menu. This needs Claude in
  English. Claude's terms limit automated use and do not mention a button like this, so it never acts by itself.
- It loads nothing from the internet and sends nothing to us. See the [privacy policy](PRIVACY.md).
- The [shared task list](../askwatt-web/tasks.js) has only five kinds of task so far (grammar, percentages, translating,
  converting units and sorting), with one test each. To add a test, open an
  [issue](https://github.com/realpkim-gif/EcoPrompt/issues) with the task, the level, the tokens and whether it was right.
- Reworded repeats are found by MiniLM plus the rules in `rules.js`, without the entailment model. On the E04 test pairs 92%
  of the suggestions were safe (668 of 725). The cutoffs were chosen by hand. Texts over 200 sentences are checked only for
  exact copies.
- Savings are estimates from published numbers and our small pilot, not measurements.
- A long text may become an attachment in Claude, as with a normal paste.
- It does not work in the Claude desktop or phone apps. If Claude changes its website, the panel may need an update.
- AskWatt is a student project and is not made or approved by Anthropic.

## Build it yourself

```
python askwatt-web/make_model.py
python askwatt-extension/build.py
```

This makes the `askwatt-extension/build` folder and `askwatt-panel.zip`. The model inside is described in
[THIRD-PARTY.txt](THIRD-PARTY.txt).
