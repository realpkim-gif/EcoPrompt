# The AskWatt website

A chat page for Claude that cuts wasted AI work, with nothing to install:
<https://claude.ai/artifact/P13bMcJH3Hxec5rPRNHEho>

It is a claude.ai artifact. Replies use the **visitor's own** Claude account, so there is no API key and no cost to us.
The owner decides who can open it, with **Share** on the page.

## What it does

- **Read less:** highlights exact copies in every prompt. **Reduce** also marks reworded repeats with a dashed box. Click
  one to delete it, or press **Delete all**. Only the one you clicked turns red.
- **Overthink less:** compares your question with the shared task list (`tasks.js`) and suggests the lowest effort level
  whose tests were all correct. It never raises your level, and leaves health, legal and safety questions alone.
- **Modes:** *Automatic* deletes exact copies for you (never reworded ones), and lowers the effort only when a level has at least 29 correct tests
  and no wrong ones. No task on the list has that many yet. *Suggest only* (the start setting) leaves every choice to
  you. *Off* sends messages unchanged.
- **Try harder** asks again at your own level. **Estimated savings** subtracts AskWatt's own work.
- **Shared task list:** see every test, or test a new task at three levels.
- Also: choose the Claude model, import a chat (pasted, or a Claude or ChatGPT data export), and add a plugin's written
  instructions. Pictures, text files and web search work where claude.ai allows them.

## Good to know

- Finding repeats and matching the question happen in the browser. Only what the visitor sends goes to Claude.
- Chats, plugins, deletions, tests and savings are saved only in the visitor's browser.
- Claude remembers nothing between messages, so each message sends the chat again, like any chatbot. Plugins that are on
  are sent each time too, so the page shows about how many tokens each one adds.
- Savings are estimates from published numbers and our small pilot, not measurements. The pilot had no High level, so
  High uses the Max numbers and may show too much.
- Reworded repeats are found by MiniLM plus the rules in `rules.js` (from `ecoprompt/vetoes.py`), without the entailment
  model. On the E04 test pairs 92% of the suggestions were safe (668 of 725), so read them before deleting. The cutoffs
  (0.65 up to 8 words, 0.80 above) were chosen by hand. Texts over 200 sentences are checked only for exact copies.
- MiniLM knows the topic of a question but not how hard it is, so a suggestion can be wrong.

## Files

`index.html` and `style.css` are the page, `app.js` runs it, `repeats.js` finds exact copies, `rules.js` checks reworded ones, `match.js` runs MiniLM,
`tasks.js` is the shared list and `import.js` reads chats and plugins. The [optional panel](../askwatt-extension/README.md)
is built from these files, so run its `build.py` after changing them.

The two MiniLM files (23 MB) are not in git. Make them before publishing the page:

```
python askwatt-web/make_model.py
```
