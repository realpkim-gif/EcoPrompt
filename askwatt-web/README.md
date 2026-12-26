# Shared files of the AskWatt side panel

**The product is the [side panel](../askwatt-extension/README.md).** This folder holds the page it is built from. It began as a
separate AskWatt website, which we no longer develop.

`index.html` and `style.css` are the page, `app.js` runs it, `repeats.js` finds exact copies, `rules.js` checks reworded ones
(from `ecoprompt/vetoes.py`), `match.js` runs MiniLM, `tasks.js` is the shared task list and `import.js` is used only by the old
website. After changing a file, run `python askwatt-extension/build.py`.

The two MiniLM files (23 MB) are not in git. Make them first:

```
python askwatt-web/make_model.py
```
