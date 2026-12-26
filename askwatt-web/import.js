// Reads chats and plugins from pasted text or files. Everything stays in the browser.
const AskWattImport = (() => {
  const clean = list => list.map(m => ({ role: m.role, content: String(m.content || "").trim() })).filter(m => m.content);
  const role = r => /^(human|user|you|me)$/i.test(r) ? "user" : "assistant";
  const partText = c => typeof c === "string" ? c : Array.isArray(c) ? c.map(p => typeof p === "string" ? p : p?.type === "text" || p?.text ? p.text || "" : "").filter(Boolean).join("\n\n") : "";

  function one(c) {
    if (!c || typeof c !== "object") return null;
    let list;
    if (Array.isArray(c.chat_messages)) {                      // Claude's own export
      list = c.chat_messages.map(m => ({ role: role(m.sender || ""), content: partText(m.content) || m.text }));
    } else if (c.mapping && typeof c.mapping === "object") {   // ChatGPT's export: follow the branch that was open last
      list = [];
      const seen = new Set();
      let id = c.current_node || Object.keys(c.mapping).find(k => !c.mapping[k].children?.length);
      for (; id && c.mapping[id] && !seen.has(id); id = c.mapping[id].parent) {
        seen.add(id);
        const m = c.mapping[id].message;
        if (/^(user|assistant)$/.test(m?.author?.role)) list.unshift({ role: m.author.role, content: partText(m.content?.parts) });
      }
    } else if (Array.isArray(c.messages)) {
      list = c.messages.map(m => ({ role: role(m.role || m.sender || ""), content: partText(m.content) || m.text }));
    } else return null;
    const turns = clean(list);
    return turns.length || c.draft ? { name: String(c.name || c.title || turns[0]?.content || "Imported chat").slice(0, 80), turns, draft: String(c.draft || "") } : null;
  }

  const WHO = "You|Human|User|Me|Claude|Assistant|AI|ChatGPT|Gemini";
  // "You said: ..." and "ChatGPT:" labels at the start of a line, with or without Markdown marks
  const LABEL = new RegExp(`^[ \\t]*(?:#{1,6}[ \\t]*)?(?:\\*\\*)?(${WHO})(?:[ \\t]+(?:said|responded|replied))?(?:\\*\\*)?[ \\t]*:(?:\\*\\*)?[ \\t]*|^[ \\t]*(?:#{1,6}[ \\t]+|\\*\\*)(${WHO})(?:\\*\\*)?[ \\t]*$`, "gim");

  // [{name, turns, draft}]
  function chats(text) {
    text = text.trim();
    if (/^[[{]/.test(text)) {
      try {
        const j = JSON.parse(text);
        const list = Array.isArray(j) ? (j[0]?.role ? [{ messages: j }] : j) : Array.isArray(j.conversations) ? j.conversations : [j];
        return list.map(one).filter(Boolean);
      } catch { /* not JSON after all: read it as text */ }
    }
    const marks = [...text.matchAll(LABEL)];
    const turns = clean(marks.map((m, i) => ({ role: role(m[1] || m[2]), content: text.slice(m.index + m[0].length, marks[i + 1]?.index) })));
    if (!turns.some(t => t.role === "user") || turns.length < 2) return [];
    return [{ name: turns[0].content.slice(0, 80), turns, draft: "" }];
  }

  // [[path, text]] of the wanted files inside a zip, or the file itself
  async function files(file, want) {
    if (!/\.(zip|plugin|skill)$/i.test(file.name)) return [[file.name, await file.text()]];
    if (!window.JSZip) throw Error("The unzip tool did not load. Unzip the file and choose the files inside it.");
    const zip = await JSZip.loadAsync(file);
    return Promise.all(Object.values(zip.files).filter(f => !f.dir && want.test(f.name) && !/(^|\/)(\.|__MACOSX|node_modules)[^/]*\//.test(f.name.replace(/\.claude-plugin\//, ""))).slice(0, 300).map(async f => [f.name, await f.async("string")]));
  }

  // One skill or command: {name, about, text}
  function plugin(path, text) {
    const head = text.match(/^\uFEFF?---\r?\n([\s\S]*?)\r?\n---\r?\n?/), field = k => {
      const m = head?.[1].match(new RegExp(`^${k}:[ \\t]*(?:[>|][-+]?[ \\t]*\\r?\\n((?:[ \\t]+.*(?:\\r?\\n|$))+)|(.*)$)`, "m"));
      return (m?.[1] || m?.[2] || "").replace(/\s+/g, " ").trim().replace(/^(["'])(.*)\1$/, "$2");
    };
    const parts = path.split("/"), base = parts.pop().replace(/\.md$/i, "");
    const name = (field("name") || (/^skill$/i.test(base) ? parts.pop() || "skill" : base)).toLowerCase().replace(/[^\w:-]+/g, "-").slice(0, 50);
    const body = text.slice(head?.[0].length || 0).trim();
    return body ? { name, about: field("description").slice(0, 200), text: body, on: false } : null;
  }
  const isPlugin = p => /(^|\/)SKILL\.md$/i.test(p) || /(^|\/)(commands|agents)\/[^/]+\.md$/i.test(p);

  return { chats, files, plugin, isPlugin };
})();
