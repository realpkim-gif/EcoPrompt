// Connects the panel to the Claude chat in its tab, then starts AskWatt with what it saved for that one chat.
{
  const tab = Number(new URLSearchParams(location.search).get("tab")), off = document.getElementById("offline");
  let port, link = null;
  const show = yes => { off.hidden = !yes; };
  function connect() {
    port = chrome.tabs.connect(tab);
    port.onDisconnect.addListener(() => { void chrome.runtime.lastError; show(true); setTimeout(connect, 1000); });
    port.onMessage.addListener(m => {
      show(false);
      if (m.sent) link?.sent?.();
      if ("placed" in m) link?.placed?.(m.placed);
      if (m.taken) link?.taken?.(m.taken);
      if ("hasText" in m) link ? (link.last = m.hasText, link.hasText?.(m.hasText)) : 0;
      if ("effort" in m) link?.effort?.(m.effort, m.set);
      if (!m.chat) return;
      if (m.moved && link?.chat === "new") {           // the new chat got its address: its settings and savings go with it
        localStorage[`askwatt:${m.chat}`] ??= localStorage["askwatt:new"] || "{}";
        delete localStorage["askwatt:new"];
      }
      if (link && link.chat !== m.chat) return location.reload();
      if (link) return;
      link = window.AskWattLink = { chat: m.chat, level: m.effort, change: level => port.postMessage({ effort: level }), put: text => port.postMessage({ put: text }), take: () => port.postMessage({ take: true }),
        ready: () => link.hasText(!!link.last) };
      document.body.append(Object.assign(document.createElement("script"), { src: "app.js" }));
    });
  }
  connect();
}
