// Opens the panel for one tab. Tabs without a Claude chat have no panel.
chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true });
chrome.runtime.onMessage.addListener((message, { tab }) => {
  if (!tab) return;
  chrome.sidePanel.setOptions({ tabId: tab.id, path: `panel.html?tab=${tab.id}`, enabled: true });
  if (message === "open") chrome.sidePanel.open({ tabId: tab.id });   // allowed only right after the user's click
});
