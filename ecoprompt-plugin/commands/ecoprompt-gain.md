---
description: Show the tokens, dollars and estimated energy EcoPrompt has saved on this machine
argument-hint: [price per million input tokens, default 4]
allowed-tools: mcp__ecoprompt__savings_report
---

Call `savings_report` (pass `price_per_mtok` = $ARGUMENTS if a number was given) and show the result as a
short scoreboard: calls, tokens in → out, tokens saved and %, dollars saved at that price, estimated energy
saved (Wh) with its stated assumption, and EcoPrompt's own compute time. Do not round small values to zero.
