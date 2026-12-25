---
description: Suggest repeated sentences in a file and let the user choose which ones to delete
argument-hint: <file path> [eco|super]
allowed-tools: mcp__ecoprompt__suggest_deletions, mcp__ecoprompt__delete_chosen
---

Review the repeats in this file with the user: $ARGUMENTS

1. Call `suggest_deletions` with the path. Set `is_rag=true` for retrieved RAG context, and use `mode="super"` only if
   the user asked for it; otherwise only exact copies are listed, so say that. Nothing is deleted at this step.
2. Show a numbered list: each suggested sentence, whether it is an exact copy or reworded, and for reworded ones the
   sentence in `already_said_in`. If the list is empty, say so and stop.
3. Ask the user which numbers to delete, and wait for the answer. Never choose for them.
4. Call `delete_chosen` with only the `id`s they picked. Report the new file and tokens before → after.
