---
description: Optional review labels (does not gate retrieval)
allowed-tools: Bash
---

Optional labels for memories. Retrieval ignores review status; new memories
are usable immediately. Prefer `/audit` for a periodic look at the store.

## Usage

`/review` - list labeled-pending memories
`/review approve <id>` - set the approved label
`/review reject <id>` - set the rejected label (archive to remove)

## Action

```bash
mem review $ARGUMENTS
```
