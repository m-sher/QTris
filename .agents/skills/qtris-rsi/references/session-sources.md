# QTris session locations

Paths below were verified in the November 2026 inventory. Start with the provider index and exact checkout aliases. Preserve source timestamps and IDs when the same turn exists in several stores.

| Provider | Index and recovery path |
| --- | --- |
| Claude | Filter ~/.claude/history.jsonl by its project field. Join ~/.claude/sessions process metadata and ~/.claude/projects/-home-micha-python-files-Tetris-QTris/. The latter has notebook/notes.md and diagnose_digest.txt even when transcript files have expired. A historical directory listing survives in Grok session 01a06086-0275-7f93-9786-98c7949d0b42. Filename evidence identifies an ID without furnishing a conversation. |
| Codex | In the active Codex root query state_*.sqlite in read-only mode. Select threads.id, cwd, source, archived and rollout_path for QTris, its prior Evals path and relevant sibling workspaces. Inspect the named rollout and human role records. Check session_index.jsonl and archive directories for paths absent from the database. A long resumed rollout may span several weeks. |
| Cursor Linux | Check ~/.cursor/projects/ for exact repository and earlier QTris-Autoregressive slugs, then agent-transcripts/ and nested subagents. Older ~/.cursor/chats/ SQLite stores include Evals sessions. Compare normalized message prefixes before counting apparent independent asks. |
| Cursor desktop and SSH | Match Cursor/User/workspaceStorage/*/workspace.json to the project URI including SSH authority. Open the existing desktop databases read-only. Use the indexed composerHeaders workspaceId and cursorDiskKV composer/bubble IDs in User/globalStorage/state.vscdb. Older SSH workspaces can retain workspace-local composer indexes with zero global header hits. The primary Windows profile lives under /mnt/c/Users/micha/AppData/Roaming/Cursor/User. Keep queries bounded to the matching workspaces and all staging on Linux. Check a backup or conversation-search index for otherwise missing bodies. |
| Grok | ~/.grok/sessions/%2Fhome%2Fmicha%2Fpython-files%2FTetris%2FQTris/ has per-ID summary.json and chat_history.jsonl. summary.json identifies delegated sessions. The repository's .grok/workflows files contain experiment definitions. |
| Gemini | Hash exact absolute checkout paths with SHA-256 and match ~/.gemini/tmp/<hash>/chats. The 19b4e74a… prefix identifies /home/micha/python-files/Evals/QTris. Inspect prompts before classifying an experiment as active research. |

When a new provider or worktree appears, record how its inventory was reconciled in the dated review. Keep private chat bodies and credentials out of reports.
