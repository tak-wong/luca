# knowledge/: design notes and decisions

Background of the LUCA agents: what each one does, why it is built this way, and what was measured.
The list of documents is in [INDEX.md](INDEX.md).

| Folder | Content |
|---|---|
| `notes/` | One topic per file: the preprocessing agent, the artefact check, the four uncertainty stages, the model ensemble, the run viewer, the task |
| `decisions/` | Architecture decision records (ADRs): context, decision, consequences. Numbered; the gaps (0001, 0002) concern the internal development setup and are not part of this repository |
| `sources/` | The task description of challenge 1.23 (PDF and transcription) |

Start with the [uncertainty overview](notes/uncertainty-overview.md) and the [preprocessing agent](notes/preprocessing-agent.md).

Every file has YAML front matter (`title`, `date`, `authors`, `status`, `tags`).
Some notes were written with AI coding assistants and checked by the team; the authors are listed in the front matter.
Numbers in the notes are from the runs described there. Items marked `TODO` or `[citation needed]` are open.
Links to the internal development logs were removed; the text that pointed to them is kept.
