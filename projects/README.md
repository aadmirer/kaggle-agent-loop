# projects/

One folder per project the engine builds.

```
projects/
  ACTIVE              one line: folder name run by default
  _template/          copied by tools/new_project.ps1
  <name>/
    README.md         what the project is
    goal.md           goal + needed details + exact PASS condition (agent reads this)
    progress.md       agent appends attempts here (last 3000 chars go to the model)
    rules.md          project rules (added on top of root rules.md)
    notes.md          decisions, links
    kaggle/           main.py (agent rewrites) + kernel-metadata.json (id agent-<name>)
    context/          reference files for the writer
```

```
New      : .\tools\new_project.ps1 <name> -Activate
Run      : Actions > agent > Run workflow > project = <name>   (blank = ACTIVE)
Stuck    : issue "Agent stuck: <name> ..." -> comment guidance (RULE: ... = permanent) -> auto restart
Legacy   : no ACTIVE and no input -> root goals.md / progress.md / kaggle/ (unchanged behaviour)
```