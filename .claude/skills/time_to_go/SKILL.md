---
name: time_to_go
description: Use when the author asks what is left until the work ends and how long it takes ("/time_to_go", "quais tarefas faltam", "quanto tempo falta", "liste as tarefas até terminar com estimativa de tempo", "quando termina?"). Argument - none, or a part of the work to restrict the list to (a milestone such as "M0", "publicação").
argument-hint: "[parte do trabalho]"
---

# time_to_go

Answers "what is left, and how long?" with one fixed layout, in pt-BR: my tasks, the author's tasks, the publication, and the
total. The author approved this layout on 2026-12-24: keep its parts, their order and their columns.

Read only. The skill starts no run and changes no file, and the runs in progress go on.

## 1. Collect

| What | Where |
|---|---|
| Time now | `date` |
| Running, and since when | the session's background tasks and agents; each workflow's `journal.jsonl` (`started` against `result`); the newest `progress.md` under `.superpowers/sdd/` of the checkout and of the worktrees; `gh run list` for the CI; `build/gpu-runs/` for the remote GPU |
| Queued | the STATE block of the status note of the project memory ("RESUME HERE"); the tasks of the plans in `docs/superpowers/plans/` that their ledger does not call complete; the milestones of the design that have no plan yet |
| Waiting for the author | the newest "Em andamento" block and the open items of `report-for-author.md` (its path is in memory) |

- When the sources disagree, the commits win, then the memory note, then the report.
- The ledger says which tasks are done, not the boxes (`- [ ]`) of the plans: nobody ticks those. Check each item that you list
  against the commits.
- The times of the CI are in UTC (local time + 3 h).
- For the publication, look for what is missing before it can start (a PyPI account and token, the final release of a pinned dependency), without
  printing any secret, and list it under "Suas tarefas".

## 2. Estimate

The time is that of Claude and the machines, not of a person. Take each estimate from the first source that exists:

1. a measured duration of the same task: the last line of a pytest log ("in 57.24s"), the time of an earlier CI run, or the time
   between the commits of a similar task, its reviews and corrections included. For a task in progress, subtract what has passed. The percentage in a pytest log counts
   tests, not time: do not extrapolate from it;
2. a measured duration of a similar task, of another machine or under load: scale it, and make the high end at least 1.5 times
   the low one;
3. judgement: say in the closing paragraph which rows have no measured basis.

Use a range when the source is wide ("1 h a 1 h 30 min"). An author's task gets a time only for a short reading
(about 150 words a minute); otherwise the column "Observação" says what it involves.

**Total** = the longest chain, not the sum. Tasks that run at the same time count once. These cannot overlap: two jobs on the same
card; a timing with anything else on that machine; the final test suites with the code still changing. A suite that ran before the last change of the code it tests
needs a row for its repetition. Two implementers never
work in the same worktree at the same time. When both cards are free, give one GPU job to each. Time for failures is not in the total: the
sentence after the table says what one adds. Add the chain to the
time now to get the hour, and give the total as a range from the low and high ends of the rows of the chain.

## 3. Answer

Fill in this template. Leave out a section with no item, and say so in one line when it is "Minhas tarefas".

```markdown
<First name of the author>, <one sentence: how much is left>. **A minha parte deve terminar <hoje, entre 20h e 22h>**. <What remains after it.>

## Minhas tarefas

| # | Tarefa | Situação | Tempo estimado |
|---|---|---|---|
| 1 | <task in the reader's words, no commit, run ID or file name> | <rodando desde 12:03 / depois da 1 / exige a máquina livre> | <1 h a 1 h 15 min> |

<One or two sentences: which rows run in parallel, and what a failure adds.>

## Suas tarefas

| Tarefa | Observação |
|---|---|

## Publicação, sob sua ordem

| Tarefa | Tempo estimado |
|---|---|

## Estimativa total

| Etapa | Tempo | Término previsto |
|---|---|---|
| Minhas tarefas | <7 a 9 h> | <hoje, entre 20h e 22h> |
| Publicação | <2 h 15 min a 3 h 30 min> | <depois da sua ordem> |
| **Total para encerrar tudo** | **<sum of the two rows>** | **<date, if the order comes when my tasks end>** |

<Where the numbers come from, which are the least certain, and that the author's readings are not in the total.>
```

- Rows of "Minhas tarefas" follow the order of execution and end with the delivery (knowledge graph, PR and merge, final report).
- Merge the steps of one deliverable into a row: 8 to 12 rows are enough. "Tempo estimado" is what is left, not the whole duration.
- The first sentence, the rows and "Estimativa total" give the same hours: check them before sending.
- If an earlier answer in this conversation gave another end time, say in one sentence what changed.
