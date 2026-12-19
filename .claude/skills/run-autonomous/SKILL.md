---
name: run-autonomous
description: Use when the author says they will be away or unavailable and asks for independent work until a date ("/run-autonomous 2027-01-04"), when they come back or end that period ("/run-autonomous stop", "voltei"), or to see the state of the period ("/run-autonomous status"). Also when an hourly AUTONOMOUS HEARTBEAT prompt arrives. Argument - an end date (YYYY-MM-DD), stop or status.
argument-hint: "[YYYY-MM-DD | stop | status]"
---

# run-autonomous

Keeps the program of the project memory moving while the author is away. Nobody types, so a session-only cron wakes the
session every hour. Decisions take the recommended option and are recorded; every improvement is committed and pushed;
at the first usage-limit refusal everything pauses; a report waits for the author. When the author comes back, the
skill hands over the report and asks the pending decisions one round at a time.

[AGENTS.md](../../../AGENTS.md) and the memory rules are binding. Autonomous mode changes **who decides** (the
recommended option instead of the author). It does not change **what is allowed**. A hard rule is never an option to
take by default.

## 1. Argument

| Argument | Do |
|---|---|
| `YYYY-MM-DD` | Section 2, start. If a period is already active, this is an extension: update the date in memory and replace the cron |
| `stop` | Section 6 |
| `status` | Section 7 |
| none | If the request names a date, use it. Otherwise ask for the end date once: the author is still present |

The period ends at 23:59 local time of the end date.

## 2. Start

1. Read `MEMORY.md`, the STATE block of the running-tasks note ("RESUME HERE") and the notes it links. List what is
   running (workflow run IDs, branches, worktrees) and what is queued, with the trigger of each queued item.
2. Write the period to memory. These are two notes; update them if `MEMORY.md` already lists them ("AUTHOR AWAY",
   "NO QUESTIONS"), otherwise create them:
   - `project`: the author's words verbatim, the end date, the cron ID, the report path, and "work alone, best efforts".
   - `feedback`: "never ask until <date>; take the recommended option everywhere, gates included; commit and push after
     every improvement".
   Put both at the top of `MEMORY.md`, and their dates in the STATE block.
3. **Report.** Use the path that memory names. If memory names none, create
   `.superpowers/sdd/<start-date>-autonomous/report-for-author.md`. `.superpowers/` is git-ignored: the report stays
   local and is never pushed. Write it in pt-BR, in sections: `## Em andamento (<data, hora>)`, `## Concluído`
   (commits per branch), `## Decisões tomadas por padrão`, `## Perguntas para o autor`, `## Números da tese que
   mudaram`, `## Segurança — ação do autor`.
4. **Heartbeat.** Call `CronCreate` with `cron: "17 * * * *"` (local time) and `recurring: true`, and use the template of section 3 as
   the prompt. Delete any older heartbeat first (`CronList`, `CronDelete`). Record the new ID in the `project` note.
   - A recurring cron expires after 30 days: it fires once more, with a note that this is the last run. If the period
     goes on beyond that, create a new cron on that last fire.
   - The cron is session-only. If the session ends, section 8 applies.
5. **Never leave the session idle.** If nothing is running and a queued item's trigger is met, launch it now
   (section 3, step 6).
6. Tell the author in one message, in pt-BR:
   - the period and the next heartbeat time (from the `CronCreate` result, not from the cron expression);
   - what is running, and what comes next;
   - the report path;
   - "/run-autonomous stop" to end the period.
   Ask nothing after this message.

## 3. Heartbeat

Cron prompt template. Fill in the dates; the text stays in English:

```text
AUTONOMOUS HEARTBEAT (author away until <END>; "<author's words>"). Follow section 3 of
.claude/skills/run-autonomous/SKILL.md: date check, runs, follow-ups, push, graphify, launch next, memory + report.
Never ask questions. If nothing changed, end the turn with one line.
```

On each fire, in order:

1. **Date.** If the end date is past, run section 6 up to step 3. The pending questions wait for the author.
2. **Limit.** If the STATE block says "paused at usage limit", go to section 5, step 3, and do nothing else.
3. **Runs.** Count each workflow's `journal.jsonl` lines (`started` and `result`, joined by key). Then read the branch
   logs and ledgers.
   - **Ended:** read its result, then do the follow-up that memory gives for it: merge, gate, next launch.
   - **Running:** while the session's background-task reminders still list a run as running, it is running, even if
     it is quiet. A GPU agent can be silent for hours.
   - **Stalled:** the reminders no longer list the run, it never sent a completion notification, and its journal has
     `started` lines without `result` lines. Resume it with `Workflow({scriptPath, resumeFromRunId})`. Never start a
     second copy of a run. A run from an earlier session follows section 8.
4. **Push** every branch with new commits: `git push origin <branch>`, with `-u` for a new branch.
   - Never force-push, and never push to `main`.
   - If the push is rejected because the remote moved, run `git pull --no-rebase --no-edit origin <branch>`, then push
     again.
   - If that pull stops on a conflict, resolve it only when every conflicting file belongs to work you did. Otherwise
     run `git merge --abort`, leave the branch unpushed, and queue the conflict in "Perguntas para o autor".
5. **Deliveries.** After a relevant delivery, run `graphify update docs` and `graphify update src` from the repository
   root, with `PYTHONUTF8=1`. They run locally only, never with an API key.
6. **Launch next.** Do this when nothing is running, or when a free slot does not compete with the running jobs:
   - launch the next queued item whose trigger is met, in the order that memory gives;
   - run at most one GPU job at a time; a GPU job needs no other `python.exe` in `nvidia-smi`;
   - timings and benchmarks need an idle machine;
   - a large task goes through the superpowers chain first: brainstorm, spec, builder check, plan, then an execution
     workflow.
7. **Record.** Update the STATE block and the report: run IDs, commits, what ended, and what is next.
8. If nothing changed, end the turn with one line ("heartbeat HH:MM: nada mudou; N runs em andamento").

## 4. Decisions without the author

Never call `AskUserQuestion`, and never end a turn on a question. Sort each decision into one of three kinds:

| Kind | Example | Do |
|---|---|---|
| A choice with a recommended option | design gate, spec option, execution method, tolerance | Take the recommended option. Record it where it lives (the spec's decision table, the ledger, the changelog if it touches the text), and add one line to "Decisões tomadas por padrão" |
| A fact only the author knows | what the 2006 code did, the source of a printed number, which edition was cited | Do not guess, and leave the thesis text as it is. In the spec, ledger or changelog, write "não é possível determinar" and what is missing. Queue the question in "Perguntas para o autor" with evidence and a recommended answer, and go on with everything that does not depend on it |
| Outside what was authorised | push to `main`, force-push, publishing a package, deleting branches or worktrees that others use, sending content to an external service, rewriting a protected folder or a frozen figure | Do not do it. Queue it as a question |

Approval of one item does not extend to the next. A text correction to the thesis needs the author's request; without
one, it goes to the changelog's open items with evidence.

## 5. Usage limit

The account's usage percentage is not visible to the session. Treat the first refusal as the 98 % mark:

1. At the first agent or workflow refused for a usage or rate limit, launch nothing new and do not retry in a loop.
2. Stop the runs whose agents are being refused (`TaskStop`). A run that is still making progress keeps running. In
   the STATE block, write "paused at usage limit", the time, and a "to resume" list: each stopped run ID with its
   script path, then each refused launch, which has no run ID yet and stays queued.
3. On each later heartbeat, resume the first entry of the "to resume" list, and only that one: by `resumeFromRunId`
   for a run, finished agent calls coming back from cache, or as a new launch for a queued item.
   - If it is refused again, stop and wait for the next heartbeat.
   - If it runs, remove it from the list. Resume the next entry on each heartbeat, and clear the pause once the list
     is empty. Until then, step 2 of section 3 keeps sending the heartbeat here.
4. If the author gives a source for the percentage (a status line or a file), read it before each launch and pause at
   98 %.

## 6. Stop or return

Run this on `stop`, at the end date, or when the author says they are back ("voltei", "estou de volta"). A
`status` call, or a request the author sends during the period without saying they are back, does not end it: answer
it, do the request, and keep the period running.

1. Delete the heartbeat (`CronList`, `CronDelete`). Running workflows keep running.
2. Mark the period ended in both memory notes, with the date. Keep the notes; they are the record. Only "never ask"
   ends. The other rules the author gave during the period stay in force, such as "a cada melhoria, commit e push" and
   graphify after each delivery, unless the author's words tied them to the absence.
3. Finish the report: a final `## Resumo` with what was done per branch, the numbers of the thesis that changed, what
   is still running, the open items and the security notices.
4. If the author is present, give the summary in pt-BR, then ask the pending decisions iteratively:
   - Use `AskUserQuestion`, at most 4 questions per round.
   - Each question stands on its own: it names the file and item, and gives the evidence in one line.
   - The recommended option comes first.
   - Apply each round's answers at once (commit and push), and save them in a decisions note in memory.
   - Then ask the next round, until "Perguntas para o autor" is empty.
   - The author's free-text answers and new requests come before the remaining questions.

## 7. Status

Report in pt-BR, as a short table: the period and the time left, the cron ID and its next run, each run (what it is,
where it is, its last commit), the queue with its triggers, the last heartbeat, and whether the session is paused at the
usage limit. Change nothing.

## 8. Session restart

The cron and the `resumeFromRunId` cache die with the session. In a new session, if memory shows an active period whose
date has not passed:

1. Recreate the heartbeat (section 2, step 4) and record the new ID. Update the content of the existing memory notes;
   do not rename them, because other notes link to them by name.
2. Runs from the old session cannot be resumed. Read each run's ledger and branch log to find its last approved task.
   Then save a copy of its script whose task list starts after that task, and launch the copy with the same `args`.
   Launch one run per heartbeat, under the GPU and idle-machine rules of section 3, step 6. Never start again from the
   beginning on top of committed work.
3. Note the restart in the report and in a one-line message to the author, who may read it later.

## Red flags

| Thought | Do instead |
|---|---|
| "One quick question is cheaper than a wrong default" | Take the recommended option and record it; queue it if it is a fact only the author knows |
| "I will push them all at the end" | Push after every improvement; a cut-off session loses what was not pushed |
| "The limit has surely reset; relaunch everything" | Resume one run, then one per heartbeat |
| "That run looks stuck; start it again" | Resume it by run ID; never start a second copy |
| "The commits explain themselves" | Update the STATE block and the report every time something changes |
| "Nothing is queued, so I can stop" | Check the triggers again, then write a clear "done" state in the STATE block |
| "The author would surely want this text fixed" | Without a request, it goes to the changelog's open items |
