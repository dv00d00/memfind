# Should usage change core memory or retrieval order?

**Recommendation, 4 December 2026.** Keep the current core admission rule and displayed order. The most-read curated note concerned one development environment. Promoting notes by prior session count also reduced the number of later-opened notes in the first curated slot, from 35 to 27 on 50 labeled lists.

## Core memory

The leading curated note was explicitly opened in 59 distinct known-turn sessions across six months, all on Claude. Its existing theme pointer addresses the task that triggered those reads. An editor shortcut also appeared across five months and 29 sessions. The workstation theme already names the exact trigger. Both are examples of repeat demand within a recognizable task. Neither establishes a rule that every session needs to carry. Low explicit read counts also give little grounds for removing a resident rule, since applying an injected rule requires no file read.

Claude recorded 879 explicit theme-index reads and 20 root-index reads. Codex recorded 85 and 124 respectively. Both indexes had zero recorded hook exposures. The hook's `memory` category also mixes 4,753 curated-note rows with 3,175 anchored rows from provider-managed Markdown. Pooling these as one category would distort both demand and exposure. The two-hop structure dates to memory-store commit `2e15330` on 8 August. Memfind separates top-level curated files and provider Markdown in `a424b7c:Store.cs:43` and `a424b7c:Store.cs:129`.

## What the backfill measures

The snapshot through 4 December 11:27 UTC contains 5,190 recorded displays and 2,909 confirmed opens. A curated leaf below means a top-level memory-store note other than the resident index. An exposure counts a distinct provider, session, known turn and leaf. A match requires a strictly later successful read of that leaf in the same turn. Repeated appearances count once. For a transcript or provider memory passage, the displayed line also matters.

| UTC period in 2026 | Claude matched / exposed leaves | Codex matched / exposed leaves |
|---|---:|---:|
| Through 24 Sep | 0 / 0 | 0 / 0 |
| 25 Sep–7 Oct | 46 / 744 | 0 / 0 |
| 8–22 Oct | 28 / 688 | 4 / 37 |
| 23 Oct, transition day | 0 / 3 | 1 / 19 |
| 24 Oct–1 Dec | 118 / 2,466 | 27 / 487 |
| 2 Dec, transition day | 0 / 67 | 1 / 2 |
| 3–4 Dec, partial final day | 4 / 58 | 0 / 18 |

Claude had 261 known-turn leaf opens before the first captured display on 25 September. Source mix also changed. Agent results first appear on 8 October, the day of `2ab3e56`. Codex-provider displays begin on 13 October, ahead of the 22 October native hook commit `dd94c2e`. Codex transcript results first appear for the Codex provider on 23 October and for Claude on 25 October. The fused native hook and chat freshness landed on 23 October in `53e0180`. Full-text retrieval and harness-turn filtering landed separately on 2 December in `ba196bb` and `2c47860`. The database lacks per-display model and configuration fields. These date bands describe the observed population. Only four later-matched leaves across 76 exposures fall on the two days following the December commits.

Of 1,633 distinct turn–leaf pairs with a Claude read, 712 had *any* previous display in the turn and 196 of those appeared in that display or another earlier one. Codex had 66, 48 and 33 respectively. Of the resulting 531 opened leaves absent from earlier lists, 246 followed an explicit theme-index read. Sequence alone does not establish navigation or causation. The file may have been opened for maintenance, discovered independently or requested by the user. Reads through ambiguous shell commands are omitted. A displayed snippet may already answer the question. An absent display leaves exposure unknown. The two providers recognize different tool shapes. See `a424b7c:ClaudeUsageHistory.cs:85`, `a424b7c:CodexUsageHistory.cs:86` and `a424b7c:HistoryInput.cs:145`.

## Chronological replay

Freeze usage on 1 November UTC. For each candidate count distinct provider/session pairs that opened it before that date, excluding the evaluated session. Use the first recorded list of each known turn from 1 November through 1 December. Reorder only curated candidates already on that list, retaining historical order for equal counts. Credit a candidate only for a later confirmed read before the next display in the turn and before the test cutoff. This uses the printed historical list and avoids reconstruction from today's corpus.

| Provider | Lists with at least two leaves | Lists with a matched read | Historical first leaf matched | Popularity-first matched | Historical-only / popularity-only wins |
|---|---:|---:|---:|---:|---:|
| Claude | 397 | 45 | 32 | 24 | 11 / 3 |
| Codex | 40 | 5 | 3 | 3 | 1 / 1 |

The historical first leaf matched on 35/437 eligible lists under the recorded behavior, versus 27/437 for the replay. The other 387 lists supplied no positive label. Exposure and position favor the historical order. Across both providers and all periods, subsequent opens occurred on 148/1,989 leaves at best observed position one, 53/1,420 at two and 28/1,180 at three. The replay measures agreement with observed opens. It cannot estimate what users would open under a reordered list, or evaluate candidates the hook never surfaced.

**Next experiment.** If ordering is revisited, compare the existing stack with a session-local preference for a previously opened leaf when two eligible curated results have close underlying ranking scores. Freeze the rule before collecting fresh data, log the candidate set, ranking configuration, display order and empty displays, and judge both orders blind on the same prompts. Report results separately by provider, including the fraction of prompts affected and uncertainty clustered by session. The November comparison gives enough evidence to decline a global popularity boost. December coverage leaves the local preference and the current stack's relative performance open.

<details>
<summary>Reproduce the counts and replay in SQLite</summary>

Run the following in a single read-only connection to the backfilled database. Tables created here are temporary. The analyzed file had SHA-256 `729caa690172cc242e87da7aef208df52ac87cf79c512ccf1873d433e041f2b4`.

```sql
CREATE TEMP TABLE obs AS
SELECT e.id, provider, session, turn, at_utc_ticks t, action, position, source_id n,
       source, lower(replace(file,char(92),'/')) path, line,
       date(at_utc_ticks/10000000-62135596800,'unixepoch') day
FROM events e JOIN hits h ON h.event_id=e.id JOIN sources s ON s.id=h.source_id;
CREATE INDEX obs_turn ON obs(provider,session,turn,action,t);
CREATE TEMP TABLE leaf AS SELECT * FROM obs
WHERE source='memory' AND path<>'memory.md' AND instr(path,'/')=0;
CREATE INDEX leaf_event ON leaf(id);
CREATE INDEX leaf_turn ON leaf(provider,session,turn,action,n,t);
CREATE TEMP VIEW pairs AS
SELECT provider,session,turn,n,min(CASE WHEN action='shown' THEN t END) shown,
       min(CASE WHEN action='opened' THEN t END) first_read,
       max(CASE WHEN action='opened' THEN t END) last_read,
       min(CASE WHEN action='shown' THEN position END) best
FROM leaf WHERE turn IS NOT NULL GROUP BY 1,2,3,4;

SELECT provider,action,count(*) events,sum(turn IS NULL) unknown_turn FROM events GROUP BY 1,2;
SELECT provider,source,min(day) first_seen FROM obs WHERE action='shown' GROUP BY 1,2;
-- Raw events and hit rows by provider, action and path family.
SELECT provider,action,CASE WHEN source<>'memory' THEN 'transcript'
 WHEN path='memory.md' THEN 'root' WHEN path LIKE 'index/%' THEN 'theme'
 WHEN instr(path,'/')=0 THEN 'leaf' ELSE 'provider Markdown' END family,
 count(DISTINCT id) events,count(*) hit_rows FROM obs GROUP BY 1,2,3;
-- A displayed source counts once per known turn. Best position handles redisplays.
SELECT provider,best,count(*) exposed,sum(coalesce(shown<last_read,0)) matched
FROM pairs WHERE shown IS NOT NULL GROUP BY 1,2;
-- Among leaf opens, distinguish prior exposure to any list and to this leaf.
WITH z AS (SELECT p.*, (SELECT min(t) FROM obs o WHERE
 (o.provider,o.session,o.turn)=(p.provider,p.session,p.turn) AND action='shown') any_shown,
 EXISTS(SELECT 1 FROM obs o WHERE (o.provider,o.session,o.turn)=(p.provider,p.session,p.turn)
 AND action='opened' AND source='memory' AND path LIKE 'index/%' AND t<p.first_read) seen_theme
 FROM pairs p WHERE last_read IS NOT NULL)
SELECT provider,count(*) opens,sum(any_shown<last_read) after_list,sum(shown<last_read) matched,
 sum(any_shown<last_read AND coalesce(shown<last_read,0)=0 AND seen_theme) prior_theme
FROM z GROUP BY 1;
-- Highest session breadth, anonymized.
WITH s AS (SELECT n,provider,session,min(day) first_day FROM leaf
 WHERE action='opened' AND turn IS NOT NULL GROUP BY 1,2,3)
SELECT count(*) sessions,group_concat(DISTINCT provider) providers,
 (SELECT count(DISTINCT substr(day,1,7)) FROM leaf l WHERE l.n=s.n
 AND action='opened' AND turn IS NOT NULL) months FROM s GROUP BY n ORDER BY sessions DESC LIMIT 1;

-- Era cohorts. Compare dates in UTC. Count known-turn exposures inside each band.
WITH bins AS (SELECT *,CASE WHEN day<'2026-09-25' THEN 0 WHEN day<'2026-10-08' THEN 1
 WHEN day<'2026-10-23' THEN 2 WHEN day<'2026-10-24' THEN 3 WHEN day<'2026-12-02' THEN 4
 WHEN day<'2026-12-03' THEN 5 ELSE 6 END era FROM leaf WHERE turn IS NOT NULL),
 x AS (SELECT era,provider,session,turn,n,min(t) FILTER(WHERE action='shown') d,
 max(t) FILTER(WHERE action='opened') r FROM bins GROUP BY 1,2,3,4,5)
SELECT era,provider,count(d) exposed,sum(coalesce(d<r,0)) matched,count(r) opened
FROM x GROUP BY 1,2;

CREATE TEMP TABLE train AS SELECT DISTINCT n,provider,session FROM leaf
WHERE action='opened' AND turn IS NOT NULL AND day<'2026-11-01';
CREATE INDEX train_note ON train(n);
WITH shows AS (SELECT DISTINCT provider,session,turn,id,t FROM obs
 WHERE turn IS NOT NULL AND action='shown'),
 seq AS (SELECT *,row_number() OVER w k,lead(t) OVER w next_t FROM shows
 WINDOW w AS (PARTITION BY provider,session,turn ORDER BY t,id)),
 labels AS (SELECT l.*, (SELECT count(*) FROM train q WHERE q.n=l.n
 AND (q.provider,q.session)<>(l.provider,l.session)) freq,
 EXISTS(SELECT 1 FROM leaf r WHERE (r.provider,r.session,r.turn,r.n)=(l.provider,l.session,l.turn,l.n)
 AND r.action='opened' AND r.t>l.t AND (next_t IS NULL OR r.t<next_t) AND r.day<'2026-12-02') hit
 FROM seq JOIN leaf l USING(id) WHERE k=1 AND l.day>='2026-11-01' AND l.day<'2026-12-02'),
 ranks AS (SELECT *,row_number() OVER(PARTITION BY id ORDER BY position) orig,
 row_number() OVER(PARTITION BY id ORDER BY freq DESC,position) proposed FROM labels),
 lists AS (SELECT provider,id,max(hit) labeled,max(hit AND orig=1) a,max(hit AND proposed=1) b
 FROM ranks GROUP BY 1,2 HAVING count(*)>=2)
SELECT provider,count(*) lists,sum(labeled) labeled,sum(a) original,sum(b) popularity,
 sum(a AND NOT b) original_only,sum(b AND NOT a) popularity_only FROM lists GROUP BY 1;
```

</details>
