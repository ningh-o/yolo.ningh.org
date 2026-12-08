# Tutorial outlines

Design documents for the Learn room. Nothing in this directory is imported by the
app: the runtime reads `content/*.json`, and these outlines are where the prose,
the contracts and the exercises are worked out before they become lessons.

- [tasks.md](tasks.md) — the seven task families (detection plus the `-seg`,
  `-sem`, `-depth`, `-pose`, `-obb` and `-cls` suffixes): output contract,
  annotation format, metric, training loss, browser constraints and a lab
  exercise for each, with a status line that says what actually runs here.

## Ground rules

- [../tasks.md](../tasks.md) is the support matrix and the only place that
  decides whether a task is supported. This directory explains the contract; it
  never upgrades a status.
- A task is described in the voice its status allows: **implemented** may teach
  the full loop, **inference only** may teach decode and interpretation but not
  labelling or training, **planned** must say so in the first sentence.
- Numbers follow [../content.md](../content.md): published benchmark values with
  the benchmark named, `null` instead of a guess, no invented mAP.
- When an outline becomes a lesson it also becomes bilingual. English and Chinese
  contribute the same block structure, both at textbook depth.

## Promoting an outline into a lesson

The Learn room reads `content/curriculum.json` (English),
`content/curriculum.zh.json` (Chinese) and `content/courses.json` (course and
module structure). `content/curriculum.test.ts` enforces the shape, so the steps
below are its requirements, not style advice.

1. **Pick a slug and a section.** One outline section maps to one lesson. A
   section that covers two families (`-seg` and `-sem`) either becomes two
   lessons or one lesson that keeps both contracts explicit — never one that
   merges them into a single paragraph.
2. **Write the English lesson** in `content/curriculum.json`:
   - `slug` kebab-case and unique, `track` one of `foundations`, `lineage`,
     `practice`, `level` one of `intro`, `core`, `deep`;
   - `summary` longer than 20 characters, `minutes` an integer between 7 and 16,
     `blocks` at least 4;
   - block types: `prose`, `callout` (`note`/`warn`/`tip`), `exercise`, `quiz`,
     `formula`, `code`, `diagram`, `compare`, `timeline`, `shapes`, `nms`,
     `assignment`. Every `diagram`/`compare` family id must be one of the
     canonical family ids the test validates, and every quiz `answer` must be a
     valid option index.
3. **Mirror it in `content/curriculum.zh.json`** with the same slug, the same
   number of blocks and the same block types in the same order. Chinese prose
   across the lesson must exceed 800 characters and must include a quiz block.
   Translate the exercise prompt and the `success` criterion, not just the prose.
4. **Wire it into a module** in `content/courses.json`. There are exactly five
   courses and every lesson must be referenced by exactly one module, so a new
   lesson without a module entry fails the suite. The curriculum is capped at 40
   lessons in total.
5. **Rebuild.** `react-router.config.ts` derives `/learn/<slug>` from
   `curriculum.json`, so no prerender path needs editing by hand — but the page
   only exists after `pnpm build`. Confirm `build/client/learn/<slug>/index.html`
   is present.
6. **Run the gates**: `pnpm vitest run content`, then `pnpm typecheck`, `pnpm
   test`, `pnpm build`.

### Where these lessons fit

The curriculum currently ships 32 lessons across five courses. `vision-tasks`
already frames classification, detection, segmentation and keypoints as a
decision problem; the outline here is the per-family depth that follows it. The
cheapest integration is a new module in the `datasets` course, because the label
format is what actually changes between tasks:

| Proposed slug | Covers (outline section) | Minutes | Blocks |
| --- | --- | --- | --- |
| `task-contract-detection` | Detection | 10 | prose, code, formula, exercise, quiz |
| `task-contract-segmentation` | Instance segmentation, Semantic segmentation | 12 | prose, code, callout, exercise, quiz |
| `task-contract-depth` | Depth | 9 | prose, code, formula, exercise, quiz |
| `task-contract-pose-obb` | Pose, OBB | 12 | prose, code, formula, exercise, quiz |
| `task-contract-classification` | Classification | 9 | prose, code, exercise, quiz |

That is 37 lessons, inside the cap, and every task family from
[tasks.md](tasks.md) is covered. One lesson per family (seven lessons, 39 total)
also fits, but leaves no headroom for later stages such as pose annotation or
segmentation training.

Two rules for the wording of these lessons:

- A planned task's lesson must open by saying the task is not runnable in this
  lab, and its exercise must be labelled offline until the adapter ships.
  Moving a status forward is allowed only after `docs/tasks.md` and the code
  agree.
- The exercises in the outline assume the rooms that exist: `/playground`,
  `/zoo`, `/learn` (plus the course, lesson, timeline, compare, glossary and
  about pages). There is no annotation or training room. Do not write an
  exercise that needs a room, model or adapter that has not shipped.

## Not covered here

`docs/` is documentation, and `vitest.config.ts` only collects
`app/**/*.test.{ts,tsx}`, `content/**/*.test.ts` and `scripts/**/*.test.mjs`.
Nothing under this directory is type-checked or test-covered, so a claim here
is validated by review — and, after promotion, by
`content/curriculum.test.ts`.
