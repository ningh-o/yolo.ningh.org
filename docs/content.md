# Learning content

`content/families.json`, `content/curriculum.json` and `content/glossary.json`
are the source of truth for the learning room. Types live in
`app/lib/content-types.ts`. Keep the JSON valid and factual; no marketing copy.

## Required coverage

Families, oldest first: `v1`, `v2`, `v3`, `v4`, `v5`, `v6`, `v7`, `v8`, `v9`,
`v10`, `v11`, `v12`, `v13`, `v26`. Every family needs:

- identity: name, year, month, authors, org, license, status, tagline, summary
- at least one paper or code link
- 4–6 highlights, 3–6 changes vs. its predecessor
- architecture: input, backbone, neck, head, activation, normalization,
  anchors (prose), `anchorMode` (`anchor-based` or `anchor-free`), assignment,
  losses, strides, and 5–7 `blocks` with real details
- strengths, limits, legacy
- variants with params / GFLOPs / COCO mAP where published; use `null` when a
  number is not available rather than guessing
- a `metricsNote` stating the benchmark and input size

Eras in `families.json` must partition the families: every family appears in
exactly one era, in chronological order.

## Accuracy rules

- Use published COCO val2017 numbers at 640 px unless the note says otherwise.
  Historical releases (v1–v4) used VOC and different input sizes; label those.
- Do not attribute YOLOv6/YOLOv7/v9/v10/v12/v13 to Ultralytics. They are
  independent research releases. YOLOv5/v8/YOLO11/YOLO26 are Ultralytics.
- Licenses: v5/v8/v11/v26 and YOLOv12/v13 are AGPL-3.0; v9 is GPL-3.0; v10 is
  AGPL-3.0; v6 is GPL-3.0; v7 is GPL-3.0; v1–v4 are public research code with
  mixed licenses (state "Public research code" where no clear license exists).
- v8 has **no objectness** branch; its classification score is the confidence.
  v5 has an objectness branch. v26 removes DFL and uses an end-to-end head.
- Distinguish anchor-based (v2–v5, v7) from anchor-free (v6, v8+). v6 uses
  anchors only as a training aid.
- v9: PGI + GELAN. v10: consistent dual assignments + NMS-free inference.
  v11: C3k2 + C2PSA. v12: area attention + R-ELAN. v13: HyperACE + FullPAD.
  v26: NMS-free, DFL-free, ProgLoss/STAL, MuSGD. Distinguish the official
  end-to-end export from this site's raw-head YOLO26 preset.
- Numbers in the runtime zoo come from `app/lib/model-catalog.ts`; learning
  tables may use the published values and should say so.
- Keep UI copy direct and learner-facing. Do not repeat privacy, license or
  backend claims in every room; keep detailed policy in About and active
  backend status in the playground.

## Curriculum

Lessons are grouped into three tracks: `foundations`, `lineage`, `practice`,
and organized into five courses in `content/courses.json`. Each lesson has a
full Chinese counterpart in `content/curriculum.zh.json` with the same block
order and types; prose is expanded to textbook depth, not summarized. Courses,
modules and final assessments live in one bilingual file. `families.zh.json`
and `glossary.zh.json` mirror the English reference data, and every visible UI
string goes through `pick(language, en, zh)` in `app/lib/i18n.tsx`. Aim for 30–40 lessons, 7–16 minutes
each (the current set runs 8–14), with a mix of blocks:

- `prose` — Markdown-lite (`**bold**`, `code`, paragraphs, `-` lists, `##`
  headings). No raw HTML.
- `callout` with tone note/warn/tip.
- `diagram` referencing a family id (renderer builds the block diagram).
- `timeline`, `compare`, `shapes`, `nms`, `assignment`, `quiz`, `formula`
  (KaTeX), `code`, `exercise` (prompt, success criterion, optional route link).

Every interactive block must work with no network. Every quiz answer index must
be valid. Lessons should link concepts to the runnable presets (v5u/v8/v11/v26).

Two coverage rules apply to every lesson:

- **No training ships in this build.** A lesson that touches training or
  annotation must state in its first block that this build does not ship them,
  and describe removed rooms in past tense or as design only.
- **Code-behaviour claims are citable.** A Chinese-only paragraph that states
  how the code behaves must cite the file, the same way the English text
  implies it; EN and ZH must carry the same paragraphs after correction.

Each course's `hours` is typically about 1.5–2.5× its summed lesson minutes.

## Glossary

The glossary is a 131-entry bilingual reference for the vocabulary used by the
lessons and the UI. `content/glossary.json` holds the English entries and
`content/glossary.zh.json` the Chinese mirror; the two files share the same
length, order, ids, categories, related arrays and alias counts. The first 25
entries keep their original order. New entries follow the stable category order
below, then sort by English display term within each category:

`foundations`, `architecture`, `detection`, `training`, `evaluation`, `data`,
`runtime`, `tasks`.

Each entry carries:

- `id` — a stable lowercase anchor such as `normalised-coordinates`. `related`
  stores ids, never display terms, so a localized title can change without
  breaking links.
- `category` — one of the eight categories above.
- `term` — the localized display term. The Chinese `term` keeps the English
  term in full-width parentheses when the title is translated, for example
  `边界框（Bounding box）`; proper names such as `LiteRT / WebGPU` stay as they
  are.
- `expansion` — optional full form of an acronym, localized in each file.
- `aliases` — 3–5 searchable alternative spellings and abbreviations per
  locale. A locale never repeats a title or alias, and no alias shadows another
  entry's title or alias.
- `body` — 3–4 sentences of reference prose: 240–560 characters in English and
  160–420 characters in Chinese.
- `related` — 2–5 entry ids, unique and never the entry itself.

`filterGlossary` in `app/lib/learn.ts` searches the stable id, title, expansion,
body, aliases, category label, related ids and their localized labels, and can
restrict to one category. Category labels and the stable order come from
`GLOSSARY_CATEGORY_LABELS` and `GLOSSARY_CATEGORY_ORDER`. `glossaryLabelFor`
resolves a related id to the localized display term.

Coverage rule: `content/glossary.test.ts` asserts the 131-entry count, exact
bilingual parity, unique ids and names, a valid category, a substantive body,
resolvable related ids and a `MUST_COVER` id list. Adding or removing an entry
requires updating both locale files, the count and the must-cover list in the
same change; a related id that does not exist fails the test.

Language conventions are documented in [i18n.md](i18n.md).

## Tests

- `content/families.test.ts` validates the family reference data: exactly 14
  families, unique ids, sorted years, required fields, variant references and
  era membership.
- `content/curriculum.test.ts` validates the learning content: unique lesson
  slugs, valid quiz answer indices, existing diagram / compare families, the
  Chinese mirror's structure, and one course reference per lesson.
- `content/glossary.test.ts` and `content/courses.test.ts` validate the
  glossary and course metadata: bilingual entry counts, ids, categories,
  related-id resolution, aliases, body depth, the must-cover vocabulary set,
  final-assessment answer ranges and Chinese twins.

Run `pnpm vitest run content`.
