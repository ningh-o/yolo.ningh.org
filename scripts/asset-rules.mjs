/**
 * Pure rules shared by the asset scripts and their tests.
 *
 * `sync-assets.mjs` uses them to decide what a profile selects, what is in
 * scope and which staged files a lock no longer pins; `prepare-litert.mjs`
 * uses the lock-name parser and the LiteRT predicate to reject a stale part
 * set. Nothing here reads or writes a file, so the rules are unit-testable.
 */

/** Basename of a lock path (`public/litert/yolo11n.tflite` → `yolo11n.tflite`). */
export function basenameOf(filePath) {
  return filePath.slice(filePath.lastIndexOf('/') + 1);
}

/** One published LiteRT artifact: a graph (`x.tflite`) or one of its parts. */
export function isLitertFile(name) {
  return /\.tflite$|\.tflite\.part-\d+$/.test(name);
}

/** Model id and optional part index for a staged/published LiteRT file name. */
export function litertFileOf(name) {
  const match = /^(.+?)\.tflite(?:\.part-(\d+))?$/.exec(name);
  if (!match) return null;
  return { id: match[1], part: match[2] === undefined ? null : Number(match[2]) };
}

/** `id → Set<basename>` for every LiteRT entry the lock publishes. */
export function lockedLitertParts(lockData) {
  const byId = new Map();
  for (const entry of lockData?.files ?? []) {
    if (typeof entry?.path !== 'string' || !entry.path.startsWith('public/litert/')) continue;
    const name = basenameOf(entry.path);
    const parsed = litertFileOf(name);
    if (!parsed) continue;
    const names = byId.get(parsed.id) ?? new Set();
    names.add(name);
    byId.set(parsed.id, names);
  }
  return byId;
}

/** Staged LiteRT names the lock does not pin. Non-graph files are left alone. */
export function litertNamesToPrune(stagedNames, lockData) {
  const locked = new Set();
  for (const names of lockedLitertParts(lockData).values()) {
    for (const name of names) locked.add(name);
  }
  return [...stagedNames].filter((name) => isLitertFile(name) && !locked.has(name));
}

/** Parse `YOLO_MODELS=id,id`; an absent or blank value means no override. */
export function parseModelOverride(raw) {
  return (raw ?? '')
    .split(',')
    .map((id) => id.trim())
    .filter(Boolean);
}

/**
 * Ids for a named profile in `assets/models.json`. Throws on an unknown or
 * empty profile; `present` is computed from the checkpoint directory instead.
 */
export function profileModelIds(inventory, profile) {
  const models = inventory?.profiles?.[profile];
  if (!Array.isArray(models) || models.length === 0) {
    const known = Object.keys(inventory?.profiles ?? {}).join(', ');
    throw new Error(`unknown profile "${profile}"; known profiles: ${known}`);
  }
  return new Set(models);
}

/** Ids whose official `.pt` checkpoint is already on disk (the `present` set). */
export function presentModelIds(checkpointNames) {
  return new Set(checkpointNames.filter((name) => name.endsWith('.pt')).map((name) => name.slice(0, -'.pt'.length)));
}

/** Is a lock path in scope for a selected id set? Non-model files are. */
export function entryInScope(filePath, selected) {
  if (!selected) return true;
  const name = basenameOf(filePath);
  const match = /^(.+?)\.tflite(?:\.part-\d+)?$/.exec(name) ?? /^(.+)\.pt$/.exec(name);
  return match ? selected.has(match[1]) : true;
}
