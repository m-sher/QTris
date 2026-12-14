export const MAX_BODY_BYTES = 8 * 1024 * 1024;
const MAX_ENTRIES = 32_768;
const magnitude = n => Number.isFinite(n) && Math.abs(n) <= 1e6;
const sigma = n => magnitude(n) && n >= 0;
const count = n => Number.isSafeInteger(n) && n >= 0;
const date = s => typeof s === "string" &&
  /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)$/.test(s) &&
  Number.isFinite(Date.parse(s));
const triple = a => Array.isArray(a) && a.length === 3 && a.every(count);
const sum = a => a.reduce((total, n) => total + n, 0);

export function validLeaderboard(data, allowLegacy = false) {
  const legacy = allowLegacy && data?.version === undefined;
  if (
    !data || (!legacy && data.version !== 2) ||
    !date(data.updated_at) || !(data.gen === null || count(data.gen)) ||
    !Array.isArray(data.entries) || data.entries.length < 2 ||
    data.entries.length > MAX_ENTRIES ||
    (!legacy && (!date(data.fit_at) || data.fit_status !== "trainer_converged"))
  ) return false;

  let learner = null;
  let anchor = null;
  let best = null;
  const ids = new Set();
  const opposingPool = [0, 0, 0];
  for (const row of data.entries) {
    if (
      !row || typeof row.id !== "string" || !row.id || row.id.length > 128 ||
      ids.has(row.id) || !magnitude(row.rating) ||
      !(sigma(row.sigma) || (legacy && row.sigma == null)) ||
      !count(row.games) || typeof row.present !== "boolean" ||
      typeof row.is_learner !== "boolean" || typeof row.is_reference !== "boolean" ||
      ((row.is_learner || row.is_reference) && !row.present) ||
      (row.is_reference && (row.is_learner || row.sigma > 0))
    ) return false;
    ids.add(row.id);
    if (row.is_learner) {
      if (learner) return false;
      learner = row;
    }
    if (row.is_reference) {
      if (anchor) return false;
      anchor = row;
    }
    if (row.present && !row.is_learner && !row.is_reference) {
      best = best === null ? row.rating : Math.max(best, row.rating);
    }
    if (!legacy) {
      const {pool, eval: greedy} = row.outcomes || {};
      if (
        !triple(pool) || !triple(greedy) ||
        sum(pool) + sum(greedy) !== row.games ||
        (sum(greedy) && !row.is_learner && !row.is_reference)
      ) return false;
      if (!row.is_learner) {
        for (let i = 0; i < 3; i++) opposingPool[i] += pool[2 - i];
      }
    }
  }
  if (!learner || !anchor) return false;
  if (!legacy && (
    data.best_pool !== best ||
    !learner.outcomes.pool.every((n, i) => n === opposingPool[i]) ||
    !learner.outcomes.eval.every((n, i) => n === anchor.outcomes.eval[2 - i])
  )) return false;
  const trajectory = legacy && data.trajectory === undefined ? [] : data.trajectory;
  if (!Array.isArray(trajectory) || trajectory.length > 200) return false;
  if (!legacy && Boolean(trajectory.length) !== Boolean(learner.games)) return false;
  let previous = -1;
  for (const point of trajectory) {
    if (!Array.isArray(point) || point.length !== 3) return false;
    const [gen, rating, uncertainty] = point;
    if (
      !count(gen) || gen <= previous || (data.gen !== null && gen > data.gen) ||
      (!legacy && data.gen === null) || !magnitude(rating) || !sigma(uncertainty)
    ) return false;
    previous = gen;
  }
  return true;
}
