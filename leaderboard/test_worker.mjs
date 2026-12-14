import assert from "node:assert/strict";
import test from "node:test";
import worker from "./worker.js";
import {MAX_BODY_BYTES, validLeaderboard} from "./public/schema.js";

function fixture() {
  const common = {present: true, games: 5};
  return {
    version: 2,
    gen: 8,
    updated_at: "2025-01-01T01:00:00Z",
    fit_at: "2025-01-01T00:00:00Z",
    fit_status: "trainer_converged",
    best_pool: null,
    trajectory: [[1, 1501, 20], [8, 1520, 10]],
    entries: [
      {...common, id: "learner", rating: 1520, sigma: 10, is_learner: true, is_reference: false,
        outcomes: {pool: [1, 1, 0], eval: [2, 1, 0]}},
      {...common, id: "gen_0", rating: 1500, sigma: 0, is_learner: false, is_reference: true,
        outcomes: {pool: [0, 1, 1], eval: [0, 1, 2]}},
    ],
  };
}

function testWorker(initial = null) {
  let saved = initial;
  const env = {
    PUBLISH_TOKEN: "test",
    LEADERBOARD: {
      get: async () => saved,
      put: async (_key, value) => { saved = value; },
    },
  };
  const fetch = (path, options) => worker.fetch(new Request(`https://example.test${path}`, options), env);
  const read = async () => (await fetch("/api/leaderboard")).json();
  const publish = (body, authorization = "Bearer test", headers = {}) => fetch("/api/publish", {
    method: "POST", headers: {authorization, ...headers}, body,
  });
  return {read, publish, fetch};
}

test("serves waiting and legacy KV, then accepts a valid authenticated v2 upload", async () => {
  assert.deepEqual(await testWorker().read(), {status: "waiting"});
  const payload = fixture();
  const {version, fit_at, fit_status, ...legacy} = structuredClone(payload);
  for (const row of legacy.entries) delete row.outcomes;
  assert.equal(validLeaderboard(legacy, true), true);
  const {read, publish, fetch} = testWorker(JSON.stringify(legacy));
  assert.deepEqual(await read(), legacy);
  assert.equal((await fetch("/api/leaderboard", {method: "POST"})).status, 405);
  assert.equal((await fetch("/api/publish")).status, 405);
  assert.equal((await publish(JSON.stringify(payload), "Bearer wrong")).status, 401);
  assert.equal((await publish(JSON.stringify(legacy))).status, 400);
  assert.deepEqual(await read(), legacy);
  assert.equal((await publish(JSON.stringify(payload))).status, 200);
  assert.deepEqual(await read(), payload);
});

test("rejects invalid JSON, schema, and oversized bodies without replacing KV", async () => {
  const payload = fixture();
  const {publish, read} = testWorker(JSON.stringify(payload));
  assert.equal((await publish("not JSON")).status, 400);
  for (const mutate of [
    p => { p.fit_status = "failed"; },
    p => { p.trajectory[0][0] = 9; },
    p => { p.entries[0].sigma = -1; },
    p => { p.entries[0].outcomes.eval[0] = 3; },
    p => { p.entries[1].id = p.entries[0].id; },
  ]) {
    const bad = fixture();
    mutate(bad);
    assert.equal((await publish(JSON.stringify(bad))).status, 400);
  }
  assert.equal((await publish("{}", "Bearer test", {"content-length": MAX_BODY_BYTES + 1})).status, 413);
  assert.equal((await publish("x".repeat(MAX_BODY_BYTES + 1))).status, 413);
  assert.deepEqual(await read(), payload);
});
