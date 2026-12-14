import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { createInterface } from "node:readline";
import { pathToFileURL } from "node:url";

const [lab, wasm, selectionsText, millisecondsText] = process.argv.slice(2);
const selections = Number(selectionsText);
const milliseconds = Number(millisecondsText);
const bagMode = process.env.QTRIS_SOLD_BAG ?? "public";
const source = (name) => pathToFileURL(resolve(lab, "src-js", name)).href;
const { createCc2WasmSession } = await import(source("cc2-wasm-engine.mjs"));
const { CHAMPION_PROFILE_ARGS } = await import(source("champion-identity.mjs"));
const {
  assertF14Response,
  createF14DecideRequest,
  createF14LeafConversionGatedProfile,
  f14DecisionFromCanonical,
  F14_COMPAT_RULESET_ID,
} = await import(source("s2-f14-compat-browser.mjs"));

const overrides = JSON.parse(process.env.QTRIS_SOLD_WEIGHTS ?? "{}");
const base = createF14LeafConversionGatedProfile({
  ...CHAMPION_PROFILE_ARGS,
  selections,
  weightOverrides: { ...CHAMPION_PROFILE_ARGS.weightOverrides, ...overrides },
});
const profile = milliseconds
  ? { ...base, budget: { ...base.budget, mode: "time", maxMillis: milliseconds } }
  : base;
const binary = process.env.QTRIS_SOLD_NATIVE;
const session = binary
  ? await (await import("./sold_native_session.mjs")).createNativeSession(binary, profile)
  : await createCc2WasmSession({
    wasmBytes: await readFile(wasm),
    selectionLimit: selections,
    searchSeed: CHAMPION_PROFILE_ARGS.seed ?? "5994928009864282113",
  });

function requestFor({ board, active, hold, preview, bank, combo, remaining, lock }, id) {
  if (board.length !== 40 || preview.length !== 5) {
    throw new Error("Expected 40 board rows and exactly five previews");
  }
  const cells = board.map((row) =>
    Array.from({ length: 10 }, (_, x) => row & (1 << x) ? "J" : "_").join(""),
  ).join("");
  const state = {
    rulesetId: F14_COMPAT_RULESET_ID,
    board: { width: 10, height: 40, visibleHeight: 20, bufferHeight: 20, cells },
    pieces: { current: active, hold, known: preview },
    chain: { b2b: bank + 1, combo: combo + 1 },
    time: { logicalFrame: 0, frameSemantics: "engine-frame", piecesPlaced: lock, fidelity: "exact" },
  };
  const request = createF14DecideRequest(f14DecisionFromCanonical(state), profile, {
    generation: id,
    requestId: `qtris-${id}`,
  });
  if (bagMode === "public") request.start.randomizer.bag_state = remaining;
  return request;
}

const lines = createInterface({ input: process.stdin, crlfDelay: Infinity });
let id = 0;
try {
  console.log(JSON.stringify({ ready: true, profile }));
  for await (const line of lines) {
    try {
      const request = requestFor(JSON.parse(line), ++id);
      const start = performance.now();
      const response = assertF14Response(
        request,
        await session.decideF14({ request, profile }),
      );
      const ms = performance.now() - start;
      const moves = [];
      if (response.status === "move") {
        const { returnedIdentities, selectedCc2Rank } = response.ranking;
        const order = [selectedCc2Rank, ...returnedIdentities.keys()]
          .filter((rank, index) => index === 0 || rank !== selectedCc2Rank);
        for (const rank of order) {
          const move = JSON.parse(returnedIdentities[rank]);
          if (rank === selectedCc2Rank) move.hold = response.selectedPlacement.usedHold;
          moves.push([rank, move]);
        }
      }
      console.log(JSON.stringify({
        status: response.status, reason: response.reason, ms, moves,
        search: response.search, selectedPlacement: response.selectedPlacement,
      }));
    } catch (error) {
      console.log(JSON.stringify({ error: String(error) }));
    }
  }
} finally {
  await session.close();
}
