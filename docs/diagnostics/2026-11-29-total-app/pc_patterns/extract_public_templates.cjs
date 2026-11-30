const fs = require("node:fs");
const path = require("node:path");
const { decoder } = require("tetris-fumen");

const source = JSON.parse(
  fs.readFileSync(path.join(__dirname, "public_template_sources.json"), "utf8"),
);

function frame(fumen, index) {
  const { field } = decoder.decode(fumen)[index];
  const rows = Array.from({ length: 23 }, (_, y) =>
    Array.from({ length: 10 }, (_, x) => field.at(x, y)).join(""),
  );
  while (rows.at(-1) === "__________") rows.pop();
  return rows;
}

function without(rows, pieces) {
  return rows.map((row) =>
    [...row].map((piece) => (pieces.includes(piece) ? "_" : piece)).join(""),
  );
}

function mask(row) {
  return [...row].reduce(
    (bits, value, x) => (value === "_" ? bits : bits | (1 << x)),
    0,
  );
}

function masks(rows) {
  const result = rows.map(mask);
  while (result.at(-1) === 0) result.pop();
  return result;
}

function afterClear(rows, count) {
  const result = rows.filter((row) => row.includes("_"));
  if (rows.length - result.length !== count) {
    throw new Error(`Expected ${count} full rows in selected position`);
  }
  return result;
}

function tiles(after, before) {
  const byPiece = new Map();
  for (const [y, row] of after.entries()) {
    for (const [x, piece] of [...row].entries()) {
      if (piece === "_" || (before[y]?.[x] ?? "_") !== "_") continue;
      if (!byPiece.has(piece)) byPiece.set(piece, []);
      byPiece.get(piece).push([x, y]);
    }
  }
  const result = [];
  for (const [piece, cells] of byPiece) {
    if (cells.length !== 4) throw new Error(`Expected four cells for ${piece}`);
    result.push({ piece: piece === "X" ? "I" : piece.toUpperCase(), cells });
  }
  return result;
}

function stage(locks, expectedRows, required_clears, piece, diagram) {
  const result = {
    locks,
    targets: [{ rows: masks(expectedRows), match: "exact" }],
    required_clears: required_clears ?? [],
    tiles: tiles(...diagram),
  };
  if (result.tiles.length !== locks) throw new Error("Unexpected stage tile count");
  if (piece) result.moves = [{ lock: locks, piece }];
  return result;
}

function compare(actual, expected) {
  if (masks(actual).join() !== masks(expected).join()) {
    throw new Error("Source frames disagree after a clear");
  }
}

function checkVolume(stages) {
  let cells = 0;
  for (const { locks, targets, required_clears } of stages) {
    cells += 4 * locks;
    cells -= 10 * required_clears.reduce((total, { lines }) => total + lines, 0);
    const targetCells = targets[0].rows.reduce(
      (total, row) => total + row.toString(2).replaceAll("0", "").length,
      0,
    );
    if (targetCells !== cells) {
      throw new Error(`Stage has ${targetCells} target cells, expected ${cells}`);
    }
  }
}

function extract() {
  const triple = { lines: 3, spin: "full_t" };
  const double = { lines: 2, spin: "full_t" };
  const pc = { lines: 2, perfect: true };
  const tt = Array.from({ length: 8 }, (_, i) => frame(source.tt_pc.animation, i));
  compare(afterClear(tt[2], 3), tt[3]);
  compare(afterClear(tt[5], 3), tt[6]);
  compare(afterClear(tt[7], 2), []);
  const ttStages = [
    stage(7, tt[0], [], null, [tt[0], []]),
    stage(6, tt[1], [], null, [tt[1], tt[0]]),
    stage(1, tt[3], [triple], 6, [tt[2], tt[1]]),
    stage(3, tt[4], [], null, [tt[4], tt[3]]),
    stage(1, tt[6], [triple], 6, [tt[5], tt[4]]),
    stage(2, [], [pc], null, [tt[7], tt[6]]),
  ];
  const setup = source.ilo_extra_i.setup;
  const finish = source.ilo_extra_i.finish;
  const firstTsd = frame(setup, 1);
  const firstResidue = frame(setup, 2);
  compare(afterClear(firstTsd, 2), firstResidue);
  const virtualFinish = frame(finish, 1);
  const beforeSecondTsd = without(virtualFinish, "JT");
  const secondTsd = without(virtualFinish, "J");
  const afterSecondTsd = afterClear(secondTsd, 2);
  compare(afterClear(virtualFinish, 4), []);
  compare(beforeSecondTsd.map((row) => [...row].map(
    (piece) => (piece === "X" ? "X" : "_"),
  ).join("")), firstResidue);
  const beforeFirstTsd = without(firstTsd, "T");
  const withFinalJ = virtualFinish.filter((_, y) => y === 0 || y === 3);
  const iloStages = [
    stage(7, beforeFirstTsd, [], null, [beforeFirstTsd, []]),
    stage(1, firstResidue, [double], 6, [firstTsd, beforeFirstTsd]),
    stage(5, beforeSecondTsd, [], null, [beforeSecondTsd, firstResidue]),
    stage(1, afterSecondTsd, [double], 6, [secondTsd, beforeSecondTsd]),
    stage(1, [], [pc], 2, [withFinalJ, afterSecondTsd]),
  ];
  const stsd = source.this_stsd;
  const stsdSetup = frame(stsd.setup, 0);
  stsdSetup[0] = "I__jjjS__L";
  stsdSetup[1] = "I__jJSSZZL";
  const stsdFirst = [...stsdSetup];
  stsdFirst[0] = "IT_jjjS__L";
  stsdFirst[1] = "ITTjJSSZZL";
  stsdFirst[2] = "ITJJJSZZLL";
  const stsdResidue = frame(stsd.residue, 0);
  compare(afterClear(stsdFirst, 2), stsdResidue);
  const stsdVirtual = frame(stsd.finish, 0);
  const stsdSecond = without(stsdVirtual, "OIS");
  const stsdBeforeSecond = without(stsdSecond, "T");
  const stsdAfterSecond = afterClear(stsdSecond, 2);
  const stsdFinish = stsdVirtual.slice(2);
  compare(afterClear(stsdFinish, 2), []);
  const stsdStages = [
    stage(7, stsdSetup, [], null, [stsdSetup, []]),
    stage(1, stsdResidue, [double], 6, [stsdFirst, stsdSetup]),
    stage(3, stsdBeforeSecond, [], null, [stsdBeforeSecond, stsdResidue]),
    stage(1, stsdAfterSecond, [double], 6, [stsdSecond, stsdBeforeSecond]),
    stage(3, [], [pc], null, [stsdFinish, stsdAfterSecond]),
  ];
  stsdStages[0].moves = [{ lock: 1, piece: "J" }];
  checkVolume(ttStages);
  checkVolume(iloStages);
  checkVolume(stsdStages);
  return {
    tt_pc: {
      source: source.tt_pc,
      start: { rows: [], hold: 0, bank: -1, combo: -1, raw_offset: 0 },
      expected_unused_piece: "J",
      stages: ttStages,
    },
    ilo_extra_i: {
      source: source.ilo_extra_i,
      start: { rows: [], hold: 1, bank: 4, combo: -1, raw_offset: 0 },
      stages: iloStages,
    },
    tt_stsd: {
      source: { opening: source.tt_pc, continuation: stsd },
      start: { rows: [], hold: 0, bank: -1, combo: -1, raw_offset: 0 },
      stages: [...ttStages, ...stsdStages],
    },
  };
}

const outputDir = process.argv[2] ?? __dirname;
for (const [name, template] of Object.entries(extract())) {
  const file = path.join(outputDir, `public_template_${name}.json`);
  fs.writeFileSync(file, JSON.stringify(template, null, 2) + "\n");
}
