import {validLeaderboard} from "./schema.js";

const POLL_MS = 30_000;
const STALE_MS = 2 * 60 * 60 * 1000;
const PAGE_SIZE = 10;
const ids = new Intl.Collator(undefined, {numeric: true, sensitivity: "base"});
const integer = new Intl.NumberFormat(undefined, {maximumFractionDigits: 0});
const decimal = new Intl.NumberFormat(undefined, {maximumFractionDigits: 1});
const $ = id => document.getElementById(id);

let snapshot;
let selectedId;
let rankSort = {key: "rating", direction: -1};
let page = 0;
let chartIndex = 0;
let connection;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function age(id, label, timestamp) {
  const node = $(id);
  if (!timestamp) {
    node.textContent = `${label} age unavailable`;
    node.removeAttribute("title");
    node.classList.remove("stale");
    return false;
  }
  const ms = Math.max(0, Date.now() - Date.parse(timestamp));
  const old = ms >= STALE_MS;
  const minutes = Math.floor(ms / 60_000);
  const elapsed = minutes < 1 ? "just now" : minutes < 60 ? `${minutes}m ago` :
    `${Math.floor(minutes / 60)}h ago`;
  node.textContent = `${label} ${elapsed}${old ? " · stale" : ""}`;
  node.title = new Date(timestamp).toLocaleString();
  node.classList.toggle("stale", old);
  return old;
}

function showStatus() {
  const fitStale = age("fit-age", "Fit", snapshot?.fit_at);
  const publishStale = age("publish-age", "Published", snapshot?.updated_at);
  let message = "";
  if (connection === "error") {
    message = snapshot ? "Refresh failed. Showing the last loaded ratings." :
      "Ratings are temporarily unavailable. Retrying shortly.";
  } else if (connection === "waiting") {
    message = snapshot ? "The latest ratings are unavailable. Showing the last loaded ratings." :
      "Waiting for the first ratings publication.";
  } else if (publishStale) {
    message = "The latest publication is over two hours old.";
  } else if (fitStale) {
    message = "The published fit is over two hours old.";
  }
  const status = $("status");
  if (status.textContent !== message) status.textContent = message;
  status.hidden = !message;
}

function byRating(a, b) {
  return b.rating - a.rating || ids.compare(a.id, b.id);
}

function fitSummary() {
  const entries = snapshot.entries;
  const learner = entries.find(row => row.is_learner);
  const anchor = entries.find(row => row.is_reference);
  const best = entries.filter(row => row.present && !row.is_reference && !row.is_learner)
    .sort(byRating)[0];
  $("learner-rating").textContent = integer.format(learner.rating);
  const delta = Math.round(learner.rating - anchor.rating);
  $("learner-meta").textContent = learner.games ?
    `${delta > 0 ? "+" : ""}${integer.format(delta)} Elo vs anchor` : "Prior estimate";
  $("anchor-rating").textContent = integer.format(anchor.rating);
  $("anchor-meta").textContent = anchor.id;
  $("best-rating").textContent = best ? integer.format(best.rating) : "–";
  $("best-meta").textContent = best ? best.id : "No active snapshots";
  const gen = snapshot.gen === null ? "" : `Fit generation ${integer.format(snapshot.gen)}. `;
  $("fit-report").textContent = snapshot.fit_status === "trainer_converged" ?
    `${gen}Trainer reported convergence.` : `${gen}Trainer fit status unavailable.`;
}

function playerType(row) {
  if (row.is_learner) return "Learner";
  if (row.is_reference) return "Fixed anchor";
  return row.present ? "Active snapshot" : "Archived snapshot";
}

function uncertainty(row) {
  return row.sigma == null || row.is_reference ? "" : `±${decimal.format(row.sigma)}`;
}

function setSelected(id) {
  selectedId = id;
  for (const button of $("rankings").querySelectorAll("button[data-player]")) {
    const selected = button.dataset.player === selectedId;
    button.setAttribute("aria-pressed", String(selected));
    button.closest("tr").classList.toggle("selected", selected);
  }
  const row = snapshot.entries.find(entry => entry.id === id);
  $("player-name").textContent = row.id;
  $("player-rating").replaceChildren(document.createTextNode(integer.format(row.rating)));
  if (uncertainty(row)) {
    $("player-rating").append(element("small", uncertainty(row), "uncertainty"));
  }
  const games = `${integer.format(row.games)} fitted ${row.games === 1 ? "game" : "games"}`;
  const prior = row.games === 0 && !row.is_reference ? " · Prior estimate" : "";
  $("player-meta").textContent = `${playerType(row)} · ${games}${prior}`;

  const outcomes = $("outcomes");
  if (!row.outcomes) {
    outcomes.replaceChildren(element("p", "Outcome breakdown unavailable for this publication.", "muted outcome-list"));
    return;
  }
  const anchor = snapshot.entries.find(entry => entry.is_reference).id;
  const list = element("dl", undefined, "outcome-list");
  for (const [key, title, description] of [
    ["pool", "Pool · logged at completion", "The opponent can switch during a game."],
    ["eval", "Fixed greedy evaluation", `Learner vs ${anchor} throughout the game.`],
  ]) {
    const counts = row.outcomes[key];
    const total = counts.reduce((sum, n) => sum + n, 0);
    const group = element("div", undefined, "outcome");
    const numbers = total ? counts.map((n, i) => `${integer.format(n)} ${"WDL"[i]}`).join(" · ") : "No games";
    const value = element("dd", numbers);
    if (total) {
      const sample = `${integer.format(total)} ${total === 1 ? "game" : "games"}`;
      value.setAttribute("aria-label", `${sample}, ${counts[0]} wins, ${counts[1]} draws, ${counts[2]} losses`);
      value.append(element("small", sample, "sample-size"));
    }
    group.append(element("dt", title), value, element("dd", undefined, "outcome-note"));
    group.lastElementChild.append(element("small", description));
    list.append(group);
  }
  outcomes.replaceChildren(list);
}

function renderRankings() {
  const query = $("search").value.trim().toLocaleLowerCase();
  const scope = $("scope").value;
  const rows = snapshot.entries.filter(row => scope === "all" || row.present === (scope === "active"))
    .sort(byRating).map((row, index) => ({row, rank: index + 1}))
    .filter(({row}) => row.id.toLocaleLowerCase().includes(query));
  const {key, direction} = rankSort;
  rows.sort((a, b) => direction * (key === "id" ? ids.compare(a.row.id, b.row.id) :
    a.row[key] - b.row[key]) || a.rank - b.rank);

  for (const button of document.querySelectorAll("[data-sort]")) {
    const active = button.dataset.sort === key;
    const th = button.closest("th");
    if (active) th.setAttribute("aria-sort", direction === 1 ? "ascending" : "descending");
    else th.removeAttribute("aria-sort");
    button.querySelector("span").textContent = active ? (direction === 1 ? " ↑" : " ↓") : "";
  }

  const maxPage = Math.max(0, Math.ceil(rows.length / PAGE_SIZE) - 1);
  page = Math.min(page, maxPage);
  const start = page * PAGE_SIZE;
  const end = Math.min(start + PAGE_SIZE, rows.length);
  const body = $("rankings");
  const focused = body.contains(document.activeElement) ? document.activeElement.dataset.player : null;
  let nextFocus;
  const fragment = document.createDocumentFragment();
  for (const {row, rank} of rows.slice(start, end)) {
    const tr = element("tr");
    const selected = row.id === selectedId;
    tr.classList.toggle("selected", selected);
    const name = element("td");
    const player = element("button", row.id, "player");
    player.type = "button";
    player.dataset.player = row.id;
    player.setAttribute("aria-pressed", String(selected));
    player.append(element("small", playerType(row)));
    player.addEventListener("click", () => setSelected(row.id));
    name.append(player);
    if (row.id === focused) nextFocus = player;
    const rating = element("td", integer.format(row.rating));
    if (uncertainty(row)) rating.append(element("small", uncertainty(row), "uncertainty"));
    tr.append(element("td", integer.format(rank), "rank"), name, rating, element("td", integer.format(row.games)));
    fragment.append(tr);
  }
  if (!rows.length) {
    const tr = element("tr");
    const empty = element("td", "No matching players.", "empty-row");
    empty.colSpan = 4;
    tr.append(empty);
    fragment.append(tr);
  }
  body.replaceChildren(fragment);
  if (nextFocus) nextFocus.focus({preventScroll: true});
  const summary = !rows.length ? "0 players" : maxPage ?
    `${integer.format(start + 1)}–${integer.format(end)} of ${integer.format(rows.length)} players` :
    `${integer.format(rows.length)} ${rows.length === 1 ? "player" : "players"}`;
  if ($("results").textContent !== summary) $("results").textContent = summary;
  $("prev").parentElement.hidden = maxPage === 0;
  $("prev").disabled = page === 0;
  $("next").disabled = page >= maxPage;
}

function drawChart() {
  const points = snapshot?.trajectory;
  if (!points?.length || $("chart-body").hidden) return;
  const current = points[chartIndex];
  const range = $("generation");
  const label = `Generation ${integer.format(current[0])} · ${decimal.format(current[1])} ±${decimal.format(current[2])} Elo`;
  $("point").textContent = label;
  range.setAttribute("aria-valuetext", label);

  const canvas = $("trajectory");
  const {width, height} = canvas.getBoundingClientRect();
  if (!width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  ctx.font = "11px system-ui";
  const anchor = snapshot.entries.find(row => row.is_reference).rating;
  const lowest = Math.min(anchor, ...points.map(([, rating, s]) => rating - s));
  const highest = Math.max(anchor, ...points.map(([, rating, s]) => rating + s));
  const pad = Math.max(4, (highest - lowest) * .08);
  const lo = lowest - pad;
  const hi = highest + pad;
  const ticks = [lo, lo + (hi - lo) / 3, hi - (hi - lo) / 3, hi];
  const left = 10 + Math.max(...ticks.map(v => ctx.measureText(integer.format(v)).width));
  const right = width - 7;
  const top = 13;
  const bottom = height - 24;
  const first = points[0][0];
  const last = points.at(-1)[0];
  const x = gen => first === last ? (left + right) / 2 :
    left + (gen - first) / (last - first) * (right - left);
  const y = rating => bottom - (rating - lo) / (hi - lo) * (bottom - top);

  function line(x1, y1, x2, y2, color) {
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  }

  ctx.fillStyle = "#aab6c8";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const tick of ticks) {
    line(left, y(tick), right, y(tick), "#303a48");
    ctx.fillText(integer.format(tick), left - 7, y(tick));
  }
  ctx.textAlign = first === last ? "center" : "left";
  ctx.fillText(integer.format(first), x(first), bottom + 16);
  if (first !== last) {
    ctx.textAlign = "right";
    ctx.fillText(integer.format(last), x(last), bottom + 16);
  }

  if (points.length > 1) {
    ctx.beginPath();
    ctx.moveTo(x(first), y(points[0][1] + points[0][2]));
    for (const [gen, rating, s] of points.slice(1)) ctx.lineTo(x(gen), y(rating + s));
    for (const [gen, rating, s] of [...points].reverse()) ctx.lineTo(x(gen), y(rating - s));
    ctx.closePath();
    ctx.fillStyle = "#88ead52e";
    ctx.fill();
  } else {
    line(x(first), y(current[1] - current[2]), x(first), y(current[1] + current[2]), "#88ead5");
  }

  ctx.setLineDash([4, 4]);
  line(left, y(anchor), right, y(anchor), "#aab6c8");
  ctx.setLineDash([]);
  ctx.beginPath();
  ctx.moveTo(x(first), y(points[0][1]));
  for (const [gen, rating] of points.slice(1)) ctx.lineTo(x(gen), y(rating));
  ctx.strokeStyle = "#88ead5";
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.lineWidth = 1;
  line(x(current[0]), top, x(current[0]), bottom, "#88ead56b");
  ctx.beginPath();
  ctx.arc(x(current[0]), y(current[1]), 4, 0, 2 * Math.PI);
  ctx.fillStyle = "#88ead5";
  ctx.fill();
}

function update(data) {
  const previous = snapshot?.trajectory ?? [];
  const followedLatest = chartIndex === Math.max(0, previous.length - 1);
  const selectedGen = previous[chartIndex]?.[0];
  snapshot = data;
  if (!data.entries.some(row => row.id === selectedId)) {
    selectedId = data.entries.find(row => row.is_learner).id;
  }
  fitSummary();
  setSelected(selectedId);
  renderRankings();
  $("dashboard").hidden = false;

  const points = data.trajectory ?? [];
  const n = points.length;
  $("chart-body").hidden = !n;
  $("chart-count").textContent = n ? `${n} fitted ${n === 1 ? "point" : "points"}` : "";
  $("chart-empty").hidden = Boolean(n);
  $("chart-empty").textContent = data.version === 2 && !n ?
    "The learner has no fitted game generations yet." : "Trajectory unavailable.";
  const range = $("generation");
  range.max = String(Math.max(0, n - 1));
  range.disabled = n < 2;
  const previousIndex = points.findIndex(([gen]) => gen === selectedGen);
  chartIndex = followedLatest ? Math.max(0, n - 1) : Math.max(0, previousIndex);
  range.value = String(chartIndex);
  drawChart();
}

async function tick() {
  try {
    const response = await fetch("/api/leaderboard", {cache: "no-store", signal: AbortSignal.timeout(12_000)});
    if (!response.ok) throw new Error("request failed");
    const data = await response.json();
    if (data.status === "waiting") {
      connection = "waiting";
    } else {
      if (!validLeaderboard(data, true)) throw new Error("invalid payload");
      connection = "loaded";
      if (!snapshot || Date.parse(data.updated_at) >= Date.parse(snapshot.updated_at)) {
        if (JSON.stringify(data) !== JSON.stringify(snapshot)) update(data);
      }
    }
  } catch {
    connection = "error";
  } finally {
    showStatus();
    setTimeout(tick, POLL_MS);
  }
}

for (const button of document.querySelectorAll("[data-sort]")) {
  button.addEventListener("click", () => {
    const key = button.dataset.sort;
    const direction = key === rankSort.key ? -rankSort.direction : key === "id" ? 1 : -1;
    rankSort = {key, direction};
    page = 0;
    renderRankings();
  });
}
for (const [id, event] of [["search", "input"], ["scope", "change"]]) {
  $(id).addEventListener(event, () => {
    page = 0;
    renderRankings();
  });
}
for (const [id, delta] of [["prev", -1], ["next", 1]]) {
  $(id).addEventListener("click", () => {
    page += delta;
    renderRankings();
    if ($(id).disabled) $(delta === -1 ? "next" : "prev").focus();
  });
}
$("generation").addEventListener("input", event => {
  chartIndex = Number(event.target.value);
  drawChart();
});
new ResizeObserver(drawChart).observe($("trajectory"));
tick();
