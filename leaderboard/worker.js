import {MAX_BODY_BYTES, validLeaderboard} from "./public/schema.js";

const KV_KEY = "leaderboard:latest";
const JSON_HEADERS = {
  "content-type": "application/json; charset=utf-8",
  "cache-control": "no-store",
};

function json(body, status = 200) {
  return new Response(typeof body === "string" ? body : JSON.stringify(body), {
    status,
    headers: JSON_HEADERS,
  });
}

async function readPayload(request) {
  if (Number(request.headers.get("content-length")) > MAX_BODY_BYTES) return null;
  if (!request.body) return "";
  const reader = request.body.getReader();
  const decoder = new TextDecoder("utf-8", {fatal: true});
  let size = 0;
  const text = [];
  while (true) {
    const {done, value} = await reader.read();
    if (done) break;
    size += value.byteLength;
    if (size > MAX_BODY_BYTES) {
      await reader.cancel();
      return null;
    }
    text.push(decoder.decode(value, {stream: true}));
  }
  text.push(decoder.decode());
  return text.join("");
}

export default {
  async fetch(request, env) {
    const {pathname} = new URL(request.url);

    if (pathname === "/api/leaderboard") {
      if (request.method !== "GET") return json({error: "method not allowed"}, 405);
      const body = await env.LEADERBOARD.get(KV_KEY);
      return json(body === null ? {status: "waiting"} : body);
    }

    if (pathname === "/api/publish") {
      if (request.method !== "POST") return json({error: "method not allowed"}, 405);
      const expected = env.PUBLISH_TOKEN ? `Bearer ${env.PUBLISH_TOKEN}` : null;
      if (!expected || request.headers.get("authorization") !== expected) {
        return json({error: "unauthorized"}, 401);
      }
      let body;
      try {
        const text = await readPayload(request);
        if (text === null) return json({error: "payload too large"}, 413);
        body = JSON.parse(text);
      } catch {
        return json({error: "invalid JSON"}, 400);
      }
      if (!validLeaderboard(body)) return json({error: "invalid leaderboard"}, 400);
      await env.LEADERBOARD.put(KV_KEY, JSON.stringify(body));
      return json({ok: true});
    }

    return env.ASSETS.fetch(request);
  },
};
