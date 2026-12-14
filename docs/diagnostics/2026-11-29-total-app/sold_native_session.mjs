import { spawn } from "node:child_process";
import { once } from "node:events";
import { createInterface } from "node:readline";

export async function createNativeSession(binary, profile) {
  const nativeArgs = ["--f14-compat-profile", JSON.stringify(profile)];
  const recipes = process.env.QTRIS_SOLD_PC_RECIPES;
  if (recipes) nativeArgs.push("--pc-leaf-recipes", recipes);
  const child = spawn(binary, nativeArgs, {
    stdio: ["pipe", "pipe", "inherit"],
  });
  const closed = once(child, "close").then(([code]) => code);
  const input = createInterface({ input: child.stdout, crlfDelay: Infinity });
  const replies = input[Symbol.asyncIterator]();
  async function receive() {
    const line = await replies.next();
    if (line.done) throw new Error("Native F14 engine exited before its response");
    return JSON.parse(line.value);
  }
  function send(message) {
    child.stdin.write(JSON.stringify(message) + "\n");
  }
  async function close() {
    if (!child.stdin.destroyed) child.stdin.end('{"type":"quit"}\n');
    const status = await closed;
    if (status !== 0) throw new Error(`Native F14 engine exited with code ${status}`);
  }
  try {
    const hello = await receive();
    if (hello.type !== "info") throw new Error("Missing native F14 info handshake");
    send({ type: "rules" });
    if ((await receive()).type !== "ready") throw new Error("Native F14 did not accept rules");
    return {
      decideF14: async ({ request }) => { send(request); return await receive(); },
      close,
    };
  } catch (error) {
    child.kill();
    await closed;
    throw error;
  }
}
