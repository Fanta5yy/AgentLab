import { afterEach, expect, it, vi } from "vitest";
import { privateChat } from "./chat";
import { optimisticUserMessage, sendReconciled } from "./optimistic-send";
import { createWorkspace } from "./workspace";

const threadId = "thread";
const draft = optimisticUserMessage("hello", "one");
const receipt = { ...draft, id: "server", seq: 1 };
function setup() {
  const store = createWorkspace();
  store.dispatch({ type: "hydrate", snapshot: {serverId:"one", groups:[], bots:[
    {id:"bot", name:"Agent", color:"blue", threadId, messages:[], nextBefore:3},
  ]} });
  const chat = privateChat(store, "bot", threadId);
  return { store, chat, rows: () => store.getState().bots[0].messages };
}

afterEach(() => { vi.unstubAllGlobals(); });

it("reconciles a late REST response after the SSE echo and bot reply", async () => {
  const { store, chat, rows } = setup();
  const fetch = vi.fn().mockResolvedValue(Response.json({message:receipt}));
  vi.stubGlobal("fetch", fetch);
  const result = chat.send(draft);
  expect(rows()[0].id).toBe("optimistic-one");
  store.dispatch({type:"message", threadId, message:receipt});
  store.dispatch({type:"message", threadId, message:{...receipt, id:"reply", role:"bot", sendId:undefined, seq:2}});
  await result;
  expect(rows().map(m => m.id)).toEqual(["server", "reply"]);
  expect(fetch).toHaveBeenCalledOnce();
});

it("keeps the failed draft, retries the same id and cannot dismiss a saved send", async () => {
  const { chat, rows } = setup();
  const fetch = vi.fn().mockResolvedValueOnce(Response.json({error:{code:"thread_busy", message:"busy"}}, {status:409}))
    .mockResolvedValueOnce(Response.json({message:receipt}));
  vi.stubGlobal("fetch", fetch);
  await chat.send(draft);
  expect(rows()[0].failure).toBe("busy");
  await chat.send(rows()[0]);
  expect(fetch.mock.calls[0][1].body).toBe(fetch.mock.calls[1][1].body);
  chat.dismiss(receipt);
  expect(rows()).toEqual([receipt]);
});

it("does not retry a lost HTTP response after an SSE receipt", async () => {
  let arrived = false;
  const post = vi.fn().mockRejectedValue(new TypeError());
  const result = await sendReconciled(post, () => arrived, async () => { arrived = true; });
  expect(result).toEqual({ arrived:true });
  expect(post).toHaveBeenCalledOnce();
});

it("ignores stale history and never overwrites a newer card with an earlier page", () => {
  const { store, rows } = setup();
  const card = { ...receipt, kind:"approval" as const, status:"approved" };
  store.dispatch({type:"message", threadId, message:card});
  const page = {messages:[{...card,status:"pending"}], nextBefore:null};
  store.dispatch({type:"history", threadId, before:3, page});
  store.dispatch({type:"history", threadId, before:3, page:{messages:[draft]}});
  expect(rows()).toEqual([card]);
});
