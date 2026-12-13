import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { connect, decodeSnapshot } from "./api";
import { initialState, reducer, type Action, type Message } from "./store";

const empty = { serverId: "one", bots: [], groups: [] };
const hello = (serverId: string) => ({ data: JSON.stringify({ kind: "hello", serverId }) });

class Feed {
  static instances: Feed[] = [];
  onmessage!: (event: { data: string }) => void;
  onerror!: () => void;
  close = vi.fn();
  constructor(public url: string) { Feed.instances.push(this); }
}

const dispatch = vi.fn<(action: Action) => void>();
const request = vi.fn<typeof fetch>();
let stop: () => void;

beforeEach(() => {
  vi.useFakeTimers();
  Feed.instances = [];
  vi.stubGlobal("EventSource", Feed);
  vi.stubGlobal("fetch", request);
  stop = connect(dispatch);
});

afterEach(() => {
  stop();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.resetAllMocks();
});

it("requires a valid handshake before reading the workspace", async () => {
  expect(Feed.instances[0].url).toBe("/api/events");
  expect(request).not.toHaveBeenCalled();
  request.mockResolvedValueOnce(Response.json(empty));
  Feed.instances[0].onmessage(hello("one"));
  await vi.advanceTimersByTimeAsync(0);
  expect(request).toHaveBeenCalledWith("/api/bots", expect.objectContaining({ cache: "no-store" }));
  expect(dispatch).toHaveBeenCalledExactlyOnceWith({ type: "hydrate", snapshot: empty });
});

it("rejects a snapshot from a different server and reconnects from scratch", async () => {
  request.mockResolvedValueOnce(Response.json(empty));
  Feed.instances[0].onmessage(hello("old"));
  await vi.advanceTimersByTimeAsync(0);
  expect(dispatch).toHaveBeenCalledExactlyOnceWith({ type: "connection", status: "offline" });
  expect(Feed.instances[0].close).toHaveBeenCalledOnce();
  await vi.advanceTimersByTimeAsync(3000);
  request.mockResolvedValueOnce(Response.json(empty));
  Feed.instances[1].onmessage(hello("one"));
  await vi.advanceTimersByTimeAsync(0);
  expect(dispatch).toHaveBeenLastCalledWith({ type: "hydrate", snapshot: empty });
});

it("never applies a stale response after a reconnect even if fetch ignores abort", async () => {
  let finish!: (response: Response) => void;
  request.mockReturnValueOnce(new Promise(resolve => { finish = resolve; }));
  Feed.instances[0].onmessage(hello("old"));
  Feed.instances[0].onerror();
  expect(request.mock.calls[0][1]?.signal?.aborted).toBe(true);
  await vi.advanceTimersByTimeAsync(3000);
  request.mockResolvedValueOnce(Response.json(empty));
  Feed.instances[1].onmessage(hello("one"));
  await vi.advanceTimersByTimeAsync(0);
  finish(Response.json({ ...empty, serverId: "old" }));
  await vi.advanceTimersByTimeAsync(0);
  expect(dispatch).toHaveBeenCalledTimes(2);
  expect(dispatch).toHaveBeenLastCalledWith({ type: "hydrate", snapshot: empty });
});

it("cleans up a failed connection and pending retry on disposal", async () => {
  Feed.instances[0].onmessage({ data: "{" });
  stop();
  await vi.advanceTimersByTimeAsync(15000);
  expect(dispatch).toHaveBeenCalledExactlyOnceWith({ type: "connection", status: "offline" });
  expect(Feed.instances).toHaveLength(1);
  expect(request).not.toHaveBeenCalled();
});

it("reports a missing handshake", async () => {
  await vi.advanceTimersByTimeAsync(10000);
  expect(dispatch).toHaveBeenCalledExactlyOnceWith({ type: "connection", status: "offline" });
});

it("fails closed on invalid conversation records", () => {
  expect(() => decodeSnapshot({ ...empty, bots: [{ id: "A", name: "missing thread" }] })).toThrow();
  expect(() => decodeSnapshot({ ...empty, groups: null })).toThrow();
});

it("accepts preview messages only in the separate preview store", () => {
  const snapshot = decodeSnapshot({ ...empty, groups: [{ id: "r", name: "Room", threadId: "t" }] });
  const ready = reducer(initialState, { type: "hydrate", snapshot });
  const message: Message = { id: "m", kind: "text", role: "user", text: "hello", at: 0 };
  const action = { type: "previewMessage", threadId: "t", message } as const;
  expect(reducer(ready, action)).toBe(ready);
  const preview = reducer({ ...ready, connection: "preview" }, action);
  expect(reducer(preview, action).groups[0].messages).toEqual([message]);
  expect(ready.groups[0].messages).toEqual([]);
});

it("exchanges the local handshake before opening a private feed", async () => {
  request.mockResolvedValueOnce(Response.json({ status: "ok", serverId: "one" }));
  Feed.instances[0].onmessage({ data: JSON.stringify({ kind: "session.required" }) });
  await vi.advanceTimersByTimeAsync(0);
  expect(request).toHaveBeenCalledWith("/api/session", expect.objectContaining({
    method: "POST", headers: { "X-AgentLab": "1", "Content-Type": "application/json" },
  }));
  expect(Feed.instances[0].close).toHaveBeenCalledOnce();
  expect(Feed.instances[1].url).toBe("/api/events");
});

it("buffers during the snapshot and resumes from applied frames, never from hello", async () => {
  const emit = (i: number, data: object) => Feed.instances[i].onmessage({data: JSON.stringify(data)});
  const turn = (seq: number) => ({ kind: "turn", cursor: "one:" + seq, threadId: "t",
    activeTurn: { turnId: "local", status: "running" } });
  request.mockResolvedValueOnce(Response.json({...empty, cursor:"one:2"}));
  emit(0, {kind:"hello", serverId:"one", resumed:false, cursor:"one:1"});
  emit(0, turn(2));
  emit(0, turn(3));
  await vi.advanceTimersByTimeAsync(0);
  expect(dispatch).toHaveBeenCalledTimes(2);
  expect(dispatch.mock.calls.at(-1)?.[0].type).toBe("turn");
  Feed.instances[0].onerror();
  await vi.advanceTimersByTimeAsync(3000);
  expect(Feed.instances[1].url).toBe("/api/events?since=one%3A3");
  emit(1, {kind:"hello", serverId:"one", resumed:true, cursor:"one:5"});
  emit(1, turn(4));
  Feed.instances[1].onerror();
  await vi.advanceTimersByTimeAsync(3000);
  expect(Feed.instances[2].url).toBe("/api/events?since=one%3A4");
  expect(request).toHaveBeenCalledTimes(1);
  emit(2, {kind:"hello", serverId:"one", resumed:true, cursor:"one:6"});
  emit(2, turn(6));
  await vi.advanceTimersByTimeAsync(3000);
  expect(Feed.instances[3].url).toBe("/api/events");
});

it("hydrates partial text, drops speculative output and settles the saved reply once", async () => {
  const { createWorkspace } = await import("./workspace");
  const { liveReplies, resetLiveReplies } = await import("./live-reply");
  const store = createWorkspace();
  stop();
  stop = connect(store.dispatch, store);
  const feed = Feed.instances.at(-1)!;
  const emit = (data: object) => feed.onmessage({data: JSON.stringify(data)});
  const bot = { id: "a", name: "Agent", threadId: "t", messages: [],
    activeTurn: { turnId: "run", status: "running", partialText: "中文", itemId: "temp" } };
  request.mockResolvedValueOnce(Response.json({ ...empty, cursor: "one:1", bots: [bot] }));
  feed.onmessage(hello("one"));
  await vi.advanceTimersByTimeAsync(0);
  expect(liveReplies("t")[0].text).toBe("中文");
  function runtime(seq: number, value: object) {
    emit({ kind:"runtime", cursor:"one:" + seq,
      event: { threadId:"t", turnId:"run", eventId:"one:" + seq, ...value } });
  }
  runtime(2, { type: "item.discarded", itemId: "temp" });
  runtime(3, { type: "content.delta", itemId: "answer", streamKind: "assistant_text", delta: "原文" });
  runtime(4, { type: "item.completed", itemId: "answer", itemType: "assistant_text", text: "最终" });
  const message = { id:"saved", turnId:"run", itemId:"answer", at:1, role:"bot", kind:"text", text:"最终" };
  emit({kind:"message", threadId:"t", cursor:"one:5", message});
  runtime(6, { type: "turn.completed" });
  store.flushFrames();
  expect(liveReplies("t")).toHaveLength(1);
  expect(liveReplies("t")[0]).toMatchObject({text:"最终", savedAs:"saved"});
  expect(store.getState().bots[0].messages).toEqual([message]);
  resetLiveReplies();
});
