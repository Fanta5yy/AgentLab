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
