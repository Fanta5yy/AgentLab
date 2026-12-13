/* SSE-first snapshot and reconnect, adapted from OpenMausBot live-events and first-snapshot. */
import type { RuntimeEvent } from "../../shared/runtime-events";
import { api } from "./http";
import { noteLiveReplyMessage, resetLiveReplies } from "./live-reply";
import type { Action, ActiveTurn, Conversation, Message, Snapshot } from "./store";
import type { Workspace } from "./workspace";

const record = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);
const string = (value: unknown): value is string => typeof value === "string" && !!value;

function decodeMessage(value: unknown): Message {
  if (!record(value) || !string(value.id) || typeof value.text !== "string" || typeof value.at !== "number"
    || !["bot", "user"].includes(String(value.role)) || !["text", "activity", "approval", "notice"].includes(String(value.kind)))
    throw new TypeError("Invalid message");
  return value as unknown as Message;
}

function decodeTurn(value: unknown): ActiveTurn | null {
  if (value == null) return null;
  if (!record(value) || !string(value.turnId) || !["starting", "running", "waiting_decision", "cancelling"].includes(String(value.status)))
    throw new TypeError("Invalid turn");
  if (value.pendingDecision) decodeMessage(value.pendingDecision);
  return value as unknown as ActiveTurn;
}

function conversations(value: unknown): Conversation[] {
  if (!Array.isArray(value)) throw new TypeError("Invalid list");
  return value.map((row: unknown) => {
    if (!record(row)) throw new TypeError("Invalid conversation");
    const { id, name, threadId, messages = [], nextBefore } = row;
    if (!string(id) || typeof name !== "string" || !string(threadId) || !Array.isArray(messages))
      throw new TypeError("Invalid conversation");
    return { id, name, threadId, messages: messages.map(decodeMessage), activeTurn: decodeTurn(row.activeTurn),
      hasMore: row.hasMore === true, nextBefore: typeof nextBefore === "number" ? nextBefore : null,
      description: typeof row.description === "string" ? row.description : undefined };
  });
}

export function decodeSnapshot(value: unknown): Snapshot {
  if (!record(value) || !string(value.serverId)) throw new TypeError("Invalid snapshot");
  return {
    serverId: value.serverId,
    ...(string(value.cursor) ? { cursor: value.cursor } : {}),
    bots: conversations(value.bots).map(bot => ({ ...bot, color: "blue" })),
    groups: conversations(value.groups).map(group => ({ ...group, memberIds: [] })),
  };
}

function sequence(cursor: unknown, serverId: string) {
  if (!string(cursor) || !cursor.startsWith(serverId + ":")) throw new TypeError("Wrong server");
  const part = cursor.slice(serverId.length + 1);
  if (!/^\d+$/.test(part) || !Number.isSafeInteger(+part)) throw new TypeError("Invalid cursor");
  return +part;
}

function hydrateReplies(store: Workspace, snapshot: Snapshot) {
  store.flushFrames();
  resetLiveReplies();
  for (const bot of snapshot.bots) {
    const turn = bot.activeTurn;
    if (!turn?.partialText || !turn.itemId) continue;
    store.enqueueFrame({ type: "content.delta", threadId: bot.threadId, botId: bot.id, turnId: turn.turnId,
      itemId: turn.itemId, streamKind: "assistant_text", delta: turn.partialText, eventId: "snapshot:" + snapshot.cursor });
  }
}

export function connect(dispatch: (action: Action) => void, store?: Workspace) {
  let stop: () => void;
  let retry: ReturnType<typeof setTimeout> | undefined;
  let cursor = "";
  function start(authorized = false) {
    const feed = new EventSource("/api/events" + (cursor ? "?since=" + encodeURIComponent(cursor) : ""));
    const current = new AbortController();
    const { signal } = current;
    let serverId = "";
    let exchanging = false;
    let buffered: Record<string, unknown>[] | null = [];
    const timeout = setTimeout(offline, 10000);
    stop = () => {
      clearTimeout(timeout);
      current.abort();
      if (!exchanging) feed.close();
    };
    function offline() {
      if (signal.aborted) return;
      stop();
      retry = setTimeout(start, 3000);
      dispatch({ type: "connection", status: "offline" });
    }
    function apply(frame: Record<string, unknown>) {
      const seq = sequence(frame.cursor, serverId);
      const last = sequence(cursor, serverId);
      if (seq <= last) return;
      if (seq !== last + 1) throw new Error("Event gap");
      if (frame.kind === "thread.changed") {
        // Reopen without a replay cursor so every tab gets the selected thread and its matching snapshot.
        stop();
        cursor = "";
        start();
        return;
      }
      if (frame.kind === "runtime" && record(frame.event) && string(frame.event.threadId)) {
        store?.enqueueFrame(frame.event as RuntimeEvent);
      } else if (frame.kind === "turn" && string(frame.threadId)) {
        dispatch({ type: "turn", threadId: frame.threadId, activeTurn: decodeTurn(frame.activeTurn) });
      } else if ((frame.kind === "message" || frame.kind === "message.patch") && string(frame.threadId)) {
        const message = decodeMessage(frame.message);
        store?.flushFrames();
        noteLiveReplyMessage(frame.threadId, message);
        dispatch({ type: "message", threadId: frame.threadId, message, patch: frame.kind === "message.patch" });
      } else throw new TypeError("Invalid event");
      cursor = frame.cursor as string;
    }
    async function refresh() {
      try {
        const snapshot = decodeSnapshot(await api("/bots", undefined, signal));
        if (snapshot.serverId !== serverId) throw new Error("Snapshot belongs to another server");
        if (signal.aborted) return;
        if (snapshot.cursor) sequence(snapshot.cursor, serverId);
        cursor = snapshot.cursor ?? "";
        if (store) hydrateReplies(store, snapshot);
        dispatch({ type: "hydrate", snapshot });
        buffered?.forEach(frame => { if (!signal.aborted) apply(frame); });
        buffered = null;
        clearTimeout(timeout);
      } catch {
        if (!signal.aborted) { cursor = ""; offline(); }
      }
    }
    feed.onmessage = ({ data }) => {
      if (signal.aborted) return;
      try {
        const frame: unknown = JSON.parse(data);
        if (!record(frame)) throw new TypeError();
        if (frame.kind === "session.required" && !authorized && !serverId) {
          exchanging = true;
          feed.close();
          void api("/session", {}, signal).then(() => {
            if (!signal.aborted) { stop(); start(true); }
          }, offline);
        } else if (frame.kind === "hello" && string(frame.serverId) && !serverId) {
          serverId = frame.serverId;
          if (frame.resumed === true && cursor && sequence(cursor, serverId) <= sequence(frame.cursor, serverId)) {
            // hello 表示服务端最新进度，不代表客户端已应用其中的帧。
            buffered = null;
            clearTimeout(timeout);
            dispatch({ type: "connection", status: "ready" });
          } else void refresh();
        } else if (!serverId || (buffered && buffered.length >= 500)) throw new TypeError();
        else if (buffered) buffered.push(frame);
        else apply(frame);
      } catch { cursor = ""; offline(); }
    };
    feed.onerror = offline;
  }
  start();
  return () => { clearTimeout(retry); stop(); };
}
