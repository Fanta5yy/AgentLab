import type { Action, Conversation, Snapshot } from "./store";

const record = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);

function conversations(value: unknown): Conversation[] {
  if (!Array.isArray(value)) throw new TypeError("Invalid list");
  return value.map((row: unknown) => {
    if (!record(row)) throw new TypeError("Invalid conversation");
    const { id, name, threadId } = row;
    if (typeof id !== "string" || !id || typeof name !== "string" || typeof threadId !== "string" || !threadId)
      throw new TypeError("Invalid conversation");
    return { id, name, threadId, messages: [] };
  });
}

export function decodeSnapshot(value: unknown): Snapshot {
  if (!record(value) || typeof value.serverId !== "string" || !value.serverId)
    throw new TypeError("Invalid snapshot");
  return {
    serverId: value.serverId,
    bots: conversations(value.bots).map(bot => ({ ...bot, color: "blue" })),
    groups: conversations(value.groups).map(group => ({ ...group, memberIds: [] })),
  };
}

/** 只有握手和快照属于同一服务实例时才显示已连接。重连不复用上一实例的请求。 */
export function connect(dispatch: (action: Action) => void) {
  let stop: () => void;
  let retry: ReturnType<typeof setTimeout> | undefined;
  function start() {
    const feed = new EventSource("/api/events");
    let current: AbortController | undefined;
    let closed = false;
    const timeout = setTimeout(offline, 10000);
    stop = () => {
      closed = true;
      clearTimeout(timeout);
      current?.abort();
      feed.close();
    };
    function offline() {
      if (closed) return;
      stop();
      // 代理返回非 200 时，浏览器可能永久关闭 EventSource。统一从握手重新开始。
      retry = setTimeout(start, 3000);
      dispatch({ type: "connection", status: "offline" });
    }
    async function refresh(serverId: string) {
      current?.abort();
      current = new AbortController();
      const { signal } = current;
      try {
        const response = await fetch("/api/bots", { signal, cache: "no-store" });
        if (!response.ok) throw new Error(String(response.status));
        const snapshot = decodeSnapshot(await response.json());
        if (snapshot.serverId !== serverId) throw new Error("Snapshot belongs to another server");
        if (signal.aborted) return;
        clearTimeout(timeout);
        dispatch({ type: "hydrate", snapshot });
      } catch {
        if (!signal.aborted) offline();
      }
    }
    feed.onmessage = ({ data }) => {
      if (closed) return;
      try {
        const frame: unknown = JSON.parse(data);
        if (record(frame) && frame.kind === "hello" && typeof frame.serverId === "string" && frame.serverId)
          void refresh(frame.serverId);
        else offline();
      } catch { offline(); }
    };
    feed.onerror = offline;
  }
  start();
  return () => { clearTimeout(retry); stop(); };
}
