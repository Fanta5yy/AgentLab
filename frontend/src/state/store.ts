/* Adapted from OpenMausBot src/state/store.tsx. Private threads only. */
import { optimisticMessageId, sendArrived } from "./optimistic-send";

export interface Message {
  id: string;
  role: "user" | "bot";
  kind: "text" | "activity" | "approval" | "notice";
  at: number;
  text: string;
  from?: { botId: string; name: string; color: string };
  itemId?: string;
  turnId?: string;
  sendId?: string;
  replyToId?: string;
  replyExcerpt?: string;
  parentId?: string | null;
  channelMode?: "chat" | "goal";
  seq?: number;
  status?: string;
  requestId?: string;
  failure?: string;
}

export interface ActiveTurn {
  turnId: string;
  status: "starting" | "running" | "waiting_decision" | "cancelling";
  itemId?: string;
  partialText?: string;
  pendingDecision?: Message;
}

export interface Page {
  messages: Message[];
  hasMore?: boolean;
  nextBefore?: number | null;
}

export interface Conversation extends Page {
  id: string;
  name: string;
  threadId: string;
  activeTurn?: ActiveTurn | null;
}

export interface Bot extends Conversation {
  color: string;
  description?: string;
}

export interface Group extends Conversation {
  memberIds: string[];
}

export type Connection = "connecting" | "ready" | "offline" | "preview";
export interface AppState {
  bots: Bot[];
  groups: Group[];
  selectedId: string | null;
  connection: Connection;
}

export const initialState: AppState = { bots: [], groups: [], selectedId: null, connection: "connecting" };
export type Snapshot = Pick<AppState, "bots" | "groups"> & { serverId: string; cursor?: string };
export type Action =
  | { type: "hydrate"; snapshot: Snapshot }
  | { type: "connection"; status: Exclude<Connection, "preview"> }
  | { type: "select"; id: string }
  | { type: "previewMessage"; threadId: string; message: Message }
  | { type: "turn"; threadId: string; activeTurn: ActiveTurn | null }
  | { type: "message"; threadId: string; message: Message; patch?: boolean }
  | { type: "dismiss"; threadId: string; id: string }
  | { type: "history"; threadId: string; page: Page; before: number };

export const optimistic = (m: Message) => !!m.sendId && m.id === optimisticMessageId(m.sendId);

function merge(messages: Message[], next: Message, patch = false) {
  if (next.sendId && optimistic(next) && sendArrived(messages, next.sendId)) return messages;
  const at = messages.findIndex(m => m.id === next.id || (next.sendId && m.sendId === next.sendId));
  if (at < 0 && patch) return messages;
  const rows = at < 0 ? [...messages, next] : messages.map((m, i) => i === at ? next : m);
  // The REST receipt can arrive after later SSE messages.
  if (next.seq && (at >= 0 || (messages.at(-1)?.seq ?? Infinity) > next.seq))
    rows.sort((a, b) => (a.seq ?? Infinity) - (b.seq ?? Infinity));
  return rows;
}

export function reducer(state: AppState, action: Action): AppState {
  switch (action.type) {
    case "connection":
      return { ...state, connection: action.status };
    case "hydrate": {
      const { groups } = action.snapshot;
      const bots = action.snapshot.bots.map(bot => {
        const existing = state.bots.find(row => row.threadId === bot.threadId);
        const local = existing?.messages.filter(m => optimistic(m) && !sendArrived(bot.messages, m.sendId!)) ?? [];
        return { ...bot, messages: [...bot.messages, ...local] };
      });
      const rows = [...bots, ...groups];
      const selectedId = rows.find(row => row.id === state.selectedId)?.id ?? rows[0]?.id ?? null;
      return { bots, groups, selectedId, connection: "ready" };
    }
    case "select":
      return { ...state, selectedId: action.id };
    case "previewMessage": {
      if (state.connection !== "preview") return state;
      const append = <T extends Conversation>(row: T): T => {
        if (action.threadId !== row.threadId || row.messages.some(m => m.id === action.message.id)) return row;
        return { ...row, messages: [...row.messages, action.message] };
      };
      return { ...state, bots: state.bots.map(append), groups: state.groups.map(append) };
    }
    default:
      return { ...state, bots: state.bots.map(bot => {
        if (bot.threadId !== action.threadId) return bot;
        switch (action.type) {
          case "turn": return { ...bot, activeTurn: action.activeTurn };
          case "message": return { ...bot, messages: merge(bot.messages, action.message, action.patch) };
          case "dismiss": return { ...bot, messages: bot.messages.filter(m => m.id !== action.id || !optimistic(m)) };
          case "history": {
            if (bot.nextBefore !== action.before) return bot;
            const ids = new Set(bot.messages.map(m => m.id));
            return { ...bot, ...action.page, messages: [...action.page.messages.filter(m => !ids.has(m.id)), ...bot.messages] };
          }
        }
      }) };
  }
}
