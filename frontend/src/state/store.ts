/* Adapted from OpenMausBot src/state/store.tsx. AgentLab uses a smaller read-only snapshot. */
export interface Message {
  id: string;
  role: "user" | "bot";
  kind: "text" | "activity" | "approval";
  at: number;
  text: string;
  from?: { botId: string; name: string; color: string };
  itemId?: string;
  turnId?: string;
  sendId?: string;
  replyToId?: string;
  parentId?: string | null;
  channelMode?: "chat" | "goal";
}

export interface Conversation {
  id: string;
  name: string;
  threadId: string;
  messages: Message[];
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
export type Snapshot = Pick<AppState, "bots" | "groups"> & { serverId: string };
export type Action =
  | { type: "hydrate"; snapshot: Snapshot }
  | { type: "connection"; status: Exclude<Connection, "preview"> }
  | { type: "select"; id: string }
  | { type: "previewMessage"; threadId: string; message: Message };

export function reducer(state: AppState, action: Action): AppState {
  switch (action.type) {
    case "connection":
      return { ...state, connection: action.status };
    case "hydrate": {
      const { bots, groups } = action.snapshot;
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
  }
}
