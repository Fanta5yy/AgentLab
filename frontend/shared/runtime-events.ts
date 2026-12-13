/** UI-only input for the inherited streaming renderer. These are not Server API promises. */
export type RuntimeEvent = {
  threadId: string;
  eventId: string;
  turnId?: string;
  itemId?: string;
  botId?: string;
} & (
  | { type: "item.discarded" }
  | { type: "turn.started" | "turn.completed" | "session.exited" | "cap.exhausted" }
  | { type: "runtime.error"; terminal: boolean }
  | { type: "item.completed"; itemType: "tool"; ok: boolean }
  | { type: "item.started"; itemType: "tool" }
  | { type: "content.delta"; streamKind: "assistant_text" | "reasoning_text"; delta: string }
  | { type: "item.completed"; itemType: "assistant_text"; text: string }
);
