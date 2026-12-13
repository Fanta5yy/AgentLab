import { api } from "./http";
import { sendArrived, sendReconciled } from "./optimistic-send";
import type { Message, Page } from "./store";
import type { Workspace } from "./workspace";
import { t } from "@/lib/i18n";

export interface Review {
  turnId: string;
  requestId: string;
  kind: string;
  tool: string;
  target: string;
  preview: string;
  reviewable: boolean;
  questions: { text: string; options: string[]; multiple: boolean }[];
}

export const errorText = (error: unknown) => error instanceof Error ? error.message : t("connection.offline");

export function privateChat(store: Workspace, botId: string, threadId: string) {
  const thread = "/threads/" + encodeURIComponent(threadId);
  const bot = "/bots/" + encodeURIComponent(botId);
  const current = () => store.getState().bots.find(b => b.threadId === threadId);
  function dismiss(message: Message) {
    store.dispatch({ type: "dismiss", threadId, id: message.id });
  }
  async function send(message: Message) {
    const { text, sendId, replyToId } = message;
    if (!sendId || !current()) return;
    const arrived = () => !current() || sendArrived(current()?.messages, sendId);
    store.dispatch({ type: "message", threadId, message: { ...message, failure: undefined } });
    try {
      const receipt = await sendReconciled(
        () => api<{ message: Message }>(bot + "/messages", { threadId, text, sendId, replyToId }),
        arrived,
      );
      if ("body" in receipt && !arrived())
        store.dispatch({ type: "message", threadId, message: receipt.body.message });
    } catch (error) {
      if (!arrived()) store.dispatch({ type: "message", threadId, message: { ...message, failure: errorText(error) } });
    }
  }
  async function older(before: number, remember: () => void) {
    const page = await api<Page>(thread + "/messages?before=" + before);
    if (current()?.nextBefore !== before) return;
    remember();
    store.dispatch({ type: "history", threadId, page, before });
  }
  const interrupt = (turnId: string) => api(bot + "/interrupt", { threadId, turnId });
  const inspect = (requestId: string, signal: AbortSignal) =>
    api<Review>(thread + "/requests/" + encodeURIComponent(requestId), undefined, signal);
  const respond = ({ turnId, requestId }: Review, action: "approve" | "deny" | "answer", answers?: (string | string[])[]) =>
    api(thread + "/respond", { turnId, requestId, action, answers });
  return { send, dismiss, older, interrupt, inspect, respond };
}

export type PrivateChat = ReturnType<typeof privateChat>;
