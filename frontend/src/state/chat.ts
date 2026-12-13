import { decodeCommands, decodeResult, type CommandResult } from "@/lib/composer-commands";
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
  async function menu(signal: AbortSignal) {
    return decodeCommands((await api<{ commands: unknown }>(thread + "/commands", undefined, signal)).commands);
  }
  async function command(text: string, turnId?: string, confirmation?: string) {
    return decodeResult(await api<CommandResult>(thread + "/commands", { text, turnId, confirmation }, AbortSignal.timeout(70000)));
  }
  async function download() {
    let page = await api<Page>(thread + "/messages?limit=100");
    const chunks: string[] = [];
    for (;;) {
      chunks.push(page.messages.filter(m => m.kind === "text" || m.kind === "notice")
        .map(m => "## " + (m.role === "user" ? t("chat.me") : "AgentLab") + "\n\n" + m.text + "\n\n").join(""));
      if (!page.nextBefore) break;
      page = await api<Page>(thread + "/messages?limit=100&before=" + page.nextBefore);
    }
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob(chunks.reverse(), { type: "text/markdown;charset=utf-8" }));
    link.download = "AgentLab-" + threadId.slice(0, 8) + ".md";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }
  return { send, dismiss, older, interrupt, inspect, respond, menu, command, download };
}

export type PrivateChat = ReturnType<typeof privateChat>;
