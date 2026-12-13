/* Adapted from OpenMausBot RoomTextMessage and ChatView. AgentLab shares one bubble renderer. */
import { lazy, memo, Suspense } from "react";
import { ChevronRight, FileText, Reply, ShieldQuestion } from "lucide-react";
import { cn } from "@/lib/cn";
import { t } from "@/lib/i18n";
import { useCopyFeedback } from "@/lib/copy-text";
import type { Message } from "@/state/store";
import { isLiveReply, useLiveRow } from "@/state/live-reply";
import { SIMPLE_BOT_BUBBLE, SIMPLE_BUBBLE_MAX, SIMPLE_BUBBLE_TEXT, SIMPLE_USER_BUBBLE } from "./chat-bubble";
import { CopyFeedbackIcon } from "./CopyFeedbackIcon";
import { ApprovalCard, stateLabel } from "./ApprovalCard";
import type { PrivateChat } from "@/state/chat";
import { ELEVATED_CARD } from "./elevated";
// 空工作区不需要加载 Markdown、数学公式或高亮依赖。
const ChatMarkdown = lazy(async () => ({ default: (await import("./ChatMarkdown")).ChatMarkdown }));

function MessageActions({ message, reply }: { message: Message; reply?: (message: Message) => void }) {
  const { state, copy } = useCopyFeedback(message.text);
  return <div className="message-actions flex items-center gap-0.5 text-ink-secondary">
    {reply && <button className="icon-button" title={t("chat.reply")} aria-label={t("chat.reply")} onClick={() => reply(message)}>
      <Reply size={15} />
    </button>}
    <button className="icon-button" title={t("chat.copy")} aria-label={t("chat.copy")} onClick={copy}>
      <CopyFeedbackIcon state={state} size={15} />
    </button>
  </div>;
}

function Activity({ message }: { message: Message }) {
  if (message.status) return <div data-mid={message.id}
    className="flex w-fit max-w-full items-center gap-2 rounded-xl border border-edge px-3 py-2 text-xs text-ink-secondary">
    <FileText size={14} />{t("chat.toolUse")}<span className="truncate font-mono">{message.text}</span>
    <span className="shrink-0">{stateLabel(message.status)}</span>
  </div>;
  return <details className="group/tool w-fit max-w-full rounded-xl border border-edge text-ink-secondary">
    <summary className="flex cursor-pointer list-none items-center gap-2 px-3 py-2 text-xs">
      <FileText size={14} />{t("chat.tool")}<span className="min-w-0 truncate font-mono">{message.text.split("/").at(-1)}</span>
      <ChevronRight size={13} className="ms-auto shrink-0 group-open/tool:rotate-90" />
    </summary>
    <div className="break-all border-t border-hairline/40 p-3 font-mono text-xs">{message.text}</div>
  </details>;
}

export const RoomTextMessage = memo(function RoomTextMessage({ threadId, row, room, replyTo, reply, live: chat }: {
  live?: PrivateChat; threadId: string; row: Message; room: boolean; replyTo?: Message; reply?: (message: Message) => void;
}) {
  const m = useLiveRow(threadId, row);
  const user = m.role === "user";
  const speaker = room && !user && m.from?.name;
  const live = isLiveReply(m);
  if (m.kind === "notice") return (
    <div data-mid={m.id} role="status" className={cn("flex w-fit max-w-full flex-wrap items-center gap-2 text-[13px]",
      m.status === "failed" ? "text-danger" : "text-ink-secondary")}>{m.text}</div>
  );
  if (m.kind === "approval" && m.requestId) return <ApprovalCard message={m} live={chat} />;
  if (m.kind === "activity") return <Activity message={m} />;
  if (m.kind === "approval") return (
    <div className={cn("w-fit max-w-full space-y-3 rounded-[18px] p-4 text-sm", ELEVATED_CARD)}>
      <div className="flex items-center gap-2 font-medium"><ShieldQuestion size={17} />{t("chat.approval")}</div>
      <pre className="overflow-auto rounded-lg bg-inset p-2.5 text-xs">{m.text}</pre>
      <span className="block text-xs text-ink-secondary">{t("chat.previewOnly")}</span>
    </div>
  );
  return (
    <div data-mid={m.id} data-look={user ? "message-user" : "message-bot"}
      className={cn("group flex w-full flex-col", user ? "items-end" : "items-start")}>
      {speaker && <div className="mb-1 flex items-center gap-1.5 px-1 text-[13px] font-semibold text-ink-secondary">
        <span className="size-2 rounded-full" style={{ background: "var(--identity-" + m.from?.color + ", var(--color-accent))" }} />
        {speaker}
      </div>}
      <div className={cn("relative flex w-full items-end gap-1.5", user ? "flex-row-reverse" : "justify-start")}>
        <div data-chat-bubble="simple" data-look={user ? "user-bubble" : "bot-bubble"}
          className={cn("w-fit min-w-0", SIMPLE_BUBBLE_MAX, SIMPLE_BUBBLE_TEXT, user
            ? cn(SIMPLE_USER_BUBBLE, "text-[color:var(--color-bubble-user-ink)]") : SIMPLE_BOT_BUBBLE)}>
          {(replyTo || m.replyExcerpt) && <blockquote className="my-1 max-w-full truncate border-s-2 ps-2 text-xs opacity-80">{replyTo?.text ?? m.replyExcerpt}</blockquote>}
          {user ? <p dir="auto" className="chat-text whitespace-pre-wrap [overflow-wrap:anywhere]">{m.text}</p> :
            <Suspense fallback={<p className="whitespace-pre-wrap break-words">{m.text}</p>}>
              <ChatMarkdown text={m.text} streaming={live} />
            </Suspense>}
        </div>
        {!live && m.status && ["paused", "needs_input", "blocked"].includes(m.status) &&
        <p className="mt-1 px-1 text-xs text-ink-secondary">{stateLabel(m.status)}</p>}
      {!live && <MessageActions message={m} reply={reply} />}
      </div>
    </div>
  );
});
