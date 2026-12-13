/* Adapted from OpenMausBot ChatView and GroupView. No remote engine, computer or call controls. */
import { useMemo, useState } from "react";
import { ArrowDown, Hash, History, Info, PanelLeft, SquarePen, X } from "lucide-react";
import { t } from "@/lib/i18n";
import { useTranscriptViewport } from "@/hooks/use-transcript-viewport";
import { roomLiveSpeaker, useLiveTranscriptLayout } from "@/state/live-reply";
import { optimisticUserMessage } from "@/state/optimistic-send";
import type { Bot, Group, Message } from "@/state/store";
import { optimistic } from "@/state/store";
import { errorText, type PrivateChat } from "@/state/chat";
import { ComposerFailedSends } from "./ComposerFailedSends";
import { useCommands, type Preferences } from "./CommandPanel";
import { Composer } from "./Composer";
import { RoomTextMessage } from "./RoomTextMessage";
import { BotIcon } from "./Sidebar";

export interface ViewProps {
  openSidebar: () => void;
  send?: (message: Message) => void;
  preview: boolean;
  live?: PrivateChat;
  prefs?: Preferences;
}

export function ChatView({ chat, members, openSidebar, send, preview, live, prefs }: ViewProps & {
  chat: Bot | Group; members?: Bot[];
}) {
  const { threadId, activeTurn, nextBefore } = chat;
  const controls = useCommands(live, activeTurn?.turnId, prefs);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const messages = useMemo(() => {
    const visible = chat.messages.filter(m => !m.failure);
    const pending = activeTurn?.pendingDecision;
    return pending && !visible.some(m => m.id === pending.id) ? [...visible, pending] : visible;
  }, [chat.messages, activeTurn]);
  const failed = chat.messages.filter(m => m.failure);
  const sending = !preview && messages.some(optimistic);
  const busy = !!activeTurn || sending;
  const stopping = activeTurn?.status === "cancelling";
  const [quote, setQuote] = useState<Message | null>(null);
  const [details, setDetails] = useState(false);
  const { scroller, transcript, onScroll, jump, latest, remember } = useTranscriptViewport();
  const speaker = useMemo(() => members && roomLiveSpeaker(members), [members]);
  const rows = useLiveTranscriptLayout(threadId, messages, messages, speaker);
  const byId = useMemo(() => new Map(messages.map(message => [message.id, message])), [messages]);
  const bot = "color" in chat ? chat : undefined;
  function submit(text: string) {
    setError("");
    send?.(optimisticUserMessage(text, crypto.randomUUID(), quote?.id));
    setQuote(null);
    latest();
  }
  return (
    <main className="relative flex h-full min-w-0 flex-1 flex-col bg-app">
      <header className="flex h-[62px] shrink-0 items-center gap-2.5 border-b border-edge px-4 md:px-6">
        <button onClick={openSidebar} aria-label={t("nav.open")} className="icon-button md:hidden"><PanelLeft size={18} /></button>
        {!bot ? <Hash size={20} className="text-ink-secondary" /> : <BotIcon bot={bot} size={32} />}
        <h1 className="truncate text-[15px] font-semibold">{chat.name}</h1>
        <p className="truncate text-[13px] text-ink-secondary">{members ? t("nav.members", { count: members.length }) : bot?.description}</p>
        <div className="ms-auto flex shrink-0">
        {live && <>
          <button className="icon-button" disabled={busy || controls.running} onClick={() => void controls.run("/clear")}
            title={t("composer.command.new")} aria-label={t("composer.command.new")}><SquarePen size={17} /></button>
          <button className="icon-button" disabled={busy || controls.running} onClick={() => void controls.run("/resume")}
            title={t("composer.command.history")} aria-label={t("composer.command.history")}><History size={17} /></button>
        </>}
        <button className="icon-button" aria-label={t("nav.info")} title={t("nav.info")} aria-expanded={details}
          onClick={() => setDetails(!details)}><Info size={18} /></button>
        </div>
      </header>
      {details && <section className="popover-surface absolute end-4 top-14 z-10 min-w-60 rounded-2xl border border-edge p-3 shadow-lg"
        onKeyDown={event => { if (event.key === "Escape") setDetails(false); }}>
        <div className="flex items-center justify-between gap-4 text-sm font-medium">
          {members ? t("chat.agents") : t("chat.profile")}
          <button onClick={() => setDetails(false)} className="icon-button" aria-label={t("nav.closeInfo")}><X size={16} /></button>
        </div>
        {(members ?? (bot ? [bot] : [])).map(member => <div key={member.id} className="flex items-center gap-2 py-2 text-[13px]">
          <BotIcon bot={member} />{member.name}<span className="ms-auto text-ink-secondary">{member.description}</span>
        </div>)}
      </section>}
      <div ref={scroller} onScroll={onScroll} className="min-h-0 flex-1 overflow-y-auto overscroll-contain px-4">
        <div ref={transcript} data-simple-rows="" className="glass-scroller-content chat-column relative flex w-full flex-col gap-4 py-6">
          {nextBefore && live && <button disabled={loading} className="mx-auto text-xs text-accent-text hover:underline"
            onClick={() => {
              setLoading(true);
              setError("");
              void live.older(nextBefore, remember).catch(e => setError(errorText(e))).finally(() => setLoading(false));
            }}>{t("chat.history")}</button>}
          {preview && <div className="text-center text-xs text-ink-secondary">{t("chat.sample")}</div>}
          {!rows.length && <p className="text-center text-sm text-ink-secondary">{t(preview ? "chat.noMessages" : "chat.emptyPrompt")}</p>}
          {rows.map(row => <RoomTextMessage key={row.id} room={!!members} threadId={threadId} row={row}
            live={live} reply={send && (preview || !optimistic(row)) ? setQuote : undefined} replyTo={row.replyToId ? byId.get(row.replyToId) : undefined} />)}
          {!preview && (busy || !live) && <div role="status" className="flex items-center gap-2 text-[13px] text-ink-secondary">
            <span className="size-1.5 rounded-full bg-current motion-safe:animate-pulse" />
            {t(!live ? "connection.offline" : stopping ? "chat.cancelling" : activeTurn?.status === "waiting_decision"
              ? "chat.waiting" : sending ? "chat.sending" : "chat.processing")}
          </div>}
        </div>
      </div>
      {jump && <button className="icon-button mx-auto mb-1 border border-edge bg-composer shadow-sm" onClick={latest}
        aria-label={t("chat.latest")}><ArrowDown size={16} /></button>}
      {error && <p role="alert" className="mx-auto text-sm text-danger">{error}</p>}
      {live && !!failed.length && <div className="chat-column-dock max-h-36 overflow-auto px-4">
        <ComposerFailedSends failedSends={failed} onRetry={live.send} onDismiss={live.dismiss} disabled={busy} />
      </div>}
      <Composer threadId={threadId} controls={live ? controls : undefined} preview={preview} busy={busy} stopping={stopping} stop={activeTurn && live ? () => {
        setError("");
        void live.interrupt(activeTurn.turnId).catch(e => setError(errorText(e)));
      } : undefined} name={chat.name} members={members} quote={quote} clearQuote={() => setQuote(null)} send={send && submit} />
    </main>
  );
}
