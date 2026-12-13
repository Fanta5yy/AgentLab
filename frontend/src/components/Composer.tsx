/* Adapted from OpenMausBot Composer. Keep the simple dock, list editing, mentions and quote strip. */
import { AtSign, Slash, Square, X } from "lucide-react";
import { useLayoutEffect, useRef, useState } from "react";
import { t } from "@/lib/i18n";
import { tapHaptic } from "@/lib/haptics";
import { cn } from "@/lib/cn";
import { applyComposerListKey } from "@/lib/composer-list";
import { mentionChoicesForQuery, mentionQueryAt } from "@/lib/mentions";
import type { Message, Bot } from "@/state/store";
import { SIMPLE_COMPOSER } from "./composer-simple";
import { ComposerSendButton } from "./ComposerSendButton";
import { commandOf, matches, type SlashCommand } from "@/lib/composer-commands";
import { useComposerVim } from "@/hooks/use-composer-vim";
import { CommandPanel, type Commands } from "./CommandPanel";
import { SlashCommandMenu } from "./SlashCommandMenu";
import { useMenuMotion } from "./MenuMotion";
import { BotIcon } from "./Sidebar";

// Only in this tab. Switching a thread must not overwrite another thread's unsent draft.
const drafts = new Map<string, string>();

export function Composer({ threadId, name, members, quote, clearQuote, send, preview, busy, stop, stopping, controls }: {
  controls?: Commands;
  threadId: string;
  name: string; members?: Bot[]; quote: Message | null; clearQuote: () => void;
  send?: (text: string) => void;
  preview: boolean; busy: boolean; stop?: () => void; stopping: boolean;
}) {
  const [text, setText] = useState(() => drafts.get(threadId) ?? "");
  const [caret, setCaret] = useState(0);
  const [active, setActive] = useState(0);
  const [dismissed, setDismissed] = useState(false);
  const input = useRef<HTMLTextAreaElement>(null);
  const pendingCaret = useRef<number | null>(null);
  const list = useRef<HTMLDivElement>(null);
  const vim = useComposerVim(!!controls?.vim, insert);
  const slash = controls && !dismissed ? matches(controls.menu, text) : [];
  const motion = useMenuMotion(slash.length > 0);
  const command = controls && commandOf(text, controls.menu);
  const local = command && !command.prompt;
  const blocked = controls?.running || (busy && !local);
  useLayoutEffect(() => {
    list.current?.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: "nearest" });
  }, [active, text]);
  function pick(item: SlashCommand) {
    const next = "/" + item.name + " ";
    insert(next, next.length);
  }
  const query = members && !dismissed ? mentionQueryAt(text, caret) : null;
  const choices = query && members ? mentionChoicesForQuery(members, query.query) : [];
  const placeholder = !send ? t("chat.disabled") : members ? t("chat.roomPlaceholder") : t(preview ? "chat.placeholder" : "chat.write", { name });
  // Position the cursor in the same commit as a completion or Vim edit. A later
  // animation frame could move it back after the user's next keystroke.
  useLayoutEffect(() => {
    const at = pendingCaret.current;
    if (at === null) return;
    pendingCaret.current = null;
    input.current?.setSelectionRange(at, at);
  });
  useLayoutEffect(() => {
    const field = input.current!;
    field.style.height = "auto";
    field.style.height = Math.min(field.scrollHeight, 150) + "px";
  }, [text]);
  useLayoutEffect(() => { if (quote) input.current?.focus(); }, [quote]);
  function edit(next: string, at: number) {
    drafts.delete(threadId);
    if (next && !preview) drafts.set(threadId, next);
    if (drafts.size > 50) drafts.delete(drafts.keys().next().value!);
    setText(next);
    setCaret(at);
    setActive(0);
    setDismissed(false);
  }
  function insert(next: string, at: number) {
    pendingCaret.current = at;
    edit(next, at);
    input.current?.focus();
  }
  function mention(bot: Bot) {
    if (!query) return;
    const prefix = text.slice(0, query.start) + "@" + bot.name + " ";
    insert(prefix + text.slice(caret), prefix.length);
  }
  function submit() {
    if (blocked || !text.trim() || !send) return;
    if (command && quote) { controls?.warn(t("composer.command.quote")); setDismissed(true); return; }
    if (local) void controls!.run(text.trim() === "/" ? "/help" : text.trim());
    else { controls?.close(); send(text.trim()); }
    vim.reset();
    edit("", 0);
    input.current?.focus();
  }
  return (
    <div className="chat-column-dock w-full shrink-0 px-4 pb-3 pt-1">
      {controls && !slash.length && <CommandPanel controls={controls} />}
      <div data-look="composer" className={cn("@container/composer relative z-[1] rounded-[22px]", SIMPLE_COMPOSER)}>
        <SlashCommandMenu listRef={list} motion={motion} commands={slash} highlight={active}
          onPick={pick} onHighlight={setActive} />
        {!!choices.length && <div className="popover-surface absolute inset-x-0 bottom-full mb-2 rounded-xl border border-edge p-1 shadow-lg" role="listbox">
          {choices.map((bot, i) => (
            <button role="option" aria-selected={active === i} key={bot.id}
              className={cn("flex w-full items-center gap-2 rounded-lg p-2 text-sm hover:bg-raised", i === active && "bg-raised")}
              onMouseDown={event => event.preventDefault()} onClick={() => mention(bot)}>
              <BotIcon bot={bot} size={24} />{bot.name}<span className="text-ink-secondary">{bot.description}</span>
            </button>
          ))}
        </div>}
        {quote && <div className="mb-1 flex items-center gap-2 rounded-xl bg-inset ps-3 text-xs">
          <span className="min-w-0 flex-1 truncate">{quote.from?.name ?? (quote.role === "bot" ? name : t("chat.me"))} · {quote.text}</span>
          <button aria-label={t("chat.close")} onClick={clearQuote} className="icon-button"><X size={15} /></button>
        </div>}
        <div className="flex items-end gap-2">
          {send && members && <button className="icon-button" title={t("chat.mention")} aria-label={t("chat.mention")} onClick={() => {
            const prefix = text.slice(0, caret);
            const next = prefix + (prefix && !/\s$/.test(prefix) ? " @" : "@");
            insert(next + text.slice(caret), next.length);
          }}><AtSign size={18} /></button>}
          {controls && <button className="icon-button" title={t("composer.command.menu")}
            aria-label={t("composer.command.menu")} onClick={() => {
              if (text === "/") edit("", 0);
              else if (text) { setDismissed(true); void controls.run("/help"); }
              else insert("/", 1);
            }}><Slash size={16} /></button>}
          {vim.mode && <span className="self-center font-mono text-[10px] text-ink-secondary">{vim.mode}</span>}
          <textarea aria-label={placeholder} ref={input} value={text} rows={1} maxLength={32000} placeholder={placeholder} disabled={!send}
            className={cn("min-h-8 min-w-0 flex-1 resize-none bg-transparent py-[5px] text-[15px] leading-[22px] outline-none", !members && !controls && "ps-2.5")}
            onChange={e => {
              if (vim.mode) vim.record(text, caret);
              edit(e.target.value, e.target.selectionStart);
            }} onSelect={e => setCaret(e.currentTarget.selectionStart)}
            onKeyDown={e => {
              if (e.nativeEvent.isComposing || e.nativeEvent.keyCode === 229) return;
              if (slash.length && !e.shiftKey) {
                if (e.key === "Escape") { e.preventDefault(); setDismissed(true); return; }
                if (e.key === "ArrowUp" || e.key === "ArrowDown") {
                  e.preventDefault();
                  setActive((active + (e.key === "ArrowUp" ? -1 : 1) + slash.length) % slash.length);
                  return;
                }
                const item = slash[active] ?? slash[0];
                if (e.key === "Tab" || e.key === "Enter" && item.name !== command?.name) {
                  e.preventDefault(); pick(item); return;
                }
              }
              if (controls?.panel && e.key === "Escape") { controls.close(); return; }
              if (vim.handle(e)) return;
              if (choices.length) {
                if (e.key === "Escape") { setDismissed(true); e.stopPropagation(); return; }
                if (e.key === "ArrowUp" || e.key === "ArrowDown") {
                  e.preventDefault();
                  setActive((active + (e.key === "ArrowUp" ? -1 : 1) + choices.length) % choices.length);
                  return;
                }
                if (e.key === "Enter" || e.key === "Tab") {
                  e.preventDefault();
                  mention(choices[active] ?? choices[0]);
                  return;
                }
              }
              if (applyComposerListKey(e, text, caret, next => insert(next.text, next.caret))) return;
              if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(); }
            }} />
          {stop && <button onClick={() => { tapHaptic(); stop(); }} data-composer-end="stop" data-composer-stop="slot"
            disabled={stopping} aria-label={t("chat.stopTurn")} title={t("chat.stopTurn")}
            className="flex size-8 shrink-0 items-center justify-center rounded-full bg-ink text-app enabled:hover:opacity-85 disabled:opacity-50">
            <Square size={11} className="fill-current" />
          </button>}
          {(!stop || local) && <ComposerSendButton label={local ? t("composer.command.run") : send ? t(preview ? "chat.send" : "chat.sendLive") : t("chat.disabled")}
            disabled={!!blocked || !send || !text.trim()} onSend={submit} />}
        </div>
      </div>
      {preview && <p className="mt-2 text-center text-[11px] text-ink-secondary">{t("chat.preview")}</p>}
    </div>
  );
}
