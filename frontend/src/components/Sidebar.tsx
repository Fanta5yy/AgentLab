/* Adapted from OpenMausBot Sidebar. Only local rooms, conversations and preferences are exposed. */
import { type CSSProperties, useEffect, useRef, useState } from "react";
import { Hash, Languages, Moon, PanelLeft, Search, Sun } from "lucide-react";
import { cn } from "@/lib/cn";
import { locale, t } from "@/lib/i18n";
import type { AppState, Bot, Conversation, Group } from "@/state/store";
import { InitialsAvatar } from "./Avatar";
import { SidebarResizeHandle, useSidebarWidth } from "./SidebarResizeHandle";

export function BotIcon({ bot, size = 30 }: { bot: Bot; size?: number }) {
  return <InitialsAvatar initials={bot.name.slice(0, 1).toUpperCase()} size={size}
    className={cn("font-semibold", {
      teal: "bg-teal-500/15 text-teal-600 dark:text-teal-400",
      purple: "bg-violet-500/15 text-violet-600 dark:text-violet-400",
      blue: "bg-blue-500/15 text-blue-600 dark:text-blue-400",
    }[bot.color])} />;
}

function ConversationRow({ row, selected, compact, choose }: {
  row: Bot | Group; selected: boolean; compact: boolean; choose: () => void;
}) {
  const message = row.messages.at(-1);
  const text = message?.text.split("\n")[0].replace(/[\x60*_]/g, "");
  return (
    <button onClick={choose} title={row.name} aria-label={row.name} aria-current={selected}
      className={cn("flex w-full items-center gap-2.5 rounded-xl py-2 text-start text-sm", compact ? "justify-center" : "px-2.5",
        selected ? "bg-raised" : "hover:bg-ink/5")}>
      {"color" in row ? <BotIcon bot={row} /> :
        <span className="grid size-[30px] shrink-0 place-items-center rounded-[10px] border border-edge bg-app"><Hash size={16} /></span>}
      {!compact && <span className="min-w-0">
        <span className="block truncate font-medium">{row.name}</span>
        {text && <span className="mt-0.5 block truncate text-[12px] text-ink-secondary">{text}</span>}
      </span>}
    </button>
  );
}

export function Sidebar({ state, select, compact, collapse, dark, toggleTheme, close }: {
  state: AppState; select: (id: string) => void; compact: boolean; collapse: (compact: boolean) => void;
  dark: boolean; toggleTheme: () => void; close: () => void;
}) {
  const sidebarRef = useRef<HTMLElement>(null);
  const search = useRef<HTMLInputElement>(null);
  const sizing = useSidebarWidth({ simple: true, sidePanelOpen: false, sidebarRef });
  const [filter, setFilter] = useState("");
  const query = filter.trim().toLowerCase();
  const matches = (row: Conversation) => row.name.toLowerCase().includes(query);
  const sections = [
    { title: t("nav.rooms"), rows: state.groups.filter(matches) },
    { title: t("nav.bots"), rows: state.bots.filter(matches) },
  ];
  const preview = state.connection === "preview";
  const any = state.bots.length + state.groups.length > 0;
  const themeLabel = dark ? t("nav.light") : t("nav.theme");
  const toggleLabel = compact ? t("nav.open") : t("nav.close");
  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k" && search.current) {
        event.preventDefault();
        search.current.focus();
      }
    }
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, []);
  return (
    <aside ref={sidebarRef} data-sidebar-root="" aria-label={t("nav.chats")}
      style={{ "--sidebar-width": sizing.width + "px" } as CSSProperties}
      className={cn("sidebar relative z-20 flex h-full shrink-0 flex-col border-e border-edge bg-panel p-2.5", compact && "compact")}>
      <div className={cn("mb-3 flex h-10 shrink-0 items-center", compact ? "justify-center" : "justify-between ps-2")}>
        {!compact && <div className="flex items-center gap-2 font-semibold">
          <img alt="" width="26" height="26" src="/agentlab.svg" />AgentLab
        </div>}
        <button className="icon-button" title={toggleLabel} aria-label={toggleLabel} onClick={() => {
          if (window.matchMedia("(max-width: 767px)").matches) close();
          else { setFilter(""); collapse(!compact); }
        }}><PanelLeft size={17} /></button>
      </div>
      {!compact && any && <label className="mx-1 mb-3 flex h-9 items-center gap-2 rounded-xl bg-inset px-3 text-ink-secondary focus-within:ring-1 focus-within:ring-focus">
        <Search size={15} /><input type="search" aria-label={t("nav.search")} ref={search} placeholder={t("nav.search")}
          value={filter} onChange={event => setFilter(event.target.value)}
          className="min-w-0 flex-1 bg-transparent text-[13px] text-ink outline-none" />
      </label>}
      <nav className="min-h-0 flex-1 overflow-auto">
        {sections.map(({ title, rows }) => rows.length > 0 && (
          <section key={title} className="mb-4 space-y-0.5">
            <h2 className={compact ? "sr-only" : "px-2.5 py-1.5 text-xs font-medium text-ink-secondary"}>{title}</h2>
            {rows.map(row => <ConversationRow key={row.id} row={row} compact={compact}
              selected={row.id === state.selectedId} choose={() => select(row.id)} />)}
          </section>
        ))}
        {!compact && !sections.some(s => s.rows.length) &&
          <p className="px-2 py-3 text-[13px] text-ink-secondary">{any ? t("nav.none") : t("nav.empty")}</p>}
      </nav>
      {preview && !compact && <a className="mb-2 px-2 text-[13px] text-accent-text hover:underline" href="/">{t("empty.back")}</a>}
      <div className={cn("flex items-center border-t border-edge pt-2", compact ? "flex-col" : "gap-1 ps-2")}>
        <div className="flex flex-1 items-center gap-2 text-xs text-ink-secondary" role="status" title={t(`connection.${state.connection}`)}>
          <span className={cn("size-2 shrink-0 rounded-full", {
            connecting: "bg-ink-secondary", offline: "bg-danger", ready: "bg-success", preview: "bg-amber-500",
          }[state.connection])} />
          {!compact && t(`connection.${state.connection}`)}
        </div>
        <button className="icon-button" title={t("nav.language")} aria-label={t("nav.language")} onClick={() => {
          localStorage.setItem("agentlab.language", locale === "zh" ? "en" : "zh");
          location.reload();
        }}><Languages size={17} /></button>
        <button className="icon-button" title={themeLabel} aria-label={themeLabel} onClick={toggleTheme}>
          {dark ? <Sun size={17} /> : <Moon size={17} />}
        </button>
      </div>
      <SidebarResizeHandle sizing={sizing} sidebarRef={sidebarRef} avatars={compact} avatarsWidth={64}
        onAvatars={value => { setFilter(""); collapse(value); }} />
    </aside>
  );
}
