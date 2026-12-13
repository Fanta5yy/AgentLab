import { useEffect, useState } from "react";
import { X } from "lucide-react";
import { t } from "@/lib/i18n";
import { commandOf, type CommandResult, type SlashCommand } from "@/lib/composer-commands";
import { errorText, type PrivateChat } from "@/state/chat";

export interface Preferences {
  dark: boolean;
  theme: (dark: boolean) => void;
  exit: () => void;
}

export function useCommands(live?: PrivateChat, turnId?: string, prefs?: Preferences) {
  const [menu, setMenu] = useState<SlashCommand[]>([]);
  const [panel, show] = useState<(CommandResult & { input: string; error?: boolean }) | null>(null);
  const [running, setRunning] = useState(false);
  const [vim, setVim] = useState(() => {
    try { return localStorage.getItem("agentlab.vim") === "on"; } catch { return false; }
  });
  useEffect(() => {
    if (!live) { show(null); return; }
    const controller = new AbortController();
    void live.menu(controller.signal).then(setMenu, e => {
      if (!controller.signal.aborted) show({ input: "/help", error: true, text: errorText(e) });
    });
    return () => controller.abort();
  }, [live]);

  async function run(input: string, confirmation?: string) {
    const command = commandOf(input, menu);
    if (!live || !command || running) return;
    const { name, arg } = command;
    show({ input, text: t("composer.command.running") });
    setRunning(true);
    try {
      let result: CommandResult;
      if (name === "theme" && prefs) {
        if (!["", "dark", "light"].includes(arg)) throw Error("/theme light | dark");
        const dark = arg ? arg === "dark" : !prefs.dark;
        prefs.theme(dark);
        result = { text: dark ? "Dark" : "Light" };
      } else if (name === "vim") {
        if (!["", "on", "off"].includes(arg)) throw Error("/vim on | off");
        if (arg) {
          setVim(arg === "on");
          try { localStorage.setItem("agentlab.vim", arg); } catch { /* Memory only */ }
        }
        result = { text: "Vim " + (arg || (vim ? "on" : "off")) };
      } else if (name === "exit" && !arg && prefs) {
        prefs.exit();
        return;
      } else if (name === "export" && !arg) {
        await live.download();
        result = { text: t("composer.command.export") };
      } else if (name === "stop" && !arg) {
        if (turnId) { await live.interrupt(turnId); show(null); return; }
        result = { text: t("composer.command.stopped") };
      } else {
        result = await live.command(input, turnId, confirmation);
        if (result.commands) setMenu(result.commands);
      }
      show({ input, ...result });
    } catch (e) {
      show({ input, error: true, text: errorText(e) });
    } finally { setRunning(false); }
  }
  return { menu, panel, running, vim, run, close: () => show(null),
    warn: (text: string) => show({ input: "/help", error: true, text }) };
}

export type Commands = ReturnType<typeof useCommands>;

export function CommandPanel({ controls }: { controls: Commands }) {
  const { panel, close, run, running } = controls;
  if (!panel) return null;
  const title = panel.input.split(/\s/, 1)[0];
  const choices = ["/model", "/effort"].includes(title.toLowerCase()) ? panel.choices : undefined;
  return (
    <section aria-label={title} className="mb-2 max-h-[40dvh] overflow-auto overscroll-contain rounded-2xl border border-edge bg-panel shadow-sm">
      <header className="sticky top-0 flex items-center justify-between border-b border-edge bg-panel px-3 py-1">
        <strong className="text-[13px] font-semibold text-accent-text">{title}</strong>
        <button className="icon-button" onClick={close} aria-label={t("composer.command.close")}><X size={15} /></button>
      </header>
      <div className="space-y-2 p-3 text-[13px] leading-6">
        <pre role={panel.error ? "alert" : "status"} className={"whitespace-pre-wrap [overflow-wrap:anywhere] " +
          (panel.error ? "text-danger" : panel.confirmation ? "font-mono" : "font-sans")}>{panel.text}</pre>
        {!!choices?.length && <div className="flex flex-wrap gap-2">
          {choices.map(choice => <button className="ui-button break-all" disabled={running} key={choice}
            onClick={() => void run(title + " " + choice)}>{choice}</button>)}
        </div>}
        {panel.threads?.map(thread => <button key={thread.id} disabled={running}
          className="flex w-full items-center justify-between gap-4 rounded-lg px-2 py-1 hover:bg-inset"
          onClick={() => void run("/resume " + thread.id)}>
          <span className="truncate">{thread.label}</span>
          <time className="shrink-0 text-xs text-ink-secondary">{new Date(thread.at).toLocaleString()}</time>
        </button>)}
        {panel.confirmation && <button className="ui-button text-danger" disabled={running}
          onClick={() => void run(panel.input, panel.confirmation)}>{t("composer.command.confirm")}</button>}
      </div>
    </section>
  );
}
