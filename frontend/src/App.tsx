import { useEffect, useMemo, useState, useSyncExternalStore } from "react";
import { createRoot } from "react-dom/client";
import { ArrowRight, PanelLeft, RefreshCw, Unplug } from "lucide-react";
import { privateChat } from "./state/chat";
import { ChatView, type ViewProps } from "./components/ChatView";
import { GroupView } from "./components/GroupView";
import { Sidebar } from "./components/Sidebar";
import { locale, t } from "./lib/i18n";
import type { Workspace } from "./state/workspace";
import type { Connection } from "./state/store";
import "./styles.css";

const mobile = matchMedia("(max-width: 767px)");

function EmptyWorkspace({ status, open }: { status: Connection; open: () => void }) {
  const offline = status === "offline";
  return (
    <main className="flex min-w-0 flex-1 flex-col">
      <header className="flex h-[62px] shrink-0 items-center gap-2.5 border-b border-edge px-4 md:px-6">
        <button className="icon-button md:hidden" onClick={open} aria-label={t("nav.open")}><PanelLeft size={18} /></button>
        <h1 className="text-[15px] font-semibold">{t("nav.workspace")}</h1>
      </header>
      <div className="flex flex-1 flex-col items-center justify-center overflow-auto p-6 pb-20 text-center">
        {offline ? <Unplug className="text-ink-secondary" size={42} /> : <img alt="" src="/agentlab.svg" width={54} height={54} />}
        <h2 className="mt-5 text-xl font-semibold tracking-tight">
          {t(offline ? "empty.offline" : status === "connecting" ? "empty.connect" : "empty.title")}
        </h2>
        <div className="mt-2 text-sm leading-6 text-ink-secondary" aria-live="polite">
          {offline && <p>{t("empty.help")}</p>}
          {status === "ready" && <><p>{t("empty.text")}</p><p>{t("empty.notReady")}</p>
            <code className="mt-3 block select-all rounded-xl bg-inset px-3 py-2 text-xs">uv run --extra server agentlab-server --workspace .</code></>}
        </div>
        {offline && <button className="ui-button mt-5" onClick={() => location.reload()}>
          <RefreshCw size={14} />{t("empty.retry")}
        </button>}
        {import.meta.env.DEV && <a href="/preview.html" className="mt-5 inline-flex items-center gap-1.5 text-sm font-medium text-accent-text hover:underline">
          {t("empty.preview")}<ArrowRight size={15} />
        </a>}
      </div>
    </main>
  );
}

function App({ store }: { store: Workspace }) {
  const state = useSyncExternalStore(store.subscribe, store.getState);
  const [away, setAway] = useState(false);
  const [small, setSmall] = useState(mobile.matches);
  const [drawer, showDrawer] = useState(false);
  const [compact, collapse] = useState(false);
  const [dark, setDark] = useState(() => {
    try { return localStorage.getItem("agentlab.skin") === "midnight"; }
    catch { return false; }
  });
  useEffect(() => {
    const skin = dark ? "midnight" : "daylight";
    document.documentElement.dataset.skin = skin;
    try { localStorage.setItem("agentlab.skin", skin); } catch { /* 允许禁用存储。 */ }
  }, [dark]);
  useEffect(() => {
    function resize() { setSmall(mobile.matches); showDrawer(false); }
    function escape(e: KeyboardEvent) { if (e.key === "Escape") showDrawer(false); }
    mobile.addEventListener("change", resize);
    document.addEventListener("keydown", escape);
    return () => {
      mobile.removeEventListener("change", resize);
      document.removeEventListener("keydown", escape);
    };
  }, []);
  const chat = [...state.bots, ...state.groups].find(row => row.id === state.selectedId);
  const live = useMemo(() => chat && state.connection === "ready" && "color" in chat
    ? privateChat(store, chat.id, chat.threadId) : undefined,
    [store, chat?.threadId, chat?.id, state.connection]);
  if (away) return <main className="grid h-full place-content-center bg-app text-ink">
    <button className="ui-button" onClick={() => setAway(false)}>{t("composer.command.back")}</button>
  </main>;
  const props: ViewProps = { prefs: { dark, theme: setDark, exit: () => setAway(true) }, openSidebar: () => showDrawer(true), live, send: live?.send, preview: state.connection === "preview" };
  if (chat && state.connection === "preview") {
    props.send = message => store.dispatch({ type: "previewMessage", threadId: chat.threadId, message });
  }
  return (
    <div className="relative flex h-full overflow-hidden bg-app text-ink">
      {small && drawer && <button aria-label={t("nav.close")} tabIndex={-1}
        className="absolute inset-0 z-10 bg-black/35" onClick={() => showDrawer(false)} />}
      {(!small || drawer) && <Sidebar state={state} compact={!small && compact} collapse={collapse}
        dark={dark} toggleTheme={() => setDark(!dark)} close={() => showDrawer(false)}
        select={id => { store.dispatch({ type: "select", id }); showDrawer(false); }} />}
      {!chat ? <EmptyWorkspace status={state.connection} open={props.openSidebar} /> :
        "memberIds" in chat ? <GroupView key={chat.threadId} {...props} group={chat} bots={state.bots} /> :
        <ChatView key={chat.threadId} {...props} chat={chat} />}
    </div>
  );
}

export function mount(store: Workspace) {
  document.documentElement.lang = locale === "zh" ? "zh-CN" : "en";
  createRoot(document.getElementById("root")!).render(<App store={store} />);
}
