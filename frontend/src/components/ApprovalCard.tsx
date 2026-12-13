/* Adapted from OpenMausBot ApprovalCard and QuestionCard. Only one-off local decisions. */
import { Check, ShieldCheck, X } from "lucide-react";
import { useEffect, useState } from "react";
import { t } from "@/lib/i18n";
import { cn } from "@/lib/cn";
import { errorText, type PrivateChat, type Review } from "@/state/chat";
import type { Message } from "@/state/store";
import { ELEVATED_CARD } from "./elevated";

export function stateLabel(status: string) {
  const keys = ["pending", "requested", "running", "ok", "error", "approved", "answered", "denied",
    "cancelled", "expired", "timed_out", "interrupted", "paused", "needs_input", "blocked"] as const;
  const key = keys.find(k => k === status);
  return key ? t(`state.${key}`) : status;
}

export function ApprovalCard({ message, live }: { message: Message; live?: PrivateChat }) {
  const [detail, setDetail] = useState<Review>();
  const [error, setError] = useState("");
  const [sending, setSending] = useState(false);
  const [retry, setRetry] = useState(0);
  const [answers, setAnswers] = useState<(string | string[])[]>([]);
  const { requestId, turnId, status } = message;
  useEffect(() => {
    if (!requestId || !live || status !== "pending") return;
    const ctrl = new AbortController();
    setError("");
    setDetail(undefined);
    void live.inspect(requestId, ctrl.signal).then(data => {
      if (ctrl.signal.aborted || data.requestId !== requestId || data.turnId !== turnId) return;
      setDetail(data);
      setAnswers(data.questions.map(q => q.multiple ? [] : ""));
    }, e => { if (!ctrl.signal.aborted) setError(errorText(e)); });
    return () => ctrl.abort();
  }, [requestId, turnId, status, live, retry]);

  const ask = detail?.kind === "question";
  async function submit(action: "approve" | "deny" | "answer") {
    if (!detail || !live || sending) return;
    setError("");
    setSending(true);
    try {
      await live.respond(detail, action, action === "answer" ? answers : undefined);
    } catch (e) { setError(errorText(e)); }
    finally { setSending(false); }
  }
  function select(i: number, value: string | string[]) {
    setAnswers(prev => prev.map((a, index) => index === i ? value : a));
  }
  return <section data-mid={message.id} className={cn("w-fit min-w-0 max-w-full space-y-3 rounded-[18px] p-4 text-sm", ELEVATED_CARD)}>
    <div className="flex flex-wrap items-center gap-2 font-medium">
      <ShieldCheck size={17} />{message.text}
      <span className="text-xs text-ink-secondary">{stateLabel(status ?? "")}</span>
    </div>
    {status === "pending" && live && <>
      {error && <div role="alert" className="text-danger">{error}
        <button className="ms-2 underline" onClick={() => setRetry(n => n + 1)}>{t("chat.retry")}</button>
      </div>}
      {detail && <>
        {detail.target && <div className="break-all font-mono text-xs">{detail.target}</div>}
        {detail.preview && <pre dir="ltr" className="max-h-72 overflow-auto whitespace-pre-wrap break-all rounded-xl bg-inset p-3 text-xs">{detail.preview}</pre>}
        {detail.questions.map((q, i) => (
          <fieldset key={i} className="space-y-2" disabled={sending}>
            <legend className="font-medium">{q.text}</legend>
            {q.options.map(option => {
              const selected = answers[i];
              const checked = Array.isArray(selected) ? selected.includes(option) : selected === option;
              return <label key={option} className="flex cursor-pointer items-center gap-2 rounded-lg bg-inset px-3 py-2">
                <input type={q.multiple ? "checkbox" : "radio"} name={requestId + "-" + i} checked={checked}
                  onChange={() => select(i, Array.isArray(selected)
                    ? checked ? selected.filter(a => a !== option) : [...selected, option] : option)} />
                {option}
              </label>;
            })}
            {!q.multiple && <input className="w-full rounded-lg border border-edge px-3 py-2" maxLength={2000}
              aria-label={t("chat.other")} placeholder={t("chat.other")}
              value={q.options.includes(answers[i] as string) ? "" : answers[i] as string}
              onChange={e => select(i, e.target.value)} />}
          </fieldset>
        ))}
        <div className="flex flex-wrap gap-2">
          {detail.reviewable && <button className="ui-button disabled:opacity-50"
            disabled={sending || (ask && answers.some(a => !(typeof a === "string" ? a.trim() : a.length)))}
            onClick={() => void submit(ask ? "answer" : "approve")}>
            <Check size={14} />{t(ask ? "chat.answer" : "chat.allow")}
          </button>}
          <button disabled={sending} onClick={() => void submit("deny")} className="ui-button">
            <X size={14} />{t("chat.reject")}
          </button>
        </div>
      </>}
    </>}
  </section>;
}
