/* Adapted from OpenMausBot ComposerFailedSends. */
import { X } from "lucide-react";
import { t } from "@/lib/i18n";
import type { Message as FailedComposerSend } from "@/state/store";

/** A row per message that didn't send: its text, Retry, and dismiss. */
export function ComposerFailedSends({ failedSends, onRetry, onDismiss, disabled }: {
  failedSends: readonly FailedComposerSend[];
  disabled: boolean;
  onRetry: (failed: FailedComposerSend) => void;
  onDismiss?: (failed: FailedComposerSend) => void;
}) {
  return failedSends.map((failed) => (
    <div
      key={failed.id}
      className="mb-2 flex items-center gap-2 rounded-lg border border-danger/30 bg-danger/10 px-3 py-2 text-[13px] text-danger"
    >
      <span className="min-w-0 flex-1 break-words">
        {t("composer.failed.notSent", {
          text: failed.text.trim().slice(0, 80),
        })} · {failed.failure}
      </span>
      <button
        type="button"
        disabled={disabled}
        onClick={() => onRetry(failed)}
        className="shrink-0 rounded px-2 py-1 font-medium hover:bg-danger/10"
      >
        {t("chat.retry")}
      </button>
      <button
        type="button"
        onClick={() => {
          onDismiss?.(failed);
        }}
        aria-label={t("composer.failed.dismissAria")}
        title={t("composer.failed.dismiss")}
        className="flex size-5 shrink-0 items-center justify-center rounded hover:bg-danger/10"
      >
        <X size={13} strokeWidth={2.5} />
      </button>
    </div>
  ));
}
