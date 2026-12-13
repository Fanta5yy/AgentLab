/* Adapted from OpenMausBot by AgentLab. See third_party/openmausbot. */
import { ArrowUp } from "lucide-react";
import { cn } from "@/lib/cn";
import { tapHaptic } from "@/lib/haptics";

export function ComposerSendButton({ label, disabled, onSend }: {
  label: string;
  disabled: boolean;
  onSend: () => void;
}) {
  return (
    <button
      onClick={() => { tapHaptic(); onSend(); }} data-composer-send=""
      disabled={disabled}
      aria-label={label}
      title={label}
      className={cn(
        "flex shrink-0 items-center justify-center rounded-full disabled:cursor-default",
        "size-8 bg-ink text-app enabled:hover:opacity-85 disabled:bg-raised disabled:text-ink-tertiary",
      )}
    >
      <ArrowUp size={16} strokeWidth={1.75} absoluteStrokeWidth />
    </button>
  );
}
