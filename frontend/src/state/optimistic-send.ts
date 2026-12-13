/* Adapted from OpenMausBot by AgentLab. See third_party/openmausbot. */
import { ApiError } from "./http";
import type { Message } from "./store";

export const optimisticMessageId = (sendId: string): string => `optimistic-${sendId}`;

export function optimisticUserMessage(
  text: string,
  sendId: string,
  replyToId?: string,
  parentId?: string | null,
  channelMode?: "chat" | "goal",
): Message {
  return {
    id: optimisticMessageId(sendId),
    role: "user",
    kind: "text",
    text,
    at: Date.now(),
    parentId: parentId ?? null,
    replyToId,
    sendId,
    channelMode,
  };
}

/** Whether the server's copy of a send is in these messages. */
export function sendArrived(messages: readonly Message[] | undefined, sendId: string): boolean {
  return Boolean(messages?.some((message) => message.sendId === sendId && message.id !== optimisticMessageId(sendId)));
}

// Local reconnects are short. A manual retry keeps the same sendId.
export const LOST_SEND_RETRY_MS = [500, 1500, 3000] as const;

/** A send whose answer was lost may still have reached the server. It is asked again with the same sendId, which the
 * server never delivers twice, until it answers, refuses, its copy arrives on the live stream, or the retries above
 * run out. */
export async function sendReconciled<T>(
  post: () => Promise<T>,
  arrived: () => boolean,
  wait: (ms: number) => Promise<void> = (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
): Promise<{ body: T } | { arrived: true }> {
  for (let attempt = 0; ; attempt++) {
    try {
      return { body: await post() };
    } catch (error) {
      const lost = !(error instanceof ApiError) && (error as { name?: unknown } | null)?.name !== "AbortError";
      if (!lost) throw error;
      if (arrived()) return { arrived: true };
      const delay = LOST_SEND_RETRY_MS[attempt];
      if (delay === undefined) throw error;
      await wait(delay);
      if (arrived()) return { arrived: true };
    }
  }
}
