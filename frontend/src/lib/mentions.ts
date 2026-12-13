/* Adapted from OpenMausBot, room member completion only. */
import { isMentionBoundary } from "../../shared/mention-boundary";
import { blankCode } from "../../shared/blank-code";
export function mentionQueryAt(text: string, caret: number): { start: number; query: string } | null {
  const upto = text.slice(0, caret);
  const at = upto.lastIndexOf("@");
  if (at === -1) return null;
  if (!isMentionBoundary(upto, at) || blankCode(text)[at] !== "@") return null;
  const query = upto.slice(at + 1);
  if (query.length > 24 || query.includes("@") || query.includes("\n")) return null;
  return { start: at, query };
}

export function mentionChoicesForQuery<T extends { name: string }>(pool: readonly T[], query: string): T[] {
  const normalized = query.trim().toLowerCase();
  if (query.endsWith(" ") && pool.some((choice) => choice.name.toLowerCase() === normalized)) return [];
  if (!normalized) return [...pool];
  const rank = (name: string) => {
    const lower = name.toLowerCase();
    if (lower.startsWith(normalized)) return 0;
    if (lower.split(/[\s._-]+/).some((word) => word.startsWith(normalized))) return 1;
    return lower.includes(normalized) ? 2 : -1;
  };
  return pool
    .map((choice, index) => ({ choice, index, rank: rank(choice.name) }))
    .filter((entry) => entry.rank >= 0)
    .sort((a, b) => a.rank - b.rank || a.index - b.index)
    .map((entry) => entry.choice);
}
