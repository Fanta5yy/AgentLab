/** A single delta that adds more than this many characters is a burst worth spreading over frames; anything smaller is
 * drawn as it arrives, with no frame of its own. */
export const PACE_BURST_CHARS = 96;
/** A burst's backlog closes with this time constant, but never slower than MIN_CHARS_PER_SEC. */
const CATCHUP_MS = 90;
const MIN_CHARS_PER_SEC = 140;
/** A frame this long after the last one means the page was in the background: what is waiting shows at once. */
export const PACE_STALE_FRAME_MS = 250;

const BREAK = /[ \n\u3000-\u303f\u3400-\u9fff\uff01-\uff1f]/;
/** Characters that belong to the one before them, so a cut must never fall just before one. */
const JOINS_PREVIOUS = /^(?:\p{M}|\u200d)/u;

/** Where the words that streamed so far may be cut: at a whitespace or CJK boundary (all of it once done). */
export function wordBoundary(text: string, done: boolean): number {
  if (done) return text.length;
  // 中文段落通常不含空格。允许在汉字和常用标点后绘制，仍保留未结束的英文单词。
  for (let i = text.length; i > 0; i--) {
    if (BREAK.test(text[i - 1]) && !JOINS_PREVIOUS.test(text.slice(i, i + 1))) return i;
  }
  return 0;
}

/** The first cut at or after `from` that falls at a boundary and before a new character, else `goal`. */
function cutFrom(text: string, from: number, goal: number): number {
  for (let at = Math.max(1, from); at < goal; at++) {
    if (BREAK.test(text[at - 1]!) && !JOINS_PREVIOUS.test(text.slice(at, at + 1))) return at;
  }
  return goal;
}

/** How much of `text` to show after a frame of `dtMs`, moving from `shown` toward `goal` (a cut `wordBoundary` gave).
 * It preserves unbroken words, URLs and emoji and allows breaks inside continuous Chinese text. */
export function nextPacedLength(shown: number, text: string, goal: number, dtMs: number): number {
  if (shown >= goal) return goal;
  const dt = Math.min(Math.max(dtMs, 4), 64);
  const step = Math.max(Math.ceil(((goal - shown) * dt) / CATCHUP_MS), Math.ceil((MIN_CHARS_PER_SEC * dt) / 1000));
  return shown + step >= goal ? goal : cutFrom(text, shown + step, goal);
}
