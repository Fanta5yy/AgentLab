import { useEffect, useRef, useState, type KeyboardEvent } from "react";

type Mode = "NORMAL" | "INSERT" | "VISUAL";
type Edit = { text: string; at: number };

/** Mirrors the terminal composer's small Vim key set. State is scoped to a draft. */
export function useComposerVim(enabled: boolean, insert: (text: string, at: number) => void) {
  const [mode, setMode] = useState<Mode>("NORMAL");
  const register = useRef("");
  const undo = useRef<Edit[]>([]);
  const redo = useRef<Edit[]>([]);
  const reset = () => { undo.current = []; redo.current = []; };
  useEffect(() => { setMode("NORMAL"); reset(); }, [enabled]);
  function record(text: string, at: number) {
    undo.current = [...undo.current.slice(-49), { text, at }];
    redo.current = [];
  }
  function handle(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (!enabled || e.metaKey || e.altKey || e.ctrlKey && e.key !== "r") return false;
    const field = e.currentTarget;
    const { value: text, selectionStart: start, selectionEnd: end, selectionDirection } = field;
    const at = selectionDirection === "backward" ? start : end;
    const line = at ? text.lastIndexOf("\n", at - 1) + 1 : 0;
    const after = text.indexOf("\n", at);
    const limit = after < 0 ? text.length : after;
    const left = at - (Array.from(text.slice(0, at)).at(-1)?.length ?? 0);
    const right = at + (Array.from(text.slice(at))[0]?.length ?? 0);
    function move(to: number) {
      const anchor = mode === "VISUAL" ? selectionDirection === "backward" ? end : start : to;
      field.setSelectionRange(Math.min(anchor, to), Math.max(anchor, to), to < anchor ? "backward" : "forward");
    }
    function replace(a: number, b: number, value: string, cursor = a + value.length) {
      const next = text.slice(0, a) + value + text.slice(b);
      if (next.length > field.maxLength) return;
      record(text, at);
      insert(next, cursor);
    }
    const key = e.key;
    if (key === "Escape") {
      field.setSelectionRange(at, at);
      setMode("NORMAL");
    } else if (mode === "INSERT") return false;
    else if (key === "h" || key === "ArrowLeft") move(left);
    else if (key === "l" || key === "ArrowRight") move(right);
    else if (key === "j" || key === "ArrowDown") {
      const next = text.indexOf("\n", limit + 1);
      if (limit < text.length) move(Math.min(limit + 1 + at - line, next < 0 ? text.length : next));
    } else if (key === "k" || key === "ArrowUp") {
      if (line) move(Math.min(line - 1, (line > 1 ? text.lastIndexOf("\n", line - 2) + 1 : 0) + at - line));
    } else if (key === "w") move(at + (text.slice(at).match(/^\S*\s*/)?.[0].length ?? 0));
    else if (key === "b") move(at - (text.slice(0, at).match(/\S*\s*$/)?.[0].length ?? 0));
    else if (key === "0") move(line);
    else if (key === "$") move(limit);
    else if (key === "v") setMode("VISUAL");
    else if (key === "y" || key === "x" || key === "d") {
      const [a, b] = start !== end ? [start, end] : key === "x" ? [at, right] : [line, Math.min(limit + 1, text.length)];
      register.current = text.slice(a, b);
      if (key !== "y") replace(a, b, "");
      else field.setSelectionRange(at, at);
      setMode("NORMAL");
    } else if (key === "p" || key === "P") replace(at, at, register.current);
    else if (key === "u" || e.ctrlKey && key === "r") {
      const [src, dst] = key === "u" ? [undo, redo] : [redo, undo];
      const edit = src.current.pop();
      if (edit) { dst.current.push({ text, at }); insert(edit.text, edit.at); }
    } else if (["i", "a", "I", "A", "o", "O", "/"].includes(key)) {
      if (key === "o") replace(limit, limit, "\n");
      else if (key === "O") replace(line, line, "\n", line);
      else if (key === "/") replace(at, at, "/");
      else move(key === "a" ? right : key === "A" ? limit : key === "I" ? line : at);
      setMode("INSERT");
    } else if (key.length > 1) return false;
    e.preventDefault();
    return true;
  }
  return { mode: enabled ? mode : null, handle, reset, record };
}
