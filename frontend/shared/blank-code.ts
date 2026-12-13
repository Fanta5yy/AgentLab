/* Adapted from OpenMausBot shared/skill-command.ts, retained code masking only. */
const hideCode = (code: string): string => code.replace(/[^\n]/g, "\0");
const FENCE = /^ {0,3}(`{3,}|~{3,})([^\r]*)/;

/** A backtick run closes at the next run of its own length in the same paragraph. Paired from the far end, so that a person's
 * long message of odd runs cannot stall the server, which reads it on the turn path. */
function hideInlineCode(text: string): string {
  const tokens = [...text.matchAll(/`+|\n[ \t]*(?=\n)/g)];
  const closers = new Map<number, number>();
  const nextOfLength = new Map<number, number>();
  for (let index = tokens.length - 1; index >= 0; index -= 1) {
    const token = tokens[index]![0];
    if (token[0] !== "`") { nextOfLength.clear(); continue; }
    const closer = nextOfLength.get(token.length);
    if (closer !== undefined) closers.set(index, closer);
    nextOfLength.set(token.length, index);
  }
  let out = "";
  let at = 0;
  for (let index = 0; index < tokens.length; index += 1) {
    const closer = closers.get(index);
    if (closer === undefined) continue;
    const start = tokens[index]!.index;
    const end = tokens[closer]!.index + tokens[closer]![0].length;
    out += text.slice(at, start) + hideCode(text.slice(start, end));
    at = end;
    index = closer;
  }
  return out + text.slice(at);
}

/** `text` with fenced blocks, indented blocks and inline code blanked out, every offset kept. An unclosed fence runs to
 * the end, as it renders, and inline code ends with its paragraph. */
export function blankCode(text: string): string {
  let fence = "";
  return hideInlineCode(text.split("\n").map((line) => {
    const [, run = "", rest = ""] = FENCE.exec(line) ?? [];
    if (fence) {
      if (run[0] === fence[0] && run.length >= fence.length && !rest.trim()) fence = "";
      return hideCode(line);
    }
    if (!run || (run[0] === "`" && rest.includes("`"))) return /^(?: {4}|\t)/.test(line) ? hideCode(line) : line;
    fence = run;
    return hideCode(line);
  }).join("\n"));
}
