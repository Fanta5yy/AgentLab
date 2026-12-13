/* Adapted from OpenMausBot composer-commands. Only the first token may invoke a command. */
export interface SlashCommand {
  name: string;
  aliases: string[];
  kind: "builtin" | "skill";
  description: string;
}

export interface CommandResult {
  text: string;
  choices?: string[];
  confirmation?: string;
  commands?: SlashCommand[];
  threads?: { id: string; label: string; at: number }[];
}

export function decodeCommands(data: unknown): SlashCommand[] {
  if (!Array.isArray(data) || !data.every(c => c && typeof c.name === "string" && typeof c.description === "string"
    && ["builtin", "skill"].includes(c.kind) && Array.isArray(c.aliases) && c.aliases.every((a: unknown) => typeof a === "string")))
    throw new TypeError("Invalid command list");
  return data;
}

export function decodeResult(data: CommandResult) {
  if (typeof data.text !== "string" || (data.confirmation !== undefined && typeof data.confirmation !== "string")
    || data.choices !== undefined && (!Array.isArray(data.choices) || !data.choices.every(v => typeof v === "string" && v))
    || data.threads !== undefined && (!Array.isArray(data.threads) || !data.threads.every(r =>
      typeof r.id === "string" && typeof r.at === "number" && typeof r.label === "string")))
    throw new TypeError("Invalid command result");
  if (data.commands !== undefined) decodeCommands(data.commands);
  return data;
}

export function matches(commands: SlashCommand[], text: string) {
  if (!/^\/[\p{L}\p{N}_:-]*$/u.test(text)) return [];
  const query = text.slice(1).toLowerCase();
  const names = (c: SlashCommand) => [c.name, ...c.aliases];
  const rank = (c: SlashCommand) => names(c).includes(query) ? 0
    : names(c).some(name => name.startsWith(query)) ? 1 : 2;
  return commands.filter(c => rank(c) < 2 || c.description.toLowerCase().includes(query))
    .sort((a, b) => rank(a) - rank(b));
}

/** Same split as the server. A missing menu never falls back to sending a control to the model. */
export function commandOf(text: string, commands: SlashCommand[]) {
  const value = text.trim();
  if (!value.startsWith("/") || value.slice(1).split(/\s/, 1)[0].includes("/")) return null;
  const token = value.slice(1).split(/\s/, 1)[0].toLowerCase();
  const found = commands.find(c => c.name === token || c.aliases.includes(token));
  const name = found?.name ?? (token || "help");
  const arg = value.slice(1 + token.length).trim();
  const prompt = name === "goal" && !!arg && arg !== "clear" || found?.kind === "skill" || name === "init" && !arg ||
    name === "compact" && !(arg === "list" || arg === "show" || arg.startsWith("show "));
  return { name, arg, prompt };
}
