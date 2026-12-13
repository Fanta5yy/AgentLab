import { it, expect } from "vitest";
import { commandOf, matches, decodeCommands, decodeResult } from "./composer-commands";

const menu = decodeCommands([
  { name: "clear", kind: "builtin", description: "新会话", aliases: ["new"] },
  { name: "read:file", kind: "skill", description: "读文件", aliases: [] },
  { name: "context", kind: "builtin", description: "上下文", aliases: [] },
]);

it("completes only commands and aliases at the beginning", () => {
  expect(matches(menu, "/c").map(c => c.name)).toEqual(["clear", "context"]);
  expect(matches(menu, "/上")[0].name).toBe("context");
  expect(matches(menu, "/read:")[0].name).toBe("read:file");
  expect(matches(menu, "/new")[0].name).toBe("clear");
  expect(matches(menu, "/clear ")).toEqual([]);
  expect(matches(menu, "read /c")).toEqual([]);
});

it("reserves slash controls when the catalog has not arrived and supports literal paths", () => {
  expect(commandOf(" /NEW ", menu)?.name).toBe("clear");
  expect(commandOf("/unknown token", [])?.prompt).toBe(false);
  expect(commandOf("/status", [])?.prompt).toBe(false);
  expect(commandOf("/read:file foo", menu)?.prompt).toBe(true);
  expect(commandOf("/compact show latest", menu)?.prompt).toBe(false);
  expect(commandOf("/compact 重点", menu)?.prompt).toBe(true);
  expect(commandOf("/goal", menu)?.prompt).toBe(false);
  expect(commandOf("/goal clear", menu)?.prompt).toBe(false);
  expect(commandOf("/goal run", menu)?.prompt).toBe(true);
  expect(commandOf("/init", menu)?.prompt).toBe(true);
  for (const s of ["//new", "/tmp/example.md", "hi /clear", "`/new`"]) expect(commandOf(s, menu)).toBeNull();
});

it("checks result and menu contracts", () => {
  expect(decodeResult({ text: "test", choices: ["auto", "low"] }).choices).toEqual(["auto", "low"]);
  expect(() => decodeResult({ text: "test", choices: [3 as never] })).toThrow();
  expect(() => decodeResult({ text: "test", threads: [{ at: 0 } as never] })).toThrow();
  expect(() => decodeCommands([{ name: "test", kind: "skill" }])).toThrow();
});
