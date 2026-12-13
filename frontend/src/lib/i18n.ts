import en from "@/locales/en.json";
import zh from "@/locales/zh.json";

export type Locale = "zh" | "en";
export const locale: Locale = localStorageLanguage();

function localStorageLanguage(): Locale {
  if (typeof window === "undefined") return "zh";
  try { return localStorage.getItem("agentlab.language") === "en" ? "en" : "zh"; }
  catch { return "zh"; }
}

export function t(key: keyof typeof zh, args: Record<string, string | number> = {}): string {
  return (locale === "zh" ? zh : en)[key].replace(/\{(\w+)\}/g, (_, k: string) => String(args[k] ?? ""));
}
