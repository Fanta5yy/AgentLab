/* Adapted from OpenMausBot by AgentLab. See third_party/openmausbot. */
export const SIDEBAR_WIDTH_KEY = "agentlab.sidebarWidth";
export const SIMPLE_SIDEBAR_WIDTH_KEY = "agentlab.sidebarWidth.simple";
export const SIDEBAR_MIN_WIDTH = 240;

export function clampSidebarWidth(width: number, viewportWidth: number, max = 480): number {
  return Math.max(SIDEBAR_MIN_WIDTH, Math.min(max, viewportWidth - 320, Math.round(width)));
}

export function loadSidebarWidth(storage?: Pick<Storage, "getItem"> | null, key = SIDEBAR_WIDTH_KEY): number | null {
  try {
    const target = storage === undefined ? (globalThis.localStorage ?? null) : storage;
    const raw = target?.getItem(key);
    if (raw === null || raw === undefined || !/^\d+$/.test(raw)) return null;
    const width = Number(raw);
    return width >= SIDEBAR_MIN_WIDTH && width <= 480 ? width : null;
  } catch {
    return null;
  }
}

export function saveSidebarWidth(width: number, storage?: Pick<Storage, "setItem"> | null, key = SIDEBAR_WIDTH_KEY): void {
  try {
    const target = storage === undefined ? (globalThis.localStorage ?? null) : storage;
    target?.setItem(key, String(width));
  } catch {
  }
}
