import { createAppStore } from "./app-store";
import { initialState, reducer, type Action, type AppState } from "./store";
import { noteLiveReplyEvent } from "./live-reply";
import type { RuntimeEvent } from "../../shared/runtime-events";

export function createWorkspace(initial: AppState = initialState) {
  const store = createAppStore<AppState, Action, RuntimeEvent>(reducer, initial);
  store.handleFrames(noteLiveReplyEvent);
  return store;
}

export type Workspace = ReturnType<typeof createWorkspace>;
