/** 仅由 Vite 开发入口 preview.html 加载，不接入网络。 */
import { mount } from "./App";
import { createWorkspace } from "./state/workspace";
import { noteLiveReplyMessage } from "./state/live-reply";
import type { Bot, Group, Message } from "./state/store";
import { locale } from "./lib/i18n";
import en from "./locales/preview.en.json";
import zh from "./locales/preview.zh.json";

const sample = locale === "zh" ? zh : en;

const engineer: Bot = {
  id: "lin", name: "Lin", threadId: "lin-direct", color: "teal", description: sample["role.engineer"], messages: [],
};
const reviewer: Bot = {
  id: "echo", name: "Echo", threadId: "echo-direct", color: "purple", description: sample["role.reviewer"], messages: [],
};
const planner: Bot = {
  id: "atlas", name: "Atlas", threadId: "atlas-direct", color: "blue", description: sample["role.planner"], messages: [],
};
let seq = 0;
function line(text: string, bot?: Bot, kind: Message["kind"] = "text"): Message {
  return {
    id: "sample-" + ++seq, kind, text, role: bot ? "bot" : "user", at: Date.now(),
    from: bot && { botId: bot.id, name: bot.name, color: bot.color },
  };
}
const room: Group = {
  id: "review", threadId: "review-1", name: sample["sample.room"],
  memberIds: [planner.id, engineer.id, reviewer.id],
  messages: [
    line(sample["sample.question"]),
    line(sample["sample.plan"], planner),
    line(sample["sample.health"], engineer, "activity"),
    line(sample["sample.code"], engineer),
    line(sample["sample.review"], reviewer),
  ],
};
const design: Group = {
  id: "design", threadId: "design-1", name: sample["sample.design"], memberIds: [planner.id, reviewer.id],
  messages: [line(sample["sample.layout"]), line(sample["sample.layoutReply"], planner)],
};
planner.messages = [line(sample["sample.priority"]), line(sample["sample.priorityReply"], planner)];
engineer.messages = [line(sample["sample.command"]), line(sample["sample.commandReply"], engineer)];
reviewer.messages = [line(sample["sample.check"]), line("uv run --extra dev --extra server pytest tests/server -q", reviewer, "approval")];

const last = room.messages.pop()!;
const store = createWorkspace({
  bots: [planner, engineer, reviewer], groups: [room, design], selectedId: room.id, connection: "preview",
});
mount(store);

// 回放样例的最后一条，既不请求模型也不把预览发送到服务端。
const base = { threadId: room.threadId, itemId: last.id, botId: reviewer.id, turnId: "preview" };
let offset = 0;
const timer = window.setInterval(() => {
  if (offset < last.text.length) {
    const delta = last.text.slice(offset, offset + 4);
    offset += delta.length;
    store.enqueueFrame({ ...base, type: "content.delta", eventId: "e" + offset, streamKind: "assistant_text", delta });
    return;
  }
  clearInterval(timer);
  store.enqueueFrame({ ...base, type: "item.completed", eventId: "end", itemType: "assistant_text", text: last.text }, true);
  const message = { ...last, itemId: last.id, turnId: base.turnId };
  noteLiveReplyMessage(room.threadId, message);
  store.dispatch({ type: "previewMessage", threadId: room.threadId, message });
}, 65);
if (import.meta.hot) import.meta.hot.dispose(() => clearInterval(timer));
