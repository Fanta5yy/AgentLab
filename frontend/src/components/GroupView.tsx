import { useMemo } from "react";
import type { Bot, Group } from "@/state/store";
import { ChatView, type ViewProps } from "./ChatView";

export function GroupView({ group, bots, ...props }: ViewProps & { group: Group; bots: Bot[] }) {
  const members = useMemo(() => bots.filter(bot => group.memberIds.includes(bot.id)), [bots, group.memberIds]);
  return <ChatView {...props} chat={group} members={members} />;
}
