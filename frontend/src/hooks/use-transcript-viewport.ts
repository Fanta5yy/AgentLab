/* Adapted from OpenMausBot. The initial client has no history pagination. */
import { useLayoutEffect, useRef, useState } from "react";
import { FOLLOWING, transitionTranscriptFollow, wantsJumpToLatest } from "@/lib/transcript-follow";

export function useTranscriptViewport() {
  const scroller = useRef<HTMLDivElement>(null);
  const transcript = useRef<HTMLDivElement>(null);
  const follow = useRef(FOLLOWING);
  const [jump, setJump] = useState(false);

  function latest() {
    follow.current = FOLLOWING;
    setJump(false);
    if (scroller.current) scroller.current.scrollTop = scroller.current.scrollHeight;
  }

  useLayoutEffect(() => {
    const view = scroller.current!;
    const observer = new ResizeObserver(() => {
      if (follow.current.mode === "following") view.scrollTop = view.scrollHeight;
    });
    observer.observe(transcript.current!);
    observer.observe(view);
    latest();
    return () => observer.disconnect();
  }, []);

  function onScroll() {
    const view = scroller.current!;
    const atEnd = view.scrollHeight - view.clientHeight - view.scrollTop < 12;
    if (!atEnd) follow.current = transitionTranscriptFollow(follow.current, { type: "navigated" });
    follow.current = transitionTranscriptFollow(follow.current, { type: atEnd ? "reachedEnd" : "leftEnd" });
    setJump(wantsJumpToLatest(follow.current));
  }
  return { scroller, transcript, onScroll, jump, latest };
}
