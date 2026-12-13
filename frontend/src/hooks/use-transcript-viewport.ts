/* Adapted from OpenMausBot. */
import { useLayoutEffect, useRef, useState } from "react";
import { FOLLOWING, topRow, rowScrollTop, transitionTranscriptFollow, wantsJumpToLatest } from "@/lib/transcript-follow";

export function useTranscriptViewport() {
  const scroller = useRef<HTMLDivElement>(null);
  const transcript = useRef<HTMLDivElement>(null);
  const anchor = useRef<ReturnType<typeof topRow>>(null);
  const follow = useRef(FOLLOWING);
  const [jump, setJump] = useState(false);

  function remember() {
    anchor.current = topRow(scroller.current!, transcript.current!);
    follow.current = { mode: "released", atEnd: false };
  }

  useLayoutEffect(() => {
    const before = anchor.current;
    if (!before) return;
    anchor.current = null;
    const target = rowScrollTop(scroller.current!, transcript.current!, before.rowId, before.offsetWithinRow);
    if (target !== undefined) scroller.current!.scrollTop = target;
  });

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
  return { scroller, transcript, onScroll, jump, latest, remember };
}
