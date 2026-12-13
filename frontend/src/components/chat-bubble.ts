/* Adapted from OpenMausBot by AgentLab. See third_party/openmausbot. */
/** Simple mode's message text: 15/22, the size whose cap height matches the design. */
export const SIMPLE_BUBBLE_TEXT = "text-[15px] leading-[22px]";

const SIMPLE_BUBBLE_SHAPE = `min-w-9 rounded-[18px] px-3 py-[7px] ${SIMPLE_BUBBLE_TEXT}`;

/** A bot's bubble finish on a light ground: a top-lit sheen and a 0.5px inset line of ink (styles.css, DESIGN §8). */
export const BOT_BUBBLE_FINISH = "bubble-finish";

/** Simple mode's bot bubble: the one surface tone, finished. */
export const SIMPLE_BOT_BUBBLE = `${SIMPLE_BUBBLE_SHAPE} bg-card ${BOT_BUBBLE_FINISH} text-ink`;

/** Simple mode's own bubble; the bot's colour, when on, comes from its inline style. */
export const SIMPLE_USER_BUBBLE = `${SIMPLE_BUBBLE_SHAPE} bg-bubble-user font-normal`;

/** At most 560 wide, 80% of the column, and 82px short of it (96% and 12px short on a phone), so a reply never meets the far edge. */
export const SIMPLE_BUBBLE_MAX = "max-w-[min(var(--chat-bubble-max),var(--chat-bubble-pct),calc(100%-var(--chat-bubble-inset,82px)))]";
