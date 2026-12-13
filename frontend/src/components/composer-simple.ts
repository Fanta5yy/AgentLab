/* Adapted from OpenMausBot by AgentLab. See third_party/openmausbot. */
import { ELEVATED_COMPOSER } from "./elevated";

/** Simple mode's composer pill on a wider screen: the field, the mic and the round button in one shell. */
export const SIMPLE_COMPOSER = `${ELEVATED_COMPOSER} p-2 hover:ring-ink/[0.22] focus-within:ring-ink/[0.22] [transition:border-radius_300ms,box-shadow_150ms]`;
