/* Adapted from OpenMausBot by AgentLab. See third_party/openmausbot. */
// A turn the person stopped, or a client abort, is not a failure. Some
// providers still finish the turn by saying so in assistant text ("The
// request was cancelled by the client.") or by raising that sentence as
// runtime.error. Both are the whole message or nothing: a real error that
// merely mentions a cancellation stays an error.
const HARNESS_PREFIX = /^provider returned a(?: streaming)? completion error:\s*/i;

// Whole message, case-insensitive. Extra words after the sentence do not match.
const CLIENT_CANCEL = [
  /^context\s+canceled\.?$/i,
  /^(?:context\s+canceled)?\s*the\s+request\s+was\s+cancell?ed\s+by\s+the\s+client\.?$/i,
  /^(?:(?:the|this)\s+)?operation\s+was\s+aborted\.?$/i,
  /^(?:the\s+)?request\s+was\s+aborted\.?$/i,
  /^the\s+user\s+aborted\s+a\s+request\.?$/i,
];

/** The abort sentence when `text` is only a client abort, including the
 * harness wrapper around one (`provider returned a completion error: …`). */
export function clientCancellation(text: string): string | null {
  const body = text.trim().replace(HARNESS_PREFIX, "").trim();
  return body && CLIENT_CANCEL.some((pattern) => pattern.test(body)) ? body : null;
}

export function isClientCancellation(text: string): boolean {
  return clientCancellation(text) !== null;
}
