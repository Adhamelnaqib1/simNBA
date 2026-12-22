/** The error a question rejects with once its signal has aborted. */
export function abortError(): DOMException {
  return new DOMException("The question was dropped.", "AbortError");
}

/**
 * True for an AbortError. Checked by name, because an abort error from another realm (or a
 * polyfill) may not be an `instanceof` the local DOMException.
 */
export function isAbortError(cause: unknown): boolean {
  return (
    typeof cause === "object" && cause !== null && "name" in cause && cause.name === "AbortError"
  );
}
