/** The error a question rejects with once its signal has aborted. */
export function abortError(): DOMException {
  return new DOMException("The question was dropped.", "AbortError");
}
