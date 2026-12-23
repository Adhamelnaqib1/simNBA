"use client";

import { useRef, useState } from "react";

import { abortError } from "@/lib/results/abort";
import type { Outcome } from "@/lib/results/types";
import { type Question, useAnswer } from "@/lib/results/useAnswer";

// A test page for the answer hook. Its engine answers only when a button does, so every step of
// the wiring (abort, key, latest ask, retry, enabled, previous) is exact. Its numbers are version
// numbers, not data, and the page is only in the e2e build.

type Key = "A" | "B";

interface Pending {
  key: Key;
  version: number;
  resolve: (outcome: Outcome<number>) => void;
  reject: (cause: unknown) => void;
}

function causeText(cause: unknown): string {
  return cause instanceof Error ? cause.message : String(cause);
}

export default function AnswerHookTestPage() {
  const [key, setKey] = useState<Key>("A");
  const [version, setVersion] = useState(1);
  const [asking, setAsking] = useState(true);
  const [log, setLog] = useState<string[]>([]);
  const pending = useRef<Pending[]>([]);

  const note = (line: string): void => setLog((prev) => [...prev, line]);

  // Asked by the hook. The question waits for a button, or is aborted with an AbortError.
  function askEngine(asked: Key, asVersion: number, signal: AbortSignal): Promise<Outcome<number>> {
    note(`asked ${asked} v${asVersion}`);
    return new Promise((resolve, reject) => {
      const entry: Pending = { key: asked, version: asVersion, resolve, reject };
      pending.current.push(entry);
      signal.addEventListener(
        "abort",
        () => {
          // A question that already answered is not aborted: only a waiting one is dropped.
          if (!pending.current.includes(entry)) return;
          pending.current = pending.current.filter((p) => p !== entry);
          note(`aborted ${asked} v${asVersion}`);
          reject(abortError());
        },
        { once: true },
      );
    });
  }

  const ask: Question<number> | null = asking
    ? (signal) => askEngine(key, version, signal)
    : null;
  const state = useAnswer(ask, key);
  const previous = state.status === "working" ? state.previous : null;

  function answerOldest(): void {
    const next = pending.current.shift();
    if (next === undefined) return;
    note(`answered ${next.key} v${next.version}`);
    next.resolve({ ok: true, value: next.version });
  }

  function problemOldest(): void {
    const next = pending.current.shift();
    if (next === undefined) return;
    note(`problem for ${next.key} v${next.version}`);
    next.resolve({ ok: false, problem: { kind: "incomplete" } });
  }

  function failOldest(): void {
    const next = pending.current.shift();
    if (next === undefined) return;
    next.reject(new Error("the engine broke"));
  }

  return (
    <>
      <h1>Answer hook test</h1>
      <p>Test page for the answer hook. Its engine answers only when a button does.</p>
      <p>
        Key {key}, asking {asking ? "on" : "off"}, version {version}
      </p>
      <div>
        <button type="button" onClick={() => setKey("A")}>
          Show key A
        </button>
        <button type="button" onClick={() => setKey("B")}>
          Show key B
        </button>
        <button type="button" onClick={() => setAsking((on) => !on)}>
          {asking ? "Turn asking off" : "Turn asking on"}
        </button>
        <button type="button" onClick={() => setVersion((v) => v + 1)}>
          New version
        </button>
        <button type="button" onClick={answerOldest}>
          Answer
        </button>
        <button type="button" onClick={problemOldest}>
          Problem
        </button>
        <button type="button" onClick={failOldest}>
          Fail
        </button>
      </div>
      <section data-testid="answer" data-status={state.status}>
        <p>Status: {state.status}</p>
        {state.status === "ready" && <p data-testid="value">{state.value}</p>}
        {state.status === "problem" && <p data-testid="problem">{state.problem.kind}</p>}
        {state.status === "failed" && (
          <>
            <p data-testid="cause">{causeText(state.cause)}</p>
            <button type="button" onClick={state.retry}>
              Retry
            </button>
          </>
        )}
      </section>
      <p data-testid="previous">
        {previous === null ? "Previous: none" : `Previous for key ${previous.key}: ${previous.value}`}
      </p>
      <ol data-testid="log">
        {log.map((line, i) => (
          <li key={i}>{line}</li>
        ))}
      </ol>
    </>
  );
}
