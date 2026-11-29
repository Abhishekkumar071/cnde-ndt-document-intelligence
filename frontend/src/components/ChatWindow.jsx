import { useEffect, useRef, useState } from "react";
import ChatMessage from "./ChatMessage.jsx";
import LoadingIndicator from "./LoadingIndicator.jsx";

const EXAMPLES = [
  "What ultrasonic testing methods are used for aerospace materials?",
  "What are the limitations of magnetic particle testing?",
  "What is a Level 3 NDI inspector allowed to do?",
  "What is the recommended frequency for eddy current testing of titanium?",
];

export default function ChatWindow({ messages, loading, onAsk, disabled }) {
  const [question, setQuestion] = useState("");
  const endRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, loading]);

  const submit = (text) => {
    const q = text.trim();
    if (!q || loading || disabled) return;
    onAsk(q);
    setQuestion("");
  };

  return (
    <section className="chat" aria-label="Chat">
      <div className="chat__messages">
        {messages.length === 0 && (
          <div className="empty">
            <h2>Ask a question about the NDT documents</h2>
            <p className="muted">
              Answers use only the indexed documents, cite the file and page, and are checked claim by
              claim. If the documents do not contain the answer, the assistant says so.
            </p>
            <div className="examples">
              {EXAMPLES.map((e) => (
                <button key={e} type="button" className="example" onClick={() => submit(e)} disabled={disabled}>
                  {e}
                </button>
              ))}
            </div>
          </div>
        )}
        {messages.map((m) => (
          <ChatMessage key={m.id} message={m} />
        ))}
        {loading && <LoadingIndicator text="Retrieving passages, generating and verifying the answer…" />}
        <div ref={endRef} />
      </div>

      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault();
          submit(question);
        }}
      >
        <textarea
          className="composer__input"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              submit(question);
            }
          }}
          placeholder={disabled ? "Upload a PDF to start asking questions" : "Ask about the NDT documents…"}
          rows={2}
          maxLength={2000}
          disabled={disabled}
          aria-label="Question"
        />
        <button type="submit" className="button button--primary" disabled={!question.trim() || loading || disabled}>
          Ask
        </button>
      </form>
    </section>
  );
}
