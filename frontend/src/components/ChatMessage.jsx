import { useState } from "react";
import SourceCitation from "./SourceCitation.jsx";
import VerificationBadge from "./VerificationBadge.jsx";

const CITATION = /(\[S\d+\])/g;

function ms(value) {
  if (value == null) return null;
  return value >= 1000 ? `${(value / 1000).toFixed(1)} s` : `${Math.round(value)} ms`;
}

/** Answer text with [S#] markers rendered as buttons that jump to the matching source card. */
function AnswerText({ text, onCite }) {
  return (
    <p className="answer__text">
      {text.split(CITATION).map((part, i) => {
        const match = part.match(/^\[(S\d+)\]$/);
        return match ? (
          <button key={i} type="button" className="chip" onClick={() => onCite(match[1])}>
            {match[1]}
          </button>
        ) : (
          <span key={i}>{part}</span>
        );
      })}
    </p>
  );
}

function DeclineExplanation({ response }) {
  if (response.decline_reason === "low_retrieval_similarity") {
    const best = response.best_similarity;
    return (
      <p className="muted">
        No passage was similar enough to the question
        {best != null && ` (best similarity ${best.toFixed(3)} is below the threshold)`}, so the LLM was
        not called.
      </p>
    );
  }
  return (
    <p className="muted">
      Related passages were retrieved, but the model found that they do not contain the answer, so it
      declined instead of guessing.
    </p>
  );
}

function VerificationDetails({ verification }) {
  return (
    <details className="details">
      <summary>
        Verification: {verification.supported_claims}/{verification.total_claims} claims supported
      </summary>
      <p className="muted">{verification.reason}</p>
      {verification.error && <p className="error-text">Verifier error: {verification.error}</p>}
      <ul className="claims">
        {verification.claims.map((c, i) => (
          <li key={i} className={c.supported ? "claim claim--ok" : "claim claim--bad"}>
            <span className="claim__icon" aria-label={c.supported ? "supported" : "not supported"}>
              {c.supported ? "✓" : "✗"}
            </span>
            <div>
              <div>{c.claim}</div>
              {c.evidence && (
                <div className="claim__evidence">
                  {c.source_label && <strong>{c.source_label}: </strong>}“{c.evidence}”
                </div>
              )}
              {c.note && <div className="claim__note">{c.note}</div>}
            </div>
          </li>
        ))}
      </ul>
    </details>
  );
}

function RetrievedPassages({ chunks, title }) {
  if (!chunks?.length) return null;
  return (
    <details className="details">
      <summary>
        {title} ({chunks.length})
      </summary>
      <ol className="retrieved">
        {chunks.map((c) => (
          <li key={c.chunk_id}>
            <div className="retrieved__meta">
              S{c.rank} · {c.file_name} · p. {c.page_number} · similarity {c.similarity.toFixed(3)}
            </div>
            <div className="retrieved__text">{c.text}</div>
          </li>
        ))}
      </ol>
    </details>
  );
}

function AssistantMessage({ id, response }) {
  const [highlighted, setHighlighted] = useState(null);
  const answered = response.status === "answered";
  const t = response.timings;

  const cite = (label) => {
    setHighlighted(label);
    document.getElementById(`${id}-${label}`)?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  };

  const meta = [
    response.model,
    `retrieval ${ms(t.retrieval_ms)}`,
    t.generation_ms != null && `generation ${ms(t.generation_ms)}`,
    t.verification_ms != null && `verification ${ms(t.verification_ms)}`,
    `total ${ms(t.total_ms)}`,
  ].filter(Boolean);

  return (
    <div className="message message--assistant">
      <div className="answer">
        <div className="answer__status">
          <VerificationBadge label={answered ? response.verification?.label : "not_found"} />
        </div>

        {answered ? (
          <AnswerText text={response.answer} onCite={cite} />
        ) : (
          <>
            <p className="answer__text">{response.answer}</p>
            <DeclineExplanation response={response} />
          </>
        )}

        {response.warnings?.length > 0 && (
          <ul className="warnings">
            {response.warnings.map((w, i) => (
              <li key={i}>{w}</li>
            ))}
          </ul>
        )}

        {answered && response.sources.length > 0 && (
          <section className="sources" aria-label="Sources">
            <h3 className="section-title">Sources</h3>
            {response.sources.map((s) => (
              <SourceCitation
                key={s.label}
                source={s}
                anchorId={`${id}-${s.label}`}
                highlighted={highlighted === s.label}
              />
            ))}
          </section>
        )}

        {answered && response.verification && <VerificationDetails verification={response.verification} />}
        <RetrievedPassages
          chunks={response.retrieved}
          title={answered ? "All retrieved passages" : "Closest passages found"}
        />

        <div className="answer__meta">{meta.join(" · ")}</div>
      </div>
    </div>
  );
}

export default function ChatMessage({ message }) {
  if (message.role === "user") {
    return (
      <div className="message message--user">
        <div className="bubble">{message.text}</div>
      </div>
    );
  }
  if (message.error) {
    return (
      <div className="message message--assistant">
        <div className="answer answer--error">
          <strong>Request failed.</strong> {message.error}
        </div>
      </div>
    );
  }
  return <AssistantMessage id={message.id} response={message.response} />;
}
