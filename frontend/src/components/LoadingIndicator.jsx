export default function LoadingIndicator({ text = "Working…" }) {
  return (
    <div className="loading" role="status" aria-live="polite">
      <span className="loading__dots" aria-hidden="true">
        <span />
        <span />
        <span />
      </span>
      {text}
    </div>
  );
}
