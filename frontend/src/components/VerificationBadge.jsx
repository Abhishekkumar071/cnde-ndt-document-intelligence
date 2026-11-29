const VARIANTS = {
  Supported: { className: "badge badge--supported", icon: "✓", text: "Supported" },
  "Not fully supported": { className: "badge badge--partial", icon: "!", text: "Not fully supported" },
  not_found: { className: "badge badge--neutral", icon: "∅", text: "Not found in documents" },
};

/** Status pill: the verification label for answers, or "Not found" for declined questions. */
export default function VerificationBadge({ label }) {
  const v = VARIANTS[label] ?? VARIANTS["Not fully supported"];
  return (
    <span className={v.className}>
      <span aria-hidden="true">{v.icon}</span> {v.text}
    </span>
  );
}
