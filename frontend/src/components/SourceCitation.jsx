import { documentPageUrl } from "../services/api.js";

/** One cited source: label, file, page, similarity, the exact excerpt, and a link to the page. */
export default function SourceCitation({ source, anchorId, highlighted }) {
  return (
    <article id={anchorId} className={`source${highlighted ? " source--highlighted" : ""}`}>
      <header className="source__header">
        <span className="chip chip--static">{source.label}</span>
        <span className="source__file" title={source.file_name}>
          {source.file_name}
        </span>
        <span className="source__page">p. {source.page_number}</span>
      </header>
      <blockquote className="source__excerpt">{source.excerpt}</blockquote>
      <footer className="source__footer">
        <span>similarity {source.similarity.toFixed(3)}</span>
        <a href={documentPageUrl(source.doc_id, source.page_number)} target="_blank" rel="noreferrer">
          Open page {source.page_number} ↗
        </a>
      </footer>
    </article>
  );
}
