import { documentPageUrl } from "../services/api.js";

export default function DocumentList({ documents, onDelete }) {
  if (!documents.length) {
    return <p className="muted">No documents indexed yet.</p>;
  }
  return (
    <ul className="doclist">
      {documents.map((d) => (
        <li key={d.doc_id} className="doclist__item">
          <a className="doclist__name" href={documentPageUrl(d.doc_id, 1)} target="_blank" rel="noreferrer" title={d.file_name}>
            {d.file_name}
          </a>
          <div className="doclist__meta">
            {d.pages_indexed.length} pages · {d.chunk_count} chunks
            <button
              type="button"
              className="link-button"
              onClick={() => {
                if (window.confirm(`Remove ${d.file_name} from the index?`)) onDelete(d.doc_id);
              }}
            >
              Remove
            </button>
          </div>
        </li>
      ))}
    </ul>
  );
}
