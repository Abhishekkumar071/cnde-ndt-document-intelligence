import { useRef, useState } from "react";
import { uploadDocument } from "../services/api.js";

/** Uploads one or more PDFs sequentially; each is extracted, chunked, embedded and indexed. */
export default function PDFUploader({ onUploaded }) {
  const inputRef = useRef(null);
  const [status, setStatus] = useState(null); // {kind: "info"|"ok"|"error", text}
  const [busy, setBusy] = useState(false);

  const handleFiles = async (files) => {
    const pdfs = [...files].filter((f) => f.name.toLowerCase().endsWith(".pdf"));
    if (!pdfs.length) {
      setStatus({ kind: "error", text: "Please choose PDF files." });
      return;
    }
    setBusy(true);
    const done = [];
    try {
      for (const [i, file] of pdfs.entries()) {
        setStatus({ kind: "info", text: `Indexing ${file.name} (${i + 1}/${pdfs.length})…` });
        const result = await uploadDocument(file);
        done.push(`${result.file_name}: ${result.chunk_count} chunks`);
      }
      setStatus({ kind: "ok", text: `Indexed ${done.join(", ")}` });
    } catch (err) {
      setStatus({ kind: "error", text: err.message });
    } finally {
      setBusy(false);
      if (inputRef.current) inputRef.current.value = "";
      onUploaded();
    }
  };

  return (
    <div className="uploader">
      <input
        ref={inputRef}
        type="file"
        accept="application/pdf,.pdf"
        multiple
        hidden
        onChange={(e) => handleFiles(e.target.files)}
      />
      <button type="button" className="button" onClick={() => inputRef.current?.click()} disabled={busy}>
        {busy ? "Indexing…" : "Upload PDF"}
      </button>
      {status && (
        <p className={`uploader__status uploader__status--${status.kind}`} role="status">
          {status.text}
        </p>
      )}
    </div>
  );
}
