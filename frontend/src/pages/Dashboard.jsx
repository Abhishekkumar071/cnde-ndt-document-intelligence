import { useCallback, useEffect, useState } from "react";
import ChatWindow from "../components/ChatWindow.jsx";
import DocumentList from "../components/DocumentList.jsx";
import PDFUploader from "../components/PDFUploader.jsx";
import { askQuestion, deleteDocument, getHealth, listDocuments } from "../services/api.js";

let nextId = 0;
const newId = () => `m${++nextId}`;

export default function Dashboard() {
  const [health, setHealth] = useState(null);
  const [backendError, setBackendError] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [totalChunks, setTotalChunks] = useState(0);
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);

  const refreshDocuments = useCallback(async () => {
    try {
      const data = await listDocuments();
      setDocuments(data.documents);
      setTotalChunks(data.total_chunks);
    } catch (err) {
      setBackendError(err.message);
    }
  }, []);

  useEffect(() => {
    getHealth()
      .then((h) => {
        setHealth(h);
        setBackendError(null);
      })
      .catch((err) => setBackendError(err.message));
    refreshDocuments();
  }, [refreshDocuments]);

  const ask = async (question) => {
    setMessages((m) => [...m, { id: newId(), role: "user", text: question }]);
    setLoading(true);
    try {
      const response = await askQuestion(question);
      setMessages((m) => [...m, { id: newId(), role: "assistant", response }]);
    } catch (err) {
      setMessages((m) => [...m, { id: newId(), role: "assistant", error: err.message }]);
    } finally {
      setLoading(false);
    }
  };

  const remove = async (docId) => {
    try {
      await deleteDocument(docId);
    } catch (err) {
      setBackendError(err.message);
    }
    refreshDocuments();
  };

  return (
    <div className="layout">
      <header className="topbar">
        <div>
          <h1 className="topbar__title">NDT Document Assistant</h1>
          <p className="topbar__subtitle">Grounded answers with page-level citations and claim verification</p>
        </div>
        <div className="topbar__status">
          {backendError ? (
            <span className="status status--down">Backend unavailable</span>
          ) : health ? (
            <>
              <span className={`status ${health.llm_configured ? "status--up" : "status--warn"}`}>
                {health.llm_configured ? health.llm_model : "LLM key missing"}
              </span>
              <span className="status status--neutral">{health.embedding_model.split("/").pop()}</span>
              <span className="status status--neutral">top-k {health.top_k}</span>
            </>
          ) : null}
        </div>
      </header>

      {backendError && (
        <div className="banner" role="alert">
          {backendError}
        </div>
      )}

      <div className="main">
        <aside className="sidebar" aria-label="Documents">
          <div className="sidebar__header">
            <h2 className="section-title">Documents</h2>
            <span className="muted">{totalChunks} chunks</span>
          </div>
          <PDFUploader onUploaded={refreshDocuments} />
          <DocumentList documents={documents} onDelete={remove} />
        </aside>

        <ChatWindow messages={messages} loading={loading} onAsk={ask} disabled={!documents.length} />
      </div>
    </div>
  );
}
