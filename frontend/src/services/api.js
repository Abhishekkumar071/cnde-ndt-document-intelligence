// Thin client for the FastAPI backend. Every function returns parsed JSON or throws an
// Error whose message is suitable for showing to the user.

const BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(`${BASE}${path}`, options);
  } catch {
    throw new Error("Cannot reach the backend. Is FastAPI running on port 8000?");
  }
  if (response.status === 204) return null;

  const body = await response.json().catch(() => null);
  if (!response.ok) {
    // Backend errors are {error: {code, message}}; FastAPI validation errors are {detail: ...}.
    const message =
      body?.error?.message ||
      (Array.isArray(body?.detail) ? body.detail.map((d) => d.msg).join("; ") : body?.detail) ||
      `Request failed (HTTP ${response.status})`;
    throw new Error(message);
  }
  return body;
}

export const getHealth = () => request("/api/health");

export const listDocuments = () => request("/api/documents");

export function uploadDocument(file) {
  const form = new FormData();
  form.append("file", file);
  return request("/api/documents", { method: "POST", body: form });
}

export const deleteDocument = (docId) =>
  request(`/api/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });

export const askQuestion = (question, topK) =>
  request("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(topK ? { question, top_k: topK } : { question }),
  });

/** URL that opens the original PDF at a page (browsers' PDF viewers honour #page=N). */
export const documentPageUrl = (docId, page) =>
  `${BASE}/api/documents/${encodeURIComponent(docId)}/file#page=${page}`;
