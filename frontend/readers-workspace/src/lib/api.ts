const BASE = import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000";

/* ----------------------------- Types ----------------------------- */

export type UploadResponse = {
  files: { file_id: string; cached: boolean; filename: string; ws: string }[];
};

export type IngestEvent =
  | { type: "hello"; file_id: string }
  | { type: "queued"; priority: number }
  | { type: "start" }
  | { type: "page_extracted"; page: number }
  | { type: "page_preview"; page: number }
  | { type: "page_preview_error"; page: number; detail: string }
  | { type: "embedded"; chunks: number }
  | { type: "done_hot" }
  | { type: "warm_error"; detail: string }
  | { type: "done" }
  | { type: "error"; detail: string };

/* ------------------------- PDF Read APIs ------------------------- */

export async function pdfMeta(fileId: string) {
  const r = await fetch(`${BASE}/api/pdf/${fileId}/meta`);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export function pageImageURL(fileId: string, page: number) {
  return `${BASE}/api/pdf/${fileId}/page/${page}/image`;
}

export async function pageSpans(fileId: string, page: number) {
  const r = await fetch(`${BASE}/api/pdf/${fileId}/page/${page}/spans`);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export async function listPageJsons(fileId: string) {
  const r = await fetch(`${BASE}/api/doc/${fileId}/pages`);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

/* ------------------- Upload + ingest progress -------------------- */

export async function upload(files: FileList | File[]) {
  const fd = new FormData();
  const arr = Array.isArray(files) ? files : Array.from(files);
  for (const f of arr) fd.append("files", f);
  const r = await fetch(`${BASE}/api/upload`, { method: "POST", body: fd });
  if (!r.ok) throw new Error(await r.text());
  return r.json() as Promise<UploadResponse>;
}

/** Open the ingest WS and deliver typed events. Returns `stop()` */
export function connectIngestWS(
  fileId: string,
  onMsg: (ev: IngestEvent) => void
): () => void {
  const wsURL = `${BASE.replace("http", "ws")}/api/ws/ingest?file_id=${fileId}`;
  const ws = new WebSocket(wsURL);

  ws.onmessage = (e: MessageEvent) => {
    try {
      const data = JSON.parse(String(e.data)) as IngestEvent;
      onMsg(data);
    } catch {
      /* ignore malformed frames */
    }
  };

  return () => {
    try {
      ws.close(1000, "client done");
    } catch {}
  };
}

// Back-compat alias if other files import this name
export { connectIngestWS as openIngestWS };

/* --------------------------- Retrieval --------------------------- */

export async function related(
  text: string,
  scope: "current" | "all",
  doc?: string,
  page?: number,
  k = 8
) {
  const body: Record<string, unknown> = { text, scope, k };
  if (scope === "current") body.doc = doc;
  if (page != null) body.page = page;

  const r = await fetch(`${BASE}/api/related`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export function queryStream(
  query_text: string,
  scope: "current" | "all",
  doc: string | undefined,
  top_k: number,
  onToken: (t: string) => void
) {
  const ac = new AbortController();
  const body: Record<string, unknown> = { query_text, scope, top_k, stream: true };
  if (scope === "current") body.doc = doc;

  (async () => {
    const r = await fetch(`${BASE}/api/query`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
      },
      body: JSON.stringify(body),
      signal: ac.signal,
    });
    if (!r.ok || !r.body) {
      try {
        onToken(await r.text());
      } catch {}
      return;
    }

    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });

      let idx: number;
      while ((idx = buf.indexOf("\n\n")) >= 0) {
        const chunk = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        const line = chunk.split("\n").find((l) => l.startsWith("data:"));
        if (!line) continue;
        const json = line.slice(5).trim();
        try {
          const obj = JSON.parse(json);
          if (obj.token) onToken(obj.token);
        } catch {}
      }
    }
  })().catch(() => {});

  return () => ac.abort();
}
