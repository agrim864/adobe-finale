import React from "react";
import { useNavigate } from "react-router-dom";
import { upload, pdfMeta, openIngestWS, type IngestEvent } from "../lib/api";
import { useApp } from "../store";

export default function UploadPage() {
  const nav = useNavigate();
  const { upsertFile, patchFile, reset } = useApp();
  const [busy, setBusy] = React.useState(false);
  const [files, setFs] = React.useState<FileList | null>(null);

  async function onSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!files || !files.length) return;

    setBusy(true);
    reset();

    try {
      const resp = await upload(files);
      for (const f of resp.files) {
        // seed store
        upsertFile({
          fileId: f.file_id,
          filename: f.filename,
          cached: f.cached,
          status: "queued",
          progressPages: 0,
        });

        // attach WS for status
        const stop = openIngestWS(f.file_id, (ev: IngestEvent) => {
          if (ev.type === "queued") patchFile(f.file_id, { status: "queued" });
          else if (ev.type === "start")
            patchFile(f.file_id, { status: "processing" });
          else if (ev.type === "done") {
            patchFile(f.file_id, { status: "done" });
            stop();
          } else if (ev.type === "error") {
            patchFile(f.file_id, {
              status: "error",
              error: ev.detail,
            });
            stop();
          }
        });

        // fetch meta (for page count)
        pdfMeta(f.file_id)
          .then((m) => patchFile(f.file_id, { pageCount: m.page_count }))
          .catch(() => {});

        // optional: stop WS after 2 minutes to conserve sockets
        setTimeout(stop, 120000);
      }
      nav("/progress");
    } catch (err: any) {
      alert(err?.message || String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="card">
      <div className="h2">Upload PDFs</div>
      <form onSubmit={onSubmit} className="mt">
        <input
          className="input"
          type="file"
          accept="application/pdf"
          multiple
          onChange={(e) => setFs(e.target.files)}
        />
        <div className="row mt">
          <button className="btn" disabled={busy || !files?.length}>
            {busy ? "Uploading…" : "Upload & Ingest"}
          </button>
        </div>
      </form>
      <div className="small mt">
        We’ll start ingest immediately and update the Progress page.
      </div>
    </div>
  );
}
