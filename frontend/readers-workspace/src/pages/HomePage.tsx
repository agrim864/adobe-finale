import React from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  upload,
  connectIngestWS,
  pdfMeta,
  listPageJsons,
  type IngestEvent,
} from "../lib/api";
import { useApp } from "../store";

export default function HomePage() {
  const { persona, job, setPersona, setJob, upsertFile, patchFile, files, order } =
    useApp();
  const nav = useNavigate();

  async function onUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const fs = e.target.files;
    if (!fs || fs.length === 0) return;

    const res = await upload(fs);
    for (const f of res.files) {
      const fileId = f.file_id;

      // seed/store the row
      upsertFile({
        fileId,
        filename: f.filename,
        cached: !!f.cached,
        progressPages: 0,
        status: "queued",
      });

      // open WS to track status
      const stop = connectIngestWS(fileId, async (msg: IngestEvent) => {
        if (msg.type === "start") patchFile(fileId, { status: "processing" });

        if (msg.type === "done") {
          patchFile(fileId, { status: "done" });

          // populate counts
          try {
            const meta = await pdfMeta(fileId);
            const pages = await listPageJsons(fileId);
            patchFile(fileId, {
              pageCount: meta.page_count,
              progressPages: pages.pages?.length || 0,
            });
          } catch {}
          // optional: close the WS once done
          stop();
        }

        if (msg.type === "error") {
          patchFile(fileId, {
            status: "error",
            error: (msg as Extract<IngestEvent, { type: "error" }>).detail || "error",
          });
          stop();
        }
      });

      // prime pageCount (especially for cached files)
      try {
        const meta = await pdfMeta(fileId);
        patchFile(fileId, { pageCount: meta.page_count });
      } catch {}
    }
  }

  const firstId = order[0];

  return (
    <div className="card">
      <div className="h2">Reader’s Workspace — Demo</div>

      <div className="grid2 mt">
        <div>
          <div className="h2">Persona</div>
          <input
            className="input"
            placeholder="e.g., Travel Planner"
            value={persona}
            onChange={(e) => setPersona(e.target.value)}
          />
        </div>
        <div>
          <div className="h2">Job</div>
          <input
            className="input"
            placeholder="e.g., Summarize transport tips"
            value={job}
            onChange={(e) => setJob(e.target.value)}
          />
        </div>
      </div>

      <div className="mt2">
        <div className="h2">Upload PDFs</div>
        <input
          className="input"
          type="file"
          multiple
          accept="application/pdf"
          onChange={onUpload}
        />
      </div>

      {order.length > 0 && (
        <>
          <div className="mt2">
            <table className="table">
              <thead>
                <tr>
                  <th>Name</th>
                  <th>Status</th>
                  <th>Pages</th>
                </tr>
              </thead>
              <tbody>
                {order.map((id) => {
                  const f = files[id];
                  return (
                    <tr key={id}>
                      <td className="mono">{f.filename}</td>
                      <td>
                        <span className="badge">{f.status}</span>
                      </td>
                      <td className="small">
                        {f.progressPages || 0}/{f.pageCount || "…"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="row mt">
            <Link to="/progress" className="btn secondary">
              Progress
            </Link>
            <button
              className="btn"
              disabled={!firstId || files[firstId]?.status !== "done"}
              onClick={() => nav(`/reader/${firstId}`)}
            >
              Open Reader
            </button>
          </div>
        </>
      )}
    </div>
  );
}
