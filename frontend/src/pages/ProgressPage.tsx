// src/pages/ProgressPage.tsx
import React from "react";
import { useApp } from "../store";
import { useNavigate, Link } from "react-router-dom";
import { listPageJsons } from "../lib/api";

export default function ProgressPage() {
  const { files, order, patchFile } = useApp();
  const nav = useNavigate();

  React.useEffect(()=>{
    const t = setInterval(()=>{
      order.forEach(async (id)=>{
        try{
          const { pages } = await listPageJsons(id);
          const f = files[id];
          if (f && pages?.length && f.pageCount) {
            patchFile(id, { progressPages: pages.length });
          }
        }catch{}
      })
    }, 1200);
    return ()=>clearInterval(t);
  }, [order, files, patchFile]);

  const anyDone = order.some(id => files[id]?.status === "done");

  return (
    <div className="card">
      <div className="h2">Progress</div>
      <table className="table">
        <thead>
          <tr><th>Name</th><th>Pages</th><th>Size</th><th>Status</th></tr>
        </thead>
        <tbody>
          {order.map(id=>{
            const f = files[id];
            const pages = f.pageCount ? `${f.progressPages}/${f.pageCount}` : "…";
            return (
              <tr key={id}>
                <td className="mono">{f.filename}</td>
                <td>{pages}</td>
                <td className="small">—</td>
                <td>
                  {f.status === "queued" && <span className="badge">Queued</span>}
                  {f.status === "processing" && <span className="badge">Processing…</span>}
                  {f.status === "done" && <span className="badge">Ready</span>}
                  {f.status === "error" && <span className="badge" style={{background:"#ffdede"}}>{f.error||"Error"}</span>}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>

      <div className="row mt">
        <button className="btn secondary" onClick={()=>nav("/")}>Back</button>
        <Link to={anyDone ? `/reader/${order[0]}` : "#"} className="btn" onClick={(e)=>{ if(!anyDone) e.preventDefault(); }}>
          Open Reader’s Workspace
        </Link>
      </div>
    </div>
  );
}
