import React from "react";
import { useParams } from "react-router-dom";
import { related, queryStream } from "../lib/api";
import { useApp } from "../store";

export default function InsightsPage(){
  const { fileId="" } = useParams();
  const { persona, job } = useApp();
  const [text, setText] = React.useState("");
  const [answer, setAnswer] = React.useState("");
  const [busy, setBusy] = React.useState(false);

  async function generate(){
    setBusy(true);
    setAnswer("");
    const seed = [persona, job].filter(Boolean).join(" — ");
    const q = seed || "Summarize the top key insights from these sections for a reader.";
    const rel = await related(q, "current", fileId, undefined, 8);
    const prompt = `Summarize for persona/job:\n${seed}\n\nUsing only these snippets:\n` +
      rel.results.map((r:any,i:number)=>`[${i+1}] ${r.snippet}`).join("\n");
    setText(prompt);
    const stop = queryStream(prompt, "current", fileId, 8, (tok)=> setAnswer(a=>a+tok));
    setTimeout(()=>{ stop(); setBusy(false); }, 7000);
  }

  return (
    <div className="card">
      <div className="h2">Insights</div>
      {!answer && (
        <>
          <div className="small">No insights yet — we’ll summarize your top sections for your persona and jobs.</div>
          <button className="btn mt" onClick={generate} disabled={busy}>{busy?"Generating…":"Generate insights"}</button>
        </>
      )}
      {!!answer && (
        <>
          <div className="row" style={{justifyContent:"flex-end"}}><button className="btn secondary" onClick={generate}>refresh</button></div>
          <div className="mt2">
            <div className="h2">Answer</div>
            <div className="card">{answer}</div>
          </div>
          <div className="mt2">
            <div className="h2">Prompt (debug)</div>
            <div className="code small">{text}</div>
          </div>
        </>
      )}
    </div>
  );
}
