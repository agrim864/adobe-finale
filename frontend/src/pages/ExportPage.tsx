import React from "react";
import { useParams } from "react-router-dom";
import { pageSpans, pageImageURL, pdfMeta } from "../lib/api";
import JSZip from "jszip";
import { jsPDF } from "jspdf";

export default function ExportPage(){
  const { fileId="" } = useParams();
  const [withBoxes, setWithBoxes] = React.useState(true);
  const [whole, setWhole] = React.useState(true);
  const [includeLabels, setIncludeLabels] = React.useState(true);
  const [includeConf, setIncludeConf] = React.useState(false);
  const [fmt, setFmt] = React.useState<"PDF"|"PNG">("PDF");
  const [busy, setBusy] = React.useState(false);
  const [pageCount, setPageCount] = React.useState(1);

  React.useEffect(()=>{ (async()=>{ const m = await pdfMeta(fileId); setPageCount(m.page_count||1); })(); },[fileId]);

  async function drawOne(page:number): Promise<HTMLCanvasElement> {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.src = pageImageURL(fileId, page);
    await img.decode();

    const spans = await pageSpans(fileId, page);
    const boxes = spans.spans.filter((s:any) => s.heading_level != null);

    const c = document.createElement("canvas");
    c.width = img.naturalWidth; c.height = img.naturalHeight;
    const g = c.getContext("2d")!;
    g.drawImage(img, 0, 0);
    if (withBoxes) {
      const sx = img.naturalWidth / spans.width;
      const sy = img.naturalHeight / spans.height;
      g.lineWidth = 2;
      boxes.forEach((b:any)=>{
        const [x0,y0,x1,y1] = b.bbox;
        const lvl = b.heading_level||1;
        g.strokeStyle = lvl===1? "#e41e2b" : (lvl===2?"#1f6feb":"#2da44e");
        g.fillStyle   = lvl===1? "#e41e2b18": (lvl===2?"#1f6feb14":"#2da44e14");
        const x = x0*sx, y=y0*sy, w=(x1-x0)*sx, h=(y1-y0)*sy;
        g.fillRect(x,y,w,h);
        g.strokeRect(x,y,w,h);
        if (includeLabels) {
          g.font = "bold 16px sans-serif"; g.fillStyle="#000";
          g.fillText(`H${lvl}`, x+6, y+20);
        }
      });
    }
    return c;
  }

  async function onExport(){
    setBusy(true);
    try{
      const pages = whole ? Array.from({length: pageCount}, (_,i)=>i+1) : [1];
      if (fmt==="PNG") {
        const zip = new JSZip();
        for (const p of pages) {
          const canvas = await drawOne(p);
          const data = canvas.toDataURL("image/png").split(",")[1];
          zip.file(`page_${p}.png`, data, {base64:true});
        }
        const blob = await zip.generateAsync({type:"blob"});
        downloadBlob(blob, `export_${fileId}.zip`);
      } else {
        const pdf = new jsPDF({ orientation:"p", unit:"px", format:"a4" });
        let first = true;
        for (const p of pages) {
          const canvas = await drawOne(p);
          const img = canvas.toDataURL("image/jpeg", 0.92);
          if (!first) pdf.addPage();
          const w = pdf.internal.pageSize.getWidth();
          const h = (canvas.height / canvas.width) * w;
          pdf.addImage(img, "JPEG", 0, 0, w, h);
          first = false;
        }
        pdf.save(`export_${fileId}.pdf`);
      }
    } finally { setBusy(false); }
  }

  function downloadBlob(blob:Blob, name:string){
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = name; a.click();
    setTimeout(()=> URL.revokeObjectURL(a.href), 5000);
  }

  return (
    <div className="card">
      <div className="h2">Export</div>
      <div className="kv mt">
        <div>Boxes</div>
        <div>
          <label><input type="radio" name="boxes" checked={withBoxes} onChange={()=>setWithBoxes(true)} /> With</label>
          <label style={{marginLeft:20}}><input type="radio" name="boxes" checked={!withBoxes} onChange={()=>setWithBoxes(false)} /> Without</label>
        </div>

        <div>Scope</div>
        <div>
          <label><input type="radio" name="scope" checked={!whole} onChange={()=>setWhole(false)} /> Current page only</label>
          <label style={{marginLeft:20}}><input type="radio" name="scope" checked={whole} onChange={()=>setWhole(true)} /> Whole document</label>
        </div>

        <div>Options</div>
        <div>
          <label><input type="checkbox" checked={includeLabels} onChange={e=>setIncludeLabels(e.target.checked)} /> Include labels (H1/H2…)</label>
          <label style={{marginLeft:20}}><input type="checkbox" checked={includeConf} onChange={e=>setIncludeConf(e.target.checked)} disabled /> Include confidence</label>
        </div>

        <div>Format</div>
        <div>
          <label><input type="radio" name="fmt" checked={fmt==="PDF"} onChange={()=>setFmt("PDF")} /> PDF</label>
          <label style={{marginLeft:20}}><input type="radio" name="fmt" checked={fmt==="PNG"} onChange={()=>setFmt("PNG")} /> PNG</label>
        </div>
      </div>

      <div className="row mt">
        <button className="btn" onClick={onExport} disabled={busy}>{busy?"Exporting…":"Export"}</button>
      </div>
    </div>
  );
}
