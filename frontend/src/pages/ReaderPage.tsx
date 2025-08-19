import React from "react";
import { useParams, Link, useNavigate } from "react-router-dom";
import { pageImageURL, pageSpans, pdfMeta } from "../lib/api";

type Box = { x:number;y:number;w:number;h:number; lvl:number };

export default function ReaderPage() {
  const { fileId = "" } = useParams();
  const nav = useNavigate();
  const [page, setPage] = React.useState(1);
  const [pageCount, setPageCount] = React.useState<number>(1);
  const [imgSrc, setImgSrc] = React.useState<string>("");
  const [boxes, setBoxes] = React.useState<Box[]>([]);
  const [imgDim, setImgDim] = React.useState<{w:number;h:number}>({w:0,h:0});
  const [pdfDim, setPdfDim] = React.useState<{w:number;h:number}>({w:0,h:0});

  React.useEffect(()=>{
    (async ()=>{
      const m = await pdfMeta(fileId);
      setPageCount(m.page_count || 1);
      await load(1);
    })();
  // eslint-disable-next-line
  }, [fileId]);

  async function load(p:number){
    setImgSrc(pageImageURL(fileId, p)+"?t="+Date.now());
    const spans = await pageSpans(fileId, p);
    setPdfDim({ w: spans.width, h: spans.height });
    const headSpans = spans.spans.filter((s:any) => s.heading_level != null);
    const b: Box[] = headSpans.map((s:any) => {
      const [x0,y0,x1,y1] = s.bbox;
      return { x:x0, y:y0, w: x1-x0, h: y1-y0, lvl: s.heading_level ?? 1 };
    });
    setBoxes(b);
    setPage(p);
  }

  function onImgLoad(e: React.SyntheticEvent<HTMLImageElement>){
    setImgDim({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight });
  }

  const scaleX = imgDim.w / (pdfDim.w || 1);
  const scaleY = imgDim.h / (pdfDim.h || 1);

  return (
    <div className="card">
      <div className="row toolbar">
        <button className="btn secondary" onClick={()=>nav(-1)}>Back</button>
        <Link to={`/export/${fileId}`} className="btn secondary">Export Boxes</Link>
        <Link to={`/insights/${fileId}`} className="btn">Insights</Link>
      </div>

      <div className="row gap mt">
        <div className="pager">
          <button className="btn secondary" disabled={page<=1} onClick={()=>load(page-1)}>Prev</button>
          <div className="badge">Page {page} / {pageCount}</div>
          <button className="btn secondary" disabled={page>=pageCount} onClick={()=>load(page+1)}>Next</button>
        </div>
      </div>

      <div className="mt">
        <div className="canvasWrap">
          {imgSrc && <img alt="" src={imgSrc} onLoad={onImgLoad} />}
          {boxes.map((b,i)=>(
            <div key={i}
                 className="box"
                 style={{
                   left: b.x*scaleX, top:b.y*scaleY, width:b.w*scaleX, height:b.h*scaleY,
                   borderColor: b.lvl===1?"#e41e2b": b.lvl===2?"#1f6feb":"#2da44e",
                   background: b.lvl===1?"#e41e2b18": b.lvl===2?"#1f6feb14":"#2da44e14"
                 }}
            />
          ))}
        </div>
      </div>
    </div>
  );
}
