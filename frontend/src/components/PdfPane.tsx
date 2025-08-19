// frontend/src/components/PdfPane.tsx
import { useEffect, useMemo, useRef, useState } from "react";
import { Document, Page, pdfjs } from "react-pdf";
import type { PageJson } from "../lib/api";
import { getPageJson, pdfUrl } from "../lib/api";

// Use a single shared MODULE worker served from /public.
// We ONLY set workerPort. Do NOT set workerSrc.
function ensurePdfWorkerOnce() {
  const w = window as any;
  if (w.__pdfjsWorkerPort) return;

  const port = new Worker("/pdf.worker.mjs", { type: "module" });
  pdfjs.GlobalWorkerOptions.workerPort = port; // <- key line
  w.__pdfjsWorkerPort = port;
}

type JumpTarget = { page: number; rect?: [number, number, number, number] };

export default function PdfPane({
  fileId,
  page,
  onPageReady,
  jump,
}: {
  fileId: string;
  page: number;
  onPageReady?: (info: { width: number; height: number }) => void;
  jump?: JumpTarget | null;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [pj, setPj] = useState<PageJson | null>(null);
  const [scale, setScale] = useState(1);
  const [highlight, setHighlight] =
    useState<[number, number, number, number] | null>(null);

  // init worker once
  useEffect(() => {
    try {
      ensurePdfWorkerOnce();
    } catch (e) {
      console.error("PDF worker init failed:", e);
    }
  }, []);

  // fetch page json
  useEffect(() => {
    let abort = false;
    (async () => {
      const data = await getPageJson(fileId, page);
      if (abort) return;
      setPj(data);
      onPageReady?.({ width: data.width, height: data.height });
    })();
    return () => {
      abort = true;
    };
  }, [fileId, page, onPageReady]);

  // initial fit-to-width
  useEffect(() => {
    if (!pj || !containerRef.current) return;
    const cw = containerRef.current.clientWidth;
    if (cw > 0 && pj.width > 0) setScale(cw / pj.width);
  }, [pj]);

  // keep scale updated on resize
  useEffect(() => {
    if (!pj || !containerRef.current) return;
    const el = containerRef.current;

    const ro = new ResizeObserver(() => {
      const cw = el.clientWidth;
      if (cw > 0 && pj.width > 0) setScale(cw / pj.width);
    });
    ro.observe(el);

    const onWinResize = () => {
      const cw = el.clientWidth;
      if (cw > 0 && pj.width > 0) setScale(cw / pj.width);
    };
    window.addEventListener("resize", onWinResize);

    return () => {
      ro.disconnect();
      window.removeEventListener("resize", onWinResize);
    };
  }, [pj]);

  // flash highlight for 2s when jump rect is set for this page
  useEffect(() => {
    if (!jump || jump.page !== page || !jump.rect) return;
    setHighlight(jump.rect);
    const t = setTimeout(() => setHighlight(null), 2000);
    return () => clearTimeout(t);
  }, [jump, page]);

  const overlaySize = useMemo(() => {
    if (!pj) return { w: 0, h: 0 };
    return { w: pj.width * scale, h: pj.height * scale };
  }, [pj, scale]);

  return (
    <div className="w-full h-full overflow-auto" ref={containerRef}>
      <Document
        file={pdfUrl(fileId)}
        loading={<div className="p-3 text-sm">Loading PDF…</div>}
        error={<div className="p-3 text-sm text-red-600">Failed to load PDF.</div>}
      >
        <div className="relative inline-block">
          <Page
            pageNumber={page}
            scale={scale}
            renderTextLayer={false}
            renderAnnotationLayer={false}
          />
          {pj && (
            <svg
              className="pointer-events-none absolute top-0 left-0"
              style={{ width: overlaySize.w, height: overlaySize.h }}
            >
              {highlight && (
                <rect
                  x={highlight[0] * scale}
                  y={highlight[1] * scale}
                  width={(highlight[2] - highlight[0]) * scale}
                  height={(highlight[3] - highlight[1]) * scale}
                  fill="rgba(255, 230, 150, 0.35)"
                  stroke="rgba(255, 180, 0, 0.9)"
                  strokeWidth={2}
                  rx={6}
                />
              )}
            </svg>
          )}
        </div>
      </Document>
    </div>
  );
}
