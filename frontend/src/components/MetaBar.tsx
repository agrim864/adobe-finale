// frontend/src/components/MetaBar.tsx
import { useEffect, useState } from "react";
import { getPdfMeta, type PdfMeta } from "../lib/api";

export default function MetaBar({ fileId }: { fileId: string | null }) {
  const [meta, setMeta] = useState<PdfMeta | null>(null);

  useEffect(() => {
    if (!fileId) {
      setMeta(null);
      return;
    }
    let stop = false;
    (async () => {
      try {
        const m = await getPdfMeta(fileId);
        if (!stop) setMeta(m);
      } catch {
        if (!stop) setMeta(null);
      }
    })();
    return () => {
      stop = true;
    };
  }, [fileId]);

  if (!fileId) return null;

  return (
    <div className="flex items-center gap-3 p-2 border-b">
      <div className="font-semibold truncate">{meta?.title ?? "Untitled PDF"}</div>
      <div className="text-sm opacity-70">
        {meta ? `${meta.page_count} pages` : "…"}
      </div>
    </div>
  );
}
