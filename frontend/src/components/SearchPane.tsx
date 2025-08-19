// frontend/src/components/SearchPane.tsx
import { FormEvent, useState } from "react";
import { search, type SearchHit } from "../lib/api";

export default function SearchPane({
  activeFileId,
  onJumpTo,
}: {
  activeFileId: string | null;
  onJumpTo: (params: { fileId: string; page: number }) => void;
}) {
  const [q, setQ] = useState("");
  const [busy, setBusy] = useState(false);
  const [hits, setHits] = useState<SearchHit[]>([]);

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    if (!q.trim()) return;
    setBusy(true);
    try {
      const res = await search(q, {
        top_k: 12,
        ...(activeFileId ? { file_ids: [activeFileId] } : {}),
      });
      const items = Array.isArray(res.hits) ? (res.hits as SearchHit[]) : [];
      setHits(items);
    } catch (err) {
      alert((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="h-full grid grid-rows-[auto_1fr]">
      <form onSubmit={onSubmit} className="flex gap-2 p-2 border-b">
        <input
          className="flex-1 px-3 py-2 rounded-lg border"
          placeholder="Search in PDF(s)…"
          value={q}
          onChange={(e) => setQ(e.target.value)}
        />
        <button className="px-3 py-2 rounded-lg border" disabled={busy}>
          {busy ? "Searching…" : "Search"}
        </button>
      </form>

      <div className="overflow-auto p-2 space-y-2">
        {hits.map((h, i) => {
          const fileId = h.file_id || "";
          const page = h.page || 1;
          const label = h.heading_path ? `… ${h.heading_path}` : "";
          const snippet = (h.text || "").slice(0, 200);
          return (
            <div
              key={`${h.vec_id ?? h.id ?? i}`}
              className="p-3 rounded-xl border hover:bg-gray-50 cursor-pointer"
              onClick={() => {
                if (fileId) onJumpTo({ fileId, page });
              }}
            >
              <div className="text-xs opacity-60">{h.kind?.toUpperCase() || "HIT"}</div>
              <div className="font-medium text-sm">Page {page}</div>
              {label && <div className="text-xs opacity-70">{label}</div>}
              <div className="text-sm mt-1 line-clamp-3">{snippet}</div>
            </div>
          );
        })}
        {!hits.length && (
          <div className="text-sm opacity-60 p-3">No results yet. Try a query above.</div>
        )}
      </div>
    </div>
  );
}
