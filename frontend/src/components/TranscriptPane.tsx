// frontend/src/components/TranscriptPane.tsx
import { useEffect, useState } from "react";
import { getPageJson, type Heading } from "../lib/api";

export default function TranscriptPane({
  fileId,
  page,
  onJump,
}: {
  fileId: string;
  page: number;
  onJump: (target: { page: number; rect?: [number, number, number, number] }) => void;
}) {
  const [headings, setHeadings] = useState<Heading[]>([]);
  const [text, setText] = useState("");

  useEffect(() => {
    (async () => {
      const pj = await getPageJson(fileId, page);
      setHeadings(pj.headings ?? []);
      setText(pj.text ?? "");
    })();
  }, [fileId, page]);

  return (
    <div className="h-full overflow-auto p-3">
      <div className="flex items-center justify-between mb-2">
        <div className="text-sm font-medium opacity-70">Page {page}</div>
      </div>

      <ul className="space-y-1">
        {headings.map((h) => (
          <li key={h.id}>
            <button
              className="w-full text-left rounded-lg px-2 py-1 hover:bg-gray-100"
              onMouseEnter={() => onJump({ page, rect: h.rect })}
              onClick={() => onJump({ page, rect: h.rect })}
              title={h.source ? `source: ${h.source}, score: ${h.score ?? "-"}` : undefined}
            >
              {h.text}
            </button>
          </li>
        ))}
      </ul>

      <div className="mt-3 text-xs whitespace-pre-wrap opacity-80">{text}</div>
    </div>
  );
}
