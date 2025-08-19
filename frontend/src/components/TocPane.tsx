// frontend/src/components/TocPane.tsx
import { useEffect, useState } from "react";
import { getToc, type TocNode } from "../lib/api";

function TocItem({
  node,
  onJump,
}: {
  node: TocNode;
  onJump: (page: number) => void;
}) {
  return (
    <div className="my-1">
      <div
        className="text-sm cursor-pointer hover:underline"
        style={{ paddingLeft: (node.level - 1) * 12 }}
        onClick={() => onJump(node.page)}
        title={`Page ${node.page}`}
      >
        <span className="opacity-60 mr-2">H{node.level}</span>
        {node.title}
      </div>
      {node.children?.length ? (
        <div>
          {node.children.map((c, i) => (
            <TocItem key={`${c.title}-${i}`} node={c} onJump={onJump} />
          ))}
        </div>
      ) : null}
    </div>
  );
}

export default function TocPane({
  fileId,
  onJumpPage,
}: {
  fileId: string | null;
  onJumpPage: (page: number) => void;
}) {
  const [nodes, setNodes] = useState<TocNode[]>([]);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!fileId) {
      setNodes([]);
      return;
    }
    let stop = false;
    (async () => {
      setBusy(true);
      try {
        const res = await getToc(fileId);
        if (!stop) setNodes(res.toc || []);
      } catch (e) {
        if (!stop) setNodes([]);
      } finally {
        if (!stop) setBusy(false);
      }
    })();
    return () => {
      stop = true;
    };
  }, [fileId]);

  return (
    <div className="h-full overflow-auto p-2">
      <div className="font-semibold mb-2">Table of Contents</div>
      {busy && <div className="text-sm opacity-60">Loading…</div>}
      {!busy && nodes.length === 0 && (
        <div className="text-sm opacity-60">No TOC detected.</div>
      )}
      {nodes.map((n, i) => (
        <TocItem key={`${n.title}-${i}`} node={n} onJump={onJumpPage} />
      ))}
    </div>
  );
}
