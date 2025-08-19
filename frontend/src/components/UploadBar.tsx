// frontend/src/components/UploadBar.tsx
import { useRef, useState } from "react";
import { upload, type UploadFileInfo } from "../lib/api";

export default function UploadBar({
  onUploaded,
}: {
  onUploaded: (files: UploadFileInfo[]) => void;
}) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [busy, setBusy] = useState(false);

  async function handleFiles(files: FileList | null) {
    if (!files || files.length === 0) return;
    setBusy(true);
    try {
      const res = await upload(Array.from(files));
      onUploaded(res.files);
    } catch (e) {
      alert((e as Error).message);
    } finally {
      setBusy(false);
      if (inputRef.current) inputRef.current.value = "";
    }
  }

  return (
    <div className="flex gap-2 items-center">
      <button
        className="px-3 py-1 rounded-lg border"
        onClick={() => inputRef.current?.click()}
        disabled={busy}
      >
        {busy ? "Uploading…" : "Upload PDF(s)"}
      </button>

      <input
        ref={inputRef}
        type="file"
        accept="application/pdf"
        multiple
        className="hidden"
        onChange={(e) => handleFiles(e.target.files)}
      />

      <div
        className={`flex-1 text-sm px-3 py-2 rounded-xl border border-dashed ${dragOver ? "bg-gray-50" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          handleFiles(e.dataTransfer.files);
        }}
      >
        Drag & drop PDFs here
      </div>
    </div>
  );
}
