import React from "react";

export type FileItem = {
  fileId: string;
  filename: string;
  cached: boolean;
  progressPages: number;
  pageCount?: number;
  status: "queued" | "processing" | "done" | "error";
  error?: string;
  stopWS?: () => void; // optional WS stopper
};

type AppState = {
  persona: string;
  job: string;
  files: Record<string, FileItem>;
  order: string[];
  setPersona: (s: string) => void;
  setJob: (s: string) => void;
  upsertFile: (f: FileItem) => void;
  patchFile: (id: string, patch: Partial<FileItem>) => void;
  reset: () => void;
};

const Ctx = React.createContext<AppState>(null as any);
export const useApp = () => React.useContext(Ctx);

export function AppProvider({ children }: { children: React.ReactNode }) {
  const [persona, setPersona] = React.useState("");
  const [job, setJob] = React.useState("");
  const [files, setFiles] = React.useState<Record<string, FileItem>>({});
  const [order, setOrder] = React.useState<string[]>([]);

  const upsertFile = (f: FileItem) => {
    setFiles((x) => ({ ...x, [f.fileId]: { ...(x[f.fileId] || {}), ...f } }));
    setOrder((o) => (o.includes(f.fileId) ? o : [...o, f.fileId]));
  };

  const patchFile = (id: string, patch: Partial<FileItem>) => {
    setFiles((x) => ({ ...x, [id]: { ...x[id], ...patch } }));
  };

  const reset = () => {
    Object.values(files).forEach((f) => f.stopWS?.());
    setFiles({});
    setOrder([]);
  };

  return (
    <Ctx.Provider
      value={{
        persona,
        job,
        files,
        order,
        setPersona,
        setJob,
        upsertFile,
        patchFile,
        reset,
      }}
    >
      {children}
    </Ctx.Provider>
  );
}
