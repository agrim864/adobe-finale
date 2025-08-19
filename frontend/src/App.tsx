import React from "react";
import { Routes, Route, Link, Navigate } from "react-router-dom";
import HomePage from "./pages/HomePage";
import ProgressPage from "./pages/ProgressPage";
import ReaderPage from "./pages/ReaderPage";
import ExportPage from "./pages/ExportPage";
import InsightsPage from "./pages/InsightsPage";

export default function App() {
  return (
    <div className="app-shell">
      <div className="topbar">
        <div className="logo" />
        <div className="brand">Adobe — Reader’s Workspace</div>
        <div style={{flex:1}} />
        <Link to="/" className="btn secondary">Home</Link>
      </div>

      <div className="wrap">
        <h1 className="h1">Work with your PDFs</h1>
        <Routes>
          <Route path="/" element={<HomePage/>} />
          <Route path="/progress" element={<ProgressPage/>} />
          <Route path="/reader/:fileId" element={<ReaderPage/>} />
          <Route path="/export/:fileId" element={<ExportPage/>} />
          <Route path="/insights/:fileId" element={<InsightsPage/>} />
          <Route path="*" element={<Navigate to="/" replace/>} />
        </Routes>
      </div>
    </div>
  );
}
