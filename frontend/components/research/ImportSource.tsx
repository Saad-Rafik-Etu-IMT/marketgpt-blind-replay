"use client";

import { FormEvent, useState } from "react";
import { laboratoryUrl } from "@/lib/research/laboratory";

export function ImportSource({ onImported }: { onImported: (source: string) => void }) {
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = event.currentTarget;
    const body = new FormData(form);
    setBusy(true);
    setMessage("");
    try {
      const response = await fetch(laboratoryUrl + "/sources/import", { method: "POST", body });
      const value = await response.json();
      if (!response.ok) throw new Error(typeof value.detail === "string" ? value.detail : "Import failed");
      onImported(value.source);
      setMessage(`Imported ${value.rows} rows. Dropped ${value.dropped_rows.length} incomplete rows.`);
      form.reset();
    } catch (error) {
      setMessage(String(error));
    } finally {
      setBusy(false);
    }
  }
  return <details className="bench-panel">
    <summary>Import a development CSV</summary>
    <p>Include date, open, high, low, close, volume and adjusted_close. Use daily development observations through 2019-12-31. Each accepted version has a permanent source ID.</p>
    <form className="lab-two" onSubmit={submit}>
      <label>Asset symbol<input name="symbol" required maxLength={16} pattern="[A-Za-z0-9_\-]+" /></label>
      <label>Data origin<input name="origin" required maxLength={240} placeholder="Provider and export date" /></label>
      <label>CSV file (8 MiB maximum)<input type="file" name="file" required accept=".csv,text/csv" /></label>
      <button className="bench-button" disabled={busy}>{busy ? "Importing…" : "Import source"}</button>
    </form>
    {message && <p role="status">{message}</p>}
  </details>;
}
