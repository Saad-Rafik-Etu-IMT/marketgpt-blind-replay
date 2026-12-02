"use client";

import { useState } from "react";
import type { Campaign } from "@/lib/research/laboratory";
import { humanLabel } from "@/lib/research/product-context";

export function CampaignRegistry({ campaigns, pending, failed, selected, open, dispatch }: {
  campaigns?: Campaign[];
  pending: boolean;
  failed: boolean;
  selected: string;
  open: (id: string) => void;
  dispatch: () => void;
}) {
  const [filter, setFilter] = useState("");
  const [state, setState] = useState("");
  const states = [...new Set(campaigns?.map(c => c.state))].sort();
  const visible = campaigns?.filter(c => (!state || c.state === state) &&
    c.name.toLowerCase().includes(filter.trim().toLowerCase()));
  return <section className="bench-panel campaign-registry" aria-labelledby="registry-title">
    <div className="section-heading">
      <h2 id="registry-title">Campaign registry</h2>
      {campaigns?.some(c => c.state === "queued") && <button className="bench-button" onClick={dispatch}>Dispatch waiting queue</button>}
    </div>
    {!campaigns ? <p role="status">{failed ? "Campaign inventory unavailable." : pending ? "Loading campaigns…" : "Waiting for campaign inventory…"}</p> :
      campaigns.length === 0 ? <p className="registry-empty">Your first campaign will appear here when you queue it in Training.</p> :
      <>
        <div className="registry-filters">
          <label>Find campaign<input type="search" value={filter} onChange={e => setFilter(e.target.value)} placeholder="Search by name" /></label>
          <label>Campaign status<select value={state} onChange={e => setState(e.target.value)}>
            <option value="">All statuses</option>
            {states.map(s => <option value={s} key={s}>{humanLabel(s)}</option>)}
          </select></label>
        </div>
        {visible?.length ? <div className="lab-table-scroll"><table>
          <thead><tr><th>Campaign</th><th>Profile</th><th>Status</th><th>Runs processed</th></tr></thead>
          <tbody>{visible.map(c => <tr key={c.id} data-selected={c.id === selected}>
            <td><button className="campaign-link" onClick={() => open(c.id)}>{c.name}</button></td>
            <td>{humanLabel(c.profile)}</td><td><span className="campaign-state" data-state={c.state}>{humanLabel(c.state)}</span></td>
            <td><div className="run-progress">{c.total > 0 && <progress aria-label={c.name + " runs processed"} value={c.done} max={c.total} />}<span>{c.done}/{c.total}</span></div></td>
          </tr>)}</tbody>
        </table></div> : <div className="bench-actions"><p>No matching campaigns.</p><button className="bench-button" onClick={() => {setFilter(""); setState("");}}>Clear filters</button></div>}
      </>}
  </section>;
}
