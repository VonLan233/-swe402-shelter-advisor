"use client";
import { useEffect, useState } from "react";
import Markdown from "react-markdown";

type Profile = Record<string, string | number>;
type Step = { type: string; tool: string; args?: object; output?: string };
type Turn = { role: "user" | "assistant"; content: string; steps?: Step[]; caseIds?: string[]; eventIds?: string[] };
type Prediction = { adoption_probability: number; likelihood: string; predicted_outcome: string };
type Meta = { options: Record<string, any>; test_metrics: Record<string, number>; model: string };

const api = async (path: string, body?: object) => {
  const r = await fetch(`/api/${path}`, body ? { method: "POST", body: JSON.stringify(body) } : undefined);
  const data = await r.json();
  if (!r.ok) throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail));
  return data;
};

const BLANK: Profile = {
  name: "", animal_type: "Dog", intake_type: "Stray", intake_condition: "Normal",
  sex_upon_intake: "Intact Male", age_upon_intake: "3 years", breed: "Pit Bull Mix", color: "Brown/White", prior_intakes: 0,
};

const describe = (p: Profile) =>
  `${p.name || "An unnamed"} ${p.animal_type.toString().toLowerCase()}: ${p.age_upon_intake} old, ${p.sex_upon_intake}, ` +
  `${p.breed}, ${p.color}. Intake type ${p.intake_type}, condition ${p.intake_condition}, ` +
  `${p.prior_intakes} previous stay(s), name "${p.name || ""}".`;

export default function Home() {
  const [tab, setTab] = useState<"advisor" | "guidelines" | "records">("advisor");
  const [meta, setMeta] = useState<Meta | null>(null);
  useEffect(() => { api("metadata").then(setMeta).catch(() => {}); }, []);

  return (
    <>
      <header className="top">
        <h1>Shelter Adoption Advisor<span>Plan care and adoption support from the moment an animal arrives</span></h1>
        <nav className="tabs" role="tablist">
          {(["advisor", "guidelines", "records"] as const).map((t) => (
            <button key={t} role="tab" aria-selected={tab === t} onClick={() => setTab(t)}>
              {{ advisor: "Advisor", guidelines: "Ask the guidelines", records: "Saved plans & history" }[t]}
            </button>
          ))}
        </nav>
      </header>
      <main>
        {tab === "advisor" && <Advisor meta={meta} />}
        {tab === "guidelines" && <Guidelines />}
        {tab === "records" && <Records />}
      </main>
    </>
  );
}

function Advisor({ meta }: { meta: Meta | null }) {
  const [p, setP] = useState<Profile>(BLANK);
  const [pred, setPred] = useState<Prediction | null>(null);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const o = meta?.options;
  const set = (k: string) => (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) =>
    setP({ ...p, [k]: k === "prior_intakes" ? Number(e.target.value) : e.target.value });

  const predict = async () => {
    setErr("");
    try { setPred(await api("predict", p)); } catch (e: any) { setErr(e.message); }
  };

  const send = async (text: string) => {
    if (!text.trim() || busy) return;
    const history = turns.map(({ role, content }) => ({ role, content }));
    setTurns([...turns, { role: "user", content: text }]);
    setDraft(""); setBusy(true); setErr("");
    try {
      const r = await api("agent", { message: text, history });
      setTurns((t) => [...t, { role: "assistant", content: r.reply, steps: r.steps, caseIds: r.case_ids, eventIds: r.event_ids }]);
    } catch (e: any) { setErr(e.message); }
    setBusy(false);
  };

  const sel = (k: string, opts: string[] = []) => (
    <select value={p[k]} onChange={set(k)}>{[...new Set([String(p[k]), ...opts])].map((v) => <option key={v}>{v}</option>)}</select>
  );

  return (
    <div className="split">
      <section className="kennel" aria-labelledby="kc">
        <h2 id="kc">Intake card</h2>
        <div className="grid2">
          <label>Name<input value={p.name} onChange={set("name")} placeholder="Leave empty if none" /></label>
          <label>Species{sel("animal_type", ["Dog", "Cat"])}</label>
          <label>Intake type{sel("intake_type", o?.intake_type)}</label>
          <label>Condition{sel("intake_condition", o?.intake_condition)}</label>
          <label>Sex{sel("sex_upon_intake", o?.sex_upon_intake)}</label>
          <label>Age<input value={p.age_upon_intake} onChange={set("age_upon_intake")} placeholder="e.g. 8 weeks" /></label>
          <label className="full">Breed
            <input list="breeds" value={p.breed} onChange={set("breed")} />
            <datalist id="breeds">{(o?.breed?.[p.animal_type] ?? []).map((b: string) => <option key={b} value={b} />)}</datalist>
          </label>
          <label>Colour<input list="colors" value={p.color} onChange={set("color")} />
            <datalist id="colors">{(o?.color ?? []).map((c: string) => <option key={c} value={c} />)}</datalist>
          </label>
          <label>Previous stays<input type="number" min={0} value={p.prior_intakes} onChange={set("prior_intakes")} /></label>
        </div>
        <div className="row">
          <button className="btn ghost" onClick={predict}>Check adoption likelihood</button>
          <button className="btn" disabled={busy} onClick={() => send(`${describe(p)} Make an adoption and care plan for this animal and save it.`)}>
            Build care plan with advisor
          </button>
        </div>
        {pred && (
          <div className={`tag ${pred.likelihood}`} role="status">
            <strong>{Math.round(pred.adoption_probability * 100)}%</strong>
            <span>chance of adoption</span>
            <span>{pred.likelihood} likelihood · model predicts “{pred.predicted_outcome}”</span>
          </div>
        )}
        {meta && <p style={{ fontSize: ".8rem", color: "var(--muted)", marginBottom: 0 }}>
          Model: {meta.model}. Test ROC‑AUC {meta.test_metrics.roc_auc.toFixed(3)}, accuracy {meta.test_metrics.accuracy.toFixed(3)}.</p>}
      </section>

      <section className="panel" aria-label="Advisor conversation">
        <div className="chat">
          {turns.length === 0 && (
            <div className="empty">
              <p>Fill in the intake card and build a care plan, or ask the advisor directly. For example:</p>
              <ul>
                {["A 9-year-old spayed female cat was surrendered by her owner, normal condition. What can we do to get her adopted quickly?",
                  "We just received 4 neonatal kittens found as strays, no names, unknown sex. Plan their care.",
                  "Show me the last saved case plans."].map((q) => <li key={q}><button onClick={() => send(q)}>{q}</button></li>)}
              </ul>
            </div>
          )}
          {turns.map((t, i) => (
            <div key={i} className={`msg ${t.role}`}>
              {t.role === "user" ? t.content : <Markdown>{t.content}</Markdown>}
              {t.caseIds?.map((id) => <span key={id} className="saved">Plan saved · case {id.slice(-6)}</span>)}
              {t.eventIds?.map((id) => <a key={id} className="saved cal" href={`/api/events/${id}.ics`}>Add follow-up to calendar (.ics)</a>)}
              {!!t.steps?.length && (
                <details className="trace">
                  <summary>How the advisor got here ({t.steps.filter((s) => s.type === "tool_call").length} tool calls)</summary>
                  {t.steps.map((s, j) => (
                    <div className="step" key={j}>
                      {s.type === "tool_call" ? <>Called <b>{s.tool}</b><pre>{JSON.stringify(s.args, null, 2)}</pre></>
                        : <>Result from <b>{s.tool}</b><pre>{s.output}</pre></>}
                    </div>
                  ))}
                </details>
              )}
            </div>
          ))}
          {busy && <p className="thinking">The advisor is checking the model and the guidelines…</p>}
          {err && <p className="err">{err}</p>}
        </div>
        <form className="composer" onSubmit={(e) => { e.preventDefault(); send(draft); }}>
          <textarea aria-label="Message the advisor" value={draft} onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(draft); } }}
            placeholder="Ask about an animal, a follow-up, or say “save this plan”" />
          <button className="btn" disabled={busy || !draft.trim()}>Send</button>
        </form>
      </section>
    </div>
  );
}

function Guidelines() {
  const [q, setQ] = useState("");
  const [res, setRes] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const ask = async (e: React.FormEvent) => {
    e.preventDefault(); setBusy(true); setErr("");
    try { setRes(await api("ask", { question: q })); } catch (e: any) { setErr(e.message); }
    setBusy(false);
  };
  return (
    <div className="split">
      <form className="kennel" onSubmit={ask}>
        <h2>Ask the guidelines</h2>
        <p style={{ color: "var(--muted)", fontSize: ".9rem" }}>Answers come only from the ASV Guidelines for Standards of Care in Animal Shelters and Austin Animal Services pages, with sources.</p>
        <label>Question<textarea rows={4} value={q} onChange={(e) => setQ(e.target.value)} placeholder="How often should dogs in long-term housing get out of their kennel?" /></label>
        <div className="row"><button className="btn" disabled={busy || q.trim().length < 3}>{busy ? "Searching…" : "Get answer"}</button></div>
        {err && <p className="err">{err}</p>}
      </form>
      <section className="panel">
        {!res ? <p className="empty">Your answer and the passages it is based on will appear here.</p> : (
          <>
            <Markdown>{res.answer}</Markdown>
            <h3 style={{ margin: "1rem 0 .5rem" }}>Retrieved passages</h3>
            <ol className="sources">
              {res.sources.map((s: any) => (
                <li key={s.ref} className={s.cited ? "cited" : ""}>
                  <b>[{s.ref}] {s.citation}</b> <small>{s.cited ? "cited" : "not cited"} · similarity {s.score}</small>
                  <div><small>{s.section}</small></div>
                  <p style={{ margin: ".3rem 0 0" }}>{s.excerpt}…</p>
                </li>
              ))}
            </ol>
          </>
        )}
      </section>
    </div>
  );
}

function Records() {
  const [cases, setCases] = useState<any[]>([]);
  const [hist, setHist] = useState<any[]>([]);
  const [err, setErr] = useState("");
  useEffect(() => {
    Promise.all([api("cases"), api("history?limit=15")]).then(([c, h]) => { setCases(c); setHist(h); }).catch((e) => setErr(e.message));
  }, []);
  return (
    <div style={{ display: "grid", gap: "1.5rem" }}>
      {err && <p className="err">{err}</p>}
      <section className="panel">
        <h2 style={{ marginBottom: ".75rem" }}>Saved case plans</h2>
        {cases.length === 0 ? <p className="empty">No plans yet. Build one from the Advisor tab.</p> : (
          <table>
            <thead><tr><th>Animal</th><th>Adoption chance</th><th>Priority</th><th>Actions</th><th>Follow-up</th></tr></thead>
            <tbody>{cases.map((c) => (
              <tr key={c.id}>
                <td><b>{c.animal_name}</b><br /><small>{c.animal_summary}</small></td>
                <td>{Math.round(c.adoption_probability * 100)}%</td>
                <td><span className={`pill ${c.priority}`}>{c.priority}</span></td>
                <td><ol style={{ margin: 0, paddingLeft: "1.1rem" }}>{c.actions.map((a: string, i: number) => <li key={i}>{a}</li>)}</ol></td>
                <td>{c.follow_up_date}{c.event_id && <><br /><a href={`/api/events/${c.event_id}.ics`}>Calendar file</a></>}</td>
              </tr>))}
            </tbody>
          </table>
        )}
      </section>
      <section className="panel">
        <h2 style={{ marginBottom: ".75rem" }}>Recent requests</h2>
        <table>
          <thead><tr><th>When</th><th>Type</th><th>Request</th></tr></thead>
          <tbody>{hist.map((h) => (
            <tr key={h.id}>
              <td>{new Date(h.created_at).toLocaleString()}</td><td>{h.kind}</td>
              <td>{h.request.message ?? h.request.question ?? `${h.request.animal_type}, ${h.request.age_upon_intake}, ${h.request.breed}`}</td>
            </tr>))}
          </tbody>
        </table>
      </section>
    </div>
  );
}
