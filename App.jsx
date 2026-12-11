import { useEffect, useMemo, useState } from "react";
import "./App.css";

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const PAGES = [
  { id: "analyze", label: "Analyze", icon: "▦" },
  { id: "compare", label: "Before vs After", icon: "◐" },
  { id: "changes", label: "Gains & Losses", icon: "⇅" },
  { id: "transitions", label: "Transitions", icon: "⌁" },
  { id: "performance", label: "Performance", icon: "⚡" },
  { id: "about", label: "How it works", icon: "▤" },
];

const THIS_YEAR = new Date().getFullYear();

async function callApi(path, options) {
  let res;
  try {
    res = await fetch(`${API_URL}${path}`, options);
  } catch {
    throw new Error(`Cannot reach the backend at ${API_URL}. Start it with: uvicorn main:app --port 8000`);
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
  return data;
}

export default function App() {
  const [page, setPage] = useState("analyze");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState("");
  const [error, setError] = useState("");

  const run = async (label, path, options) => {
    setLoading(label);
    setError("");
    try {
      const data = await callApi(path, options);
      setResult(data);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading("");
    }
  };

  const title = PAGES.find((p) => p.id === page)?.label;

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">🌍</div>
          <div>
            <h2>GeoVision AI</h2>
            <span>LAND INTELLIGENCE</span>
          </div>
        </div>
        <p className="menu-label">WORKSPACE</p>
        <nav>
          {PAGES.map((p) => (
            <button key={p.id} className={page === p.id ? "nav-item selected" : "nav-item"}
              onClick={() => setPage(p.id)}>
              <span className="nav-icon">{p.icon}</span>
              {p.label}
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          {result && (
            <div className="sidebar-result">
              <span>Current analysis</span>
              <strong>{result.location}</strong>
              <em>{result.year_before} → {result.year_after}</em>
            </div>
          )}
          <div className="system-status"><span className="status-dot"></span>Engine ready</div>
          <p>GeoVision AI v3.0</p>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div>
            <p className="breadcrumb">WORKSPACE / {title?.toUpperCase()}</p>
            <h1>{title}</h1>
          </div>
          {result && (
            <div className="year-chip">
              <span>{result.year_before}</span><b>→</b><span>{result.year_after}</span>
            </div>
          )}
        </header>

        {error && <div className="alert">⚠ {error}</div>}
        {loading && <div className="loading"><span className="spinner" /> {loading}</div>}

        {page === "analyze" && <AnalyzePage run={run} loading={!!loading} result={result} goto={setPage} />}
        {page === "compare" && (result ? <ComparePage r={result} /> : <Empty goto={setPage} />)}
        {page === "changes" && (result ? <ChangesPage r={result} /> : <Empty goto={setPage} />)}
        {page === "transitions" && (result ? <TransitionsPage r={result} /> : <Empty goto={setPage} />)}
        {page === "performance" && <PerformancePage />}
        {page === "about" && <AboutPage />}
      </main>
    </div>
  );
}

/* ------------------------------------------------------------------ Analyze */
function AnalyzePage({ run, loading, result, goto }) {
  const [mode, setMode] = useState("demo");
  const [presets, setPresets] = useState([]);
  const [s2, setS2] = useState({
    place_name: "Navi Mumbai Airport (new airport built)", lat: 18.99, lon: 73.07, size_km: 6,
    year_before: THIS_YEAR - 5, year_after: THIS_YEAR, month_start: 1, month_end: 3, max_cloud: 20,
  });
  const [files, setFiles] = useState({ before: null, after: null });
  const [up, setUp] = useState({ year_before: String(THIS_YEAR - 5), year_after: String(THIS_YEAR), band_order: "auto" });

  useEffect(() => {
    fetch(`${API_URL}/presets`).then((r) => r.json()).then(setPresets).catch(() => {});
  }, []);

  const setField = (k) => (e) => setS2({ ...s2, [k]: e.target.type === "number" ? Number(e.target.value) : e.target.value });

  const runDemo = () =>
    run("Running the model on the demo landscape…", "/analyze/demo", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ year_before: THIS_YEAR - 5, year_after: THIS_YEAR }),
    });

  const runS2 = () =>
    run(`Downloading Sentinel-2 images for ${s2.year_before} and ${s2.year_after} and classifying… (30–120 s)`,
      "/analyze/sentinel", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(s2),
      });

  const runUpload = () => {
    const fd = new FormData();
    fd.append("before", files.before);
    fd.append("after", files.after);
    Object.entries(up).forEach(([k, v]) => fd.append(k, v));
    run("Reading GeoTIFFs and running change detection…", "/analyze/upload", { method: "POST", body: fd });
  };

  return (
    <>
      <section className="welcome">
        <div>
          <span className="eyebrow">5-YEAR LAND-COVER CHANGE</span>
          <h2>What was here 5 years ago — and what is gone now?</h2>
          <p>
            GeoVision AI compares two satellite images of the same place, classifies every 10 m pixel into
            <b className="c-water"> water</b>, <b className="c-veg">vegetation</b>, <b className="c-built">built-up</b> and
            <b className="c-soil"> bare soil</b>, and measures exactly what each class gained and lost.
          </p>
        </div>
        <div className="earth-icon">🛰️</div>
      </section>

      <section className="panel">
        <div className="tabs">
          {[["demo", "Demo landscape"], ["s2", "Real satellite (Sentinel-2)"], ["upload", "Upload GeoTIFFs"]].map(([id, l]) => (
            <button key={id} className={mode === id ? "tab active" : "tab"} onClick={() => setMode(id)}>{l}</button>
          ))}
        </div>

        {mode === "demo" && (
          <div className="mode-body">
            <p>
              A synthetic 6 × 6 km landscape with a town, lake, forest and farmland, imaged 5 years apart. Over that
              time the town sprawls, a housing layout replaces farms, the lake shrinks and part of the forest is cleared.
              Because the true answer is known, the model's accuracy can be measured. Works offline.
            </p>
            <button className="primary-button" disabled={loading} onClick={runDemo}>Run demo analysis →</button>
          </div>
        )}

        {mode === "s2" && (
          <div className="mode-body">
            <label className="field wide">
              <span>Example location</span>
              <select onChange={(e) => { const p = presets[e.target.value]; if (p) setS2({ ...s2, lat: p.lat, lon: p.lon, size_km: p.size_km, place_name: p.name }); }}>
                <option value="">— choose a preset or type coordinates —</option>
                {presets.map((p, i) => <option key={p.name} value={i}>{p.name}</option>)}
              </select>
            </label>
            <div className="form-grid">
              <Field label="Place name" value={s2.place_name} onChange={setField("place_name")} type="text" />
              <Field label="Latitude" value={s2.lat} onChange={setField("lat")} step="0.0001" />
              <Field label="Longitude" value={s2.lon} onChange={setField("lon")} step="0.0001" />
              <Field label="Area size (km)" value={s2.size_km} onChange={setField("size_km")} min={1} max={20} />
              <Field label="Year — before" value={s2.year_before} onChange={setField("year_before")} min={2017} />
              <Field label="Year — after" value={s2.year_after} onChange={setField("year_after")} min={2017} />
              <Field label="From month" value={s2.month_start} onChange={setField("month_start")} min={1} max={12} />
              <Field label="To month" value={s2.month_end} onChange={setField("month_end")} min={1} max={12} />
              <Field label="Max cloud %" value={s2.max_cloud} onChange={setField("max_cloud")} min={1} max={100} />
            </div>
            <p className="hint">
              Free Sentinel-2 L2A data from Microsoft Planetary Computer (needs internet). The same months are used for
              both years so seasons match. January–March is usually clear over India.
            </p>
            <button className="primary-button" disabled={loading} onClick={runS2}>Download & analyze →</button>
          </div>
        )}

        {mode === "upload" && (
          <div className="mode-body">
            <div className="upload-row">
              {["before", "after"].map((k) => (
                <label key={k} className="upload-area">
                  <span className="upload-symbol">⇧</span>
                  <strong>{files[k] ? files[k].name : `${k === "before" ? "Older" : "Recent"} image (.tif)`}</strong>
                  <span>Bands B02,B03,B04,B08,B11 (or B03,B04,B08,B11)</span>
                  <input type="file" accept=".tif,.tiff" onChange={(e) => setFiles({ ...files, [k]: e.target.files?.[0] || null })} />
                </label>
              ))}
            </div>
            <div className="form-grid">
              <Field label="Year — before" type="text" value={up.year_before} onChange={(e) => setUp({ ...up, year_before: e.target.value })} />
              <Field label="Year — after" type="text" value={up.year_after} onChange={(e) => setUp({ ...up, year_after: e.target.value })} />
              <Field label="Band order" type="text" value={up.band_order} onChange={(e) => setUp({ ...up, band_order: e.target.value })} />
            </div>
            <p className="hint">Export from Google Earth Engine or QGIS. The two images must cover the same area; the second one is reprojected onto the first.</p>
            <button className="primary-button" disabled={loading || !files.before || !files.after} onClick={runUpload}>Analyze uploads →</button>
          </div>
        )}
      </section>

      {result && <Summary r={result} goto={goto} />}
    </>
  );
}

function Field({ label, type = "number", ...rest }) {
  return (
    <label className="field">
      <span>{label}</span>
      <input type={type} {...rest} />
    </label>
  );
}

function Summary({ r, goto }) {
  const by = Object.fromEntries(r.classes.map((c) => [c.key, c]));
  return (
    <>
      <section className="stats-grid">
        <Stat title="Area analyzed" value={r.grid.valid_area_km2} unit="km²" icon="▧" />
        <Stat title="Land that changed" value={r.metrics.changed_pct} unit="%" icon="⌁" sub={`${r.metrics.changed_km2} km²`} />
        <Stat title="Built-up growth" value={signed(by.built_up.net_km2)} unit="km²" icon="🏙️" sub={pct(by.built_up.change_pct)} />
        <Stat title="Vegetation change" value={signed(by.vegetation.net_km2)} unit="km²" icon="🌿" sub={pct(by.vegetation.change_pct)} />
      </section>

      <section className="content-grid">
        <div className="panel">
          <div className="panel-heading">
            <h3>Key findings</h3>
            <span className="live-tag">{r.year_before} → {r.year_after}</span>
          </div>
          <ul className="insights">{r.insights.map((t) => <li key={t}>{t}</li>)}</ul>
          <div className="meta">
            <div><span>Location</span>{r.location}</div>
            <div><span>Data</span>{r.source}</div>
            <div><span>Grid</span>{r.grid.width} × {r.grid.height} px @ {Math.round(r.grid.pixel_size_m)} m</div>
            <div><span>Changes confirmed by spectral evidence</span>{r.metrics.corroborated_pct_of_changes}% (mean confidence {r.metrics.mean_confidence}/100)</div>
            {r.accuracy && <div><span>Model accuracy vs ground truth</span>{r.accuracy.before_pct}% / {r.accuracy.after_pct}%</div>}
            {r.scenes && <div><span>Scenes used</span>{[...r.scenes.before_scenes, ...r.scenes.after_scenes].map((s) => s.date).join(", ")}</div>}
            <div><span>Processing time</span>{r.metrics.processing_seconds} s</div>
          </div>
        </div>
        <div className="panel">
          <h3>Land cover then vs now</h3>
          <ClassBars classes={r.classes} yb={r.year_before} ya={r.year_after} />
          <button className="ghost-button" onClick={() => goto("compare")}>See the maps →</button>
        </div>
      </section>

      <section className="twin">
        <MapCard title={`${r.year_before} — land cover`} src={r.images.before_class} legend />
        <MapCard title={`${r.year_after} — land cover`} src={r.images.after_class} legend />
      </section>
    </>
  );
}

function Stat({ title, value, unit, icon, sub }) {
  return (
    <div className="stat-card">
      <div className="stat-top"><span>{title}</span><span className="stat-icon">{icon}</span></div>
      <div className="stat-value">{value}<small>{unit}</small></div>
      {sub && <div className="stat-sub">{sub}</div>}
    </div>
  );
}

function ClassBars({ classes, yb, ya }) {
  return (
    <div className="class-bars">
      {classes.map((c) => (
        <div key={c.key} className="class-bar">
          <div className="class-bar-label">
            <span><i style={{ background: c.color }} />{c.name}</span>
            <span className={c.net_km2 >= 0 ? "pos" : "neg"}>{signed(c.net_km2)} km²</span>
          </div>
          <div className="bar-pair">
            <div className="bar-row"><em>{yb}</em><div className="track"><div style={{ width: `${c.before_pct}%`, background: c.color, opacity: 0.45 }} /></div><b>{c.before_pct}%</b></div>
            <div className="bar-row"><em>{ya}</em><div className="track"><div style={{ width: `${c.after_pct}%`, background: c.color }} /></div><b>{c.after_pct}%</b></div>
          </div>
        </div>
      ))}
    </div>
  );
}

function Legend() {
  return (
    <div className="map-legend">
      <span><i className="water" /> Water</span>
      <span><i className="vegetation" /> Vegetation</span>
      <span><i className="built" /> Built-up</span>
      <span><i className="soil" /> Bare soil</span>
    </div>
  );
}

function MapCard({ title, src, legend, note, children }) {
  return (
    <div className="panel map-card">
      <h3>{title}</h3>
      <img src={src} alt={title} />
      {legend && <Legend />}
      {children}
      {note && <p className="hint">{note}</p>}
    </div>
  );
}

/* ------------------------------------------------------------------ Compare */
function ComparePage({ r }) {
  const [view, setView] = useState("class");
  const [pos, setPos] = useState(50);
  const imgs = view === "class"
    ? [r.images.before_class, r.images.after_class]
    : [r.images.before_rgb, r.images.after_rgb];
  return (
    <>
      <section className="panel">
        <div className="panel-heading">
          <h3>Swipe to compare {r.year_before} and {r.year_after}</h3>
          <div className="tabs small">
            <button className={view === "class" ? "tab active" : "tab"} onClick={() => setView("class")}>Land-cover map</button>
            <button className={view === "rgb" ? "tab active" : "tab"} onClick={() => setView("rgb")}>Satellite photo</button>
          </div>
        </div>
        <div className="swipe">
          <img src={imgs[1]} alt="after" />
          <div className="swipe-top" style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }}>
            <img src={imgs[0]} alt="before" />
          </div>
          <div className="swipe-line" style={{ left: `${pos}%` }} />
          <span className="swipe-label left">{r.year_before}</span>
          <span className="swipe-label right">{r.year_after}</span>
          <input type="range" min="0" max="100" value={pos} onChange={(e) => setPos(+e.target.value)} />
        </div>
        {view === "class" && <Legend />}
      </section>
      <section className="twin">
        <MapCard title={`${r.year_before} — satellite (true colour)`} src={r.images.before_rgb} />
        <MapCard title={`${r.year_after} — satellite (true colour)`} src={r.images.after_rgb} />
      </section>
    </>
  );
}

/* ------------------------------------------------------------------ Changes */
function ChangesPage({ r }) {
  const [sel, setSel] = useState("built_up");
  const c = r.classes.find((x) => x.key === sel);
  return (
    <>
      <section className="twin">
        <MapCard title={`What was there in ${r.year_before} and is gone now`} src={r.images.lost}
          note={`Coloured pixels show the land cover in ${r.year_before} that no longer exists in ${r.year_after}.`} legend />
        <MapCard title={`What is new in ${r.year_after}`} src={r.images.gained}
          note={`Coloured pixels show the new land cover in ${r.year_after} where something else used to be.`} legend />
      </section>

      <section className="panel">
        <h3>Area by class</h3>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr><th>Class</th><th>{r.year_before} (km²)</th><th>{r.year_after} (km²)</th><th>Gained</th><th>Lost</th><th>Net</th><th>Change</th></tr>
            </thead>
            <tbody>
              {r.classes.map((x) => (
                <tr key={x.key} className={x.key === sel ? "sel" : ""} onClick={() => setSel(x.key)}>
                  <td><i className="dot" style={{ background: x.color }} />{x.name}</td>
                  <td>{x.before_km2.toFixed(2)}</td>
                  <td>{x.after_km2.toFixed(2)}</td>
                  <td className="pos">+{x.gained_km2.toFixed(2)}</td>
                  <td className="neg">−{x.lost_km2.toFixed(2)}</td>
                  <td className={x.net_km2 >= 0 ? "pos" : "neg"}>{signed(x.net_km2)}</td>
                  <td>{pct(x.change_pct)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="hint">Click a row to see where that class grew and shrank.</p>
      </section>

      <section className="content-grid">
        <MapCard title={`${c.name}: where it grew and shrank`} src={r.images.per_class[sel]}>
          <div className="map-legend">
            <span><i style={{ background: "#22c55e" }} /> Gained</span>
            <span><i style={{ background: "#ef4444" }} /> Lost</span>
            <span><i style={{ background: c.color, opacity: 0.5 }} /> Unchanged {c.name.toLowerCase()}</span>
          </div>
        </MapCard>
        <div className="panel">
          <h3>{c.name} breakdown</h3>
          <div className="flow">
            <h4>Gained {c.gained_km2.toFixed(2)} km² from</h4>
            {Object.keys(c.gained_from).length ? Object.entries(c.gained_from).map(([k, v]) => <FlowRow key={k} name={k} v={v} max={c.gained_km2} cls="pos" classes={r.classes} />) : <p className="hint">Nothing</p>}
            <h4>Lost {c.lost_km2.toFixed(2)} km² to</h4>
            {Object.keys(c.lost_to).length ? Object.entries(c.lost_to).map(([k, v]) => <FlowRow key={k} name={k} v={v} max={c.lost_km2} cls="neg" classes={r.classes} />) : <p className="hint">Nothing</p>}
          </div>
        </div>
      </section>
    </>
  );
}

function FlowRow({ name, v, max, cls, classes }) {
  const color = classes.find((c) => c.name === name)?.color;
  return (
    <div className="flow-row">
      <span><i className="dot" style={{ background: color }} />{name}</span>
      <div className="track"><div style={{ width: `${(100 * v) / (max || 1)}%`, background: color }} /></div>
      <b className={cls}>{v < 0.01 ? "<0.01" : v.toFixed(2)} km²</b>
    </div>
  );
}

/* ------------------------------------------------------------------ Transitions */
function TransitionsPage({ r }) {
  const tm = r.transition_matrix;
  const max = useMemo(() => Math.max(...tm.km2.flatMap((row, i) => row.filter((_, j) => i !== j))), [tm]);
  const colors = Object.fromEntries(r.classes.map((c) => [c.name, c.color]));
  return (
    <>
      <section className="content-grid">
        <div className="panel">
          <h3>Transition matrix (km²)</h3>
          <p className="hint">Rows = land cover in {r.year_before}, columns = land cover in {r.year_after}. Diagonal = unchanged.</p>
          <div className="table-wrap">
            <table className="matrix">
              <thead>
                <tr><th>{r.year_before} ↓ / {r.year_after} →</th>{tm.labels.map((l) => <th key={l}>{l}</th>)}</tr>
              </thead>
              <tbody>
                {tm.km2.map((row, i) => (
                  <tr key={i}>
                    <th><i className="dot" style={{ background: colors[tm.labels[i]] }} />{tm.labels[i]}</th>
                    {row.map((v, j) => (
                      <td key={j} className={i === j ? "diag" : ""}
                        style={i === j ? {} : { background: `rgba(244, 114, 82, ${0.08 + 0.75 * (v / (max || 1))})` }}>
                        {v.toFixed(2)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
        <div className="panel">
          <h3>Largest changes</h3>
          {r.top_transitions.map((t) => (
            <div className="transition" key={t.from + t.to}>
              <span><i className="dot" style={{ background: colors[t.from] }} />{t.from}</span>
              <b>→</b>
              <span><i className="dot" style={{ background: colors[t.to] }} />{t.to}</span>
              <em>{t.km2.toFixed(2)} km² · {t.pct}%</em>
            </div>
          ))}
        </div>
      </section>
      <section className="twin">
        <MapCard title="Change confidence" src={r.images.confidence}
          note="Changed pixels coloured by how many independent indices (ΔNDVI, ΔNDWI, ΔNDBI) agree: green = weaker, red = strongly confirmed." />
        <div className="panel">
          <h3>Evidence check</h3>
          <div className="big-number">{r.metrics.corroborated_pct_of_changes}%</div>
          <p>of detected changes are backed by spectral evidence as well as a class switch (team's verification engine).</p>
          <div className="meta">
            <div><span>Raw changed pixels</span>{r.metrics.raw_changed_pct}%</div>
            <div><span>After 3×3 majority filter</span>{r.metrics.changed_pct}%</div>
            <div><span>Mean NDVI {r.year_before} → {r.year_after}</span>{r.metrics.mean_ndvi_before} → {r.metrics.mean_ndvi_after}</div>
          </div>
        </div>
      </section>
    </>
  );
}

/* ------------------------------------------------------------------ Performance */
function PerformancePage() {
  const [size, setSize] = useState(2048);
  const [data, setData] = useState(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const go = async () => {
    setBusy(true); setErr("");
    try { setData(await callApi(`/run-demo?width=${size}&height=${size}`, { method: "POST" })); }
    catch (e) { setErr(e.message); } finally { setBusy(false); }
  };
  const p = data?.performance;
  return (
    <>
      <section className="panel">
        <h3>Parallel processing benchmark</h3>
        <p>Runs <code>lulc_change_multiprocessing.py</code>: the same NDVI/NDWI/NDBI classifier run sequentially and across CPU cores with shared memory. A CUDA version (<code>lulc_change_cuda.cu</code>) is included for GPU machines.</p>
        <div className="form-grid">
          <label className="field"><span>Scene size (pixels per side)</span>
            <select value={size} onChange={(e) => setSize(+e.target.value)}>
              {[512, 1024, 2048, 4096].map((s) => <option key={s} value={s}>{s} × {s} ({(s * s / 1e6).toFixed(1)} M px)</option>)}
            </select>
          </label>
        </div>
        <button className="primary-button" onClick={go} disabled={busy}>{busy ? "Running benchmark…" : "Run benchmark →"}</button>
        {err && <div className="alert">⚠ {err}</div>}
      </section>
      {p && (
        <section className="stats-grid">
          <Stat title="Sequential" value={p.sequential_seconds} unit="s" icon="⏱" />
          <Stat title="Parallel" value={p.parallel_seconds} unit="s" icon="⚡" />
          <Stat title="Speed-up" value={p.speedup} unit="×" icon="🚀" sub={`Efficiency ${p.efficiency_percent}%`} />
          <Stat title="Throughput" value={p.throughput_mpixel_s} unit="Mpx/s" icon="▦" />
        </section>
      )}
      {data && <section className="panel"><h3>Raw output</h3><pre className="console">{data.output}</pre></section>}
    </>
  );
}

/* ------------------------------------------------------------------ About */
function AboutPage() {
  const steps = [
    ["Get two images", "Sentinel-2 L2A for the same months in both years (cloud-masked median of the clearest scenes), an upload, or the demo scene."],
    ["Spectral indices", "NDVI = (NIR−Red)/(NIR+Red), NDWI = (Green−NIR)/(Green+NIR), MNDWI = (Green−SWIR)/(Green+SWIR), NDBI = (SWIR−NIR)/(SWIR+NIR), BSI and redness."],
    ["Classify every pixel", "Water if NDWI > 0.2 (or MNDWI > 0.3); vegetation if NDVI > 0.4; otherwise built-up (grey, low redness) or bare soil (reddish-brown). 3×3 modal smoothing."],
    ["Detect change", "Pixels whose class differs between the two dates, cleaned with a 3×3 majority filter so isolated noise is ignored."],
    ["Measure", "Transition matrix (from → to), area of each class before and after, what each class gained and lost, in km²."],
    ["Verify", "Independent check: ΔNDVI, ΔNDWI and ΔNDBI must also support the change, giving a confidence score of 0–100."],
  ];
  return (
    <section className="panel">
      <h3>Pipeline</h3>
      <div className="steps">
        {steps.map(([t, d], i) => (
          <div className="step" key={t}><span>{i + 1}</span><div><b>{t}</b><p>{d}</p></div></div>
        ))}
      </div>
      <p className="hint">Thresholds are rule-based and may need tuning for a new region. Check results against ground truth (e.g. ESA WorldCover or field visits) before using them for decisions.</p>
    </section>
  );
}

function Empty({ goto }) {
  return (
    <section className="panel empty">
      <p>No analysis yet.</p>
      <button className="primary-button" onClick={() => goto("analyze")}>Run an analysis →</button>
    </section>
  );
}

const signed = (v) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(2);
const pct = (v) => (v === null || v === undefined ? "new" : `${v > 0 ? "+" : ""}${v.toFixed(1)}%`);
