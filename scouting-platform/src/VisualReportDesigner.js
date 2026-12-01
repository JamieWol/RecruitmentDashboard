import React, { useMemo, useRef, useState } from "react";
import { toPng } from "html-to-image";
import { ClubBadge } from "./ClubBadge";
import "./visualReportDesigner.css";

const PALETTES = {
  Plain: { page: "#ffffff", ink: "#172033", muted: "#617086", accent: "#15223b", soft: "#f0f3f7", line: "#d7deea" },
  Sunset: { page: "#fff8ef", ink: "#2b2030", muted: "#715b68", accent: "#cc297c", soft: "#f9e5ed", line: "#e7c7d5" },
  Floodlight: { page: "#101723", ink: "#f5f8ff", muted: "#b5c4d8", accent: "#2ee879", soft: "#1d2939", line: "#39485c" },
  Dugout: { page: "#f7f0dc", ink: "#1e2730", muted: "#69717a", accent: "#b3222d", soft: "#eee5cc", line: "#d4c9ad" },
  Pitch: { page: "#eef7f1", ink: "#18332a", muted: "#527465", accent: "#18854b", soft: "#dceee1", line: "#b7d5c0" },
};
const numberValue = (value) => {
  const n = Number(String(value ?? "").replace(/[%,$£€\s,]/g, ""));
  return Number.isFinite(n) ? n : null;
};
const reportValue = (report, ...keys) => {
  for (const key of keys) {
    const value = report?.[key] ?? report?.report?.[key];
    if (value !== undefined && value !== null && String(value).trim()) return value;
  }
  return "—";
};
const playerName = (report) => String(report?.player || report?.Name || report?.name || "Player").trim();
const playerClub = (report) => String(report?.player_club || report?.playerClub || report?.report?.player_club || report?.report?.playerClub || report?.team || report?.Team || report?.club || "Club not added").trim();
const metricDisplay = (value) => value === null ? "—" : Number.isInteger(value) ? String(value) : value.toFixed(1);

function TeamGraphic({ type, rows, teamKey, metricX, metricY, metricZ, threshold, highlighted, palette, labels }) {
  const values = rows.map((row) => ({ name: String(row[teamKey] || "Team"), x: numberValue(row[metricX]), y: numberValue(row[metricY]) })).filter((row) => row.x !== null && row.y !== null);
  if (!values.length) return <div className="vrd-empty">Choose two numeric measures to preview the chart.</div>;
  if (type === "venn") return <TeamVenn rows={rows} teamKey={teamKey} metrics={[metricX, metricY, metricZ]} threshold={threshold} palette={palette} />;
  if (type === "ranking") {
    const ranked = [...values].sort((a, b) => (b.y ?? 0) - (a.y ?? 0)).slice(0, 10);
    const max = Math.max(1, ...ranked.map((row) => row.y));
    return <div className="vrd-ranking">{ranked.map((row, i) => <div className="vrd-ranking-row" key={`${row.name}-${i}`}><span className="vrd-rank">{i + 1}</span><span className="vrd-rank-name"><ClubBadge club={row.name} size={18} />{row.name}</span><div className="vrd-track"><i style={{ width: `${Math.max(3, row.y / max * 100)}%`, background: row.name === highlighted ? palette.accent : palette.line }} /></div><b>{metricDisplay(row.y)}</b></div>)}</div>;
  }
  if (type === "comparison") {
    const selected = values.find((row) => row.name === highlighted) || values[0];
    const averageX = values.reduce((sum, row) => sum + row.x, 0) / values.length;
    const averageY = values.reduce((sum, row) => sum + row.y, 0) / values.length;
    return <div className="vrd-compare-metrics"><div className="vrd-compare-team"><ClubBadge club={selected.name} size={32} /><strong>{selected.name}</strong></div>{[[metricX, selected.x, averageX], [metricY, selected.y, averageY]].map(([name, value, average]) => { const max = Math.max(1, ...values.map((row) => row[name === metricX ? "x" : "y"])); return <div key={name}><span>{name}</span><div className="vrd-compare-track"><i style={{ width: `${Math.max(3, value / max * 100)}%`, background: palette.accent }} /><em style={{ left: `${Math.min(99, average / max * 100)}%` }} /></div><small>{selected.name}: {metricDisplay(value)} · Average: {metricDisplay(average)}</small></div>; })}</div>;
  }
  const minX = Math.min(...values.map((row) => row.x)); const maxX = Math.max(...values.map((row) => row.x));
  const minY = Math.min(...values.map((row) => row.y)); const maxY = Math.max(...values.map((row) => row.y));
  const px = (value, min, max) => 58 + (max === min ? 0.5 : (value - min) / (max - min)) * 680;
  const py = (value) => 352 - (maxY === minY ? 0.5 : (value - minY) / (maxY - minY)) * 292;
  return <svg className="vrd-scatter" viewBox="0 0 800 420" role="img" aria-label={`${metricX} versus ${metricY}`}>
    <line x1="58" y1="352" x2="758" y2="352" stroke={palette.line} /><line x1="58" y1="42" x2="58" y2="352" stroke={palette.line} />
    {[0, 1, 2, 3].map((i) => <g key={i}><line x1="58" x2="758" y1={64 + i * 92} y2={64 + i * 92} stroke={palette.line} opacity=".55"/><text x="48" y={68 + i * 92} textAnchor="end" fill={palette.muted} fontSize="11">{metricDisplay(maxY - (maxY - minY) * i / 3)}</text></g>)}
    {values.map((row, i) => { const selected = row.name === highlighted; const showLabel = labels === "All" || selected || (labels === "Standouts" && row.y >= maxY * .8); return <g key={`${row.name}-${i}`}><circle cx={px(row.x, minX, maxX)} cy={py(row.y)} r={selected ? 13 : 10} fill={palette.page} stroke={selected ? palette.accent : palette.line} strokeWidth={selected ? 3 : 1.5}/><foreignObject x={px(row.x, minX, maxX) - 8} y={py(row.y) - 8} width="16" height="16"><div xmlns="http://www.w3.org/1999/xhtml" className="vrd-scatter-badge"><ClubBadge club={row.name} size={16} /></div></foreignObject><title>{row.name}: {metricX} {metricDisplay(row.x)}, {metricY} {metricDisplay(row.y)}</title>{showLabel && <text x={px(row.x, minX, maxX) + 12} y={py(row.y) - 10} fill={palette.ink} fontSize="11">{row.name}</text>}</g>; })}
    <text x="408" y="398" textAnchor="middle" fill={palette.muted} fontSize="13">{metricX}</text><text transform="translate(15 200) rotate(-90)" textAnchor="middle" fill={palette.muted} fontSize="13">{metricY}</text>
  </svg>;
}

function TeamVenn({ rows, teamKey, metrics, threshold, palette }) {
  const validMetrics = metrics.filter(Boolean);
  if (validMetrics.length < 3) return <div className="vrd-empty">Choose three numeric measures for the Venn diagram.</div>;
  const cutoffs = validMetrics.map((metric) => {
    const values = rows.map((row) => numberValue(row[metric])).filter((value) => value !== null).sort((a, b) => a - b);
    const cutoffIndex = Math.min(values.length - 1, Math.max(0, Math.ceil(values.length * (threshold === "Top 25%" ? .75 : .5)) - 1));
    return values[cutoffIndex] ?? 0;
  });
  const groups = { a: [], b: [], c: [], ab: [], ac: [], bc: [], abc: [] };
  rows.forEach((row) => {
    const values = validMetrics.map((metric, i) => numberValue(row[metric]) !== null && numberValue(row[metric]) >= cutoffs[i]);
    const key = values.map(Boolean).map((value) => value ? "1" : "0").join("");
    const name = String(row[teamKey] || "");
    const group = { "100": "a", "010": "b", "001": "c", "110": "ab", "101": "ac", "011": "bc", "111": "abc" }[key];
    if (group && name) groups[group].push(name);
  });
  const regions = [["a", 7, 34], ["b", 75, 34], ["c", 41, 76], ["ab", 41, 23], ["ac", 25, 58], ["bc", 58, 58], ["abc", 42, 47]];
  return <div className="vrd-venn-wrap"><svg className="vrd-venn-svg" viewBox="0 0 800 440" aria-label="Teams meeting three metric criteria"><circle cx="300" cy="190" r="150" fill={palette.accent} fillOpacity=".10" stroke={palette.accent} strokeOpacity=".65" strokeWidth="2"/><circle cx="500" cy="190" r="150" fill="#d8528c" fillOpacity=".10" stroke="#d8528c" strokeOpacity=".65" strokeWidth="2"/><circle cx="400" cy="290" r="150" fill="#45a58b" fillOpacity=".12" stroke="#45a58b" strokeOpacity=".7" strokeWidth="2"/></svg>
    <div className="vrd-venn-caption vrd-venn-caption-a">{validMetrics[0]}</div><div className="vrd-venn-caption vrd-venn-caption-b">{validMetrics[1]}</div><div className="vrd-venn-caption vrd-venn-caption-c">{validMetrics[2]}</div>
    {regions.map(([key, left, top]) => <div className={`vrd-venn-region vrd-venn-region-${key}`} style={{ left: `${left}%`, top: `${top}%` }} key={key}><b>{groups[key].length || 0}</b><div>{groups[key].slice(0, 4).map((club) => <span title={club} key={club}><ClubBadge club={club} size={20} /></span>)}{groups[key].length > 4 && <small>+{groups[key].length - 4}</small>}</div></div>)}
    <p className="vrd-venn-note">Teams qualify when they meet the {threshold.toLowerCase()} threshold for each selected measure.</p>
  </div>;
}

function ScoutGraphic({ type, reports, selectedId, secondId, palette }) {
  const first = reports.find((report) => String(report.id || report.assignment_id) === String(selectedId)) || reports[0];
  if (!first) return <div className="vrd-empty">No published reports are loaded yet.</div>;
  if (type === "grade-distribution") {
    const counts = [1, 2, 3, 4, 5].map((grade) => ({ grade, count: reports.filter((report) => Number(report.report?.performance || report.performance) === grade).length }));
    const max = Math.max(1, ...counts.map((item) => item.count));
    return <div className="vrd-grade-chart">{counts.map((item) => <div key={item.grade}><span>{item.grade}/5</span><div><i style={{ width: `${Math.max(3, item.count / max * 100)}%`, background: palette.accent }} /></div><b>{item.count}</b></div>)}</div>;
  }
  if (type === "player-comparison") {
    const second = reports.find((report) => String(report.id || report.assignment_id) === String(secondId)) || reports.find((report) => playerName(report) !== playerName(first));
    const lines = [["Club", playerClub(first), second ? playerClub(second) : "—"], ["Position", reportValue(first, "position", "playedPosition"), second ? reportValue(second, "position", "playedPosition") : "—"], ["Performance", reportValue(first.report, "performance", "Performance"), second ? reportValue(second.report, "performance", "Performance") : "—"], ["Potential", reportValue(first.report, "potential", "Potential"), second ? reportValue(second.report, "potential", "Potential") : "—"]];
    return <div className="vrd-player-compare"><strong>{playerName(first)}</strong><strong>{second ? playerName(second) : "Choose another player"}</strong>{lines.map(([label, a, b]) => <React.Fragment key={label}><span>{label}</span><span>{label === "Club" ? <span className="vrd-club-line"><ClubBadge club={a} size={20}/>{a}</span> : a}</span><span>{label === "Club" && second ? <span className="vrd-club-line"><ClubBadge club={b} size={20}/>{b}</span> : b}</span></React.Fragment>)}</div>;
  }
  if (type === "report-list") return <div className="vrd-report-list">{reports.slice(0, 8).map((report, i) => <article key={report.id || report.assignment_id || i}><div><b>{playerName(report)}</b><span className="vrd-club-line"><ClubBadge club={playerClub(report)} size={18}/>{playerClub(report)} · {report.position || report.report?.playedPosition || "Position not added"}</span></div><div className="vrd-list-grades"><small>Potential <strong>{reportValue(report, "potential")}</strong></small><small>Performance <strong>{reportValue(report, "performance")}/5</strong></small></div></article>)}</div>;
  return <div className="vrd-player-card"><div className="vrd-player-card-kicker">PLAYER REPORT</div><h2>{playerName(first)}</h2><p className="vrd-club-line"><ClubBadge club={playerClub(first)} size={22}/>{playerClub(first)} · {reportValue(first, "position", "playedPosition")}</p><div className="vrd-player-card-grades"><div><small>Potential</small><strong>{reportValue(first, "potential")}</strong></div><div><small>Performance</small><strong>{reportValue(first, "performance")}/5</strong></div></div><div className="vrd-player-card-fixture"><small>FIXTURE</small><b>{reportValue(first, "game", "fixture_summary", "fixture")}</b><span>{reportValue(first, "date", "completed_at")}</span></div><blockquote>{reportValue(first.report, "conclusion", "Conclusion")}</blockquote></div>;
}

export default function VisualReportDesigner({ mode, rows = [], reports = [], teamKey = "Team", metrics = [], selectedTeam = "", defaultTitle = "Visual report" , onClose }) {
  const previewRef = useRef(null);
  const [activePanel, setActivePanel] = useState("Data");
  const [visual, setVisual] = useState(mode === "team" ? "scatter" : "player-card");
  const [theme, setTheme] = useState("Plain");
  const [accent, setAccent] = useState(PALETTES.Plain.accent);
  const [heading, setHeading] = useState(defaultTitle);
  const [subheading, setSubheading] = useState("");
  const [footer, setFooter] = useState("ScoutPro · Internal analysis");
  const [labels, setLabels] = useState("Standouts");
  const [metricX, setMetricX] = useState(metrics[0] || "");
  const [metricY, setMetricY] = useState(metrics[1] || metrics[0] || "");
  const [metricZ, setMetricZ] = useState(metrics[2] || metrics[0] || "");
  const [threshold, setThreshold] = useState("Top 50%");
  const [highlightedTeam, setHighlightedTeam] = useState(selectedTeam);
  const [search, setSearch] = useState("");
  const [selectedReportId, setSelectedReportId] = useState(String(reports[0]?.id || reports[0]?.assignment_id || ""));
  const [secondReportId, setSecondReportId] = useState(String(reports[1]?.id || reports[1]?.assignment_id || ""));
  const [notice, setNotice] = useState("");
  const palette = { ...PALETTES[theme], accent };
  const filteredRows = useMemo(() => {
    const q = search.trim().toLowerCase();
    return rows.filter((row) => !q || String(row[teamKey] || "").toLowerCase().includes(q));
  }, [rows, search, teamKey]);
  const filteredReports = useMemo(() => {
    const q = search.trim().toLowerCase();
    return reports.filter((report) => !q || [playerName(report), playerClub(report), report.position, report.report?.conclusion].join(" ").toLowerCase().includes(q));
  }, [reports, search]);
  const isTeam = mode === "team";
  const visualOptions = isTeam
    ? [["scatter", "Scatter plot"], ["ranking", "League ranking"], ["comparison", "Team comparison"], ["venn", "Venn diagram"]]
    : [["player-card", "Player report card"], ["grade-distribution", "Performance grades"], ["report-list", "Report overview"], ["player-comparison", "Compare players"]];
  const title = isTeam ? "Team Analysis Visual Designer" : "Scout Reports Visual Designer";
  const captureImage = async () => {
    if (!previewRef.current) return;
    try {
      const dataUrl = await toPng(previewRef.current, { pixelRatio: 2, backgroundColor: palette.page });
      const link = document.createElement("a");
      link.download = `${heading.trim().replace(/[^a-z0-9]+/gi, "-").replace(/^-|-$/g, "") || "scoutpro-visual"}.png`;
      link.href = dataUrl; link.click(); setNotice("PNG downloaded.");
    } catch (error) { setNotice(`Could not create the PNG: ${error.message || "try again"}`); }
  };
  const printPreview = () => window.print();
  return <div className="vrd-overlay" role="dialog" aria-modal="true" aria-label={title}>
    <header className="vrd-topbar"><button type="button" className="vrd-back" onClick={onClose}>← Back</button><div><strong>{title}</strong><small>{isTeam ? `${rows.length} teams · ${metrics.length} measures` : `${reports.length} published reports`}</small></div><div className="vrd-top-actions"><button type="button" onClick={printPreview}>Print / Save PDF</button><button type="button" className="vrd-export" onClick={captureImage}>Download PNG</button></div></header>
    <div className="vrd-workspace">
      <nav className="vrd-rail" aria-label="Designer panels">{["Data", "Style"].map((panel) => <button type="button" key={panel} className={activePanel === panel ? "active" : ""} onClick={() => setActivePanel(panel)}><span>{panel === "Data" ? "▦" : "◉"}</span>{panel}</button>)}</nav>
      <aside className="vrd-sidebar">
        <h2>{activePanel}</h2>
        {activePanel === "Data" ? <>
          <label><span>Visual</span><select value={visual} onChange={(event) => setVisual(event.target.value)}>{visualOptions.map(([value, label]) => <option value={value} key={value}>{label}</option>)}</select></label>
          {isTeam ? <>
            <label><span>Find a team</span><input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search teams" /></label>
            <label><span>Highlight team</span><select value={highlightedTeam} onChange={(event) => setHighlightedTeam(event.target.value)}><option value="">None</option>{filteredRows.map((row, index) => <option key={`${row[teamKey]}-${index}`} value={row[teamKey]}>{row[teamKey]}</option>)}</select></label>
            <label><span>Horizontal measure</span><select value={metricX} onChange={(event) => setMetricX(event.target.value)}>{metrics.map((metric) => <option key={metric}>{metric}</option>)}</select></label>
            <label><span>Vertical measure</span><select value={metricY} onChange={(event) => setMetricY(event.target.value)}>{metrics.map((metric) => <option key={metric}>{metric}</option>)}</select></label>
            {visual === "venn" && <>
              <label><span>Third measure</span><select value={metricZ} onChange={(event) => setMetricZ(event.target.value)}>{metrics.map((metric) => <option key={metric}>{metric}</option>)}</select></label>
              <label><span>Qualification threshold</span><select value={threshold} onChange={(event) => setThreshold(event.target.value)}><option>Top 50%</option><option>Top 25%</option></select></label>
            </>}
            <label><span>Team labels</span><select value={labels} onChange={(event) => setLabels(event.target.value)}><option>Standouts</option><option>All</option><option>Selected only</option></select></label>
          </> : <>
            <label><span>Find a player/report</span><input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search players" /></label>
            <label><span>Player</span><select value={selectedReportId} onChange={(event) => setSelectedReportId(event.target.value)}>{filteredReports.map((report, index) => <option key={report.id || report.assignment_id || index} value={String(report.id || report.assignment_id)}>{playerName(report)} · {playerClub(report)}</option>)}</select></label>
            {visual === "player-comparison" && <label><span>Compare with</span><select value={secondReportId} onChange={(event) => setSecondReportId(event.target.value)}>{filteredReports.map((report, index) => <option key={report.id || report.assignment_id || index} value={String(report.id || report.assignment_id)}>{playerName(report)}</option>)}</select></label>}
            <p className="vrd-help">The preview uses published scouting reports currently available to this account.</p>
          </>}
        </> : <>
          <label><span>Heading</span><input value={heading} onChange={(event) => setHeading(event.target.value)} /></label>
          <label><span>Subtitle</span><textarea rows="3" value={subheading} onChange={(event) => setSubheading(event.target.value)} placeholder="Add context for the visual" /></label>
          <label><span>Foot line</span><textarea rows="2" value={footer} onChange={(event) => setFooter(event.target.value)} /></label>
          <div className="vrd-theme-picker"><span>Theme</span><div>{Object.keys(PALETTES).map((name) => <button type="button" key={name} className={theme === name ? "active" : ""} onClick={() => { setTheme(name); setAccent(PALETTES[name].accent); }}><i style={{ background: PALETTES[name].accent }} />{name}</button>)}</div></div>
          <label className="vrd-color-control"><span>Accent colour</span><input type="color" value={accent} onChange={(event) => setAccent(event.target.value)} /></label>
        </>}
        {notice && <p className="vrd-notice" role="status">{notice}</p>}
      </aside>
      <section className="vrd-stage">
        <div className="vrd-stage-heading"><span>LIVE PREVIEW</span><small>{isTeam ? `${filteredRows.length} teams in view` : `${filteredReports.length} reports in view`}</small></div>
        <article className="vrd-page-preview" ref={previewRef} style={{ "--vrd-page": palette.page, "--vrd-ink": palette.ink, "--vrd-muted": palette.muted, "--vrd-accent": palette.accent, "--vrd-soft": palette.soft, "--vrd-line": palette.line }}>
          <div className="vrd-page-kicker">{isTeam ? "TEAM ANALYSIS" : "SCOUT REPORTS"}</div><h1>{heading || (isTeam ? "Team Analysis" : "Scout Report")}</h1>{subheading && <p className="vrd-subheading">{subheading}</p>}
          {isTeam ? <TeamGraphic type={visual} rows={filteredRows} teamKey={teamKey} metricX={metricX} metricY={metricY} metricZ={metricZ} threshold={threshold} highlighted={highlightedTeam} palette={palette} labels={labels} /> : <ScoutGraphic type={visual} reports={filteredReports} selectedId={selectedReportId} secondId={secondReportId} palette={palette} />}
          <footer>{footer}<span>Created with ScoutPro</span></footer>
        </article>
      </section>
    </div>
  </div>;
}
