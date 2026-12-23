import React, { useEffect, useMemo, useRef, useState } from "react";
import Papa from "papaparse";
import * as XLSX from "xlsx";
import { toPng } from "html-to-image";
import jsPDF from "jspdf";
import { ClubBadge } from "./ClubBadge";
import { clubBadgePathFor } from "./clubBadgePaths";
import { supabase } from "./supabaseClient";
import { useAuth } from "./AuthContext";
import "./visualReportDesigner.css";

const PALETTES = {
  Plain: { page: "#ffffff", ink: "#172033", muted: "#617086", accent: "#15223b", soft: "#f0f3f7", line: "#d7deea" },
  House: { page: "#fffdfa", ink: "#10264b", muted: "#536a8b", accent: "#ed612e", soft: "#f3ead6", line: "#d6cdb9" },
  Sunset: { page: "#fff8ef", ink: "#2b2030", muted: "#715b68", accent: "#cc297c", soft: "#f9e5ed", line: "#e7c7d5" },
  Floodlight: { page: "#101723", ink: "#f5f8ff", muted: "#b5c4d8", accent: "#2ee879", soft: "#1d2939", line: "#39485c" },
  Dugout: { page: "#f7f0dc", ink: "#1e2730", muted: "#69717a", accent: "#b3222d", soft: "#eee5cc", line: "#d4c9ad" },
  Pitch: { page: "#eef7f1", ink: "#18332a", muted: "#527465", accent: "#18854b", soft: "#dceee1", line: "#b7d5c0" },
  Dossier: { page: "#f5f0e5", ink: "#27211e", muted: "#766c5e", accent: "#bd261e", soft: "#ebe3d4", line: "#d4c9b7" },
  Programme: { page: "#f4ead4", ink: "#132750", muted: "#5d6e8c", accent: "#cf0e2c", soft: "#e9dcc2", line: "#d7c9ae" },
  "Back page": { page: "#f7f5ed", ink: "#171717", muted: "#69665f", accent: "#151515", soft: "#e9e7df", line: "#d7d4ca" },
};
const PAGE_LAYOUTS = { Portrait: "portrait", Square: "square", Story: "story", Wide: "wide" };
const numberValue = (value) => {
  const n = Number(String(value ?? "").replace(/[%,$£€\s,]/g, ""));
  return Number.isFinite(n) ? n : null;
};
const blendColor = (from, to, amount) => {
  const channel = (hex, offset) => parseInt(hex.slice(offset, offset + 2), 16);
  const t = Math.max(0, Math.min(1, amount));
  return `#${[1, 3, 5].map((offset) => Math.round(channel(from, offset) + (channel(to, offset) - channel(from, offset)) * t).toString(16).padStart(2, "0")).join("")}`;
};
const readableTextFor = (hex) => {
  const channels = [1, 3, 5].map((offset) => parseInt(hex.slice(offset, offset + 2), 16) / 255);
  const [r, g, b] = channels.map((channel) => channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4);
  const luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  return (1.05 / (luminance + 0.05)) >= ((luminance + 0.05) / 0.05) ? "#ffffff" : "#172033";
};
const trafficLightColor = (score, redAt, amberAt) => score <= redAt
  ? "#ef5350"
  : score < amberAt
    ? blendColor("#ef5350", "#f5b942", (score - redAt) / Math.max(1, amberAt - redAt))
    : blendColor("#f5b942", "#24d17e", (score - amberAt) / Math.max(1, 100 - amberAt));
const reportValue = (report, ...keys) => {
  for (const key of keys) {
    const value = report?.[key] ?? report?.report?.[key];
    if (value !== undefined && value !== null && String(value).trim()) return value;
  }
  return "—";
};
const playerName = (report) => String(report?.player || report?.Name || report?.name || "Player").trim();
const dataPlayerName = (player) => String(player?.["Player Name"] || player?.["Full Player Name"] || player?.["Display Name"] || player?.Player || player?.name || "Player").trim();
// Keep a detached copy so replacing the uploaded comparison data cannot mutate
// the rows captured by a saved dossier.
const cloneDossierSnapshot = (value) => {
  if (!Array.isArray(value)) return [];
  try { return JSON.parse(JSON.stringify(value)); } catch { return value.map((item) => ({ ...item })); }
};
const dataPlayerClub = (player) => {
  if (!player) return "";
  const excluded = /league|competition|opponent|opposition|previous|former|next|country|nationality/i;
  const preferred = ["Team", "team", "Club", "club", "Squad", "squad", "Team Name", "team_name", "teamName", "Player Team", "player_team", "Player Club", "player_club", "Club Name", "club_name", "clubName", "Current Team", "current_team", "currentTeam", "Current Club", "current_club", "currentClub", "Current Team Name", "Current Club Name"];
  const firstValue = (keys) => keys.map((key) => player[key]).find((value) => value !== undefined && value !== null && String(value).trim() && String(value).trim() !== "—");
  const known = firstValue(preferred);
  if (known) return String(known).trim();
  const dynamicKey = Object.keys(player).find((key) => !excluded.test(key) && !/badge|logo|image|crest|url|_id\b/i.test(key) && /team|club|squad/i.test(key) && String(player[key] ?? "").trim() && String(player[key]).trim() !== "—");
  return dynamicKey ? String(player[dynamicKey]).trim() : "";
};
const dataPlayerBadgeUrl = (player) => {
  const badgeKeys = ["Team Badge", "teamBadge", "team_badge", "Team Badge URL", "team_badge_url", "team_badge_path", "Club Badge", "clubBadge", "club_badge", "club_badge_path", "Badge URL", "badge_url", "team_logo", "Team Logo", "team_logo_url", "club_logo", "Club Logo", "club_logo_url", "Logo URL", "logo_url", "crest", "crest_url", "Crest URL"];
  const raw = badgeKeys.map((key) => player?.[key]).find((value) => typeof value === "string" && value.trim());
  if (!raw) return "";
  if (/^https?:\/\//i.test(raw.trim())) return raw.trim();
  if (/^(?:logos|badges)\//i.test(raw.trim())) return supabase.storage.from("Club Badges").getPublicUrl(raw.trim()).data?.publicUrl || "";
  return "";
};
const dataPlayerPhoto = (player) => ["Photo", "photo", "_photoUrl", "photoUrl", "photo_url", "playerPhoto", "player_photo", "player_photo_url", "playerPhotoUrl", "profile_photo", "profilePhoto", "profile_picture", "headshot", "headshot_url", "Image", "image", "imageUrl", "image_url", "Photo URL", "Photo Url", "Image URL"]
  .map((key) => player?.[key]).find((value) => typeof value === "string" && value.trim()) || "";
const playerPhotoPath = (name) => String(name || "").trim().split(/\s+/).filter(Boolean).map((part) => part.normalize("NFD").replace(/[̀-ͯ]/g, "").replace(/[^a-zA-Z0-9]+/g, "_").replace(/^_+|_+$/g, "").toLowerCase()).join("_");
const playerClub = (report) => String(report?.player_club || report?.playerClub || report?.report?.player_club || report?.report?.playerClub || report?.team || report?.Team || report?.club || "Club not added").trim();
const reportBullets = (report, key) => {
  const value = reportValue(report, key);
  if (value === "—") return [];
  return String(value).split(/\r?\n|•|\s+[;|]\s+/).map((item) => item.replace(/^\s*[-*•]+\s*/, "").trim()).filter(Boolean);
};
const metricDisplay = (value) => value === null ? "—" : Number.isInteger(value) ? String(value) : value.toFixed(1);
const TEAM_DOSSIER_STAT_LABELS = ["Goals", "Goals Conceded", "Goal Difference", "Points", "League Position"];
const findTeamColumn = (rows, fallback = "Team") => {
  const keys = Object.keys(rows?.[0] || {});
  return keys.find((key) => /^(team|club|squad|side|team name|club name)$/i.test(key)) || fallback;
};
const teamDossierStats = (stats = []) => TEAM_DOSSIER_STAT_LABELS.map((label) => {
  const aliases = label === "Goals" ? ["goals", "goals for"] : label === "Goals Conceded" ? ["goals conceded", "goals against"] : label === "Goal Difference" ? ["goal difference", "goal diff"] : label === "League Position" ? ["league position", "position"] : [label.toLowerCase()];
  const match = stats.find((stat) => aliases.includes(String(stat?.label || "").trim().toLowerCase()));
  return { label, value: match?.value || "" };
});
const teamDossierStatsWithGoalDifference = (stats = []) => {
  const goals = String(stats[0]?.value ?? "").trim();
  const conceded = String(stats[1]?.value ?? "").trim();
  const goalsValue = goals ? numberValue(goals) : null;
  const concededValue = conceded ? numberValue(conceded) : null;
  const difference = goalsValue === null || concededValue === null ? "" : String(goalsValue - concededValue);
  return stats.map((stat, index) => index === 2 ? { ...stat, value: difference } : stat);
};
const metricScoreLabel = (row, metric) => {
  const raw = row?.[metric];
  if (raw === null || raw === undefined || String(raw).trim() === "") return "—";
  const value = numberValue(raw);
  return value === null ? String(raw).trim() : value.toFixed(2);
};
const lowerIsBetter = (metric) => /against|conceded|\bshots?\s+faced\b|fouls?|turnovers?|loss(?:es)?|errors?|miscontrol|dispossessed|yellow cards?|red cards?/i.test(String(metric));
const metricCategory = (metric) => {
  // Non-penalty metrics are open-play metrics; remove that qualifier before testing for penalty/set-piece terms.
  const name = String(metric).replace(/\bnon[\s-]*penalt(?:y|ies)\b/gi, "");
  if (/\b(?:d|i)fks?\b|set.?pieces?|dead.?balls?|corners?|free.?kicks?|penalt(?:y|ies)|throw.?ins?/i.test(name)) return "Set-pieces";
  if (/\bshots?\s+(?:faced|against|conceded)\b/i.test(name)) return "Defending";
  if (/dribbles?.*(?:successfully\s+)?defen(?:ded|ding)|(?:successfully\s+)?defen(?:ded|ding).*dribbles?/i.test(name)) return "Defending";
  if (/xg\s*assisted|deep progressions?|goals?|shots?|finishing|scoring|npxg/i.test(name)) return "Attacking";
  if (/successful dribbles?|dribble|carry|on the ball|ball retention|ball control|possession|\bobv\b|xg.?buildup/i.test(name)) return "On The Ball";
  if (/pass|cross|assist|key ball|chance creat|through ball|long ball|switch|progression|build.?up/i.test(name)) return "Passing";
  if (/\bshots?\s+(?:faced|against|conceded)\b|\bppda\b|aggressive actions?|defensive actions?|tackl|interception|defen|duel|aerial|block|clearance|recover|pressure|pressing|foul|dispossess/i.test(name)) return "Defending";
  return "Attacking";
};
const vennCutoff = (rows, metric, threshold) => {
  const values = rows.map((row) => numberValue(row[metric])).filter((value) => value !== null).sort((a, b) => a - b);
  const cutoffIndex = Math.min(values.length - 1, Math.max(0, lowerIsBetter(metric)
    ? Math.floor(values.length * (threshold === "Top 25%" ? .25 : .5))
    : Math.ceil(values.length * (threshold === "Top 25%" ? .75 : .5)) - 1));
  return values[cutoffIndex] ?? 0;
};
const isVennQualified = (row, metric, cutoff) => {
  const value = numberValue(row[metric]);
  return value !== null && (lowerIsBetter(metric) ? value <= cutoff : value >= cutoff);
};
const getMiddleTeams = (rows, teamKey, metrics, threshold) => {
  const unique = [...new Set(metrics.filter(Boolean))];
  if (unique.length < 3) return [];
  const cutoffs = unique.map((metric) => vennCutoff(rows, metric, threshold));
  return rows.filter((row) => unique.every((metric, i) => isVennQualified(row, metric, cutoffs[i]))).map((row) => String(row[teamKey] || "")).filter(Boolean);
};
const visualDescriptions = {
  scatter: "Compare two measures across the data.",
  "team-ranks": "See every team’s league rank, grouped by phase of play.",
  ranking: "Rank teams by the selected measure.",
  comparison: "Compare one team with the league average.",
  pizza: "Show selected metrics as radial slices.",
  venn: "Find teams meeting overlapping criteria.",
  radar: "Compare a player’s profile across metrics.",
  "metric-bars": "Compare player percentile scores.",
  "head-to-head": "Compare up to three players across the same measures.",
  scorecard: "Compare player metrics in a colour-scaled table.",
  "player-ranking": "Rank players with a league-average reference line.",
  "player-card": "Create a player report card.",
  "grade-distribution": "Show the spread of performance grades.",
  "report-list": "Summarise multiple published reports.",
  "player-comparison": "Compare two players side by side.",
};
const visualSymbols = { scatter: "••", ranking: "▰", comparison: "↔", pizza: "◔", venn: "◎", radar: "✳", "metric-bars": "▤", "head-to-head": "⇄", scorecard: "▦", "player-ranking": "▰", "player-card": "▣", "grade-distribution": "▥", "report-list": "☷", "player-comparison": "⇄" };

function TeamMetricRanks({ rows, teamKey, metrics, highlighted, palette }) {
  const order = ["Attacking", "Passing", "On The Ball", "Defending", "Set-pieces"];
  const groups = order.map((category) => ({ category, entries: metrics.filter((metric) => metricCategory(metric) === category).map((metric) => {
    const ranked = rows.map((row) => ({ team: String(row[teamKey] || "Team"), value: numberValue(row[metric]) })).filter((entry) => entry.value !== null).sort((a, b) => lowerIsBetter(metric) ? a.value - b.value : b.value - a.value);
    const at = ranked.findIndex((entry) => entry.team === highlighted);
    return { metric, rank: at < 0 ? null : at + 1, total: ranked.length, value: at < 0 ? null : ranked[at].value };
  }).filter((entry) => entry.total) })).filter((group) => group.entries.length);
  if (!groups.length) return <div className="vrd-empty">No numeric team metrics are available to rank.</div>;
  return <div className="vrd-team-ranks">{groups.map(({ category, entries }) => <section key={category}><h2>{category}</h2><div className="vrd-team-ranks-grid">{entries.map(({ metric, rank, total, value }) => <article key={metric}><span>{metric}</span><strong>{rank ? `${rank}${rank === 1 ? "st" : rank === 2 ? "nd" : rank === 3 ? "rd" : "th"}` : "—"}<small> / {total}</small></strong><div><i style={{ width: `${rank ? (1 - (rank - 1) / Math.max(1, total)) * 100 : 0}%`, background: palette.accent }} /></div><small>{rank ? `${highlighted}: ${metricDisplay(value)}` : "Team not ranked in this dataset"}</small></article>)}</div></section>)}</div>;
}

function TeamDataScatter({ rows, teamKey, metricX, metricY, highlighted, palette, labels = "All" }) {
  const points = rows.map((row) => ({ row, name: String(row[teamKey] || "Team"), x: numberValue(row[metricX]), y: numberValue(row[metricY]) })).filter((point) => point.x !== null && point.y !== null);
  if (points.length < 2) return <div className="vrd-empty">Choose two measures with numeric data to make the team scatter chart.</div>;
  const averageX = points.reduce((sum, point) => sum + point.x, 0) / points.length;
  const averageY = points.reduce((sum, point) => sum + point.y, 0) / points.length;
  const minX = Math.min(...points.map((point) => point.x)); const maxX = Math.max(...points.map((point) => point.x));
  const minY = Math.min(...points.map((point) => point.y)); const maxY = Math.max(...points.map((point) => point.y));
  const padX = Math.max((maxX - minX) * .08, .01); const padY = Math.max((maxY - minY) * .08, .01);
  const xMin = minX - padX; const xMax = maxX + padX; const yMin = minY - padY; const yMax = maxY + padY;
  const xPercent = (value) => Math.max(0, Math.min(100, (value - xMin) / Math.max(.0001, xMax - xMin) * 100));
  const yPercent = (value) => Math.max(0, Math.min(100, 100 - (value - yMin) / Math.max(.0001, yMax - yMin) * 100));
  const isShowTeamLabel = (point) => labels === "All" || point.name === highlighted || (labels === "Standouts" && point.y >= maxY * .8);
  const averageLeft = xPercent(averageX); const averageTop = yPercent(averageY);
  const strongQuadrant = `${!lowerIsBetter(metricX) ? "right" : "left"}-${!lowerIsBetter(metricY) ? "top" : "bottom"}`;
  const findingLabels = { "right-top": "Strong in both", "right-bottom": `Strong in ${metricX}`, "left-top": `Strong in ${metricY}`, "left-bottom": "Below average" };
  const xTicks = Array.from({ length: 5 }, (_, i) => xMin + (xMax - xMin) * i / 4);
  const yTicks = Array.from({ length: 5 }, (_, i) => yMin + (yMax - yMin) * i / 4);
  const labelPositions = {};
  const occupied = [];
  points.map((point, index) => ({ point, index })).sort((a, b) => Number(b.point.name === highlighted) - Number(a.point.name === highlighted)).forEach(({ point, index }) => {
    if (!isShowTeamLabel(point)) return;
    const px = xPercent(point.x) * 7; const py = yPercent(point.y) * 3.9;
    const width = Math.min(190, Math.max(50, point.name.length * 5.1)); const height = 15; let best = null;
    const candidates = [];
    for (const distance of [0, 10, 20, 34, 50, 68]) candidates.push([px + 16 + distance, py - height / 2], [px - width - 16 - distance, py - height / 2], [px - width / 2, py - height - 16 - distance], [px - width / 2, py + 16 + distance]);
    candidates.forEach(([rawX, rawY]) => {
      const x = Math.max(0, Math.min(700 - width, rawX)); const y = Math.max(24, Math.min(390 - height, rawY));
      const box = { x, y, width, height };
      const collisions = occupied.reduce((sum, other) => sum + (box.x < other.x + other.width + 3 && box.x + box.width + 3 > other.x && box.y < other.y + other.height + 3 && box.y + box.height + 3 > other.y ? 1 : 0), 0);
      const score = collisions * 10000 + Math.hypot(x + width / 2 - px, y + height / 2 - py);
      if (!best || score < best.score) best = { ...box, score };
    });
    if (best) { labelPositions[index] = best; occupied.push(best); }
  });
  return <section className="vrd-scatter-report vrd-team-scatter" aria-label={`${metricX} versus ${metricY} team scatter chart`}>
    <div className="vrd-scatter-metric-caption">{metricY}</div>
    <div className="vrd-scatter-plot-shell"><div className="vrd-scatter-y-ticks">{[...yTicks].reverse().map((tick, index) => <span key={index}>{Number(tick).toFixed(2)}</span>)}</div><div className="vrd-scatter-plot" style={{ "--avg-x": `${averageLeft}%`, "--avg-y": `${averageTop}%` }}>
      <div className="vrd-scatter-quadrants" style={{ gridTemplateColumns: `${averageLeft}% ${100 - averageLeft}%`, gridTemplateRows: `${averageTop}% ${100 - averageTop}%` }}><span className={`vrd-scatter-zone top-left${strongQuadrant === "left-top" ? " is-strong" : ""}`}>{findingLabels["left-top"]}</span><span className={`vrd-scatter-zone top-right${strongQuadrant === "right-top" ? " is-strong" : ""}`}>{findingLabels["right-top"]}</span><span className={`vrd-scatter-zone bottom-left${strongQuadrant === "left-bottom" ? " is-strong" : ""}`}>{findingLabels["left-bottom"]}</span><span className={`vrd-scatter-zone bottom-right${strongQuadrant === "right-bottom" ? " is-strong" : ""}`}>{findingLabels["right-bottom"]}</span></div>
      <span className="vrd-scatter-average-x"/><span className="vrd-scatter-average-y"/><span className="vrd-scatter-avg-label x">AVG {averageX.toFixed(2)}</span><span className="vrd-scatter-avg-label y">AVG {averageY.toFixed(2)}</span>
      {points.map((point, index) => { const selected = point.name === highlighted; const label = labelPositions[index]; return <React.Fragment key={`${point.name}-${index}`}><span className={`vrd-scatter-point${selected ? " is-selected" : ""}`} style={{ left: `${xPercent(point.x)}%`, top: `${yPercent(point.y)}%` }} title={`${point.name}: ${metricX} ${metricDisplay(point.x)} · ${metricY} ${metricDisplay(point.y)}`}><ClubBadge club={point.name} size={selected ? 23 : 19}/></span>{label && <small className="vrd-scatter-point-label" title={point.name} style={{ left: `${label.x / 7}%`, top: `${label.y / 3.9}%`, width: `${label.width / 7}%` }}>{point.name}</small>}</React.Fragment>; })}
    </div></div><div className="vrd-scatter-x-ticks">{xTicks.map((tick, index) => <span key={index}>{Number(tick).toFixed(2)}</span>)}</div><div className="vrd-scatter-x-title">{metricX}</div><p className="vrd-scatter-report-footer">All {points.length} teams shown. Dotted lines mark the league average.</p>
  </section>;
}

function TeamGraphic({ type, rows, teamKey, metricX, metricY, metricZ, threshold, highlighted, highlightedMiddleTeam, vennColors, highlightVennCenter, pizzaMetrics, pizzaColor, averageColor, showAverage, pizzaCaption, palette, labels, metrics = [] }) {
  if (type === "team-ranks") return <TeamMetricRanks rows={rows} teamKey={teamKey} metrics={metrics} highlighted={highlighted} palette={palette} />;
  if (type === "scatter") return <TeamDataScatter rows={rows} teamKey={teamKey} metricX={metricX} metricY={metricY} highlighted={highlighted} palette={palette} labels={labels} />;
  if (type === "pizza") return <TeamPizza rows={rows} teamKey={teamKey} metrics={metrics} selectedTeam={highlighted} selectedMetrics={pizzaMetrics} pizzaColor={pizzaColor} averageColor={averageColor} showAverage={showAverage} caption={pizzaCaption} palette={palette} />;
  const values = rows.map((row) => ({ name: String(row[teamKey] || "Team"), x: numberValue(row[metricX]), y: numberValue(row[metricY]) })).filter((row) => row.x !== null && row.y !== null);
  if (!values.length) return <div className="vrd-empty">Choose two numeric measures to preview the chart.</div>;
  if (type === "venn") return <TeamVenn rows={rows} teamKey={teamKey} metrics={[metricX, metricY, metricZ]} threshold={threshold} highlightedTeam={highlighted} highlightedMiddleTeam={highlightedMiddleTeam} colors={vennColors} highlightCenter={highlightVennCenter} palette={palette} />;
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
  const px = (value, min, max) => 66 + (max === min ? 0.5 : (value - min) / (max - min)) * 674;
  const py = (value) => 392 - (maxY === minY ? 0.5 : (value - minY) / (maxY - minY)) * 326;
  const pointPositions = values.map((row) => ({ x: px(row.x, minX, maxX), y: py(row.y) }));
  const visibleLabelIndices = values.map((row, index) => ({ row, index, selected: row.name === highlighted, show: labels === "All" || row.name === highlighted || (labels === "Standouts" && row.y >= maxY * .8) })).filter((item) => item.show).sort((a, b) => Number(b.selected) - Number(a.selected));
  const placedLabels = [];
  const labelPositions = {};
  visibleLabelIndices.forEach(({ row, index }) => {
    const point = pointPositions[index];
    const width = Math.min(170, Math.max(48, row.name.length * 5.5 + 12));
    const height = 18;
    const candidates = [];
    for (const distance of [0, 16, 30, 46, 64]) {
      candidates.push(
        [point.x + 12 + distance, point.y - 23], [point.x + 12 + distance, point.y - 9], [point.x + 12 + distance, point.y + 5],
        [point.x - width - 12 - distance, point.y - 23], [point.x - width - 12 - distance, point.y - 9], [point.x - width - 12 - distance, point.y + 5],
        [point.x - width / 2, point.y - 30 - distance], [point.x - width / 2, point.y + 12 + distance],
      );
    }
    let best = null;
    for (const [rawX, rawY] of candidates) {
      const x = Math.max(63, Math.min(744 - width, rawX));
      const y = Math.max(47, Math.min(414 - height, rawY));
      const box = { x, y, width, height };
      const labelCollisions = placedLabels.filter((other) => box.x < other.x + other.width + 3 && box.x + box.width + 3 > other.x && box.y < other.y + other.height + 3 && box.y + box.height + 3 > other.y).length;
      const pointCollisions = pointPositions.filter((other, otherIndex) => otherIndex !== index && other.x >= x - 10 && other.x <= x + width + 10 && other.y >= y - 8 && other.y <= y + height + 8).length;
      const score = labelCollisions * 10000 + pointCollisions * 100 + Math.hypot(x + width / 2 - point.x, y + height / 2 - point.y);
      if (!best || score < best.score) best = { ...box, score };
      if (score < 100) break;
    }
    const finalBox = { x: best.x, y: best.y, width, height };
    labelPositions[index] = finalBox;
    placedLabels.push(finalBox);
  });
  return <svg className="vrd-scatter" viewBox="0 0 800 480" role="img" aria-label={`${metricX} versus ${metricY}`}>
    <line x1="58" y1="414" x2="758" y2="414" stroke={palette.line} /><line x1="58" y1="42" x2="58" y2="414" stroke={palette.line} />
    {[0, 1, 2, 3].map((i) => <g key={i}><line x1="58" x2="758" y1={72 + i * 103} y2={72 + i * 103} stroke={palette.line} opacity=".7"/><text x="48" y={76 + i * 103} textAnchor="end" fill={palette.muted} fontSize="11">{metricDisplay(maxY - (maxY - minY) * i / 3)}</text></g>)}
    {values.map((row, i) => { const selected = row.name === highlighted; const point = pointPositions[i]; const label = labelPositions[i]; return <g key={`${row.name}-${i}`}><circle cx={point.x} cy={point.y} r={selected ? 13 : 10} fill={palette.page} stroke={selected ? palette.accent : palette.line} strokeWidth={selected ? 3 : 1.5}/><foreignObject x={point.x - 8} y={point.y - 8} width="16" height="16"><div xmlns="http://www.w3.org/1999/xhtml" className="vrd-scatter-badge"><ClubBadge club={row.name} size={12} /></div></foreignObject><title>{row.name}: {metricX} {metricDisplay(row.x)}, {metricY} {metricDisplay(row.y)}</title>{label && <g><rect x={label.x} y={label.y} width={label.width} height={label.height} rx="4" fill={palette.page} fillOpacity=".94" stroke={selected ? palette.accent : palette.line} strokeWidth={selected ? 1.5 : 1}/><text x={label.x + 6} y={label.y + 12.5} fill={palette.ink} fontSize="10" fontWeight={selected ? "700" : "500"}>{row.name}</text></g>}</g>; })}
    <text x="408" y="460" textAnchor="middle" fill={palette.muted} fontSize="13">{metricX}</text><text transform="translate(15 228) rotate(-90)" textAnchor="middle" fill={palette.muted} fontSize="13">{metricY}</text>
  </svg>;
}

function VennArcCaption({ pathId, metric, threshold }) {
  const label = `${metric} · ${threshold.toLowerCase()}`;
  return <text className="vrd-venn-arc-label" textLength={label.length * 4.8 > 250 ? 250 : undefined} lengthAdjust="spacingAndGlyphs"><textPath href={`#${pathId}`} startOffset="50%" textAnchor="middle">{label}</textPath></text>;
}

function VennPairwiseFills({ prefix, colors }) {
  const circle = { a: { cx: 300, cy: 190 }, b: { cx: 500, cy: 190 }, c: { cx: 400, cy: 290 } };
  const pairs = [
    { key: "ab", clip: "a", fill: "b", exclude: "c", color: blendColor(colors.a || "#68aa5d", colors.b || "#df82aa", 0.5) },
    { key: "ac", clip: "a", fill: "c", exclude: "b", color: blendColor(colors.a || "#68aa5d", colors.c || "#6ab5a1", 0.5) },
    { key: "bc", clip: "b", fill: "c", exclude: "a", color: blendColor(colors.b || "#df82aa", colors.c || "#6ab5a1", 0.5) },
  ];
  return <>
    <defs>{["a", "b", "c"].map((key) => <clipPath id={`${prefix}-clip-${key}`} clipPathUnits="userSpaceOnUse" key={`clip-${key}`}><circle {...circle[key]} r="150" /></clipPath>)}{pairs.map((pair) => <mask id={`${prefix}-mask-${pair.key}`} key={`mask-${pair.key}`} maskUnits="userSpaceOnUse" x="0" y="0" width="800" height="440"><rect width="800" height="440" fill="white"/><circle {...circle[pair.exclude]} r="150" fill="black"/></mask>)}</defs>
    {pairs.map((pair) => <g key={pair.key} clipPath={`url(#${prefix}-clip-${pair.clip})`} mask={`url(#${prefix}-mask-${pair.key})`}><circle {...circle[pair.fill]} r="150" fill={pair.color} fillOpacity=".28"/></g>)}
  </>;
}

function TeamVenn({ rows, teamKey, metrics, threshold, highlightedTeam, highlightedMiddleTeam, colors, highlightCenter, palette }) {
  const validMetrics = metrics.filter(Boolean);
  if (validMetrics.length < 3) return <div className="vrd-empty">Choose three numeric measures for the Venn diagram.</div>;
  const distinctMetrics = [...new Set(validMetrics)];
  if (distinctMetrics.length < 3) return <div className="vrd-empty">Choose three different numeric measures for the Venn diagram.</div>;
  const cutoffs = distinctMetrics.map((metric) => vennCutoff(rows, metric, threshold));
  const groups = { a: [], b: [], c: [], ab: [], ac: [], bc: [], abc: [] };
  rows.forEach((row) => {
    const values = distinctMetrics.map((metric, i) => isVennQualified(row, metric, cutoffs[i]));
    const key = values.map(Boolean).map((value) => value ? "1" : "0").join("");
    const name = String(row[teamKey] || "");
    const group = { "100": "a", "010": "b", "001": "c", "110": "ab", "101": "ac", "011": "bc", "111": "abc" }[key];
    if (group && name) groups[group].push(name);
  });
  const regions = [["a", 27, 42], ["b", 73, 42], ["c", 50, 87], ["ab", 50, 23], ["ac", 39, 65], ["bc", 61, 65], ["abc", 50, 49]];
  return <div className="vrd-venn-wrap"><svg className="vrd-venn-svg" viewBox="0 0 800 440" role="img" aria-label="Teams meeting three metric criteria"><defs><path id="vrd-team-arc-a" d="M 138 190 A 162 162 0 0 1 300 28"/><path id="vrd-team-arc-b" d="M 500 28 A 162 162 0 0 1 662 190"/><path id="vrd-team-arc-c" d="M 238 290 A 162 162 0 0 0 562 290"/></defs><circle cx="300" cy="190" r="150" fill={colors.a || "#68aa5d"} fillOpacity=".12" stroke={colors.a || "#68aa5d"} strokeOpacity=".8" strokeWidth="2"/><circle cx="500" cy="190" r="150" fill={colors.b || "#df82aa"} fillOpacity=".12" stroke={colors.b || "#df82aa"} strokeOpacity=".8" strokeWidth="2"/><circle cx="400" cy="290" r="150" fill={colors.c || "#6ab5a1"} fillOpacity=".12" stroke={colors.c || "#6ab5a1"} strokeOpacity=".8" strokeWidth="2"/><VennPairwiseFills prefix="vrd-team" colors={colors}/>{highlightCenter && groups.abc.length > 0 && <path d="M 443.54 146.46 A 150 150 0 0 1 400 301.80 A 150 150 0 0 1 356.46 146.46 A 150 150 0 0 1 443.54 146.46 Z" fill={colors.center || "#e93697"} fillOpacity=".92" stroke={palette.page} strokeWidth="1.5"/>}<VennArcCaption pathId="vrd-team-arc-a" metric={distinctMetrics[0]} threshold={threshold}/><VennArcCaption pathId="vrd-team-arc-b" metric={distinctMetrics[1]} threshold={threshold}/><VennArcCaption pathId="vrd-team-arc-c" metric={distinctMetrics[2]} threshold={threshold}/></svg>
    {regions.map(([key, left, top]) => <div className={`vrd-venn-region vrd-venn-region-${key}`} style={{ left: `${left}%`, top: `${top}%` }} key={key}><div>{groups[key].map((club, index) => { const matches = (candidate) => candidate && String(candidate).trim().toLocaleLowerCase() === String(club).trim().toLocaleLowerCase(); const isSelected = matches(highlightedTeam); const isMiddleHighlight = key === "abc" && matches(highlightedMiddleTeam); return <span className={`vrd-venn-team-item${isSelected ? " is-selected" : ""}${isMiddleHighlight ? " is-middle-highlight" : ""}`} title={club} key={`${club}-${index}`}><ClubBadge club={club} size={23}/><small>{club}</small></span>; })}</div></div>)}
    <p className="vrd-venn-note">Teams qualify when they meet the {threshold.toLowerCase()} threshold for each selected measure.</p>
  </div>;
}

function PizzaChart({ subject, badge, badgePlayer, uploadedPlayerPhotos, scores, palette, pizzaColor, averageColor, showAverage, caption }) {
  if (scores.length < 2) return <div className="vrd-empty">Choose at least two numeric measures for the pizza chart.</div>;
  const centerX = 450; const centerY = 350; const innerRadius = 78; const outerRadius = 238;
  const arcPath = (start, end, inner, outer) => {
    const polar = (radius, angle) => [centerX + Math.cos(angle) * radius, centerY + Math.sin(angle) * radius];
    const [osx, osy] = polar(outer, start); const [oex, oey] = polar(outer, end);
    const [iex, iey] = polar(inner, end); const [isx, isy] = polar(inner, start);
    const large = end - start > Math.PI ? 1 : 0;
    return `M ${osx} ${osy} A ${outer} ${outer} 0 ${large} 1 ${oex} ${oey} L ${iex} ${iey} A ${inner} ${inner} 0 ${large} 0 ${isx} ${isy} Z`;
  };
  const categoryOrder = { Attacking: 0, Passing: 1, "On The Ball": 2, Defending: 3, "Set-pieces": 4 };
  const orderedScores = [...scores].sort((a, b) => categoryOrder[metricCategory(a.metric)] - categoryOrder[metricCategory(b.metric)] || String(a.metric).localeCompare(String(b.metric)));
  const step = (Math.PI * 2) / orderedScores.length;
  const gap = Math.min(.035, step * .12);
  const slices = orderedScores.map((item, index) => {
    const start = -Math.PI / 2 + step * index + gap / 2;
    const end = -Math.PI / 2 + step * (index + 1) - gap / 2;
    const radius = innerRadius + (outerRadius - innerRadius) * Math.max(0, Math.min(100, item.score)) / 100;
    const labelRadius = 267;
    const mid = (start + end) / 2;
    const avgRadius = innerRadius + (outerRadius - innerRadius) * Math.max(0, Math.min(100, item.averageScore ?? 50)) / 100;
    const avgLabelRadius = avgRadius + 15;
    const avgLabelOffset = 24;
    return { ...item, category: metricCategory(item.metric), backgroundPath: arcPath(start, end, innerRadius, outerRadius), averagePath: arcPath(start, end, innerRadius, Math.max(innerRadius + 1, avgRadius)), path: arcPath(start, end, innerRadius, Math.max(innerRadius + 1, radius)), color: pizzaColor, lx: centerX + Math.cos(mid) * labelRadius, ly: centerY + Math.sin(mid) * labelRadius, tx: centerX + Math.cos(mid) * (radius + 13), ty: centerY + Math.sin(mid) * (radius + 13), atx: centerX + Math.cos(mid) * avgLabelRadius - Math.sin(mid) * avgLabelOffset, aty: centerY + Math.sin(mid) * avgLabelRadius + Math.cos(mid) * avgLabelOffset, angle: mid, anchor: Math.cos(mid) > .2 ? "start" : Math.cos(mid) < -.2 ? "end" : "middle" };
  });
  const rings = [25, 50, 75, 100].map((score) => innerRadius + (outerRadius - innerRadius) * score / 100);
  const categoryLabels = ["Attacking", "On The Ball", "Passing", "Defending"].map((category) => {
    const memberIndexes = slices.map((slice, index) => slice.category === category ? index : -1).filter((index) => index >= 0);
    if (!memberIndexes.length) return null;
    const categoryStart = -Math.PI / 2 + step * memberIndexes[0];
    const categoryEnd = -Math.PI / 2 + step * (memberIndexes[memberIndexes.length - 1] + 1);
    const categorySpan = categoryEnd - categoryStart;
    const groupMid = (categoryStart + categoryEnd) / 2;
    // Put the curved caption in a nearby slice gap, as before, but follow a
    // short section of the rim so it stays close to the chart and clear of
    // the metric values. Reverse lower arcs to keep their text upright.
    const nearestGap = Math.round((groupMid + Math.PI / 2) / step);
    const angle = -Math.PI / 2 + nearestGap * step;
    // Text paths clip the first and last glyph when their arc is too short.
    // Reserve a little more rim length for each category while staying in its
    // own metric group.
    const arcSpan = Math.min(categorySpan, Math.max(.18, category.length * .04));
    const arcStart = angle - arcSpan / 2;
    const arcEnd = angle + arcSpan / 2;
    const radius = 258;
    const point = (value) => [centerX + Math.cos(value) * radius, centerY + Math.sin(value) * radius];
    const lowerHalf = Math.sin(angle) > 0;
    const [x1, y1] = point(lowerHalf ? arcEnd : arcStart);
    const [x2, y2] = point(lowerHalf ? arcStart : arcEnd);
    const sweep = lowerHalf ? 0 : 1;
    return { category, path: `M ${x1} ${y1} A ${radius} ${radius} 0 0 ${sweep} ${x2} ${y2}` };
  }).filter(Boolean);
  return <div className="vrd-pizza-wrap">
    <div className="vrd-pizza-graphic"><svg className="vrd-pizza-svg" viewBox="0 0 900 650" role="img" aria-label={`${subject} radial pizza chart with metric slices`}>
      {slices.map((slice) => <path key={`bg-${slice.metric}`} d={slice.backgroundPath} fill={pizzaColor} fillOpacity=".16" stroke={palette.page} strokeWidth="4"><title>{slice.category}</title></path>)}
      {showAverage && slices.map((slice) => <path key={`average-${slice.metric}`} d={slice.averagePath} fill={averageColor} fillOpacity=".92" stroke={palette.page} strokeWidth="1"><title>{slice.metric} league average: {slice.averageScore} percentile</title></path>)}
      {slices.map((slice) => <path key={slice.metric} d={slice.path} fill={slice.color} stroke={palette.page} strokeWidth="1.5"><title>{slice.metric}: {slice.score} percentile</title></path>)}
      {rings.map((radius) => <circle key={radius} cx={centerX} cy={centerY} r={radius} fill="none" stroke={palette.line} strokeOpacity=".8" strokeWidth="1" pointerEvents="none"/>)}
      <circle cx={centerX} cy={centerY} r={innerRadius + 3} fill={palette.page} stroke={palette.line} strokeWidth="1.5" pointerEvents="none"/>
      {showAverage && slices.map((slice) => <g key={`avg-label-${slice.metric}`}><rect x={slice.atx - 20} y={slice.aty - 9} width="40" height="18" rx="5" fill={palette.page} stroke={averageColor} strokeWidth="1.5"/><text x={slice.atx} y={slice.aty + 3.5} textAnchor="middle" fill={palette.ink} fontSize="9" fontWeight="700">{slice.averageScore}%</text></g>)}
      {slices.map((slice) => <g key={`score-${slice.metric}`}><rect x={slice.tx - 17} y={slice.ty - 9} width="34" height="18" rx="5" fill={palette.page} stroke={pizzaColor} strokeWidth="1.5"/><text x={slice.tx} y={slice.ty + 3.5} textAnchor="middle" fill={palette.ink} fontSize="9" fontWeight="700">{slice.score}%</text></g>)}
      {slices.map((slice) => <text key={`label-${slice.metric}`} x={slice.lx} y={slice.ly} textAnchor={slice.anchor} dominantBaseline="middle" fill={palette.ink} fillOpacity=".78" fontSize={Math.max(6, Math.min(9.5, 9.5 * 22 / slice.metric.length))}><title>{slice.metric}</title>{slice.metric}</text>)}
      <defs>{categoryLabels.map((label) => <path key={`category-path-${label.category}`} id={`vrd-pizza-category-${label.category.toLowerCase().replace(/\s+/g, "-")}`} d={label.path} fill="none" />)}</defs>
      {categoryLabels.map((label) => <text key={`category-${label.category}`} textAnchor="middle" dominantBaseline="middle" fill={palette.muted} fillOpacity=".72" fontSize="10" fontWeight="700" letterSpacing=".75"><textPath href={`#vrd-pizza-category-${label.category.toLowerCase().replace(/\s+/g, "-")}`} startOffset="50%">{label.category.toUpperCase()}</textPath></text>)}
    </svg><div className="vrd-pizza-center">{badgePlayer ? <PlayerVisualAvatar player={badgePlayer} size={72} uploadedPlayerPhotos={uploadedPlayerPhotos}/> : <ClubBadge club={badge} size={72}/>}</div></div>
    <div className="vrd-pizza-heading">{badgePlayer ? <PlayerVisualAvatar player={badgePlayer} size={27} uploadedPlayerPhotos={uploadedPlayerPhotos}/> : <ClubBadge club={badge} size={25}/>}<strong>{subject}</strong><span>Percentile profile</span></div>
    {showAverage && <div className="vrd-pizza-key"><span><i style={{ background: pizzaColor }} />{subject}</span><span><i style={{ background: averageColor }} />League average</span></div>}
    {caption.trim() && <div className="vrd-pizza-caption">{caption}</div>}
  </div>;
}

function TeamPizza({ rows, teamKey, metrics, selectedTeam, selectedMetrics, pizzaColor, averageColor, showAverage, caption, palette }) {
  const team = rows.find((row) => String(row[teamKey] || "") === selectedTeam) || rows[0];
  if (!team) return <div className="vrd-empty">Upload team data to create a pizza chart.</div>;
  const usable = selectedMetrics.filter((metric) => metrics.includes(metric) && rows.some((row) => numberValue(row[metric]) !== null));
  const scores = usable.map((metric) => {
    const values = rows.map((row) => numberValue(row[metric])).filter((value) => value !== null);
    const current = numberValue(team[metric]);
    const percentile = current === null ? 0 : values.filter((value) => value <= current).length / Math.max(1, values.length) * 100;
    const mean = values.reduce((sum, value) => sum + value, 0) / Math.max(1, values.length);
    const meanPercentile = values.filter((value) => value <= mean).length / Math.max(1, values.length) * 100;
    return { metric, score: Math.round(lowerIsBetter(metric) ? 100 - percentile : percentile), averageScore: Math.round(lowerIsBetter(metric) ? 100 - meanPercentile : meanPercentile) };
  });
  return <PizzaChart subject={team[teamKey]} badge={team[teamKey]} scores={scores} pizzaColor={pizzaColor} averageColor={averageColor} showAverage={showAverage} caption={caption} palette={palette} />;
}

function PlayerDataPizza({ rows, metrics: availableMetrics, selectedMetrics, selectedName, uploadedPlayerPhotos, pizzaColor, averageColor, showAverage, caption, palette }) {
  const player = rows.find((row) => dataPlayerName(row) === selectedName) || rows[0];
  const metrics = (availableMetrics || []).filter((key) => selectedMetrics.includes(key) && rows.some((row) => numberValue(row[key]) !== null) && !/^(id|age|dob|birth|year|number|shirt|minutes played)$/i.test(key) && !/name|team|club|position|nationality|competition|league|country|photo|url/i.test(key));
  if (!player) return <div className="vrd-empty">Upload player data to create a pizza chart.</div>;
  const scores = metrics.map((metric) => {
    const values = rows.map((row) => numberValue(row[metric])).filter((value) => value !== null);
    const value = numberValue(player[metric]);
    const percentile = value === null ? 0 : values.filter((item) => item <= value).length / Math.max(1, values.length) * 100;
    const mean = values.reduce((sum, item) => sum + item, 0) / Math.max(1, values.length);
    const meanPercentile = values.filter((item) => item <= mean).length / Math.max(1, values.length) * 100;
    return { metric, score: Math.round(lowerIsBetter(metric) ? 100 - percentile : percentile), averageScore: Math.round(lowerIsBetter(metric) ? 100 - meanPercentile : meanPercentile) };
  });
  return <PizzaChart subject={dataPlayerName(player)} badge={dataPlayerClub(player)} badgePlayer={player} uploadedPlayerPhotos={uploadedPlayerPhotos} scores={scores} pizzaColor={pizzaColor} averageColor={averageColor} showAverage={showAverage} caption={caption} palette={palette} />;
}

function PlayerDataRadar({ rows, metrics: availableMetrics, selectedMetrics, selectedName, uploadedPlayerPhotos, palette, showAverage, averageColor }) {
  const player = rows.find((row) => dataPlayerName(row) === selectedName) || rows[0];
  const metrics = (availableMetrics || []).filter((key) => selectedMetrics.includes(key) && rows.some((row) => numberValue(row[key]) !== null) && !/name|team|club|position|nationality|competition|league|country|photo|url/i.test(key));
  if (!player || metrics.length < 3) return <div className="vrd-empty">Choose at least three numeric measures for the radar chart.</div>;
  const points = metrics.map((metric, index) => {
    const values = rows.map((row) => numberValue(row[metric])).filter((value) => value !== null);
    const value = numberValue(player[metric]);
    const pct = value === null ? 0 : values.filter((item) => item <= value).length / Math.max(values.length, 1) * 100;
    const score = Math.round(lowerIsBetter(metric) ? 100 - pct : pct);
    const angle = -Math.PI / 2 + index * Math.PI * 2 / metrics.length;
    const mean = values.reduce((sum, item) => sum + item, 0) / Math.max(1, values.length);
    const meanPct = values.filter((item) => item <= mean).length / Math.max(values.length, 1) * 100;
    const averageScore = Math.round(lowerIsBetter(metric) ? 100 - meanPct : meanPct);
    return { metric, score, averageScore, angle, x: 300 + Math.cos(angle) * 135 * score / 100, y: 220 + Math.sin(angle) * 135 * score / 100, averageX: 300 + Math.cos(angle) * 135 * averageScore / 100, averageY: 220 + Math.sin(angle) * 135 * averageScore / 100, lx: 300 + Math.cos(angle) * 188, ly: 220 + Math.sin(angle) * 188 };
  });
  return <div className="vrd-pizza-wrap"><div className="vrd-pizza-heading"><PlayerVisualAvatar player={player} size={30} uploadedPlayerPhotos={uploadedPlayerPhotos}/><strong>{dataPlayerName(player)}</strong><span>Percentile radar</span></div><svg className="vrd-radar-svg" viewBox="0 0 600 440" role="img" aria-label={`${dataPlayerName(player)} radar chart`}>
    {[25,50,75,100].map((level) => <polygon key={level} points={metrics.map((_, index) => { const angle = -Math.PI / 2 + index * Math.PI * 2 / metrics.length; return `${300 + Math.cos(angle) * 135 * level / 100},${220 + Math.sin(angle) * 135 * level / 100}`; }).join(" ")} fill="none" stroke={palette.line}/>)}
    {points.map((point, index) => { const angle = -Math.PI / 2 + index * Math.PI * 2 / metrics.length; return <line key={point.metric} x1="300" y1="220" x2={300 + Math.cos(angle) * 135} y2={220 + Math.sin(angle) * 135} stroke={palette.line}/>; })}
    {showAverage && <polygon points={points.map((point) => `${point.averageX},${point.averageY}`).join(" ")} fill={averageColor} fillOpacity=".14" stroke={averageColor} strokeWidth="2.5" strokeDasharray="6 4"/>}
    <polygon points={points.map((point) => `${point.x},${point.y}`).join(" ")} fill={palette.accent} fillOpacity=".24" stroke={palette.accent} strokeWidth="3"/>
    {points.map((point) => <g key={`${point.metric}-score`}><circle cx={point.x} cy={point.y} r="3.5" fill={palette.accent}/><text x={point.x + Math.cos(point.angle) * 13} y={point.y + Math.sin(point.angle) * 13} textAnchor={Math.cos(point.angle) < -.25 ? "end" : Math.cos(point.angle) > .25 ? "start" : "middle"} dominantBaseline="middle" fill={palette.ink} stroke={palette.page} strokeWidth="3" paintOrder="stroke" fontSize="10" fontWeight="700">{point.score}</text><title>{point.metric}: {point.score} percentile</title></g>)}
    {points.map((point) => <text key={point.metric} x={point.lx} y={point.ly} textAnchor={point.lx < 260 ? "end" : point.lx > 340 ? "start" : "middle"} dominantBaseline="middle" fill={palette.ink} fontSize="10">{point.metric.length > 24 ? `${point.metric.slice(0,22)}…` : point.metric}</text>)}
  </svg>{showAverage && <div className="vrd-pizza-key"><span><i style={{ background: palette.accent }} />{dataPlayerName(player)}</span><span><i style={{ background: averageColor }} />League average</span></div>}</div>;
}

function PlayerDataBars({ rows, metrics: availableMetrics, selectedMetrics, selectedName, uploadedPlayerPhotos, palette, redThreshold, amberThreshold }) {
  const player = rows.find((row) => dataPlayerName(row) === selectedName) || rows[0];
  const metrics = (availableMetrics || []).filter((key) => selectedMetrics.includes(key) && rows.some((row) => numberValue(row[key]) !== null));
  if (!player || !metrics.length) return <div className="vrd-empty">Choose numeric measures to show the metric bars.</div>;
  const values = metrics.map((metric) => {
    const cohort = rows.map((row) => numberValue(row[metric])).filter((value) => value !== null);
    const value = numberValue(player[metric]);
    const percentile = value === null ? 0 : cohort.filter((item) => item <= value).length / Math.max(cohort.length, 1) * 100;
    const score = Math.round(lowerIsBetter(metric) ? 100 - percentile : percentile);
    const color = trafficLightColor(score, redThreshold, amberThreshold);
    const rank = value === null ? null : 1 + cohort.filter((item) => lowerIsBetter(metric) ? item < value : item > value).length;
    return { metric, score, color, rank, cohortSize: cohort.length };
  });
  return <div className="vrd-player-bars"><div className="vrd-pizza-heading"><PlayerVisualAvatar player={player} size={30} uploadedPlayerPhotos={uploadedPlayerPhotos}/><strong>{dataPlayerName(player)}</strong><span>Percentile ranks</span></div><div className="vrd-player-bars-content"><div className="vrd-player-bars-chart"><strong>Percentile</strong>{values.map(({ metric, score, color }) => <div className="vrd-player-bar-row" key={metric}><span title={metric}>{metric}</span><div><i style={{ width: `${score}%`, background: color }}/></div><b>{score}</b></div>)}</div><div className="vrd-player-rank-list"><strong>League rank</strong>{values.map(({ metric, rank, cohortSize }) => <div className="vrd-player-rank-row" key={metric}><b>{rank === null ? "—" : `#${rank} of ${cohortSize}`}</b></div>)}</div></div></div>;
}

function PlayerRankingBars({ rows, metric, selectedName, uploadedPlayerPhotos, palette }) {
  const values = rows.map((row) => ({ row, name: dataPlayerName(row), value: numberValue(row[metric]) })).filter((item) => item.value !== null)
    .sort((a, b) => lowerIsBetter(metric) ? a.value - b.value : b.value - a.value);
  if (!values.length) return <div className="vrd-empty">Choose a numeric measure to rank the uploaded players.</div>;
  const average = values.reduce((sum, item) => sum + item.value, 0) / values.length;
  const maxValue = Math.max(0, ...values.map((item) => item.value));
  const chartMax = maxValue || 1;
  const topQuartile = Math.max(1, Math.ceil(values.length * .25));
  return <div className="vrd-player-ranking"><header><div><span>PLAYER RANKING</span><h2>{metric}</h2></div><small>{values.length} players · average {metricDisplay(average)}</small></header>
    <div className="vrd-player-ranking-rows">{values.map((item, index) => <div className={`vrd-player-ranking-row${index < topQuartile ? " is-top-quarter" : ""}${item.name === selectedName ? " is-selected" : ""}`} key={`${item.name}-${index}`}><b className="vrd-player-ranking-rank">{index + 1}</b><span className="vrd-player-ranking-name"><PlayerVisualAvatar player={item.row} size={24} uploadedPlayerPhotos={uploadedPlayerPhotos}/>{item.name}</span><div className="vrd-player-ranking-track"><i style={{ width: `${Math.max(2, item.value / chartMax * 100)}%`, background: index < topQuartile ? palette.accent : palette.line }}/><em style={{ left: `${average / chartMax * 100}%` }}/></div><b className="vrd-player-ranking-value">{metricScoreLabel(item.row, metric)}</b></div>)}</div>
    <p className="vrd-player-ranking-note">The marker on each bar shows the league average. The highlighted rows show the top quarter.</p>
  </div>;
}

const playerPercentile = (rows, metric, row) => {
  const value = numberValue(row?.[metric]);
  const cohort = rows.map((item) => numberValue(item[metric])).filter((item) => item !== null);
  if (value === null || !cohort.length) return null;
  const percentile = cohort.filter((item) => item <= value).length / cohort.length * 100;
  return Math.round(lowerIsBetter(metric) ? 100 - percentile : percentile);
};

function PlayerHeadToHead({ rows, metrics, selectedMetrics, selectedPlayers, uploadedPlayerPhotos, palette }) {
  const players = selectedPlayers.map((name) => rows.find((row) => dataPlayerName(row) === name)).filter(Boolean);
  const measures = metrics.filter((metric) => selectedMetrics.includes(metric) && rows.some((row) => numberValue(row[metric]) !== null));
  if (players.length < 2) return <div className="vrd-empty">Choose at least two players to compare head to head.</div>;
  if (!measures.length) return <div className="vrd-empty">Choose numeric measures for the head-to-head chart.</div>;
  const colors = [palette.accent, "#f5b942", "#4ab5e8"];
  return <div className="vrd-h2h">
    <header><strong>Head to head</strong><span>Percentile rank across the uploaded player dataset</span></header>
    <div className="vrd-h2h-legend">{players.map((player, index) => <span key={dataPlayerName(player)}><PlayerVisualAvatar player={player} size={26} uploadedPlayerPhotos={uploadedPlayerPhotos}/><b style={{ color: colors[index] }}>{dataPlayerName(player)}</b></span>)}</div>
    <div className="vrd-h2h-scale"><span>0th percentile</span><i/><span>50th</span><i/><span>100th percentile</span></div>
    <div className="vrd-h2h-rows">{measures.map((metric) => {
      const cohort = rows.map((row) => ({ row, value: numberValue(row[metric]) })).filter((item) => item.value !== null);
      const mean = cohort.reduce((sum, item) => sum + item.value, 0) / Math.max(1, cohort.length);
      const meanRank = cohort.filter((item) => item.value <= mean).length / Math.max(1, cohort.length) * 100;
      const averageScore = lowerIsBetter(metric) ? 100 - meanRank : meanRank;
      return <section key={metric}>
      <strong title={metric}>{metric}</strong><div className="vrd-h2h-track">{cohort.map(({ row }, tick) => { const score = playerPercentile(rows, metric, row); return score === null ? null : <i className="vrd-h2h-rug-tick" key={`${dataPlayerName(row)}-${tick}`} style={{ left: `${score}%` }} title={`${dataPlayerName(row)} · ${score} percentile`} />; })}<i className="vrd-h2h-average" style={{ left: `${averageScore}%` }} title={`League average · ${metricDisplay(mean)}`} />{players.map((player, index) => {
        const score = playerPercentile(rows, metric, player);
        const scoreLabel = metricScoreLabel(player, metric);
        return score === null ? null : <span className="vrd-h2h-point" key={dataPlayerName(player)} style={{ left: `${score}%`, top: `${17 + index * 23}px`, "--h2h-player-color": colors[index] }} title={`${dataPlayerName(player)}: ${scoreLabel} actual score · ${score} percentile`}><PlayerVisualAvatar player={player} size={28} uploadedPlayerPhotos={uploadedPlayerPhotos}/><b>{scoreLabel}</b></span>;
      })}</div>
    </section>; })}</div>
  </div>;
}

function PlayerScorecard({ rows, metrics, selectedMetrics, uploadedPlayerPhotos, palette, redThreshold, amberThreshold }) {
  const measures = metrics.filter((metric) => selectedMetrics.includes(metric) && rows.some((row) => numberValue(row[metric]) !== null));
  if (!rows.length || !measures.length) return <div className="vrd-empty">Choose numeric measures and upload player rows for the scorecard.</div>;
  const sorted = [...rows].sort((a, b) => {
    const aScore = measures.reduce((sum, metric) => sum + (playerPercentile(rows, metric, a) ?? 0), 0);
    const bScore = measures.reduce((sum, metric) => sum + (playerPercentile(rows, metric, b) ?? 0), 0);
    return bScore - aScore;
  });
  return <div className="vrd-scorecard-wrap"><div className="vrd-scorecard-title"><strong>Player scorecard</strong><span>{sorted.length} players · {measures.length} measures</span></div><div className="vrd-scorecard-scroll"><table className="vrd-scorecard"><thead><tr><th>Player</th>{measures.map((metric) => <th key={metric} title={metric}>{metric}</th>)}</tr></thead><tbody>{sorted.map((player, index) => <tr key={`${dataPlayerName(player)}-${index}`}><th><span><PlayerVisualAvatar player={player} size={25} uploadedPlayerPhotos={uploadedPlayerPhotos}/>{dataPlayerName(player)}</span></th>{measures.map((metric) => {
    const value = numberValue(player[metric]);
    const score = playerPercentile(rows, metric, player);
    return <td key={metric} style={{ background: score === null ? palette.soft : trafficLightColor(score, redThreshold, amberThreshold) }} title={`${dataPlayerName(player)} · ${metric}: ${metricDisplay(value)} · ${score ?? "—"} percentile`}>{metricDisplay(value)}</td>;
  })}</tr>)}</tbody></table></div></div>;
}

function PlayerClubBadge({ player, size = 23 }) {
  const club = dataPlayerClub(player);
  const badgeUrl = dataPlayerBadgeUrl(player);
  const [failed, setFailed] = useState(false);
  useEffect(() => setFailed(false), [club, badgeUrl]);
  const initials = (club || dataPlayerName(player)).split(/\s+/).filter(Boolean).slice(0, 2).map((part) => part[0]).join("").toUpperCase();
  if ((!clubBadgePathFor(club) && !badgeUrl) || failed) return <b className="vrd-player-badge-fallback" title={club || dataPlayerName(player)} style={{ width: size, height: size }}>{initials || "?"}</b>;
  return <ClubBadge club={club || dataPlayerName(player)} externalUrl={badgeUrl} size={size} onBadgeError={() => setFailed(true)} />;
}

function DossierPitchMap({ position = "", pitchColor = "#28774a", inkColor = "#ffffff" }) {
  const role = String(position).toLowerCase();
  let dot = { x: 60, y: 68 };
  if (role.includes("keeper") || role === "gk") dot = { x: 60, y: 122 };
  else if (/centre.?back|center.?back|\bcb\b/.test(role)) dot = { x: 60, y: 103 };
  else if (/left.?back|\blb\b/.test(role)) dot = { x: 25, y: 91 };
  else if (/right.?back|\brb\b/.test(role)) dot = { x: 95, y: 91 };
  else if (/wing.?back/.test(role)) dot = { x: role.includes("left") ? 25 : 95, y: 72 };
  else if (/defensive|holding|\bdm\b/.test(role)) dot = { x: 60, y: 82 };
  else if (/left.?wing|\blw\b|\blm\b/.test(role)) dot = { x: 24, y: 38 };
  else if (/right.?wing|\brw\b|\brm\b/.test(role)) dot = { x: 96, y: 38 };
  else if (/attacking|\bam\b|wide/.test(role)) dot = { x: 60, y: 42 };
  else if (/forward|striker|\bst\b|\bcf\b/.test(role)) dot = { x: 60, y: 18 };
  return <div className="vrd-dossier-pitch-map" title={`Typical position · ${position || "Position not supplied"}`}><svg viewBox="0 0 120 140" role="img" aria-label={`Position dot for ${position || "player position"}`}><rect x="5" y="5" width="110" height="130" rx="5" fill={pitchColor} stroke={inkColor} strokeWidth="2"/><path d="M5 70h110M35 5v20h50V5M35 135v-20h50v20" fill="none" stroke={`${inkColor}bd`} strokeWidth="1.5"/><circle cx="60" cy="70" r="15" fill="none" stroke={`${inkColor}bd`} strokeWidth="1.5"/><circle cx="60" cy="70" r="1.8" fill={inkColor}/><circle cx={dot.x} cy={dot.y} r="7" fill={inkColor} stroke={pitchColor} strokeWidth="2.5"/><circle cx={dot.x} cy={dot.y} r="2" fill={pitchColor}/></svg><small>{position || "Position not supplied"}</small></div>;
}

function DossierChartViewport({ fit = "fit", onAspect, children }) {
  const viewportRef = useRef(null);
  const contentRef = useRef(null);
  const onAspectRef = useRef(onAspect);
  const lastAspectRef = useRef(0);
  onAspectRef.current = onAspect;
  useEffect(() => {
    const viewport = viewportRef.current;
    const content = contentRef.current;
    if (!viewport || !content) return undefined;
    const measure = () => {
      const width = Math.max(1, content.scrollWidth || 900);
      const height = Math.max(1, content.scrollHeight || 400);
      const widthScale = viewport.clientWidth / width;
      const heightScale = viewport.clientHeight / height;
      const nextScale = fit === "crop" ? Math.max(widthScale, heightScale) : Math.min(widthScale, heightScale);
      const scale = Number.isFinite(nextScale) && nextScale > 0 ? nextScale : 1;
      const aspect = width / height;
      if (Math.abs(aspect - lastAspectRef.current) > .01) {
        lastAspectRef.current = aspect;
        onAspectRef.current?.(aspect);
      }
      content.style.transform = `scale(${scale})`;
      content.style.left = `${(viewport.clientWidth - width * scale) / 2}px`;
      content.style.top = `${(viewport.clientHeight - height * scale) / 2}px`;
    };
    let frame = 0;
    const scheduleMeasure = () => {
      if (frame) return;
      frame = requestAnimationFrame(() => { frame = 0; measure(); });
    };
    scheduleMeasure();
    const observer = typeof ResizeObserver !== "undefined" ? new ResizeObserver(scheduleMeasure) : null;
    observer?.observe(viewport);
    observer?.observe(content);
    window.addEventListener("resize", scheduleMeasure);
    return () => { if (frame) cancelAnimationFrame(frame); observer?.disconnect(); window.removeEventListener("resize", scheduleMeasure); };
  }, [fit]);
  return <div ref={viewportRef} className={`vrd-dossier-chart-body vrd-dossier-fit-${fit}`}><div ref={contentRef} className="vrd-dossier-content-frame">{children}</div></div>;
}

function PlayerVisualAvatar({ player, size = 28 }) {
  const name = dataPlayerName(player);
  return <span className="vrd-player-visual-avatar" style={{ width: size, height: size }} title={`${name} · ${dataPlayerClub(player) || "Team badge"}`}>
    <PlayerClubBadge player={player} size={Math.max(12, size - 5)}/>
  </span>;
}

function ReportPlayerPhoto({ report, size = 64 }) {
  const name = playerName(report);
  const source = dataPlayerPhoto(report) || dataPlayerPhoto(report?.report) || `https://syjsmvvsvvprxibqoizw.supabase.co/storage/v1/object/public/player-photos/player-photos/${playerPhotoPath(name)}.png`;
  const initials = name.split(/\s+/).filter(Boolean).slice(0, 2).map((part) => part[0]).join("").toUpperCase();
  const [failed, setFailed] = useState(false);
  return <span className="vrd-report-player-photo" style={{ width: size, height: size }} aria-label={`${name} photo`}>
    {!failed && <img src={source} alt={name} loading="lazy" onError={() => setFailed(true)} />}
    {failed && <b aria-hidden="true">{initials || "P"}</b>}
  </span>;
}

function ReportObservationBoxes({ report }) {
  const strengths = reportBullets(report, "strengths");
  const weaknesses = reportBullets(report, "weaknesses");
  return <div className="vrd-report-observations">
    <section className="vrd-report-observation-strengths"><h3>Strengths</h3>{strengths.length ? <ul>{strengths.map((text, index) => <li key={`strength-${index}`}>{text}</li>)}</ul> : <p>No strengths recorded.</p>}</section>
    <section className="vrd-report-observation-weaknesses"><h3>Weaknesses</h3>{weaknesses.length ? <ul>{weaknesses.map((text, index) => <li key={`weakness-${index}`}>{text}</li>)}</ul> : <p>No weaknesses recorded.</p>}</section>
  </div>;
}

function PlayerDataScatter({ rows, metricX, metricY, selectedName, uploadedPlayerPhotos, palette, showFindingBoxes, chartTitle, footer }) {
  const points = rows.map((row) => ({ row, name: dataPlayerName(row), x: numberValue(row[metricX]), y: numberValue(row[metricY]) })).filter((item) => item.x !== null && item.y !== null);
  if (points.length < 2) return <div className="vrd-empty">Choose two measures with numeric data to make the player scatter chart.</div>;
  const averageX = points.reduce((sum, point) => sum + point.x, 0) / points.length;
  const averageY = points.reduce((sum, point) => sum + point.y, 0) / points.length;
  const minX = Math.min(...points.map((point) => point.x)); const maxX = Math.max(...points.map((point) => point.x));
  const minY = Math.min(...points.map((point) => point.y)); const maxY = Math.max(...points.map((point) => point.y));
  const padX = Math.max((maxX - minX) * .08, .01); const padY = Math.max((maxY - minY) * .08, .01);
  const xMin = minX - padX; const xMax = maxX + padX; const yMin = minY - padY; const yMax = maxY + padY;
  const xPercent = (value) => Math.max(0, Math.min(100, (value - xMin) / Math.max(.0001, xMax - xMin) * 100));
  const yPercent = (value) => Math.max(0, Math.min(100, 100 - (value - yMin) / Math.max(.0001, yMax - yMin) * 100));
  const averageLeft = xPercent(averageX); const averageTop = yPercent(averageY);
  const axisDisplay = (value) => Number(value).toFixed(2);
  const strongQuadrant = `${!lowerIsBetter(metricX) ? "right" : "left"}-${!lowerIsBetter(metricY) ? "top" : "bottom"}`;
  const findingLabels = { "right-top": "Strong in both", "right-bottom": `Strong in ${metricX}`, "left-top": `Strong in ${metricY}`, "left-bottom": "Below average" };
  const xTicks = Array.from({ length: 5 }, (_, i) => xMin + (xMax - xMin) * i / 4);
  const yTicks = Array.from({ length: 5 }, (_, i) => yMin + (yMax - yMin) * i / 4);
  const scatterHeading = chartTitle.trim() || "Player Scatter";
  const pointLabels = {};
  const labelBoxes = [];
  [...points].map((point, index) => ({ point, index, selected: point.name === selectedName })).sort((a, b) => Number(b.selected) - Number(a.selected)).forEach(({ point, index, selected }) => {
    const pointX = xPercent(point.x) * 7;
    const pointY = yPercent(point.y) * 3.9;
    const width = Math.min(190, Math.max(50, point.name.length * 5.1));
    const height = 15;
    const options = [];
    for (const distance of [0, 8, 18, 32, 48, 66, 86]) options.push(
      { side: "right", vertical: "center", x: pointX + 16 + distance, y: pointY - height / 2 },
      { side: "left", vertical: "center", x: pointX - width - 16 - distance, y: pointY - height / 2 },
      { side: "center", vertical: "above", x: pointX - width / 2, y: pointY - height - 16 - distance },
      { side: "center", vertical: "below", x: pointX - width / 2, y: pointY + 16 + distance },
      { side: "right", vertical: "above", x: pointX + 14 + distance, y: pointY - height - 13 },
      { side: "right", vertical: "below", x: pointX + 14 + distance, y: pointY + 13 },
      { side: "left", vertical: "above", x: pointX - width - 14 - distance, y: pointY - height - 13 },
      { side: "left", vertical: "below", x: pointX - width - 14 - distance, y: pointY + 13 },
    );
    let best = null;
    options.forEach((option) => {
      const box = { ...option, x: Math.max(0, Math.min(700 - width, option.x)), y: Math.max(32, Math.min(390 - height, option.y)), width, height };
      const overlap = labelBoxes.reduce((sum, other) => {
        const overlapWidth = Math.max(0, Math.min(box.x + width + 3, other.x + other.width + 3) - Math.max(box.x, other.x));
        const overlapHeight = Math.max(0, Math.min(box.y + height + 2, other.y + other.height + 2) - Math.max(box.y, other.y));
        return sum + overlapWidth * overlapHeight;
      }, 0);
      const nearPoint = points.reduce((sum, other, otherIndex) => {
        if (otherIndex === index) return sum;
        const dx = xPercent(other.x) * 7; const dy = yPercent(other.y) * 3.9;
        return sum + (dx > box.x - 15 && dx < box.x + width + 15 && dy > box.y - 8 && dy < box.y + height + 8 ? 1 : 0);
      }, 0);
      const score = overlap * 25 + nearPoint * 500 + Math.hypot(box.x + width / 2 - pointX, box.y + height / 2 - pointY);
      if (!best || score < best.score) best = { ...box, score };
    });
    const finalBox = { ...best, x: Math.max(0, Math.min(700 - width, best.x)), y: Math.max(32, Math.min(390 - height, best.y)) };
    labelBoxes.push(finalBox);
    pointLabels[index] = finalBox;
  });
  return <section className="vrd-scatter-report" aria-label={`${metricX} versus ${metricY} player scatter chart`}>
    <div className="vrd-scatter-title-block"><h2>{scatterHeading}</h2></div>
    <div className="vrd-scatter-metric-caption">{metricY}</div>
    <div className="vrd-scatter-plot-shell"><div className="vrd-scatter-y-ticks">{[...yTicks].reverse().map((tick, index) => <span key={index}>{axisDisplay(tick)}</span>)}</div><div className="vrd-scatter-plot" style={{ "--avg-x": `${averageLeft}%`, "--avg-y": `${averageTop}%` }}>
      <div className="vrd-scatter-quadrants" style={{ gridTemplateColumns: `${averageLeft}% ${100 - averageLeft}%`, gridTemplateRows: `${averageTop}% ${100 - averageTop}%` }}>{showFindingBoxes && <><span className={`vrd-scatter-zone top-left${strongQuadrant === "left-top" ? " is-strong" : ""}`}>{findingLabels["left-top"]}</span><span className={`vrd-scatter-zone top-right${strongQuadrant === "right-top" ? " is-strong" : ""}`}>{findingLabels["right-top"]}</span><span className={`vrd-scatter-zone bottom-left${strongQuadrant === "left-bottom" ? " is-strong" : ""}`}>{findingLabels["left-bottom"]}</span><span className={`vrd-scatter-zone bottom-right${strongQuadrant === "right-bottom" ? " is-strong" : ""}`}>{findingLabels["right-bottom"]}</span></>}</div>
      <span className="vrd-scatter-average-x"/><span className="vrd-scatter-average-y"/><span className="vrd-scatter-avg-label x">AVG {axisDisplay(averageX)}</span><span className="vrd-scatter-avg-label y">AVG {axisDisplay(averageY)}</span>
      {points.map((point, index) => { const selected = point.name === selectedName; const name = point.name; const horizontal = xPercent(point.x); const vertical = yPercent(point.y); const label = pointLabels[index]; return <React.Fragment key={`${name}-${index}`}><span className={`vrd-scatter-point${selected ? " is-selected" : ""}`} style={{ left: `${horizontal}%`, top: `${vertical}%` }} title={`${name}: ${metricX} ${metricScoreLabel(point.row, metricX)} · ${metricY} ${metricScoreLabel(point.row, metricY)}`}><PlayerClubBadge player={point.row} size={selected ? 23 : 19}/></span><small className="vrd-scatter-point-label" title={name} style={{ left: `${label.x / 7}%`, top: `${label.y / 3.9}%`, width: `${label.width / 7}%` }}>{name}</small></React.Fragment>; })}
    </div></div>
    <div className="vrd-scatter-x-ticks">{xTicks.map((tick, index) => <span key={index}>{axisDisplay(tick)}</span>)}</div><div className="vrd-scatter-x-title">{metricX}</div>
    <p className="vrd-scatter-report-footer">{footer || `All ${points.length} players shown. Dotted lines mark the league average.`}</p>
  </section>;
}

function PlayerVennAvatar({ player, selected, uploadedPlayerPhotos }) {
  return <span className="vrd-player-venn-avatar"><PlayerVisualAvatar player={player} size={26} uploadedPlayerPhotos={uploadedPlayerPhotos}/></span>;
}

function PlayerDataVenn({ rows, metrics, selectedMetrics, selectedName, uploadedPlayerPhotos, threshold, palette, colors, highlightCenter, outlineSelected }) {
  const selected = [...new Set(selectedMetrics)].slice(0, 3);
  if (selected.length < 3) return <div className="vrd-empty">Choose three numeric measures to make the player Venn diagram.</div>;
  const cutoffs = selected.map((metric) => vennCutoff(rows, metric, threshold));
  const groups = { a: [], b: [], c: [], ab: [], ac: [], bc: [], abc: [] };
  rows.forEach((row) => {
    const meets = selected.map((metric, i) => isVennQualified(row, metric, cutoffs[i]));
    const key = meets.map((value) => value ? "1" : "0").join("");
    const group = { "100": "a", "010": "b", "001": "c", "110": "ab", "101": "ac", "011": "bc", "111": "abc" }[key];
    if (group) groups[group].push(row);
  });
  const regions = [["a",27,42],["b",73,42],["c",50,87],["ab",50,23],["ac",39,65],["bc",61,65],["abc",50,49]];
  const summary = groups.abc.length === 1 ? `Only ${dataPlayerName(groups.abc[0])} meets all three criteria.` : groups.abc.length ? `${groups.abc.length} players meet all three criteria.` : "No players meet all three criteria.";
  return <div className="vrd-player-venn-page"><header className="vrd-player-venn-header"><span>PLAYER OVERLAP · {threshold.toUpperCase()}</span><h2>{summary}</h2><p>Each circle shows the {threshold.toLowerCase()} for one measure. The overlaps show players meeting two measures or all three.</p></header><div className="vrd-venn-wrap vrd-player-venn"><svg className="vrd-venn-svg" viewBox="0 0 800 440" role="img" aria-label="Players meeting one, two or all three metric criteria"><defs><path id="vrd-player-arc-a" d="M 138 190 A 162 162 0 0 1 300 28"/><path id="vrd-player-arc-b" d="M 500 28 A 162 162 0 0 1 662 190"/><path id="vrd-player-arc-c" d="M 238 290 A 162 162 0 0 0 562 290"/></defs><circle cx="300" cy="190" r="150" fill={colors.a || "#68aa5d"} fillOpacity=".12" stroke={colors.a || "#68aa5d"} strokeOpacity=".8" strokeWidth="2"/><circle cx="500" cy="190" r="150" fill={colors.b || "#df82aa"} fillOpacity=".12" stroke={colors.b || "#df82aa"} strokeOpacity=".8" strokeWidth="2"/><circle cx="400" cy="290" r="150" fill={colors.c || "#6ab5a1"} fillOpacity=".12" stroke={colors.c || "#6ab5a1"} strokeOpacity=".8" strokeWidth="2"/><VennPairwiseFills prefix="vrd-player" colors={colors}/>{highlightCenter && groups.abc.length > 0 && <path d="M 443.54 146.46 A 150 150 0 0 1 400 301.80 A 150 150 0 0 1 356.46 146.46 A 150 150 0 0 1 443.54 146.46 Z" fill={colors.center || "#e93697"} fillOpacity=".92" stroke={palette.page} strokeWidth="1.5"/>}<VennArcCaption pathId="vrd-player-arc-a" metric={selected[0]} threshold={threshold}/><VennArcCaption pathId="vrd-player-arc-b" metric={selected[1]} threshold={threshold}/><VennArcCaption pathId="vrd-player-arc-c" metric={selected[2]} threshold={threshold}/></svg>
    {regions.map(([key,left,top]) => <div className={`vrd-venn-region vrd-venn-region-${key}`} style={{left:`${left}%`,top:`${top}%`}} key={key}><div>{groups[key].map((row,index) => { const isSelected = dataPlayerName(row) === selectedName; return <span className={`vrd-player-venn-item${isSelected ? " is-selected" : ""}${isSelected && outlineSelected ? " has-outline" : ""}`} title={dataPlayerName(row)} key={`${dataPlayerName(row)}-${index}`}><PlayerVennAvatar player={row} selected={isSelected} uploadedPlayerPhotos={uploadedPlayerPhotos}/><small>{dataPlayerName(row).split(/\s+/).slice(-1)[0]}</small></span>; })}</div></div>)}
    <p className="vrd-venn-note">Players qualify when they meet the {threshold.toLowerCase()} threshold for a measure. The centre represents players meeting all three.</p>
  </div></div>;
}

export function SavedPlayerDossierPreview({ dossier }) {
  if (!dossier) return null;
  const rows = Array.isArray(dossier.rows) ? dossier.rows : [];
  const metrics = Array.isArray(dossier.metrics) ? dossier.metrics : [];
  const appearance = dossier.appearance || {};
  const theme = PALETTES[appearance.theme] || PALETTES.Plain;
  const palette = { ...theme, ...(appearance.palette || {}) };
  const layout = PAGE_LAYOUTS[appearance.layout] || "wide";
  const player = String(dossier.player || "Player");
  const row = rows.find((entry) => dataPlayerName(entry) === player) || {};
  const photo = dataPlayerPhoto(row) || `https://syjsmvvsvvprxibqoizw.supabase.co/storage/v1/object/public/player-photos/player-photos/${playerPhotoPath(player)}.png`;
  const details = [["Position", ["Primary Position", "Position", "Display Position", "Role"]], ["Age", ["Age"]], ["Nationality", ["Nationality", "Nationalities"]], ["Preferred foot", ["Preferred Foot", "Preferred foot", "Foot", "foot"]], ["Height", ["Height", "Height (cm)"]], ["Minutes", ["Minutes Played", "Minutes", "Min"]], ["Competition", ["Competition Name", "Competition", "League"]]].map(([label, keys]) => [label, keys.map((key) => row?.[key]).find((value) => value !== undefined && value !== null && String(value).trim() && String(value).trim() !== "—")]).filter(([, value]) => value !== undefined);
  const position = String(details.find(([label]) => label === "Position")?.[1] || "");
  const scoutRating = dossier.scoutRating || {};
  const stats = Array.isArray(dossier.stats) ? dossier.stats : [];
  const items = dossier.items || [];
  const canvasHeight = Math.max(720, ...items.map((item) => (item.y || 0) + (item.height || 460) + 28));
  const graphicFor = (item) => {
    const selectedName = item.player || player;
    if (item.visual === "pizza") return <PlayerDataPizza rows={rows} metrics={metrics} selectedMetrics={item.pizzaMetrics || []} selectedName={selectedName} uploadedPlayerPhotos={{}} pizzaColor={item.pizzaColor || appearance.pizzaColor || palette.accent} averageColor={item.averageColor || appearance.averageColor || palette.muted} showAverage={item.showAverage !== false} caption={item.pizzaCaption || ""} palette={palette}/>;
    if (item.visual === "radar") return <PlayerDataRadar rows={rows} metrics={metrics} selectedMetrics={item.pizzaMetrics || []} selectedName={selectedName} uploadedPlayerPhotos={{}} palette={palette} showAverage={item.showAverage !== false} averageColor={item.averageColor || palette.muted}/>;
    if (item.visual === "metric-bars") return <PlayerDataBars rows={rows} metrics={metrics} selectedMetrics={item.pizzaMetrics || []} selectedName={selectedName} uploadedPlayerPhotos={{}} palette={palette} redThreshold={item.redThreshold} amberThreshold={item.amberThreshold}/>;
    if (item.visual === "head-to-head") return <PlayerHeadToHead rows={rows} metrics={metrics} selectedMetrics={item.pizzaMetrics || []} selectedPlayers={item.headToHeadPlayers || [selectedName]} uploadedPlayerPhotos={{}} palette={palette}/>;
    if (item.visual === "scorecard") return <PlayerScorecard rows={rows} metrics={metrics} selectedMetrics={item.pizzaMetrics || []} uploadedPlayerPhotos={{}} palette={palette} redThreshold={item.redThreshold} amberThreshold={item.amberThreshold}/>;
    if (item.visual === "venn") return <PlayerDataVenn rows={rows} metrics={metrics} selectedMetrics={[item.metricX, item.metricY, item.metricZ]} selectedName={selectedName} uploadedPlayerPhotos={{}} threshold={item.threshold || "Top 50%"} palette={palette} colors={item.vennColors || {}} highlightCenter={item.highlightVennCenter} outlineSelected={item.outlineSelectedPlayer}/>;
    if (item.visual === "player-ranking") return <PlayerRankingBars rows={rows} metric={item.metricX} selectedName={selectedName} uploadedPlayerPhotos={{}} palette={palette}/>;
    return <PlayerDataScatter rows={rows} metricX={item.metricX} metricY={item.metricY} selectedName={selectedName} uploadedPlayerPhotos={{}} palette={palette} showFindingBoxes={item.showFindingBoxes} chartTitle={item.title} footer={item.footer || "ScoutPro · Internal analysis"}/>;
  };
  return <article className={`vrd-page-preview vrd-layout-${layout} vrd-background-${String(appearance.backgroundStyle || "None").toLowerCase().replace(/\s+/g, "-")} vrd-dossier-preview vrd-saved-dossier-sheet`} style={{ "--vrd-page": palette.page, "--vrd-ink": palette.ink, "--vrd-muted": palette.muted, "--vrd-accent": appearance.accent || palette.accent, "--vrd-banner-ink": readableTextFor(appearance.accent || palette.accent), "--vrd-soft": palette.soft, "--vrd-line": palette.line }}>
    <div className="vrd-player-dossier">
      <header className="vrd-dossier-banner"><div className="vrd-dossier-banner-main"><div className="vrd-dossier-photo"><img src={photo} alt={player} onError={(event) => { event.currentTarget.style.visibility = "hidden"; }} /></div><div className="vrd-dossier-player-info"><span>PLAYER DOSSIER</span><h1>{player}</h1><div className="vrd-dossier-team-line"><PlayerClubBadge player={row} size={27}/><b>{dataPlayerClub(row) || "Team not listed"}</b></div><div className="vrd-dossier-details">{details.map(([label, value]) => <span key={label}><b>{label}</b>{String(value)}</span>)}</div><section className="vrd-dossier-scout-rating"><strong>The scout’s rating</strong>{[["now", "Now"], ["potential", "Potential"]].map(([key, label]) => <div className="vrd-dossier-rating-row" key={key}><span>{label}</span><div className="vrd-dossier-stars">{[1, 2, 3, 4, 5].map((star) => <span key={star}>{(scoutRating[key]?.stars || 0) >= star ? "★" : "☆"}</span>)}</div><span className="vrd-dossier-rating-tier">{scoutRating[key]?.tier || "Tier"}</span><span className="vrd-dossier-rating-note">{scoutRating[key]?.note || ""}</span></div>)}</section></div><DossierPitchMap position={position} pitchColor={appearance.accent || palette.accent} inkColor={readableTextFor(appearance.accent || palette.accent)}/></div><div className="vrd-dossier-stats">{stats.slice(0, 5).map((stat, index) => <label key={index}><span>{stat.label}</span><strong>{stat.value || "—"}</strong></label>)}</div></header>
      {(dossier.strengths?.length || dossier.weaknesses?.length || dossier.summary) ? <div className="vrd-dossier-editorial">{[["Strengths", dossier.strengths || [], "strengths"], ["Weaknesses", dossier.weaknesses || [], "weaknesses"]].map(([title, points, kind]) => <section className={`vrd-dossier-note-card vrd-dossier-note-${kind}`} key={kind}><div className="vrd-dossier-note-heading"><h2>{title}</h2></div><ul>{points.length ? points.map((point, index) => <li key={`${kind}-${index}`}>{point}</li>) : <li className="vrd-dossier-note-empty">No points added.</li>}</ul></section>)}{dossier.summary && <section className="vrd-dossier-summary"><label>Summary</label><p>{dossier.summary}</p></section>}</div> : null}
      <div className="vrd-dossier-charts vrd-saved-dossier-charts" style={{ minHeight: canvasHeight }}>{items.map((item, index) => <section className={`vrd-dossier-chart${(item.width || 100) < 80 ? " vrd-dossier-chart-half" : ""}`} key={item.id || index} style={{ left: `${item.x || 0}%`, top: item.y || 0, width: `${item.width || 100}%`, height: item.height || 460 }}><div className="vrd-dossier-chart-heading"><h2>{item.title || "Player chart"}</h2></div><DossierChartViewport fit={item.fit || "fit"}>{graphicFor(item)}</DossierChartViewport></section>)}</div>
    </div>
  </article>;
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
  if (type === "report-list") return <div className="vrd-report-list">{reports.slice(0, 8).map((report, i) => <article key={report.id || report.assignment_id || i}><div className="vrd-report-list-person"><ReportPlayerPhoto report={report} size={44}/><div><b>{playerName(report)}</b><span className="vrd-club-line"><ClubBadge club={playerClub(report)} size={18}/>{playerClub(report)} · {report.position || report.report?.playedPosition || "Position not added"}</span></div></div><div className="vrd-list-grades"><small>Potential <strong>{reportValue(report, "potential")}</strong></small><small>Performance <strong>{reportValue(report, "performance")}/5</strong></small></div><ReportObservationBoxes report={report}/></article>)}</div>;
  return <div className="vrd-player-card"><div className="vrd-player-card-header"><ReportPlayerPhoto report={first} size={82}/><div><div className="vrd-player-card-kicker">PLAYER REPORT</div><h2>{playerName(first)}</h2><p className="vrd-club-line"><ClubBadge club={playerClub(first)} size={22}/>{playerClub(first)} · {reportValue(first, "position", "playedPosition")}</p></div></div><div className="vrd-player-card-grades"><div><small>Potential</small><strong>{reportValue(first, "potential")}</strong></div><div><small>Performance</small><strong>{reportValue(first, "performance")}/5</strong></div></div><div className="vrd-player-card-fixture"><small>FIXTURE</small><b>{reportValue(first, "game", "fixture_summary", "fixture")}</b><span>{reportValue(first, "date", "completed_at")}</span></div><blockquote>{reportValue(first.report, "conclusion", "Conclusion")}</blockquote><ReportObservationBoxes report={first}/></div>;
}

export default function VisualReportDesigner({ mode, rows: initialRows = [], reports = [], teamKey = "Team", metrics: initialMetrics = [], initiallyBlank = false, selectedTeam = "", defaultTitle = "Visual report", defaultPlayer = "", resetPlayerSelection = false, onPlayerSelectionReset, persistKey = `scoutpro-visual-designer:${mode}`, onClose }) {
  const { user, refreshAppState } = useAuth();
  const [workingRows, setWorkingRows] = useState(() => initiallyBlank ? [] : initialRows);
  const [workingMetrics, setWorkingMetrics] = useState(() => initiallyBlank ? [] : initialMetrics);
  const [uploadedDataFileName, setUploadedDataFileName] = useState("");
  const [dataUploadError, setDataUploadError] = useState("");
  const rows = workingRows;
  const metrics = workingMetrics;
  const saved = useMemo(() => {
    try {
      const current = localStorage.getItem(persistKey);
      if (current) return JSON.parse(current);
      if (mode === "player-data") {
        const olderKeys = Object.keys(localStorage).filter((key) => key.startsWith(`${persistKey}:`));
        for (const key of olderKeys.reverse()) {
          const older = localStorage.getItem(key);
          if (!older) continue;
          const restored = JSON.parse(older);
          localStorage.setItem(persistKey, older);
          return restored;
        }
      }
      return {};
    } catch { return {}; }
  }, [persistKey, mode]);
  const previewRef = useRef(null);
  const dossierCanvasRef = useRef(null);
  const dossierPointerRef = useRef(null);
  const dossierAnimationFrameRef = useRef(null);
  const [activePanel, setActivePanel] = useState(saved.activePanel || "Data");
  const [visual, setVisual] = useState(saved.visual || (mode === "team" ? "scatter" : mode === "player-data" ? "pizza" : "player-card"));
  const [theme, setTheme] = useState(saved.theme || "Plain");
  const [paletteOverrides, setPaletteOverrides] = useState(saved.paletteOverrides || {});
  const [layout, setLayout] = useState(saved.layout || "Portrait");
  const [backgroundStyle, setBackgroundStyle] = useState(saved.backgroundStyle || "None");
  const [accent, setAccent] = useState(saved.accent || PALETTES.Plain.accent);
  const [vennColors, setVennColors] = useState(saved.vennColors || { a: "#68aa5d", b: "#df82aa", c: "#6ab5a1", center: "#e93697" });
  const [highlightVennCenter, setHighlightVennCenter] = useState(Boolean(saved.highlightVennCenter));
  const [outlineSelectedPlayer, setOutlineSelectedPlayer] = useState(Boolean(saved.outlineSelectedPlayer));
  const savedHeadingFollowsPlayer = saved.heading && (saved.heading === saved.selectedDataPlayer || saved.heading === saved.defaultTitleContext);
  const defaultPlayerChanged = Boolean(defaultPlayer && saved.defaultPlayerContext && defaultPlayer !== saved.defaultPlayerContext);
  const initialHeading = mode === "player-data" && (defaultPlayerChanged || resetPlayerSelection) && savedHeadingFollowsPlayer ? defaultTitle : saved.heading || defaultTitle;
  const [heading, setHeading] = useState(initialHeading);
  const [subheading, setSubheading] = useState(saved.subheading || "");
  const [scatterTitle, setScatterTitle] = useState(() => {
    const savedX = saved.metricX || metrics[0] || "";
    const savedY = saved.metricY || metrics[1] || savedX;
    const savedTitle = String(saved.scatterTitle || "").trim();
    return savedTitle && savedTitle !== "Player Scatter" ? savedTitle : savedY && savedX ? `${savedY} vs ${savedX}` : "Player Scatter";
  });
  const [footer, setFooter] = useState(() => {
    const savedFooter = saved.footer || "ScoutPro · Internal analysis";
    const playerChanged = defaultPlayer && saved.selectedDataPlayer && defaultPlayer !== saved.selectedDataPlayer;
    return playerChanged && /analysis$/i.test(String(savedFooter).trim()) && !/scoutpro/i.test(savedFooter) ? `${defaultPlayer} Analysis` : savedFooter;
  });
  const [labels, setLabels] = useState(saved.labels || (mode === "player-data" ? "All" : "Standouts"));
  const [metricX, setMetricX] = useState(saved.metricX || metrics[0] || "");
  const [metricY, setMetricY] = useState(saved.metricY || metrics[1] || metrics[0] || "");
  const [metricZ, setMetricZ] = useState(saved.metricZ || metrics[2] || metrics[0] || "");
  const [threshold, setThreshold] = useState(saved.threshold || "Top 50%");
  const [highlightedTeam, setHighlightedTeam] = useState(saved.highlightedTeam || selectedTeam);
  const [highlightedMiddleTeam, setHighlightedMiddleTeam] = useState(saved.highlightedMiddleTeam || "");
  const initialSavedPlayerMatchesSource = !resetPlayerSelection && (!defaultPlayer || !saved.defaultPlayerContext || saved.defaultPlayerContext === defaultPlayer);
  const initialDataPlayer = initialSavedPlayerMatchesSource && rows.some((row) => dataPlayerName(row) === saved.selectedDataPlayer)
    ? saved.selectedDataPlayer
    : defaultPlayer || dataPlayerName(rows[0] || {});
  const [selectedDataPlayer, setSelectedDataPlayer] = useState(initialDataPlayer);
  useEffect(() => {
    if (mode !== "player-data" || !rows.length || rows.some((row) => dataPlayerName(row) === selectedDataPlayer)) return;
    const availableNames = rows.map(dataPlayerName);
    const nextPlayer = [saved.selectedDataPlayer, defaultPlayer, availableNames[0]].find((name) => name && availableNames.includes(name));
    if (!nextPlayer) return;
    setSelectedDataPlayer(nextPlayer);
    setHeading((current) => current === saved.selectedDataPlayer || current === defaultTitle ? nextPlayer : current);
  }, [mode, rows, selectedDataPlayer, saved, defaultPlayer, defaultTitle]);
  const [headToHeadPlayers, setHeadToHeadPlayers] = useState(saved.headToHeadPlayers || []);
  const [uploadedPlayerPhotos, setUploadedPlayerPhotos] = useState(saved.uploadedPlayerPhotos || {});
  const [photoUploadBusy, setPhotoUploadBusy] = useState(false);
  const [photoUploadMessage, setPhotoUploadMessage] = useState("");
  const [photoUnavailable, setPhotoUnavailable] = useState(false);
  const photoInputRef = useRef(null);
  const [pizzaMetrics, setPizzaMetrics] = useState(saved.pizzaMetrics || metrics.slice(0, 8));
  const metricSelectionInitialized = useRef(false);
  const [pizzaColor, setPizzaColor] = useState(saved.pizzaColor || "#d946ef");
  const [averageColor, setAverageColor] = useState(saved.averageColor || "#253b70");
  const [showAverage, setShowAverage] = useState(saved.showAverage || false);
  const [showFindingBoxes, setShowFindingBoxes] = useState(saved.showFindingBoxes ?? true);
  const [redThreshold, setRedThreshold] = useState(saved.redThreshold ?? 25);
  const [amberThreshold, setAmberThreshold] = useState(saved.amberThreshold ?? 75);
  const [pizzaCaption, setPizzaCaption] = useState(saved.pizzaCaption || "");
  const [search, setSearch] = useState(saved.search || "");
  const [playerDropdownOpen, setPlayerDropdownOpen] = useState(false);
  const [playerSearch, setPlayerSearch] = useState("");
  const [selectedReportId, setSelectedReportId] = useState(saved.selectedReportId || String(reports[0]?.id || reports[0]?.assignment_id || ""));
  const [secondReportId, setSecondReportId] = useState(saved.secondReportId || String(reports[1]?.id || reports[1]?.assignment_id || ""));
  const [notice, setNotice] = useState("");
  const [dossierItems, setDossierItems] = useState(saved.dossierItems || []);
  const [dossierPlayer, setDossierPlayer] = useState(saved.dossierPlayer || "");
  const [dossierSourceRows, setDossierSourceRows] = useState(saved.dossierSourceRows || null);
  const [dossierSourceMetrics, setDossierSourceMetrics] = useState(saved.dossierSourceMetrics || null);
  const [dossierSummary, setDossierSummary] = useState(saved.dossierSummary || "");
  const [dossierStrengths, setDossierStrengths] = useState(saved.dossierStrengths || []);
  const [dossierWeaknesses, setDossierWeaknesses] = useState(saved.dossierWeaknesses || []);
  const [dossierStats, setDossierStats] = useState(mode === "team" ? teamDossierStats(saved.dossierStats || []) : saved.dossierStats || [{ label: "Goals", value: "" }, { label: "Assists", value: "" }, { label: "Appearances", value: "" }, { label: "Minutes", value: "" }, { label: "Rating", value: "" }]);
  const [dossierScoutRating, setDossierScoutRating] = useState(saved.dossierScoutRating || { now: { stars: 0, tier: "", note: "" }, potential: { stars: 0, tier: "", note: "" } });
  const savedDossiersKey = `${persistKey}:saved-dossiers`;
  const [savedDossiers, setSavedDossiers] = useState(() => {
    try { const value = JSON.parse(localStorage.getItem(savedDossiersKey) || "[]"); return Array.isArray(value) ? value : []; } catch { return []; }
  });
  const [savedDossiersLocalKey, setSavedDossiersLocalKey] = useState(savedDossiersKey);
  const [savedDossiersCloudScope, setSavedDossiersCloudScope] = useState("");
  const savedDossierCloudQueue = useRef(Promise.resolve());
  const [selectedSavedDossier, setSelectedSavedDossier] = useState(saved.activeSavedDossierId || "");
  const initialSavedDossierId = useRef(saved.activeSavedDossierId || "").current;
  const [savedDossierMenuOpen, setSavedDossierMenuOpen] = useState(false);
  const [showDossier, setShowDossier] = useState(Boolean(saved.showDossier || ((mode === "team" || mode === "player-data") && !rows.length)));
  const [dossierPhotoUnavailable, setDossierPhotoUnavailable] = useState(false);
  useEffect(() => { if (resetPlayerSelection) onPlayerSelectionReset?.(); }, [resetPlayerSelection, onPlayerSelectionReset]);
  useEffect(() => {
    setSavedDossiersLocalKey(savedDossiersKey);
    try { const value = JSON.parse(localStorage.getItem(savedDossiersKey) || "[]"); setSavedDossiers(Array.isArray(value) ? value : []); } catch { setSavedDossiers([]); }
  }, [savedDossiersKey]);
  useEffect(() => { if (savedDossiersLocalKey !== savedDossiersKey) return; try { localStorage.setItem(savedDossiersKey, JSON.stringify(savedDossiers)); } catch {} }, [savedDossiersKey, savedDossiersLocalKey, savedDossiers]);
  useEffect(() => {
    if (!user?.id) { setSavedDossiersCloudScope(""); return undefined; }
    let active = true;
    setSavedDossiersCloudScope("");
    (async () => {
      const { data, error } = await supabase.from("user_app_state").select("playerSummaries").eq("user_id", user.id).maybeSingle();
      if (error) { console.error("Could not load saved dossiers from this account", error); return; }
      if (!active) return;
      const cloudDossiers = data?.playerSummaries?.__visualReportDossiers || [];
      const localDossiers = (() => { try { const value = JSON.parse(localStorage.getItem(savedDossiersKey) || "[]"); return Array.isArray(value) ? value : []; } catch { return []; } })();
      const matchingCloud = Array.isArray(cloudDossiers) ? cloudDossiers.filter((item) => item?.designerKey === persistKey) : [];
      const merged = new Map(matchingCloud.map((item) => [String(item.id), item]));
      localDossiers.forEach((item) => { if (item?.id && !merged.has(String(item.id))) merged.set(String(item.id), { ...item, designerKey: persistKey }); });
      setSavedDossiers([...merged.values()].sort((a, b) => String(b.updatedAt || b.id).localeCompare(String(a.updatedAt || a.id))));
      setSavedDossiersCloudScope(`${user.id}:${persistKey}`);
    })().catch((error) => console.error("Could not load saved dossiers from this account", error));
    return () => { active = false; };
  }, [user?.id, persistKey, savedDossiersKey]);
  useEffect(() => {
    if (!user?.id || savedDossiersCloudScope !== `${user.id}:${persistKey}`) return;
    const currentDossiers = savedDossiers.map((item) => ({ ...item, designerKey: persistKey }));
    savedDossierCloudQueue.current = savedDossierCloudQueue.current.catch(() => {}).then(async () => {
      const { data, error: readError } = await supabase.from("user_app_state").select("playerSummaries").eq("user_id", user.id).maybeSingle();
      if (readError) throw readError;
      const playerSummaries = data?.playerSummaries || {};
      const allDossiers = Array.isArray(playerSummaries.__visualReportDossiers) ? playerSummaries.__visualReportDossiers : [];
      const mergedDossiers = [...allDossiers.filter((item) => item?.designerKey !== persistKey), ...currentDossiers];
      const { error: writeError } = await supabase.from("user_app_state").upsert({ user_id: user.id, playerSummaries: { ...playerSummaries, __visualReportDossiers: mergedDossiers }, updated_at: new Date().toISOString() }, { onConflict: "user_id" });
      if (writeError) throw writeError;
      await refreshAppState?.();
    }).catch((error) => console.error("Could not sync saved dossiers to this account", error));
  }, [savedDossiers, savedDossiersCloudScope, user?.id, persistKey, refreshAppState]);
  const handleDataPlayerChange = (nextPlayer) => {
    const previousFooter = String(footer || "").trim();
    setSelectedDataPlayer(nextPlayer);
    setHeading(nextPlayer);
    if (previousFooter && /analysis$/i.test(previousFooter) && !/scoutpro/i.test(previousFooter)) setFooter(`${nextPlayer} Analysis`);
  };
  useEffect(() => {
    try { localStorage.setItem(persistKey, JSON.stringify({ activePanel, visual, theme, paletteOverrides, layout, backgroundStyle, accent, vennColors, highlightVennCenter, outlineSelectedPlayer, heading, defaultTitleContext: defaultTitle, subheading, scatterTitle, footer, labels, metricX, metricY, metricZ, threshold, highlightedTeam, highlightedMiddleTeam, selectedDataPlayer, defaultPlayerContext: defaultPlayer, headToHeadPlayers, uploadedPlayerPhotos, pizzaMetrics, pizzaColor, averageColor, showAverage, showFindingBoxes, redThreshold, amberThreshold, pizzaCaption, search, selectedReportId, secondReportId, dossierItems, dossierPlayer, activeSavedDossierId: selectedSavedDossier, dossierSummary, dossierStrengths, dossierWeaknesses, dossierStats, dossierScoutRating, showDossier })); } catch {}
  }, [persistKey, defaultPlayer, defaultTitle, activePanel, visual, theme, paletteOverrides, layout, backgroundStyle, accent, vennColors, highlightVennCenter, outlineSelectedPlayer, heading, subheading, scatterTitle, footer, labels, metricX, metricY, metricZ, threshold, highlightedTeam, highlightedMiddleTeam, selectedDataPlayer, headToHeadPlayers, uploadedPlayerPhotos, pizzaMetrics, pizzaColor, averageColor, showAverage, showFindingBoxes, redThreshold, amberThreshold, pizzaCaption, search, selectedReportId, secondReportId, dossierItems, dossierPlayer, selectedSavedDossier, dossierSummary, dossierStrengths, dossierWeaknesses, dossierStats, dossierScoutRating, showDossier]);
  const palette = { ...PALETTES[theme], ...paletteOverrides, accent };
  const filteredRows = useMemo(() => {
    const q = search.trim().toLowerCase();
    return rows.filter((row) => {
      const searchableValue = mode === "player-data" ? dataPlayerName(row) : row[teamKey];
      return !q || String(searchableValue || "").toLowerCase().includes(q);
    });
  }, [rows, search, teamKey, mode]);
  const matchingPlayerRows = useMemo(() => {
    const query = playerSearch.trim().toLowerCase();
    return rows.filter((row) => !query || dataPlayerName(row).toLowerCase().includes(query));
  }, [rows, playerSearch]);
  const middleTeams = useMemo(() => getMiddleTeams(filteredRows, teamKey, [metricX, metricY, metricZ], threshold), [filteredRows, teamKey, metricX, metricY, metricZ, threshold]);
  const pizzaMetricOptions = useMemo(() => metrics.filter((metric) => rows.some((row) => numberValue(row[metric]) !== null) && (mode !== "player-data" || (!/^(id|age|dob|birth|year|number|shirt|minutes played)$/i.test(metric) && !/name|team|club|position|nationality|competition|league|country|photo|url/i.test(metric)))), [metrics, mode, rows]);
  useEffect(() => {
    if (!pizzaMetricOptions.length) return;
    setPizzaMetrics((current) => {
      const currentSelection = Array.isArray(current) ? current : [];
      if (!metricSelectionInitialized.current) {
        metricSelectionInitialized.current = true;
        return [...pizzaMetricOptions];
      }
      const availableSelection = currentSelection.filter((metric) => pizzaMetricOptions.includes(metric));
      if (availableSelection.length) {
        return availableSelection.length === currentSelection.length ? current : availableSelection;
      }
      return [...pizzaMetricOptions];
    });
  }, [pizzaMetricOptions]);
  useEffect(() => {
    if (!rows.length) return;
    const names = rows.map(dataPlayerName);
    setHeadToHeadPlayers((current) => {
      const valid = current.filter((name) => names.includes(name));
      if (valid.length >= 2) return valid.slice(0, 3);
      const defaults = [selectedDataPlayer, ...names.filter((name) => name !== selectedDataPlayer)].filter((name) => names.includes(name));
      return [...valid, ...defaults.filter((name) => !valid.includes(name))].slice(0, 3);
    });
  }, [rows, selectedDataPlayer]);
  const togglePizzaMetric = (metric) => setPizzaMetrics((current) => {
    const availableSelection = (Array.isArray(current) ? current : []).filter((item) => pizzaMetricOptions.includes(item));
    if (availableSelection.includes(metric)) return availableSelection.filter((item) => item !== metric);
    return [...availableSelection, metric];
  });
  const allPizzaMetricsSelected = pizzaMetricOptions.length > 0 && pizzaMetricOptions.every((metric) => pizzaMetrics.includes(metric));
  const renderMetricPicker = (title) => <div className="vrd-pizza-metric-picker"><div className="vrd-pizza-metric-toolbar"><strong>{title}</strong><button type="button" onClick={() => setPizzaMetrics(allPizzaMetricsSelected ? [] : [...pizzaMetricOptions])}>{allPizzaMetricsSelected ? "Clear all" : "Select all"}</button></div><small>{pizzaMetrics.filter((metric) => pizzaMetricOptions.includes(metric)).length} of {pizzaMetricOptions.length} selected.</small>{pizzaMetricOptions.map((metric) => <label key={metric}><input type="checkbox" checked={pizzaMetrics.includes(metric)} onChange={() => togglePizzaMetric(metric)} /><span>{metric}</span></label>)}</div>;
  const filteredReports = useMemo(() => {
    const q = search.trim().toLowerCase();
    return reports.filter((report) => !q || [playerName(report), playerClub(report), report.position, report.report?.conclusion].join(" ").toLowerCase().includes(q));
  }, [reports, search]);
  const isTeam = mode === "team";
  const isPlayerData = mode === "player-data";
  const uploadPlayerDataset = async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    setDataUploadError("");
    const acceptRows = (rawRows) => {
      const nextRows = (rawRows || []).filter((row) => row && typeof row === "object" && Object.values(row).some((value) => String(value ?? "").trim() !== ""));
      if (!nextRows.length) throw new Error("No player rows were found in that file.");
      const nextMetrics = [...new Set(nextRows.flatMap((row) => Object.keys(row)))].filter((key) => {
        const values = nextRows.map((row) => numberValue(row[key])).filter((value) => value !== null);
        return values.length >= Math.max(1, Math.ceil(nextRows.length * .6)) && !/name|team|club|position|nationality|competition|league|country|photo|url|(^|\s)(id|age|dob|birth|shirt|number)(\s|$)/i.test(key);
      });
      setWorkingRows(nextRows);
      setWorkingMetrics(nextMetrics);
      setUploadedDataFileName(file.name);
      setPizzaMetrics(nextMetrics);
      if (nextRows.some((row) => dataPlayerName(row) === defaultPlayer)) setSelectedDataPlayer(defaultPlayer);
      else if (!nextRows.some((row) => dataPlayerName(row) === selectedDataPlayer)) setSelectedDataPlayer(dataPlayerName(nextRows[0]));
    };
    try {
      const extension = file.name.split(".").pop()?.toLowerCase();
      if (extension === "xlsx" || extension === "xls") {
        const bytes = await file.arrayBuffer();
        const workbook = XLSX.read(bytes, { type: "array" });
        const firstSheet = workbook.Sheets[workbook.SheetNames[0]];
        acceptRows(XLSX.utils.sheet_to_json(firstSheet, { defval: "" }));
      } else {
        Papa.parse(file, { header: true, skipEmptyLines: true, complete: (result) => {
          try { acceptRows(result.data); } catch (error) { setDataUploadError(error?.message || "Could not read this file."); }
        }, error: (error) => setDataUploadError(error?.message || "Could not read this file.") });
      }
    } catch (error) {
      setDataUploadError(error?.message || "Could not read this file.");
    } finally {
      event.target.value = "";
    }
  };
  useEffect(() => {
    if (!isPlayerData || visual !== "venn" || pizzaMetricOptions.length < 3) return;
    const selected = [];
    [metricX, metricY, metricZ].forEach((metric) => {
      if (pizzaMetricOptions.includes(metric) && !selected.includes(metric)) selected.push(metric);
    });
    for (const metric of pizzaMetricOptions) {
      if (selected.length === 3) break;
      if (!selected.includes(metric)) selected.push(metric);
    }
    if (selected[0] !== metricX) setMetricX(selected[0] || "");
    if (selected[1] !== metricY) setMetricY(selected[1] || "");
    if (selected[2] !== metricZ) setMetricZ(selected[2] || "");
  }, [isPlayerData, visual, pizzaMetricOptions, metricX, metricY, metricZ]);
  const activeSavedDossier = savedDossiers.find((item) => item.id === selectedSavedDossier);
  useEffect(() => {
    if (!initialSavedDossierId) return;
    const appearance = savedDossiers.find((item) => item.id === initialSavedDossierId)?.appearance;
    if (!appearance) return;
    const restoredTheme = PALETTES[appearance.theme] ? appearance.theme : "Plain";
    setTheme(restoredTheme);
    setPaletteOverrides(appearance.palette || {});
    setAccent(appearance.accent || appearance.palette?.accent || PALETTES[restoredTheme].accent);
    setBackgroundStyle(appearance.backgroundStyle || "None");
    setLayout(PAGE_LAYOUTS[appearance.layout] ? appearance.layout : "Portrait");
    setPizzaColor(appearance.pizzaColor || "#d946ef");
    setAverageColor(appearance.averageColor || "#253b70");
    setVennColors(appearance.vennColors || { a: "#68aa5d", b: "#df82aa", c: "#6ab5a1", center: "#e93697" });
  }, [initialSavedDossierId, savedDossiers]);
  const dossierDataRows = activeSavedDossier?.rows || dossierSourceRows || rows;
  const dossierDataMetrics = activeSavedDossier?.metrics || dossierSourceMetrics || metrics;
  const dossierTeamKey = useMemo(() => findTeamColumn(dossierDataRows, teamKey), [dossierDataRows, teamKey]);
  const dossierStatsForDisplay = isTeam ? teamDossierStatsWithGoalDifference(dossierStats) : dossierStats;
  const dossierTeamRow = dossierDataRows.find((row) => String(row?.[dossierTeamKey] || "") === (dossierPlayer || highlightedTeam)) || {};
  const selectedPlayerRow = dossierDataRows.find((row) => dataPlayerName(row) === selectedDataPlayer) || {};
  const selectedPlayerPhoto = uploadedPlayerPhotos[selectedDataPlayer] || dataPlayerPhoto(selectedPlayerRow) || `https://syjsmvvsvvprxibqoizw.supabase.co/storage/v1/object/public/player-photos/player-photos/${playerPhotoPath(selectedDataPlayer)}.png`;
  const dossierRow = dossierDataRows.find((row) => dataPlayerName(row) === dossierPlayer) || selectedPlayerRow;
  const dossierName = dossierPlayer || selectedDataPlayer;
  const dossierPhoto = uploadedPlayerPhotos[dossierName] || dataPlayerPhoto(dossierRow) || `https://syjsmvvsvvprxibqoizw.supabase.co/storage/v1/object/public/player-photos/player-photos/${playerPhotoPath(dossierName)}.png`;
  const dossierDetails = [["Position", ["Primary Position", "Position", "Display Position", "Role"]], ["Age", ["Age"]], ["Nationality", ["Nationality", "Nationalities"]], ["Preferred foot", ["Preferred Foot", "Preferred foot", "Foot", "foot"]], ["Height", ["Height", "Height (cm)"]], ["Minutes", ["Minutes Played", "Minutes", "Min"]], ["Competition", ["Competition Name", "Competition", "League"]]]
    .map(([label, keys]) => [label, keys.map((key) => dossierRow?.[key]).find((value) => value !== undefined && value !== null && String(value).trim() && String(value).trim() !== "—")])
    .filter(([, value]) => value !== undefined);
  const dossierPosition = String(dossierDetails.find(([label]) => label === "Position")?.[1] || "");
  const dossierCanvasHeight = Math.max(720, ...dossierItems.map((item) => (item.y || 0) + (item.height || 460) + 28));
  const beginDossierEdit = (event, item, mode, corner = "se") => {
    event.preventDefault();
    const target = event.currentTarget.closest?.(".vrd-dossier-chart") || event.currentTarget;
    target.setPointerCapture?.(event.pointerId);
    dossierPointerRef.current = { id: item.id, mode, corner, pointerId: event.pointerId, startX: event.clientX, startY: event.clientY, x: item.x || 0, y: item.y || 0, width: item.width || 100, height: item.height || 460, aspect: item.aspect, canvasWidth: dossierCanvasRef.current?.clientWidth || 900, element: target };
  };
  const getDossierEditValues = (edit, clientX, clientY) => {
    const dx = clientX - edit.startX; const dy = clientY - edit.startY;
    const sx = edit.corner.includes("w") ? -1 : 1; const sy = edit.corner.includes("n") ? -1 : 1;
    if (edit.mode === "move") return { x: Math.max(0, Math.min(100 - edit.width, edit.x + dx / edit.canvasWidth * 100)), y: Math.max(0, edit.y + dy), width: edit.width, height: edit.height };
    const startWidthPx = edit.width * edit.canvasWidth / 100;
    const startContentHeight = Math.max(1, edit.height - 52);
    const ratio = edit.aspect || (startWidthPx / startContentHeight);
    const targetWidth = startWidthPx + dx * sx;
    const targetHeight = startContentHeight + dy * sy;
    const projectedHeight = (ratio * targetWidth + targetHeight) / (ratio * ratio + 1);
    let contentHeight = Math.max(1, projectedHeight);
    let widthPx = ratio * contentHeight;
    const minWidth = edit.canvasWidth * .28;
    if (widthPx < minWidth) { widthPx = minWidth; contentHeight = widthPx / ratio; }
    if (widthPx > edit.canvasWidth) { widthPx = edit.canvasWidth; contentHeight = widthPx / ratio; }
    const width = Math.max(28, Math.min(100, widthPx / edit.canvasWidth * 100));
    const height = Math.max(220, widthPx / ratio + 52);
    return { width, height, x: Math.max(0, Math.min(100 - width, edit.x + (sx < 0 ? edit.width - width : 0))), y: Math.max(0, edit.y + (sy < 0 ? edit.height - height : 0)) };
  };
  const showDossierEdit = (edit, values) => {
    if (!edit.element) return;
    edit.element.style.left = `${values.x}%`;
    edit.element.style.top = `${values.y}px`;
    edit.element.style.width = `${values.width}%`;
    edit.element.style.height = `${values.height}px`;
  };
  const updateDossierEdit = (event) => {
    const edit = dossierPointerRef.current;
    if (!edit || edit.pointerId !== event.pointerId) return;
    edit.latestX = event.clientX;
    edit.latestY = event.clientY;
    if (dossierAnimationFrameRef.current !== null) return;
    dossierAnimationFrameRef.current = requestAnimationFrame(() => {
      dossierAnimationFrameRef.current = null;
      const active = dossierPointerRef.current;
      if (active?.pointerId === event.pointerId) showDossierEdit(active, getDossierEditValues(active, active.latestX, active.latestY));
    });
  };
  const endDossierEdit = (event) => {
    const edit = dossierPointerRef.current;
    if (edit?.pointerId !== event.pointerId) return;
    if (dossierAnimationFrameRef.current !== null) cancelAnimationFrame(dossierAnimationFrameRef.current);
    dossierAnimationFrameRef.current = null;
    const values = getDossierEditValues(edit, event.clientX, event.clientY);
    showDossierEdit(edit, values);
    setDossierItems((current) => current.map((item) => item.id === edit.id ? { ...item, ...values } : item));
    dossierPointerRef.current = null;
  };
  const currentChartTitle = isTeam ? (visual === "scatter" ? `${metricY} vs ${metricX}` : visual === "team-ranks" ? "Team League Metric Ranks" : visual === "venn" ? `${metricX} vs ${metricY} vs ${metricZ}` : ({ pizza: "Team Pizza Chart", ranking: metricY, comparison: "Team vs League Average" }[visual] || "Team Chart")) : visual === "scatter" ? scatterTitle : visual === "venn" ? `${metricY} vs ${metricX} vs ${metricZ}` : visual === "player-ranking" ? metricX : ({ pizza: "Player Pizza Chart", radar: "Player Radar Chart", "metric-bars": "Player Metric Bars", "head-to-head": "Player Head to Head", scorecard: "Player Scorecard" }[visual] || "Player Chart");
  const addCurrentChartToDossier = () => {
    const entityName = isTeam ? highlightedTeam : selectedDataPlayer;
    if (dossierPlayer && dossierPlayer !== entityName && dossierItems.length) {
      setNotice(`This dossier is for ${dossierPlayer}. Start a new dossier to add charts for another ${isTeam ? "team" : "player"}.`);
      return;
    }
    const canvasWidth = dossierCanvasRef.current?.clientWidth || 900;
    const columns = canvasWidth >= 700 ? 2 : 1;
    const column = dossierItems.length % columns;
    const priorRow = dossierItems.slice(Math.max(0, dossierItems.length - columns));
    const nextY = dossierItems.length === 0 || column > 0 ? (priorRow[0]?.y || 0) : Math.max(...priorRow.map((existing) => (existing.y || 0) + (existing.height || 460))) + 18;
    const item = { id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`, entityType: isTeam ? "team" : "player", visual, player: isPlayerData ? selectedDataPlayer : undefined, team: isTeam ? highlightedTeam : undefined, highlightedMiddleTeam, title: currentChartTitle, metricX, metricY, metricZ, labels, pizzaMetrics: [...pizzaMetrics], headToHeadPlayers: [...headToHeadPlayers], threshold, pizzaColor, averageColor, showAverage, showFindingBoxes, redThreshold, amberThreshold, pizzaCaption, vennColors: { ...vennColors }, highlightVennCenter, outlineSelectedPlayer, footer, ...(isTeam ? { rows: cloneDossierSnapshot(rows), metrics: [...metrics] } : {}), x: columns === 2 ? column * 50 : 0, y: nextY, width: columns === 2 ? 50 : 100, height: 460, fit: "fit" };
    if (!dossierSourceRows) { setDossierSourceRows(rows); setDossierSourceMetrics(metrics); }
    setDossierItems((current) => [...current, item]);
    setDossierPlayer(entityName);
    setNotice(`${currentChartTitle} added to the dossier.`);
  };
  const arrangeDossierCharts = () => {
    const canvasWidth = dossierCanvasRef.current?.clientWidth || 900;
    const columns = canvasWidth >= 700 ? 2 : 1;
    const arranged = [];
    let y = 0;
    for (let index = 0; index < dossierItems.length; index += columns) {
      const row = dossierItems.slice(index, index + columns);
      const rowHeight = Math.max(...row.map((item) => {
        const width = canvasWidth / columns;
        return item.aspect ? Math.max(260, width / item.aspect + 52) : Math.max(380, item.height || 460);
      }));
      const rowY = y;
      row.forEach((item, offset) => {
        const width = columns === 2 ? 50 : 100;
        const height = item.aspect ? Math.max(260, (canvasWidth * width / 100) / item.aspect + 52) : rowHeight;
        arranged.push({ ...item, x: columns === 2 ? offset * 50 : 0, y: rowY, width, height });
      });
      y += rowHeight + 18;
    }
    setDossierItems(arranged);
  };
  const updateDossierBullet = (kind, index, value) => {
    const setter = kind === "strengths" ? setDossierStrengths : setDossierWeaknesses;
    setter((current) => current.map((point, pointIndex) => pointIndex === index ? value : point));
  };
  const removeDossierBullet = (kind, index) => {
    const setter = kind === "strengths" ? setDossierStrengths : setDossierWeaknesses;
    setter((current) => current.filter((_, pointIndex) => pointIndex !== index));
  };
  const toggleDossierChartWidth = (item) => {
    const canvasWidth = dossierCanvasRef.current?.clientWidth || 900;
    setDossierItems((current) => current.map((entry) => {
      if (entry.id !== item.id) return entry;
      const width = (entry.width || 100) >= 80 ? 50 : 100;
      const height = entry.aspect ? Math.max(260, canvasWidth * width / 100 / entry.aspect + 52) : (entry.height || 460);
      return { ...entry, x: width === 100 ? 0 : Math.min(entry.x || 0, 50), width, height };
    }));
  };
  const startNewDossier = () => { const entityName = isTeam ? highlightedTeam : selectedDataPlayer; setDossierItems([]); setDossierPlayer(entityName); setDossierSourceRows(rows); setDossierSourceMetrics(metrics); setDossierSummary(""); setDossierStrengths([]); setDossierWeaknesses([]); if (isTeam) setDossierStats(teamDossierStats()); setShowDossier(true); setSelectedSavedDossier(""); setNotice(`Started a dossier for ${entityName || (isTeam ? "team" : "player")}.`); };
  const saveCurrentDossier = () => {
    const proposedName = `${dossierPlayer || selectedDataPlayer || "Player"} dossier`;
    const name = window.prompt("Name this dossier so you can reopen it later:", proposedName)?.trim();
    if (!name) return;
    const savedDossier = {
      id: activeSavedDossier?.id || `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      name,
      updatedAt: new Date().toISOString(),
      designerKey: persistKey,
      entityType: isTeam ? "team" : "player",
      player: dossierPlayer || selectedDataPlayer,
      team: isTeam ? dossierPlayer || highlightedTeam : undefined,
      // An open saved dossier owns its original data snapshot. Current upload
      // rows are only used when creating a brand-new dossier.
      rows: cloneDossierSnapshot(activeSavedDossier?.rows || dossierSourceRows || rows),
      metrics: [...(activeSavedDossier?.metrics || dossierSourceMetrics || metrics)],
      items: dossierItems,
      summary: dossierSummary,
      strengths: dossierStrengths,
      weaknesses: dossierWeaknesses,
      stats: isTeam ? teamDossierStatsWithGoalDifference(dossierStats) : dossierStats,
      scoutRating: dossierScoutRating,
      appearance: {
        theme,
        palette: { ...palette },
        accent,
        backgroundStyle,
        layout,
        pizzaColor,
        averageColor,
        vennColors: { ...vennColors },
      },
      savedAt: activeSavedDossier?.savedAt || new Date().toISOString(),
    };
    const updated = [savedDossier, ...savedDossiers.filter((item) => item.id !== savedDossier.id && item.name.toLowerCase() !== name.toLowerCase())];
    try { localStorage.setItem(savedDossiersKey, JSON.stringify(updated)); }
    catch { setNotice("Could not save this dossier because browser storage is full. Remove old saved dossiers or use a smaller dataset."); return; }
    setSavedDossiers(updated);
    setSelectedSavedDossier(savedDossier.id);
    setNotice(`Saved “${name}”.`);
  };
  const openSavedDossier = (dossierId = selectedSavedDossier) => {
    const savedDossier = savedDossiers.find((item) => item.id === dossierId);
    if (!savedDossier) return;
    setDossierItems(savedDossier.items || []);
    setDossierPlayer(savedDossier.player || "");
    setDossierSourceRows(Array.isArray(savedDossier.rows) ? cloneDossierSnapshot(savedDossier.rows) : cloneDossierSnapshot(rows));
    setDossierSourceMetrics(Array.isArray(savedDossier.metrics) ? [...savedDossier.metrics] : [...metrics]);
    setDossierSummary(savedDossier.summary || "");
    setDossierStrengths(savedDossier.strengths || []);
    setDossierWeaknesses(savedDossier.weaknesses || []);
    setDossierStats(savedDossier.entityType === "team" ? teamDossierStats(savedDossier.stats || []) : savedDossier.stats || []);
    setDossierScoutRating(savedDossier.scoutRating || { now: { stars: 0, tier: "", note: "" }, potential: { stars: 0, tier: "", note: "" } });
    const appearance = savedDossier.appearance;
    if (appearance) {
      const restoredTheme = PALETTES[appearance.theme] ? appearance.theme : "Plain";
      setTheme(restoredTheme);
      setPaletteOverrides(appearance.palette || {});
      setAccent(appearance.accent || appearance.palette?.accent || PALETTES[restoredTheme].accent);
      setBackgroundStyle(appearance.backgroundStyle || "None");
      setLayout(PAGE_LAYOUTS[appearance.layout] ? appearance.layout : "Portrait");
      setPizzaColor(appearance.pizzaColor || "#d946ef");
      setAverageColor(appearance.averageColor || "#253b70");
      setVennColors(appearance.vennColors || { a: "#68aa5d", b: "#df82aa", c: "#6ab5a1", center: "#e93697" });
    }
    setSelectedSavedDossier(savedDossier.id);
    const savedRows = Array.isArray(savedDossier.rows) ? savedDossier.rows : rows;
    const savedTeamKey = findTeamColumn(savedRows, teamKey);
    if (savedDossier.entityType === "team" && savedRows.some((row) => String(row[savedTeamKey] || "") === (savedDossier.team || savedDossier.player))) {
      setHighlightedTeam(savedDossier.team || savedDossier.player);
      setHeading(savedDossier.team || savedDossier.player);
    } else if ((savedDossier.rows || rows).some((row) => dataPlayerName(row) === savedDossier.player)) {
      setSelectedDataPlayer(savedDossier.player);
      setHeading(savedDossier.player);
    }
    setShowDossier(true);
    setNotice(`Opened “${savedDossier.name}”.`);
  };
  const deleteSavedDossier = (event, dossierId) => {
    event.stopPropagation();
    const updated = savedDossiers.filter((item) => item.id !== dossierId);
    try { localStorage.setItem(savedDossiersKey, JSON.stringify(updated)); }
    catch { setNotice("Could not update saved dossiers because browser storage is full."); return; }
    setSavedDossiers(updated);
    if (selectedSavedDossier === dossierId) setSelectedSavedDossier("");
    setNotice("Saved dossier deleted.");
  };
  const renderTeamDossierChart = (item, index) => {
    const chartRows = Array.isArray(item.rows) ? item.rows : dossierDataRows;
    const chartMetrics = Array.isArray(item.metrics) ? item.metrics : dossierDataMetrics;
    const chartTeamKey = findTeamColumn(chartRows, teamKey);
    return <section className="vrd-dossier-chart vrd-team-dossier-chart" key={item.id} style={{ left: `${item.x || 0}%`, top: item.y || 0, width: `${item.width || 100}%`, height: item.height || 460 }} onPointerDown={(event) => { if (event.target.closest?.("button,input,select,textarea,.vrd-dossier-resize-handle,.vrd-dossier-drag-handle")) return; beginDossierEdit(event, item, "move"); }} onPointerMove={updateDossierEdit} onPointerUp={endDossierEdit} onPointerCancel={endDossierEdit}>
    <div className="vrd-dossier-chart-heading"><span className="vrd-dossier-drag-handle" role="button" tabIndex="0" title="Drag chart" aria-label={`Move chart ${index + 1}`} onPointerDown={(event) => beginDossierEdit(event, item, "move")} onKeyDown={(event) => { if (event.key === "ArrowRight") setDossierItems((current) => current.map((entry) => entry.id === item.id ? { ...entry, x: Math.min(100 - (entry.width || 100), (entry.x || 0) + 2) } : entry)); if (event.key === "ArrowLeft") setDossierItems((current) => current.map((entry) => entry.id === item.id ? { ...entry, x: Math.max(0, (entry.x || 0) - 2) } : entry)); }}>⠿</span><h2><input style={{ fontSize: `${Math.max(10, Math.min(17, 17 * 24 / Math.max(String(item.title || "").length, 24)))}px` }} aria-label={`Chart ${index + 1} title`} value={item.title} onChange={(event) => setDossierItems((current) => current.map((entry) => entry.id === item.id ? { ...entry, title: event.target.value } : entry))} /></h2><button type="button" className="vrd-dossier-width-toggle" aria-label={`${(item.width || 100) >= 80 ? "Make" : "Expand"} ${item.title} ${(item.width || 100) >= 80 ? "half width" : "full width"}`} onClick={() => toggleDossierChartWidth(item)}>{(item.width || 100) >= 80 ? "Half width" : "Full width"}</button><label className="vrd-dossier-size-control"><span>Content</span><select aria-label={`Chart ${index + 1} crop or fit`} value={item.fit || "fit"} onChange={(event) => setDossierItems((current) => current.map((entry) => entry.id === item.id ? { ...entry, fit: event.target.value } : entry))}><option value="fit">Fit</option><option value="crop">Crop</option></select></label><button type="button" aria-label={`Remove ${item.title} from dossier`} onClick={() => setDossierItems((current) => current.filter((entry) => entry.id !== item.id))}>Remove</button></div>
    <DossierChartViewport fit={item.fit || "fit"} onAspect={(aspect) => setDossierItems((current) => { const existing = current.find((entry) => entry.id === item.id); if (!existing || existing.aspect) return current; const canvasWidth = dossierCanvasRef.current?.clientWidth || 900; const widthPx = canvasWidth * (existing.width || 100) / 100; return current.map((entry) => entry.id === item.id ? { ...entry, aspect, height: Math.max(220, widthPx / aspect + 52) } : entry); })}><TeamGraphic type={item.visual} rows={chartRows} teamKey={chartTeamKey} metricX={item.metricX} metricY={item.metricY} metricZ={item.metricZ} threshold={item.threshold} highlighted={item.team || dossierPlayer} highlightedMiddleTeam={item.highlightedMiddleTeam || highlightedMiddleTeam} vennColors={item.vennColors || vennColors} highlightVennCenter={item.highlightVennCenter} pizzaMetrics={item.pizzaMetrics || []} pizzaColor={item.pizzaColor || pizzaColor} averageColor={item.averageColor || averageColor} showAverage={item.showAverage} pizzaCaption={item.pizzaCaption} palette={palette} labels={item.labels || labels} metrics={chartMetrics} /></DossierChartViewport>
    {["nw", "ne", "sw", "se"].map((corner) => <span key={corner} className={`vrd-dossier-resize-handle ${corner}`} role="button" tabIndex="0" aria-label={`Resize chart ${index + 1} from ${corner === "nw" ? "top left" : corner === "ne" ? "top right" : corner === "sw" ? "bottom left" : "bottom right"}`} onPointerDown={(event) => beginDossierEdit(event, item, "resize", corner)} onPointerMove={updateDossierEdit} onPointerUp={endDossierEdit} onPointerCancel={endDossierEdit} />)}</section>;
  };
  const renderPlayerChart = (config) => {
    if (config.entityType === "team" || isTeam) return <TeamGraphic type={config.visual} rows={dossierDataRows} teamKey={dossierTeamKey} metricX={config.metricX} metricY={config.metricY} metricZ={config.metricZ} threshold={config.threshold} highlighted={config.team || config.highlightedTeam || dossierPlayer} highlightedMiddleTeam={config.highlightedMiddleTeam || highlightedMiddleTeam} vennColors={config.vennColors || vennColors} highlightVennCenter={config.highlightVennCenter} pizzaMetrics={config.pizzaMetrics || []} pizzaColor={config.pizzaColor || pizzaColor} averageColor={config.averageColor || averageColor} showAverage={config.showAverage} pizzaCaption={config.pizzaCaption} palette={palette} labels={config.labels || labels} metrics={dossierDataMetrics} />;
    const props = { rows: dossierDataRows, metrics: dossierDataMetrics, selectedName: config.player, uploadedPlayerPhotos, palette };
    if (config.visual === "pizza") return <PlayerDataPizza {...props} selectedMetrics={config.pizzaMetrics} pizzaColor={config.pizzaColor} averageColor={config.averageColor} showAverage={config.showAverage} caption={config.pizzaCaption} />;
    if (config.visual === "radar") return <PlayerDataRadar {...props} selectedMetrics={config.pizzaMetrics} showAverage={config.showAverage} averageColor={config.averageColor === "#253b70" ? palette.muted : config.averageColor} />;
    if (config.visual === "metric-bars") return <PlayerDataBars {...props} selectedMetrics={config.pizzaMetrics} redThreshold={config.redThreshold} amberThreshold={config.amberThreshold} />;
    if (config.visual === "head-to-head") return <PlayerHeadToHead {...props} selectedMetrics={config.pizzaMetrics} selectedPlayers={config.headToHeadPlayers} />;
    if (config.visual === "scorecard") return <PlayerScorecard rows={dossierDataRows} metrics={dossierDataMetrics} selectedMetrics={config.pizzaMetrics} uploadedPlayerPhotos={uploadedPlayerPhotos} palette={palette} redThreshold={config.redThreshold} amberThreshold={config.amberThreshold} />;
    if (config.visual === "venn") return <PlayerDataVenn {...props} selectedMetrics={[config.metricX, config.metricY, config.metricZ]} threshold={config.threshold} colors={config.vennColors} highlightCenter={config.highlightVennCenter} outlineSelected={config.outlineSelectedPlayer} />;
    if (config.visual === "player-ranking") return <PlayerRankingBars {...props} metric={config.metricX} />;
    return <PlayerDataScatter {...props} metricX={config.metricX} metricY={config.metricY} showFindingBoxes={config.showFindingBoxes} chartTitle={config.title} footer={config.footer} />;
  };
  useEffect(() => { setPhotoUnavailable(false); setPhotoUploadMessage(""); }, [selectedDataPlayer]);
  useEffect(() => { setDossierPhotoUnavailable(false); }, [dossierName, dossierPhoto]);
  const uploadSelectedPlayerPhoto = async (event) => {
    const file = event.target.files?.[0];
    if (!file || !selectedDataPlayer) return;
    const path = `player-photos/${playerPhotoPath(selectedDataPlayer)}.png`;
    try {
      setPhotoUploadBusy(true);
      setPhotoUploadMessage("");
      const bitmap = await createImageBitmap(file);
      const canvas = document.createElement("canvas");
      canvas.width = bitmap.width;
      canvas.height = bitmap.height;
      canvas.getContext("2d").drawImage(bitmap, 0, 0);
      bitmap.close?.();
      const png = await new Promise((resolve, reject) => canvas.toBlob((blob) => blob ? resolve(blob) : reject(new Error("Could not prepare this image.")), "image/png"));
      const { error } = await supabase.storage.from("player-photos").upload(path, png, { upsert: true, contentType: "image/png" });
      if (error) throw error;
      const { data } = supabase.storage.from("player-photos").getPublicUrl(path);
      const url = `${data.publicUrl}?v=${Date.now()}`;
      setUploadedPlayerPhotos((current) => ({ ...current, [selectedDataPlayer]: url }));
      setPhotoUnavailable(false);
      setDossierPhotoUnavailable(false);
      setPhotoUploadMessage("Player photo saved.");
    } catch (error) {
      setPhotoUploadMessage(`Photo upload failed: ${error?.message || "Please try again."}`);
    } finally {
      setPhotoUploadBusy(false);
      event.target.value = "";
    }
  };
  const visualOptions = isTeam
    ? [["scatter", "Scatter plot"], ["team-ranks", "Team metric ranks"], ["ranking", "League ranking"], ["comparison", "Team comparison"], ["pizza", "Pizza chart"], ["venn", "Venn diagram"]]
    : isPlayerData ? [["pizza", "Pizza chart"], ["radar", "Radar chart"], ["metric-bars", "Metric bars"], ["head-to-head", "Head to head"], ["scorecard", "Player scorecard"], ["scatter", "Player scatter plot"], ["venn", "Player Venn diagram"], ["player-ranking", "Player ranking bars"]] : [["player-card", "Player report card"], ["grade-distribution", "Performance grades"], ["report-list", "Report overview"], ["player-comparison", "Compare players"]];
  const title = isTeam ? "Team Analysis Visual Designer" : isPlayerData ? "Scout Report Visual Designer" : "Scout Reports Visual Designer";
  const captureImage = async () => {
    if (!previewRef.current) return;
    const preview = previewRef.current;
    const originalStyle = preview.getAttribute("style");
    try {
      preview.classList.add("vrd-exporting");
      const scorecard = preview.querySelector(".vrd-scorecard");
      if (scorecard) {
        const padding = getComputedStyle(preview);
        const horizontalPadding = parseFloat(padding.paddingLeft || 0) + parseFloat(padding.paddingRight || 0);
        preview.style.width = `${Math.max(preview.clientWidth, scorecard.scrollWidth + horizontalPadding)}px`;
        preview.style.height = "auto";
        preview.style.minHeight = "0";
        preview.style.overflow = "visible";
      }
      const dataUrl = await toPng(preview, { pixelRatio: 2, backgroundColor: palette.page, width: preview.scrollWidth, height: preview.scrollHeight });
      const link = document.createElement("a");
      const exportName = isPlayerData ? selectedDataPlayer : !isTeam ? playerName(filteredReports.find((report) => String(report.id || report.assignment_id) === String(selectedReportId)) || filteredReports[0] || reports[0] || {}) : heading;
      link.download = `${exportName.trim().replace(/[^a-z0-9]+/gi, "-").replace(/^-|-$/g, "") || "scoutpro-visual"}.png`;
      link.href = dataUrl; link.click(); setNotice("PNG downloaded.");
    } catch (error) { setNotice(`Could not create the PNG: ${error.message || "try again"}`); }
    finally {
      preview.classList.remove("vrd-exporting");
      if (originalStyle === null) preview.removeAttribute("style");
      else preview.setAttribute("style", originalStyle);
    }
  };
  const printPreview = async () => {
    if (!previewRef.current) return;
    const preview = previewRef.current;
    const originalStyle = preview.getAttribute("style");
    const dossierStyleSnapshots = [];
    const dossierPrintableSnapshots = [];
    let dossierSlideClassAdded = false;
    let dossierChartExportHost = null;
    try {
      setNotice("Preparing PDF…");
      preview.classList.add("vrd-exporting");
      await Promise.all(Array.from(preview.querySelectorAll("img")).map((image) => image.decode?.().catch(() => {}) || Promise.resolve()));
      const scorecard = preview.querySelector(".vrd-scorecard");
      if (scorecard) {
        const computed = getComputedStyle(preview);
        const horizontalPadding = parseFloat(computed.paddingLeft || 0) + parseFloat(computed.paddingRight || 0);
        preview.style.width = `${Math.max(preview.clientWidth, scorecard.scrollWidth + horizontalPadding)}px`;
      }
      preview.style.height = "auto";
      preview.style.minHeight = "0";
      preview.style.overflow = "visible";
      await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      const landscape = layout === "Wide";
      // Dossiers use a portrait page whose height follows the chart layout.
      // Other reports keep their selected A4 orientation.
      let pdf = showDossier ? null : new jsPDF(landscape ? "landscape" : "portrait", "mm", "a4");
      let pageWidth = pdf ? pdf.internal.pageSize.getWidth() : 0;
      let pageHeight = pdf ? pdf.internal.pageSize.getHeight() : 0;
      const margin = showDossier ? 0 : 7;
      const printableWidth = pageWidth - margin * 2;
      const printableHeight = pageHeight - margin * 2;
      if (showDossier) {
        const dossierRoot = preview.querySelector(".vrd-player-dossier");
        const banner = preview.querySelector(".vrd-dossier-banner");
        const editorial = preview.querySelector(".vrd-dossier-editorial");
        const layoutActions = preview.querySelector(".vrd-dossier-layout-actions");
        const canvas = dossierCanvasRef.current;
        const cards = Array.from(preview.querySelectorAll(".vrd-dossier-chart"));
        const chartBodies = cards.map((card) => card.querySelector(".vrd-dossier-chart-body"));
        const chartContents = cards.map((card) => card.querySelector(".vrd-dossier-content-frame"));
        // Save the actual editor layout before applying any export-only sizing.
        // The PDF uses one uniform scale so the chart order, positions, and
        // proportions stay the same as the dossier the user arranged.
        const sourceCanvasRect = canvas?.getBoundingClientRect();
        const sourceCardRects = cards.map((card) => card.getBoundingClientRect());
        [dossierRoot, banner, editorial, layoutActions, canvas, ...cards, ...chartBodies, ...chartContents].filter(Boolean).forEach((element) => dossierStyleSnapshots.push([element, element.getAttribute("style")]));
        preview.classList.add("vrd-dossier-slide-export");
        dossierSlideClassAdded = true;

        // Capture each chart at its natural 900px design width. The editor's
        // fit/crop transform is only for the live viewport; including it here
        // would scale the chart once for the app frame and a second time for
        // the PDF frame.
        dossierChartExportHost = document.createElement("div");
        dossierChartExportHost.className = "vrd-page-preview vrd-layout-wide vrd-dossier-preview vrd-export-chart-source";
        Object.assign(dossierChartExportHost.style, { position: "fixed", left: "0", top: "0", width: "900px", height: "auto", minHeight: "0", maxWidth: "none", padding: "0", overflow: "visible", zIndex: "-1", pointerEvents: "none" });
        ["--vrd-page", "--vrd-ink", "--vrd-muted", "--vrd-accent", "--vrd-banner-ink", "--vrd-soft", "--vrd-line"].forEach((name) => dossierChartExportHost.style.setProperty(name, getComputedStyle(preview).getPropertyValue(name)));
        document.body.appendChild(dossierChartExportHost);
        const chartImages = await Promise.all(chartContents.map(async (sourceContent) => {
          if (!sourceContent) return null;
          const clone = sourceContent.cloneNode(true);
          // Keep the dossier chart ancestors around the clone. Descendant
          // rules (including scatter title hiding and chart width limits)
          // depend on these classes and were missing from the previous PNG.
          const exportCard = document.createElement("section");
          exportCard.className = "vrd-dossier-chart";
          Object.assign(exportCard.style, { position: "relative", display: "block", left: "0", top: "0", width: "900px", height: "auto", minWidth: "0", minHeight: "0", maxWidth: "none", padding: "0", border: "0", overflow: "visible", background: "transparent" });
          const exportBody = document.createElement("div");
          exportBody.className = "vrd-dossier-chart-body";
          Object.assign(exportBody.style, { position: "relative", display: "block", inset: "auto", width: "900px", height: "auto", minHeight: "0", maxHeight: "none", overflow: "visible" });
          Object.assign(clone.style, { position: "relative", inset: "auto", display: "block", left: "0", top: "0", width: "900px", height: "auto", minHeight: "0", maxHeight: "none", overflow: "visible", visibility: "visible", transform: "none", zoom: "1", transformOrigin: "top left", margin: "0" });
          exportBody.appendChild(clone);
          exportCard.appendChild(exportBody);
          dossierChartExportHost.appendChild(exportCard);
          await new Promise((resolve) => requestAnimationFrame(resolve));
          const width = Math.max(1, clone.scrollWidth || clone.getBoundingClientRect().width || 900);
          const height = Math.max(1, clone.scrollHeight || clone.getBoundingClientRect().height || 600);
          clone.style.height = `${height}px`;
          const dataUrl = await toPng(clone, { pixelRatio: 2, width, height, cacheBust: true, backgroundColor: palette.page, style: { position: "relative", left: "0px", top: "0px", width: `${width}px`, height: `${height}px`, overflow: "visible", transform: "none", zoom: "1" } });
          exportCard.remove();
          return { dataUrl, width, height };
        }));
        dossierChartExportHost.remove();
        dossierChartExportHost = null;

        let slideWidth = 1000;
        let slideHeight = 0;
        const restoreDossierNodes = () => {
          dossierStyleSnapshots.forEach(([element, style]) => {
            if (style === null) element.removeAttribute("style");
            else element.setAttribute("style", style);
          });
          if (originalStyle === null) preview.removeAttribute("style");
          else preview.setAttribute("style", originalStyle);
        };
        const prepareSlide = () => {
          restoreDossierNodes();
          slideWidth = 1000;
          const pagePad = 32;
          const pageTop = 26;
          const dossierWidth = slideWidth - pagePad * 2;
          const bannerHeight = 360;
          const bulletRows = Math.max(dossierStrengths.length, dossierWeaknesses.length);
          const summaryLines = String(dossierSummary || "").split("\n").length;
          const editorialHeight = Math.max(210, 210 + Math.max(0, bulletRows - 3) * 18 + Math.max(0, summaryLines - 2) * 12);
          const sectionGap = 12;
          const chartTop = pageTop + bannerHeight + editorialHeight + sectionGap * 2;
          const canvasWidth = dossierWidth - 32;
          const sourceWidth = Math.max(1, sourceCanvasRect?.width || canvas?.clientWidth || canvasWidth);
          const sourceHeight = Math.max(1, sourceCanvasRect?.height || canvas?.clientHeight || 720);
          // Scale to the full page width and let the page grow vertically. A
          // short landscape sheet was shrinking multi-row charts until they
          // were unreadable.
          const chartScale = canvasWidth / sourceWidth;
          const scaledCanvasWidth = sourceWidth * chartScale;
          const scaledCanvasHeight = sourceHeight * chartScale;
          const chartOffsetX = (canvasWidth - scaledCanvasWidth) / 2;
          const chartOffsetY = 0;
          slideHeight = chartTop + scaledCanvasHeight + pagePad;
          preview.style.width = `${slideWidth}px`;
          preview.style.maxWidth = "none";
          preview.style.height = `${slideHeight}px`;
          preview.style.minHeight = `${slideHeight}px`;
          preview.style.padding = `${pageTop}px 0 0`;
          preview.style.overflow = "hidden";
          preview.style.boxShadow = "none";
          preview.style.boxSizing = "border-box";
          preview.style.setProperty("--vrd-dossier-export-scale", String(chartScale));
          if (dossierRoot) {
            dossierRoot.style.display = "grid";
            dossierRoot.style.boxSizing = "border-box";
            dossierRoot.style.width = `${dossierWidth}px`;
            dossierRoot.style.maxWidth = `${dossierWidth}px`;
            dossierRoot.style.margin = "0 auto";
            dossierRoot.style.height = `${slideHeight - pageTop - pagePad}px`;
            dossierRoot.style.gridTemplateColumns = "minmax(0, 1fr)";
            dossierRoot.style.gridTemplateRows = `${bannerHeight}px ${editorialHeight}px ${scaledCanvasHeight}px`;
            dossierRoot.style.gap = `${sectionGap}px`;
            dossierRoot.style.overflow = "hidden";
          }
          if (banner) {
            banner.style.margin = "0";
            banner.style.height = `${bannerHeight}px`;
            banner.style.minHeight = "0";
            banner.style.overflow = "hidden";
          }
          if (editorial) {
            editorial.style.height = `${editorialHeight}px`;
            editorial.style.minHeight = "0";
            editorial.style.overflow = "hidden";
          }
          if (layoutActions) layoutActions.style.display = "none";
          if (canvas) {
            canvas.style.display = "block";
            canvas.style.position = "relative";
            canvas.style.width = `${canvasWidth}px`;
            canvas.style.height = `${scaledCanvasHeight}px`;
            canvas.style.minHeight = `${scaledCanvasHeight}px`;
            canvas.style.margin = "0 auto";
            canvas.style.overflow = "hidden";
          }
          cards.forEach((card, index) => {
            const sourceRect = sourceCardRects[index];
            const left = chartOffsetX + ((sourceRect?.left || 0) - (sourceCanvasRect?.left || 0)) * chartScale;
            const top = chartOffsetY + ((sourceRect?.top || 0) - (sourceCanvasRect?.top || 0)) * chartScale;
            const width = (sourceRect?.width || canvasWidth) * chartScale;
            const height = (sourceRect?.height || sourceHeight) * chartScale;
            card.style.display = "grid";
            card.style.position = "absolute";
            card.style.left = `${left}px`;
            card.style.top = `${top}px`;
            card.style.width = `${width}px`;
            card.style.height = `${height}px`;
            card.style.minWidth = "0";
            card.style.minHeight = "0";
            card.style.padding = "10px";
            card.style.overflow = "hidden";
            // Draw the dossier card frames as PDF vectors after the page image
            // and chart overlays. html-to-image intermittently drops the right
            // border when cards are positioned at fractional scaled pixels.
            card.style.borderColor = "transparent";
            card.style.gridTemplateRows = "44px minmax(0, 1fr)";
            const body = card.querySelector(".vrd-dossier-chart-body");
            const content = card.querySelector(".vrd-dossier-content-frame");
            if (body && content) {
              body.style.position = "absolute";
              body.style.top = `${54 * chartScale}px`;
              body.style.right = `${10 * chartScale}px`;
              body.style.bottom = `${10 * chartScale}px`;
              body.style.left = `${10 * chartScale}px`;
              body.style.width = "auto";
              body.style.height = "auto";
              body.style.maxHeight = "none";
              content.style.width = "900px";
              content.style.transformOrigin = "top left";
            }
          });
        };
        prepareSlide();
        pdf = new jsPDF("p", "mm", [210, 210 * slideHeight / slideWidth]);
        pageWidth = pdf.internal.pageSize.getWidth();
        pageHeight = pdf.internal.pageSize.getHeight();
        await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(resolve))));
        // Recalculate each inner chart's fit after the export grid has settled.
        // A uniform scale keeps circles, axes, labels, and pitch proportions intact.
        cards.forEach((card) => {
          const body = card.querySelector(".vrd-dossier-chart-body");
          const content = card.querySelector(".vrd-dossier-content-frame");
          if (!body || !content) return;
          const contentWidth = Math.max(1, content.scrollWidth || 900);
          const contentHeight = Math.max(1, content.scrollHeight || 400);
          const scale = Math.min(body.clientWidth / contentWidth, body.clientHeight / contentHeight);
          content.style.transform = `scale(${scale})`;
          content.style.left = `${Math.max(0, (body.clientWidth - contentWidth * scale) / 2)}px`;
          content.style.top = `${Math.max(0, (body.clientHeight - contentHeight * scale) / 2)}px`;
        });
        await new Promise((resolve) => requestAnimationFrame(resolve));
        const previewRect = preview.getBoundingClientRect();
        const frameRects = cards.map((card) => {
          const rect = card.getBoundingClientRect();
          return { x: rect.left - previewRect.left, y: rect.top - previewRect.top, width: rect.width, height: rect.height };
        });
        const chartRects = chartBodies.map((body) => {
          if (!body) return null;
          const rect = body.getBoundingClientRect();
          return { x: rect.left - previewRect.left, y: rect.top - previewRect.top, width: rect.width, height: rect.height };
        });
        chartBodies.forEach((body) => { if (body) body.style.visibility = "hidden"; });
        const hideForPrint = (element) => {
          if (!element) return;
          dossierPrintableSnapshots.push({ element, style: element.getAttribute("style"), hidden: true });
          element.style.display = "none";
        };
        [layoutActions, ...Array.from(preview.querySelectorAll(".vrd-dossier-resize-handle,.vrd-dossier-drag-handle,.vrd-dossier-width-toggle,.vrd-dossier-size-control,.vrd-dossier-note-heading button,.vrd-dossier-note-card li>button,.vrd-dossier-chart-heading>button,.vrd-dossier-note-empty"))].forEach(hideForPrint);
        Array.from(preview.querySelectorAll(".vrd-dossier-stars button")).forEach((button) => {
          const span = document.createElement("span");
          span.textContent = button.textContent;
          span.style.cssText = `color:${getComputedStyle(button).color};font:${getComputedStyle(button).font};`;
          button.replaceWith(span);
          dossierPrintableSnapshots.push({ original: button, replacement: span });
        });
        Array.from(preview.querySelectorAll(".vrd-dossier-banner input,.vrd-dossier-stats input,.vrd-dossier-note-card input,.vrd-dossier-summary textarea,.vrd-dossier-chart-heading input")).forEach((field) => {
          const value = String(field.value || "");
          const emptyBullet = field.matches(".vrd-dossier-note-card li>input") && !value.trim();
          if (emptyBullet) {
            const row = field.closest("li");
            if (row) hideForPrint(row);
            return;
          }
          const text = document.createElement("div");
          const computed = getComputedStyle(field);
          ["color", "font", "fontSize", "fontWeight", "lineHeight", "textAlign", "padding", "border", "borderRadius", "backgroundColor", "boxSizing", "minHeight", "whiteSpace"].forEach((key) => { text.style[key] = computed[key]; });
          text.style.width = "100%";
          text.style.height = "auto";
          text.style.minWidth = "0";
          text.style.overflowWrap = "anywhere";
          text.style.whiteSpace = field.tagName === "TEXTAREA" ? "pre-wrap" : "normal";
          text.style.resize = "none";
          if (field.matches(".vrd-dossier-chart-heading input")) {
            text.className = "vrd-dossier-chart-title-export";
            text.style.display = "block";
            text.style.boxSizing = "border-box";
            text.style.maxWidth = "100%";
            text.style.whiteSpace = "nowrap";
            text.style.overflow = "hidden";
            text.style.textOverflow = "ellipsis";
            text.style.overflowWrap = "normal";
          }
          text.textContent = value || field.getAttribute("placeholder") || "";
          field.replaceWith(text);
          dossierPrintableSnapshots.push({ original: field, replacement: text });
        });
        const png = await toPng(preview, { pixelRatio: 2, backgroundColor: palette.page, width: slideWidth, height: slideHeight, cacheBust: true });
        pdf.addImage(png, "PNG", 0, 0, pageWidth, pageHeight, undefined, "FAST");
        chartImages.forEach((chart, index) => {
          const rect = chartRects[index];
          if (!chart || !rect?.width || !rect?.height) return;
          const containScale = Math.min(rect.width / chart.width, rect.height / chart.height);
          const drawWidth = chart.width * containScale;
          const drawHeight = chart.height * containScale;
          const x = rect.x + (rect.width - drawWidth) / 2;
          const y = rect.y + (rect.height - drawHeight) / 2;
          pdf.addImage(chart.dataUrl, "PNG", x * pageWidth / slideWidth, y * pageHeight / slideHeight, drawWidth * pageWidth / slideWidth, drawHeight * pageHeight / slideHeight, undefined, "FAST");
        });
        const frameColor = String(palette.line || "#d7deea").replace("#", "");
        if (/^[0-9a-f]{6}$/i.test(frameColor)) {
          const rgb = [0, 2, 4].map((offset) => parseInt(frameColor.slice(offset, offset + 2), 16));
          const pxToPdf = pageWidth / slideWidth;
          pdf.setDrawColor(...rgb);
          pdf.setLineWidth(Math.max(0.1, pxToPdf));
          frameRects.forEach((rect) => {
            if (!rect?.width || !rect?.height) return;
            const x = rect.x * pxToPdf;
            const y = rect.y * pageHeight / slideHeight;
            const width = rect.width * pxToPdf;
            const height = rect.height * pageHeight / slideHeight;
            const radius = Math.min(6 * pxToPdf, width / 2, height / 2);
            pdf.roundedRect(x, y, width, height, radius, radius, "S");
          });
        }
        const dossierExportName = dossierName || selectedDataPlayer || "player-dossier";
        pdf.save(`${dossierExportName.trim().replace(/[^a-z0-9]+/gi, "-").replace(/^-|-$/g, "") || "player-dossier"}.pdf`);
        setNotice("Dossier PDF downloaded on one portrait page with space around the charts.");
        return;
      }
      const width = Math.max(preview.scrollWidth, preview.clientWidth);
      const height = Math.max(preview.scrollHeight, preview.clientHeight);
      const png = await toPng(preview, { pixelRatio: 2, backgroundColor: palette.page, width, height, cacheBust: true });
      const image = new Image();
      image.src = png;
      await image.decode();
      const sourceSliceHeight = Math.max(1, Math.floor(printableHeight * image.width / printableWidth));
      let sourceY = 0;
      let pageIndex = 0;
      while (sourceY < image.height) {
        const sliceHeight = Math.min(sourceSliceHeight, image.height - sourceY);
        const slice = document.createElement("canvas");
        slice.width = image.width;
        slice.height = sliceHeight;
        slice.getContext("2d").drawImage(image, 0, sourceY, image.width, sliceHeight, 0, 0, image.width, sliceHeight);
        const renderedHeight = sliceHeight * printableWidth / image.width;
        if (pageIndex > 0) pdf.addPage(landscape ? "a4" : "a4", landscape ? "landscape" : "portrait");
        const top = margin + Math.max(0, (printableHeight - renderedHeight) / 2);
        pdf.addImage(slice.toDataURL("image/png"), "PNG", margin, top, printableWidth, renderedHeight, undefined, "FAST");
        sourceY += sliceHeight;
        pageIndex += 1;
      }
      const exportName = showDossier ? dossierName : isPlayerData ? selectedDataPlayer : !isTeam ? playerName(filteredReports.find((report) => String(report.id || report.assignment_id) === String(selectedReportId)) || filteredReports[0] || reports[0] || {}) : heading;
      pdf.save(`${exportName.trim().replace(/[^a-z0-9]+/gi, "-").replace(/^-|-$/g, "") || "scoutpro-report"}.pdf`);
      setNotice("PDF downloaded.");
    } catch (error) {
      setNotice(`Could not create the PDF: ${error?.message || "Please try again."}`);
    } finally {
      dossierPrintableSnapshots.reverse().forEach((snapshot) => {
        if (snapshot.original && snapshot.replacement?.parentNode) snapshot.replacement.replaceWith(snapshot.original);
        else if (snapshot.hidden && snapshot.element) {
          if (snapshot.style === null) snapshot.element.removeAttribute("style");
          else snapshot.element.setAttribute("style", snapshot.style);
        }
      });
      preview.classList.remove("vrd-exporting");
      dossierChartExportHost?.remove();
      dossierChartExportHost = null;
      if (dossierSlideClassAdded) preview.classList.remove("vrd-dossier-slide-export");
      dossierStyleSnapshots.forEach(([element, style]) => {
        if (style === null) element.removeAttribute("style");
        else element.setAttribute("style", style);
      });
      if (originalStyle === null) preview.removeAttribute("style");
      else preview.setAttribute("style", originalStyle);
      if (dossierCanvasRef.current) dossierCanvasRef.current.style.height = "";
    }
  };
  return <div className="vrd-overlay" role="dialog" aria-modal="true" aria-label={title}>
    <header className="vrd-topbar"><button type="button" className="vrd-back" onClick={onClose}>← Back</button><div><strong>{title}</strong><small>{isTeam ? `${rows.length} teams · ${metrics.length} measures` : isPlayerData ? `${rows.length} players · uploaded player metrics` : `${reports.length} published reports`}</small></div><div className="vrd-top-actions">{(isPlayerData || isTeam) && <button type="button" onClick={() => setShowDossier((value) => !value)}>{showDossier ? "Back to chart builder" : `${isTeam ? "Team" : "Player"} dossier (${dossierItems.length})`}</button>}<button type="button" onClick={printPreview}>Print / Save PDF</button><button type="button" className="vrd-export" onClick={captureImage}>Download PNG</button></div></header>
    <div className="vrd-workspace">
      <nav className="vrd-rail" aria-label="Designer panels">{["Data", "Style"].map((panel) => <button type="button" key={panel} className={activePanel === panel ? "active" : ""} onClick={() => setActivePanel(panel)}><span>{panel === "Data" ? "▦" : "◉"}</span>{panel}</button>)}</nav>
      <aside className="vrd-sidebar">
        <h2>{activePanel}</h2>
        {activePanel === "Data" ? <>
          <div className="vrd-visual-gallery"><strong>Choose a visual</strong><div>{visualOptions.map(([value, label]) => <button type="button" key={value} className={visual === value ? "active" : ""} aria-pressed={visual === value} onClick={() => setVisual(value)}><i>{visualSymbols[value] || "▧"}</i><b>{label}</b><small>{visualDescriptions[value] || "Explore this data visually."}</small></button>)}</div></div>
          {(isPlayerData || isTeam) && <div className="vrd-dossier-actions"><strong>Build a {isTeam ? "team" : "player"} dossier</strong><p>Add this configured chart, then choose another chart type and add it too.</p><button type="button" onClick={addCurrentChartToDossier}>Add current chart to dossier</button><button type="button" className="secondary" onClick={startNewDossier}>New dossier for {isTeam ? highlightedTeam || "team" : selectedDataPlayer || "player"}</button></div>}
          {isTeam ? <>
            <label><span>Find a team</span><input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search teams" /></label>
            <label><span>{visual === "pizza" ? "Team for pizza chart" : "Highlight team"}</span><select value={highlightedTeam} onChange={(event) => setHighlightedTeam(event.target.value)}><option value="">{visual === "pizza" ? "Select team" : "None"}</option>{filteredRows.map((row, index) => <option key={`${row[teamKey]}-${index}`} value={row[teamKey]}>{row[teamKey]}</option>)}</select></label>
            {visual !== "ranking" && visual !== "team-ranks" && <label><span>Horizontal measure</span><select value={metricX} onChange={(event) => setMetricX(event.target.value)}>{metrics.map((metric) => <option key={metric}>{metric}</option>)}</select></label>}
            {visual !== "team-ranks" && <label><span>{visual === "ranking" ? "Measure to rank" : "Vertical measure"}</span><select value={metricY} onChange={(event) => setMetricY(event.target.value)}>{metrics.map((metric) => <option key={metric}>{metric}</option>)}</select></label>}
            {visual === "pizza" && <>{renderMetricPicker("Metrics for pizza slices")}<label className="vrd-sidebar-check"><input type="checkbox" checked={showAverage} onChange={(event) => setShowAverage(event.target.checked)} /><span>Compare league average</span></label></>}
            {visual === "venn" && <>
              <label><span>Third measure</span><select value={metricZ} onChange={(event) => setMetricZ(event.target.value)}>{metrics.map((metric) => <option key={metric}>{metric}</option>)}</select></label>
              <label><span>Qualification threshold</span><select value={threshold} onChange={(event) => setThreshold(event.target.value)}><option>Top 50%</option><option>Top 25%</option></select></label>
              <label><span>Highlight team in the middle</span><select value={middleTeams.includes(highlightedMiddleTeam) ? highlightedMiddleTeam : ""} onChange={(event) => setHighlightedMiddleTeam(event.target.value)}><option value="">No highlight</option>{middleTeams.map((team) => <option value={team} key={team}>{team}</option>)}</select></label>
              {!middleTeams.length && <p className="vrd-help">No teams meet all three criteria with these measures and threshold.</p>}
            </>}
            <label><span>Team labels</span><select value={labels} onChange={(event) => setLabels(event.target.value)}><option>Standouts</option><option>All</option><option>Selected only</option></select></label>
          </> : isPlayerData ? <>
            {initiallyBlank && <div className="vrd-player-data-upload"><strong>Upload data for {defaultPlayer || "this player"}</strong><p>Start with a blank chart, then upload the CSV or Excel file you want to use.</p><label><span>Choose data file</span><input type="file" accept=".csv,.xlsx,.xls" onChange={uploadPlayerDataset} /></label>{uploadedDataFileName && <small>Loaded: {uploadedDataFileName} · {rows.length} rows · {metrics.length} numeric metrics</small>}{dataUploadError && <small className="vrd-upload-error">{dataUploadError}</small>}</div>}
            <label><span>Player</span><div className={`vrd-player-combobox${playerDropdownOpen ? " is-open" : ""}`}>
              <button type="button" className="vrd-player-combobox-trigger" aria-haspopup="listbox" aria-expanded={playerDropdownOpen} onClick={() => { setPlayerDropdownOpen((open) => !open); setPlayerSearch(""); }}><span>{selectedDataPlayer || "Select player"}</span><i aria-hidden="true">⌄</i></button>
              {playerDropdownOpen && <div className="vrd-player-combobox-menu"><input autoFocus aria-label="Search players" value={playerSearch} onChange={(event) => setPlayerSearch(event.target.value)} onKeyDown={(event) => { if (event.key === "Escape") { setPlayerDropdownOpen(false); setPlayerSearch(""); } }} placeholder="Type a player name" />
                <div className="vrd-player-combobox-options" role="listbox" aria-label="Players">{matchingPlayerRows.length ? matchingPlayerRows.map((row, index) => { const name = dataPlayerName(row); return <button type="button" role="option" aria-selected={name === selectedDataPlayer} key={`${name}-${index}`} onClick={() => { handleDataPlayerChange(name); setPlayerDropdownOpen(false); setPlayerSearch(""); }}>{name}</button>; }) : <p>No players found.</p>}</div>
              </div>}
            </div></label>
            {visual === "scatter" ? <>
              <label><span>Horizontal measure</span><select value={metricX} onChange={(event) => { const nextMetric = event.target.value; setMetricX(nextMetric); setScatterTitle(`${metricY} vs ${nextMetric}`); }}>{metrics.map((metric) => <option key={metric}>{metric}</option>)}</select></label>
              <label><span>Vertical measure</span><select value={metricY} onChange={(event) => { const nextMetric = event.target.value; setMetricY(nextMetric); setScatterTitle(`${nextMetric} vs ${metricX}`); }}>{metrics.map((metric) => <option key={metric}>{metric}</option>)}</select></label>
              <label><span>Chart title</span><input value={scatterTitle} onChange={(event) => setScatterTitle(event.target.value)} placeholder="Player Scatter" /></label>
              <label className="vrd-sidebar-check"><input type="checkbox" checked={showFindingBoxes} onChange={(event) => setShowFindingBoxes(event.target.checked)} /><span>Show average finding boxes</span></label>
              <p className="vrd-help">Every plotted player is named beside their badge.</p>
            </> : visual === "player-ranking" ? <label><span>Measure to rank</span><select value={metricX} onChange={(event) => setMetricX(event.target.value)}>{pizzaMetricOptions.map((metric) => <option key={metric}>{metric}</option>)}</select></label> : visual === "head-to-head" ? <><div className="vrd-head-to-head-picker"><strong>Players to compare</strong>{[0, 1, 2].map((index) => <label key={index}><span>Player {index + 1}{index > 1 ? " (optional)" : ""}</span><select value={headToHeadPlayers[index] || ""} onChange={(event) => setHeadToHeadPlayers((current) => { const next = [...current]; next[index] = event.target.value; return next; })}><option value="">Select player</option>{rows.map((row, optionIndex) => <option key={`${dataPlayerName(row)}-${optionIndex}`} value={dataPlayerName(row)}>{dataPlayerName(row)}</option>)}</select></label>)}</div>{renderMetricPicker("Measures to compare")}</> : visual === "venn" ? <><label><span>First measure</span><select value={metricX} onChange={(event) => setMetricX(event.target.value)}>{pizzaMetricOptions.map((metric) => <option key={metric}>{metric}</option>)}</select></label><label><span>Second measure</span><select value={metricY} onChange={(event) => setMetricY(event.target.value)}>{pizzaMetricOptions.map((metric) => <option key={metric}>{metric}</option>)}</select></label><label><span>Third measure</span><select value={metricZ} onChange={(event) => setMetricZ(event.target.value)}>{pizzaMetricOptions.map((metric) => <option key={metric}>{metric}</option>)}</select></label><label><span>Qualification threshold</span><select value={threshold} onChange={(event) => setThreshold(event.target.value)}><option>Top 50%</option><option>Top 25%</option></select></label></> : <>{renderMetricPicker(visual === "pizza" ? "Metrics for pizza slices" : "Metrics to include")}{(visual === "pizza" || visual === "radar") && <label className="vrd-sidebar-check"><input type="checkbox" checked={showAverage} onChange={(event) => setShowAverage(event.target.checked)} /><span>Compare league average</span></label>}</>}
            <p className="vrd-help">Charts compare the selected player with the other players in the uploaded dataset that generated the automatic scouting report.</p>
          </> : <>
            <label><span>Find a player/report</span><input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search players" /></label>
            <label><span>Player</span><select value={selectedReportId} onChange={(event) => setSelectedReportId(event.target.value)}>{filteredReports.map((report, index) => <option key={report.id || report.assignment_id || index} value={String(report.id || report.assignment_id)}>{playerName(report)} · {playerClub(report)}</option>)}</select></label>
            {visual === "player-comparison" && <label><span>Compare with</span><select value={secondReportId} onChange={(event) => setSecondReportId(event.target.value)}>{filteredReports.map((report, index) => <option key={report.id || report.assignment_id || index} value={String(report.id || report.assignment_id)}>{playerName(report)}</option>)}</select></label>}
            <p className="vrd-help">The preview uses published scouting reports currently available to this account.</p>
          </>}
        </> : <>
          <label><span>{isPlayerData && visual === "scatter" ? "Chart title" : "Heading"}</span><input value={isPlayerData && visual === "scatter" ? scatterTitle : heading} onChange={isPlayerData && visual === "scatter" ? (event) => setScatterTitle(event.target.value) : (event) => setHeading(event.target.value)} placeholder={isPlayerData && visual === "scatter" ? "Player Scatter" : "Add a chart title"} /></label>
          <label><span>Subtitle</span><textarea rows="3" value={subheading} onChange={(event) => setSubheading(event.target.value)} placeholder="Add context for the visual" /></label>
          <label><span>Foot line</span><textarea rows="2" value={footer} onChange={(event) => setFooter(event.target.value)} /></label>
          {visual === "pizza" && <label><span>Chart caption</span><textarea rows="2" value={pizzaCaption} onChange={(event) => setPizzaCaption(event.target.value)} placeholder="Data: competition, season, filters" /></label>}
          <div className="vrd-theme-picker"><span>Theme</span><div>{Object.keys(PALETTES).map((name) => <button type="button" key={name} className={theme === name ? "active" : ""} onClick={() => { setTheme(name); setPaletteOverrides({}); setAccent(PALETTES[name].accent); }}><i style={{ background: PALETTES[name].accent }} />{name}</button>)}</div></div>
          <div className="vrd-layout-picker"><span>Page layout</span><div>{Object.keys(PAGE_LAYOUTS).map((name) => <button type="button" key={name} className={layout === name ? "active" : ""} onClick={() => setLayout(name)}>{name}</button>)}</div></div>
          <div className="vrd-layout-picker"><span>Page background</span><div>{["None", "Dot grid", "Wash", "Spine", "Frame", "Block"].map((name) => <button type="button" key={name} className={backgroundStyle === name ? "active" : ""} onClick={() => setBackgroundStyle(name)}>{name}</button>)}</div></div>
          <label className="vrd-color-control"><span>Accent colour</span><input type="color" value={accent} onChange={(event) => setAccent(event.target.value)} /></label>
          {(visual === "metric-bars" || visual === "scorecard") && <div className="vrd-traffic-controls"><strong>Traffic light colour transitions</strong><label><span>Red begins shifting at <b>{redThreshold}%</b></span><input type="range" min="0" max={amberThreshold - 1} value={redThreshold} onChange={(event) => setRedThreshold(Math.min(Number(event.target.value), amberThreshold - 1))} /></label><label><span>Amber point <b>{amberThreshold}%</b></span><input type="range" min={redThreshold + 1} max="99" value={amberThreshold} onChange={(event) => setAmberThreshold(Math.max(Number(event.target.value), redThreshold + 1))} /></label><div className="vrd-traffic-gradient" style={{ background: `linear-gradient(to right, #ef5350 0%, #ef5350 ${redThreshold}%, #f5b942 ${amberThreshold}%, #24d17e 100%)` }} /><small>Red → amber → green · 100% is always green</small></div>}
          {visual === "pizza" && <><label className="vrd-color-control"><span>Team/player slice colour</span><input type="color" value={pizzaColor} onChange={(event) => setPizzaColor(event.target.value)} /></label><label className="vrd-color-control"><span>League average slice colour</span><input type="color" value={averageColor} onChange={(event) => setAverageColor(event.target.value)} /></label></>}
          {visual === "venn" && <><label className="vrd-sidebar-check"><input type="checkbox" checked={highlightVennCenter} onChange={(event) => setHighlightVennCenter(event.target.checked)} /><span>Highlight the shared middle</span></label><div className="vrd-venn-colors"><strong>Venn circle colours</strong>{[["a", metricX], ["b", metricY], ["c", metricZ]].map(([key, metric], index) => <label className="vrd-color-control" key={key}><span>{metric || `Circle ${index + 1}`}</span><input type="color" value={vennColors[key]} onChange={(event) => setVennColors((current) => ({ ...current, [key]: event.target.value }))} /></label>)}{highlightVennCenter && <label className="vrd-color-control"><span>Shared middle colour</span><input type="color" value={vennColors.center || "#e93697"} onChange={(event) => setVennColors((current) => ({ ...current, center: event.target.value }))} /></label>}</div></>}
          {visual === "venn" && isPlayerData && <label className="vrd-sidebar-check"><input type="checkbox" checked={outlineSelectedPlayer} onChange={(event) => setOutlineSelectedPlayer(event.target.checked)} /><span>Outline selected player badge and name</span></label>}
        </>}
        {notice && <p className="vrd-notice" role="status">{notice}</p>}
      </aside>
      <section className="vrd-stage">
        <div className="vrd-stage-heading"><span>LIVE PREVIEW</span><small>{isTeam ? `${filteredRows.length} teams in view` : isPlayerData ? `${rows.length} uploaded players` : `${filteredReports.length} reports in view`}</small></div>
        <article className={`vrd-page-preview vrd-layout-${PAGE_LAYOUTS[layout]} vrd-background-${backgroundStyle.toLowerCase().replace(/\s+/g, "-")}${visual === "scatter" && isPlayerData && !showDossier ? " vrd-scatter-page" : ""}${isPlayerData && !showDossier ? " vrd-has-player-photo" : ""}${showDossier && (isPlayerData || isTeam) ? " vrd-dossier-preview" : ""}`} ref={previewRef} style={{ "--vrd-page": palette.page, "--vrd-ink": palette.ink, "--vrd-muted": palette.muted, "--vrd-accent": palette.accent, "--vrd-banner-ink": readableTextFor(palette.accent), "--vrd-soft": palette.soft, "--vrd-line": palette.line }}>
          {isPlayerData && !showDossier && <div className="vrd-player-photo-slot" aria-label={`${selectedDataPlayer} photo`}>
            {!photoUnavailable && selectedPlayerPhoto && <img src={selectedPlayerPhoto} alt={`${selectedDataPlayer}`} crossOrigin="anonymous" onError={() => setPhotoUnavailable(true)} />}
            {photoUnavailable && <span className="vrd-player-photo-placeholder" aria-hidden="true">{selectedDataPlayer.slice(0, 1).toUpperCase()}</span>}
            <label className="vrd-player-photo-upload" title={photoUnavailable ? "Add player photo" : "Replace player photo"} aria-label={photoUnavailable ? "Add player photo" : "Replace player photo"}>
              <input ref={photoInputRef} type="file" accept="image/*" onChange={uploadSelectedPlayerPhoto} disabled={photoUploadBusy} />{photoUploadBusy ? "…" : photoUnavailable ? "+" : "↻"}
            </label>
            {photoUploadMessage && <span className="vrd-player-photo-status">{photoUploadMessage}</span>}
          </div>}
          {showDossier && isTeam ? <div className="vrd-player-dossier vrd-team-dossier">
            <header className="vrd-dossier-banner vrd-team-dossier-banner"><div className="vrd-dossier-banner-main"><div className="vrd-dossier-club-badge"><PlayerClubBadge player={dossierTeamRow} size={68}/></div><div className="vrd-team-dossier-heading"><span>TEAM DOSSIER</span><h1>{dossierPlayer || highlightedTeam || "Team"}</h1><small>{dossierDataRows.length} teams · {dossierDataMetrics.length} measures in comparison group</small></div></div><div className="vrd-dossier-stats">{dossierStatsForDisplay.slice(0, 5).map((stat, index) => <label key={index}><input aria-label={`Team statistic ${index + 1} label`} value={stat.label} onChange={(event) => setDossierStats((current) => current.map((entry, i) => i === index ? { ...entry, label: event.target.value } : entry))}/><input aria-label={`${stat.label || `Team statistic ${index + 1}`} value`} inputMode="decimal" placeholder={isTeam && index === 2 ? "Calculated from goals" : "Add value"} value={stat.value} readOnly={isTeam && index === 2} onChange={(event) => setDossierStats((current) => current.map((entry, i) => i === index ? { ...entry, value: event.target.value } : entry))}/></label>)}</div></header>
            <div className="vrd-dossier-editorial">{[["Strengths", dossierStrengths, "strengths", setDossierStrengths], ["Weaknesses", dossierWeaknesses, "weaknesses", setDossierWeaknesses]].map(([title, points, kind, setter]) => <section className={`vrd-dossier-note-card vrd-dossier-note-${kind}`} key={kind}><div className="vrd-dossier-note-heading"><h2>{title}</h2><button type="button" onClick={() => setter((current) => [...current, ""])}>+ Add point</button></div><ul>{points.length ? points.map((point, index) => <li key={`${kind}-${index}`}><input aria-label={`${title} point ${index + 1}`} placeholder="Add a bullet point" value={point} onChange={(event) => updateDossierBullet(kind, index, event.target.value)} /><button type="button" aria-label={`Remove ${title.toLowerCase()} point ${index + 1}`} onClick={() => removeDossierBullet(kind, index)}>×</button></li>) : <li className="vrd-dossier-note-empty">Use “Add point” to write bullet points.</li>}</ul></section>)}<section className="vrd-dossier-summary"><label htmlFor="vrd-team-dossier-summary">Summary</label><textarea id="vrd-team-dossier-summary" value={dossierSummary} onChange={(event) => setDossierSummary(event.target.value)} placeholder="Add a summary of this team’s overall view." /></section></div>
            <div className="vrd-dossier-layout-actions"><button type="button" onClick={arrangeDossierCharts}>Arrange charts side by side</button><button type="button" onClick={saveCurrentDossier}>Save dossier</button>{savedDossiers.length > 0 && <div className={`vrd-saved-dossier-picker${savedDossierMenuOpen ? " is-open" : ""}`}><button type="button" className="vrd-saved-dossier-trigger" aria-haspopup="listbox" aria-expanded={savedDossierMenuOpen} onClick={() => setSavedDossierMenuOpen((open) => !open)}>{savedDossiers.find((item) => item.id === selectedSavedDossier)?.name || "Choose a saved dossier…"}<span aria-hidden="true">⌄</span></button>{savedDossierMenuOpen && <div className="vrd-saved-dossier-menu" role="listbox" aria-label="Saved team dossiers">{savedDossiers.map((item) => <div className="vrd-saved-dossier-option" role="option" aria-selected={item.id === selectedSavedDossier} key={item.id}><button type="button" className="vrd-saved-dossier-load" onClick={() => { setSelectedSavedDossier(item.id); setSavedDossierMenuOpen(false); openSavedDossier(item.id); }}>{item.name}</button><button type="button" className="vrd-saved-dossier-delete" aria-label={`Delete ${item.name}`} onClick={(event) => deleteSavedDossier(event, item.id)}>×</button></div>)}</div>}</div>}</div>
            <div className="vrd-dossier-charts vrd-team-dossier-charts" ref={dossierCanvasRef} style={{ minHeight: dossierCanvasHeight }}>{dossierItems.length ? dossierItems.map(renderTeamDossierChart) : <div className="vrd-empty">Choose a team visual and select “Add current chart to dossier”.</div>}</div>
          </div> : showDossier && isPlayerData ? <div className="vrd-player-dossier">
            <header className="vrd-dossier-banner"><div className="vrd-dossier-banner-main"><div className="vrd-dossier-photo">{!dossierPhotoUnavailable ? <img key={dossierPhoto} src={dossierPhoto} alt={dossierName} crossOrigin="anonymous" onError={() => setDossierPhotoUnavailable(true)} /> : <span>{dossierName.slice(0, 1).toUpperCase()}</span>}</div><div className="vrd-dossier-player-info"><span>PLAYER DOSSIER</span><h1>{dossierName}</h1><div className="vrd-dossier-team-line"><PlayerClubBadge player={dossierRow} size={27}/><b>{dataPlayerClub(dossierRow) || "Team not listed"}</b></div><div className="vrd-dossier-details">{dossierDetails.map(([label, value]) => <span key={label}><b>{label}</b>{String(value)}</span>)}</div><section className="vrd-dossier-scout-rating"><strong>The scout’s rating</strong>{[["now", "Now"], ["potential", "Potential"]].map(([key, label]) => <div className="vrd-dossier-rating-row" key={key}><span>{label}</span><div className="vrd-dossier-stars" role="group" aria-label={`${label} star rating`}>{[1, 2, 3, 4, 5].map((star) => <button type="button" key={star} aria-label={`${label}: ${star} star${star === 1 ? "" : "s"}`} aria-pressed={(dossierScoutRating[key]?.stars || 0) >= star} onClick={() => setDossierScoutRating((current) => ({ ...current, [key]: { ...current[key], stars: current[key]?.stars === star ? star - 1 : star } }))}>{(dossierScoutRating[key]?.stars || 0) >= star ? "★" : "☆"}</button>)}</div><input className="vrd-dossier-rating-tier" aria-label={`${label} tier`} placeholder="Tier" value={dossierScoutRating[key]?.tier || ""} onChange={(event) => setDossierScoutRating((current) => ({ ...current, [key]: { ...current[key], tier: event.target.value } }))}/><input className="vrd-dossier-rating-note" aria-label={`${label} note`} placeholder={label === "Now" ? "Add a note about current level" : "Add a note about potential"} value={dossierScoutRating[key]?.note || ""} onChange={(event) => setDossierScoutRating((current) => ({ ...current, [key]: { ...current[key], note: event.target.value } }))}/></div>)}</section></div><DossierPitchMap position={dossierPosition} pitchColor={palette.accent} inkColor={readableTextFor(palette.accent)}/></div><div className="vrd-dossier-stats">{dossierStats.slice(0, 5).map((stat, index) => <label key={index}><span>{stat.label}</span><input aria-label={`${stat.label} value`} inputMode="decimal" placeholder="Add value" value={stat.value} onChange={(event) => setDossierStats((current) => current.map((entry, i) => i === index ? { ...entry, value: event.target.value } : entry))}/></label>)}</div></header>
            <div className="vrd-dossier-editorial">{[["Strengths", dossierStrengths, "strengths", setDossierStrengths], ["Weaknesses", dossierWeaknesses, "weaknesses", setDossierWeaknesses]].map(([title, points, kind, setter]) => <section className={`vrd-dossier-note-card vrd-dossier-note-${kind}`} key={kind}><div className="vrd-dossier-note-heading"><h2>{title}</h2><button type="button" onClick={() => setter((current) => [...current, ""])}>+ Add point</button></div><ul>{points.length ? points.map((point, index) => <li key={`${kind}-${index}`}><input aria-label={`${title} point ${index + 1}`} placeholder="Add a bullet point" value={point} onChange={(event) => updateDossierBullet(kind, index, event.target.value)} /><button type="button" aria-label={`Remove ${title.toLowerCase()} point ${index + 1}`} onClick={() => removeDossierBullet(kind, index)}>×</button></li>) : <li className="vrd-dossier-note-empty">Use “Add point” to write bullet points.</li>}</ul></section>)}<section className="vrd-dossier-summary"><label htmlFor="vrd-dossier-summary">Summary</label><textarea id="vrd-dossier-summary" value={dossierSummary} onChange={(event) => setDossierSummary(event.target.value)} placeholder="Add a summary of this player’s overall view." /></section></div>
            <div className="vrd-dossier-layout-actions"><button type="button" onClick={arrangeDossierCharts}>Arrange charts side by side</button><button type="button" onClick={saveCurrentDossier}>Save dossier</button>{savedDossiers.length > 0 && <div className={`vrd-saved-dossier-picker${savedDossierMenuOpen ? " is-open" : ""}`}><button type="button" className="vrd-saved-dossier-trigger" aria-haspopup="listbox" aria-expanded={savedDossierMenuOpen} onClick={() => setSavedDossierMenuOpen((open) => !open)} onKeyDown={(event) => { if (event.key === "Escape") setSavedDossierMenuOpen(false); }}>{savedDossiers.find((item) => item.id === selectedSavedDossier)?.name || "Choose a saved dossier…"}<span aria-hidden="true">⌄</span></button>{savedDossierMenuOpen && <div className="vrd-saved-dossier-menu" role="listbox" aria-label="Saved dossiers">{savedDossiers.map((item) => <div className="vrd-saved-dossier-option" role="option" aria-selected={item.id === selectedSavedDossier} key={item.id}><button type="button" className="vrd-saved-dossier-load" onClick={() => { setSelectedSavedDossier(item.id); setSavedDossierMenuOpen(false); openSavedDossier(item.id); }}>{item.name}</button><button type="button" className="vrd-saved-dossier-delete" aria-label={`Delete ${item.name}`} title={`Delete ${item.name}`} onClick={(event) => deleteSavedDossier(event, item.id)}>×</button></div>)}</div>}</div>}</div><div className="vrd-dossier-charts" ref={dossierCanvasRef} style={{ minHeight: dossierCanvasHeight }}>{dossierItems.length ? dossierItems.map((item, index) => <section className="vrd-dossier-chart" key={item.id} style={{ left: `${item.x || 0}%`, top: item.y || 0, width: `${item.width || 100}%`, height: item.height || 460 }} onPointerDown={(event) => { if (event.target.closest?.("button,input,select,textarea,.vrd-dossier-resize-handle,.vrd-dossier-drag-handle")) return; beginDossierEdit(event, item, "move"); }} onPointerMove={updateDossierEdit} onPointerUp={endDossierEdit} onPointerCancel={endDossierEdit}><div className="vrd-dossier-chart-heading"><span className="vrd-dossier-drag-handle" role="button" tabIndex="0" title="Drag chart" aria-label={`Move chart ${index + 1}`} onPointerDown={(event) => beginDossierEdit(event, item, "move")} onKeyDown={(event) => { if (event.key === "ArrowRight") setDossierItems((current) => current.map((entry) => entry.id === item.id ? { ...entry, x: Math.min(100 - (entry.width || 100), (entry.x || 0) + 2) } : entry)); if (event.key === "ArrowLeft") setDossierItems((current) => current.map((entry) => entry.id === item.id ? { ...entry, x: Math.max(0, (entry.x || 0) - 2) } : entry)); }}>⠿</span><h2><input style={{ fontSize: `${Math.max(10, Math.min(17, 17 * 24 / Math.max(String(item.title || "").length, 24)))}px` }} aria-label={`Chart ${index + 1} title`} value={item.title} onChange={(event) => setDossierItems((current) => current.map((entry) => entry.id === item.id ? { ...entry, title: event.target.value } : entry))} /></h2><button type="button" className="vrd-dossier-width-toggle" aria-label={`${(item.width || 100) >= 80 ? "Make" : "Expand"} ${item.title} ${(item.width || 100) >= 80 ? "half width" : "full width"}`} onClick={() => toggleDossierChartWidth(item)}>{(item.width || 100) >= 80 ? "Half width" : "Full width"}</button><label className="vrd-dossier-size-control"><span>Content</span><select aria-label={`Chart ${index + 1} crop or fit`} value={item.visual === "scatter" ? "fit" : item.fit || "fit"} onChange={(event) => setDossierItems((current) => current.map((entry) => entry.id === item.id ? { ...entry, fit: event.target.value } : entry))}><option value="fit">Fit</option>{item.visual !== "scatter" && <option value="crop">Crop</option>}</select></label><button type="button" aria-label={`Remove ${item.title} from dossier`} onClick={() => setDossierItems((current) => current.filter((entry) => entry.id !== item.id))}>Remove</button></div><DossierChartViewport fit={item.visual === "scatter" ? "fit" : item.fit || "fit"} onAspect={(aspect) => setDossierItems((current) => { const existing = current.find((entry) => entry.id === item.id); if (!existing || existing.aspect) return current; const canvasWidth = dossierCanvasRef.current?.clientWidth || 900; const widthPx = canvasWidth * (existing.width || 100) / 100; return current.map((entry) => entry.id === item.id ? { ...entry, aspect, height: Math.max(220, widthPx / aspect + 52) } : entry); })}>{renderPlayerChart(item)}</DossierChartViewport>{["nw", "ne", "sw", "se"].map((corner) => <span key={corner} className={`vrd-dossier-resize-handle ${corner}`} role="button" tabIndex="0" aria-label={`Resize chart ${index + 1} from ${corner === "nw" ? "top left" : corner === "ne" ? "top right" : corner === "sw" ? "bottom left" : "bottom right"}`} onPointerDown={(event) => beginDossierEdit(event, item, "resize", corner)} onPointerMove={updateDossierEdit} onPointerUp={endDossierEdit} onPointerCancel={endDossierEdit} />)}</section>) : <div className="vrd-empty">Choose a chart in the Data panel and select “Add current chart to dossier”.</div>}</div>
          </div> : <><div className="vrd-page-heading"><div className="vrd-page-heading-copy"><div className="vrd-page-kicker">{isTeam ? "TEAM ANALYSIS" : isPlayerData ? "PLAYER SCOUT REPORT" : "SCOUT REPORTS"}</div><h1>{heading || (isPlayerData ? selectedDataPlayer : isTeam ? "Team Analysis" : "Scout Report")}</h1>{subheading && <p className="vrd-subheading">{subheading}</p>}</div></div>
          {isTeam ? <TeamGraphic type={visual} rows={filteredRows} teamKey={teamKey} metricX={metricX} metricY={metricY} metricZ={metricZ} threshold={threshold} highlighted={highlightedTeam} highlightedMiddleTeam={highlightedMiddleTeam} vennColors={vennColors} highlightVennCenter={highlightVennCenter} pizzaMetrics={pizzaMetrics} pizzaColor={pizzaColor} averageColor={averageColor} showAverage={showAverage} pizzaCaption={pizzaCaption} palette={palette} labels={labels} metrics={metrics} /> : isPlayerData ? visual === "pizza" ? <PlayerDataPizza rows={rows} metrics={metrics} selectedMetrics={pizzaMetrics} selectedName={selectedDataPlayer} uploadedPlayerPhotos={uploadedPlayerPhotos} pizzaColor={pizzaColor} averageColor={averageColor} showAverage={showAverage} caption={pizzaCaption} palette={palette} /> : visual === "radar" ? <PlayerDataRadar rows={rows} metrics={metrics} selectedMetrics={pizzaMetrics} selectedName={selectedDataPlayer} uploadedPlayerPhotos={uploadedPlayerPhotos} palette={palette} showAverage={showAverage} averageColor={averageColor === "#253b70" ? palette.muted : averageColor} /> : visual === "metric-bars" ? <PlayerDataBars rows={rows} metrics={metrics} selectedMetrics={pizzaMetrics} selectedName={selectedDataPlayer} uploadedPlayerPhotos={uploadedPlayerPhotos} palette={palette} redThreshold={redThreshold} amberThreshold={amberThreshold} /> : visual === "head-to-head" ? <PlayerHeadToHead rows={rows} metrics={metrics} selectedMetrics={pizzaMetrics} selectedPlayers={headToHeadPlayers} uploadedPlayerPhotos={uploadedPlayerPhotos} palette={palette} /> : visual === "scorecard" ? <PlayerScorecard rows={rows} metrics={metrics} selectedMetrics={pizzaMetrics} uploadedPlayerPhotos={uploadedPlayerPhotos} palette={palette} redThreshold={redThreshold} amberThreshold={amberThreshold} /> : visual === "venn" ? <PlayerDataVenn rows={rows} metrics={metrics} selectedMetrics={[metricX, metricY, metricZ]} selectedName={selectedDataPlayer} uploadedPlayerPhotos={uploadedPlayerPhotos} threshold={threshold} palette={palette} colors={vennColors} highlightCenter={highlightVennCenter} outlineSelected={outlineSelectedPlayer} /> : visual === "player-ranking" ? <PlayerRankingBars rows={rows} metric={metricX} selectedName={selectedDataPlayer} uploadedPlayerPhotos={uploadedPlayerPhotos} palette={palette} /> : <PlayerDataScatter rows={rows} metricX={metricX} metricY={metricY} selectedName={selectedDataPlayer} uploadedPlayerPhotos={uploadedPlayerPhotos} palette={palette} showFindingBoxes={showFindingBoxes} chartTitle={scatterTitle} footer={footer} /> : <ScoutGraphic type={visual} reports={filteredReports} selectedId={selectedReportId} secondId={secondReportId} palette={palette} />}
          <footer>{footer}<span>Created with ScoutPro</span></footer></>}
        </article>
      </section>
    </div>
  </div>;
}
