import { ClubBadge, ClubName } from "./ClubBadge";
import { clubBadgePathFor } from "./clubBadgePaths";
import { FlaggedNationality } from "./CountryFlag";
import React, { useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { toPng } from "html-to-image";
import jsPDF from "jspdf";
import { useLocation, useNavigate } from "react-router-dom";
import { supabase } from "./supabaseClient";
import { useAuth } from "./AuthContext";
import { hasFullToolAccess } from "./planAccess";
import { removeBackground } from "@imgly/background-removal";
import ReportImportModal from "./ReportImportModal";
import VisualReportDesigner, { SavedPlayerDossierPreview } from "./VisualReportDesigner";
import { normalizeImportedViewing, parseScoutNotesFile, scoutNotesFieldLabels, splitImportedFixtures } from "./reportImport";
import { choosePlayerRecord, normalizePlayerName, playerNameMatchScore } from "./playerProfileMatching";
import { createMasterPlayer } from "./playerDatabase";
const CLUB_REPORT_THEMES = [
  { club: "Preston North End", search: ["preston", "preston north end"], theme: { accent: "#061d49", page: "#ffffff", ink: "#14233d", highlight: "#d8e4f2" } },
  { club: "Bradford City", search: ["bradford", "bradford city"], theme: { accent: "#7f263a", page: "#ffffff", ink: "#29212a", highlight: "#f3dfbd" } },
  { club: "Manchester United", search: ["manchester united", "man united", "man utd"], theme: { accent: "#da291c", page: "#fffdf8", ink: "#241713", highlight: "#f5d6d3" } },
  { club: "Manchester City", search: ["manchester city", "man city"], theme: { accent: "#6cabdd", page: "#ffffff", ink: "#12304b", highlight: "#d9eefb" } },
  { club: "Melbourne City", search: ["melbourne city", "melbourne city fc"], theme: { accent: "#00a7e1", page: "#ffffff", ink: "#063b66", highlight: "#ddf5fc" } },
  { club: "Liverpool", search: ["liverpool", "liverpool fc"], theme: { accent: "#c8102e", page: "#ffffff", ink: "#2b151b", highlight: "#f4dce1" } },
  { club: "Arsenal", search: ["arsenal", "arsenal fc"], theme: { accent: "#ef0107", page: "#ffffff", ink: "#24171a", highlight: "#f8dadd" } },
  { club: "Chelsea", search: ["chelsea", "chelsea fc"], theme: { accent: "#034694", page: "#ffffff", ink: "#14243b", highlight: "#dce8f7" } },
  { club: "Tottenham Hotspur", search: ["tottenham", "spurs", "tottenham hotspur"], theme: { accent: "#132257", page: "#ffffff", ink: "#17243b", highlight: "#e1e5f0" } },
  { club: "Leeds United", search: ["leeds", "leeds united"], theme: { accent: "#ffcd00", page: "#ffffff", ink: "#17243b", highlight: "#fff3c5" } },
  { club: "Newcastle United", search: ["newcastle", "newcastle united"], theme: { accent: "#242424", page: "#ffffff", ink: "#17243b", highlight: "#e5e5e5" } },
  { club: "Brentford", search: ["brentford", "brentford fc"], theme: { accent: "#e30613", page: "#ffffff", ink: "#241719", highlight: "#f6d9dc" } },
  { club: "Burton Albion", search: ["burton", "burton albion"], theme: { accent: "#f4c400", page: "#ffffff", ink: "#17243b", highlight: "#fff2bd" } },
  { club: "Real Madrid", search: ["real madrid"], theme: { accent: "#1752a1", page: "#ffffff", ink: "#17243b", highlight: "#e1eafa" } },
  { club: "Barcelona", search: ["barcelona", "fc barcelona"], theme: { accent: "#a50044", page: "#fffdf8", ink: "#17243b", highlight: "#f4d9e4" } },
  { club: "Bayern Munich", search: ["bayern", "bayern munich"], theme: { accent: "#dc052d", page: "#ffffff", ink: "#17243b", highlight: "#f5d9df" } },
  { club: "Palermo", search: ["palermo", "palermo fc", "palermo football club"], theme: { accent: "#e6007e", page: "#ffffff", ink: "#25202a", highlight: "#f8d8e9" } },
  { club: "Yokohama F. Marinos", search: ["yokohama", "yokohama f marinos", "yokohama f. marinos", "yokohama marinos"], theme: { accent: "#0068b7", page: "#ffffff", ink: "#12304b", highlight: "#dceefa" } },
];
const normalizedClubSearch = (value) => String(value || "").normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase().replace(/[^a-z0-9]+/g, "");
const searchReportClubs = (query, databaseTeams) => {
  const needle = String(query || "").trim().toLowerCase();
  if (!needle) return [];
  const normalizedNeedle = normalizedClubSearch(needle);
  return [...new Set((databaseTeams || []).map((club) => String(club || "").trim()).filter(Boolean))]
    .filter((club) => club.toLowerCase().includes(needle) || normalizedClubSearch(club).includes(normalizedNeedle))
    .sort((left, right) => left.localeCompare(right))
    .slice(0, 10)
    .map((club) => {
      const normalized = normalizedClubSearch(club);
      const preset = CLUB_REPORT_THEMES.find((item) => [item.club, ...item.search].some((name) => {
        const candidate = normalizedClubSearch(name);
        return candidate === normalized || normalized.includes(candidate) || candidate.includes(normalized);
      }));
      return { club, theme: preset?.theme || null };
    });
};
const fallbackTeamTheme = (club) => {
  const hue = [...String(club || "")].reduce((value, character) => (value * 31 + character.charCodeAt(0)) % 360, 19);
  return { accent: `hsl(${hue} 62% 34%)`, page: "#ffffff", ink: "#17243b", highlight: `hsl(${hue} 55% 91%)` };
};
const deriveTeamTheme = async (club) => {
  const normalized = normalizedClubSearch(club);
  const preset = CLUB_REPORT_THEMES.find((item) => [item.club, ...item.search].some((name) => {
    const candidate = normalizedClubSearch(name);
    return candidate === normalized || normalized.includes(candidate) || candidate.includes(normalized);
  }));
  if (preset) return preset.theme;
  const path = clubBadgePathFor(club);
  const imageUrl = path ? supabase.storage.from("Club Badges").getPublicUrl(path).data?.publicUrl : "";
  if (!imageUrl || typeof Image === "undefined") return fallbackTeamTheme(club);
  try {
    const image = new Image();
    image.crossOrigin = "anonymous";
    const loaded = await new Promise((resolve) => {
      const timeout = setTimeout(() => resolve(false), 1800);
      image.onload = () => { clearTimeout(timeout); resolve(true); };
      image.onerror = () => { clearTimeout(timeout); resolve(false); };
      image.src = imageUrl;
    });
    if (!loaded) return fallbackTeamTheme(club);
    const canvas = document.createElement("canvas");
    canvas.width = 40;
    canvas.height = 40;
    const context = canvas.getContext("2d", { willReadFrequently: true });
    if (!context) return fallbackTeamTheme(club);
    context.drawImage(image, 0, 0, 40, 40);
    const pixels = context.getImageData(0, 0, 40, 40).data;
    let red = 0, green = 0, blue = 0, count = 0;
    for (let index = 0; index < pixels.length; index += 4) {
      const r = pixels[index], g = pixels[index + 1], b = pixels[index + 2], alpha = pixels[index + 3] / 255;
      const max = Math.max(r, g, b), min = Math.min(r, g, b), saturation = max ? (max - min) / max : 0;
      if (alpha < .65 || saturation < .22 || max < 45 || max > 245) continue;
      red += r; green += g; blue += b; count += 1;
    }
    if (!count) return fallbackTeamTheme(club);
    red = Math.round(red / count); green = Math.round(green / count); blue = Math.round(blue / count);
    const r = red / 255, g = green / 255, b = blue / 255, high = Math.max(r, g, b), low = Math.min(r, g, b), delta = high - low;
    let hue = high === r ? 60 * (((g - b) / delta) % 6) : high === g ? 60 * ((b - r) / delta + 2) : 60 * ((r - g) / delta + 4);
    if (!Number.isFinite(hue)) hue = 210;
    hue = (hue + 360) % 360;
    const lightness = (high + low) / 2;
    const saturation = Math.max(.55, Math.min(.82, delta / Math.max(.01, 1 - Math.abs(2 * lightness - 1))));
    return { accent: `hsl(${Math.round(hue)} ${Math.round(saturation * 100)}% 36%)`, page: "#ffffff", ink: "#17243b", highlight: `hsl(${Math.round(hue)} 58% 91%)` };
  } catch {
    return fallbackTeamTheme(club);
  }
};
const clubFromReport = (...values) => {
  const club = values.find((value) => {
    if (typeof value !== "string") return false;
    const normalized = value.trim().toLowerCase();
    return normalized && !["club not added", "—", "-", "n/a", "unknown"].includes(normalized);
  });
  return typeof club === "string" ? club.trim() : "";
};
const fixtureTeams = (fixture) => {
  const parts = String(fixture || "").split(/\s+(?:vs\.?|v)\s+/i).map((team) => team.trim()).filter(Boolean);
  return parts.length === 2 ? parts : [];
};
const positionPoint = (position) => {
  const value = String(position || "").toUpperCase().replace(/[^A-Z]/g, " ").replace(/\s+/g, " ").trim();
  const has = (...terms) => terms.some((term) => ` ${value} `.includes(` ${term} `));
  if (!value || value === "—" || value === "-") return null;
  if (has("GK", "GOALKEEPER")) return [55, 180];
  if (has("LWB", "LEFT WING BACK")) return [170, 75];
  if (has("RWB", "RIGHT WING BACK")) return [170, 285];
  if (has("LB", "LEFT BACK")) return [135, 85];
  if (has("RB", "RIGHT BACK")) return [135, 275];
  if (has("LCB", "LEFT CENTRE BACK", "LEFT CENTER BACK")) return [135, 145];
  if (has("RCB", "RIGHT CENTRE BACK", "RIGHT CENTER BACK")) return [135, 215];
  if (has("CB", "CENTRE BACK", "CENTER BACK", "CENTRAL DEFENDER")) return [135, 180];
  if (has("LDM", "LEFT DEFENSIVE MIDFIELDER")) return [225, 145];
  if (has("RDM", "RIGHT DEFENSIVE MIDFIELDER")) return [225, 215];
  if (has("DM", "CDM", "DEFENSIVE MIDFIELDER")) return [225, 180];
  if (has("LCM", "LEFT CENTRAL MIDFIELDER")) return [285, 145];
  if (has("RCM", "RIGHT CENTRAL MIDFIELDER")) return [285, 215];
  if (has("LM", "LEFT MIDFIELDER")) return [285, 95];
  if (has("RM", "RIGHT MIDFIELDER")) return [285, 265];
  if (has("CM", "CENTRAL MIDFIELDER", "CENTRE MIDFIELDER", "CENTER MIDFIELDER")) return [285, 180];
  if (has("LW", "LEFT WINGER", "LEFT WING")) return [415, 85];
  if (has("RW", "RIGHT WINGER", "RIGHT WING")) return [415, 275];
  if (has("AM", "CAM", "ATTACKING MIDFIELDER")) return [405, 180];
  if (has("CF", "CENTRE FORWARD", "CENTER FORWARD")) return [465, 180];
  if (has("ST", "STRIKER", "FORWARD")) return [500, 180];
  return null;
};
const empty = {
  type: "Long Report",
  foot: "",
  playedPosition: "",
  performance: "",
  potential: "",
  conclusion: "",
  reasons: "",
  inPossession: "",
  outPossession: "",
  physical: "",
  behaviour: "",
  strengths: "",
  weaknesses: "",
};
const readProfileCheckerFilters = () => {
  const defaults = { foot: "", age: "", position: "", performance: [], potential: [] };
  try {
    const saved = JSON.parse(sessionStorage.getItem("profileCheckerFilters") || "{}");
    return {
      ...defaults,
      ...saved,
      performance: Array.isArray(saved.performance) ? saved.performance.map(String) : saved.performance ? [String(saved.performance)] : [],
      potential: Array.isArray(saved.potential) ? saved.potential : saved.potential ? [saved.potential] : [],
    };
  } catch {
    return defaults;
  }
};
const photoBase =
  "https://syjsmvvsvvprxibqoizw.supabase.co/storage/v1/object/public/player-photos/player-photos/";
const currentPhotoCacheVersion = () => new Date().toISOString().slice(0, 10);
const withPhotoCacheVersion = (url, version = currentPhotoCacheVersion()) => {
  const value = String(url || "");
  if (!value) return value;
  if (/[?&]v=/.test(value)) return value.replace(/([?&])v=[^&]*/, `$1v=${encodeURIComponent(String(version))}`);
  return `${value}${value.includes("?") ? "&" : "?"}v=${encodeURIComponent(String(version))}`;
};
const photoSlug = (name, lower = false) =>
  String(name || "")
    .trim()
    .split(/\s+/)
    .filter(Boolean)
    .map((x) =>
      x
        .normalize("NFD")
        .replace(/[̀-ͯ]/g, "")
        .replace(/[^a-zA-Z0-9]+/g, "_")
        [lower ? "toLowerCase" : "toString"](),
    )
    .join("_");
const playerPhoto = (name, lower = true) =>
  `${photoBase}${photoSlug(name, lower)}.png?v=${currentPhotoCacheVersion()}`;
const playerPhotoFor = (record) => {
  const direct = ["Photo", "photo", "_photoUrl", "photoUrl", "playerPhoto", "Image", "image", "Photo URL"]
    .map((key) => record?.[key])
    .find((value) => typeof value === "string" && value.trim());
  const photoVersion = record?.photo_updated_at || record?.photoUpdatedAt || record?.PhotoUpdatedAt || currentPhotoCacheVersion();
  return direct ? withPhotoCacheVersion(direct, photoVersion) : playerPhoto(record?.Name || record?.name || record?.player);
};
const photoCandidates = (name) => {
  const raw = String(name || "").trim();
  const parts = raw.split(/\s+/).filter(Boolean);
  const display = parts.length > 2 ? `${parts[0]} ${parts.at(-1)}` : raw;
  const twoNameVariants = parts.length > 2 ? parts.slice(0, -1).map((_, index) => parts.slice(index, index + 2).join(" ")) : [];
  const nameVariants = [raw, ...twoNameVariants, display];
  const rawBases = nameVariants.map((value) => value.replace(/[^\p{L}\p{N}]+/gu, "_").replace(/^_+|_+$/g, ""));
  const normalizedBases = rawBases.map((value) => value.normalize("NFD").replace(/[̀-ͯ]/g, ""));
  // The original photo downloader made filenames by replacing each non-ASCII
  // character with an underscore (for example, Rúben Dias -> r_ben_dias).
  const legacyBases = nameVariants.map((value) => value.trim().replace(/[^a-z0-9]/gi, "_").toLowerCase().replace(/^_+|_+$/g, ""));
  const bases = [...new Set([...rawBases, ...normalizedBases, ...legacyBases].filter(Boolean))];
  return [...new Set(bases.flatMap((base) => [base, base.toLowerCase(), base.toUpperCase(), `_${base}`, `_${base.toLowerCase()}`, `__${base}`]).map((base) => `${photoBase}${base}.png?v=${currentPhotoCacheVersion()}`))];
};
const retryPhoto = (e, name) => {
  const image = e.currentTarget;
  const candidates = photoCandidates(name);
  const next = Number(image.dataset.photoFallback || 0) + 1;
  if (candidates[next - 1]) { image.dataset.photoFallback = String(next); image.src = candidates[next - 1]; }
  else image.style.display = "none";
};
const focusPlayerCutout = (blob) => new Promise((resolve) => {
  const url = URL.createObjectURL(blob);
  const image = new Image();
  image.onload = () => {
    const source = document.createElement("canvas");
    source.width = image.naturalWidth; source.height = image.naturalHeight;
    const sourceContext = source.getContext("2d"); sourceContext.drawImage(image, 0, 0);
    const pixels = sourceContext.getImageData(0, 0, source.width, source.height).data;
    let left = source.width, top = source.height, right = 0, bottom = 0;
    for (let y = 0; y < source.height; y += 2) for (let x = 0; x < source.width; x += 2) {
      if (pixels[(y * source.width + x) * 4 + 3] > 18) { left = Math.min(left, x); top = Math.min(top, y); right = Math.max(right, x); bottom = Math.max(bottom, y); }
    }
    URL.revokeObjectURL(url);
    if (right <= left || bottom <= top) { resolve(blob); return; }
    const paddingX = Math.round((right - left) * 0.08);
    const cropX = Math.max(0, left - paddingX);
    const cropWidth = Math.min(source.width - cropX, right - left + paddingX * 2);
    const subjectHeight = bottom - top;
    const cropHeight = Math.min(source.height - top, Math.max(Math.round(subjectHeight * 0.78), Math.round(cropWidth * 1.15)));
    const crop = document.createElement("canvas"); crop.width = cropWidth; crop.height = cropHeight;
    crop.getContext("2d").drawImage(source, cropX, top, cropWidth, cropHeight, 0, 0, cropWidth, cropHeight);
    crop.toBlob((result) => resolve(result || blob), "image/png");
  };
  image.onerror = () => { URL.revokeObjectURL(url); resolve(blob); };
  image.src = url;
});
const profileFields = ["foot", "playedPosition", "performance", "potential", "conclusion", "reasons", "inPossession", "outPossession", "physical", "behaviour", "strengths", "weaknesses"];
const stopWords = new Set(["a", "an", "and", "are", "as", "at", "for", "from", "good", "has", "have", "in", "is", "looking", "of", "player", "that", "the", "to", "with"]);
const profileTerms = (value) => String(value || "").toLowerCase().replace(/[^a-z0-9%+.#-]+/g, " ").split(/\s+/).filter((term) => term.length > 1 && !stopWords.has(term));
const reportSearchText = (item) => {
  const report = item.report || {};
  return [item.player, item.club, item.position, item.foot, item.age, item.performance, item.potential, ...Object.values(item), ...profileFields.map((field) => report[field])].filter((value) => typeof value === "string" || typeof value === "number").join(" ").toLowerCase();
};
const profileEvidence = (item, terms) => {
  const report = item.report || {};
  return profileFields.map((field) => String(report[field] || "").trim()).find((value) => terms.some((term) => value.toLowerCase().includes(term))) || "Report matches the requested profile criteria.";
};
const isFixtureName = (value) => {
  const name = String(value || "").trim();
  return Boolean(name) && !/^(multiple|fixture not added|date not added)$/i.test(name);
};
const originalPublishedFixtures = {
  "tobias bech kristensen": [
    { name: "AGF v MIDTJYLLAND", date: "2026-09-02" },
    { name: "AGF v BENFICA", date: "2026-08-27" },
    { name: "HORSENS v AGF", date: "2026-09-20" },
  ],
  "ignacio maestro puch": [
    { name: "PUEBLA v ATLANTE", date: "2026-09-19" },
    { name: "PUEBLA v TOLUCA", date: "2026-09-16" },
    { name: "TIGRES UANL v PUEBLA", date: "2026-09-27" },
  ],
};
const originalFixturesFor = (item) => originalPublishedFixtures[
  String(item?.player || "").normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase().replace(/[^a-z0-9]+/g, " ").trim().replace(/\s+/g, " ")
] || [];
const storedFixtures = (item) => {
  const candidates = [item?.games, item?.report?.__fixtures];
  for (const candidate of candidates) {
    if (Array.isArray(candidate) && candidate.some((fixture) => isFixtureName(typeof fixture === "string" ? fixture : fixture?.name))) return candidate;
  }
  return [];
};
const fixtureRecords = (item) => {
  const saved = storedFixtures(item);
  const recovered = originalFixturesFor(item);
  const fallbackName = isFixtureName(item?.game) ? item.game : isFixtureName(item?.fixture_summary) ? item.fixture_summary : "";
  const records = saved.length ? saved : (recovered.length ? recovered : (fallbackName ? [{ name: fallbackName, date: item.fixtureDates?.[0] || item.date || "" }] : []));
  return records.flatMap((fixture, index) => {
    const name = typeof fixture === "string" ? fixture : fixture?.name || "";
    if (!isFixtureName(name)) return [];
    const date = typeof fixture === "string" ? item?.fixtureDates?.[index] || item?.date || "" : fixture?.date || item?.fixtureDates?.[index] || item?.date || "";
    const split = splitImportedFixtures(name, date);
    return split.length ? split : (name ? [{ name, date }] : []);
  });
};
const fixtureLabel = (item) => {
  const fixtures = fixtureRecords(item);
  if (fixtures.length > 1) return "Multiple";
  if (fixtures.length === 1) {
    if (typeof fixtures[0] === "string") {
      return item?.fixtureDates?.[0] ? `${item.fixtureDates[0]} · ${fixtures[0]}` : fixtures[0];
    }
    const name = fixtures[0]?.name || "Fixture not added";
    return fixtures[0]?.date ? `${fixtures[0].date} · ${name}` : name;
  }
  return item?.fixtureDates?.[0] && item?.game
    ? `${item.fixtureDates[0]} · ${item.game}`
    : item?.game || item?.fixture_summary || "Fixture not added";
};
const cardFixtureLabel = (item) => {
  const fixtures = fixtureRecords(item);
  if (fixtures.length > 1) {
    const reportDate = item?.completedAt || item?.completed_at || item?.date || fixtures[0]?.date;
    return reportDate ? `${reportDate} · Multiple` : "Multiple";
  }
  return fixtureLabel(item);
};
const assignmentBelongsToScout = (assignment, user, accountProfile) => {
  if (!assignment?.scoutId) return true;
  const ids = [user?.id, accountProfile?.id].filter(Boolean).map((value) => String(value));
  const names = [accountProfile?.full_name, user?.email].filter(Boolean).map((value) => String(value).trim().toLowerCase());
  return ids.includes(String(assignment.scoutId)) || names.includes(String(assignment.scout || "").trim().toLowerCase());
};
const playerDobKeys = ["DOB", "Date of Birth", "date_of_birth", "dateOfBirth", "date of birth", "birth_date", "birthDate"];
const ageFromValue = (value) => {
  if (value === null || value === undefined || String(value).trim() === "") return null;
  const text = String(value).trim();
  if (!/^\d{1,3}$/.test(text)) return null;
  const age = Number(text);
  return age >= 0 && age <= 120 ? age : null;
};
const ageFromDob = (value) => {
  if (!value) return null;
  let year, month, day;
  const text = String(value).trim();
  const iso = text.match(/^(\d{4})-(\d{1,2})-(\d{1,2})/);
  const dayFirst = text.match(/^(\d{1,2})[/. -](\d{1,2})[/. -](\d{4})$/);
  if (iso) [, year, month, day] = iso;
  else if (dayFirst) [, day, month, year] = dayFirst;
  else {
    const parsed = new Date(text);
    if (Number.isNaN(parsed.getTime())) return null;
    year = parsed.getFullYear(); month = parsed.getMonth() + 1; day = parsed.getDate();
  }
  year = Number(year); month = Number(month); day = Number(day);
  const dob = new Date(year, month - 1, day);
  if (dob.getFullYear() !== year || dob.getMonth() !== month - 1 || dob.getDate() !== day) return null;
  const today = new Date();
  let age = today.getFullYear() - year;
  if (today.getMonth() + 1 < month || (today.getMonth() + 1 === month && today.getDate() < day)) age -= 1;
  return age >= 0 ? age : null;
};
const matchesAgeFilter = (age, filter) => {
  if (!filter) return true;
  if (age === null || age === undefined || !Number.isFinite(age)) return false;
  if (filter === "under21") return age < 21;
  if (filter === "21to24") return age >= 21 && age <= 24;
  if (filter === "25to29") return age >= 25 && age <= 29;
  if (filter === "30plus") return age >= 30;
  return false;
};
const reportSummaryPhrases = (values, limit = 3) => {
  const seen = new Set();
  return values
    .flatMap((value) => Array.isArray(value) ? value : String(value || "").split(/[\n•]+/))
    .map((value) => String(value || "").replace(/^\s*(?:[-*]\s*|\d+[.)]\s*)/, "").trim())
    .filter((value) => {
      if (!value) return false;
      const key = value.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
      if (!key || seen.has(key)) return false;
      seen.add(key);
      return true;
    })
    .slice(0, limit);
};
const summarizeReportSection = (values, limit = 5) => {
  const phrases = reportSummaryPhrases(values, 40);
  const stopWords = new Set(["a", "an", "and", "are", "as", "at", "be", "been", "but", "can", "for", "from", "he", "her", "him", "his", "in", "is", "it", "of", "on", "or", "the", "they", "to", "very", "with", "who"]);
  const canonicalTokens = (text) => text.toLowerCase()
    .replace(/1\s*v\s*1|one[- ]v[- ]one/g, "onevone")
    .replace(/carrying|carrier|carries/g, "carry")
    .replace(/dribbling|dribbles/g, "dribble")
    .replace(/decisions|decision[- ]making/g, "decision")
    .replace(/\b(well|good|strong|effective|ability|able|player|sometimes|often|can|needs|need|improve|improving|more|less|very|quite|his|he|him|the|and|but|with|for|from|that|this|when|while|who|is|are|was|were|to|in|on|of|a|an)\b/g, " ")
    .replace(/[^a-z0-9]+/g, " ").trim().split(/\s+/).filter((token) => token && !stopWords.has(token));
  const polarity = (text) => /\b(needs?|poor|weak|loose|rash|inconsistent|struggles?|can be|too long|must improve|decision making can improve)\b/i.test(text) ? "negative" : /\b(good|strong|effective|excellent|comfortable|quick|direct|works hard|technically|mobile|capable)\b/i.test(text) ? "positive" : "neutral";
  const groups = [];
  phrases.forEach((text) => {
    const tokens = new Set(canonicalTokens(text));
    const sentiment = polarity(text);
    const match = groups.find((group) => {
      if (sentiment !== group.sentiment || sentiment === "neutral") return false;
      const shared = [...tokens].filter((token) => group.tokens.has(token)).length;
      return shared / Math.max(1, Math.min(tokens.size, group.tokens.size)) >= 0.6;
    });
    if (match) {
      match.items.push(text);
      if (text.length > match.text.length) match.text = text;
    } else groups.push({ text, tokens, sentiment, items: [text] });
  });
  const selected = groups.sort((a, b) => b.items.length - a.items.length || b.text.length - a.text.length).slice(0, limit).map((group) => group.text.replace(/[.;,]+$/, ""));
  return selected.length ? `${selected.join("; ")}.` : "";
};
const playerSummaryText = (player, profile, reports = []) => {
  const source = player || profile || {};
  const reportRecords = reports.map((item) => item?.report || item || {});
  if (reportRecords.length) {
    const name = source.Name || source.name || profile?.player || "This player";
    // Summarise across all reports by idea, not by report row. Scouts often
    // describe the same point with slightly different wording, and the old
    // exact-text de-duplication repeated those points in this paragraph.
    const strengthsSummary = summarizeReportSection(reportRecords.map((report) => report.strengths), 5);
    const weaknessesSummary = summarizeReportSection(reportRecords.map((report) => report.weaknesses), 5);
    const strengths = strengthsSummary ? strengthsSummary.replace(/[.]$/, "").split(/;\s*/) : [];
    const weaknesses = weaknessesSummary ? weaknessesSummary.replace(/[.]$/, "").split(/;\s*/) : [];
    const conclusionSentences = reportRecords
      .flatMap((report) => (Array.isArray(report.conclusion) ? report.conclusion : [report.conclusion]))
      .flatMap((value) => String(value || "").split(/(?<=[.!?])\s+|\n+/))
      .map((value) => value.trim())
      .filter(Boolean);
    const conclusionsSummary = summarizeReportSection(conclusionSentences, 4);
    const conclusions = conclusionsSummary ? conclusionsSummary.replace(/[.]$/, "").split(/;\s*/) : [];
    const tokensFor = (text) => new Set(String(text || "").toLowerCase()
      .replace(/1\s*v\s*1|one[- ]v[- ]one/g, "onevone")
      .replace(/[^a-z0-9]+/g, " ").split(/\s+/)
      .filter((token) => token.length > 2 && !["the", "and", "for", "with", "his", "him", "from", "that", "this", "player", "needs", "more", "good", "strong", "well"].includes(token)));
    const distinctConclusions = conclusions.filter((conclusion) => {
      const conclusionTokens = tokensFor(conclusion);
      return ![...strengths, ...weaknesses].some((finding) => {
        const findingTokens = tokensFor(finding);
        const shared = [...conclusionTokens].filter((token) => findingTokens.has(token)).length;
        return shared / Math.max(1, Math.min(conclusionTokens.size, findingTokens.size)) >= 0.6;
      });
    });
    const performanceGrades = reportSummaryPhrases(reportRecords.map((report) => report.performance), 5)
      .filter((grade) => /^[1-5](?:\.0)?$/.test(grade))
      .map(Number);
    const potentialGrades = reportSummaryPhrases(reportRecords.map((report) => report.potential), 6)
      .filter((grade) => /^[A-F]$/i.test(grade))
      .map((grade) => grade.toUpperCase());
    const sentences = [`Across ${reportRecords.length} published scouting report${reportRecords.length === 1 ? "" : "s"}, scouts have assessed ${name}.`];
    if (strengths.length) sentences.push(`Reports highlight ${strengths.join(", ")}.`);
    if (weaknesses.length) sentences.push(`Development areas include ${weaknesses.join(", ")}.`);
    if (distinctConclusions.length) sentences.push(`Overall, scouts describe ${distinctConclusions.join("; ")}.`);
    if (performanceGrades.length) {
      const low = Math.min(...performanceGrades);
      const high = Math.max(...performanceGrades);
      sentences.push(`Performance grades range from ${low} to ${high} out of 5.`);
    }
    if (potentialGrades.length) sentences.push(`Potential grades recorded include ${reportSummaryPhrases(potentialGrades, 6).join(", ")}.`);
    if (strengths.length || weaknesses.length || conclusions.length || performanceGrades.length || potentialGrades.length) return sentences.join(" ");
  }
  const existingSummary = ["Player Summary", "player_summary", "playerSummary", "AI Summary", "ai_summary", "Generated Summary", "background_summary", "Summary", "summary"]
    .map((key) => source[key])
    .find((value) => typeof value === "string" && value.trim());
  if (existingSummary) return existingSummary.trim();
  const name = source.Name || source.name || profile?.player || "This player";
  const age = ageFromDob(playerDobKeys.map((key) => source[key]).find((value) => value)) ??
    ageFromValue(source.Age ?? source.age);
  const nationality = source.Nationality || source.nationality;
  const position = source["Playing Position"] || source["Primary Position"] || source.Position || source.position || source.primary_position;
  const club = source.Club || source.club || source.Team || source.team || profile?.club;
  const league = source.League || source.league || source.Competition || source.competition;
  const minutesValue = source["Minutes Played"] ?? source["Minutes played"] ?? source.minutes_played ?? source.Minutes ?? source.minutes;
  const minutes = Number.isFinite(Number(minutesValue)) && String(minutesValue ?? "").trim() !== ""
    ? `${Math.round(Number(minutesValue)).toLocaleString()} minutes`
    : "";
  const identity = [age !== null ? `${age}-year-old` : "", position].filter(Boolean).join(" ");
  let summary = `${name}${identity ? ` is a ${identity}` : nationality ? ` is from ${nationality}` : ""}`;
  if (identity && nationality) summary += ` from ${nationality}`;
  if (club) summary += ` at ${club}`;
  summary += ".";
  if (league) summary += ` The player competes in ${league}.`;
  if (minutes) summary += ` The available data records ${minutes} played.`;
  return summary;
};
export default function ScoutingReportsPageFinal() {
  const nav = useNavigate();
  const location = useLocation();
  const { appState, updateAppState, user, profile: accountProfile, entitlement, workspaceEntitlement } = useAuth();
  const canUseFullTools = hasFullToolAccess(accountProfile, entitlement, workspaceEntitlement);
  const isIndependentTrialRequest = accountProfile?.workspace_type === "independent"
    && accountProfile?.requested_plan === "Independent Scout Free Trial";
  const reportViewStorageKey = `scoutingReportsView:${user?.id || user?.email || "guest"}`;
  const reportImportStorageKey = `scoutingReportImport:${user?.id || user?.email || "guest"}`;
  const openPlayerProfileStorageKey = `scoutingOpenPlayerProfile:${user?.id || user?.email || "guest"}`;
  const profileContentTabStorageKey = `scoutingProfileContentTab:${user?.id || user?.email || "guest"}`;
  const profilePlayerDraftStorageKey = `scoutingAddPlayerDraft:${user?.id || user?.email || "guest"}`;
  const readProfilePlayerDraft = () => {
    try { return JSON.parse(sessionStorage.getItem(profilePlayerDraftStorageKey) || "{}"); } catch { return {}; }
  };
  const [items, setItems] = useState(() => JSON.parse(localStorage.getItem("scoutingAssignments") || "[]"));
  const [tab, setTab] = useState(() => localStorage.getItem(`${reportViewStorageKey}:tab`) || sessionStorage.getItem("scoutingReportsTab") || "My Assignments");
  const [query, setQuery] = useState("");
  const [playerSearch, setPlayerSearch] = useState("");
  const [playerMatches, setPlayerMatches] = useState([]);
  const [profile, setProfile] = useState(() => {
    if (location.state?.resetScoutingReportsProfile) return null;
    const name = String(localStorage.getItem("scoutingProfilePlayer") || "").trim();
    const origin = localStorage.getItem("scoutingProfileOrigin") || "assignments";
    let savedProfile = null;
    try {
      savedProfile = JSON.parse(localStorage.getItem(openPlayerProfileStorageKey) || sessionStorage.getItem(openPlayerProfileStorageKey) || "null");
    } catch {}
    if (name) {
      if (savedProfile?.profile?.player && normalizePlayerName(savedProfile.profile.player) === normalizePlayerName(name)) return savedProfile.profile;
      if (origin === "scout-report-page") {
        try {
          const playerKey = `scoutReportSelectedPlayer:${user?.id || "anonymous"}`;
          const savedPlayer = JSON.parse(localStorage.getItem(playerKey) || sessionStorage.getItem("scoutReportSelectedPlayer") || "null");
          if (savedPlayer && normalizePlayerName(savedPlayer.player || savedPlayer.Name || savedPlayer["Player Name"]) === normalizePlayerName(name)) return { ...savedPlayer, player: name };
        } catch {}
      }
      try {
        const assignments = JSON.parse(localStorage.getItem("scoutingAssignments") || "[]");
        const assignment = assignments.find((item) => normalizePlayerName(item.player) === normalizePlayerName(name));
        if (assignment) return assignment;
      } catch {}
      return { player: name };
    }
    if (savedProfile?.profile?.player) {
      if (savedProfile.origin) localStorage.setItem("scoutingProfileOrigin", savedProfile.origin);
      return savedProfile.profile;
    }
    return null;
  });
  useEffect(() => {
    try {
      if (profile?.player) {
        const savedProfile = JSON.stringify({
          profile,
          origin: localStorage.getItem("scoutingProfileOrigin") || "assignments",
        });
        sessionStorage.setItem(openPlayerProfileStorageKey, savedProfile);
        localStorage.setItem(openPlayerProfileStorageKey, savedProfile);
      } else {
        sessionStorage.removeItem(openPlayerProfileStorageKey);
        localStorage.removeItem(openPlayerProfileStorageKey);
      }
    } catch {}
  }, [profile, openPlayerProfileStorageKey]);
  useEffect(() => {
    if (!location.state?.resetScoutingReportsProfile) return;
    setProfile(null);
    setActive(null);
    setProfileReturnReport(null);
    setDashboardView("reports");
    try {
      localStorage.removeItem(openPlayerProfileStorageKey);
      sessionStorage.removeItem(openPlayerProfileStorageKey);
      localStorage.removeItem("scoutingProfilePlayer");
      localStorage.removeItem("scoutingProfileOrigin");
      localStorage.removeItem("scoutingProfileReturnPath");
      sessionStorage.removeItem("scoutingActiveReport");
    } catch {}
    nav("/scouting-reports", { replace: true, state: null });
  }, [location.state, nav, openPlayerProfileStorageKey]);
  const [active, setActive] = useState(() => {
    try {
      const saved = JSON.parse(sessionStorage.getItem("scoutingActiveReport") || "null");
      return saved?.active ? { ...saved.active, report: saved.report || saved.active.report || null } : null;
    } catch { return null; }
  });
  const [profileReturnReport, setProfileReturnReport] = useState(null);
  const generatedReportStorageKey = `scoutpro-generated-player-report:${user?.id || "anonymous"}`;
  const [generatedPlayerReportData, setGeneratedPlayerReportData] = useState(() => {
    try { return JSON.parse(localStorage.getItem(generatedReportStorageKey) || "null"); } catch { return null; }
  });
  const [generatedPlayerReportOpen, setGeneratedPlayerReportOpen] = useState(() => localStorage.getItem(`${generatedReportStorageKey}:open`) === "true");
  const [generatedReportChartBuilderOpen, setGeneratedReportChartBuilderOpen] = useState(false);
  const [generatedPdfExporting, setGeneratedPdfExporting] = useState(false);
  const [generatedPdfExportError, setGeneratedPdfExportError] = useState("");
  const generatedReportWorkspaceKey = `scoutpro-generated-report-workspace:${user?.id || "anonymous"}`;
  const [generatedReportSidebarOpen, setGeneratedReportSidebarOpen] = useState(false);
  const [generatedReportSidebarTab, setGeneratedReportSidebarTab] = useState("edit");
  const [generatedReportTheme, setGeneratedReportTheme] = useState(() => {
    try { return { accent: "#193b6a", page: "#ffffff", ink: "#17243b", highlight: "#168da2", ...(JSON.parse(localStorage.getItem(generatedReportWorkspaceKey) || "{}").theme || {}) }; } catch { return { accent: "#193b6a", page: "#ffffff", ink: "#17243b", highlight: "#168da2" }; }
  });
  const [generatedReportBrandClub, setGeneratedReportBrandClub] = useState(() => {
    try { return JSON.parse(localStorage.getItem(generatedReportWorkspaceKey) || "{}").brandClub || ""; } catch { return ""; }
  });
  const [generatedReportFavoriteTeams, setGeneratedReportFavoriteTeams] = useState(() => {
    try { return JSON.parse(localStorage.getItem(generatedReportWorkspaceKey) || "{}").favoriteTeams || []; } catch { return []; }
  });
  const [generatedReportDatabaseTeams, setGeneratedReportDatabaseTeams] = useState([]);
  const [generatedReportDatabaseTeamsQuery, setGeneratedReportDatabaseTeamsQuery] = useState("");
  const [generatedReportDatabaseTeamsLoading, setGeneratedReportDatabaseTeamsLoading] = useState(false);
  const [generatedReportTemplates, setGeneratedReportTemplates] = useState(() => {
    try { return JSON.parse(localStorage.getItem(generatedReportWorkspaceKey) || "{}").templates || []; } catch { return []; }
  });
  const [generatedReportArchive, setGeneratedReportArchive] = useState(() => {
    try { return JSON.parse(localStorage.getItem(generatedReportWorkspaceKey) || "{}").reports || []; } catch { return []; }
  });
  const [generatedReportTemplateName, setGeneratedReportTemplateName] = useState("");
  const [generatedReportTeamSearch, setGeneratedReportTeamSearch] = useState("");
  const generatedReportTeamSelectionRef = useRef(0);
  const [generatedReportSummaryDraft, setGeneratedReportSummaryDraft] = useState("");
  const [generatedReportStrengthsDraft, setGeneratedReportStrengthsDraft] = useState([]);
  const [generatedReportWeaknessesDraft, setGeneratedReportWeaknessesDraft] = useState([]);
  const [generatedReportOpportunitiesDraft, setGeneratedReportOpportunitiesDraft] = useState([]);
  const [generatedReportThreatsDraft, setGeneratedReportThreatsDraft] = useState([]);
  const [generatedReportOverviewDraft, setGeneratedReportOverviewDraft] = useState({});
  const [generatedReportDossierSearch, setGeneratedReportDossierSearch] = useState("");
  const [generatedReportCloudDossiers, setGeneratedReportCloudDossiers] = useState([]);
  const [generatedReportEditsKey, setGeneratedReportEditsKey] = useState("");
  useEffect(() => {
    if (!generatedPlayerReportOpen || !user?.id) return undefined;
    let active = true;
    (async () => {
      const { data, error } = await supabase.from("user_app_state").select("playerSummaries").eq("user_id", user.id).maybeSingle();
      if (active && !error) {
        const dossiers = data?.playerSummaries?.__visualReportDossiers;
        setGeneratedReportCloudDossiers(Array.isArray(dossiers) ? dossiers : []);
      }
    })().catch((error) => console.error("Could not load saved player dossiers", error));
    return () => { active = false; };
  }, [generatedPlayerReportOpen, user?.id]);
  useEffect(() => {
    const query = generatedReportTeamSearch.trim();
    if (query.length < 2) {
      setGeneratedReportDatabaseTeams([]);
      setGeneratedReportDatabaseTeamsQuery(query);
      setGeneratedReportDatabaseTeamsLoading(false);
      return undefined;
    }
    let active = true;
    const timer = setTimeout(async () => {
      setGeneratedReportDatabaseTeamsLoading(true);
      const fields = ["Team", "team", "club", "Club", "team_name", "club_name"];
      try {
        for (const field of fields) {
          const values = [];
          let offset = 0;
          let failed = false;
          while (active) {
            const { data, error } = await supabase.from("players").select(field).ilike(field, `%${query}%`).range(offset, offset + 499);
            if (error) { failed = true; break; }
            values.push(...(data || []).map((row) => row[field]));
            if (!data || data.length < 500) break;
            offset += 500;
          }
          if (!active) return;
          if (!failed) {
            setGeneratedReportDatabaseTeams([...new Set(values.map((value) => String(value || "").trim()).filter(Boolean))].sort((a, b) => a.localeCompare(b)));
            setGeneratedReportDatabaseTeamsQuery(query);
            return;
          }
        }
        if (active) {
          setGeneratedReportDatabaseTeams([]);
          setGeneratedReportDatabaseTeamsQuery(query);
        }
      } catch (error) {
        if (active) {
          setGeneratedReportDatabaseTeams([]);
          setGeneratedReportDatabaseTeamsQuery(query);
          console.error("Could not search player database clubs", error);
        }
      } finally {
        if (active) setGeneratedReportDatabaseTeamsLoading(false);
      }
    }, 250);
    return () => { active = false; clearTimeout(timer); };
  }, [generatedReportTeamSearch]);
  useEffect(() => {
    if (!generatedPlayerReportData) return;
    const editKey = String(generatedPlayerReportData.player || "");
    if (generatedReportEditsKey === editKey) return;
    const sections = generatedPlayerReportData.sections || {};
    const toBullets = (value) => String(value || "").split(/\n|\s*;\s*/).map((item) => item.replace(/^[-•\s]+/, "").trim()).filter(Boolean);
    setGeneratedReportSummaryDraft(generatedPlayerReportData.summary || "");
    setGeneratedReportStrengthsDraft(toBullets(sections.strengths));
    setGeneratedReportWeaknessesDraft(toBullets(sections.weaknesses));
    setGeneratedReportOpportunitiesDraft(toBullets(sections.opportunities));
    setGeneratedReportThreatsDraft(toBullets(sections.threats));
    setGeneratedReportOverviewDraft(generatedPlayerReportData.overview || {});
    setGeneratedReportEditsKey(editKey);
  }, [generatedPlayerReportData, generatedReportEditsKey]);
  useEffect(() => {
    if (!generatedPlayerReportData) return;
    try {
      localStorage.setItem(generatedReportStorageKey, JSON.stringify({ ...generatedPlayerReportData, summary: generatedReportSummaryDraft, overview: generatedReportOverviewDraft, sections: { ...(generatedPlayerReportData.sections || {}), strengths: generatedReportStrengthsDraft.join("\n"), weaknesses: generatedReportWeaknessesDraft.join("\n"), opportunities: generatedReportOpportunitiesDraft.join("\n"), threats: generatedReportThreatsDraft.join("\n") } }));
      localStorage.setItem(`${generatedReportStorageKey}:open`, generatedPlayerReportOpen ? "true" : "false");
    } catch {}
  }, [generatedPlayerReportData, generatedPlayerReportOpen, generatedReportSummaryDraft, generatedReportStrengthsDraft, generatedReportWeaknessesDraft, generatedReportOpportunitiesDraft, generatedReportThreatsDraft, generatedReportOverviewDraft, generatedReportStorageKey]);
  useEffect(() => {
    try { localStorage.setItem(generatedReportWorkspaceKey, JSON.stringify({ theme: generatedReportTheme, brandClub: generatedReportBrandClub, favoriteTeams: generatedReportFavoriteTeams, templates: generatedReportTemplates, reports: generatedReportArchive })); } catch {}
  }, [generatedReportWorkspaceKey, generatedReportTheme, generatedReportBrandClub, generatedReportFavoriteTeams, generatedReportTemplates, generatedReportArchive]);
  const [profileContentTab, setProfileContentTab] = useState(() => {
    const savedTab = localStorage.getItem(profileContentTabStorageKey) || sessionStorage.getItem(profileContentTabStorageKey) || sessionStorage.getItem("scoutingProfileContentTab");
    return savedTab === "summary" ? "summary" : "reports";
  });
  const [sharedReports, setSharedReports] = useState([]);
  const [sharedAssignments, setSharedAssignments] = useState([]);
  const [deletedSharedAssignmentIds, setDeletedSharedAssignmentIds] = useState([]);
  const [sharedAssignmentsLoaded, setSharedAssignmentsLoaded] = useState(false);
  const [accountEntitlement, setAccountEntitlement] = useState(null);
  const currentAccountEntitlement = entitlement || accountEntitlement;
  const isIndependentTrialAccount = isIndependentTrialRequest
    && (!currentAccountEntitlement || currentAccountEntitlement.plan_code === "independent_trial");
  const [deleteError, setDeleteError] = useState("");
  const [playerData, setPlayerData] = useState(null);
  const [playerDataLoading, setPlayerDataLoading] = useState(false);
  const [playerDataError, setPlayerDataError] = useState("");
  const [addingProfilePlayer, setAddingProfilePlayer] = useState(false);
  const [profilePlayerFormOpen, setProfilePlayerFormOpen] = useState(() => Boolean(readProfilePlayerDraft().open));
  const [missingPlayerDob, setMissingPlayerDob] = useState(() => readProfilePlayerDraft().dob || "");
  const [missingPlayerNationality, setMissingPlayerNationality] = useState(() => readProfilePlayerDraft().nationality || "");
  const [missingPlayerFoot, setMissingPlayerFoot] = useState(() => readProfilePlayerDraft().foot || "");
  const [profilePlayerSaveMessage, setProfilePlayerSaveMessage] = useState(() => readProfilePlayerDraft().message || "");
  const [ageDate, setAgeDate] = useState(() => new Date());
  const [summaryDraft, setSummaryDraft] = useState("");
  const [summaryEditing, setSummaryEditing] = useState(false);
  const [photoUploading, setPhotoUploading] = useState(false);
  const [photoStatus, setPhotoStatus] = useState("");
  const [noteUploadStatus, setNoteUploadStatus] = useState("");
  const [profileQuery, setProfileQuery] = useState(() => sessionStorage.getItem("profileCheckerQuery") || "");
  const [profileResults, setProfileResults] = useState([]);
  const [profilePlayerDirectory, setProfilePlayerDirectory] = useState({});
  const [dashboardView, setDashboardView] = useState(() => localStorage.getItem(`${reportViewStorageKey}:view`) || sessionStorage.getItem("scoutingDashboardView") || "reports");
  const [reportImportOpen, setReportImportOpen] = useState(() => sessionStorage.getItem(`${reportImportStorageKey}:open`) === "true");
  const [importNotice, setImportNotice] = useState("");
  const [actionsMenuOpen, setActionsMenuOpen] = useState(false);
  const [visualDesignerOpen, setVisualDesignerOpen] = useState(false);
  const actionsMenuRef = useRef(null);
  useEffect(() => {
    let activeRequest = true;
    if (!user?.id) { setAccountEntitlement(null); return undefined; }
    supabase.from("account_entitlements").select("plan_code,status,trial_started_at,trial_ends_at,trial_report_limit,published_reports_used")
      .eq("user_id", user.id).maybeSingle()
      .then(({ data, error }) => {
        if (!activeRequest) return;
        if (error) {
          // Existing club accounts continue to work until the trial migration is installed.
          if (!/account_entitlements|schema cache|does not exist/i.test(error.message || "")) console.error("Could not load plan status", error);
          setAccountEntitlement(null);
        } else setAccountEntitlement(data || null);
      });
    return () => { activeRequest = false; };
  }, [user?.id]);
  useEffect(() => {
    localStorage.setItem(profileContentTabStorageKey, profileContentTab);
    sessionStorage.setItem(profileContentTabStorageKey, profileContentTab);
  }, [profileContentTab, profileContentTabStorageKey]);
  useEffect(() => {
    try {
      sessionStorage.setItem(profilePlayerDraftStorageKey, JSON.stringify({ open: profilePlayerFormOpen, dob: missingPlayerDob, nationality: missingPlayerNationality, foot: missingPlayerFoot, message: profilePlayerSaveMessage }));
    } catch {}
  }, [profilePlayerDraftStorageKey, profilePlayerFormOpen, missingPlayerDob, missingPlayerNationality, missingPlayerFoot, profilePlayerSaveMessage]);
  useEffect(() => {
    if (!profile?.player) return undefined;
    const scrollKey = `${openPlayerProfileStorageKey}:scroll`;
    const restoreScroll = () => {
      const savedPosition = Number(sessionStorage.getItem(scrollKey));
      if (Number.isFinite(savedPosition) && savedPosition > 0) window.scrollTo(0, savedPosition);
    };
    const saveScroll = () => sessionStorage.setItem(scrollKey, String(window.scrollY));
    const frame = window.requestAnimationFrame(restoreScroll);
    window.addEventListener("scroll", saveScroll, { passive: true });
    window.addEventListener("pagehide", saveScroll);
    return () => {
      window.cancelAnimationFrame(frame);
      saveScroll();
      window.removeEventListener("scroll", saveScroll);
      window.removeEventListener("pagehide", saveScroll);
    };
  }, [profile?.player, openPlayerProfileStorageKey]);
  const [profileFilters, setProfileFilters] = useState(readProfileCheckerFilters);
  const profileFiltersActive = Object.entries(profileFilters).some(([key, value]) => ["performance", "potential"].includes(key) ? value.length > 0 : Boolean(value));
  const summaryKey = String(playerData?.id || playerData?.player_id || profile?.playerId || normalizePlayerName(profile?.player));
  const savedPlayerSummary = appState?.playerSummaries?.[summaryKey];
  const summaryReports = [...new Map([
    ...items.filter((item) => item.player === profile?.player && String(item.status || "").toLowerCase() === "published"),
    ...sharedReports.filter((item) => item.player === profile?.player && String(item.status || "Published").toLowerCase() === "published"),
  ].map((item) => [String(item.assignment_id || item.id || `${item.player}-${item.completed_at || item.date || ""}`), item])).values()];
  const reportSectionDefinitions = [
    ["In Possession", "inPossession"],
    ["Out of Possession", "outPossession"],
    ["Physical", "physical"],
    ["On-Pitch Behaviour", "behaviour"],
    ["Strengths", "strengths"],
    ["Weaknesses", "weaknesses"],
    ["Conclusions", "conclusion"],
    ["Reasons Why", "reasons"],
  ];
  const profileSummarySections = reportSectionDefinitions.map(([title, key]) => ({
    title,
    key,
    summary: summarizeReportSection(summaryReports.map((item) => (item.report || item)[key])),
  }));
  const profileGradeRows = summaryReports.map((item) => {
    const report = item.report || item;
    const performanceValue = Number.parseFloat(String(report.performance ?? item.performance ?? "").match(/[1-5](?:\.\d+)?/)?.[0]);
    const potentialValue = String(report.potential ?? item.potential ?? "").match(/(?:^|\b)([A-F])(?:\b|$)/i)?.[1]?.toUpperCase() || "";
    return { performance: performanceValue >= 1 && performanceValue <= 5 ? performanceValue : null, potential: potentialValue };
  });
  const performanceGrades = profileGradeRows.map((row) => row.performance).filter(Number.isFinite);
  const averagePerformance = performanceGrades.length ? performanceGrades.reduce((sum, value) => sum + value, 0) / performanceGrades.length : null;
  const potentialGradeCounts = profileGradeRows.reduce((counts, row) => {
    if (row.potential) counts[row.potential] = (counts[row.potential] || 0) + 1;
    return counts;
  }, {});
  const commonPotentialGrade = Object.entries(potentialGradeCounts).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))[0];
  const gradeMatrix = "ABCDEF".split("").map((grade) => ({
    grade,
    counts: [1, 2, 3, 4, 5].map((performance) => profileGradeRows.filter((row) => row.potential === grade && row.performance === performance).length),
  }));
  const contradictionTraits = [
    { trait: "Directness in 1v1s", positive: /\b(?:is |remains |very )?direct in (?:1\s*v\s*1s?|one[- ]v[- ]one(?: situations?)?)\b|\b(?:direct|positive) when (?:taking on|attacking) (?:his )?(?:man|defender)\b|\b(?:regularly )?(?:takes on|beats) (?:his )?(?:man|defender)s?\b/i, negative: /\b(?:not|isn['’]?t|is not|rarely|reluctant to|struggles? to|fails? to|doesn['’]?t|does not)\b.{0,45}\b(?:direct|take on|beat|dribble|attack)\b|\bindirect in (?:1\s*v\s*1s?|one[- ]v[- ]one)\b|\b(?:poor|ineffective|weak) in (?:1\s*v\s*1s?|one[- ]v[- ]one)\b/i },
    { trait: "First touch and ball control", positive: /\b(?:good|assured|clean|secure|excellent|confident|reliable)\b.{0,35}\b(?:first touch|touch|ball control|control|receiv\w*)\b|\b(?:first touch|touch|ball control|control|receiv\w*)\b.{0,35}\b(?:good|assured|clean|secure|excellent|confident|reliable)\b/i, negative: /\b(?:erratic|loose|poor|heavy|inconsistent|weak|unreliable)\b.{0,35}\b(?:first touch|touch|ball control|control|receiv\w*)\b|\b(?:first touch|touch|ball control|control)\b.{0,35}\b(?:erratic|loose|poor|heavy|inconsistent|weak|unreliable)\b/i },
    { trait: "Possession security", positive: /\b(?:secure|assured|keeps?|retains?|protects?)\b.{0,35}\b(?:possession|the ball|under pressure)\b|\b(?:keeps?|retains?|protects?) possession\b/i, negative: /\b(?:loose|careless|erratic|gives? away|loses?|turns? over)\b.{0,35}\b(?:possession|the ball|touches?)\b|\b(?:poor|weak) ball retention\b/i },
    { trait: "Technical ability", positive: /\b(?:technically good|good technique|quality (?:on the ball|in his actions)|technically gifted|excellent technical ability)\b/i, negative: /\b(?:not outstanding|not the specialist technically|average in tight situations|technically limited|poor technique|lacks? technical quality)\b/i },
    { trait: "Attacking impact", positive: /\b(?:always a threat|constant threat|decisive|match[- ]winning|productive|has (?:a )?good influence|influential|creates? (?:danger|chances)|generates? attacking danger|caus(?:e|es|ed) problems)\b/i, negative: /\b(?:not great influence|no particular impact|little impact|limited influence|could not generate attacking danger|doesn['’]?t generate (?:attacking )?danger|needs? to influence (?:the )?game more|not a threat|rarely influences?)\b/i },
    { trait: "Mobility and movement", positive: /\b(?:good|excellent|strong) mobility\b|\bmobile between lines\b|\bmobility to cover ground\b|\b(?:good|intelligent) movement between lines\b/i, negative: /\b(?:not great|poor|limited|lacks?) mobility\b|\bnot mobile\b|\b(?:poor|limited) movement between lines\b|\bstationary between lines\b/i },
    { trait: "Consistency and end product", positive: /\b(?:consistent|clinical|decisive|productive with (?:the )?(?:few )?chances|consistent end product)\b/i, negative: /\b(?:inconsistent|not clinical enough|lacks? consistency|inconsistent participation|inconsistent end product)\b/i },
    { trait: "Pace", positive: /\b(?:quick|fast|explosive pace|good pace|excellent acceleration)\b/i, negative: /\b(?:slow|lacks? pace|poor acceleration|not quick enough)\b/i },
    { trait: "Work rate and pressing", positive: /\b(?:works? hard|high work rate|good work rate|presses? with intent|energetic pressing|hard working)\b/i, negative: /\b(?:doesn['’]?t work hard|low work rate|poor work rate|reluctant to press|doesn['’]?t press|lacks? effort)\b/i },
    { trait: "Decision-making", positive: /\b(?:good|strong|smart|excellent) decision[- ]making\b|\bmakes? (?:good|smart|strong) decisions\b/i, negative: /\b(?:poor|rash|questionable|inconsistent) decision[- ]making\b|\bneeds? to make better decisions\b|\bdecision[- ]making can improve\b/i },
    { trait: "Defensive duels", positive: /\b(?:strong|dominant|wins?)\b.{0,25}\b(?:defensive )?duels?\b|\bstrong in (?:the )?(?:tackle|challenge)s?\b/i, negative: /\b(?:weak|poor|loses?)\b.{0,25}\b(?:defensive )?duels?\b|\b(?:rash|poor) in (?:the )?(?:tackle|challenge)s?\b/i },
  ];
  const contradictionClaims = [];
  summaryReports.forEach((item, reportIndex) => {
    const report = item.report || item;
    const fields = ["inPossession", "outPossession", "physical", "behaviour", "strengths", "weaknesses", "conclusion", "reasons"];
    fields.forEach((field) => {
      const raw = report[field];
      const chunks = (Array.isArray(raw) ? raw : [raw]).flatMap((value) => String(value || "")
        .replace(/([.!?])\s+/g, "$1\n")
        .replace(/\s+(although|however|while|but|yet|though)\s+/gi, "\n")
        .split(/[\n•]+/));
      chunks.map((text) => text.replace(/^\s*(?:[-*]\s*|\d+[.)]\s*)/, "").trim()).filter(Boolean).forEach((text) => {
        contradictionTraits.forEach(({ trait, positive: positivePattern, negative: negativePattern }) => {
          const negative = negativePattern.test(text);
          const positive = positivePattern.test(text) && !negative;
          if (positive !== negative) contradictionClaims.push({ trait, sentiment: positive ? "positive" : "negative", text, reportIndex });
        });
      });
    });
  });
  const contradictions = contradictionTraits.map(({ trait }) => {
    const claims = contradictionClaims.filter((claim) => claim.trait === trait);
    const positive = [...new Map(claims.filter((claim) => claim.sentiment === "positive").map((claim) => [claim.text.toLowerCase(), claim])).values()];
    const negative = [...new Map(claims.filter((claim) => claim.sentiment === "negative").map((claim) => [claim.text.toLowerCase(), claim])).values()];
    const hasCrossReportConflict = positive.some((good) => negative.some((concern) => good.reportIndex !== concern.reportIndex));
    return hasCrossReportConflict ? {
      trait,
      positive: positive.slice(0, 3).map((claim) => claim.text.replace(/[.!?]+$/, "")),
      negative: negative.slice(0, 3).map((claim) => claim.text.replace(/[.!?]+$/, "")),
    } : null;
  }).filter(Boolean);
  const generatedPlayerSummary = playerSummaryText(playerData, profile, summaryReports);
  const shownPlayerSummary = typeof savedPlayerSummary === "string" ? savedPlayerSummary : generatedPlayerSummary;
  useEffect(() => {
    setSummaryDraft(shownPlayerSummary);
    setSummaryEditing(false);
  }, [summaryKey, playerData, savedPlayerSummary, shownPlayerSummary]);
  useEffect(() => {
    localStorage.setItem(`${reportViewStorageKey}:view`, dashboardView);
    sessionStorage.setItem("scoutingDashboardView", dashboardView);
  }, [dashboardView, reportViewStorageKey]);
  useEffect(() => {
    localStorage.setItem(`${reportViewStorageKey}:tab`, tab);
    sessionStorage.setItem("scoutingReportsTab", tab);
  }, [tab, reportViewStorageKey]);
  useEffect(() => {
    sessionStorage.setItem(`${reportImportStorageKey}:open`, String(reportImportOpen));
  }, [reportImportOpen, reportImportStorageKey]);
  useEffect(() => {
    if (!actionsMenuOpen) return undefined;
    const closeOnOutsideClick = (event) => {
      if (!actionsMenuRef.current?.contains(event.target)) setActionsMenuOpen(false);
    };
    const closeOnEscape = (event) => {
      if (event.key === "Escape") setActionsMenuOpen(false);
    };
    document.addEventListener("mousedown", closeOnOutsideClick);
    document.addEventListener("keydown", closeOnEscape);
    return () => {
      document.removeEventListener("mousedown", closeOnOutsideClick);
      document.removeEventListener("keydown", closeOnEscape);
    };
  }, [actionsMenuOpen]);
  useEffect(() => { sessionStorage.setItem("profileCheckerFilters", JSON.stringify(profileFilters)); }, [profileFilters]);
  useEffect(() => { sessionStorage.setItem("profileCheckerQuery", profileQuery); }, [profileQuery]);
  useEffect(() => {
    const now = new Date();
    const nextMidnight = new Date(now.getFullYear(), now.getMonth(), now.getDate() + 1, 0, 0, 1);
    const timer = setTimeout(() => setAgeDate(new Date()), nextMidnight.getTime() - now.getTime());
    return () => clearTimeout(timer);
  }, [ageDate]);
  useEffect(() => {
    const selectedPlayer = profile || active;
    if (!selectedPlayer?.player) {
      setPlayerData(null);
      setPlayerDataLoading(false);
      setPlayerDataError("");
      return;
    }
    let cancelled = false;
    const loadMatchedPlayer = async () => {
      setPlayerData(null);
      setPlayerDataLoading(true);
      setPlayerDataError("");
      const playerId = selectedPlayer.playerId || selectedPlayer.player_id || selectedPlayer["Player Id"];
      const expectedClub = selectedPlayer.player_club || selectedPlayer.playerClub || selectedPlayer.club || selectedPlayer.Club || selectedPlayer.team || selectedPlayer.Team;
      let directRow = null;
      if (playerId !== undefined && playerId !== null && String(playerId).trim()) {
        const { data } = await supabase.from("players").select("*").eq("id", playerId).limit(2);
        const match = (data || []).find((row) => playerNameMatchScore(selectedPlayer.player, row.Name || row.name || row.player_name || row.player) > 0);
        if (match) directRow = match;
      }
      if (directRow) {
        if (!cancelled) {
          setPlayerData(directRow);
          setPlayerDataLoading(false);
        }
        return;
      }

      let lastQueryError = null;
      const queryMatchingPlayers = async (pattern, limit) => {
        let successfulQuery = false;
        for (const column of ["Name", "name", "player_name", "player"]) {
          const { data, error } = await supabase.from("players").select("*").ilike(column, pattern).limit(limit);
          if (error) {
            lastQueryError = error;
            continue;
          }
          successfulQuery = true;
          const matches = (data || []).filter((row) => playerNameMatchScore(selectedPlayer.player, row.Name || row.name || row.player_name || row.player) > 0);
          if (matches.length) return { rows: matches, error: null };
        }
        return { rows: [], error: successfulQuery ? null : lastQueryError };
      };

      let { rows, error } = await queryMatchingPlayers(selectedPlayer.player, 100);
      if (!rows.length) {
        const lastName = normalizePlayerName(selectedPlayer.player).split(" ").filter(Boolean).at(-1);
        if (lastName && lastName.length > 1) {
          const fallback = await queryMatchingPlayers(`%${lastName}%`, 100);
          rows = fallback.rows;
          error = fallback.error;
        }
      }
      const matchedRecord = choosePlayerRecord(rows, selectedPlayer.player, expectedClub);
      if (!cancelled) {
        setPlayerData(matchedRecord);
        setPlayerDataError(error?.message || (!matchedRecord && rows.length > 1
          ? "Several database records match this name, but none could be selected confidently. Check the player’s name and club in the player database."
          : ""));
        setPlayerDataLoading(false);
      }
    };
    loadMatchedPlayer().catch((error) => {
      if (!cancelled) {
        setPlayerData(null);
        setPlayerDataError(error?.message || "Could not load this player from the database.");
        setPlayerDataLoading(false);
      }
    });
    return () => { cancelled = true; };
  }, [profile, active]);
  const uploadProfilePhoto = async (event) => {
    const file = event.target.files?.[0];
    if (!file || !profile?.player) return;
    const filename = photoSlug(profile.player, true);
    const path = `player-photos/${filename}.png`;
    try {
      setPhotoUploading(true); setPhotoStatus("Removing background…");
      const processedFile = await removeBackground(file);
      const focusedFile = await focusPlayerCutout(processedFile);
      setPhotoStatus("Uploading cutout…");
      const { error: uploadError } = await supabase.storage.from("player-photos").upload(path, focusedFile, { upsert: true, contentType: "image/png" });
      if (uploadError) throw uploadError;
      const { data: publicData } = supabase.storage.from("player-photos").getPublicUrl(path);
      const publicUrl = `${publicData.publicUrl}?v=${Date.now()}`;
      const id = playerData?.id || playerData?.player_id;
      if (!id) throw new Error("Add this player to the master database before updating their photo.");
      const { data: updatedPlayers, error: updateError } = await supabase.rpc("update_player_photo", {
        p_player_id: String(id),
        p_photo_url: publicUrl,
      });
      if (updateError) throw new Error(`The image uploaded, but the player record could not be updated: ${updateError.message}`);
      if (!Number(updatedPlayers)) throw new Error("The image uploaded, but no matching player record was found in the master database.");
      setPlayerData((current) => ({ ...(current || {}), Photo: publicUrl, photo_updated_at: Date.now() }));
      setPhotoStatus("Photo updated");
    } catch (error) {
      const message = error?.message || "Please try again";
      setPhotoStatus(message.toLowerCase().includes("row-level security") ? "Upload blocked by Supabase permissions. Run the included player-photo policy SQL, then try again." : `Upload failed: ${message}`);
    } finally { setPhotoUploading(false); event.target.value = ""; }
  };
  const [report, setReport] = useState(() => {
    try { return JSON.parse(sessionStorage.getItem("scoutingActiveReport") || "null")?.report || empty; } catch { return empty; }
  });
  const [publishError, setPublishError] = useState("");
  const [editing, setEditing] = useState(false);
  useEffect(() => {
    if (!active) return;
    // Restore the report and its permissions together after a tab switch or refresh.
    setEditing(active.status !== "Published" && assignmentBelongsToScout(active, user, accountProfile));
  }, [active, user, accountProfile]);
  useEffect(() => {
    if (active) sessionStorage.setItem("scoutingActiveReport", JSON.stringify({ active, report }));
  }, [active, report]);
  const publishedAssignmentIds = useMemo(
    () => new Set(sharedReports.map((x) => String(x.assignment_id || x.id))),
    [sharedReports],
  );
  useEffect(() => {
    // Keep the local bootstrap list visible until the cloud state has loaded.
    // Otherwise the first null appState render can briefly (or permanently,
    // after a quick navigation) replace a newly-created assignment with [].
    if (!appState) return;
    const localAssignments = Array.isArray(appState.assignments) ? appState.assignments : [];
    const combined = [...localAssignments, ...sharedAssignments]
      .filter((assignment) => String(assignment?.status || "").toLowerCase() !== "published")
      .filter((assignment) => !publishedAssignmentIds.has(String(assignment?.id)));
    setItems([...new Map(combined.map((assignment) => [String(assignment.id), assignment])).values()]);
  }, [appState, sharedAssignments, publishedAssignmentIds]);
  useEffect(() => {
    if (!user || !accountProfile?.club) return;
    setSharedAssignmentsLoaded(false);
    if (isIndependentTrialAccount) {
      setSharedAssignments([]);
      setDeletedSharedAssignmentIds([]);
      setSharedAssignmentsLoaded(true);
      return;
    }
    supabase
      .from("club_assignments")
      .select("id, assigned_to, created_by, assignment, status, deleted_at")
      .eq("club", accountProfile.club)
      .then(({ data, error }) => {
        if (error) {
          console.error("Could not load shared assignments", error);
          return;
        }
        const rows = data || [];
        setDeletedSharedAssignmentIds(rows.filter((row) => row.deleted_at).map((row) => String(row.id)));
        const loadedAssignments = rows.filter((row) => !row.deleted_at).map((row) => ({
          ...(row.assignment || {}),
          id: row.assignment?.id || row.id,
          sharedAssignmentId: row.id,
          scoutId: row.assigned_to || row.assignment?.scoutId,
          createdById: row.created_by || row.assignment?.createdById,
          status: row.status || row.assignment?.status || "Not Started",
        }));
        setSharedAssignments([...new Map(loadedAssignments.map((assignment) => [String(assignment.sharedAssignmentId || assignment.id), assignment])).values()]);
        setSharedAssignmentsLoaded(true);
      });
  }, [user, accountProfile?.club, isIndependentTrialAccount]);
  useEffect(() => {
    if (!appState || !sharedAssignmentsLoaded || !deletedSharedAssignmentIds.length) return;
    const deletedIds = new Set(deletedSharedAssignmentIds);
    const currentAssignments = Array.isArray(appState.assignments) ? appState.assignments : [];
    const remainingAssignments = currentAssignments.filter((assignment) =>
      ![assignment?.id, assignment?.assignment_id, assignment?.sharedAssignmentId]
        .some((id) => id !== undefined && id !== null && deletedIds.has(String(id))),
    );
    if (remainingAssignments.length !== currentAssignments.length) {
      updateAppState({ ...appState, assignments: remainingAssignments });
      setItems((current) => current.filter((assignment) =>
        ![assignment?.id, assignment?.assignment_id, assignment?.sharedAssignmentId]
          .some((id) => id !== undefined && id !== null && deletedIds.has(String(id))),
      ));
      setSharedAssignments((current) => current.filter((assignment) => !deletedIds.has(String(assignment.sharedAssignmentId || assignment.id))));
      try {
        const saved = JSON.parse(sessionStorage.getItem("scoutingActiveReport") || "null");
        if (saved?.active && deletedIds.has(String(saved.active.sharedAssignmentId || saved.active.id))) {
          sessionStorage.removeItem("scoutingActiveReport");
          setActive(null);
        }
      } catch {}
    }
  }, [appState, sharedAssignmentsLoaded, deletedSharedAssignmentIds, updateAppState]);
  useEffect(() => {
    if (!user || !accountProfile?.club) return;
    let reportQuery = supabase.from("club_reports").select("*").eq("club", accountProfile.club).eq("status", "Published");
    if (isIndependentTrialAccount) reportQuery = reportQuery.eq("author_id", user.id);
    reportQuery.then(({ data, error }) => {
      if (error) console.error("Could not load club reports", error);
      const published = (data || []).map((item) => {
        if (storedFixtures(item).length) return item;
        const fixtures = originalFixturesFor(item);
        if (!fixtures.length) return item;
        const fixtureDates = fixtures.map((fixture) => fixture.date);
        const report = { ...(item.report || {}), __fixtures: fixtures, __fixtureDates: fixtureDates };
        const reportId = item.id || item.assignment_id;
        if (reportId !== undefined && reportId !== null) {
          supabase.from("club_reports").update({ report, fixture_summary: "Multiple" }).eq("id", reportId)
            .then(({ error: repairError }) => { if (repairError) console.error("Could not restore the original report fixtures", repairError); });
          supabase.from("club_assignments").select("assignment").eq("club", accountProfile.club).eq("id", reportId).limit(1)
            .then(({ data: assignmentRows, error: assignmentReadError }) => {
              const assignment = assignmentRows?.[0]?.assignment;
              if (assignmentReadError || !assignment) return;
              const restoredAssignment = {
                ...assignment,
                games: fixtures,
                fixtureDates,
                game: "Multiple",
                report: { ...(assignment.report || {}), __fixtures: fixtures, __fixtureDates: fixtureDates },
              };
              supabase.from("club_assignments").update({ assignment: restoredAssignment }).eq("club", accountProfile.club).eq("id", reportId)
                .then(({ error: assignmentRepairError }) => { if (assignmentRepairError) console.error("Could not restore assignment fixtures", assignmentRepairError); });
            });
        }
        return { ...item, report, games: fixtures, fixtureDates, game: "Multiple", fixture_summary: "Multiple" };
      });
      setSharedReports(published);
    });
  }, [user, accountProfile?.club, isIndependentTrialAccount]);
  const [shortlistPicker, setShortlistPicker] = useState(false);
  const [selectedShortlist, setSelectedShortlist] = useState("");
  const [selectedPosition, setSelectedPosition] = useState("CF-0");
  useEffect(() => {
    if (playerSearch.trim().length < 2) {
      setPlayerMatches([]);
      return;
    }
    supabase
      .from("players")
      .select("*")
      .ilike("Name", `%${playerSearch.trim()}%`)
      .limit(8)
      .then(({ data }) => setPlayerMatches([...new Map((data || []).map((p) => [String(p.Name || p.name || "").trim().toLowerCase(), p])).values()]))
      .catch(() => setPlayerMatches([]));
  }, [playerSearch]);
  useEffect(() => {
    if (active) setReport(active.report || { ...empty });
  }, [active]);
  const saveItems = (n) => {
    setItems(n);
    return updateAppState({ ...appState, assignments: n });
  };
  const importOldReports = async (records) => {
    const createdAt = new Date().toISOString();
    const imported = records.map((record, index) => {
      const game = String(record.game || "").trim();
      const date = String(record.date || "").trim();
      const fixture = splitImportedFixtures(game, date);
      const fixtureDates = fixture.map((item) => item.date).filter(Boolean);
      return {
        id: Date.now() + index,
        playerId: record.playerId || record.playerMatch?.id || record.playerMatch?.player_id || null,
        player: String(record.player || "").trim(),
        club: String(record.club || "").trim(),
        position: String(record.position || record.report?.playedPosition || "").trim(),
        scout: accountProfile?.full_name || user?.user_metadata?.full_name || user?.email || "Imported report",
        scoutId: user?.id || "",
        game,
        games: fixture,
        fixtureDates,
        date,
        viewing: normalizeImportedViewing(record.viewing),
        status: "Draft",
        importedAt: createdAt,
        importSource: record.sourceFile || "File upload",
        importSheet: record.sourceSheet || "",
        report: {
          ...empty,
          ...(record.report || {}),
          type: record.report?.type || "Long Report",
          playedPosition: record.report?.playedPosition || record.position || "",
          __fixtures: fixture,
          __fixtureDates: fixtureDates,
          __importSource: record.sourceFile || "File upload",
        },
      };
    });
    saveItems([...items, ...imported]);
    setImportNotice(`${imported.length} old report${imported.length === 1 ? "" : "s"} imported as drafts.`);
    setReportImportOpen(false);
  };
  const deleteAssignment = async (assignment) => {
    setDeleteError("");
    const assignmentId = String(assignment?.assignment_id || assignment?.id || "");
    const sharedAssignmentId = assignment?.sharedAssignmentId || assignment?.id;
    const isPublished = String(assignment?.status || "").toLowerCase() === "published";
    const creatorId = assignment?.createdById || assignment?.created_by || "";
    const groupedAssignments = Array.isArray(assignment?.fixtureGroupItems) ? assignment.fixtureGroupItems : [assignment];
    const groupedIds = [...new Set(groupedAssignments.flatMap((item) => [item?.sharedAssignmentId, item?.id]
      .filter((id) => id !== undefined && id !== null).map((id) => Number(id))).filter(Number.isFinite))];

    if (isPublished) {
      if (!user?.id || !assignment?.author_id || String(assignment.author_id) !== String(user.id)) {
        setDeleteError("You can only delete published reports that you authored.");
        return;
      }
      if (!accountProfile?.club || !assignmentId) {
        setDeleteError("The report could not be deleted because its club or report ID is missing.");
        return;
      }
      const { data, error } = await supabase.rpc("delete_own_published_report", {
        p_report_id: assignmentId,
      });
      if (error || Number(data) !== 1) {
        console.error("Could not delete published report", error || "No report row was deleted");
        setDeleteError(error?.message || "The report was not deleted. You can only delete reports you authored.");
        return;
      }
    } else {
      const localDraft = Boolean(assignment?.importSource);
      if (!user?.id || (!localDraft && String(creatorId) !== String(user.id))) {
        setDeleteError("Only the scout who created this assignment can delete it.");
        return;
      }
      const idsToDelete = groupedIds.length ? groupedIds : [Number(sharedAssignmentId)];
      if (!localDraft && accountProfile?.club && sharedAssignmentId && idsToDelete.every(Number.isFinite)) {
        const { data, error } = await supabase.rpc("delete_own_club_assignments", { p_assignment_ids: idsToDelete });
        if (error || Number(data) !== idsToDelete.length) {
          console.error("Could not delete shared assignment", error || "No matching assignments were deleted");
          setDeleteError(error?.message || "Only the scout who created this assignment can delete it.");
          return;
        }
        setDeletedSharedAssignmentIds((current) => [...new Set([...current, ...idsToDelete.map(String)])]);
      }
    }

    const idsToRemove = new Set([...groupedAssignments.flatMap((item) => [item?.id, item?.assignment_id, item?.sharedAssignmentId]), assignment?.id, assignment?.assignment_id, assignment?.sharedAssignmentId]
      .filter((id) => id !== undefined && id !== null)
      .map(String));
    const matchesAssignment = (item) => [item?.id, item?.assignment_id, item?.sharedAssignmentId]
      .some((id) => id !== undefined && id !== null && idsToRemove.has(String(id)));
    saveItems(items.filter((item) => !matchesAssignment(item)));
    setSharedAssignments((current) => current.filter((item) => !matchesAssignment(item)));
    setSharedReports((current) => current.filter((item) => !matchesAssignment(item)));
  };
  const shortlistPositions = [
    "GK",
    "LB",
    "LCB",
    "CB",
    "RCB",
    "RB",
    "DM",
    "LM",
    "LCM",
    "CM",
    "RCM",
    "RM",
    "LW",
    "AM",
    "RW",
    "CF",
    "ST",
  ];
  const addProfileToShortlist = () => {
    const lists = appState?.shortlists || [];
    const list = lists.find((x) => String(x.id) === String(selectedShortlist));
    if (!list) return;
    const id = String(playerData?.id || playerData?.player_id || profile.playerId || profile.player);
    const role = String(selectedPosition).split("-")[0];
    const usedSlots = (list.players || []).filter((x) => String(x.slot || "").split("-")[0] === role).map((x) => Number(String(x.slot).split("-")[1])).filter(Number.isFinite);
    let slotIndex = 0;
    while (usedSlots.includes(slotIndex)) slotIndex += 1;
    const slot = `${role}-${slotIndex}`;
    const playerClub = dataValue("club", "Club", "team", "Team");
    const player = {
      ...profile,
      id,
      player: playerData?.Name || playerData?.name || profile.player,
      club: playerClub === "—" ? profile.club || "" : playerClub,
      slot,
      tags: [],
    };
    const next = {
      ...list,
      players: [
        ...(list.players || []).filter(
          (x) => !(String(x.id) === id && x.slot === slot),
        ),
        player,
      ],
    };
    updateAppState({ ...appState, shortlists: lists.map((x) => (String(x.id) === String(list.id) ? next : x)) });
    setShortlistPicker(false);
  };
  const shown = useMemo(
    () => {
      const shared = sharedReports.map((x) => {
        const assignmentId = x.assignment_id || x.id;
        const assignment = sharedAssignments.find((candidate) => String(candidate.sharedAssignmentId || candidate.id) === String(assignmentId))
          || sharedAssignments.find((candidate) => normalizePlayerName(candidate.player) === normalizePlayerName(x.player));
        const fixtures = storedFixtures(x).length ? storedFixtures(x) : storedFixtures(assignment);
        const fixtureDates = [x.fixtureDates, assignment?.fixtureDates, x.report?.__fixtureDates, assignment?.report?.__fixtureDates].find((dates) => Array.isArray(dates) && dates.length) || [];
        const report = fixtures.length ? { ...(x.report || {}), __fixtures: fixtures, __fixtureDates: fixtureDates } : (x.report || {});
        return {
        ...assignment,
        ...x,
        id: assignmentId,
        report,
        games: fixtures,
        fixtureDates,
        game: isFixtureName(x.game) ? x.game : isFixtureName(assignment?.game) ? assignment.game : fixtures.length > 1 ? "Multiple" : fixtures[0]?.name || "",
        status: "Published",
        club: clubFromReport(
          x.player_club, x.playerClub, x.team, x.Team,
          x.report?.player_club, x.report?.playerClub, x.report?.club,
          x.report?.Club, x.report?.team, x.report?.Team,
        ) || "Club not added",
        position: x.position || x.report?.playedPosition || "",
        date: x.completed_at,
        scout: x.scout,
      };
      });
      const source = tab === "Published" ? shared : items;
      const currentIds = [user?.id, accountProfile?.id].filter(Boolean).map((value) => String(value));
      const currentNames = [accountProfile?.full_name, user?.email].filter(Boolean).map((value) => String(value).trim().toLowerCase());
      const belongsToCurrentScout = (assignment) => {
        if (tab !== "My Assignments") return true;
        if (!assignment.scoutId) return true;
        const assignedId = String(assignment.scoutId);
        return currentIds.includes(assignedId) || currentNames.includes(String(assignment.scout || "").trim().toLowerCase());
      };
      const deduplicated = [...new Map(source.map((x) => [String(x.id), x])).values()];
      const filtered = deduplicated
        .filter(belongsToCurrentScout)
        .filter((x) => {
          const club = clubFromReport(x.player_club, x.playerClub, x.club, x.Club, x.team, x.Team) ||
            profilePlayerDirectory[normalizePlayerName(x.player)]?.club || "";
          const groupedPlayerNames = (x.fixtureGroupPlayers || []).map((person) => person.player).join(" ");
          return `${x.player} ${groupedPlayerNames} ${x.fixtureGroupFixture || ""} ${club} ${x.scout}`
            .toLowerCase()
            .includes(query.toLowerCase());
        })
        .filter((x) =>
          tab === "Published"
            ? x.status === "Published"
            : x.status !== "Published",
        );
      if (tab === "Published") return filtered;
      const fixtureGroups = new Map();
      const displayed = [];
      filtered.forEach((assignment) => {
        if (!assignment.fixtureGroupId) {
          displayed.push(assignment);
          return;
        }
        const key = String(assignment.fixtureGroupId);
        const group = fixtureGroups.get(key) || [];
        group.push(assignment);
        fixtureGroups.set(key, group);
      });
      fixtureGroups.forEach((matchedGroup, key) => {
        const group = deduplicated.filter((item) => String(item.fixtureGroupId || "") === key && belongsToCurrentScout(item) && item.status !== "Published");
        if (!group.length) group.push(...matchedGroup);
        const first = group[0];
        const groupedPlayers = first.fixtureGroupPlayers || group.map((item) => ({
          assignmentId: item.id,
          player: item.player,
          playerId: item.playerId,
          club: item.club,
          position: item.position,
        }));
        displayed.push({
          ...first,
          fixtureAssignmentTitle: first.fixtureGroupFixture || first.game || "Fixture assignment",
          fixtureGroupPlayers: groupedPlayers,
          fixtureGroupItems: group,
          fixtureGroupCount: groupedPlayers.length,
          status: group.every((item) => item.status === "Published") ? "Published" : first.status,
        });
      });
      return displayed;
    },
    [items, query, tab, sharedReports, sharedAssignments, profilePlayerDirectory, user?.id, user?.email, accountProfile?.id, accountProfile?.full_name],
  );
  const profileCandidates = useMemo(() => {
    const publishedLocal = items.filter((item) => item.status === "Published");
    const publishedShared = sharedReports.map((item) => ({
      ...item,
      id: item.assignment_id || item.id,
      report: item.report,
      status: "Published",
      club: clubFromReport(
        item.player_club, item.playerClub, item.team, item.Team,
        item.report?.player_club, item.report?.playerClub, item.report?.club,
        item.report?.Club, item.report?.team, item.report?.Team,
      ) || "Club not added",
      position: item.position || item.report?.playedPosition || "",
    }));
    return [...new Map([...publishedLocal, ...publishedShared].map((item) => [String(item.id), item])).values()];
  }, [items, sharedReports]);
  useEffect(() => {
    // In shared reports, top-level `club` is the scout's organisation, not the player's club.
    // Use the normalized report candidates and local assignments, then enrich from the players table.
    const records = [...profileCandidates, ...items];
    const names = records.map((item) => String(item.player || item.Name || item.name || "").trim()).filter(Boolean);
    let cancelled = false;
    const directory = {};
    records.forEach((record) => {
      const key = normalizePlayerName(record.player || record.Name || record.name);
      if (!key) return;
      const club = clubFromReport(
        record.player_club, record.playerClub, record.club, record.Club,
        record.team, record.Team, record.Squad, record.squad,
        record.report?.player_club, record.report?.playerClub,
        record.report?.club, record.report?.Club, record.report?.team,
        record.report?.Team,
      );
      if (club) directory[key] = { ...(directory[key] || {}), club };
    });
    if (!names.length) {
      setProfilePlayerDirectory(directory);
      return () => { cancelled = true; };
    }
    const loadPlayerDetails = async () => {
      const uniqueNames = [...new Map(names.map((name) => [normalizePlayerName(name), name])).values()];
      for (let offset = 0; offset < uniqueNames.length; offset += 20) {
        const batch = uniqueNames.slice(offset, offset + 20);
        const responses = await Promise.all(batch.map((name) => supabase.from("players").select("*").ilike("Name", name).limit(5)));
        responses.forEach(({ data, error }) => {
          if (error) throw error;
          (data || []).forEach((player) => {
            const playerName = normalizePlayerName(player.Name || player.name);
            const ageKey = Object.keys(player).find((key) => key.toLowerCase() === "age");
            const dobKey = Object.keys(player).find((key) => playerDobKeys.some((name) => name.toLowerCase() === key.toLowerCase()));
            const club = clubFromReport(player.club, player.Club, player.team, player.Team, player.Squad, player.squad);
            if (playerName) directory[playerName] = {
              ...(directory[playerName] || {}),
              dob: dobKey ? player[dobKey] : directory[playerName]?.dob || null,
              age: ageKey ? player[ageKey] : directory[playerName]?.age || null,
              club: directory[playerName]?.club || club,
            };
          });
        });
      }
      if (!cancelled) setProfilePlayerDirectory(directory);
    };
    setProfilePlayerDirectory(directory);
    loadPlayerDetails().catch(() => { if (!cancelled) setProfilePlayerDirectory(directory); });
    return () => { cancelled = true; };
  }, [profileCandidates, items, sharedReports]);
  const runProfileCheck = () => {
    const terms = profileTerms(profileQuery);
    if (!terms.length && !profileFiltersActive) { setProfileResults([]); return; }
    const grouped = new Map();
    const matchesFilters = (item) => {
      const report = item.report || {};
      const foot = String(report.foot || item.foot || item.preferred_foot || item["Preferred Foot"] || "").toLowerCase();
      const directoryEntry = profilePlayerDirectory[normalizePlayerName(item.player)];
      const itemDobKey = Object.keys({ ...item, ...report }).find((key) => playerDobKeys.some((name) => name.toLowerCase() === key.toLowerCase()));
      const age = ageFromDob(directoryEntry?.dob) ?? ageFromValue(directoryEntry?.age) ??
        ageFromDob(itemDobKey ? report[itemDobKey] ?? item[itemDobKey] : null) ??
        ageFromValue(report.age ?? item.age ?? item.Age ?? item.player_age);
      const performance = String(report.performance || item.performance || "").match(/[1-5]/)?.[0] || "";
      const potential = String(report.potential || item.potential || "");
      const position = String(report.playedPosition || item.position || item.primary_position || "").toLowerCase();
      return (!profileFilters.foot || foot === profileFilters.foot.toLowerCase()) &&
        matchesAgeFilter(age, profileFilters.age) &&
        (!profileFilters.position || position === profileFilters.position.toLowerCase()) &&
        (!profileFilters.performance.length || profileFilters.performance.includes(performance)) &&
        (!profileFilters.potential.length || profileFilters.potential.includes(potential.trim().toUpperCase()));
    };
    profileCandidates.filter(matchesFilters).forEach((item) => {
      const text = reportSearchText(item);
      const matches = terms.filter((term) => text.includes(term) || text.split(/\s+/).some((word) => word.startsWith(term)));
      if (!matches.length && terms.length) return;
      const key = String(item.player || item.id);
      const current = grouped.get(key) || { ...item, reports: 0, score: 0, matches: [], evidence: "" };
      current.reports += 1;
      current.score = terms.length ? Math.min(100, Math.round((new Set([...current.matches, ...matches]).size / terms.length) * 100)) : 100;
      current.matches = [...new Set([...current.matches, ...matches])];
      current.evidence = current.evidence || profileEvidence(item, terms);
      grouped.set(key, current);
    });
    setProfileResults([...grouped.values()].sort((a, b) => b.score - a.score || b.reports - a.reports));
  };
  useEffect(() => {
    if (profileQuery.trim() || profileFiltersActive) runProfileCheck();
    // Keep results in sync when a filter, player data or the local date changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [profileFilters, profilePlayerDirectory, ageDate]);
  const exportProfileNames = () => {
    if (!profileResults.length) return;
    const csv = ["Player,Club,Position,Match"].concat(profileResults.map((item) => [item.player, item.club || "", item.position || "", `${item.score}%`].map((value) => `"${String(value).replace(/"/g, '""')}"`).join(","))).join("\n");
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
    link.download = "profile-checker-players.csv";
    link.click();
  };
  const openReport = (x) => {
    setActive(x);
    setReport(x.report || empty);
    setNoteUploadStatus("");
    setEditing(x.status !== "Published" && assignmentBelongsToScout(x, user, accountProfile));
    setPublishError("");
  };
  const openFixtureGroupPlayer = async (person) => {
    const target = items.find((item) => String(item.id) === String(person.assignmentId)) || (() => {
      const published = sharedReports.find((item) => String(item.assignment_id || item.id) === String(person.assignmentId));
      return published ? { ...published, id: published.assignment_id || published.id, player: person.player, status: "Published" } : null;
    })();
    if (!target) return;
    if (active && String(target.id) === String(active.id)) return;
    if (active && editing && active.status !== "Published" && JSON.stringify(report || {}) !== JSON.stringify(active.report || empty)) {
      const fixtures = fixtureRecords(active);
      const fixtureDates = active.fixtureDates?.length ? active.fixtureDates : active.report?.__fixtureDates || fixtures.map((fixture) => fixture.date || "");
      const reportWithFixtures = { ...report, __fixtures: fixtures, __fixtureDates: fixtureDates };
      const updatedAssignment = { ...active, report: reportWithFixtures, games: fixtures, fixtureDates, status: "In Progress", updatedAt: new Date().toISOString() };
      const nextItems = items.map((item) => String(item.id) === String(active.id) ? updatedAssignment : item);
      try {
        const activeAssignmentId = String(active.sharedAssignmentId || active.id);
        setSharedAssignments((current) => current.map((item) =>
          String(item.sharedAssignmentId || item.id) === activeAssignmentId
            ? { ...item, ...updatedAssignment, sharedAssignmentId: item.sharedAssignmentId || updatedAssignment.sharedAssignmentId }
            : item,
        ));
        await saveItems(nextItems);
        if (user && accountProfile?.club) {
          const { error } = await supabase.from("club_assignments")
            .update({ assignment: updatedAssignment, status: updatedAssignment.status })
            .eq("club", accountProfile.club)
            .eq("id", Number(active.sharedAssignmentId || active.id));
          if (error) throw error;
        }
      } catch (error) {
        console.error("Could not save the report draft before switching players", error);
        setPublishError("Your changes could not be saved. Please try again before opening another player.");
        return;
      }
    }
    setActive(target);
    setReport(target.report || empty);
    setNoteUploadStatus("");
    setEditing(target.status !== "Published" && assignmentBelongsToScout(target, user, accountProfile));
    setPublishError("");
  };
  const uploadScoutNotes = async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    setNoteUploadStatus("Reading notes…");
    try {
      const parsed = await parseScoutNotesFile(file);
      setReport((current) => ({ ...current, ...parsed }));
      const labels = Object.keys(parsed).map((key) => scoutNotesFieldLabels[key] || key);
      setNoteUploadStatus(`Filled ${labels.join(", ")}. Check the report and edit anything needed before publishing.`);
    } catch (error) {
      setNoteUploadStatus(error?.message || "Could not read these notes.");
    } finally {
      event.target.value = "";
    }
  };
  const openReportPlayerProfile = (event) => {
    event?.preventDefault();
    event?.stopPropagation();
    if (!active?.player) return;
    const returnState = { active: { ...active }, report: { ...report } };
    setProfileReturnReport(returnState);
    try { sessionStorage.setItem("scoutingActiveReport", JSON.stringify(returnState)); } catch {}
    try { localStorage.setItem("scoutingProfileOrigin", "scout-report-detail"); } catch {}
    const selectedPlayer = {
      ...active,
      player: String(active.player).trim(),
      playerId: active.playerId || active.player_id || active["Player Id"] || null,
      club: active.player_club || active.playerClub || active.club || active.Club || active.team || active.Team || "",
    };
    setActive(null);
    setProfile(selectedPlayer);
  };
  const searchPlayer = () => {
    const match =
      items.find(
        (x) => x.player?.toLowerCase() === query.trim().toLowerCase(),
      ) ||
      items.find((x) =>
        x.player?.toLowerCase().includes(query.trim().toLowerCase()),
      );
    if (match) {
      localStorage.setItem("scoutingProfileOrigin", "assignments");
      setActive(null);
      setProfile(match);
      setQuery("");
    }
  };
  const saveReport = async () => {
    const required = [
      ["Preferred foot", report.foot],
      ["Position played", report.playedPosition || active.position],
      ["Conclusion", report.conclusion],
      ["Reasons why", report.reasons],
      ["Performance grade", report.performance],
      ["Potential grade", report.potential],
    ];
    if (report.type === "Long Report") {
      required.push(["Strengths", report.strengths], ["Weaknesses", report.weaknesses]);
    }
    const missing = required.filter(([, value]) => !String(value || "").trim()).map(([label]) => label);
    if (missing.length) {
      setPublishError(`Complete these sections before publishing: ${missing.join(", ")}. Match content can be left blank.`);
      return;
    }
    setPublishError("");
    const completedAt = new Date().toISOString().slice(0, 10);
    const preservedFixtures = fixtureRecords(active);
    const preservedFixtureDates = active.fixtureDates?.length ? active.fixtureDates : active.report?.__fixtureDates || [];
    const viewing = normalizeImportedViewing(report.viewing || active.viewing);
    const reportWithFixtures = {
      ...report,
      viewing,
      __fixtures: preservedFixtures,
      __fixtureDates: preservedFixtureDates,
    };
    if (isIndependentTrialAccount) {
      if (!accountEntitlement || accountEntitlement.plan_code !== "independent_trial" || accountEntitlement.status !== "trialing") {
        setPublishError("Your free trial is not active. Ask the platform administrator to activate it before publishing reports.");
        return;
      }
      if (!accountProfile?.club) {
        setPublishError("Your workspace has not finished setting up. Contact the platform administrator before publishing.");
        return;
      }
      const trialReport = {
        id: Number(active.id), assignment_id: Number(active.id), player_id: active.playerId || null,
        player: active.player, club: accountProfile.club, player_club: active.club || "", author_id: user.id,
        report: reportWithFixtures, status: "Published", updated_at: new Date().toISOString(), completed_at: completedAt,
        scout: active.scout || "",
        fixture_summary: preservedFixtures.length > 1 ? "Multiple" : (preservedFixtures[0] ? `${preservedFixtures[0].date || ""} · ${preservedFixtures[0].name || preservedFixtures[0]}` : isFixtureName(active.game) ? active.game : ""),
      };
      const { error: trialPublishError } = await supabase.from("club_reports").upsert(trialReport, { onConflict: "id" });
      if (trialPublishError) {
        const isTrialLimit = /TRIAL_LIMIT_REACHED/i.test(trialPublishError.message || "");
        setPublishError(isTrialLimit
          ? "Your free trial has ended or you have reached the 4 published-report limit. Choose a paid plan to continue publishing."
          : `The report could not be published: ${trialPublishError.message || "Please try again."}`);
        return;
      }
      const { data: updatedEntitlement } = await supabase.from("account_entitlements")
        .select("plan_code,status,trial_started_at,trial_ends_at,trial_report_limit,published_reports_used")
        .eq("user_id", user.id).maybeSingle();
      if (updatedEntitlement) setAccountEntitlement(updatedEntitlement);
    } else if (user && accountProfile?.club) {
      const { error: publishError } = await supabase.from("club_reports").upsert({
        id: Number(active.id), assignment_id: Number(active.id), player_id: active.playerId || null,
        player: active.player, club: accountProfile.club, player_club: active.club || "", author_id: user.id,
        report: reportWithFixtures, status: "Published", updated_at: new Date().toISOString(), completed_at: completedAt,
        scout: active.scout || "",
        fixture_summary: preservedFixtures.length > 1 ? "Multiple" : (preservedFixtures[0] ? `${preservedFixtures[0].date || ""} · ${preservedFixtures[0].name || preservedFixtures[0]}` : isFixtureName(active.game) ? active.game : ""),
      }, { onConflict: "id" });
      if (publishError) {
        const planInactive = /PLAN_INACTIVE/i.test(publishError.message || "");
        setPublishError(planInactive
          ? "Your subscription is not active. Open Plans & Billing to continue publishing reports."
          : `The report could not be published: ${publishError.message || "Please try again."}`);
        return;
      }
    }
    const n = items.map((x) =>
      x.id === active.id ? { ...x, report: reportWithFixtures, status: "Published", completedAt } : x,
    );
    saveItems(n);
    const publishedImmediately = {
      id: Number(active.id),
      assignment_id: Number(active.id),
      player: active.player,
      player_club: active.club || "",
      report: reportWithFixtures,
      status: "Published",
      completed_at: completedAt,
      scout: active.scout || "",
      games: preservedFixtures,
      game: isFixtureName(active.game) ? active.game : preservedFixtures.length > 1 ? "Multiple" : preservedFixtures[0]?.name || "",
      fixtureDates: preservedFixtureDates,
      viewing,
      date: active.date || completedAt,
    };
    setSharedReports((current) => [
      ...current.filter((item) => String(item.assignment_id || item.id) !== String(active.id)),
      publishedImmediately,
    ]);
    setTab("Published");
    if (user && accountProfile?.club && !isIndependentTrialAccount) {
      const { error: assignmentError } = await supabase
        .from("club_assignments")
        .update({ status: "Published", assignment: { ...active, report: reportWithFixtures, status: "Published", games: preservedFixtures, fixtureDates: preservedFixtureDates } })
        .eq("club", accountProfile.club)
        .eq("id", Number(active.id));
      if (assignmentError) console.error("Could not mark shared assignment published", assignmentError);
    }
    setActive(null);
    sessionStorage.removeItem("scoutingActiveReport");
    setProfile(n.find((x) => x.id === active.id) || profile);
  };
  const field = (l, k, r = 5) => (
    <label className="sr-field">
      <span>{l}</span>
      <textarea
        rows={r}
        value={report[k]}
        readOnly={!editing}
        onChange={(e) => setReport({ ...report, [k]: e.target.value })}
      />
    </label>
  );
  const dataValue = (...keys) => {
    for (const source of [playerData, profile, active]) {
      if (!source) continue;
      const key = keys.find((k) => source[k] !== undefined && source[k] !== null && source[k] !== "");
      if (key) return source[key];
    }
    return "—";
  };
  const savePlayerSummary = () => {
    const playerSummaries = { ...(appState?.playerSummaries || {}), [summaryKey]: summaryDraft.trim() };
    updateAppState({
      ...appState,
      assignments: appState?.assignments || [],
      shortlists: appState?.shortlists || [],
      tags: appState?.tags || [],
      playerSummaries,
    });
    setSummaryDraft(summaryDraft.trim());
    setSummaryEditing(false);
  };
  const clubName = dataValue("club", "Club", "team", "Team");
  const mainPosition = dataValue("Playing Position", "Primary Position", "Position", "playing_position", "primary_position", "position");
  const mainPositionPoint = positionPoint(mainPosition);
  const clubBadge = dataValue("badgeUrl", "club_badge_url", "clubBadgeUrl", "badge_url");
  const profileHasDirectPhoto = Boolean(["Photo", "photo", "_photoUrl", "photoUrl", "playerPhoto", "Image", "image", "Photo URL"].some((key) => String((playerData || profile)?.[key] || "").trim()));
  const reportFoot = [
    ...items.filter((x) => x.player === profile?.player),
    ...sharedReports.filter((x) => x.player === profile?.player),
  ]
    .reverse()
    .find((x) => x.report?.foot)?.report?.foot;
  const addProfilePlayerToMaster = async () => {
    if (!profile?.player || addingProfilePlayer) return;
    setAddingProfilePlayer(true);
    setProfilePlayerSaveMessage("");
    try {
      const savedPlayer = await createMasterPlayer({
        name: profile.player,
        club: clubName === "—" ? "" : clubName,
        position: dataValue("Playing Position", "Primary Position", "Position", "playing_position", "primary_position", "position"),
        dob: missingPlayerDob,
        nationality: missingPlayerNationality,
        foot: missingPlayerFoot || reportFoot || "",
      });
      setPlayerData(savedPlayer);
      setPlayerDataError("");
      setProfilePlayerFormOpen(false);
      setProfilePlayerSaveMessage("Player added to the master database.");
    } catch (error) {
      setProfilePlayerSaveMessage(`Could not add player: ${error.message || "Check your Supabase permissions and try again."}`);
    } finally {
      setAddingProfilePlayer(false);
    }
  };
  const grades = (
    <div className="sr-grade-row">
      <label className="sr-field">
        <span>Performance Grade (1–5)</span>
        <select
          value={report.performance}
          disabled={!editing}
          onChange={(e) =>
            setReport({ ...report, performance: e.target.value })
          }
        >
          <option value="">Select</option>
          {[5, 4, 3, 2, 1].map((x) => (
            <option key={x}>{x}</option>
          ))}
        </select>
      </label>
      <label className="sr-field">
        <span>Potential Grade (A–F)</span>
        <select
          value={report.potential}
          disabled={!editing}
          onChange={(e) => setReport({ ...report, potential: e.target.value })}
        >
          <option value="">Select</option>
          {["A", "B", "C", "D", "E", "F"].map((x) => (
            <option key={x}>{x}</option>
          ))}
        </select>
      </label>
    </div>
  );
  const reportPage = active && (
    <div className="sr-modal sr-report-modal">
      <section
        className={`sr-form sr-report ${!editing ? "readonly" : ""}`}
      >
        <button className="sr-report-back" onClick={() => { setActive(null); setProfile(null); sessionStorage.removeItem("scoutingActiveReport"); }}>‹ Back to Assignments</button>
        {active.fixtureGroupId && active.fixtureGroupPlayers?.length > 1 && (
          <section className="sr-fixture-player-switcher" aria-label="Players assigned for this fixture">
            <div className="sr-fixture-player-switcher-title">{active.fixtureGroupFixture || active.game || "Fixture assignment"}</div>
            <div className="sr-fixture-player-switcher-list">
              {active.fixtureGroupPlayers.map((person) => (
                <button
                  type="button"
                  key={person.assignmentId}
                  className={String(person.assignmentId) === String(active.id) ? "selected" : ""}
                  onClick={() => openFixtureGroupPlayer(person)}
                >
                  {person.player}
                  {String(person.assignmentId) === String(active.id) && <span>Current report</span>}
                </button>
              ))}
            </div>
          </section>
        )}
        <div className="sr-form-head sr-report-banner">
          <div className="sr-report-banner-main">
            <img
              className="sr-report-banner-photo"
              src={playerPhotoFor({ ...active, ...(playerData || {}) })}
              alt=""
              onError={(e) => retryPhoto(e, playerData?.Name || playerData?.name || active.player)}
            />
            <div>
              <div className="sr-kicker">PLAYER REPORT</div>
              <button
                type="button"
                className="sr-report-player-link"
                aria-label={`Open ${active.player}'s player profile`}
                title="Open player profile"
                onClick={openReportPlayerProfile}
              >
                <span>{active.player}</span>
              </button>
              <p>{dataValue("club", "Club", "team", "Team")}</p>
              <p className="sr-report-player-meta">
                Primary:{" "}
                {dataValue(
                  "Playing Position",
                  "Primary Position",
                  "Position",
                  "playing_position",
                  "primary_position",
                  "position",
                )}{" "}
                · Secondary:{" "}
                {dataValue(
                  "Secondary Position",
                  "secondary_position",
                  "Secondary position",
                )}{" "}
                · DOB: {dataValue("DOB", "Date of Birth", "date_of_birth")}
              </p>
            </div>
          </div>
          {editing && (
            <button className="sr-cyan sr-banner-publish" onClick={saveReport}>
              {active.status === "Published" ? "Republish Report" : "Publish Report"}
            </button>
          )}
          {isIndependentTrialAccount && accountEntitlement?.plan_code === "independent_trial" && (
            <p className="sr-trial-usage" role="status">
              {Math.max(0, Number(accountEntitlement.trial_report_limit || 4) - Number(accountEntitlement.published_reports_used || 0))} of {accountEntitlement.trial_report_limit || 4} trial reports remaining
              {accountEntitlement.trial_ends_at ? ` · Trial ends ${new Date(accountEntitlement.trial_ends_at).toLocaleDateString()}` : ""}
            </p>
          )}
          {!editing && active.status !== "Published" && <p className="sr-readonly-note">Read-only: this assignment belongs to another scout.</p>}
          {publishError && <p className="sr-publish-error" role="alert">{publishError}</p>}
        </div>
        <div className="sr-fixture-box">
          <strong>Assigned Fixture</strong>
          <div className="sr-fixture-list">
            {(fixtureRecords(active).length ? fixtureRecords(active) : [{ name: active.game || "Fixture not added", date: active.fixtureDates?.[0] || active.date || "Date not added" }]).map((fixture, i) => (
              <div className="sr-fixture-card" key={`${typeof fixture === "string" ? fixture : fixture.name}-${i}`}>
                <strong>{typeof fixture === "string" ? fixture : fixture.name || "Fixture not added"}</strong>
                <small>{typeof fixture === "string" ? active.fixtureDates?.[i] || "Date not added" : fixture.date || "Date not added"}</small>
              </div>
            ))}
          </div>
          <small>{normalizeImportedViewing(active.viewing, "Viewing not added")}</small>
          {editing && <button
            className="sr-edit-games"
            onClick={() => {
              localStorage.setItem("editingAssignment", JSON.stringify(active));
              setActive(null);
              nav("/create-assignment", { state: { returnTo: "/scouting-reports" } });
            }}
          >Edit Games</button>}
        </div>
        {editing && <section className="sr-note-upload">
          <label className="sr-note-upload-picker">
            <input type="file" accept=".docx,.txt,.xlsx,.xls,.csv" onChange={uploadScoutNotes} />
            <strong>Upload notes to fill this report</strong>
            <span>Word, text, Excel or CSV. Notes are placed into the matching report sections and remain editable.</span>
          </label>
          {noteUploadStatus && <small role="status">{noteUploadStatus}</small>}
        </section>}
        <div className="sr-form-grid">
          <label className="sr-field">
            <span>Report type</span>
            <select
              value={report.type}
              disabled={!editing}
              onChange={(e) => setReport({ ...report, type: e.target.value })}
            >
              <option>Long Report</option>
              <option>Short Report</option>
            </select>
          </label>
          <label className="sr-field">
            <span>Footage</span>
            <select
              value={report.footage || "Full game"}
              disabled={!editing}
              onChange={(e) =>
                setReport({ ...report, footage: e.target.value })
              }
            >
              <option>Full game</option>
              <option>Edited footage</option>
            </select>
          </label>
          <label className="sr-field">
            <span>Viewing</span>
            <select
              value={normalizeImportedViewing(report.viewing || active.viewing)}
              disabled={!editing}
              onChange={(e) =>
                setReport({ ...report, viewing: e.target.value })
              }
            >
              <option>Live</option>
              <option>Video</option>
            </select>
          </label>
          <label className="sr-field">
            <span>Preferred foot</span>
            <select
              value={report.foot}
              disabled={!editing}
              onChange={(e) => setReport({ ...report, foot: e.target.value })}
            >
              <option value="">Select</option>
              <option>Right</option>
              <option>Left</option>
              <option>Both</option>
            </select>
          </label>
          <label className="sr-field">
            <span>Position Played</span>
            <select
              value={report.playedPosition || active.position || ""}
              disabled={!editing}
              onChange={(e) =>
                setReport({ ...report, playedPosition: e.target.value })
              }
            >
              <option value="">Select position</option>
              {[
                "GK",
                "LB",
                "LCB",
                "CB",
                "RCB",
                "RB",
                "DM",
                "LM",
                "LCM",
                "CM",
                "RCM",
                "RM",
                "LW",
                "AM",
                "RW",
                "CF",
                "ST",
              ].map((x) => (
                <option key={x}>{x}</option>
              ))}
            </select>
          </label>
        </div>
        {report.type === "Long Report" && (
          <div className="sr-report-columns">
            <div>
              {field("In Possession", "inPossession")}
              {field("Out of Possession", "outPossession")}
              {field("Physical", "physical")}
              {field("On-Pitch Behaviour", "behaviour")}
            </div>
            <div>
              {field("Strengths", "strengths")}
              {field("Weaknesses", "weaknesses")}
              {field("Conclusion", "conclusion", 4)}
            </div>
          </div>
        )}
        {report.type === "Short Report" && field("Conclusion", "conclusion", 4)}
        {grades}
        {field("Reasons Why", "reasons", 6)}
          {active?.status === "Published" && !editing && (!active.author_id || active.author_id === user?.id) && (
          <div className="sr-report-bottom-actions">
            <button className="sr-outline" onClick={() => setEditing(true)}>
              Edit Report
            </button>
          </div>
        )}
      </section>
    </div>
  );
  if (visualDesignerOpen) {
    return <VisualReportDesigner
      mode="scout"
      reports={profileCandidates}
      defaultTitle="Scout Reports Overview"
      persistKey={`scoutpro-visual-designer:${user?.id || "anonymous"}:published-reports`}
      onClose={() => setVisualDesignerOpen(false)}
    />;
  }
  if (generatedReportChartBuilderOpen) {
    const chosenPlayer = generatedPlayerReportData?.player || profile?.player || "Player Report";
    const playerKey = String(generatedPlayerReportData?.playerId || chosenPlayer).toLowerCase().replace(/[^a-z0-9]+/g, "-");
    return <VisualReportDesigner mode="player-data" rows={[]} metrics={[]} initiallyBlank defaultTitle={chosenPlayer} defaultPlayer={chosenPlayer} persistKey={`scoutpro-visual-designer:${user?.id || "anonymous"}:generated-report:${playerKey}`} onClose={() => setGeneratedReportChartBuilderOpen(false)} />;
  }
  if (generatedPlayerReportOpen && generatedPlayerReportData) {
    const reportData = generatedPlayerReportData;
    const generatedPlayerPhoto = reportData.photo || playerPhotoFor({ ...(reportData.profile || {}), ...(reportData.playerData || {}), player: reportData.player });
    const generatedAt = new Date().toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" });
    const reportStrengths = generatedReportStrengthsDraft;
    const reportWeaknesses = generatedReportWeaknessesDraft;
    const updateBullet = (kind, index, value) => {
      const setter = { strengths: setGeneratedReportStrengthsDraft, weaknesses: setGeneratedReportWeaknessesDraft, opportunities: setGeneratedReportOpportunitiesDraft, threats: setGeneratedReportThreatsDraft }[kind];
      setter((current) => current.map((point, pointIndex) => pointIndex === index ? value : point));
    };
    const renderBullets = (kind, title, points, setter) => <section className={`sr-generated-${kind}`}><div className="sr-generated-bullet-heading"><h3>{title}</h3><button type="button" onClick={() => setter((current) => [...current, ""])}>+ Add point</button></div><ul>{points.length ? points.map((point, index) => <li key={`${kind}-${index}`}><textarea aria-label={`${title} bullet ${index + 1}`} value={point} placeholder="Add a point" onChange={(event) => updateBullet(kind, index, event.target.value)} /><button type="button" aria-label={`Remove ${title} bullet ${index + 1}`} onClick={() => setter((current) => current.filter((_, pointIndex) => pointIndex !== index))}>×</button></li>) : <li className="sr-generated-empty">Add a point.</li>}</ul></section>;
    const updateOverview = (key, value) => setGeneratedReportOverviewDraft((current) => ({ ...current, [key]: value }));
    const overviewRows = (generatedReportOverviewDraft.reportRows || reportData.reports.map((item) => {
      const report = item.report || item;
      const potential = report.potential ?? report.Potential;
      const grade = potential ? `Potential ${potential}` : "";
      return { date: item.completed_at || item.completedAt || item.date || "", playingFor: item.player_club || item.playerClub || item.club || reportData.club || "", against: item.fixture_summary || item.fixture || item.game || "", verdict: item.verdict || item.grade || report.verdict || report.grade || grade, scout: item.scout_name || item.scoutName || item.scout || report.scout_name || report.scoutName || report.scout || "" };
    })).map((row) => ({ date: row.date || "", playingFor: row.playingFor || row.playing_for || row.playerClub || "", against: row.against || "", verdict: row.verdict || row.grade || row.result || "", scout: row.scout || row.scoutName || row.scout_name || "" }));
    const careerRows = generatedReportOverviewDraft.careerRows || [{ season: "", team: "", minutes: "", goals: "", assists: "" }];
    const savedDossierUserPrefix = `scoutpro-visual-designer:${user?.id || "anonymous"}:`;
    const localSavedDossiers = Object.keys(localStorage).filter((key) => (key.startsWith(savedDossierUserPrefix) || key === "scoutpro-visual-designer:player-data:saved-dossiers") && key.endsWith(":saved-dossiers")).flatMap((key) => {
      try { const value = JSON.parse(localStorage.getItem(key) || "[]"); return Array.isArray(value) ? value : []; } catch { return []; }
    });
    const dossierMap = new Map();
    [...(appState?.playerSummaries?.__visualReportDossiers || []), ...generatedReportCloudDossiers, ...localSavedDossiers].forEach((item) => {
      if (item?.id && item.entityType !== "team") dossierMap.set(String(item.id), item);
    });
    const savedPlayerDossiers = [...dossierMap.values()].filter((item) => item.entityType !== "team").sort((a, b) => String(b.updatedAt || b.savedAt || "").localeCompare(String(a.updatedAt || a.savedAt || "")));
    const filteredPlayerDossiers = savedPlayerDossiers.filter((item) => `${item.name || ""} ${item.player || ""}`.toLowerCase().includes(generatedReportDossierSearch.trim().toLowerCase()));
    const selectedDossierIds = generatedReportOverviewDraft.dossierIds || [];
    const selectedPlayerDossiers = savedPlayerDossiers.filter((item) => selectedDossierIds.includes(String(item.id)));
    const gradeRows = reportData.reports.map((item) => item.report || item);
    const performanceValues = gradeRows.map((report) => Number.parseFloat(String(report.performance ?? report.Performance ?? "").match(/[1-5](?:\.\d+)?/)?.[0])).filter((value) => Number.isFinite(value) && value >= 1 && value <= 5);
    const averagePerformance = performanceValues.length ? performanceValues.reduce((sum, value) => sum + value, 0) / performanceValues.length : null;
    const potentialCounts = ["A", "B", "C", "D", "E", "F"].map((grade) => ({ grade, count: gradeRows.filter((report) => String(report.potential ?? report.Potential ?? "").trim().toUpperCase().match(/\b[A-F]\b/)?.[0] === grade).length }));
    const potentialTotal = potentialCounts.reduce((sum, item) => sum + item.count, 0);
    const maxPotentialCount = Math.max(1, ...potentialCounts.map((item) => item.count));
    const recommendationFitRows = generatedReportOverviewDraft.recommendationFitRows || [
      { area: "Level", rating: "Not assessed", note: "Add how the player compares with the target level." },
      { area: "Need", rating: "Not assessed", note: "Add the squad need this player would address." },
      { area: "Style", rating: "Not assessed", note: "Add how the player fits the team's style." },
      { area: "Role", rating: "Not assessed", note: "Add the role you see the player performing." },
      { area: "Deal", rating: "Not assessed", note: "Add the contract or recruitment context." },
    ];
    const accent = generatedReportTheme.accent || "#193b6a";
    const accentChannels = [1, 3, 5].map((offset) => parseInt(accent.slice(offset, offset + 2), 16) / 255).map((channel) => channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4);
    const bannerInk = 0.2126 * accentChannels[0] + 0.7152 * accentChannels[1] + 0.0722 * accentChannels[2] > 0.42 ? "#17243b" : "#ffffff";
    const exportGeneratedReportPdf = async () => {
      const reportRoot = document.querySelector(".sr-generated-report-preview");
      const reportPages = Array.from(reportRoot?.querySelectorAll(":scope > .sr-generated-report-page:not(.sr-generated-dossier-picker-page)") || []);
      if (!reportPages.length || generatedPdfExporting) return;
      setGeneratedPdfExporting(true);
      setGeneratedPdfExportError("");
      let pdf = null;
      try {
        // Wait for the browser to finish loading fonts before cloning the pages. Otherwise
        // html-to-image can capture fallback fonts and cause text to wrap or disappear.
        if (document.fonts?.ready) await document.fonts.ready;
        for (let pageIndex = 0; pageIndex < reportPages.length; pageIndex += 1) {
          const source = reportPages[pageIndex];
          const width = Math.max(1, source.getBoundingClientRect().width);
          const height = Math.max(1, source.scrollHeight, source.getBoundingClientRect().height);
          const host = document.createElement("div");
          host.className = "sr-generated-report-preview sr-generated-pdf-capture";
          Object.assign(host.style, { position: "fixed", left: "-12000px", top: "0", width: `${width}px`, height: "auto", padding: "0", margin: "0", zIndex: "-1", pointerEvents: "none" });
          const reportThemeStyles = getComputedStyle(reportRoot);
          ["--generated-report-accent", "--generated-report-banner-ink", "--generated-report-page", "--generated-report-ink", "--generated-report-highlight"].forEach((property) => host.style.setProperty(property, reportThemeStyles.getPropertyValue(property).trim()));
          const clone = source.cloneNode(true);
          clone.style.width = `${width}px`;
          clone.style.maxWidth = "none";
          clone.style.minHeight = `${height}px`;
          clone.style.height = `${height}px`;
          clone.style.margin = "0";
          clone.style.boxShadow = "none";
          const originals = source.querySelectorAll("input,textarea,select");
          const copies = clone.querySelectorAll("input,textarea,select");
          originals.forEach((field, index) => {
            const copy = copies[index];
            if (!copy) return;
            const value = field.tagName === "SELECT" ? field.options[field.selectedIndex]?.text || "" : field.value || "";
            const replacement = document.createElement("div");
            replacement.textContent = value;
            const computed = getComputedStyle(field);
            ["color", "font", "fontSize", "fontWeight", "lineHeight", "textAlign", "padding", "border", "borderRadius", "backgroundColor", "boxSizing", "minHeight", "whiteSpace"].forEach((key) => { replacement.style[key] = computed[key]; });
            replacement.style.width = "100%";
            replacement.style.height = "auto";
            replacement.style.minWidth = "0";
            replacement.style.overflowWrap = "anywhere";
            replacement.style.whiteSpace = field.tagName === "TEXTAREA" ? "pre-wrap" : "normal";
            copy.replaceWith(replacement);
          });
          clone.querySelectorAll("button").forEach((button) => button.remove());
          // Empty editable fields are useful in the editor, but should not appear as
          // placeholder copy in the exported report.
          clone.querySelectorAll(".sr-generated-empty").forEach((empty) => empty.remove());
          host.appendChild(clone);
          document.body.appendChild(host);
          await Promise.all(Array.from(clone.querySelectorAll("img")).map((image) => image.decode?.().catch(() => {}) || Promise.resolve()));
          await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
          const captureWidth = Math.max(width, clone.scrollWidth);
          const captureHeight = Math.max(height, clone.scrollHeight);
          // Do not set html-to-image's backgroundColor here: it paints over the page's
          // own background (including the cover gradient) and makes its light text vanish.
          const image = await toPng(clone, { pixelRatio: 2, width: captureWidth, height: captureHeight, cacheBust: true });
          host.remove();
          const isLandscape = captureWidth > captureHeight;
          const orientation = isLandscape ? "l" : "p";
          const maxPageWidth = isLandscape ? 297 : 210;
          const maxPageHeight = isLandscape ? 210 : 297;
          const scale = Math.min(maxPageWidth / captureWidth, maxPageHeight / captureHeight);
          const pageWidth = captureWidth * scale;
          const pageHeight = captureHeight * scale;
          const pageFormat = [pageWidth, pageHeight];
          if (!pdf) pdf = new jsPDF({ orientation, unit: "mm", format: pageFormat });
          else pdf.addPage(pageFormat, orientation);
          pdf.addImage(image, "PNG", 0, 0, pageWidth, pageHeight, undefined, "FAST");
        }
        const fileBase = String(reportData.player || "player-report").trim().replace(/[^a-z0-9]+/gi, "-").replace(/^-|-$/g, "") || "player-report";
        pdf.save(`${fileBase}-scout-report.pdf`);
      } catch (error) {
        document.querySelectorAll(".sr-generated-pdf-capture").forEach((element) => element.remove());
        setGeneratedPdfExportError(`Could not export PDF: ${error?.message || "Please try again."}`);
      } finally {
        setGeneratedPdfExporting(false);
      }
    };
    const backToProfile = () => {
      setGeneratedPlayerReportOpen(false);
      try { localStorage.setItem(`${generatedReportStorageKey}:open`, "false"); } catch {}
      if (!profile) {
        setProfile({ player: reportData.player, playerId: reportData.playerId || null, ...(reportData.profile || {}) });
        setPlayerData(reportData.playerData || null);
      }
    };
    const saveGeneratedReport = () => {
      const snapshot = { id: `report-${Date.now()}`, name: `${reportData.player} · ${new Date().toLocaleDateString("en-GB")}`, savedAt: new Date().toISOString(), player: reportData.player, summary: generatedReportSummaryDraft, strengths: generatedReportStrengthsDraft, weaknesses: generatedReportWeaknessesDraft, opportunities: generatedReportOpportunitiesDraft, threats: generatedReportThreatsDraft, overview: generatedReportOverviewDraft, theme: generatedReportTheme, brandClub: generatedReportBrandClub };
      setGeneratedReportArchive((current) => [snapshot, ...current.filter((item) => item.player !== snapshot.player || item.name !== snapshot.name)].slice(0, 30));
      setGeneratedReportSidebarTab("reports");
      setGeneratedReportSidebarOpen(true);
    };
    const applySavedReport = (snapshot) => {
      setGeneratedReportSummaryDraft(snapshot.summary || "");
      setGeneratedReportStrengthsDraft(snapshot.strengths || []);
      setGeneratedReportWeaknessesDraft(snapshot.weaknesses || []);
      setGeneratedReportOpportunitiesDraft(snapshot.opportunities || []);
      setGeneratedReportThreatsDraft(snapshot.threats || []);
      setGeneratedReportOverviewDraft(snapshot.overview || {});
      setGeneratedReportTheme(snapshot.theme || generatedReportTheme);
      setGeneratedReportBrandClub(snapshot.brandClub || "");
      setGeneratedReportSidebarOpen(false);
    };
    const saveReportTemplate = () => {
      const name = generatedReportTemplateName.trim();
      if (!name) return;
      const template = { id: `template-${Date.now()}`, name, theme: generatedReportTheme, brandClub: generatedReportBrandClub };
      setGeneratedReportTemplates((current) => [template, ...current]);
      setGeneratedReportTemplateName("");
    };
    const selectReportTeam = async (item) => {
      const selection = ++generatedReportTeamSelectionRef.current;
      setGeneratedReportBrandClub(item.club);
      setGeneratedReportTheme(item.theme || fallbackTeamTheme(item.club));
      if (!item.theme) {
        const derivedTheme = await deriveTeamTheme(item.club);
        if (generatedReportTeamSelectionRef.current === selection) setGeneratedReportTheme(derivedTheme);
      }
    };
    const toggleFavoriteTeam = (club) => setGeneratedReportFavoriteTeams((current) => current.includes(club)
      ? current.filter((item) => item !== club)
      : [...current, club].sort((left, right) => left.localeCompare(right)));
    return <main className="sr-generated-report-preview" style={{ "--generated-report-accent": accent, "--generated-report-banner-ink": bannerInk, "--generated-report-page": generatedReportTheme.page, "--generated-report-ink": generatedReportTheme.ink, "--generated-report-highlight": generatedReportTheme.highlight }}>
      {createPortal(<header className="sr-generated-report-toolbar"><button type="button" className="sr-outline" onClick={backToProfile}>‹ Back to player profile</button><div><strong>Generated player report</strong><span>{reportData.player} · {reportData.reports.length} published report{reportData.reports.length === 1 ? "" : "s"} used</span></div><div className="sr-generated-toolbar-actions"><button type="button" className="sr-outline" onClick={() => { setGeneratedReportSidebarTab("edit"); setGeneratedReportSidebarOpen((open) => !open); }}>Edit</button><button type="button" className="sr-outline" onClick={saveGeneratedReport}>Save report</button><button type="button" className="sr-cyan" onClick={exportGeneratedReportPdf} disabled={generatedPdfExporting}>{generatedPdfExporting ? "Exporting…" : "Export PDF"}</button></div>{generatedPdfExportError && <small className="sr-generated-export-error">{generatedPdfExportError}</small>}</header>, document.body)}
      {generatedReportSidebarOpen && createPortal(<><button type="button" className="sr-generated-sidebar-scrim" aria-label="Close report sidebar" onClick={() => setGeneratedReportSidebarOpen(false)} /><aside className="sr-generated-report-sidebar"><header><strong>Report workspace</strong><button type="button" aria-label="Close sidebar" onClick={() => setGeneratedReportSidebarOpen(false)}>×</button></header><nav><button className={generatedReportSidebarTab === "edit" ? "active" : ""} onClick={() => setGeneratedReportSidebarTab("edit")}>Edit</button><button className={generatedReportSidebarTab === "templates" ? "active" : ""} onClick={() => setGeneratedReportSidebarTab("templates")}>Templates</button><button className={generatedReportSidebarTab === "reports" ? "active" : ""} onClick={() => setGeneratedReportSidebarTab("reports")}>Saved reports</button></nav>{generatedReportSidebarTab === "edit" ? <div className="sr-generated-sidebar-content"><h3>Team theme</h3><input className="sr-generated-template-name" aria-label="Search teams" value={generatedReportTeamSearch} onChange={(event) => setGeneratedReportTeamSearch(event.target.value)} placeholder="Search a club, e.g. Preston" />{generatedReportFavoriteTeams.length > 0 && <section className="sr-generated-favourite-teams"><strong>Favourites</strong><div>{generatedReportFavoriteTeams.map((club) => <div className="sr-generated-favourite-chip" key={club}><button type="button" onClick={() => selectReportTeam({ club, theme: CLUB_REPORT_THEMES.find((preset) => normalizedClubSearch(preset.club) === normalizedClubSearch(club))?.theme || null })}><ClubBadge club={club} size={20}/><span>{club}</span></button><button type="button" aria-label={`Remove ${club} from favourites`} title={`Remove ${club} from favourites`} onClick={() => toggleFavoriteTeam(club)}>×</button></div>)}</div></section>}{generatedReportTeamSearch.trim() && <div className="sr-generated-team-results">{searchReportClubs(generatedReportTeamSearch, generatedReportDatabaseTeamsQuery === generatedReportTeamSearch.trim() ? generatedReportDatabaseTeams : []).map((item) => <div className="sr-generated-team-result" key={item.club}><button type="button" className="sr-generated-team-choice" onClick={() => selectReportTeam(item)}><ClubBadge club={item.club} size={25} /><span>{item.club}</span><small>{item.theme ? "Apply colours" : "Use badge"}</small></button><button type="button" className={`sr-generated-team-favorite${generatedReportFavoriteTeams.includes(item.club) ? " active" : ""}`} aria-label={`${generatedReportFavoriteTeams.includes(item.club) ? "Remove" : "Add"} ${item.club} ${generatedReportFavoriteTeams.includes(item.club) ? "from" : "to"} favourites`} title={generatedReportFavoriteTeams.includes(item.club) ? "Remove from favourites" : "Add to favourites"} onClick={() => toggleFavoriteTeam(item.club)}>{generatedReportFavoriteTeams.includes(item.club) ? "★" : "☆"}</button></div>)}{generatedReportDatabaseTeamsLoading && <p className="sr-generated-sidebar-hint">Loading teams from the player database…</p>}{generatedReportDatabaseTeamsQuery === generatedReportTeamSearch.trim() && !generatedReportDatabaseTeamsLoading && !searchReportClubs(generatedReportTeamSearch, generatedReportDatabaseTeams).length && <p className="sr-generated-sidebar-hint">No database team matched that search.</p>}</div>}<p className="sr-generated-sidebar-hint">Search only shows clubs found in your player database. Their badge and theme colours are applied together.</p><h3>Report colours</h3>{[["Accent", "accent"], ["Page background", "page"], ["Text", "ink"], ["Highlight", "highlight"]].map(([label, key]) => <label className="sr-generated-colour-row" key={key}><span>{label}</span><input type="color" aria-label={label} value={generatedReportTheme[key]} onChange={(event) => setGeneratedReportTheme((current) => ({ ...current, [key]: event.target.value }))} /></label>)}<p className="sr-generated-sidebar-hint">These colours also update saved dossier pages in this report.</p><h3>Save as template</h3><input className="sr-generated-template-name" value={generatedReportTemplateName} onChange={(event) => setGeneratedReportTemplateName(event.target.value)} placeholder="Template name" /><button type="button" className="sr-cyan" onClick={saveReportTemplate} disabled={!generatedReportTemplateName.trim()}>Save template</button></div> : generatedReportSidebarTab === "templates" ? <div className="sr-generated-sidebar-content"><h3>Saved templates</h3>{generatedReportTemplates.length ? generatedReportTemplates.map((item) => <div className="sr-generated-saved-entry" key={item.id}><strong>{item.name}</strong><button type="button" onClick={() => { setGeneratedReportTheme(item.theme); setGeneratedReportBrandClub(item.brandClub || ""); setGeneratedReportSidebarOpen(false); }}>Use template</button></div>) : <p>No templates saved yet.</p>}</div> : <div className="sr-generated-sidebar-content"><h3>Saved reports</h3>{generatedReportArchive.length ? generatedReportArchive.map((item) => <div className="sr-generated-saved-entry" key={item.id}><strong>{item.name}</strong><small>{item.savedAt ? new Date(item.savedAt).toLocaleString("en-GB") : "Saved report"}</small><button type="button" onClick={() => applySavedReport(item)}>Open saved report</button></div>) : <p>No saved reports yet. Use “Save report” to keep this version.</p>}</div>}</aside></>, document.body)}
      <article className="sr-generated-report-page sr-generated-cover">
        <div className="sr-generated-cover-kicker">{generatedReportBrandClub && <ClubName club={generatedReportBrandClub} size={24} />}<span>SCOUTPRO · PLAYER DOSSIER</span></div>
        <div className="sr-generated-cover-main"><div className="sr-generated-cover-photo"><img src={generatedPlayerPhoto} alt={reportData.player} onError={(event) => retryPhoto(event, reportData.player)} /></div><div><p className="sr-generated-eyebrow">PLAYER REPORT</p><h1>{reportData.player}</h1><p className="sr-generated-cover-club"><ClubName club={reportData.club} size={28} /></p><span>{reportData.position}</span></div></div>
        <div className="sr-generated-cover-facts">{[["Age", reportData.age], ["Nationality", reportData.nationality], ["Preferred foot", reportData.foot], ["Reports reviewed", reportData.reports.length]].map(([label, value]) => <div key={label}><span>{label}</span><strong>{label === "Nationality" ? <FlaggedNationality country={value}/> : value || "—"}</strong></div>)}</div>
        <div className="sr-generated-cover-footer"><span>Prepared {generatedAt}</span><span>Internal scouting report</span></div>
      </article>
      <article className="sr-generated-report-page sr-generated-overview-page">
        <div className="sr-overview-ribbon">PLAYER OVERVIEW</div>
        <div className="sr-overview-grid">
          <section className="sr-overview-player-card">
            <div className="sr-overview-player-identity"><img src={generatedPlayerPhoto} alt={reportData.player} onError={(event) => retryPhoto(event, reportData.player)} /><div><strong>{reportData.player}</strong><small>{reportData.position}</small></div></div>
            <div className="sr-overview-player-fields">{[["Club", "club", reportData.club], ["Age", "age", reportData.age], ["Foot", "foot", reportData.foot], ["Height", "height", reportData.height], ["Agent", "agent", reportData.agent], ["Contract", "contract", reportData.contractExpiry]].map(([label, key, fallback]) => <label key={key}><span>{label}</span><input aria-label={label} value={generatedReportOverviewDraft[key] ?? fallback ?? ""} placeholder={`Add ${label.toLowerCase()}`} onChange={(event) => updateOverview(key, event.target.value)} /></label>)}</div>
          </section>
          <section className="sr-overview-report-table"><h2>Scout Reports</h2><div className="sr-overview-table-scroll"><table><thead><tr>{["Date", "Playing for", "Against", "Grade", "Scout name"].map((label) => <th key={label}>{label}</th>)}</tr></thead><tbody>{overviewRows.length ? overviewRows.map((row, index) => <tr key={index}>{["date", "playingFor", "against", "verdict", "scout"].map((key) => <td key={key}><input aria-label={`Report ${index + 1} ${key === "verdict" ? "grade" : key}`} value={row[key] || ""} placeholder="—" onChange={(event) => setGeneratedReportOverviewDraft((current) => ({ ...current, reportRows: overviewRows.map((entry, rowIndex) => rowIndex === index ? { ...entry, [key]: event.target.value } : entry) }))} /></td>)}</tr>) : <tr><td colSpan="5">No published report rows yet. Add one below.</td></tr>}</tbody></table></div><button type="button" className="sr-overview-add-row" onClick={() => updateOverview("reportRows", [...overviewRows, { date: "", playingFor: reportData.club || "", against: "", verdict: "", scout: "" }])}>+ Add report row</button></section>
          <section className="sr-overview-career"><h2>Career History</h2><div className="sr-overview-table-scroll"><table><thead><tr>{["Season", "Team", "Minutes", "Goals", "Assists"].map((label) => <th key={label}>{label}</th>)}</tr></thead><tbody>{careerRows.map((row, index) => <tr key={index}>{["season", "team", "minutes", "goals", "assists"].map((key) => <td key={key}><input aria-label={`Career row ${index + 1} ${key}`} value={row[key] || ""} onChange={(event) => setGeneratedReportOverviewDraft((current) => ({ ...current, careerRows: careerRows.map((entry, rowIndex) => rowIndex === index ? { ...entry, [key]: event.target.value } : entry) }))} /></td>)}</tr>)}</tbody></table></div><button type="button" className="sr-overview-add-row" onClick={() => updateOverview("careerRows", [...careerRows, { season: "", team: "", minutes: "", goals: "", assists: "" }])}>+ Add career row</button></section>
          <div className="sr-overview-swot">{renderBullets("strengths", "Strengths", reportStrengths, setGeneratedReportStrengthsDraft)}{renderBullets("weaknesses", "Weaknesses", reportWeaknesses, setGeneratedReportWeaknessesDraft)}{renderBullets("opportunities", "Opportunities", generatedReportOpportunitiesDraft, setGeneratedReportOpportunitiesDraft)}{renderBullets("threats", "Threats", generatedReportThreatsDraft, setGeneratedReportThreatsDraft)}</div>
        </div>
      </article>
      <article className="sr-generated-report-page">
        <header className="sr-generated-page-heading"><span>01 · SCOUTING REPORT</span><h2>Summary of reports</h2><img className="sr-generated-page-player-photo" src={generatedPlayerPhoto} alt={reportData.player} onError={(event) => retryPhoto(event, reportData.player)} /></header>
        <section className="sr-generated-overview"><h3>Summary of reports</h3><textarea aria-label="Summary of reports" value={generatedReportSummaryDraft} onChange={(event) => setGeneratedReportSummaryDraft(event.target.value)} placeholder="Summarise the scouting reports for this player." /></section>
        <section className="sr-generated-grade-charts" aria-label="Average report grades"><article className="sr-generated-average-performance"><div><h3>Average performance</h3><strong>{averagePerformance === null ? "—" : averagePerformance.toFixed(1)}<small> / 5</small></strong></div><div className="sr-generated-grade-track"><span style={{ width: averagePerformance === null ? "0%" : `${averagePerformance / 5 * 100}%` }} /></div><small>{performanceValues.length} performance grade{performanceValues.length === 1 ? "" : "s"} from reports</small></article><article className="sr-generated-potential-chart"><div className="sr-generated-potential-heading"><h3>Potential grades</h3><small>{potentialTotal} graded report{potentialTotal === 1 ? "" : "s"}</small></div>{potentialTotal ? <div className="sr-generated-potential-bars">{potentialCounts.map(({ grade, count }) => <div key={grade}><b>{grade}</b><span><i style={{ width: `${count / maxPotentialCount * 100}%` }} /></span><small>{count}</small></div>)}</div> : <p className="sr-generated-empty">No potential grades recorded.</p>}</article></section>
        <section className="sr-generated-report-list"><h3>Source reports</h3>{reportData.reports.length ? reportData.reports.map((item, index) => { const report = item.report || item; return <div className="sr-generated-evidence" key={item.assignment_id || item.id || index}><div><strong>{item.fixture_summary || item.fixture || item.game || "Fixture not listed"}</strong><span>{item.completed_at || item.completedAt || item.date || "Date not listed"} · {item.scout || "Scout not listed"}</span></div><p>{report.conclusion || report.reasons || "No conclusion recorded for this report."}</p><small>Performance {report.performance || "—"}/5 · Potential {report.potential || "—"}</small></div>; }) : <p className="sr-generated-empty">No published reports were found for this player.</p>}</section>
        <footer className="sr-generated-page-footer"><span>ScoutPro · Internal analysis</span><span>01</span></footer>
      </article>
      <article className="sr-generated-report-page sr-generated-recommendation-page">
        <header className="sr-recommendation-topline"><span>PLAYER RECOMMENDATION</span><span>{reportData.club || "Club not set"} · {generatedAt}</span></header>
        <section className="sr-recommendation-hero">
          <div className="sr-recommendation-player"><img src={generatedPlayerPhoto} alt={reportData.player} onError={(event) => retryPhoto(event, reportData.player)} /><div><p><ClubName club={reportData.club} size={20} /> · {reportData.position || "Player"}</p><h2>{reportData.player}</h2><span className="sr-recommendation-player-details">{reportData.age ? `${reportData.age} years` : ""}{reportData.nationality && <>{reportData.age ? " · " : ""}<FlaggedNationality country={reportData.nationality}/></>}{reportData.height && <>{reportData.age || reportData.nationality ? " · " : ""}{reportData.height} cm</>}</span></div></div>
          <div className="sr-recommendation-decision"><label><span>Recommendation</span><div className={`sr-recommendation-verdict sr-verdict-${String(generatedReportOverviewDraft.recommendation || "Monitor").toLowerCase()}`}><i aria-hidden="true"/><select aria-label="Recommendation" value={generatedReportOverviewDraft.recommendation || "Monitor"} onChange={(event) => updateOverview("recommendation", event.target.value)}><option>Sign</option><option>Monitor</option><option>Pass</option></select></div></label><textarea aria-label="Recommendation rationale" value={generatedReportOverviewDraft.recommendationRationale || ""} onChange={(event) => updateOverview("recommendationRationale", event.target.value)} placeholder="Add the reason for this recommendation." /></div>
        </section>
        <div className="sr-recommendation-columns">
          <div className="sr-recommendation-main">
            <section className="sr-recommendation-case"><h3>The case</h3><input aria-label="Recommendation case headline" value={generatedReportOverviewDraft.recommendationHeadline ?? "Recruitment case"} onChange={(event) => updateOverview("recommendationHeadline", event.target.value)} /><textarea aria-label="Recommendation case summary" value={generatedReportOverviewDraft.recommendationCase ?? generatedReportSummaryDraft} onChange={(event) => updateOverview("recommendationCase", event.target.value)} placeholder="Summarise the case for this player." /></section>
            <section className="sr-recommendation-fit"><h3>Fit assessment</h3><div className="sr-recommendation-fit-rows">{recommendationFitRows.map((row, index) => <div className="sr-recommendation-fit-row" key={`${row.area}-${index}`}><input aria-label={`Fit area ${index + 1}`} value={row.area || ""} onChange={(event) => updateOverview("recommendationFitRows", recommendationFitRows.map((entry, rowIndex) => rowIndex === index ? { ...entry, area: event.target.value } : entry))} /><span className={`sr-recommendation-rating sr-rating-${String(row.rating || "Not assessed").toLowerCase().replace(/\s+/g, "-")}`}><i aria-hidden="true"/><select aria-label={`${row.area || "Fit"} assessment`} value={row.rating || "Not assessed"} onChange={(event) => updateOverview("recommendationFitRows", recommendationFitRows.map((entry, rowIndex) => rowIndex === index ? { ...entry, rating: event.target.value } : entry))}><option>Strong</option><option>Moderate</option><option>Weak</option><option>Not assessed</option></select></span><textarea aria-label={`${row.area || "Fit"} notes`} value={row.note || ""} onChange={(event) => updateOverview("recommendationFitRows", recommendationFitRows.map((entry, rowIndex) => rowIndex === index ? { ...entry, note: event.target.value } : entry))} /></div>)}</div></section>
          </div>
          <aside className="sr-recommendation-side">
            <section className="sr-recommendation-now"><h3>Transfer snapshot</h3>{[["Estimated fee", "recommendationValue", ""], ["Wage", "recommendationWage", ""], ["Contract", "recommendationContract", reportData.contractExpiry || "Not recorded"]].map(([label, key, fallback]) => <label key={key}><span>{label}</span><input aria-label={label} value={generatedReportOverviewDraft[key] ?? fallback} onChange={(event) => updateOverview(key, event.target.value)} placeholder="Add detail" /></label>)}</section>
            <section className="sr-recommendation-now"><h3>Availability</h3>{[["Fitness", "recommendationFitness", ""], ["Injury record", "recommendationInjuryRecord", ""]].map(([label, key, fallback]) => <label key={key}><span>{label}</span><input aria-label={label} value={generatedReportOverviewDraft[key] ?? fallback} onChange={(event) => updateOverview(key, event.target.value)} placeholder="Add detail" /></label>)}</section>
            <section className="sr-recommendation-need"><h3>Squad need</h3><textarea aria-label="Squad need" value={generatedReportOverviewDraft.recommendationNeed || ""} onChange={(event) => updateOverview("recommendationNeed", event.target.value)} placeholder="Describe the squad need this player could address." /></section>
            <section className="sr-recommendation-action"><h3>Recruitment action</h3><label><span>Next step</span><select aria-label="Next recruitment step" value={generatedReportOverviewDraft.recommendationNextStep || "Arrange further scouting"} onChange={(event) => updateOverview("recommendationNextStep", event.target.value)}><option>Arrange further scouting</option><option>Check availability</option><option>Discuss internally</option><option>Make an offer</option><option>Continue monitoring</option></select></label><div><label><span>Owner</span><input aria-label="Action owner" value={generatedReportOverviewDraft.recommendationOwner || ""} onChange={(event) => updateOverview("recommendationOwner", event.target.value)} placeholder="Assign owner" /></label><label><span>Review date</span><input aria-label="Review date" type="date" value={generatedReportOverviewDraft.recommendationReviewDate || ""} onChange={(event) => updateOverview("recommendationReviewDate", event.target.value)} /></label></div></section>
            <section className="sr-recommendation-risk"><h3>Key risks</h3><textarea aria-label="Key risks" value={generatedReportOverviewDraft.recommendationRisks || ""} onChange={(event) => updateOverview("recommendationRisks", event.target.value)} placeholder="Add key recruitment or player risks." /></section>
            <section className="sr-recommendation-source"><span>Evidence used</span><strong>{reportData.reports.length} published report{reportData.reports.length === 1 ? "" : "s"}</strong><small>{averagePerformance === null ? "Performance grade not recorded" : `Average performance ${averagePerformance.toFixed(1)} / 5`}{potentialTotal ? ` · ${potentialTotal} potential grade${potentialTotal === 1 ? "" : "s"}` : ""}</small><label><span>Evidence confidence</span><select aria-label="Evidence confidence" value={generatedReportOverviewDraft.recommendationConfidence || (reportData.reports.length >= 4 ? "High" : reportData.reports.length >= 2 ? "Moderate" : "Low")} onChange={(event) => updateOverview("recommendationConfidence", event.target.value)}><option>Low</option><option>Moderate</option><option>High</option></select></label></section>
          </aside>
        </div>
        <footer className="sr-generated-page-footer"><span>ScoutPro · Internal recommendation</span><span>{generatedAt}</span></footer>
      </article>
      <article className="sr-generated-report-page sr-generated-dossier-picker-page">
        <header className="sr-generated-page-heading"><span>02 · PLAYER DATA</span><h2>Player data and saved visuals</h2><p>Choose a saved player dossier to include its charts in this report.</p><img className="sr-generated-page-player-photo" src={generatedPlayerPhoto} alt={reportData.player} onError={(event) => retryPhoto(event, reportData.player)} /></header>
        <section className="sr-generated-saved-dossier-picker">
          <label className="sr-generated-dossier-search"><span>Search saved dossiers</span><input type="search" value={generatedReportDossierSearch} onChange={(event) => setGeneratedReportDossierSearch(event.target.value)} placeholder="Search by player or dossier name" /></label>
          <label className="sr-generated-dossier-select"><span>Select a saved dossier</span><select value="" onChange={(event) => { const id = event.target.value; if (id && !selectedDossierIds.includes(id)) setGeneratedReportOverviewDraft((current) => ({ ...current, dossierIds: [...(current.dossierIds || []), id] })); }}><option value="">Choose a dossier…</option>{filteredPlayerDossiers.map((item) => <option key={item.id} value={String(item.id)}>{item.player || "Player"} — {item.name || "Saved dossier"} ({(item.items || []).length} chart{(item.items || []).length === 1 ? "" : "s"})</option>)}</select></label>
          {selectedPlayerDossiers.length > 0 ? <div className="sr-generated-selected-dossiers"><strong>Added to this report</strong>{selectedPlayerDossiers.map((item) => <div key={item.id}><span>{item.player || "Player"} — {item.name || "Saved dossier"}</span><button type="button" className="sr-outline" onClick={() => setGeneratedReportOverviewDraft((current) => ({ ...current, dossierIds: (current.dossierIds || []).filter((id) => String(id) !== String(item.id)) }))}>Remove</button></div>)}</div> : <p className="sr-generated-dossier-empty">{savedPlayerDossiers.length ? "Choose a saved dossier above to add its charts." : "No saved player dossiers found in this account yet. Create and save one in the player chart builder first."}</p>}
          <button type="button" className="sr-outline" onClick={() => setGeneratedReportChartBuilderOpen(true)}>Create a new player dossier</button>
        </section>
        <section className="sr-generated-data-facts">{[["Club", reportData.club], ["Position", reportData.position], ["Date of birth", reportData.dob], ["Age", reportData.age], ["Nationality", reportData.nationality], ["Preferred foot", reportData.foot], ["Height", reportData.height], ["Contract expiry", reportData.contractExpiry]].map(([label, value]) => <div key={label}><span>{label}</span><strong>{label === "Nationality" ? <FlaggedNationality country={value}/> : value || "—"}</strong></div>)}</section>
        <footer className="sr-generated-page-footer"><span>ScoutPro · Internal analysis</span><span>02</span></footer>
      </article>
      {selectedPlayerDossiers.map((item) => { const savedCharts = item.items || []; const sheetHeight = Math.max(470, ...savedCharts.map((chart) => (Number(chart.y) || 0) + (Number(chart.height) || 460) + 28)) + 120; const reportPalette = { ...(item.appearance?.palette || {}), accent: generatedReportTheme.accent, page: generatedReportTheme.page, ink: generatedReportTheme.ink, muted: generatedReportTheme.ink, line: generatedReportTheme.highlight, soft: generatedReportTheme.page }; const themedDossier = { ...item, appearance: { ...(item.appearance || {}), accent: generatedReportTheme.accent, palette: reportPalette } }; return <article className="sr-generated-report-page sr-generated-dossier-insert-page" key={item.id} style={{ height: `${sheetHeight}px`, minHeight: "0", "--saved-player-sheet-height": `${sheetHeight}px` }}><SavedPlayerDossierPreview dossier={themedDossier}/></article>; })}
    </main>;
  }
  if (profile)
    return (
      <main className="sr-page sr-profile-page">
        <button
          className="sr-back"
          onClick={() => {
            if (
              localStorage.getItem("scoutingProfileOrigin") === "shortlists"
            ) {
              localStorage.removeItem("scoutingProfilePlayer");
              localStorage.removeItem("scoutingProfileOrigin");
              localStorage.removeItem("scoutingProfileReturnPath");
              nav("/shortlists");
            } else if (localStorage.getItem("scoutingProfileOrigin") === "squad-plan") {
              const returnPath = localStorage.getItem("scoutingProfileReturnPath") || "/squad-plan?new=1";
              localStorage.removeItem("scoutingProfilePlayer");
              localStorage.removeItem("scoutingProfileOrigin");
              localStorage.removeItem("scoutingProfileReturnPath");
              nav(returnPath);
            } else if (localStorage.getItem("scoutingProfileOrigin") === "scout-report-page") {
              localStorage.removeItem("scoutingProfilePlayer");
              localStorage.removeItem("scoutingProfileOrigin");
              localStorage.removeItem("scoutingProfileReturnPath");
              setProfile(null);
              nav("/scout-report");
            } else if (profileReturnReport || localStorage.getItem("scoutingProfileOrigin") === "scout-report-detail") {
              let savedReport = profileReturnReport;
              if (!savedReport) {
                try { savedReport = JSON.parse(sessionStorage.getItem("scoutingActiveReport") || "null"); } catch {}
              }
              localStorage.removeItem("scoutingProfilePlayer");
              localStorage.removeItem("scoutingProfileOrigin");
              localStorage.removeItem("scoutingProfileReturnPath");
              setProfile(null);
              setProfileReturnReport(null);
              if (savedReport?.active) {
                setActive(savedReport.active);
                setReport(savedReport.report || savedReport.active.report || empty);
              }
            } else {
              localStorage.removeItem("scoutingProfilePlayer");
              localStorage.removeItem("scoutingProfileOrigin");
              localStorage.removeItem("scoutingProfileReturnPath");
              setProfile(null);
            }
          }}
        >
          ‹{" "}
          {localStorage.getItem("scoutingProfileOrigin") === "shortlists"
            ? "Back to previous page"
            : profileReturnReport || localStorage.getItem("scoutingProfileOrigin") === "scout-report-detail"
              ? "Back to Scout Report"
            : localStorage.getItem("scoutingProfileOrigin") === "squad-plan"
              ? "Back to Squad Analysis"
            : localStorage.getItem("scoutingProfileOrigin") === "scout-report-page"
              ? "Back to Scout Report"
              : "Back to assignments"}
        </button>
        <section className="sr-profile-head">
          <div>
            <div className="sr-kicker">PLAYER PROFILE</div>
            <h1>{profile.player}</h1>
            <p>
              <ClubName club={clubName} /> ·{" "}
              {dataValue("Playing Position", "Primary Position", "Position", "playing_position", "primary_position", "position")}
            </p>
          </div>
          <div className="sr-profile-head-actions">
          <button className="sr-outline" type="button" onClick={() => {
            const sections = Object.fromEntries(profileSummarySections.map((section) => [section.key, section.summary]));
            const reportSnapshot = { player: profile.player, playerId: profile.playerId || profile.player_id || null, profile: { ...profile }, playerData: playerData ? { ...playerData } : null, reports: summaryReports.map((item) => ({ ...item, report: { ...(item.report || item) } })), summary: shownPlayerSummary || "", sections, club: clubName, position: mainPosition, age: ageFromDob(dataValue(...playerDobKeys)) ?? dataValue("Age", "age"), nationality: dataValue("Nationality", "nationality"), foot: reportFoot || dataValue("Dominant Foot", "Preferred Foot", "preferred_foot"), dob: dataValue(...playerDobKeys), height: dataValue("Height", "height"), contractExpiry: dataValue("Contract Expiry", "contract_expiry"), photo: playerPhotoFor({ ...profile, ...(playerData || {}) }) };
            setGeneratedPlayerReportData(reportSnapshot);
            setGeneratedReportEditsKey("");
            setGeneratedPlayerReportOpen(true);
            try { localStorage.setItem(generatedReportStorageKey, JSON.stringify(reportSnapshot)); localStorage.setItem(`${generatedReportStorageKey}:open`, "true"); } catch {}
          }}>
            Generate Player Report
          </button>
          <button className="sr-cyan" onClick={() => {
            try {
              sessionStorage.setItem("scoutingCreateAssignmentPlayer", JSON.stringify({
                name: profile.player,
                playerId: profile.playerId || profile.player_id || profile["Player Id"] || null,
                club: clubName === "—" ? "" : clubName,
                position: mainPosition === "—" ? "" : mainPosition,
              }));
            } catch {}
            nav("/create-assignment", { state: { returnTo: "/scouting-reports" } });
          }}>
            Create Assignment
          </button>
          </div>
        </section>
        <section className="sr-profile-summary sr-player-banner">
          <div className="sr-player-banner-identity">
            <div className="sr-avatar">
              <img
                src={playerPhotoFor({ ...profile, ...(playerData || {}) })}
                alt=""
                onLoad={(e) => { e.currentTarget.nextElementSibling.style.display = "none"; }}
                onError={(e) => retryPhoto(e, playerData?.Name || playerData?.name || profile.player)}
              />
              <span>{profile.player.slice(0, 2).toUpperCase()}</span>
              <label className="sr-add-photo" title={profileHasDirectPhoto ? "Replace player photo" : "Add player photo"} aria-label={profileHasDirectPhoto ? "Replace player photo" : "Add player photo"}><input type="file" accept="image/*" onChange={uploadProfilePhoto} disabled={photoUploading} />{photoUploading ? "…" : profileHasDirectPhoto ? "↻" : "+"}</label>
            </div>
            <div>
              <h2>{profile.player}</h2>
              <p className="sr-player-club"><ClubName club={clubName} externalUrl={clubBadge !== "—" ? clubBadge : undefined} size={24} /></p>
              <small>{[...new Map([
                ...items.filter((x) => x.player === profile.player && x.status === "Published"),
                ...sharedReports.filter((x) => x.player === profile.player).map((x) => ({ ...x, id: x.assignment_id || x.id, report: x.report, status: "Published", club: clubFromReport(x.player_club, x.playerClub, x.team, x.Team, x.report?.player_club, x.report?.playerClub, x.report?.club, x.report?.Club, x.report?.team, x.report?.Team), date: x.completed_at, game: x.fixture_summary, scout: x.scout })),
              ].map((x) => [x.id, x])).values()].length} published reports</small>
              {photoStatus && <small className="sr-photo-status">{photoStatus}</small>}
            </div>
          </div>
          <div className="sr-player-banner-facts">
            <div><span>DOB</span><strong>{dataValue("DOB", "Date of Birth", "date_of_birth", "dateOfBirth", "dob", "birth_date", "birthDate")}</strong></div>
            <div><span>Nationality</span><strong><FlaggedNationality country={dataValue("Nationality", "nationality", "Country", "country")}/></strong></div>
          </div>
          {canUseFullTools && <button className="sr-outline sr-player-banner-shortlist" onClick={() => {
            const lists = appState?.shortlists || [];
            setSelectedShortlist(lists[0]?.id || "");
            setShortlistPicker(true);
          }}>Add to Shortlist</button>}
        </section>
        <section className="sr-profile-layout">
          <div className="sr-profile-info-column">
            <section className="sr-player-details">
            <h2>Player Information</h2>
            <div className="sr-detail-list">
              {[
                ["Name", ["Name", "name"]],
                ["Club", ["club", "Club", "team", "Team"]],
                ["DOB", ["DOB", "Date of Birth", "date_of_birth", "dateOfBirth", "dob", "birth_date", "birthDate"]],
                ["Age", ["Age", "age"]],
                ["Nationality", ["Nationality", "nationality"]],
                [
                  "Dominant Foot",
                  ["Dominant Foot", "Preferred Foot", "preferred_foot"],
                ],
                ["Contract Expiry", ["Contract Expiry", "contract_expiry"]],
                ["Height", ["Height", "height"]],
                [
                  "Position",
                  [
                    "Playing Position",
                    "Primary Position",
                    "Position",
                    "playing_position",
                    "primary_position",
                    "position",
                  ],
                ],
                ["Agent", ["Agent", "agent"]],
              ].map(([label, keys]) => (
                <div className="sr-detail-row" key={label}>
                  <strong>{label}:</strong>
                  <span>
                    {label === "Name" ? (
                      profile.player || dataValue(...keys)
                    ) : label === "Club" ? (
                      <ClubName club={dataValue(...keys)} size={20} />
                    ) : label === "Age" ? (
                      ageFromDob(dataValue(...playerDobKeys)) ?? dataValue(...keys)
                    ) : label === "Dominant Foot" ? (
                      reportFoot || dataValue(...keys)
                    ) : label === "Nationality" ? (
                      <FlaggedNationality country={dataValue(...keys)} />
                    ) : (
                      dataValue(...keys)
                    )}
                  </span>
                </div>
              ))}
            </div>
            {playerDataLoading && <p className="sr-player-data-notice" role="status">Loading player details…</p>}
            {!playerDataLoading && playerDataError && <p className="sr-player-data-notice error" role="alert">Could not load player details: {playerDataError}</p>}
            {!playerDataLoading && !playerDataError && !playerData && <div className="sr-player-data-notice"><p>The report is available, but no matching player record was found in the master player database. Add their missing details below so their DOB and age can appear on the profile.</p><button type="button" className="sr-outline" onClick={() => setProfilePlayerFormOpen((open) => !open)} disabled={addingProfilePlayer}>{profilePlayerFormOpen ? "Close player details" : "Add this player to the database"}</button>{profilePlayerFormOpen && <><div className="sr-form-grid" style={{ marginTop: 14 }}><label className="sr-field"><span>Date of birth</span><input type="date" value={missingPlayerDob} onChange={(event) => setMissingPlayerDob(event.target.value)} /></label><label className="sr-field"><span>Nationality</span><input value={missingPlayerNationality} onChange={(event) => setMissingPlayerNationality(event.target.value)} />{missingPlayerNationality && <small className="sr-nationality-preview"><FlaggedNationality country={missingPlayerNationality}/></small>}</label><label className="sr-field"><span>Preferred foot</span><select value={missingPlayerFoot} onChange={(event) => setMissingPlayerFoot(event.target.value)}><option value="">Select</option><option>Right</option><option>Left</option><option>Both</option></select></label></div><button type="button" className="sr-cyan" onClick={addProfilePlayerToMaster} disabled={addingProfilePlayer}>{addingProfilePlayer ? "Adding player…" : "Save player to database"}</button></>}{profilePlayerSaveMessage && <p role="status">{profilePlayerSaveMessage}</p>}</div>}
            </section>
        <section className="sr-profile-position" aria-label={`Player main position: ${mainPosition && mainPosition !== "—" ? mainPosition : "not available"}`}>
          <svg className="sr-position-pitch" viewBox="0 0 560 360" role="img" aria-label={`Football pitch showing ${mainPosition && mainPosition !== "—" ? `the main position ${mainPosition}` : "no main position set"}`}>
            <rect className="sr-position-pitch-surface" x="20" y="12" width="520" height="336" rx="16" />
            <rect className="sr-position-pitch-line" x="20" y="12" width="520" height="336" rx="16" />
            <line className="sr-position-pitch-line" x1="280" y1="12" x2="280" y2="348" />
            <circle className="sr-position-pitch-line" cx="280" cy="180" r="47" />
            <circle className="sr-position-pitch-spot" cx="280" cy="180" r="3" />
            <rect className="sr-position-pitch-line" x="20" y="86" width="82" height="188" />
            <rect className="sr-position-pitch-line" x="20" y="133" width="38" height="94" />
            <path className="sr-position-pitch-line" d="M102 143 A38 38 0 0 1 102 217" />
            <rect className="sr-position-pitch-line" x="458" y="86" width="82" height="188" />
            <rect className="sr-position-pitch-line" x="502" y="133" width="38" height="94" />
            <path className="sr-position-pitch-line" d="M458 143 A38 38 0 0 0 458 217" />
            {mainPositionPoint && <g className="sr-position-marker" transform={`translate(${mainPositionPoint[0]} ${mainPositionPoint[1]})`}>
              <circle className="sr-position-marker-halo" r="23" />
              <circle className="sr-position-marker-core" r="16" />
            </g>}
          </svg>
        </section>
          </div>
          <section className="sr-profile-content">
            <div className="sr-profile-view-tabs" role="tablist" aria-label="Player profile content">
              <button type="button" role="tab" aria-selected={profileContentTab === "reports"} className={profileContentTab === "reports" ? "active" : ""} onClick={() => setProfileContentTab("reports")}>Reports</button>
              <button type="button" role="tab" aria-selected={profileContentTab === "summary"} className={profileContentTab === "summary" ? "active" : ""} onClick={() => setProfileContentTab("summary")}>Player Summary</button>
            </div>
            {profileContentTab === "reports" ? <div className="sr-profile-reports" role="tabpanel">
            <h2>Reports</h2>
            <div className="sr-report-table">
              <div className="sr-table-head">
                <span>Date</span>
                <span>Fixture</span>
                <span>Scout</span>
                <span>Potential</span>
                <span>Performance</span>
                <span>Status</span>
              </div>
              {[...new Map([
                ...items.filter((x) => x.player === profile.player),
                ...sharedReports.filter((x) => x.player === profile.player).map((x) => ({ ...x, id: x.assignment_id || x.id, report: x.report, status: "Published", club: clubFromReport(x.player_club, x.playerClub, x.team, x.Team, x.report?.player_club, x.report?.playerClub, x.report?.club, x.report?.Club, x.report?.team, x.report?.Team), date: x.completed_at, game: x.fixture_summary, scout: x.scout })),
              ].map((x) => [x.id, x])).values()]
                .map((x) => (
                  <button
                    className="sr-table-row"
                    key={x.id}
                    onClick={() => openReport(x)}
                  >
                    <span>{x.completed_at || x.completedAt || x.date || "—"}</span>
                    <span>{fixtureLabel(x) || "—"}</span>
                    <span>{x.scout || "—"}</span>
                    <span>{x.report?.potential || "—"}</span>
                    <span>{x.report?.performance || "—"}</span>
                    <span>{x.status}</span>
                  </button>
                ))}
            </div>
          </div> : <div className="sr-profile-player-summary" role="tabpanel">
            <div className="sr-summary-heading">
              <div><h2>Player Summary</h2><p>Combined view of published scouting reports</p></div>
            </div>
            <div className="sr-summary-kpis">
              <article><span>Most Common Potential Grade</span><strong>{commonPotentialGrade?.[0] || "—"}</strong><small>{commonPotentialGrade ? `${commonPotentialGrade[1]} of ${summaryReports.length} reports` : "No potential grades yet"}</small></article>
              <article><span>Average Performance</span><strong>{averagePerformance == null ? "—" : averagePerformance.toFixed(1)}</strong><small>{performanceGrades.length ? `From ${performanceGrades.length} rated reports` : "No performance grades yet"}</small></article>
              <article><span>Reports Included</span><strong>{summaryReports.length}</strong><small>Published reports</small></article>
            </div>
            <div className="sr-summary-columns">
              <section className="sr-summary-card sr-grade-matrix-card">
                <h3>Potential vs Performance</h3>
                <p className="sr-summary-caption">Report count by potential grade and performance rating</p>
                <div className="sr-grade-matrix" role="table" aria-label="Potential versus performance report counts">
                  <div className="sr-grade-matrix-row header" role="row"><span>Grade</span>{[1, 2, 3, 4, 5].map((rating) => <span key={rating}>{rating}</span>)}</div>
                  {gradeMatrix.map(({ grade, counts }) => <div className="sr-grade-matrix-row" role="row" key={grade}><strong>{grade}</strong>{counts.map((count, index) => <span className={count ? "has-count" : ""} key={`${grade}-${index}`}>{count || ""}</span>)}</div>)}
                </div>
              </section>
              {summaryEditing ? <section className="sr-summary-card sr-summary-overview">
                <div className="sr-summary-section-title"><h3>Overview</h3><button type="button" className="sr-outline" onClick={() => setSummaryDraft(generatedPlayerSummary)}>Use Report Summary</button></div>
                <textarea aria-label="Player summary overview" value={summaryDraft} onChange={(event) => setSummaryDraft(event.target.value)} rows={5} />
                <div className="sr-summary-actions"><button className="sr-outline" type="button" onClick={() => { setSummaryDraft(shownPlayerSummary); setSummaryEditing(false); }}>Cancel</button><button className="sr-cyan" type="button" onClick={savePlayerSummary}>Save Overview</button></div>
              </section> : <section className="sr-summary-card sr-summary-overview"><h3>Overview</h3><p>{shownPlayerSummary || "No summary yet. Use Edit Overview to add one."}</p></section>}
            </div>
            <div className="sr-summary-observations">
              {profileSummarySections.filter((section) => section.summary).map((section) => <section className="sr-summary-card" key={section.key}>
                <h3>{section.title}</h3><p>{section.summary}</p>
              </section>)}
              {!summaryReports.length && <p className="sr-summary-empty">Published reports will appear here once available.</p>}
            </div>
            <section className="sr-summary-card sr-contradictions">
              <h3>Contradiction</h3>
              {contradictions.length ? <ul>{contradictions.map(({ trait, positive, negative }) => <li key={trait}><span className="sr-contradiction-text">{`Reports differ on ${trait.toLowerCase()}: concerns include ${negative.map((text) => `“${text}”`).join(" and ")}, while positive assessments include ${positive.map((text) => `“${text}”`).join(" and ")}.`}</span></li>)}</ul> : <p>{summaryReports.length ? "No clear contradictions were detected." : "No reports to compare yet."}</p>}
            </section>
          </div>}
          </section>
        </section>
        {shortlistPicker && (
          <div className="sr-modal" onClick={() => setShortlistPicker(false)}>
            <section
              className="sr-form sr-shortlist-picker"
              onClick={(e) => e.stopPropagation()}
            >
              <div className="sr-form-head">
                <h2>Add to Shortlist</h2>
                <button
                  className="sr-close"
                  onClick={() => setShortlistPicker(false)}
                >
                  ×
                </button>
              </div>
              <label className="sr-field">
                <span>Shortlist</span>
                <select
                  value={selectedShortlist}
                  onChange={(e) => setSelectedShortlist(e.target.value)}
                >
                  <option value="">Select shortlist</option>
                  {(appState?.shortlists || []).map((x) => (
                    <option key={x.id} value={x.id}>
                      {x.name}
                    </option>
                  ))}
                </select>
              </label>
              <label className="sr-field">
                <span>Position</span>
                <select
                  value={selectedPosition}
                  onChange={(e) => setSelectedPosition(e.target.value)}
                >
                  {shortlistPositions.map((x) => (
                    <option key={x} value={`${x}-0`}>
                      {x}
                    </option>
                  ))}
                </select>
              </label>
              <button
                className="sr-cyan"
                disabled={!selectedShortlist}
                onClick={addProfileToShortlist}
              >
                Add Player
              </button>
            </section>
          </div>
        )}
        {reportPage}
      </main>
    );
  return (
    <main className="sr-page">
      <section className="sr-dashboard-head">
        <div>
          <div className="sr-kicker">SCOUTING PLATFORM</div>
          <h1>Reports and Assignments</h1>
          <p>Manage player observations and complete your scouting reports.</p>
        </div>
        <div className="sr-head-actions">
          <div className="sr-player-search-wrap">
            <input
              className="sr-player-search"
              placeholder="Search player..."
              value={playerSearch}
              onChange={(e) => setPlayerSearch(e.target.value)}
            />
            {!!playerMatches.length && (
              <div className="sr-player-search-results">
                {playerMatches.map((p) => {
                  const name = p.Name || p.name;
                  return (
                    <button
                      key={p.id || name}
                      onClick={() => {
                        setProfile({
                          ...p,
                          player: name,
                          club: p.club || p.Club || p.team || p.Team,
                        });
                        setPlayerSearch("");
                        setPlayerMatches([]);
                        localStorage.setItem("scoutingProfileOrigin", "assignments");
                      }}
                    >
                      {name}
                      <small>
                        <ClubName club={p.club || p.Club || p.team || p.Team} size={16} />
                      </small>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
          <div className="sr-page-actions-menu" ref={actionsMenuRef}>
            <button type="button" className={`sr-outline sr-page-actions-trigger ${actionsMenuOpen ? "selected" : ""}`} aria-haspopup="menu" aria-expanded={actionsMenuOpen} onClick={() => setActionsMenuOpen((open) => !open)}>
              More <span aria-hidden="true">▾</span>
            </button>
            {actionsMenuOpen && <div className="sr-page-actions-dropdown" role="menu">
              <button type="button" role="menuitem" onClick={() => { setDashboardView(dashboardView === "checker" ? "reports" : "checker"); setActionsMenuOpen(false); }}>{dashboardView === "checker" ? "Reports and Assignments" : "Profile Checker"}</button>
              <button type="button" role="menuitem" onClick={() => { setActionsMenuOpen(false); nav("/shortlists"); }}>View Shortlists</button>
              <button type="button" role="menuitem" onClick={() => { setActionsMenuOpen(false); setReportImportOpen(true); }}>Import Reports</button>
              <button type="button" role="menuitem" disabled={!profileCandidates.length} onClick={() => { setActionsMenuOpen(false); setVisualDesignerOpen(true); }}>Visual Report Designer</button>
            </div>}
          </div>
          <button className="sr-cyan" onClick={() => nav("/create-assignment", { state: { returnTo: "/scouting-reports", returnState: { resetScoutingReportsProfile: true } } })}>
            Create New Assignment
          </button>
        </div>
      </section>
      {importNotice && <div className="sr-import-notice" role="status"><span>{importNotice}</span><button type="button" onClick={() => { setDashboardView("reports"); setTab("My Assignments"); setImportNotice(""); }}>Review drafts</button><button type="button" className="sr-import-notice-close" onClick={() => setImportNotice("")} aria-label="Dismiss">×</button></div>}
      {deleteError && <p className="sr-publish-error" role="alert">{deleteError}</p>}
      {dashboardView === "reports" && <><input
        className="sr-search"
        placeholder="Search scout or player..."
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter") searchPlayer();
        }}
      />
      <section className="sr-tabs">
        {["My Assignments", "All Assigned", "Published"].map((x) => (
          <button className={tab === x ? "selected" : ""} onClick={() => setTab(x)} key={x}>{x}</button>
        ))}
      </section>
      <div className="sr-section-line"><h2>{tab}</h2><span>{shown.length} assignments</span></div>
      <section className="sr-grid">
        {shown.map((x) => (
          <article className="sr-card" key={x.id} onClick={() => { setProfile(null); openReport(x); }}>
            <div className="sr-card-top"><span className="sr-card-status">{x.status}</span>{(String(x.status || "").toLowerCase() === "published" ? String(x.author_id || "") === String(user?.id || "") : String(x.createdById || x.created_by || "") === String(user?.id || "") || Boolean(x.importSource)) && <button className="sr-trash" onClick={(e) => { e.stopPropagation(); deleteAssignment(x); }}>Delete</button>}</div>
            {x.fixtureGroupId ? (() => {
              const fixtureName = x.fixtureAssignmentTitle || x.fixtureGroupFixture || x.game || "Fixture assignment";
              const teams = fixtureTeams(fixtureName);
              const fixtureDate = x.games?.[0]?.date || x.fixtureDates?.[0] || x.date;
              return <>
                <div className="sr-assignment-player-link sr-assignment-fixture-heading">
                  {teams.length === 2 ? <><span><ClubBadge club={teams[0]} size={27} />{teams[0]}</span><b>vs</b><span><ClubBadge club={teams[1]} size={27} />{teams[1]}</span></> : fixtureName}
                </div>
                <p className="sr-fixture-assigned-players"><strong>{x.fixtureGroupCount || x.fixtureGroupPlayers?.length || 0} players:</strong> {(x.fixtureGroupPlayers || []).map((person) => person.player).join(", ")}</p>
                <div className="sr-fixture">{fixtureDate || "Date not added"}</div>
              </>;
            })() : <>
              <button type="button" className="sr-assignment-player-link" onClick={(e) => {
                e.stopPropagation();
                setProfileReturnReport(null);
                try { localStorage.setItem("scoutingProfileOrigin", "assignments"); } catch {}
                setProfile({ ...x, player: String(x.player || "").trim() });
              }}>{x.player}</button>
              <p><ClubName club={clubFromReport(x.player_club, x.playerClub, x.club, x.Club, x.team, x.Team) || profilePlayerDirectory[normalizePlayerName(x.player)]?.club} /> · {x.position || "Position not added"}</p>
              <div className="sr-fixture">{cardFixtureLabel(x)}</div>
            </>}
            <div className="sr-card-meta"><span>{x.date || "Date not added"}</span><span>{normalizeImportedViewing(x.viewing)}</span><span>Scout: {x.scout || "Unassigned"}</span></div>
          </article>
        ))}
      </section>
      {!shown.length && <div className="sr-empty">No assignments found.</div>}</>}
      {dashboardView === "checker" && <section className="sr-profile-checker">
        <button type="button" className="sr-checker-back" onClick={() => { setDashboardView("reports"); setProfileResults([]); setProfileQuery(""); }}>← Back to Assignments</button>
        <div className="sr-profile-checker-head">
          <div>
            <div className="sr-kicker">PROFILE CHECKER</div>
            <h2>Find players from your reports</h2>
            <p>Describe the profile you need and we’ll rank published reports against those criteria.</p>
          </div>
          <span className="sr-profile-checker-count">{profileCandidates.length} reports scanned</span>
        </div>
        <div className="sr-profile-checker-search">
          <input
            className="sr-search"
            placeholder="e.g. left-footed centre-back strong in duels and good in possession"
            value={profileQuery}
            onChange={(e) => setProfileQuery(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter") runProfileCheck(); }}
          />
          <button className="sr-cyan" onClick={runProfileCheck}>Check Profile</button>
        </div>
        <div className="sr-profile-filters">
          <select value={profileFilters.foot} onChange={(e) => setProfileFilters({ ...profileFilters, foot: e.target.value })}><option value="">Any foot</option><option>Right</option><option>Left</option><option>Both</option></select>
          <select value={profileFilters.age} onChange={(e) => setProfileFilters({ ...profileFilters, age: e.target.value })}><option value="">Any age</option><option value="under21">Under 21</option><option value="21to24">21–24</option><option value="25to29">25–29</option><option value="30plus">30+</option></select>
          <select value={profileFilters.position} onChange={(e) => setProfileFilters({ ...profileFilters, position: e.target.value })}><option value="">Any position</option>{["GK","LB","LCB","CB","RCB","RB","DM","LM","LCM","CM","RCM","RM","LW","AM","RW","CF","ST"].map((x) => <option key={x}>{x}</option>)}</select>
          <details className="sr-profile-grade-filter">
            <summary>{profileFilters.performance.length ? `Performance grade${profileFilters.performance.length > 1 ? "s" : ""}: ${profileFilters.performance.join(", ")}` : "Any performance grade"}</summary>
            <div className="sr-profile-grade-menu" role="group" aria-label="Choose performance grades">
              {["1", "2", "3", "4", "5"].map((grade) => <label key={grade}><input type="checkbox" checked={profileFilters.performance.includes(grade)} onChange={(event) => setProfileFilters({ ...profileFilters, performance: event.target.checked ? [...profileFilters.performance, grade] : profileFilters.performance.filter((value) => value !== grade) })} />{grade}/5</label>)}
              {profileFilters.performance.length > 0 && <button type="button" onClick={() => setProfileFilters({ ...profileFilters, performance: [] })}>Clear grades</button>}
            </div>
          </details>
          <details className="sr-profile-grade-filter">
            <summary>{profileFilters.potential.length ? `Potential grade${profileFilters.potential.length > 1 ? "s" : ""}: ${profileFilters.potential.join(", ")}` : "Any potential grade"}</summary>
            <div className="sr-profile-grade-menu" role="group" aria-label="Choose potential grades">
              {["A", "B", "C", "D", "E", "F"].map((grade) => <label key={grade}><input type="checkbox" checked={profileFilters.potential.includes(grade)} onChange={(event) => setProfileFilters({ ...profileFilters, potential: event.target.checked ? [...profileFilters.potential, grade] : profileFilters.potential.filter((value) => value !== grade) })} />{grade} grade</label>)}
              {profileFilters.potential.length > 0 && <button type="button" onClick={() => setProfileFilters({ ...profileFilters, potential: [] })}>Clear grades</button>}
            </div>
          </details>
        </div>
        {!!profileResults.length && (
          <><div className="sr-profile-results-actions"><strong>{profileResults.length} matching players</strong><button className="sr-outline" onClick={exportProfileNames}>Export Names</button></div><div className="sr-profile-results">
            {profileResults.slice(0, 12).map((match) => (
              <button className="sr-profile-result" key={match.player || match.id} onClick={() => { setProfile(match); setProfileQuery(""); }}>
                <span className="sr-profile-result-main"><strong>{match.player || "Unnamed player"}</strong><small><ClubName club={match.club} size={16} />{match.position ? ` · ${match.position}` : ""}</small></span>
                <span className="sr-profile-result-score">{match.score}% match<small>{match.reports} report{match.reports === 1 ? "" : "s"}</small></span>
                <span className="sr-profile-result-evidence">{match.evidence}</span>
              </button>
            ))}
          </div></>
        )}
        {profileQuery.trim() && !profileResults.length && <div className="sr-profile-no-results">No published reports match those criteria yet.</div>}
      </section>}
      {reportImportOpen && <ReportImportModal storageKey={reportImportStorageKey} onClose={() => setReportImportOpen(false)} onImport={importOldReports} />}
      {reportPage}
    </main>
  );
}
