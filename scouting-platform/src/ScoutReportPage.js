import { ClubName } from "./ClubBadge";
import React, { useState, useRef, useEffect, useCallback } from "react";
import Papa from "papaparse";
import * as XLSX from "xlsx";
import html2canvas from "html2canvas";
import jsPDF from "jspdf";
import { useNavigate } from "react-router-dom";
import { supabase } from "./supabaseClient";
import { useAuth } from "./AuthContext";
import { hasFullToolAccess } from "./planAccess";
import VisualReportDesigner from "./VisualReportDesigner";
import {
  RadarChart,
  Radar,
  PolarGrid,
  PolarAngleAxis,
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  ReferenceArea,
  ReferenceLine,
  Tooltip,
  LabelList,
  PieChart,
  Pie,
  Cell,
  Legend
} from "recharts";

const defaultScoutReportFilters = { minMinutes: 0, maxMinutes: 99999, competition: "All", positions: [] };
const readScoutReportFilters = (storageKey = "scoutReportFilters") => {
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey) || sessionStorage.getItem("scoutReportFilters") || "null");
    return { ...defaultScoutReportFilters, ...(saved || {}), positions: Array.isArray(saved?.positions) ? saved.positions : [] };
  } catch {
    return { ...defaultScoutReportFilters };
  }
};

function ScoutReportPage({ shadowSquad, setShadowSquad }) {
  const navigate = useNavigate();
  const { profile, appState, updateAppState, user, entitlement, workspaceEntitlement } = useAuth();
  const uploadedDataStorageKey = `scoutReportUploadedData:${user?.id || "anonymous"}`;
  const selectedPlayerStorageKey = `scoutReportSelectedPlayer:${user?.id || "anonymous"}`;
  const visualDesignerOpenStorageKey = `scoutReportVisualDesignerOpen:${user?.id || "anonymous"}`;
  const filtersStorageKey = `scoutReportFilters:${user?.id || "anonymous"}`;
  const canUseFullTools = hasFullToolAccess(profile, entitlement, workspaceEntitlement);
  const [players, setPlayers] = useState([]);
  const [uploadedDataVersion, setUploadedDataVersion] = useState("");
  const [freshPlayerUpload, setFreshPlayerUpload] = useState(false);
  const [publishedReports, setPublishedReports] = useState([]);
  const exportRef = useRef(null);
  const [clipsLink, setClipsLink] = useState("");
  const [filteredPlayers, setFilteredPlayers] = useState([]);
  const [selectedPlayer, setSelectedPlayer] = useState(null);
  const [photoDataUrl, setPhotoDataUrl] = useState("");
  const [photoFile, setPhotoFile] = useState(null);
  const [uploadingPhoto, setUploadingPhoto] = useState(false);
  const [photoStatus, setPhotoStatus] = useState("");
  const [shortlistPicker, setShortlistPicker] = useState(false);
  const [selectedShortlist, setSelectedShortlist] = useState("");
  const [selectedPosition, setSelectedPosition] = useState("CF-0");
  const [visualDesignerOpen, setVisualDesignerOpen] = useState(false);
  const [savedPlayerDataAvailable, setSavedPlayerDataAvailable] = useState(false);
  useEffect(() => {
    if (!user?.id) return;
    try {
      if (localStorage.getItem(visualDesignerOpenStorageKey) === "true") setVisualDesignerOpen(true);
    } catch {}
  }, [user?.id, visualDesignerOpenStorageKey]);
  useEffect(() => {
    try {
      if (visualDesignerOpen) localStorage.setItem(visualDesignerOpenStorageKey, "true");
      else localStorage.removeItem(visualDesignerOpenStorageKey);
    } catch {}
  }, [visualDesignerOpen, visualDesignerOpenStorageKey]);
  useEffect(() => {
    if (!profile?.club) return;
    let reportsQuery = supabase.from("club_reports").select("player,report,status,scout,completed_at").eq("club", profile.club).eq("status", "Published");
    if (profile.workspace_type === "independent" && profile.requested_plan === "Independent Scout Free Trial") {
      reportsQuery = reportsQuery.eq("author_id", user?.id);
    }
    reportsQuery
      .then(({ data }) => setPublishedReports(data || []));
  }, [profile?.club, profile?.workspace_type, profile?.requested_plan, user?.id]);
  const [metrics, setMetrics] = useState([]);
  const [scatterMetrics, setScatterMetrics] = useState({ x: "", y: "" });
  const [competitions, setCompetitions] = useState([]);
  const [filters, setFilters] = useState(() => readScoutReportFilters(filtersStorageKey));
  const [filtersLoadedForUser, setFiltersLoadedForUser] = useState("");
  useEffect(() => {
    if (!user?.id) return;
    setFilters(readScoutReportFilters(filtersStorageKey));
    setFiltersLoadedForUser(user.id);
  }, [user?.id, filtersStorageKey]);
  useEffect(() => {
    if (!user?.id || filtersLoadedForUser !== user.id) return;
    try { localStorage.setItem(filtersStorageKey, JSON.stringify(filters)); } catch {}
  }, [filters, filtersStorageKey, filtersLoadedForUser, user?.id]);
  useEffect(() => {
    if (!selectedPlayer) return;
    try { localStorage.setItem(selectedPlayerStorageKey, JSON.stringify(selectedPlayer)); } catch {}
  }, [selectedPlayer, selectedPlayerStorageKey]);
    const exportPDF = async () => {
      if (!exportRef.current || !selectedPlayer) return;

      const images = Array.from(exportRef.current.querySelectorAll("img"));
      await Promise.all(
        images.map(
          (img) =>
            new Promise((resolve) => {
              if (img.complete) return resolve();
              img.onload = resolve;
              img.onerror = resolve;
            })
        )
      );

      const canvas = await html2canvas(exportRef.current, {
        scale: 2,
        useCORS: true,
        allowTaint: false,
        backgroundColor: "#ffffff",
      });

      const pdf = new jsPDF("portrait", "mm", "a4");
      const margin = 8;
      const pageWidth = pdf.internal.pageSize.getWidth() - margin * 2;
      const pageHeight = pdf.internal.pageSize.getHeight() - margin * 2;
      // Use two portrait pages so the report remains readable without the
      // large blank areas created by three equal-height slices.
      const pageCount = 1;
      // Keep the profile, percentile panel, and charts together on page 1.
      // Use the available page height more fully so the summary can follow
      // the charts instead of leaving a large unused area on page 1.
      const sourcePageHeight = canvas.height;
      for (let page = 0; page < pageCount; page += 1) {
        if (page > 0) pdf.addPage();
        const slice = document.createElement("canvas");
        const sourceY = page * sourcePageHeight;
        slice.width = canvas.width;
        slice.height = Math.min(sourcePageHeight, canvas.height - sourceY);
        slice.getContext("2d").drawImage(canvas, 0, sourceY, canvas.width, slice.height, 0, 0, slice.width, slice.height);
        const scale = Math.min(pageWidth / slice.width, pageHeight / slice.height);
    const imageWidth = slice.width * scale;
    const imageHeight = slice.height * scale;
    const imageX = (pdf.internal.pageSize.getWidth() - imageWidth) / 2;
    pdf.addImage(slice.toDataURL("image/png"), "PNG", imageX, margin, imageWidth, imageHeight);

    const clipsIcon = exportRef.current.querySelector("[data-pdf-clips-link]");
    if (clipsIcon && clipsLink.trim()) {
      const rootRect = exportRef.current.getBoundingClientRect();
      const iconRect = clipsIcon.getBoundingClientRect();
      const toPdfX = (value) => imageX + (value / rootRect.width) * imageWidth;
      const toPdfY = (value) => margin + (value / rootRect.height) * imageHeight;
      pdf.link(
        toPdfX(iconRect.left - rootRect.left),
        toPdfY(iconRect.top - rootRect.top),
        (iconRect.width / rootRect.width) * imageWidth,
        (iconRect.height / rootRect.height) * imageHeight,
        { url: clipsLink.trim() }
      );
    }
  }
      pdf.save(`${selectedPlayer["Player Name"]}_Report.pdf`);
    };

    const slugifyLegacy = (text) =>
      String(text || "")
        .toLowerCase()
        .trim()
        .replace(/[^a-z0-9]+/g, "_")
        .replace(/^_+|_+$/g, "");

    const slugify = (text) => {
      const charMap = {
        "ł": "l", "Ł": "l",
        "đ": "d", "Đ": "d",
        "ð": "d", "Ð": "d",
        "þ": "th", "Þ": "th",
        "æ": "ae", "Æ": "ae",
        "œ": "oe", "Œ": "oe",
        "ø": "o", "Ø": "o",
        "ı": "i", "İ": "i",
        "ß": "ss",
      };

      return String(text || "")
        .split("")
        .map((ch) => charMap[ch] || ch)
        .join("")
        .normalize("NFD")
        .replace(/[̀-ͯ]/g, "")
        .toLowerCase()
        .trim()
        .replace(/[^a-z0-9]+/g, "_")
        .replace(/^_+|_+$/g, "");
    };

    const getDisplayName = (fullName) => {
      const cleaned = String(fullName || "").replace(/\s+/g, " ").trim();
      if (!cleaned) return "";
      const parts = cleaned.split(" ").filter(Boolean);
      if (parts.length <= 2) return cleaned;
      return `${parts[0]} ${parts[parts.length - 1]}`;
    };
    const buildPhotoCandidates = useCallback((player) => {
      const fullName =
        player?.["Full Player Name"] ||
        player?.["Player Name"] ||
        player?.["Display Name"] ||
        player?.Player ||
        "";

      const displayName = getDisplayName(fullName || player?.["Player Name"] || "");
      const nameParts = String(fullName || player?.["Player Name"] || "").replace(/\s+/g, " ").trim().split(" ").filter(Boolean);
      const twoNameVariants = nameParts.length > 2
        ? nameParts.slice(0, -1).map((_, index) => nameParts.slice(index, index + 2).join(" "))
        : [];
      const rawCandidates = uniquePreserveOrder([
        fullName,
        ...twoNameVariants,
        displayName,
        player?.["Player Name"],
        player?.["Display Name"],
      ].filter(Boolean));

      const originalCaseSlugs = rawCandidates.map((value) => String(value)
        .normalize("NFD")
        .replace(/[̀-ͯ]/g, "")
        .trim()
        .replace(/[^a-zA-Z0-9]+/g, "_")
        .replace(/^_+|_+$/g, ""));
      const legacyDownloaderSlugs = rawCandidates.map((value) => String(value)
        .trim()
        .replace(/[^a-z0-9]/gi, "_")
        .toLowerCase()
        .replace(/^_+|_+$/g, ""));
      const bases = uniquePreserveOrder([
        ...rawCandidates.map(slugify),
        ...rawCandidates.map(slugifyLegacy),
        ...originalCaseSlugs,
        ...originalCaseSlugs.map((value) => value.toUpperCase()),
        ...legacyDownloaderSlugs,
      ].filter(Boolean));

      const variants = uniquePreserveOrder(
        bases.flatMap((base) => [base, `_${base}`, `__${base}`])
      );

      return variants.map(
        (filename) =>
          `https://syjsmvvsvvprxibqoizw.supabase.co/storage/v1/object/public/player-photos/player-photos/${filename}.png`
      );
    }, []);

  useEffect(() => {
    if (!selectedPlayer) {
      setPhotoDataUrl("");
      return;
    }

    let cancelled = false;
    const candidates = buildPhotoCandidates(selectedPlayer);

    const loadPhoto = async () => {
      for (const url of candidates) {
        try {
          const response = await fetch(url, { mode: "cors" });
          if (!response.ok) continue;

          const blob = await response.blob();
          const dataUrl = await new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onloadend = () => resolve(String(reader.result || ""));
            reader.onerror = reject;
            reader.readAsDataURL(blob);
          });

          if (!cancelled) setPhotoDataUrl(dataUrl);
          return;
        } catch {
          // try next candidate
        }
      }

      if (!cancelled) setPhotoDataUrl("");
    };

    loadPhoto();

    return () => {
      cancelled = true;
    };
  }, [selectedPlayer, buildPhotoCandidates]);

  const DATE_HINTS = [
    "date", "dob", "birth", "expiry", "expires", "joined", "created",
    "updated", "time", "report", "contract"
  ];

  const isDateHeader = (key) => {
    const text = String(key || "").toLowerCase();
    return DATE_HINTS.some((hint) => text.includes(hint));
  };

  const excelSerialToISO = (serial) => {
    try {
      const parsed = XLSX?.SSF?.parse_date_code?.(serial);
      if (!parsed) return null;
      const yyyy = String(parsed.y).padStart(4, "0");
      const mm = String(parsed.m).padStart(2, "0");
      const dd = String(parsed.d).padStart(2, "0");
      return `${yyyy}-${mm}-${dd}`;
    } catch {
      return null;
    }
  };

  const isDateLikeValue = (value) => {
    if (value instanceof Date && !Number.isNaN(value.getTime())) return true;
    if (typeof value !== "string") return false;
    const s = value.trim();
    if (!s) return false;
    return (
      /^\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[ T].*)?$/.test(s) ||
      /^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}(?:[ T].*)?$/.test(s) ||
      /^\w{3,9}\s+\d{1,2},\s+\d{4}$/.test(s)
    );
  };

  const normalizeUploadedValue = (key, value) => {
    if (value === null || value === undefined || value === "") return "";

    if (value instanceof Date && !Number.isNaN(value.getTime())) {
      return value.toISOString().slice(0, 10);
    }

    if (typeof value === "number") {
      if (isDateHeader(key)) {
        const iso = excelSerialToISO(value);
        if (iso) return iso;
      }
      return value;
    }

    const raw = String(value).trim();
    if (!raw) return "";

    if (isDateHeader(key) || isDateLikeValue(raw)) {
      const parsed = Date.parse(raw);
      if (!Number.isNaN(parsed)) {
        return new Date(parsed).toISOString().slice(0, 10);
      }
    }

    const numeric = toNumber(raw);
    return numeric !== null ? numeric : raw;
  };

  const looksLikeDateColumn = (rows, key) => {
    if (isDateHeader(key)) return true;
    const sample = (rows || [])
      .map((row) => row?.[key])
      .filter((v) => v !== null && v !== undefined && String(v).trim() !== "");
    if (sample.length === 0) return false;
    const sampleSize = Math.min(sample.length, 20);
    const dateCount = sample.slice(0, sampleSize).filter((v) => isDateLikeValue(v)).length;
    return dateCount >= Math.max(1, Math.ceil(sampleSize * 0.6));
  };

  const getCompetitionValue = (row) =>
    String(
      row?.["Current Team Country (Tier)"] ||
      row?.["Competition Name"] ||
      row?.["Competition"] ||
      ""
    ).trim();

  const normalizeCompetitionValue = (value) => String(value || "").trim().toLowerCase();


  const getPlayerBackground = (player) => {
    if (!player) return "";

    const name = player["Player Name"] || player["Full Player Name"] || "The player";
    const team = player["Team"] || player["Display Team"] || "their club";
    const position = player["Primary Position"] || player["Display Position"] || "player";
    const competition = getCompetitionValue(player);
    const age = player["Age"] ? `${player["Age"]}-year-old ` : "";
    const nationality = player["Nationality"] ? `${player["Nationality"]} ` : "";
    const minutes = player["Minutes Played"] ? `${player["Minutes Played"]} minutes` : "limited minutes data";

    return `${name} is a ${age}${nationality}${position.toLowerCase()} at ${team}${competition ? `, competing in ${competition}` : ""}. This draft background paragraph is generated from the uploaded data and is styled to show what a Transfermarkt-based summary could look like later. The player profile currently indicates ${minutes}, which helps frame his recent usage and role within the squad.`;
  };

  const handlePhotoUpload = async () => {
    if (!selectedPlayer || !photoFile) return;

    const playerName =
      selectedPlayer["Full Player Name"] ||
      selectedPlayer["Player Name"] ||
      selectedPlayer["Display Name"] ||
      selectedPlayer.Player ||
      "";

    if (!playerName) {
      setPhotoStatus("No player name found.");
      return;
    }

    const cleanName = getDisplayName(playerName);
    const filename = `${slugify(cleanName)}.png`;
    const path = `player-photos/${filename}`;

    const supabaseUrl = process.env.REACT_APP_SUPABASE_URL || "https://syjsmvvsvvprxibqoizw.supabase.co";
    const supabaseAnonKey = process.env.REACT_APP_SUPABASE_ANON_KEY || "";

    if (!supabaseAnonKey) {
      setPhotoStatus("Missing REACT_APP_SUPABASE_ANON_KEY.");
      return;
    }

    try {
      setUploadingPhoto(true);
      setPhotoStatus("");

      const uploadRes = await fetch(`${supabaseUrl}/storage/v1/object/player-photos/${path}`, {
        method: "POST",
        headers: {
          "Content-Type": "image/png",
          "Authorization": `Bearer ${supabaseAnonKey}`,
          "apikey": supabaseAnonKey,
          "x-upsert": "true",
        },
        body: photoFile,
      });

      if (!uploadRes.ok) {
        const errorText = await uploadRes.text();
        throw new Error(errorText || "Upload failed");
      }

      const publicUrl = `${supabaseUrl}/storage/v1/object/public/player-photos/${path}`;

      setPlayers((prev) => {
        const next = prev.map((p) => (
          (p["Player Label"] === selectedPlayer["Player Label"] ||
           p["Full Player Name"] === selectedPlayer["Full Player Name"]) ? { ...p, _photoUrl: publicUrl, Photo: publicUrl } : p
        ));
        return next;
      });
      setFilteredPlayers((prev) => prev.map((p) => (
        (p["Player Label"] === selectedPlayer["Player Label"] ||
         p["Full Player Name"] === selectedPlayer["Full Player Name"]) ? { ...p, _photoUrl: publicUrl, Photo: publicUrl } : p
      )));
      setSelectedPlayer((prev) => ({ ...prev, _photoUrl: publicUrl, Photo: publicUrl }));
      setPhotoDataUrl(publicUrl);
      setPhotoStatus("Photo uploaded and saved to Supabase.");
      setPhotoFile(null);
    } catch (err) {
      setPhotoStatus(`Upload failed: ${err?.message || "Unknown error"}`);
    } finally {
      setUploadingPhoto(false);
    }
  };

  const NAME_CANDIDATES = ["Player Name", "Player", "Name", "player", "name", "Footballer"];
  const TEAM_CANDIDATES = ["Team", "Club", "Squad", "team", "club", "Current Team"];
  const LEAGUE_CANDIDATES = ["League", "Competition", "competition", "league", "Competition Name"];
  const POSITION_CANDIDATES = ["Position", "Primary Position", "Role", "position"];
  const MINUTES_CANDIDATES = [
    "Minutes played", "Minutes", "mins", "Min", "minutes played", "Minutes Played", "Minutes (Last 2 years)",
  ];
  const AGE_CANDIDATES = ["Age", "age"];
  const CONTRACT_DAYS_CANDIDATES = [
    "Contract Expiry (days left)", "Contract expiry (days left)", "Contract days left", "Days left on contract",
  ];
  const CONTRACT_DATE_CANDIDATES = ["Contract expires", "Contract Expiry", "Contract end", "Expiry"];
  const PHOTO_CANDIDATES = ["Photo", "_photoUrl", "playerPhoto", "Image", "Photo URL"];

  const META_EXACT = new Set([
    "Player", "Name", "Team", "Club", "Squad", "League", "Competition",
    "Competition Name", "Position", "Primary Position", "Role", "Age",
    "Minutes played", "Minutes", "mins", "Min", "Minutes Played",
    "Contract expires", "Passport country", "Foot", "Height", "Weight",
    "Valuation", "Contract Expiry (days left)", "Woman player no", "Player no",
    "Match no", "Team no", "Season", "Appearances", "90s Played", "Starting Appearances",
    "Photo", "_photoUrl", "playerPhoto", "Image", "Photo URL",
    "Date", "DOB", "Birth Date", "Date of Birth", "Contract Date", "Report Date", "Joined Date",
    "__player_name__", "__team__", "__league__", "__position__", "__age__",
    "__minutes__","__contract_days__", "__contract_date__", "__row_id__",
    "Display Name", "Display Team", "Display League", "Display Position",
    "Transfermarkt Link", "Primary Archetype", "Secondary Archetype", "Player Label",
    "Overall Score"
  ]);

  const META_KEYWORDS = [
    "id", "name", "team", "club", "squad", "player", "match", "season",
    "league", "competition", "birth", "height", "weight", "passport",
    "country", "foot", "shirt", "age", "position", "role", "minute", "photo", "date", "dob", "birth", "expiry", "expires", "created", "updated", "time",
  ];

  const toNumber = (value) => {
    if (value === null || value === undefined) return null;
    const raw = String(value).trim();
    if (!raw) return null;
    const cleaned = raw.replace(/,/g, "");
    const num = Number(cleaned);
    return Number.isFinite(num) ? num : null;
  };

  const uniquePreserveOrder = (items) => {
    const seen = new Set();
    const out = [];
    items.forEach((item) => {
      if (item !== null && item !== undefined && String(item).trim() !== "" && !seen.has(item)) {
        seen.add(item);
        out.push(item);
      }
    });
    return out;
  };

  const findFirstExisting = (row, candidates) =>
    candidates.find((c) => row && Object.prototype.hasOwnProperty.call(row, c) && row[c] !== null && row[c] !== "");

  const isLowerBetterMetric = (metricName) => {
    const text = String(metricName).toLowerCase();
    return ["turnover", "turnovers", "dispossess", "miscontrol", "ball lost", "lost possession", "foul", "error"].some((k) => text.includes(k));
  };

  const normalizeRows = (rows) => {
    const normalized = (rows || []).map((row, idx) => {
      const normalizedRow = {};
      Object.keys(row || {}).forEach((key) => {
        normalizedRow[key] = normalizeUploadedValue(key, row[key]);
      });

      const out = { ...normalizedRow };

      const nameCol = findFirstExisting(normalizedRow, NAME_CANDIDATES) || "Player Name";
      const teamCol = findFirstExisting(normalizedRow, TEAM_CANDIDATES) || "Team";
      const leagueCol = findFirstExisting(normalizedRow, LEAGUE_CANDIDATES) || "Competition Name";
      const positionCol = findFirstExisting(normalizedRow, POSITION_CANDIDATES) || "Primary Position";
      const minutesCol = findFirstExisting(normalizedRow, MINUTES_CANDIDATES) || "Minutes Played";
      const ageCol = findFirstExisting(normalizedRow, AGE_CANDIDATES) || "Age";
      const contractDaysCol = findFirstExisting(normalizedRow, CONTRACT_DAYS_CANDIDATES) || "Contract Expiry (days left)";
      const contractDateCol = findFirstExisting(normalizedRow, CONTRACT_DATE_CANDIDATES) || "Contract expires";
      const photoCol = findFirstExisting(normalizedRow, PHOTO_CANDIDATES) || "Photo";

      const rawPlayerName = String(normalizedRow[nameCol] ?? normalizedRow["Player Name"] ?? normalizedRow["Name"] ?? normalizedRow["Player"] ?? `Player ${idx + 1}`).trim() || `Player ${idx + 1}`;
      const playerName = getDisplayName(rawPlayerName);

      out["Full Player Name"] = rawPlayerName;
      out["Player Name"] = playerName;
      out["Display Name"] = playerName;

      out["Team"] = String(normalizedRow[teamCol] ?? normalizedRow["Team"] ?? normalizedRow["Club"] ?? normalizedRow["Squad"] ?? "").trim();
      out["Display Team"] = out["Team"];

      out["Competition Name"] = String(normalizedRow[leagueCol] ?? normalizedRow["Competition Name"] ?? normalizedRow["League"] ?? normalizedRow["Competition"] ?? "").trim();
      out["Display League"] = out["Competition Name"];

      out["Primary Position"] = String(normalizedRow[positionCol] ?? normalizedRow["Primary Position"] ?? normalizedRow["Position"] ?? normalizedRow["Role"] ?? "").trim();
      out["Display Position"] = out["Primary Position"];

      const ageValue = toNumber(normalizedRow[ageCol] ?? normalizedRow["Age"]);
      if (ageValue !== null) out["Age"] = ageValue;

      const minutesValue = toNumber(normalizedRow[minutesCol] ?? normalizedRow["Minutes Played"]);
      if (minutesValue !== null) out["Minutes Played"] = minutesValue;

      const contractDaysValue = toNumber(normalizedRow[contractDaysCol] ?? normalizedRow["Contract Expiry (days left)"]);
      if (contractDaysValue !== null) out["Contract Expiry (days left)"] = contractDaysValue;

      const contractDateValue = normalizedRow[contractDateCol] ?? normalizedRow["Contract expires"];
      if (contractDateValue) out["Contract expires"] = contractDateValue;

      const photoValue = normalizedRow[photoCol] ?? normalizedRow["Photo"] ?? normalizedRow["_photoUrl"];
      if (photoValue) out["_photoUrl"] = photoValue;

      out["Player Label"] = playerName;
      out["__player_name__"] = rawPlayerName;
      out["__team__"] = out["Team"];
      out["__league__"] = out["Competition Name"];
      out["__position__"] = out["Primary Position"];
      out["__age__"] = ageValue;
      out["__minutes__"] = minutesValue;
      out["__contract_days__"] = contractDaysValue;
      out["__contract_date__"] = contractDateValue;
      out["__row_id__"] = idx;

      return out;
    });

    const counts = normalized.reduce((acc, row) => {
      const key = row["Player Name"] || "";
      if (!key) return acc;
      acc[key] = (acc[key] || 0) + 1;
      return acc;
    }, {});

    const labelCounts = {};
    return normalized.map((row, idx) => {
      const name = String(row["Player Name"] || "").trim();
      let label = name;
      if (counts[name] > 1) {
        const suffix = row["Team"] || row["Competition Name"] || `Row ${idx + 1}`;
        label = `${name} (${suffix})`;
      }
      if (labelCounts[label]) {
        label = `${label} #${idx + 1}`;
      }
      labelCounts[label] = true;
      return { ...row, "Player Label": label };
    });
  };

  const inferMetricColumns = (rows) => {
    const metrics = [];
    if (!rows || rows.length === 0) return metrics;

    const firstRow = rows[0];
    Object.keys(firstRow).forEach((col) => {
      if (META_EXACT.has(col)) return;
      const lower = String(col).toLowerCase();
      if (META_KEYWORDS.some((k) => lower.includes(k))) return;
      if (looksLikeDateColumn(rows, col)) return;

      const numericValues = rows
        .map((r) => toNumber(r[col]))
        .filter((v) => v !== null && v !== undefined);

      if (numericValues.length < Math.max(3, Math.floor(rows.length * 0.7))) return;
      if (numericValues.length === 0) return;

      const distinctCount = new Set(numericValues).size;
      if (distinctCount >= 5) metrics.push(col);
    });

    return uniquePreserveOrder(metrics);
  };

  const sortRowsByScore = (rows, metricNames) => {
    if (!rows || rows.length === 0 || !metricNames || metricNames.length === 0) return rows || [];
    return [...rows].sort((a, b) => {
      const aScore = Number(averageRating(a, rows, metricNames)) || 0;
      const bScore = Number(averageRating(b, rows, metricNames)) || 0;
      return bScore - aScore;
    });
  };


  const processRows = (rows, { preserveSelection = false, preserveFilters = false, freshUpload = false } = {}) => {
    const parsed = (rows || []).map((p) => {
      const obj = {};
      Object.keys(p || {}).forEach((k) => {
        obj[k] = normalizeUploadedValue(k, p[k]);
      });
      return obj;
    });

    const normalized = normalizeRows(parsed);
    const serializedData = JSON.stringify(normalized);
    let dataHash = 2166136261;
    for (let index = 0; index < serializedData.length; index += 1) {
      dataHash ^= serializedData.charCodeAt(index);
      dataHash = Math.imul(dataHash, 16777619);
    }
    const dataVersion = `${normalized.length}-${(dataHash >>> 0).toString(36)}`;
    setUploadedDataVersion(freshUpload ? `${dataVersion}-upload-${Date.now()}` : dataVersion);
    setFreshPlayerUpload(freshUpload);
    try {
      localStorage.setItem(uploadedDataStorageKey, serializedData);
      setSavedPlayerDataAvailable(normalized.length > 0);
    } catch (error) {
      // Keep the report page usable if browser storage is unavailable or full.
    }
    const detected = inferMetricColumns(normalized);

    const ranked = sortRowsByScore(normalized, detected);
    const activeFilters = preserveFilters ? readScoutReportFilters(filtersStorageKey) : { ...defaultScoutReportFilters };
    const filteredRanked = ranked.filter((player) =>
      (activeFilters.minMinutes === 0 || (player["Minutes Played"] ?? 0) >= activeFilters.minMinutes) &&
      (activeFilters.maxMinutes === 99999 || (player["Minutes Played"] ?? 0) <= activeFilters.maxMinutes) &&
      (activeFilters.competition === "All" || normalizeCompetitionValue(getCompetitionValue(player)) === normalizeCompetitionValue(activeFilters.competition)) &&
      (activeFilters.positions.length === 0 || activeFilters.positions.includes(String(player["Primary Position"] ?? "")))
    );

    setPlayers(normalized);
    setFilteredPlayers(filteredRanked);
    setMetrics(detected);
    setScatterMetrics({ x: detected[0] || "", y: detected[1] || "" });
    setFilters(activeFilters);

    const comps = uniquePreserveOrder(
      ranked
        .map((p) => getCompetitionValue(p))
        .filter(Boolean)
    );
    setCompetitions(["All", ...comps]);

    let savedSelection = null;
    if (preserveSelection) {
      try { savedSelection = JSON.parse(localStorage.getItem(selectedPlayerStorageKey) || sessionStorage.getItem("scoutReportSelectedPlayer") || "null"); } catch {}
    } else {
      sessionStorage.removeItem("scoutReportSelectedPlayer");
      localStorage.removeItem(selectedPlayerStorageKey);
    }
    const savedName = String(savedSelection?.["Player Name"] || savedSelection?.["Full Player Name"] || "").trim().toLowerCase();
    const savedClub = String(savedSelection?.Team || savedSelection?.Club || savedSelection?.club || "").trim().toLowerCase();
    const restoredPlayer = savedName
      ? filteredRanked.find((player) => {
          const name = String(player["Player Name"] || player["Full Player Name"] || "").trim().toLowerCase();
          const club = String(player.Team || player.Club || player.club || "").trim().toLowerCase();
          return name === savedName && (!savedClub || !club || club === savedClub);
        })
      : null;
    setSelectedPlayer(restoredPlayer || filteredRanked[0] || null);
  };

  const openSelectedPlayerProfile = () => {
    if (!selectedPlayer) return;
    const name = String(selectedPlayer["Player Name"] || selectedPlayer["Full Player Name"] || "").trim();
    if (!name) return;
    const playerProfile = {
      ...selectedPlayer,
      player: name,
      playerId: selectedPlayer["Player Id"] || selectedPlayer.playerId || selectedPlayer.player_id || null,
      club: selectedPlayer.Team || selectedPlayer.Club || selectedPlayer.club || selectedPlayer.Squad || "",
    };
    try {
      localStorage.setItem(selectedPlayerStorageKey, JSON.stringify(playerProfile));
      localStorage.setItem("scoutingProfilePlayer", name);
      localStorage.setItem("scoutingProfileOrigin", "scout-report-page");
      localStorage.removeItem("scoutingProfileReturnPath");
    } catch {}
    navigate("/scouting-reports");
  };

  const handleUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    e.target.value = "";

    const fileName = file.name.toLowerCase();

    if (fileName.endsWith(".xlsx") || fileName.endsWith(".xls")) {
      const buffer = await file.arrayBuffer();
      const workbook = XLSX.read(buffer, { type: "array", cellDates: true });
      const sheetName = workbook.SheetNames?.[0];
      const sheet = sheetName ? workbook.Sheets[sheetName] : null;

      if (!sheet) return;

      const rawRows = XLSX.utils.sheet_to_json(sheet, { defval: "", raw: true });
      processRows(rawRows, { freshUpload: true });
      return;
    }

    Papa.parse(file, {
      header: true,
      skipEmptyLines: true,
      complete: (res) => {
        processRows(res.data, { freshUpload: true });
      },
    });
  };

  useEffect(() => {
    if (!user?.id) return;
    try {
      setSavedPlayerDataAvailable(Boolean(localStorage.getItem(uploadedDataStorageKey)));
    } catch {
      setSavedPlayerDataAvailable(false);
    }
  }, [user?.id, uploadedDataStorageKey]);

  useEffect(() => {
    if (!user?.id || !visualDesignerOpen || players.length) return;
    try {
      const savedData = localStorage.getItem(uploadedDataStorageKey) || sessionStorage.getItem("scoutReportUploadedData");
      if (savedData) processRows(JSON.parse(savedData), { preserveSelection: true, preserveFilters: true });
    } catch (error) {
      localStorage.removeItem(uploadedDataStorageKey);
    }
  // Restore uploaded data only inside the designer; keep the upload screen blank otherwise.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [user?.id, visualDesignerOpen]);

  const closeVisualDesigner = () => {
    setVisualDesignerOpen(false);
    setPlayers([]);
    setUploadedDataVersion("");
    setFilteredPlayers([]);
    setMetrics([]);
    setCompetitions([]);
    setSelectedPlayer(null);
    setScatterMetrics({ x: "", y: "" });
  };

  const openVisualDesigner = () => {
    if (players.length || savedPlayerDataAvailable) setVisualDesignerOpen(true);
  };

  const applyFilters = () => {
    const f = players.filter((p) =>
      (filters.minMinutes === 0 || (p["Minutes Played"] ?? 0) >= filters.minMinutes) &&
      (filters.maxMinutes === 99999 || (p["Minutes Played"] ?? 0) <= filters.maxMinutes) &&
      (filters.competition === "All" ? true : normalizeCompetitionValue(getCompetitionValue(p)) === normalizeCompetitionValue(filters.competition)) &&
      (filters.positions.length === 0 ? true : filters.positions.includes(String(p["Primary Position"] ?? "")))
    );

    const ranked = sortRowsByScore(f, metrics);
    setFilteredPlayers(ranked);
    const selectedPlayerName = String(selectedPlayer?.["Player Name"] || selectedPlayer?.["Full Player Name"] || "").trim().toLowerCase();
    const selectedPlayerClub = String(selectedPlayer?.Team || selectedPlayer?.Club || selectedPlayer?.club || "").trim().toLowerCase();
    if (selectedPlayer && !ranked.some((player) =>
      String(player["Player Name"] || player["Full Player Name"] || "").trim().toLowerCase() === selectedPlayerName &&
      String(player.Team || player.Club || player.club || "").trim().toLowerCase() === selectedPlayerClub
    )) {
      setSelectedPlayer(ranked[0] || null);
    } else if (!selectedPlayer && ranked.length > 0) {
      setSelectedPlayer(ranked[0]);
    }
  };

  const percentilesForPlayer = (player, rows = filteredPlayers, metricList = metrics) =>
    metricList.map((m) => {
      const values = rows
        .map((p) => toNumber(p[m]))
        .filter((v) => v !== null && v !== undefined);

      if (values.length === 0 || player[m] === undefined || player[m] === null || player[m] === "") {
        return {
          metric: m,
          value: 0,
          raw: player[m] ?? "",
          leagueAvg: 0,
        };
      }

      let pct = (values.filter((v) => v <= Number(player[m])).length / values.length) * 100;
      if (isLowerBetterMetric(m)) pct = 100 - pct;

      const avgValue = values.reduce((a, b) => a + b, 0) / values.length;
      let avgPct = (values.filter((v) => v <= avgValue).length / values.length) * 100;
      if (isLowerBetterMetric(m)) avgPct = 100 - avgPct;

      return {
        metric: m,
        value: Math.round(pct),
        raw: Number(player[m]).toFixed(2),
        leagueAvg: Math.round(avgPct),
      };
    });

  const averageRating = (player, rows = filteredPlayers, metricList = metrics) => {
    if (!metricList || metricList.length === 0) return 0;
    const pcts = percentilesForPlayer(player, rows, metricList).map((p) => p.value);
    if (!pcts.length) return 0;
    return (pcts.reduce((a, b) => a + b, 0) / pcts.length).toFixed(1);
  };

  const overallRank = (player, rows = filteredPlayers, metricList = metrics) => {
    const ranked = [...rows]
      .map((p) => ({ player: p, rating: Number(averageRating(p, rows, metricList)) }))
      .sort((a, b) => b.rating - a.rating);

    return ranked.findIndex((r) => r.player === player) + 1;
  };

  const CustomScatterTooltip = ({ active, payload }) => {
    if (active && payload && payload.length) {
      const player = payload[0].payload;
      return (
        <div style={{
          background: "#fff",
          padding: 10,
          border: "1px solid #ccc",
          borderRadius: 6,
          boxShadow: "0 2px 6px rgba(0,0,0,0.15)"
        }}>
          <strong style={{ color: "#1f77b4" }}>{player["Player Name"]}</strong>
          <div>{scatterMetrics.x}: {player[scatterMetrics.x]}</div>
          <div>{scatterMetrics.y}: {player[scatterMetrics.y]}</div>
        </div>
      );
    }
    return null;
  };

  const renderScatterPlayerLabel = ({ x, y, width = 0, height = 0, value, parentViewBox }) => {
    const name = String(value || "");
    if (!name) return null;
    const left = Number(parentViewBox?.x) || 0;
    const right = left + (Number(parentViewBox?.width) || 0);
    const pointX = Number(x) || 0;
    const pointY = Number(y) || 0;
    const labelWidth = name.length * 5.8;
    let textAnchor = "start";
    let textX = pointX + width + 5;
    if (right && textX + labelWidth > right - 4) {
      textAnchor = "end";
      textX = pointX - 5;
    }
    if (textAnchor === "end" && textX - labelWidth < left + 4) {
      textAnchor = "start";
      textX = left + 4;
    }
    return (
      <text
        x={textX}
        y={pointY + height / 2 + 3}
        textAnchor={textAnchor}
        fill="#222"
        fontSize={10}
        paintOrder="stroke"
        stroke="#fff"
        strokeWidth={2}
        strokeLinejoin="round"
      >
        {name}
      </text>
    );
  };

  const attackingMetrics = metrics.filter(m => /goal|assist|shot|key pass|xg/i.test(m));
  const defendingMetrics = metrics.filter(m => /tackle|intercept|clearance|block|aerial|pressures/i.test(m));
  const ballCarryingMetrics = metrics.filter(m => /dribble|carry|progressive|pass/i.test(m));

  const goalkeeperMetrics = {
    Saving: metrics.filter(m => /save|shot stopped|penalty save/i.test(m)),
    Claims: metrics.filter(m => /claim|catch|cross/i.test(m)),
    Passing: metrics.filter(m => /pass|distribution/i.test(m))
  };

  const categoryScore = (player, categoryMetrics, rows = filteredPlayers) => {
    const existingMetrics = categoryMetrics.filter((m) => metrics.includes(m));
    if (existingMetrics.length === 0) return 0;

    const scores = existingMetrics.map((m) => {
      const values = rows.map((p) => toNumber(p[m])).filter((v) => v !== null && v !== undefined);
      if (values.length === 0 || player[m] === undefined || player[m] === null || player[m] === "") return 0;
      let pct = (values.filter((v) => v <= Number(player[m])).length / values.length) * 100;
      if (isLowerBetterMetric(m)) pct = 100 - pct;
      return pct;
    });

    return Math.round(scores.reduce((a, b) => a + b, 0) / scores.length);
  };

  const renderCategoryPie = (label, score, color) => (
    <div style={{ textAlign: "center", margin: "10px auto" }}>
      <PieChart width={120} height={120}>
        <Pie
          data={[
            { name: "Player", value: score },
            { name: "Remaining", value: 100 - score }
          ]}
          startAngle={90}
          endAngle={-270}
          innerRadius={30}
          outerRadius={50}
          dataKey="value"
        >
          <Cell key="player" fill={color} />
          <Cell key="remaining" fill="#eee" />
        </Pie>
        <text
          x={60} y={60} textAnchor="middle" dominantBaseline="middle" fill="#000"
          fontSize={14} fontWeight="bold"
        >
          {score}
        </text>
      </PieChart>
      <div style={{ marginTop: -10, fontSize:12 }}>
        <strong>{label}</strong>
      </div>
    </div>
  );

    const pizzaData = selectedPlayer
      ? percentilesForPlayer(selectedPlayer).map(p => ({
          metric: p.metric,
          player: p.value,
          league: p.leagueAvg
        }))
      : [];

  const uniquePositions = Array.from(new Set(filteredPlayers.map((p) => p["Primary Position"]).filter(Boolean)));
  const scatterPlotData = filteredPlayers.map((player) => {
    const xPercentile = percentilesForPlayer(player).find((item) => item.metric === scatterMetrics.x)?.value ?? 0;
    const yPercentile = percentilesForPlayer(player).find((item) => item.metric === scatterMetrics.y)?.value ?? 0;
    return { ...player, scatterX: xPercentile, scatterY: yPercentile };
  });
  const selectedScatterPlayer = selectedPlayer
    ? { ...selectedPlayer, scatterX: percentilesForPlayer(selectedPlayer).find((item) => item.metric === scatterMetrics.x)?.value ?? 0, scatterY: percentilesForPlayer(selectedPlayer).find((item) => item.metric === scatterMetrics.y)?.value ?? 0 }
    : null;

    const generateScoutSummaryData = (player) => {
      if (!player) return { strengths: [], weaknesses: [], clipsLink: "#" };

      const pcts = percentilesForPlayer(player);

      const strengths = pcts.filter(p => p.value >= 75).map(p => p.metric);
      const weaknesses = pcts.filter(p => p.value <= 35).map(p => p.metric);

      const playerName = player["Player Name"] || player["Full Player Name"] || "";
      const reports = publishedReports.filter((item) => String(item.player || "").trim().toLowerCase() === String(playerName).trim().toLowerCase());
      const reportValues = reports.flatMap((item) => [item.report]).filter(Boolean);
      const reportBullets = (value) => Array.isArray(value)
        ? value
        : String(value || "").split(/\n|•|\r/).map((item) => item.replace(/^\s*[-*+]\s*/, "").trim()).filter(Boolean);
      const reportStrengths = [...new Set(reportValues.flatMap((report) => reportBullets(report.strengths)))];
      const reportWeaknesses = [...new Set(reportValues.flatMap((report) => reportBullets(report.weaknesses)))];
      const clipsLink = player.ClipsLink || "#";

      return { strengths: reportStrengths.length ? reportStrengths : strengths, weaknesses: reportWeaknesses.length ? reportWeaknesses : weaknesses, clipsLink, reportCount: reports.length };
    };

    const getPlayerSummary = (player) => {
      const name = player?.["Player Name"] || player?.["Full Player Name"] || "This player";
      const reports = publishedReports.filter((item) => String(item.player || "").trim().toLowerCase() === String(name).trim().toLowerCase());
      const conclusions = reports.map((item) => String(item.report?.conclusion || "").trim()).filter(Boolean);
      if (conclusions.length) return conclusions.join(" ");
      return getPlayerBackground(player);
    };

  const selectedPhotoCandidates = selectedPlayer ? buildPhotoCandidates(selectedPlayer) : [];
  const shortlistPositions = ["GK", "LB", "LCB", "CB", "RCB", "RB", "LWB", "RWB", "DM", "LCM", "CM", "RCM", "LW", "AM", "RW", "CF", "ST"];
  const addProfileToShortlist = () => {
    if (!selectedPlayer || !selectedShortlist) return;
    const lists = appState?.shortlists || [];
    const list = lists.find((item) => String(item.id) === String(selectedShortlist));
    if (!list) return;
    const playerName = selectedPlayer["Player Name"] || selectedPlayer["Full Player Name"];
    const playerId = String(selectedPlayer["Player Id"] || selectedPlayer.playerId || selectedPlayer.player_id || playerName);
    const playerClub = selectedPlayer.Team || selectedPlayer.Club || selectedPlayer.club || selectedPlayer.Squad || "";
    const role = String(selectedPosition).split("-")[0];
    const usedSlots = (list.players || []).filter((item) => String(item.slot || "").split("-")[0] === role).map((item) => Number(String(item.slot).split("-")[1])).filter((index) => Number.isFinite(index));
    let slotIndex = 0;
    while (usedSlots.includes(slotIndex)) slotIndex += 1;
    const slot = `${role}-${slotIndex}`;
    // Shortlists store the compact player shape used by ShortlistsPage. Keep
    // the original report data too, but explicitly set these fields last so
    // the player can be found and rendered after the cloud state reloads.
    const player = {
      ...selectedPlayer,
      id: playerId,
      player: playerName,
      club: playerClub,
      slot,
      tags: [],
    };
    const next = { ...list, players: [...(list.players || []).filter((item) => !(String(item.id) === String(playerId) && item.slot === selectedPosition)), player] };
    updateAppState({ ...appState, shortlists: lists.map((item) => String(item.id) === String(list.id) ? next : item) });
    setShortlistPicker(false);
  };
  const shortlistModal = shortlistPicker && (
    <div className="sr-modal" onClick={() => setShortlistPicker(false)}>
      <section className="sr-form sr-shortlist-picker" onClick={(e) => e.stopPropagation()}>
        <div className="sr-form-head"><h2>Add to Shortlist</h2><button type="button" className="sr-close" onClick={() => setShortlistPicker(false)}>×</button></div>
        <label className="sr-field"><span>Shortlist</span><select value={selectedShortlist} onChange={(e) => setSelectedShortlist(e.target.value)}><option value="">Select shortlist</option>{(appState?.shortlists || []).map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label>
        <label className="sr-field"><span>Position</span><select value={selectedPosition} onChange={(e) => setSelectedPosition(e.target.value)}>{shortlistPositions.map((position) => <option key={position} value={`${position}-0`}>{position}</option>)}</select></label>
        <button type="button" className="sr-cyan" disabled={!selectedShortlist} onClick={addProfileToShortlist}>Add Player</button>
      </section>
    </div>
  );

  if (visualDesignerOpen) return <VisualReportDesigner
    key={uploadedDataVersion || "no-uploaded-data"}
    mode="player-data"
    rows={filteredPlayers}
    metrics={metrics}
    defaultTitle={selectedPlayer?.["Player Name"] || selectedPlayer?.["Full Player Name"] || "Player Scout Report"}
    defaultPlayer={selectedPlayer?.["Player Name"] || selectedPlayer?.["Full Player Name"] || ""}
    resetPlayerSelection={freshPlayerUpload}
    onPlayerSelectionReset={() => setFreshPlayerUpload(false)}
    persistKey={`scoutpro-visual-designer:${user?.id || "anonymous"}:player-data`}
    onClose={closeVisualDesigner}
  />;

  return (
    <>
      {shortlistModal}
      <div className="sr-scout-dashboard" style={{
      padding: 24,
      fontFamily: "Arial",
      background: "url('/scouting-world.png') center/cover no-repeat, linear-gradient(to bottom, #cceeff, #ffffff)",
      minHeight: "100vh"
    }}>
      <h1 style={{ color: "#1f77b4", textAlign:"center" }}>Create Scouting & Analysis Reports</h1>
      <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "center", gap: 10, margin: "10px auto 18px" }}>
        <input aria-label="Upload player data" type="file" accept=".csv,.xlsx,.xls" onChange={handleUpload} />
        <button type="button" disabled={!players.length && !savedPlayerDataAvailable} onClick={openVisualDesigner} style={{ background: players.length || savedPlayerDataAvailable ? "#1f77b4" : "#8ea4b8", color: "#fff", border: 0, borderRadius: 8, padding: "11px 16px", fontWeight: 700, cursor: players.length || savedPlayerDataAvailable ? "pointer" : "not-allowed" }}>Design player visuals</button>
      </div>

      {/* Filters + Right Column */}
      <div className="sr-scout-dashboard-grid" style={{ marginTop: 20, display:"grid", gridTemplateColumns:"260px 1fr", gap:24, maxWidth:1400, margin:"auto" }}>
        {/* Filter Panel */}
        <div className="sr-scout-filter-panel" style={{ background:"rgba(255,255,255,0.95)", padding:16, borderRadius:12, boxShadow:"0 4px 12px rgba(0,0,0,0.08)", height:"fit-content" }}>
          <h3 style={{ marginTop:0, marginBottom:12, color:"#1f77b4" }}>Filters</h3>
          <div style={{ display:"flex", flexDirection:"column", gap:12 }}>
            <div><label style={{ fontSize:12, fontWeight:600 }}>Min Minutes</label><input type="number" value={filters.minMinutes} onChange={e => setFilters({...filters, minMinutes:Number(e.target.value)})} /></div>
            <div><label style={{ fontSize:12, fontWeight:600 }}>Max Minutes</label><input type="number" value={filters.maxMinutes} onChange={e => setFilters({...filters, maxMinutes:Number(e.target.value)})} /></div>
            <div><label style={{ fontSize:12, fontWeight:600 }}>Competition</label>
              <select value={filters.competition} onChange={e=>setFilters({...filters, competition:e.target.value})} style={{ width: "100%", maxWidth: "100%", boxSizing: "border-box" }}>

                {competitions.map(c=><option key={c}>{c}</option>)}
              </select>
            </div>
            <div><label style={{ fontSize:12, fontWeight:600 }}>Position</label>
              <select multiple value={filters.positions} style={{height:80, width: "100%", maxWidth: "100%", boxSizing: "border-box" }} onChange={e=>setFilters({...filters, positions:Array.from(e.target.selectedOptions, o=>o.value)})}>
                {uniquePositions.map(pos=><option key={pos}>{pos}</option>)}
              </select>
            </div>
            <hr style={{ opacity:0.2 }} />
            <div><label style={{ fontSize:12, fontWeight:600 }}>Scatter X</label>
              <select value={scatterMetrics.x} onChange={e=>setScatterMetrics({...scatterMetrics, x:e.target.value})} style={{ width: "100%", maxWidth: "100%", boxSizing: "border-box" }}>

                {metrics.map(m=><option key={m}>{m}</option>)}
              </select>
            </div>
            <div><label style={{ fontSize:12, fontWeight:600 }}>Scatter Y</label>
              <select value={scatterMetrics.y} onChange={e=>setScatterMetrics({...scatterMetrics, y:e.target.value})} style={{ width: "100%", maxWidth: "100%", boxSizing: "border-box" }}>

                {metrics.map(m=><option key={m}>{m}</option>)}
              </select>
            </div>
            <button onClick={applyFilters} style={{marginTop:10, background:"#1f77b4", color:"#fff", border:"none", padding:"10px", borderRadius:6, fontWeight:600, cursor:"pointer"}}>Apply Filters</button>
          </div>
        </div>

        {/* Right Column: Explanation + Shortlist */}
        <div className="sr-scout-side-panels" style={{ display:"flex", flexDirection:"column", gap:20 }}>
          {/* Explanation */}
          <div style={{ background:"rgba(255,255,255,0.95)", padding:16, borderRadius:12, boxShadow:"0 4px 12px rgba(0,0,0,0.08)", fontSize:13, lineHeight:1.6 }}>
            <h3 style={{ color:"#1f77b4", marginTop:0 }}>How Ratings Work</h3>
            <ul style={{ paddingLeft:18, margin:0 }}>
              <li>Each metric is converted into a <strong>percentile rank</strong> within the filtered dataset.</li>
              <li>Metrics where <em>lower is better</em> (e.g. fouls, turnovers) are inverted.</li>
              <li>The <strong>Average Rating</strong> is the mean of all metric percentiles.</li>
              <li>Filters redefine the comparison group in real time.</li>
            </ul>
            <div style={{ marginTop:10, color:"#555" }}>Current sample size: <strong>{filteredPlayers.length}</strong> players</div>
          </div>

          {/* Shortlist */}
          <div style={{ background:"rgba(255,255,255,0.95)", padding:16, borderRadius:12, boxShadow:"0 4px 12px rgba(0,0,0,0.08)" }}>
            <h3 style={{ color:"#1f77b4", marginTop:0 }}>Top Rated Players</h3>
            {filteredPlayers.map(p=>({p, rating:Number(averageRating(p))})).sort((a,b)=>b.rating-a.rating).slice(0,8).map((r,i)=>(
              <div key={i} onClick={()=>setSelectedPlayer(r.p)} style={{ display:"flex", justifyContent:"space-between", padding:"6px 8px", borderRadius:6, cursor:"pointer", background:selectedPlayer===r.p?"#eaf3fb":"transparent", fontSize:13 }}>
                <span>{i+1}. {r.p["Player Name"]}</span>
                <strong>{r.rating}</strong>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Player Selector */}
      <div style={{ marginTop:5, textAlign:"center" }}>
        <select value={selectedPlayer ? String(Math.max(0, filteredPlayers.findIndex((player) => player === selectedPlayer))) : ""} onChange={e=>setSelectedPlayer(filteredPlayers[Number(e.target.value)])} style={{ padding:5, borderRadius:5 }}>
          <option value="">Select Player</option>
          {filteredPlayers.map((p,i)=><option key={i} value={i}>{p["Player Name"]}</option>)}
        </select>
      </div>

      {/* Export PDF */}
      {selectedPlayer && <div style={{ marginTop:7, textAlign:"center" }}>
        <button onClick={exportPDF} style={{background:"#1f77b4", color:"#fff", border:"none", padding:"5px 15px", borderRadius:5, cursor:"pointer"}}>Export PDF</button>
      </div>}
          
          <button
            disabled={!canUseFullTools}
            title={!canUseFullTools ? "Premium is required to use shortlists." : undefined}
            style={{
              marginLeft: 10,
              padding: "8px 14px",
              borderRadius: 6,
              border: "none",
              background: "#1a78cf",
              color: "#fff",
              fontWeight: 700,
              cursor: "pointer",
            }}
            onClick={() => {
              if (!selectedPlayer) {
                alert("Select a player first");
                return;
              }
              const lists = appState?.shortlists || [];
              setSelectedShortlist(String(lists[0]?.id || ""));
              setShortlistPicker(true);
              return;

            }}
          >
            {canUseFullTools ? "➕ Add to Shortlist" : "🔒 Shortlists Require Premium"}
          </button>

      {/* Player Report */}
      {selectedPlayer && <div ref={exportRef}>
          {/* PLAYER BANNER */}
          <div
            style={{
              marginTop: 24,
              padding: "16px 20px",
              background: "#1f77b4",
              color: "#fff",
              borderRadius: 12,
              display: "flex",
              alignItems: "center",
              gap: 18
            }}
          >
            {/* PLAYER PHOTO */}
            <div
              style={{
                width: 92,
                height: 92,
                borderRadius: "50%",
                background: "#ddd",
                overflow: "hidden",
                flexShrink: 0,
                border: "3px solid #fff"
              }}
            >
             <img
               src={photoDataUrl || selectedPhotoCandidates[0] || "/placeholder-player.png"}
               alt={selectedPlayer["Player Name"]}
               crossOrigin="anonymous"
               style={{
                 width: "100%",
                 height: "100%",
                 objectFit: "cover",
                 display: "block"
               }}
               onError={(e) => {
                 const image = e.currentTarget;
                 const nextIndex = Number(image.dataset.photoIndex || "0") + 1;
                 if (selectedPhotoCandidates[nextIndex]) {
                   image.dataset.photoIndex = String(nextIndex);
                   image.src = selectedPhotoCandidates[nextIndex];
                 } else {
                   image.onerror = null;
                   image.src = "/placeholder-player.png";
                 }
               }}
             />

            </div>

            {/* PLAYER NAME + META */}
            <div style={{ lineHeight: 1.25 }}>
              <button
                type="button"
                className="scout-report-player-name"
                onClick={openSelectedPlayerProfile}
                aria-label={`Open ${selectedPlayer["Player Name"]} player profile`}
                title="Open player profile"
                style={{ font: "inherit", fontSize: 26, fontWeight: 700, lineHeight: "inherit", color: "inherit", background: "transparent", border: 0, padding: 0, textAlign: "left", cursor: "pointer" }}
              >
                {selectedPlayer["Player Name"]}
              </button>

              <div style={{ fontSize: 14, opacity: 0.9 }}>
                {selectedPlayer["Primary Position"]}
                {" • "}
                <ClubName club={selectedPlayer.Team || selectedPlayer.Club || selectedPlayer.club} size={18} />
              </div>
            </div>
            <div data-pdf-clips="true" style={{ marginLeft: "auto", display: "flex", alignItems: "center" }}>
              {clipsLink.trim() ? (
                <a
                  data-pdf-clips-link="true"
                  href={clipsLink.trim()}
                  target="_blank"
                  rel="noreferrer"
                  aria-label="Open player clips"
                  title="Click to open clips. Right-click to edit the link."
                  onContextMenu={(event) => {
                    event.preventDefault();
                    const nextLink = window.prompt("Enter the player clips URL", clipsLink);
                    if (nextLink !== null) setClipsLink(nextLink.trim());
                  }}
                  style={{ color: "#fff", textDecoration: "none", cursor: "pointer", display: "block" }}
                >
                  <span style={{ position: "relative", display: "block" }}>
                    <img src="/youtube-clips-icon.png" alt="Open player clips" style={{ width: 76, height: 76, display: "block" }} />
                    <img src="/click-hand-icon-transparent.png" alt="" aria-hidden="true" style={{ position: "absolute", width: 42, height: 42, right: -10, bottom: -10, objectFit: "contain" }} />
                  </span>
                </a>
              ) : (
                <button
                  type="button"
                  data-pdf-clips-link="true"
                  aria-label="Add player clips link"
                  title="Right-click to add a clips link"
                  onContextMenu={(event) => {
                    event.preventDefault();
                    const nextLink = window.prompt("Enter the player clips URL");
                    if (nextLink !== null) setClipsLink(nextLink.trim());
                  }}
                  style={{ border: 0, padding: 0, background: "transparent", cursor: "context-menu" }}
                >
                  <span style={{ position: "relative", display: "block" }}>
                    <img src="/youtube-clips-icon.png" alt="Add player clips link" style={{ width: 76, height: 76, display: "block" }} />
                    <img src="/click-hand-icon-transparent.png" alt="" aria-hidden="true" style={{ position: "absolute", width: 42, height: 42, right: -10, bottom: -10, objectFit: "contain" }} />
                  </span>
                </button>
              )}
            </div>
          </div>

          {/* Info Panel + Pie Charts */}
          <div className="sr-scout-player-info-grid" style={{ marginTop:20, display:"grid", gridTemplateColumns:"300px 1fr", gap:40 }}>
            <div style={{ background:"rgba(255,255,255,0.9)", padding:20, borderRadius:12, lineHeight:2.8, border:"2px solid #1f77b4" }}>
          
              <div>Team: <strong><ClubName club={selectedPlayer.Team || selectedPlayer.Club || selectedPlayer.club} size={18} /></strong></div>
              <div>Position: <strong>{selectedPlayer["Primary Position"]}</strong></div>
              <div>Competition: <strong>{getCompetitionValue(selectedPlayer)}</strong></div>
              <div>Age: <strong>{selectedPlayer.Age}</strong></div>
              <div>Nationality: <strong>{selectedPlayer.Nationality}</strong></div>
              <div>Games Played: <strong>{selectedPlayer["Appearances"]}</strong></div>
              <div>Minutes Played: <strong>{selectedPlayer["Minutes Played"]}</strong></div>
              <div>Average Rating: <strong>{averageRating(selectedPlayer)}</strong></div>
              <div>Overall Rank: <strong>{overallRank(selectedPlayer)} / {filteredPlayers.length}</strong></div>

              {/* PIE CHARTS */}
              <div style={{ display:"flex", flexDirection:"column", gap:20, marginTop:20 }}>
                {selectedPlayer["Primary Position"]?.toLowerCase() === "goalkeeper" ? (
                  <>
                    {renderCategoryPie("Saving", categoryScore(selectedPlayer, goalkeeperMetrics.Saving), "#2ecc71")}
                    {renderCategoryPie("Claims", categoryScore(selectedPlayer, goalkeeperMetrics.Claims), "#e74c3c")}
                    {renderCategoryPie("Passing", categoryScore(selectedPlayer, goalkeeperMetrics.Passing), "#1f77b4")}
                  </>
                ) : (
                  <>
                    {renderCategoryPie("Attacking", categoryScore(selectedPlayer, attackingMetrics), "#2ecc71")}
                    {renderCategoryPie("Defending", categoryScore(selectedPlayer, defendingMetrics), "#e74c3c")}
                    {renderCategoryPie("Ball Carrying", categoryScore(selectedPlayer, ballCarryingMetrics), "#1f77b4")}
                  </>
                )}
              </div>
            </div>

            {/* Metric Percentiles */}
            <div style={{ background:"rgba(255,255,255,0.9)", padding:20, borderRadius:12, border:"2px solid #1f77b4" }}>
              <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center", marginBottom:10, gap:12 }}>
                <h3 style={{ color:"#1f77b4", margin:0 }}>Metric Percentiles</h3>

                {/* Legend */}
                <div style={{ display:"flex", alignItems:"center", gap:14 }}>
                  <div style={{ display:"flex", alignItems:"center", gap:5 }}>
                    <div style={{ width:30, height:10, background:"#2ecc71", borderRadius:3 }} />
                    <span style={{ fontSize:12 }}>Top 25%</span>
                  </div>

                  <div style={{ display:"flex", alignItems:"center", gap:5 }}>
                    <div style={{ width:30, height:10, background:"#f39c12", borderRadius:3 }} />
                    <span style={{ fontSize:12 }}>50%</span>
                  </div>

                  <div style={{ display:"flex", alignItems:"center", gap:5 }}>
                    <div style={{ width:30, height:10, background:"#e74c3c", borderRadius:3 }} />
                    <span style={{ fontSize:12 }}>Below 25%</span>
                  </div>

                  <div style={{ display:"flex", alignItems:"center", gap:5 }}>
                    <div style={{ width:30, height:10, background:"#ffd700", borderRadius:3 }} />
                    <span style={{ fontSize:12 }}>League Average</span>
                  </div>
                </div>
              </div>

              {percentilesForPlayer(selectedPlayer).map(m => (
                <div key={m.metric} style={{ marginBottom:16 }}>
                  <div style={{ display:"flex", justifyContent:"space-between" }}>
                    <div>
                      <strong>{m.metric}</strong>
                      <div style={{ fontSize:12, color:"#666" }}>{m.raw}</div>
                    </div>
                    <strong>{m.value}%</strong>
                  </div>
                  <div style={{ height:10, background:"#e0e0e0", borderRadius:5, marginTop:4 }}>
                    <div style={{
                      width:`${m.value}%`,
                      height:"100%",
                      background: m.value >= 75 ? "#2ecc71" : m.value >= 50 ? "#f39c12" : "#e74c3c",
                      borderRadius:5
                    }}></div>
                  </div>
                  <div style={{ height:10, background:"#eee", borderRadius:5, marginTop:4 }}>
                    <div style={{
                      width:`${m.leagueAvg}%`,
                      height:"100%",
                      background:"#ffd700",
                      borderRadius:5,
                      textAlign:"right",
                      color:"#000",
                      fontSize:10,
                      lineHeight:"10px",
                      paddingRight:2
                    }}>
                      <span>{m.leagueAvg}</span>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Charts */}
          <div className="sr-scout-charts-grid"
            style={{
              marginTop: 32,
              display: "grid",
              gridTemplateColumns: "1fr 1fr",
              gap: 32,
              pageBreakInside: "avoid"
            }}
          >
          {/* Pizza Chart */}
          <div
            style={{
              background: "rgba(255,255,255,0.95)",
              border: "2px solid #1f77b4",
              borderRadius: 12,
              padding: 16
            }}
          >
            <div style={{ textAlign: "center", fontWeight: 700, marginBottom: 10 }}>
              {selectedPlayer["Player Name"]} — Pizza Chart
            </div>

            <ResponsiveContainer width="100%" height={500}>
              <RadarChart data={pizzaData} cx="50%" cy="45%" outerRadius="68%">
                {/* Grid */}
                <PolarGrid
                  gridType="polygon"
                  radialLines
                  stroke="#000"
                  strokeOpacity={0.4}
                />

                {/* Metric labels */}
                <PolarAngleAxis
                  dataKey="metric"
                  tick={{
                    fill: "#000",
                    fontSize: 10,
                    fontWeight: 700
                  }}
                />

                {/* TOOLTIP */}
                <Tooltip
                  content={({ active, payload, label }) => {
                    if (!active || !payload || payload.length === 0) return null;

                    const league = payload.find(p => p.dataKey === "league")?.value;
                    const player = payload.find(p => p.dataKey === "player")?.value;

  return (
    <div
                        style={{
                          background: "#fff",
                          border: "1.5px solid #000",
                          borderRadius: 6,
                          padding: "8px 10px",
                          fontSize: 12
                        }}
                      >
                        <div style={{ fontWeight: 700, marginBottom: 4 }}>
                          {label}
                        </div>

                        <div style={{ color: "#1a78cf", fontWeight: 600 }}>
                          Player: {player}%
                        </div>

                        <div style={{ color: "#000", fontWeight: 600 }}>
                          League Average: {league}%
                        </div>
                      </div>
                    );
                  }}
                />

                {/* LEAGUE AVERAGE */}
                <Radar
                  dataKey="league"
                  stroke="#000"
                  strokeWidth={3}
                  fill="#ffd700"
                  fillOpacity={1}
                  name="League Average"
                  label={({ x, y, value }) => (
                    <g>
                      <rect
                        x={x - 16}
                        y={y - 11}
                        width={32}
                        height={18}
                        fill="#ffd700"
                        stroke="#000"
                        strokeWidth={1.5}
                        rx={3}
                        ry={3}
                      />
                      <text
                        x={x}
                        y={y + 3}
                        textAnchor="middle"
                        fontSize={10}
                        fontWeight={700}
                        fill="#000"
                      >
                        {value}%
                      </text>
                    </g>
                  )}
                />

                {/* PLAYER */}
                <Radar
                  dataKey="player"
                  stroke="#000"
                  strokeWidth={2}
                  fill="#1a78cf"
                  fillOpacity={0.85}
                  name={selectedPlayer["Player Name"]}
                  label={({ x, y, value }) => (
                    <g>
                      <rect
                        x={x - 16}
                        y={y - 11}
                        width={32}
                        height={18}
                        fill="#1a78cf"
                        stroke="#000"
                        strokeWidth={1.5}
                        rx={3}
                        ry={3}
                      />
                      <text
                        x={x}
                        y={y + 3}
                        textAnchor="middle"
                        fontSize={10}
                        fontWeight={700}
                        fill="#fff"
                      >
                        {value}%
                      </text>
                    </g>
                  )}
                />

                {/* Legend */}
                <Legend
                  payload={[
                    { value: selectedPlayer["Player Name"], type: "square", color: "#1a78cf" },
                    { value: "League Average", type: "square", color: "#ffd700" }
                  ]}
                  content={() => (
                    <div style={{ display: "flex", justifyContent: "center", gap: 18, marginTop: 10, fontSize: 12, fontWeight: 600, color: "#000" }}>
                      <span><span style={{ display: "inline-block", width: 14, height: 14, marginRight: 6, verticalAlign: "-2px", background: "#1a78cf", border: "1px solid #000" }} />{selectedPlayer["Player Name"]}</span>
                      <span><span style={{ display: "inline-block", width: 14, height: 14, marginRight: 6, verticalAlign: "-2px", background: "#ffd700", border: "1px solid #000" }} />League Average</span>
                    </div>
                  )}
                  verticalAlign="bottom"
                  align="center"
                  iconType="none"
                  formatter={(value) => {
                    const color = value === "League Average" ? "#ffd700" : "#1a78cf";
                    return (
                      <span
                        style={{
                          display: "flex",
                          alignItems: "center",
                          gap: 6,
                          fontWeight: 600,
                          color: "#000"
                        }}
                      >
                        <span
                          style={{
                            width: 14,
                            height: 14,
                            backgroundColor: color,
                            border: "1px solid #000",
                            display: "inline-block"
                          }}
                        />
                        {value}
                      </span>
                    );
                  }}
                  wrapperStyle={{
                    marginTop: 10,
                    fontSize: 12
                  }}
                />
              </RadarChart>
            </ResponsiveContainer>
          </div>

          <div
            style={{
              background: "rgba(255,255,255,0.95)",
              border: "2px solid #1f77b4",
              borderRadius: 12,
              padding: 16
            }}
          >

              <div style={{ textAlign:"center", fontWeight:600, marginBottom:8, color:"#000" }}>
                {scatterMetrics.x} vs {scatterMetrics.y}
              </div>

              <ResponsiveContainer width="100%" height={500}>
                <ScatterChart>
                  <defs>
                    <linearGradient id="scatterGreen" x1="0" y1="0" x2="1" y2="1">
                      <stop offset="0%" stopColor="#f4f6c2" />
                      <stop offset="100%" stopColor="#79bd8c" />
                    </linearGradient>
                    <linearGradient id="scatterRed" x1="0" y1="1" x2="1" y2="0">
                      <stop offset="0%" stopColor="#cf6f78" />
                      <stop offset="100%" stopColor="#f5d99d" />
                    </linearGradient>
                    <linearGradient id="scatterYellow" x1="1" y1="1" x2="0" y2="0">
                      <stop offset="0%" stopColor="#f5e58d" />
                      <stop offset="100%" stopColor="#edf1c0" />
                    </linearGradient>
                  </defs>
                  <CartesianGrid stroke="#d8d8d8" />
                  <XAxis
                    dataKey="scatterX"
                    type="number"
                    domain={[0, 100]}
                    tickFormatter={(value) => `${value}%`}
                    tick={{ fontSize: 10 }}
                    label={{ value: scatterMetrics.x, position:"bottom", offset:-8, fontWeight:"bold", fontSize:14 }}
                  />
                  <YAxis
                    dataKey="scatterY"
                    type="number"
                    domain={[0, 100]}
                    tickFormatter={(value) => `${value}%`}
                    tick={{ fontSize: 10 }}
                    label={{ value: scatterMetrics.y, angle:-90, position:"left", offset:-2, fontWeight:"bold", fontSize:14 }}
                  />
                  <ReferenceArea x1={0} x2={50} y1={50} y2={100} fill="url(#scatterGreen)" fillOpacity={0.32} />
                  <ReferenceArea x1={50} x2={100} y1={50} y2={100} fill="#75bb88" fillOpacity={0.32} />
                  <ReferenceArea x1={0} x2={50} y1={0} y2={50} fill="url(#scatterRed)" fillOpacity={0.38} />
                  <ReferenceArea x1={50} x2={100} y1={0} y2={50} fill="url(#scatterYellow)" fillOpacity={0.42} />
                  <ReferenceLine x={50} stroke="#222" strokeDasharray="6 4" />
                  <ReferenceLine y={50} stroke="#222" strokeDasharray="6 4" />
                  <Tooltip content={<CustomScatterTooltip />} cursor={{ strokeDasharray: "3 3" }} />
                  <Scatter
                    data={scatterPlotData}
                    dataKey="scatterY"
                    fill="#555555"
                  >
                    <LabelList dataKey="Player Name" content={renderScatterPlayerLabel} fontSize={10} fill="#222" />
                  </Scatter>
                  <Scatter
                    data={selectedScatterPlayer ? [selectedScatterPlayer] : []}
                    dataKey="scatterY"
                    fill="#ff7f0e"
                    shape="circle"
                  >
                  </Scatter>
                  <ReferenceArea x1={0} x2={50} y1={50} y2={100} fill="none" label={{ value: `Strong in ${scatterMetrics.y} Only`, position: "insideTop", fill: "#c28d00", fontWeight: 700, fontSize: 11 }} />
                  <ReferenceArea x1={50} x2={100} y1={50} y2={100} fill="none" label={{ value: "Strong In Both", position: "insideTop", fill: "#16852a", fontWeight: 700, fontSize: 11 }} />
                  <ReferenceArea x1={0} x2={50} y1={0} y2={50} fill="none" label={{ value: "Weak In Both", position: "insideTop", fill: "#f22", fontWeight: 700, fontSize: 11 }} />
                  <ReferenceArea x1={50} x2={100} y1={0} y2={50} fill="none" label={{ value: `Strong in ${scatterMetrics.x} Only`, position: "insideTop", fill: "#c28d00", fontWeight: 700, fontSize: 11 }} />
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          </div>

              
                      {/* AI Scout Summary */}
                      <div style={{ marginTop: 35, marginLeft: 8, }}>
                        <h3 style={{ color: "#1f77b4", marginBottom: 15 }}>
                          Scout Summary
                        </h3>

                        <div
                          style={{
                            background: "transparent",
                            border: "0",
                            borderRadius: 0,
                            padding: 0,
                            lineHeight: 1.6,
                          }}
                        >
                          {selectedPlayer ? (() => {
                            const summary = generateScoutSummaryData(selectedPlayer);

                            return (
                              <div style={{ display: "flex", flexDirection: "column" }}>
                                {summary.reportCount > 0 && <div style={{ color: "#555", marginBottom: 12 }}>{summary.reportCount} published scout report{summary.reportCount === 1 ? "" : "s"} combined</div>}
                                <div data-html2canvas-ignore="true" style={{ order: 2,
                                    marginTop: 18,
                                    background: "rgba(255,255,255,0.95)",
              border: "2px solid #1f77b4",
                                    borderRadius: 8,
                                    padding: 16,
                                  }}
                                >
                                  <h4 style={{ color: "#1f77b4", marginTop: 0, marginBottom: 10 }}>
                                    Upload Player Photo
                                  </h4>

                                  <input
                                    type="file"
                                    accept="image/png"
                                    onChange={(e) => setPhotoFile(e.target.files?.[0] || null)}
                                    style={{ display: "block", marginBottom: 10 }}
                                  />

                                  <button
                                    type="button"
                                    onClick={handlePhotoUpload}
                                    disabled={!photoFile || uploadingPhoto}
                                    style={{
                                      background: "#1f77b4",
                                      color: "#fff",
                                      border: "none",
                                      padding: "8px 12px",
                                      borderRadius: 6,
                                      cursor: uploadingPhoto ? "not-allowed" : "pointer",
                                      fontWeight: 600,
                                    }}
                                  >
                                    {uploadingPhoto ? "Uploading..." : "Upload to Supabase"}
                                  </button>

                                  {photoStatus && (
                                    <div style={{ marginTop: 8, fontSize: 13, color: "#555" }}>
                                      {photoStatus}
                                    </div>
                                  )}
                                </div>

                                <div
                                  style={{ order: 1,
                                    marginTop: 18,
                                    background: "rgba(255,255,255,0.95)",
              border: "2px solid #1f77b4",
                                    borderRadius: 8,
                                    padding: 16,
                                  }}
                                >
                                  <h4 style={{ color: "#1f77b4", marginTop: 0, marginBottom: 10 }}>
                                    Player Summary
                                  </h4>
                                  <p style={{ color: "#000", lineHeight: 1.7, margin: 0 }}>
                                    {getPlayerSummary(selectedPlayer)}
                                  </p>
                                </div>

                              </div>
                            );
                          })() : (
                            <div>No player selected</div>
                          )}
                        </div>
                      </div>

      </div>}

      <style>
        {`.no-export { display: block; } @media print { .no-export { display: none !important; } }`}
      </style>
      </div>
    </>
  );
}

export default ScoutReportPage;
