import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { supabase } from "./supabaseClient";
import { migrateAndLoadState, saveCloudState, syncPublishedReports } from "./cloudState";
import { normalizeWorkspaceKey } from "./planAccess";

const AuthContext = createContext(null);

// Supabase persists the session in localStorage. Keep a small per-user resume
// snapshot so a mobile browser that discards a suspended tab can paint the
// approved app immediately while the live profile and cloud state refresh.
function readResumeSnapshot() {
  try {
    if (typeof window === "undefined") return null;
    const authKey = Object.keys(window.localStorage).find((key) => /^sb-.+-auth-token$/.test(key));
    const storedAuth = authKey ? JSON.parse(window.localStorage.getItem(authKey) || "null") : null;
    const session = storedAuth?.currentSession || storedAuth?.session || storedAuth;
    const userId = session?.user?.id;
    if (!userId || !session?.access_token) return null;
    const snapshot = JSON.parse(window.localStorage.getItem(`scoutpro:resume:${userId}`) || "null");
    if (!snapshot?.profile?.approved) return null;
    return { session, ...snapshot };
  } catch {
    return null;
  }
}

export function AuthProvider({ children }) {
  const [resumeSnapshot] = useState(readResumeSnapshot);
  const [session, setSession] = useState(resumeSnapshot?.session || null);
  const [profile, setProfile] = useState(resumeSnapshot?.profile || null);
  const [entitlement, setEntitlement] = useState(resumeSnapshot?.entitlement || null);
  const [workspaceEntitlement, setWorkspaceEntitlement] = useState(resumeSnapshot?.workspaceEntitlement || null);
  const [loading, setLoading] = useState(!resumeSnapshot?.profile?.approved);
  const [appState, setAppState] = useState(resumeSnapshot?.appState || null);
  const [profileError, setProfileError] = useState("");
  const cloudSaveQueue = useRef(Promise.resolve());
  const loadEntitlements = useCallback(async (userId, profileData) => {
    if (!userId) { setEntitlement(null); setWorkspaceEntitlement(null); return { entitlement: null, workspaceEntitlement: null }; }
    const { data: planData, error: planError } = await supabase.from("account_entitlements")
      .select("plan_code,status,trial_started_at,trial_ends_at,trial_report_limit,published_reports_used,stripe_customer_id,stripe_subscription_id,stripe_price_id,current_period_end,cancel_at_period_end")
      .eq("user_id", userId).maybeSingle();
    if (planError) {
      if (!/account_entitlements|schema cache|does not exist/i.test(planError.message || "")) console.error("Could not load plan access", planError);
      setEntitlement(null);
    } else setEntitlement(planData || null);
    let workspacePlanData = null;
    if (profileData?.approved && ["club", "organization"].includes(profileData.workspace_type) && profileData.club) {
      const workspaceKey = normalizeWorkspaceKey(profileData.club);
      const { data, error } = await supabase.from("workspace_entitlements")
        .select("workspace_key,workspace_name,plan_code,status,stripe_customer_id,stripe_subscription_id,stripe_price_id,current_period_end,cancel_at_period_end,seat_limit")
        .eq("workspace_key", workspaceKey).maybeSingle();
      if (error) {
        if (!/workspace_entitlements|schema cache|does not exist/i.test(error.message || "")) console.error("Could not load workspace plan", error);
        setWorkspaceEntitlement(null);
      } else setWorkspaceEntitlement(data || null);
      workspacePlanData = data || null;
    } else setWorkspaceEntitlement(null);
    return { entitlement: planData || null, workspaceEntitlement: workspacePlanData };
  }, []);
  const loadProfile = useCallback(async (user) => {
    if (!user) { setProfile(null); setEntitlement(null); setWorkspaceEntitlement(null); setAppState(null); setProfileError(""); return; }
    const { data, error } = await supabase.from("profiles").select("*").eq("id", user.id).maybeSingle();
    if (error) { console.error("Could not load account profile", error); setProfile(null); setProfileError(error.message || String(error)); return; }
    if (!data) { setProfile(null); setProfileError("No profile row was returned for this user."); return; }
    setProfileError("");
    setProfile(data || null);
    if (!data?.approved) {
      try { localStorage.removeItem(`scoutpro:resume:${user.id}`); } catch {}
    }
    const accessSnapshot = await loadEntitlements(user.id, data);
    let cachedAppState = null;
    if (data?.approved) {
      try {
        const state = await migrateAndLoadState(user);
        cachedAppState = state;
        setAppState(state);
        await syncPublishedReports(user, state, data.club);
      } catch (error) { console.error("Could not load cloud data", error); }
    }
    try { localStorage.setItem(`scoutpro:resume:${user.id}`, JSON.stringify({ profile: data, appState: cachedAppState, ...accessSnapshot })); } catch {}
  }, [loadEntitlements]);
  useEffect(() => {
    supabase.auth.getSession().then(({ data }) => setSession(data.session)).catch(() => setSession(null));
    const { data: listener } = supabase.auth.onAuthStateChange((event, next) => {
      if (event === "SIGNED_OUT") {
        try {
          Object.keys(localStorage).filter((key) => key.startsWith("scoutpro:resume:")).forEach((key) => localStorage.removeItem(key));
        } catch {}
      }
      setSession(next);
    });
    return () => listener.subscription.unsubscribe();
  }, []);
  useEffect(() => {
    if (!session?.user) { setProfile(null); setEntitlement(null); setWorkspaceEntitlement(null); setAppState(null); setLoading(false); return; }
    const canResume = resumeSnapshot?.session?.user?.id === session.user.id && Boolean(resumeSnapshot?.profile?.approved);
    if (!canResume) setLoading(true);
    loadProfile(session.user).finally(() => setLoading(false));
  }, [session, loadProfile, resumeSnapshot]);
  const updateAppState = (next) => {
    setAppState(next);
    const saveUser = session?.user;
    if (!saveUser) return Promise.resolve();
    try {
      const key = `scoutpro:resume:${saveUser.id}`;
      const cached = JSON.parse(localStorage.getItem(key) || "{}");
      localStorage.setItem(key, JSON.stringify({ ...cached, appState: next }));
    } catch {}
    // Keep full-row app-state upserts in order. Rapid squad edits can otherwise
    // finish out of order and let an older snapshot overwrite the saved plan.
    const save = cloudSaveQueue.current.catch(() => {}).then(() => saveCloudState(saveUser, next));
    cloudSaveQueue.current = save;
    return save.catch((error) => {
      console.error("Could not save cloud data", error);
      throw error;
    });
  };
  const refreshAppState = useCallback(async () => {
    const activeUser = session?.user;
    if (!activeUser) return null;
    const { data, error } = await supabase.from("user_app_state").select("*").eq("user_id", activeUser.id).maybeSingle();
    if (error) throw error;
    if (!data) return null;
    const latest = {
      assignments: data.assignments || [],
      shortlists: data.shortlists || [],
      shortlistFolders: data.shortlistFolders || data.squadPlan?.shortlistFolders || [],
      tags: data.tags || [],
      squadPlan: data.squadPlan || { savedPlans: [] },
      playerSummaries: data.playerSummaries || {},
    };
    setAppState(latest);
    return latest;
  }, [session?.user]);
  const refreshProfile = useCallback(() => loadProfile(session?.user), [loadProfile, session?.user]);
  const refreshEntitlements = useCallback(() => loadEntitlements(session?.user?.id, profile), [loadEntitlements, session?.user?.id, profile]);
  return <AuthContext.Provider value={{ session, user: session?.user || null, profile, entitlement, workspaceEntitlement, refreshEntitlements, profileError, appState, updateAppState, refreshAppState, loading, refreshProfile }}>{children}</AuthContext.Provider>;
}
export const useAuth = () => useContext(AuthContext);
