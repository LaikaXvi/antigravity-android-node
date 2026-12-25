import * as fs from "fs";
import * as path from "path";
import { createHash, randomBytes, randomUUID, timingSafeEqual } from "crypto";
import { NodeLog } from "./nodeLog";

/**
 * Persistent account, session, cross-session settings sync, and role-based access control (RBAC)
 * store for Atmosphere. 1:1 port of NodeAccountStore.kt.
 */
export interface AccountRecord {
  id: string;
  tag: string;
  username: string;
  displayName?: string;
  usernameLocked: boolean;
  email: string;
  color: string;
  avatar: string;
  role: string;
  groups: string[];
  permissions?: string[];
  provider?: string;
  passwordSalt?: string;
  passwordHash?: string;
  settings: Record<string, unknown>;
  createdAt: number;
  lastLoginAt: number;
}

export interface ApiResult {
  status: number;
  body: Record<string, unknown>;
}

const VALID_ROLES = new Set(["owner", "developer", "member", "guest"]);
const PALETTE = [
  "#8ab4f8", "#f472b6", "#34d399", "#fbbf24", "#c084fc",
  "#38bdf8", "#fb7185", "#4ade80", "#fb923c", "#a78bfa",
];

function javaHashCode(str: string): number {
  let h = 0;
  for (let i = 0; i < str.length; i++) {
    h = (Math.imul(31, h) + str.charCodeAt(i)) | 0;
  }
  return Math.abs(h);
}

function colorFor(seed: string): string {
  return PALETTE[javaHashCode(seed) % PALETTE.length];
}

function tagFor(seed: string): string {
  return String(javaHashCode(seed) % 10000).padStart(4, "0");
}

function cleanUsername(raw: string): string {
  return (raw ?? "").trim().replace(/#\d{4}$/, "").trim().slice(0, 27);
}

function cleanAvatar(raw?: string | null): string {
  const v = (raw ?? "").trim();
  if (!v || v.length > 140_000) return "";
  const low = v.toLowerCase();
  if (low.startsWith("data:image/") || low.startsWith("https://") || low.startsWith("http://")) {
    return v;
  }
  return "";
}

function sha256Hex(input: string): string {
  return createHash("sha256").update(input, "utf8").digest("hex");
}

function constantTimeEquals(a: string, b: string): boolean {
  const ab = Buffer.from(a, "utf8");
  const bb = Buffer.from(b, "utf8");
  if (ab.length !== bb.length) return false;
  return timingSafeEqual(ab, bb);
}

function atomicWriteJson(filePath: string, data: unknown): void {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const tmp = `${filePath}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(data), "utf8");
  fs.renameSync(tmp, filePath);
}

export class NodeAccountStore {
  static readonly FIREBASE_PROJECT_ID = "bm-01-bde63";
  static readonly FIREBASE_WEB_API_KEY = "AIzaSyAH88jLmfYbD57DxpRr2y24NmsdHz8mZsI";

  private readonly accountsFile: string;
  private readonly sessionsFile: string;
  private readonly firebaseCache = new Map<string, { accountJson: string; expiresAt: number }>();

  constructor(baseDir: string) {
    this.accountsFile = path.join(baseDir, "agy_accounts.json");
    this.sessionsFile = path.join(baseDir, "agy_sessions.json");
  }

  permissionsForRole(role: string): string[] {
    const r = (role ?? "").toLowerCase();
    if (r === "owner" || r === "developer") {
      return ["chat", "execute_tools", "manage_users", "manage_roles", "host_controls"];
    }
    return ["chat"];
  }

  private allocateUniqueTag(seed: string, accounts: AccountRecord[], excludeId = ""): string {
    const taken = new Set<string>();
    for (const a of accounts) {
      if (a.id !== excludeId && /^\d{4}$/.test(a.tag ?? "")) taken.add(a.tag);
    }
    const base = javaHashCode(seed) % 10000;
    for (let offset = 0; offset < 10000; offset++) {
      const cand = String((base + offset) % 10000).padStart(4, "0");
      if (!taken.has(cand)) return cand;
    }
    return tagFor(seed);
  }

  private deriveUniqueFallbackUsername(
    rawBase: string,
    uid: string,
    tag: string,
    accounts: AccountRecord[],
  ): string {
    const takenLower = new Set<string>();
    for (const a of accounts) {
      if (a.id !== uid) {
        const u = cleanUsername(a.username).toLowerCase();
        if (u) takenLower.add(u);
      }
    }
    const base = cleanUsername(rawBase) || "Client";
    if (!takenLower.has(base.toLowerCase()) && base.toLowerCase() !== "client") return base;
    const taggedCandidate = cleanUsername(`${base.slice(0, 22)}_${tag}`);
    if (!takenLower.has(taggedCandidate.toLowerCase())) return taggedCandidate;
    for (let suffix = 2; suffix < 9999; suffix++) {
      const cand = cleanUsername(`${base.slice(0, 21)}_${suffix}`);
      if (!takenLower.has(cand.toLowerCase())) return cand;
    }
    return cleanUsername(`User_${uid.slice(-6)}`);
  }

  private loadAccounts(): AccountRecord[] {
    if (!fs.existsSync(this.accountsFile)) return [];
    try {
      const parsed = JSON.parse(fs.readFileSync(this.accountsFile, "utf8"));
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  private saveAccounts(list: AccountRecord[]): void {
    try {
      atomicWriteJson(this.accountsFile, list);
    } catch (e) {
      NodeLog.add(`[auth] Save accounts warning: ${e instanceof Error ? e.message : String(e)}`);
    }
  }

  private loadSessions(): Record<string, { accountId: string; createdAt: number; expiresAt: number }> {
    if (!fs.existsSync(this.sessionsFile)) return {};
    try {
      const parsed = JSON.parse(fs.readFileSync(this.sessionsFile, "utf8"));
      return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : {};
    } catch {
      return {};
    }
  }

  private saveSessions(obj: Record<string, { accountId: string; createdAt: number; expiresAt: number }>): void {
    try {
      atomicWriteJson(this.sessionsFile, obj);
    } catch (e) {
      NodeLog.add(`[auth] Save sessions warning: ${e instanceof Error ? e.message : String(e)}`);
    }
  }

  private sanitizeAccount(acc: AccountRecord): AccountRecord {
    const role = (acc.role || "member").toLowerCase();
    const username = acc.username || "Client";
    const tag = acc.tag || tagFor(acc.id || username);
    const defaultGroup = role === "developer" || role === "owner" ? "developers" : "members";
    const out: AccountRecord = {
      id: acc.id,
      tag,
      username,
      displayName: `${username}#${tag}`,
      usernameLocked: acc.usernameLocked !== false,
      email: acc.email || "",
      color: acc.color || colorFor(acc.id),
      avatar: acc.avatar || "",
      role,
      groups: Array.isArray(acc.groups) && acc.groups.length > 0 ? [...acc.groups] : [defaultGroup],
      permissions: this.permissionsForRole(role),
      settings: acc.settings ? { ...acc.settings } : {},
      createdAt: acc.createdAt ?? 0,
      lastLoginAt: acc.lastLoginAt ?? 0,
    };
    if (acc.provider) out.provider = acc.provider;
    return out;
  }

  private createSession(accountId: string): string {
    const sessions = this.loadSessions();
    const token = `agsess_${randomUUID().replace(/-/g, "")}${randomBytes(8).toString("hex")}`;
    const now = Date.now();
    sessions[token] = {
      accountId,
      createdAt: now,
      expiresAt: now + 30 * 24 * 3600 * 1000,
    };
    this.saveSessions(sessions);
    return token;
  }

  hasAnyAccounts(): boolean {
    return this.loadAccounts().length > 0;
  }

  isUsernameAvailable(rawUsername: string, excludeAccountId = ""): boolean {
    const cleaned = cleanUsername(rawUsername);
    if (cleaned.length < 2) return false;
    return !this.loadAccounts().some(
      (a) =>
        a.id !== excludeAccountId &&
        cleanUsername(a.username).toLowerCase() === cleaned.toLowerCase(),
    );
  }

  register(opts: {
    rawUsername: string;
    password: string;
    email?: string;
    preferredColor?: string;
    preferredAvatar?: string;
    preferredClientId?: string;
    preferredTag?: string;
    initialSettings?: Record<string, unknown> | null;
  }): ApiResult {
    const username = cleanUsername(opts.rawUsername);
    const cleanEmail = (opts.email ?? "").trim().toLowerCase().slice(0, 120);
    if (username.length < 2) {
      return { status: 400, body: { ok: false, error: "Username must be at least 2 characters." } };
    }
    if (cleanEmail && (!cleanEmail.includes("@") || !cleanEmail.includes("."))) {
      return { status: 400, body: { ok: false, error: "Enter a valid email address." } };
    }
    if ((opts.password ?? "").length < 4) {
      return { status: 400, body: { ok: false, error: "Password must be at least 4 characters." } };
    }
    const now = Date.now();
    const accounts = this.loadAccounts();
    if (accounts.some((a) => (a.username ?? "").toLowerCase() === username.toLowerCase())) {
      return {
        status: 409,
        body: { ok: false, error: `Username "${username}" is already registered on this world.` },
      };
    }
    if (cleanEmail && accounts.some((a) => (a.email ?? "").toLowerCase() === cleanEmail)) {
      return {
        status: 409,
        body: { ok: false, error: `An account with email "${cleanEmail}" already exists.` },
      };
    }
    const isFirst = accounts.length === 0;
    const role = isFirst ? "developer" : "member";
    const groups = [isFirst ? "developers" : "members"];
    const id =
      (opts.preferredClientId ?? "").trim().slice(0, 48) ||
      `cli_${randomUUID().replace(/-/g, "").slice(0, 10)}`;
    if (accounts.some((a) => a.id === id)) {
      return { status: 409, body: { ok: false, error: "Account identifier already exists." } };
    }
    const reqTag = (opts.preferredTag ?? "").trim();
    const tagTaken = accounts.some((a) => a.tag === reqTag);
    const tag =
      /^\d{4}$/.test(reqTag) && !tagTaken ? reqTag : this.allocateUniqueTag(id, accounts, id);
    const prefColor = (opts.preferredColor ?? "").trim();
    const color = /^#[0-9a-fA-F]{6}$/.test(prefColor) ? prefColor : colorFor(id);
    const avatar = cleanAvatar(opts.preferredAvatar);
    const salt = randomBytes(16).toString("hex");
    const hash = sha256Hex(`${salt}:${opts.password}`);

    const acc: AccountRecord = {
      id,
      tag,
      username,
      usernameLocked: true,
      email: cleanEmail,
      color,
      avatar,
      role,
      groups,
      passwordSalt: salt,
      passwordHash: hash,
      settings: opts.initialSettings ? { ...opts.initialSettings } : {},
      createdAt: now,
      lastLoginAt: now,
    };
    accounts.push(acc);
    this.saveAccounts(accounts);
    const sessionToken = this.createSession(id);
    return {
      status: 200,
      body: { ok: true, sessionToken, account: this.sanitizeAccount(acc) },
    };
  }

  login(rawIdentifier: string, password: string): ApiResult {
    const trimmed = (rawIdentifier ?? "").trim();
    const username = cleanUsername(trimmed);
    if (!trimmed || !(password ?? "").trim()) {
      return { status: 400, body: { ok: false, error: "Enter both email/username and password." } };
    }
    const now = Date.now();
    const accounts = this.loadAccounts();
    const acc = accounts.find((a) => {
      const accEmail = (a.email ?? "").trim();
      return (
        (accEmail && accEmail.toLowerCase() === trimmed.toLowerCase()) ||
        (a.username ?? "").toLowerCase() === username.toLowerCase() ||
        `${a.username}#${a.tag}`.toLowerCase() === trimmed.toLowerCase()
      );
    });
    if (!acc) {
      return { status: 401, body: { ok: false, error: "Invalid credentials." } };
    }
    const salt = acc.passwordSalt ?? "";
    const expected = acc.passwordHash ?? "";
    const actual = sha256Hex(`${salt}:${password}`);
    if (!expected || !constantTimeEquals(expected, actual)) {
      return { status: 401, body: { ok: false, error: "Invalid credentials." } };
    }
    acc.lastLoginAt = now;
    this.saveAccounts(accounts);
    const sessionToken = this.createSession(acc.id);
    return {
      status: 200,
      body: { ok: true, sessionToken, account: this.sanitizeAccount(acc) },
    };
  }

  bindOrSyncExternalAccount(opts: {
    uidRaw: string;
    emailRaw: string;
    authDisplayNameRaw?: string;
    requestedUsernameRaw?: string;
    strictClaim?: boolean;
    preferredColor?: string;
    preferredAvatar?: string | null;
    settingsPatch?: Record<string, unknown> | null;
    externalRoleHint?: string;
    externalGroupsHint?: string[] | null;
  }): ApiResult {
    const uid = (opts.uidRaw ?? "").trim();
    if (!uid) {
      return { status: 400, body: { ok: false, error: "Missing account UID." } };
    }
    const email = (opts.emailRaw ?? "").trim().toLowerCase().slice(0, 120);
    const authDisplayName = (opts.authDisplayNameRaw ?? "").trim();
    const authTagMatch = /#(\d{4})$/.exec(authDisplayName)?.[1] ?? "";
    const authUsername = cleanUsername(authDisplayName);
    const requestedUsername = cleanUsername(opts.requestedUsernameRaw ?? "");
    const strictClaim = Boolean(opts.strictClaim);
    const now = Date.now();

    const accounts = this.loadAccounts();
    const existing = accounts.find((a) => a.id === uid);
    const otherTakenNames = new Set<string>();
    for (const a of accounts) {
      if (a.id !== uid) {
        const n = cleanUsername(a.username).toLowerCase();
        if (n) otherTakenNames.add(n);
      }
    }

    if (strictClaim) {
      if (requestedUsername.length < 2) {
        return { status: 400, body: { ok: false, error: "Username must be at least 2 characters." } };
      }
      if (
        existing &&
        existing.usernameLocked &&
        cleanUsername(existing.username).toLowerCase() !== requestedUsername.toLowerCase()
      ) {
        return {
          status: 409,
          body: { ok: false, error: "This account already has a permanent static username." },
        };
      }
      if (otherTakenNames.has(requestedUsername.toLowerCase())) {
        return {
          status: 409,
          body: {
            ok: false,
            error: `Username "${requestedUsername}" is already claimed by another account.`,
          },
        };
      }
    }

    if (
      email &&
      accounts.some((a) => a.id !== uid && (a.email ?? "").toLowerCase() === email)
    ) {
      return {
        status: 409,
        body: { ok: false, error: `An account with email "${email}" is already bound to a different UID.` },
      };
    }

    const prefColor = (opts.preferredColor ?? "").trim();
    let acc: AccountRecord;
    if (existing) {
      const tagOk =
        /^\d{4}$/.test(existing.tag ?? "") &&
        !accounts.some((a) => a.id !== uid && a.tag === existing.tag);
      existing.tag = tagOk
        ? existing.tag
        : this.allocateUniqueTag(authTagMatch || uid, accounts, uid);
      if (email) existing.email = email;

      const wasLocked = Boolean(existing.usernameLocked);
      const curName = cleanUsername(existing.username);
      const curCollides = !curName || otherTakenNames.has(curName.toLowerCase());
      if (strictClaim && (!wasLocked || curCollides)) {
        existing.username = requestedUsername;
        existing.usernameLocked = true;
      } else if (!wasLocked && authUsername.length >= 2 && !otherTakenNames.has(authUsername.toLowerCase())) {
        existing.username = authUsername;
        existing.usernameLocked = true;
      } else if (curCollides) {
        const cand =
          authUsername.length >= 2 && !otherTakenNames.has(authUsername.toLowerCase())
            ? authUsername
            : requestedUsername.length >= 2 && !otherTakenNames.has(requestedUsername.toLowerCase())
              ? requestedUsername
              : this.deriveUniqueFallbackUsername(email.split("@")[0] ?? "", uid, existing.tag, accounts);
        existing.username = cand;
        existing.usernameLocked =
          authUsername.length >= 2 && cand.toLowerCase() === authUsername.toLowerCase();
      }
      if (/^#[0-9a-fA-F]{6}$/.test(prefColor)) existing.color = prefColor;
      if (opts.preferredAvatar !== undefined && opts.preferredAvatar !== null) {
        existing.avatar = cleanAvatar(opts.preferredAvatar);
      }
      if (
        opts.externalRoleHint &&
        VALID_ROLES.has(opts.externalRoleHint) &&
        existing.role !== "owner"
      ) {
        existing.role = opts.externalRoleHint;
      }
      if (opts.externalGroupsHint && opts.externalGroupsHint.length > 0) {
        existing.groups = [...opts.externalGroupsHint];
      }
      if (opts.settingsPatch) {
        existing.settings = { ...(existing.settings ?? {}), ...opts.settingsPatch };
      }
      existing.lastLoginAt = now;
      acc = existing;
    } else {
      const isFirst = accounts.length === 0;
      const role =
        opts.externalRoleHint && VALID_ROLES.has(opts.externalRoleHint)
          ? opts.externalRoleHint
          : isFirst
            ? "developer"
            : "member";
      const groups =
        opts.externalGroupsHint && opts.externalGroupsHint.length > 0
          ? [...opts.externalGroupsHint]
          : [role === "developer" || role === "owner" ? "developers" : "members"];
      const authTagOk =
        /^\d{4}$/.test(authTagMatch) && !accounts.some((a) => a.tag === authTagMatch);
      const tag = authTagOk ? authTagMatch : this.allocateUniqueTag(uid, accounts, uid);

      let chosenValid = "";
      if (strictClaim) chosenValid = requestedUsername;
      else if (authUsername.length >= 2 && !otherTakenNames.has(authUsername.toLowerCase())) {
        chosenValid = authUsername;
      } else if (
        requestedUsername.length >= 2 &&
        !otherTakenNames.has(requestedUsername.toLowerCase())
      ) {
        chosenValid = requestedUsername;
      }
      const finalUsername =
        chosenValid ||
        this.deriveUniqueFallbackUsername(email.split("@")[0] ?? "", uid, tag, accounts);
      const locked =
        strictClaim ||
        (authUsername.length >= 2 && finalUsername.toLowerCase() === authUsername.toLowerCase());
      const color = /^#[0-9a-fA-F]{6}$/.test(prefColor) ? prefColor : colorFor(uid);
      const avatar = cleanAvatar(opts.preferredAvatar);

      acc = {
        id: uid,
        tag,
        username: finalUsername,
        usernameLocked: locked,
        email,
        color,
        avatar,
        role,
        groups,
        provider: "firebase",
        settings: opts.settingsPatch ? { ...opts.settingsPatch } : {},
        createdAt: now,
        lastLoginAt: now,
      };
      accounts.push(acc);
    }

    this.saveAccounts(accounts);
    const sanitized = this.sanitizeAccount(acc);
    sanitized.provider = "firebase";
    return { status: 200, body: { ok: true, account: sanitized } };
  }

  private async lookupFirebaseIdentity(idToken: string): Promise<Record<string, unknown> | null> {
    const url = `https://identitytoolkit.googleapis.com/v1/accounts:lookup?key=${NodeAccountStore.FIREBASE_WEB_API_KEY}`;
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 6000);
    try {
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ idToken }),
        signal: ctrl.signal,
      });
      if (!res.ok) return null;
      const json = (await res.json()) as { users?: Record<string, unknown>[] };
      return json.users?.[0] ?? null;
    } catch {
      return null;
    } finally {
      clearTimeout(timer);
    }
  }

  async syncFirebaseAccount(opts: {
    idTokenRaw?: string | null;
    requestedUsername?: string;
    strictClaim?: boolean;
    preferredColor?: string;
    preferredAvatar?: string | null;
    settingsPatch?: Record<string, unknown> | null;
  }): Promise<ApiResult> {
    const idToken = (opts.idTokenRaw ?? "").trim();
    if (!idToken) {
      return { status: 401, body: { ok: false, error: "Missing Firebase ID token." } };
    }
    const fbUser = await this.lookupFirebaseIdentity(idToken);
    if (!fbUser) {
      return { status: 401, body: { ok: false, error: "Invalid or expired Firebase ID token." } };
    }
    const result = this.bindOrSyncExternalAccount({
      uidRaw: String(fbUser.localId ?? "").trim(),
      emailRaw: String(fbUser.email ?? "").trim(),
      authDisplayNameRaw: String(fbUser.displayName ?? "").trim(),
      requestedUsernameRaw: opts.requestedUsername,
      strictClaim: opts.strictClaim,
      preferredColor: opts.preferredColor,
      preferredAvatar: opts.preferredAvatar,
      settingsPatch: opts.settingsPatch,
    });
    if (result.status === 200 && result.body.account) {
      this.firebaseCache.set(idToken, {
        accountJson: JSON.stringify(result.body.account),
        expiresAt: Date.now() + 180_000,
      });
      if (this.firebaseCache.size > 64) this.firebaseCache.clear();
    }
    return result;
  }

  async getSessionAccount(sessionToken?: string | null): Promise<AccountRecord | null> {
    const tok = (sessionToken ?? "").trim();
    if (!tok) return null;
    if (!tok.startsWith("agsess_") && tok.split(".").length === 3) {
      const cached = this.firebaseCache.get(tok);
      if (cached && cached.expiresAt > Date.now()) {
        try {
          return JSON.parse(cached.accountJson);
        } catch {
          return null;
        }
      }
      const fbUser = await this.lookupFirebaseIdentity(tok);
      if (!fbUser) return null;
      const uid = String(fbUser.localId ?? "").trim();
      if (!uid) return null;
      const res = this.bindOrSyncExternalAccount({
        uidRaw: uid,
        emailRaw: String(fbUser.email ?? "").trim(),
        authDisplayNameRaw: String(fbUser.displayName ?? "").trim(),
      });
      if (res.status !== 200 || !res.body.account) return null;
      const acc = res.body.account as AccountRecord;
      this.firebaseCache.set(tok, {
        accountJson: JSON.stringify(acc),
        expiresAt: Date.now() + 180_000,
      });
      if (this.firebaseCache.size > 64) this.firebaseCache.clear();
      return acc;
    }

    const now = Date.now();
    const sessions = this.loadSessions();
    const s = sessions[tok];
    if (!s) return null;
    if ((s.expiresAt ?? 0) < now) {
      delete sessions[tok];
      this.saveSessions(sessions);
      return null;
    }
    const acc = this.loadAccounts().find((a) => a.id === s.accountId);
    return acc ? this.sanitizeAccount(acc) : null;
  }

  logout(sessionToken?: string | null): boolean {
    const tok = (sessionToken ?? "").trim();
    if (!tok) return false;
    const sessions = this.loadSessions();
    if (tok in sessions) {
      delete sessions[tok];
      this.saveSessions(sessions);
      return true;
    }
    return false;
  }

  async updateSettings(opts: {
    sessionToken?: string | null;
    settingsPatch?: Record<string, unknown> | null;
    newColor?: string;
    newAvatar?: string | null;
  }): Promise<ApiResult> {
    const tok = (opts.sessionToken ?? "").trim();
    if (!tok) return { status: 401, body: { ok: false, error: "Sign in required." } };
    if (!tok.startsWith("agsess_") && tok.split(".").length === 3) {
      return this.syncFirebaseAccount({
        idTokenRaw: tok,
        preferredColor: opts.newColor,
        preferredAvatar: opts.newAvatar,
        settingsPatch: opts.settingsPatch,
      });
    }
    const sessions = this.loadSessions();
    const s = sessions[tok];
    if (!s) {
      return { status: 401, body: { ok: false, error: "Session expired. Please sign in again." } };
    }
    const accounts = this.loadAccounts();
    const acc = accounts.find((a) => a.id === s.accountId);
    if (!acc) return { status: 404, body: { ok: false, error: "Account not found." } };
    const newColor = (opts.newColor ?? "").trim();
    if (/^#[0-9a-fA-F]{6}$/.test(newColor)) acc.color = newColor;
    if (opts.newAvatar !== undefined && opts.newAvatar !== null) {
      acc.avatar = cleanAvatar(opts.newAvatar);
    }
    if (opts.settingsPatch) {
      acc.settings = { ...(acc.settings ?? {}), ...opts.settingsPatch };
    }
    this.saveAccounts(accounts);
    return { status: 200, body: { ok: true, account: this.sanitizeAccount(acc) } };
  }

  listAccounts(): AccountRecord[] {
    return this.loadAccounts().map((a) => this.sanitizeAccount(a));
  }

  async hasPermission(sessionToken: string | null | undefined, permission: string): Promise<boolean> {
    const acc = await this.getSessionAccount(sessionToken);
    if (!acc || !acc.permissions) return false;
    return acc.permissions.includes(permission);
  }

  async setAccountRole(
    actorSessionToken: string | null | undefined,
    targetAccountId: string,
    newRoleRaw: string,
    groupsArr?: string[] | null,
  ): Promise<ApiResult> {
    if (!(await this.hasPermission(actorSessionToken, "manage_roles"))) {
      return {
        status: 403,
        body: { ok: false, error: "Forbidden: Developer role required to manage user roles." },
      };
    }
    const newRole = (newRoleRaw ?? "").trim().toLowerCase();
    if (!VALID_ROLES.has(newRole)) {
      return { status: 400, body: { ok: false, error: `Invalid role: ${newRoleRaw}` } };
    }
    const accounts = this.loadAccounts();
    const target = accounts.find((a) => a.id === targetAccountId);
    if (!target) {
      return { status: 404, body: { ok: false, error: "Target account not found." } };
    }
    target.role = newRole;
    if (groupsArr && Array.isArray(groupsArr)) {
      target.groups = [...groupsArr];
    } else {
      target.groups = [
        newRole === "developer" || newRole === "owner" ? "developers" : `${newRole}s`,
      ];
    }
    this.saveAccounts(accounts);
    return { status: 200, body: { ok: true, account: this.sanitizeAccount(target) } };
  }
}
