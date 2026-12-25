import * as fs from "fs";
import * as path from "path";
import { randomUUID } from "crypto";
import { NodeLog } from "./nodeLog";

/**
 * Persistent conversations, user roster, typing indicators, and live in-progress turns.
 * 1:1 port of NodeConversationStore.kt.
 */
export interface SenderInfo {
  id: string;
  name: string;
  color: string;
  tag: string;
  avatar?: string;
}

export interface UserRecord {
  id: string;
  name: string;
  tag: string;
  color: string;
  avatar: string;
  joinedAt: number;
  lastSeen: number;
  online?: boolean;
}

export interface ChatMessage {
  role: string;
  content: string;
  createdAt?: number;
  completedAt?: number;
  startedAt?: number;
  durationMs?: number;
  status?: string;
  userCancelled?: boolean;
  autonomous?: boolean;
  autonomousPhase?: string;
  senderId?: string;
  senderName?: string;
  senderColor?: string;
  senderAvatar?: string;
  tools?: Record<string, unknown>[];
  phases?: Record<string, unknown>[];
  steps?: Record<string, unknown>[];
}

export interface ConversationRecord {
  id: string;
  conversationId: string;
  title: string;
  customTitle?: boolean;
  folder?: string;
  isGroup: boolean;
  createdAt: number;
  updatedAt: number;
  participants?: Array<{ id: string; name: string; color: string; avatar?: string }>;
  messages: ChatMessage[];
  inProgress?: boolean;
  typing?: Array<{ id: string; name: string; color: string; avatar?: string }>;
}

interface TypingEntry {
  conversationId: string;
  userId: string;
  name: string;
  color: string;
  avatar: string;
  expiresAt: number;
}

interface LiveTurn {
  conversationId: string;
  userText: string;
  startedAt: number;
  sender: SenderInfo | null;
  status: string;
  textBuf: string;
  tools: Record<string, unknown>[];
  phases: Record<string, unknown>[];
  steps: Record<string, unknown>[] | null;
}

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

function cleanAvatar(raw?: string | null): string {
  const v = (raw ?? "").trim();
  if (!v || v.length > 140_000) return "";
  const low = v.toLowerCase();
  if (low.startsWith("data:image/") || low.startsWith("https://") || low.startsWith("http://")) {
    return v;
  }
  return "";
}

function atomicWriteJson(filePath: string, data: unknown): void {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const tmp = `${filePath}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(data), "utf8");
  fs.renameSync(tmp, filePath);
}

export class NodeConversationStore {
  private readonly file: string;
  private readonly usersFile: string;
  private readonly nodeIdFile: string;
  private readonly maxConversations = 40;
  private readonly maxMessagesPerConv = 80;
  private liveTurn: LiveTurn | null = null;
  private readonly typingEntries = new Map<string, TypingEntry>();

  readonly nodeId: string;
  readonly nodeTag: string;

  constructor(baseDir: string) {
    fs.mkdirSync(baseDir, { recursive: true });
    this.file = path.join(baseDir, "agy_conversations.json");
    this.usersFile = path.join(baseDir, "agy_users.json");
    this.nodeIdFile = path.join(baseDir, "agy_node_id.txt");
    this.nodeId = this.loadOrCreateNodeId();
    this.nodeTag = this.tagForId(this.nodeId);
  }

  private loadOrCreateNodeId(): string {
    try {
      if (fs.existsSync(this.nodeIdFile)) {
        const existing = fs.readFileSync(this.nodeIdFile, "utf8").trim();
        if (existing) return existing;
      }
      const created = `node_${randomUUID().replace(/-/g, "").slice(0, 10)}`;
      fs.writeFileSync(this.nodeIdFile, created, "utf8");
      return created;
    } catch {
      return `node_${randomUUID().replace(/-/g, "").slice(0, 10)}`;
    }
  }

  colorForUser(seed: string): string {
    return PALETTE[javaHashCode(seed) % PALETTE.length];
  }

  tagForId(seed: string): string {
    return String(javaHashCode(seed) % 10000).padStart(4, "0");
  }

  formatTaggedName(rawName: string, tag: string): string {
    const clean = (rawName ?? "").trim().replace(/#\d{4}$/, "").trim().slice(0, 27);
    const base = clean || "Client";
    return `${base}#${tag}`;
  }

  parseSender(obj?: Record<string, unknown> | null): SenderInfo | null {
    if (!obj) return null;
    const rawName = String(obj.name ?? "").trim().slice(0, 36);
    const id =
      String(obj.id ?? "").trim().slice(0, 48) ||
      (rawName ? `cli_${javaHashCode(rawName.toLowerCase()).toString(36)}` : "");
    if (!id && !rawName) return null;
    const finalId = id || `cli_${randomUUID().replace(/-/g, "").slice(0, 8)}`;
    const rawTag = String(obj.tag ?? "").trim();
    const tag = /^\d{4}$/.test(rawTag) ? rawTag : this.tagForId(finalId);
    const finalName = this.formatTaggedName(rawName, tag);
    const rawColor = String(obj.color ?? "").trim();
    const color = /^#[0-9a-fA-F]{6}$/.test(rawColor) ? rawColor : this.colorForUser(finalId);
    const avatar = cleanAvatar(String(obj.avatar || obj.senderAvatar || ""));
    return { id: finalId, name: finalName, color, tag, avatar };
  }

  setTyping(conversationId: string, sender: SenderInfo, isTyping: boolean, ttlMs = 5_000): void {
    const cid = (conversationId ?? "").trim();
    if (!cid || !sender.id) return;
    const key = `${cid}::${sender.id}`;
    if (!isTyping) {
      this.typingEntries.delete(key);
      return;
    }
    const storedAvatar = sender.avatar || this.lookupUserAvatar(sender.id);
    this.typingEntries.set(key, {
      conversationId: cid,
      userId: sender.id,
      name: sender.name,
      color: sender.color,
      avatar: storedAvatar,
      expiresAt: Date.now() + Math.min(15_000, Math.max(1_500, ttlMs)),
    });
  }

  clearTyping(conversationId?: string | null, userId?: string | null): void {
    const uid = (userId ?? "").trim();
    if (!uid) return;
    const cid = (conversationId ?? "").trim();
    if (cid) {
      this.typingEntries.delete(`${cid}::${uid}`);
    } else {
      for (const [k, v] of this.typingEntries) {
        if (v.userId === uid) this.typingEntries.delete(k);
      }
    }
  }

  getTyping(
    conversationId: string,
    excludeUserId = "",
  ): Array<{ id: string; name: string; color: string; avatar?: string }> {
    const now = Date.now();
    for (const [k, v] of this.typingEntries) {
      if (v.expiresAt <= now) this.typingEntries.delete(k);
    }
    const cid = (conversationId ?? "").trim();
    if (!cid) return [];
    const arr: Array<{ id: string; name: string; color: string; avatar?: string }> = [];
    for (const entry of this.typingEntries.values()) {
      if (entry.conversationId === cid && entry.userId !== excludeUserId && entry.expiresAt > now) {
        const item: { id: string; name: string; color: string; avatar?: string } = {
          id: entry.userId,
          name: entry.name,
          color: entry.color,
        };
        if (entry.avatar) item.avatar = entry.avatar;
        arr.push(item);
      }
    }
    return arr;
  }

  lookupUserAvatar(userId: string): string {
    if (!userId) return "";
    return this.loadUsers().find((u) => u.id === userId)?.avatar ?? "";
  }

  enrichSender(sender: SenderInfo | null): SenderInfo | null {
    if (!sender) return null;
    if (sender.avatar) return sender;
    const saved = this.lookupUserAvatar(sender.id);
    return saved ? { ...sender, avatar: saved } : sender;
  }

  private loadUsers(): UserRecord[] {
    if (!fs.existsSync(this.usersFile)) return [];
    try {
      const parsed = JSON.parse(fs.readFileSync(this.usersFile, "utf8"));
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  private saveUsers(list: UserRecord[]): void {
    try {
      atomicWriteJson(this.usersFile, list.slice(0, 50));
    } catch (e) {
      NodeLog.add(`[users] Save warning: ${e instanceof Error ? e.message : String(e)}`);
    }
  }

  upsertUser(sender: SenderInfo, overwriteAvatar = false): UserRecord {
    const now = Date.now();
    const senderBase = sender.name.split("#")[0].trim();
    const list = this.loadUsers();

    // Scrub any stale cross-account poisoned username duplicates on different user IDs
    if (senderBase && senderBase.toLowerCase() !== "client") {
      for (const other of list) {
        if (other.id && other.id !== sender.id) {
          const otherBase = (other.name ?? "").split("#")[0].trim();
          if (otherBase.toLowerCase() === senderBase.toLowerCase()) {
            const otherTag = /^\d{4}$/.test(other.tag ?? "")
              ? other.tag
              : this.tagForId(other.id);
            other.name = `Client#${otherTag}`;
          }
        }
      }
    }

    const existing = list.find((u) => u.id === sender.id);
    let obj: UserRecord;
    if (existing) {
      existing.name = sender.name;
      existing.tag = sender.tag;
      existing.color = sender.color;
      if (overwriteAvatar || sender.avatar) {
        existing.avatar = sender.avatar ?? "";
      }
      existing.lastSeen = now;
      obj = existing;
    } else {
      obj = {
        id: sender.id,
        name: sender.name,
        tag: sender.tag,
        color: sender.color,
        avatar: sender.avatar ?? "",
        joinedAt: now,
        lastSeen: now,
      };
      list.unshift(obj);
    }
    list.sort((a, b) => (b.lastSeen ?? 0) - (a.lastSeen ?? 0));
    this.saveUsers(list);
    return { ...obj };
  }

  listUsers(): UserRecord[] {
    const now = Date.now();
    return this.loadUsers().map((u) => ({
      ...u,
      online: now - (u.lastSeen ?? 0) < 90_000,
    }));
  }

  deleteUser(id: string): boolean {
    const list = this.loadUsers();
    const filtered = list.filter((u) => u.id !== id);
    if (filtered.length !== list.length) {
      this.saveUsers(filtered);
      return true;
    }
    return false;
  }

  private loadConvs(): ConversationRecord[] {
    if (!fs.existsSync(this.file)) return [];
    try {
      const parsed = JSON.parse(fs.readFileSync(this.file, "utf8"));
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  private saveConvs(list: ConversationRecord[]): void {
    try {
      atomicWriteJson(this.file, list.slice(0, this.maxConversations));
    } catch (e) {
      NodeLog.add(`[conv] Save warning: ${e instanceof Error ? e.message : String(e)}`);
    }
  }

  private addParticipant(conv: ConversationRecord, sender: SenderInfo | null): void {
    if (!sender) return;
    if (!Array.isArray(conv.participants)) conv.participants = [];
    const existing = conv.participants.find((p) => p.id === sender.id);
    if (existing) {
      existing.name = sender.name;
      existing.color = sender.color;
      if (sender.avatar) existing.avatar = sender.avatar;
      return;
    }
    const entry: { id: string; name: string; color: string; avatar?: string } = {
      id: sender.id,
      name: sender.name,
      color: sender.color,
    };
    if (sender.avatar) entry.avatar = sender.avatar;
    conv.participants.push(entry);
    if (conv.participants.length > 1) conv.isGroup = true;
  }

  private attachSenderFields(msg: ChatMessage, sender: SenderInfo | null): void {
    if (!sender) return;
    msg.senderId = sender.id;
    msg.senderName = sender.name;
    msg.senderColor = sender.color;
    if (sender.avatar) msg.senderAvatar = sender.avatar;
  }

  private findOrCreate(
    list: ConversationRecord[],
    cid: string,
    userText: string,
    priorMessages: ChatMessage[] | null | undefined,
    now: number,
    isGroup = true,
  ): ConversationRecord {
    const existing = list.find((c) => c.conversationId === cid || c.id === cid);
    if (existing) {
      if (isGroup) existing.isGroup = true;
      return existing;
    }
    const seedMsgs: ChatMessage[] = [];
    if (Array.isArray(priorMessages)) {
      const start = Math.max(0, priorMessages.length - 20);
      for (let i = start; i < priorMessages.length; i++) {
        const pm = priorMessages[i];
        if (!pm || (pm.role !== "user" && pm.role !== "assistant") || !pm.content) continue;
        const m: ChatMessage = {
          role: pm.role,
          content: pm.content,
          createdAt: now - 1000 * (priorMessages.length - i),
        };
        if (pm.senderId) m.senderId = pm.senderId;
        if (pm.senderName) m.senderName = pm.senderName;
        if (pm.senderColor) m.senderColor = pm.senderColor;
        if (pm.senderAvatar) m.senderAvatar = pm.senderAvatar;
        seedMsgs.push(m);
      }
    }
    const firstRaw = (seedMsgs.length > 0 ? seedMsgs[0].content : userText) ?? "";
    const firstTitle = firstRaw.trim().replace(/\s+/g, " ").slice(0, 48) || "Conversation";
    const created: ConversationRecord = {
      id: cid,
      conversationId: cid,
      title: firstTitle,
      isGroup,
      createdAt: now,
      updatedAt: now,
      messages: seedMsgs,
    };
    list.unshift(created);
    return created;
  }

  appendUserOnlyMessage(
    requestedConversationId: string | null | undefined,
    userText: string,
    sender: SenderInfo | null,
    priorMessages?: ChatMessage[] | null,
  ): string {
    const now = Date.now();
    const cid = requestedConversationId?.trim() || `grp-${randomUUID().slice(0, 8)}`;
    const enriched = this.enrichSender(sender);
    if (enriched) {
      this.upsertUser(enriched);
      this.clearTyping(cid, enriched.id);
    }
    const list = this.loadConvs();
    const existing = this.findOrCreate(list, cid, userText, priorMessages, now, true);
    this.addParticipant(existing, enriched);
    if (userText.trim()) {
      const msg: ChatMessage = { role: "user", content: userText, createdAt: now };
      this.attachSenderFields(msg, enriched);
      existing.messages.push(msg);
    }
    if (existing.messages.length > this.maxMessagesPerConv) {
      existing.messages = existing.messages.slice(-this.maxMessagesPerConv);
    }
    existing.updatedAt = now;
    list.sort((a, b) => (b.updatedAt ?? 0) - (a.updatedAt ?? 0));
    this.saveConvs(list);
    return cid;
  }

  mostRecentConversationId(): string | null {
    const found = this.loadConvs().find((c) => {
      const id = (c.conversationId || c.id || "").trim();
      return id && id !== "mind_autonomous";
    });
    return found ? (found.conversationId || found.id).trim() : null;
  }

  appendAutonomousAssistantMessage(
    requestedConversationId: string | null | undefined,
    content: string,
    phase = "REACHING_OUT",
  ): string {
    const clean = (content ?? "").trim();
    const now = Date.now();
    const list = this.loadConvs();
    const req = (requestedConversationId ?? "").trim();
    const cid =
      req && req !== "mind_autonomous"
        ? req
        : this.mostRecentConversationId() || `mind-${randomUUID().slice(0, 8)}`;
    const existing = this.findOrCreate(list, cid, clean.slice(0, 48), null, now, true);
    if (clean) {
      existing.messages.push({
        role: "assistant",
        content: clean,
        createdAt: now,
        completedAt: now,
        durationMs: 0,
        autonomous: true,
        autonomousPhase: phase,
      });
    }
    if (existing.messages.length > this.maxMessagesPerConv) {
      existing.messages = existing.messages.slice(-this.maxMessagesPerConv);
    }
    existing.updatedAt = now;
    list.sort((a, b) => (b.updatedAt ?? 0) - (a.updatedAt ?? 0));
    this.saveConvs(list);
    return cid;
  }

  startTurn(
    requestedConversationId: string | null | undefined,
    userText: string,
    priorMessages?: ChatMessage[] | null,
    sender: SenderInfo | null = null,
    isGroup = true,
  ): string {
    const now = Date.now();
    const key = requestedConversationId?.trim() || `pending-${randomUUID().slice(0, 8)}`;
    const enriched = this.enrichSender(sender);
    if (enriched) {
      this.upsertUser(enriched);
      this.clearTyping(key, enriched.id);
    }
    const list = this.loadConvs();
    const conv = this.findOrCreate(list, key, userText, priorMessages, now, isGroup);
    this.addParticipant(conv, enriched);
    conv.updatedAt = now;
    list.sort((a, b) => (b.updatedAt ?? 0) - (a.updatedAt ?? 0));
    this.saveConvs(list);
    this.liveTurn = {
      conversationId: key,
      userText,
      startedAt: now,
      sender: enriched,
      status: "Thinking…",
      textBuf: "",
      tools: [],
      phases: [],
      steps: null,
    };
    return key;
  }

  updateLiveTurn(turnKey: string, ev: Record<string, unknown>): void {
    const lt = this.liveTurn;
    if (!lt) return;
    if (lt.conversationId !== turnKey && !turnKey.startsWith("pending-")) return;

    const realCid = String(ev.conversationId || ev.conversation_id || "").trim();
    if (realCid && realCid !== lt.conversationId) {
      const oldKey = lt.conversationId;
      lt.conversationId = realCid;
      if (oldKey.startsWith("pending-")) {
        const list = this.loadConvs();
        const pending = list.find((c) => c.id === oldKey);
        if (pending) {
          pending.id = realCid;
          pending.conversationId = realCid;
          this.saveConvs(list);
        }
      }
    }
    if (typeof ev.status === "string" && ev.status.trim()) lt.status = ev.status;
    if (ev.phase && typeof ev.phase === "object") {
      const pCopy = { ...(ev.phase as Record<string, unknown>) };
      const pid = String(pCopy.id ?? "");
      const idx = pid ? lt.phases.findIndex((p) => String(p.id ?? "") === pid) : -1;
      if (idx >= 0) {
        if (!pCopy.startedAt && lt.phases[idx].startedAt) {
          pCopy.startedAt = lt.phases[idx].startedAt;
        }
        lt.phases[idx] = pCopy;
      } else {
        if (!pCopy.startedAt) pCopy.startedAt = Date.now();
        lt.phases.push(pCopy);
      }
    }
    if (typeof ev.delta === "string" && ev.delta && lt.textBuf.length < 32_000) {
      lt.textBuf += ev.delta;
    }
    if (Array.isArray(ev.steps)) {
      lt.steps = ev.steps.map((s) => ({ ...s }));
    }
    if (ev.tool && typeof ev.tool === "object") {
      const tool = ev.tool as Record<string, unknown>;
      const tName = String(tool.name ?? "");
      const tStatus = String(tool.status ?? "");
      if (tStatus === "done" || tStatus === "error") {
        let foundIdx = -1;
        for (let i = lt.tools.length - 1; i >= 0; i--) {
          if (lt.tools[i].name === tName && lt.tools[i].status === "running") {
            foundIdx = i;
            break;
          }
        }
        if (foundIdx >= 0) lt.tools[foundIdx] = tool;
        else lt.tools.push(tool);
      } else {
        lt.tools.push(tool);
      }
    }
  }

  finishTurn(opts: {
    turnKey: string;
    finalConversationId?: string | null;
    userText: string;
    reply: string;
    tools?: Record<string, unknown>[] | null;
    priorMessages?: ChatMessage[] | null;
    sender?: SenderInfo | null;
    isGroup?: boolean;
    phases?: Record<string, unknown>[] | null;
    steps?: Record<string, unknown>[] | null;
    userCancelled?: boolean;
  }): void {
    const now = Date.now();
    const lt = this.liveTurn;
    const cid =
      opts.finalConversationId?.trim() || lt?.conversationId?.trim() || opts.turnKey;
    const startedAt = lt?.startedAt ?? now;
    const resolvedSender = this.enrichSender(opts.sender ?? lt?.sender ?? null);
    this.liveTurn = null;

    let list = this.loadConvs();
    if (opts.turnKey !== cid && opts.turnKey.startsWith("pending-")) {
      list = list.filter((c) => c.id !== opts.turnKey);
    }
    const existing = this.findOrCreate(
      list,
      cid,
      opts.userText,
      opts.priorMessages,
      now,
      opts.isGroup ?? true,
    );
    this.addParticipant(existing, resolvedSender);

    if (opts.userText.trim()) {
      const uMsg: ChatMessage = { role: "user", content: opts.userText, createdAt: startedAt };
      this.attachSenderFields(uMsg, resolvedSender);
      existing.messages.push(uMsg);
    }
    if (opts.reply.trim() || opts.userCancelled) {
      const aMsg: ChatMessage = {
        role: "assistant",
        content: opts.reply.trim() || "(Paused by user)",
        createdAt: startedAt,
        completedAt: now,
        durationMs: Math.max(0, now - startedAt),
      };
      if (opts.userCancelled) aMsg.userCancelled = true;
      if (opts.tools && opts.tools.length > 0) aMsg.tools = opts.tools;
      if (opts.phases && opts.phases.length > 0) aMsg.phases = opts.phases;
      const finalSteps = opts.steps ?? lt?.steps;
      if (finalSteps && finalSteps.length > 0) aMsg.steps = finalSteps;
      existing.messages.push(aMsg);
    }
    if (existing.messages.length > this.maxMessagesPerConv) {
      existing.messages = existing.messages.slice(-this.maxMessagesPerConv);
    }
    if (!existing.customTitle && (!existing.title || existing.title === "Conversation")) {
      const t = opts.userText.trim().replace(/\s+/g, " ").slice(0, 48);
      if (t) existing.title = t;
    }
    existing.updatedAt = now;
    list.sort((a, b) => (b.updatedAt ?? 0) - (a.updatedAt ?? 0));
    this.saveConvs(list);
  }

  listSummaries(activeCid?: string | null): Array<Record<string, unknown>> {
    const list = this.loadConvs();
    const lt = this.liveTurn;
    return list.map((c) => {
      const cid = c.conversationId || c.id;
      const inProg = Boolean(lt && (lt.conversationId === cid || c.id === lt.conversationId));
      const count = (c.messages?.length ?? 0) + (inProg ? 2 : 0);
      const isLive = inProg || Boolean(activeCid && cid === activeCid);
      const partCount = c.participants?.length ?? 0;
      return {
        id: c.id || cid,
        conversationId: cid,
        title: c.title || "Conversation",
        customTitle: Boolean(c.customTitle),
        folder: c.folder ?? "",
        updatedAt: inProg ? Date.now() : (c.updatedAt ?? 0),
        messageCount: count,
        isLive,
        inProgress: inProg,
        isGroup: Boolean(c.isGroup) || partCount > 1,
        participantCount: partCount,
      };
    });
  }

  getConversation(id: string): ConversationRecord | null {
    const found = this.loadConvs().find((c) => c.id === id || c.conversationId === id);
    if (!found) return null;
    const copy: ConversationRecord = JSON.parse(JSON.stringify(found));
    const lt = this.liveTurn;
    const cid = copy.conversationId || copy.id;
    const inProg = Boolean(lt && (lt.conversationId === cid || copy.id === lt.conversationId));
    copy.inProgress = inProg;
    copy.typing = this.getTyping(cid);
    const usersById = new Map(this.loadUsers().map((u) => [u.id, u]));
    if (!Array.isArray(copy.messages)) copy.messages = [];
    if (inProg && lt) {
      if (lt.userText.trim()) {
        const uMsg: ChatMessage = { role: "user", content: lt.userText, createdAt: lt.startedAt };
        this.attachSenderFields(uMsg, lt.sender);
        copy.messages.push(uMsg);
      }
      copy.messages.push({
        role: "assistant",
        content: lt.textBuf || "…",
        status: lt.status,
        startedAt: lt.startedAt,
        createdAt: lt.startedAt,
        tools: [...lt.tools],
        ...(lt.phases.length > 0 ? { phases: [...lt.phases] } : {}),
      });
    }
    for (const m of copy.messages) {
      if (m.senderId) {
        const u = usersById.get(m.senderId);
        if (u) {
          if (u.color) m.senderColor = u.color;
          if (u.avatar) m.senderAvatar = u.avatar;
          if (!m.senderName && u.name) m.senderName = u.name;
        }
      }
    }
    return copy;
  }

  createConversation(title: string, folder = ""): ConversationRecord {
    const now = Date.now();
    const cid = `conv-${randomUUID().slice(0, 8)}`;
    const cleanTitle = (title ?? "").trim().replace(/\s+/g, " ").slice(0, 80);
    const cleanFolder = (folder ?? "").trim().replace(/\s+/g, " ").slice(0, 40);
    const obj: ConversationRecord = {
      id: cid,
      conversationId: cid,
      title: cleanTitle || "Conversation",
      customTitle: Boolean(cleanTitle),
      folder: cleanFolder,
      isGroup: false,
      createdAt: now,
      updatedAt: now,
      messages: [],
    };
    const list = this.loadConvs();
    list.unshift(obj);
    this.saveConvs(list);
    return JSON.parse(JSON.stringify(obj));
  }

  renameConversation(id: string, newTitle: string): boolean {
    const clean = (newTitle ?? "").trim().replace(/\s+/g, " ").slice(0, 80);
    if (!clean) return false;
    const list = this.loadConvs();
    const found = list.find((c) => c.id === id || c.conversationId === id);
    if (!found) return false;
    found.title = clean;
    found.customTitle = true;
    this.saveConvs(list);
    return true;
  }

  setConversationFolder(id: string, folder: string): boolean {
    const clean = (folder ?? "").trim().replace(/\s+/g, " ").slice(0, 40);
    const list = this.loadConvs();
    const found = list.find((c) => c.id === id || c.conversationId === id);
    if (!found) return false;
    found.folder = clean;
    this.saveConvs(list);
    return true;
  }

  renameFolder(oldName: string, newName: string): number {
    const cleanNew = (newName ?? "").trim().replace(/\s+/g, " ").slice(0, 40);
    if (!oldName || !cleanNew) return 0;
    const list = this.loadConvs();
    let count = 0;
    for (const c of list) {
      if (c.folder === oldName) {
        c.folder = cleanNew;
        count++;
      }
    }
    if (count > 0) this.saveConvs(list);
    return count;
  }

  deleteFolder(folderName: string): number {
    if (!folderName) return 0;
    const list = this.loadConvs();
    let count = 0;
    for (const c of list) {
      if (c.folder === folderName) {
        c.folder = "";
        count++;
      }
    }
    if (count > 0) this.saveConvs(list);
    return count;
  }

  deleteConversation(id: string): boolean {
    const list = this.loadConvs();
    const filtered = list.filter((c) => c.id !== id && c.conversationId !== id);
    if (filtered.length !== list.length) {
      this.saveConvs(filtered);
      return true;
    }
    return false;
  }
}
