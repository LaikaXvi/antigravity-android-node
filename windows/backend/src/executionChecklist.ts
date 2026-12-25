import { JSONArray, JSONObject, optBoolean, optJSONArray, optString } from './mindJson';

/**
 * Dynamic execution checklist shared by ABL and local GGUF agents.
 */
export type StepStatus = 'pending' | 'in_progress' | 'done' | 'skipped' | 'failed' | string;
export interface Step {
  title: string;
  status: StepStatus;
  executed: boolean;
  agentAuthored: boolean;
}
export type StepItem = [string, string | null];

const VALID_STATUSES = new Set(['pending', 'in_progress', 'done', 'skipped', 'failed']);
const TERMINAL_OR_ACTIVE = new Set(['in_progress', 'done', 'skipped', 'failed']);
const INLINE_CHECKLIST_REGEX =
  /\[(?:NEXT_STEPS|CHECKLIST|EXECUTION_CHECKLIST)\](.*?)\[\/(?:NEXT_STEPS|CHECKLIST|EXECUTION_CHECKLIST)\]/gis;

export class ExecutionChecklist {
  private steps: Step[] = [];
  private _agentOwned = false;
  private finalized = false;
  private maxSteps: number;
  private onEmit: (a: JSONArray) => void;

  constructor(maxStepsOrOnEmit: number | ((a: JSONArray) => void) = 12, onEmit: (a: JSONArray) => void = () => {}) {
    if (typeof maxStepsOrOnEmit === 'function') {
      this.maxSteps = 12;
      this.onEmit = maxStepsOrOnEmit;
    } else {
      this.maxSteps = maxStepsOrOnEmit;
      this.onEmit = onEmit;
    }
  }

  get agentOwned(): boolean { return this._agentOwned; }
  isEmpty(): boolean { return this.steps.length === 0; }
  size(): number { return this.steps.length; }

  snapshot(): JSONArray {
    return this.steps.map((s) => ({ title: s.title, status: s.status }));
  }

  private emit(): void { this.onEmit(this.snapshot()); }

  private isSummaryTitle(title: string): boolean {
    const low = title.trim().toLowerCase();
    return low.startsWith('summarize') || low.startsWith('final answer') || low.startsWith('report result');
  }

  private normalizeStatus(raw: string | null | undefined): string {
    const low = (raw ?? '').trim().toLowerCase();
    return VALID_STATUSES.has(low) ? low : 'pending';
  }

  private parseStepItems(rawArr: JSONArray | null): StepItem[] {
    if (!rawArr || rawArr.length === 0) return [];
    const out: StepItem[] = [];
    for (const item of rawArr) {
      if (item === null || item === undefined) continue;
      if (typeof item === 'object' && !Array.isArray(item)) {
        const title = optString(item, 'title', optString(item, 'label', optString(item, 'step', ''))).trim();
        const stRaw = optString(item, 'status', '').trim();
        const st = stRaw.length > 0 ? stRaw : null;
        if (title.trim()) out.push([title, st]);
      } else if (typeof item === 'string') {
        let t = item.trim();
        if (t.startsWith('- ')) t = t.slice(2);
        if (t.startsWith('* ')) t = t.slice(2);
        t = t.trim();
        if (t.trim()) out.push([t, null]);
      }
    }
    return out;
  }

  seedHeuristic(initial: Array<[string, string]>): void {
    if (initial.length === 0) return;
    this.steps = [];
    this._agentOwned = false;
    this.finalized = false;
    for (const [title, st] of initial.slice(0, this.maxSteps)) {
      const clean = title.trim();
      if (clean) this.steps.push({ title: clean, status: this.normalizeStatus(st), executed: false, agentAuthored: false });
    }
    if (this.steps.length > 0) this.emit();
  }

  replaceFromAgent(uiSteps: JSONArray): void {
    const parsed = this.parseStepItems(uiSteps);
    if (parsed.length === 0) return;
    this.steps = [];
    this._agentOwned = true;
    this.finalized = false;
    parsed.slice(0, this.maxSteps).forEach(([title, raw], idx) => {
      const st = raw !== null ? this.normalizeStatus(raw) : idx === 0 ? 'in_progress' : 'pending';
      this.steps.push({ title, status: st, executed: TERMINAL_OR_ACTIVE.has(st), agentAuthored: true });
    });
    this.emit();
  }

  applyToolUpdate(argsObj: JSONObject): string {
    const mode = optString(argsObj, 'mode', '').trim().toLowerCase();
    const completeCurrent = optBoolean(argsObj, 'complete_current', false);
    const replaceItems = this.parseStepItems(optJSONArray(argsObj, 'steps'));
    const addItems = this.parseStepItems(
      optJSONArray(argsObj, 'add_steps') ?? optJSONArray(argsObj, 'next_steps') ?? optJSONArray(argsObj, 'append_steps')
    );

    this.finalized = false;
    let addedCount = 0;

    if (replaceItems.length > 0 && mode !== 'append') {
      this.steps = [];
      this._agentOwned = true;
      replaceItems.slice(0, this.maxSteps).forEach(([title, raw], idx) => {
        const st = raw !== null ? this.normalizeStatus(raw) : idx === 0 ? 'in_progress' : 'pending';
        this.steps.push({ title, status: st, executed: TERMINAL_OR_ACTIVE.has(st), agentAuthored: true });
      });
    }

    const toAppend: StepItem[] =
      addItems.length > 0 ? addItems : mode === 'append' && replaceItems.length > 0 ? replaceItems : [];

    if (completeCurrent) this.completeActiveAndAdvance();
    if (toAppend.length > 0) addedCount = this.appendDynamicSteps(toAppend);
    if (this.steps.length > 0) this.emit();

    if (addedCount > 0)
      return `Added ${addedCount} next step(s) to execution checklist (${this.steps.length} total). Execute the active step now; checklist will complete automatically when you finish.`;
    if (replaceItems.length > 0)
      return `Execution checklist updated (${this.steps.length} steps). Execute the active step now; checklist will complete automatically when you finish.`;
    if (completeCurrent) return `Advanced execution checklist (${this.steps.length} steps).`;
    return `Execution checklist unchanged (${this.steps.length} steps).`;
  }

  appendDynamicSteps(newItems: StepItem[]): number {
    if (newItems.length === 0) return 0;
    this._agentOwned = true;
    this.finalized = false;

    const existingKeys = new Set(this.steps.map((s) => s.title.trim().toLowerCase()));
    const sumIdx = this.steps.findIndex((s) => this.isSummaryTitle(s.title));
    let insertAt = sumIdx >= 0 ? sumIdx : this.steps.length;
    const hadActive = this.steps.some((s) => s.status === 'in_progress' && !this.isSummaryTitle(s.title));

    let added = 0;
    for (const [rawTitle, rawStatus] of newItems) {
      if (this.steps.length >= this.maxSteps) break;
      const clean = rawTitle.trim();
      if (!clean) continue;
      const key = clean.toLowerCase();
      if (existingKeys.has(key)) continue;
      existingKeys.add(key);

      const st = rawStatus !== null ? this.normalizeStatus(rawStatus) : !hadActive && added === 0 ? 'in_progress' : 'pending';
      if (st === 'in_progress') {
        for (const s of this.steps) if (s.status === 'in_progress' && this.isSummaryTitle(s.title)) s.status = 'pending';
      }
      this.steps.splice(insertAt, 0, { title: clean, status: st, executed: TERMINAL_OR_ACTIVE.has(st), agentAuthored: true });
      insertAt++;
      added++;
    }
    return added;
  }

  private completeActiveAndAdvance(): void {
    const activeIdx = this.steps.findIndex((s) => s.status === 'in_progress' && !this.isSummaryTitle(s.title));
    if (activeIdx >= 0) {
      this.steps[activeIdx].status = 'done';
      this.steps[activeIdx].executed = true;
    }
    const nextPending = this.steps.findIndex((s) => s.status === 'pending' && !this.isSummaryTitle(s.title));
    if (nextPending >= 0) {
      this.steps[nextPending].status = 'in_progress';
      this.steps[nextPending].executed = true;
    }
  }

  onToolStart(title: string): void {
    if (this._agentOwned && this.steps.length > 0) {
      const hasActive = this.steps.some((s) => s.status === 'in_progress' && !this.isSummaryTitle(s.title));
      if (!hasActive) {
        const nextPending = this.steps.findIndex((s) => s.status === 'pending' && !this.isSummaryTitle(s.title));
        if (nextPending >= 0) {
          this.steps[nextPending].status = 'in_progress';
          this.steps[nextPending].executed = true;
          this.emit();
        }
      }
      return;
    }

    if (this.steps.length === 0) {
      this.steps.push({ title, status: 'in_progress', executed: true, agentAuthored: false });
      this.steps.push({ title: 'Summarize result', status: 'pending', executed: false, agentAuthored: false });
    } else {
      for (const s of this.steps) if (s.status === 'in_progress') s.status = 'done';
      const sumIdx = this.steps.findIndex((s) => this.isSummaryTitle(s.title));
      const stepObj: Step = { title, status: 'in_progress', executed: true, agentAuthored: false };
      if (sumIdx >= 0) this.steps.splice(sumIdx, 0, stepObj);
      else this.steps.push(stepObj);
    }
    this.emit();
  }

  onToolDone(ok: boolean): void {
    if (this._agentOwned) {
      if (!ok) {
        const cur = this.steps.find((s) => s.status === 'in_progress' && !this.isSummaryTitle(s.title));
        if (cur) {
          cur.status = 'failed';
          this.emit();
        }
      }
      return;
    }
    let cur: Step | undefined;
    for (let i = this.steps.length - 1; i >= 0; i--) {
      if (this.steps[i].status === 'in_progress') { cur = this.steps[i]; break; }
    }
    if (!cur) return;
    cur.status = ok ? 'done' : 'failed';
    this.emit();
  }

  onSummaryStart(): void {
    if (this.steps.length === 0) return;
    for (const s of this.steps) {
      if (s.status === 'in_progress' && !this.isSummaryTitle(s.title)) {
        s.status = 'done';
        s.executed = true;
      }
    }
    const sum = this.steps.find((s) => this.isSummaryTitle(s.title));
    if (sum && sum.status !== 'done') {
      sum.status = 'in_progress';
      sum.executed = true;
    }
    this.emit();
  }

  finalize(cancelled = false): void {
    if (this.finalized || this.steps.length === 0) return;
    this.finalized = true;
    if (!this._agentOwned) {
      this.steps = this.steps.filter((s) => this.isSummaryTitle(s.title) || s.executed);
      if (!this.steps.some((s) => !this.isSummaryTitle(s.title))) {
        this.steps = [];
        this.emit();
        return;
      }
    }
    for (const s of this.steps) {
      if (cancelled) {
        if (s.status === 'in_progress') s.status = 'skipped';
      } else if (s.status === 'in_progress' || s.status === 'pending') {
        s.status = 'done';
      }
    }
    this.emit();
  }

  static extractInlineBracketedSteps(text: string): [string, StepItem[]] {
    if (!text.trim()) return [text, []];
    const matches = [...text.matchAll(INLINE_CHECKLIST_REGEX)];
    if (matches.length === 0) return [text, []];
    const extracted: StepItem[] = [];
    for (const m of matches) {
      const body = m[1] ?? '';
      for (const rawLine of body.split(/\r\n|\n|\r/)) {
        let line = rawLine.trim();
        if (!line) continue;
        let st: string | null = null;
        const low5 = line.slice(0, 5).toLowerCase();
        if (low5 === '- [x]' || low5 === '* [x]') {
          st = 'done';
          line = line.substring(5).trim();
        } else if (line.startsWith('- [ ]') || line.startsWith('* [ ]')) {
          st = 'pending';
          line = line.substring(5).trim();
        } else if (line.startsWith('- [~]') || line.startsWith('- [>]')) {
          st = 'in_progress';
          line = line.substring(5).trim();
        } else {
          line = line.replace(/^(?:[-*•]|\d+[.)])\s+/, '').trim();
        }
        if (line.trim()) extracted.push([line.slice(0, 90), st]);
      }
    }
    const cleaned = text.replace(INLINE_CHECKLIST_REGEX, '').replace(/\n{3,}/g, '\n\n').trim();
    return [cleaned, extracted];
  }
}
