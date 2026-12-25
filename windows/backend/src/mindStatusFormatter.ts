import { JSONObject, has, optBoolean, optDouble, optInt, optLong, optString, formatHms } from './mindJson';

/**
 * Pure formatter for the Host settings "Autonomous Mind & Continuous Memory" monitor.
 */
const oneLine = (s: string): string => s.replace(/\s+/g, ' ').trim();
const clamp = (v: number, lo: number, hi: number) => Math.min(Math.max(v, lo), hi);

export function sourceLabel(source: string): string {
  switch (source) {
    case 'remote': return 'paired remote node';
    case 'local': return "this phone's Host node";
    case 'offline': return 'saved snapshot (Host node not running)';
    default: return 'unknown';
  }
}

export function ago(deltaMs: number): string {
  const secs = Math.max(Math.trunc(deltaMs / 1000), 0);
  if (secs < 45) return 'just now';
  if (secs < 3600) return `${Math.floor((secs + 30) / 60)}m ago`;
  if (secs < 86_400) return `${Math.floor(secs / 3600)}h ${Math.floor((secs % 3600) / 60)}m ago`;
  return `${Math.floor(secs / 86_400)}d ago`;
}

export function format(st: JSONObject, nowMs: number = Date.now()): string {
  if (!optBoolean(st, 'ok', false)) {
    const err = optString(st, 'error', '').trim() ? optString(st, 'error', '') : 'no status yet';
    return `Status unavailable: ${err}\nSource: ${sourceLabel(optString(st, 'source'))}`;
  }
  const storedPhase = optString(st, 'phase', 'IDLE').trim() ? optString(st, 'phase', 'IDLE') : 'IDLE';
  const sleeping = optBoolean(st, 'isSleeping', storedPhase === 'SLEEPING');
  const dp = optString(st, 'displayPhase', '');
  const phase = dp.trim() ? dp : sleeping ? 'SLEEPING' : storedPhase;
  const energyPct = has(st, 'energyPct') ? optInt(st, 'energyPct') : Math.trunc(optDouble(st, 'energy', 1.0) * 100);
  const sleepRem = optInt(st, 'sleepRemainingMin', 0);
  const nextWakeRem = optInt(st, 'nextWakeRemainingMin', 0);
  const mood = optString(st, 'mood', '').trim();
  const pulses = optInt(st, 'pulseCount', 0);
  const lastPulseMs = optLong(st, 'lastPulseMs', 0);
  const focus = oneLine(optString(st, 'currentFocus', '')) || 'Free & self-directed';
  const intentions = oneLine(optString(st, 'intentions', '')).slice(0, 110);
  const lastReply = oneLine(optString(st, 'lastReplyText', '')).slice(0, 120);
  const lastReplyMs = optLong(st, 'lastReplyMs', 0);
  const lastOut = oneLine(optString(st, 'lastOutreachText', '')).slice(0, 120);
  const lastOutMs = optLong(st, 'lastOutreachMs', 0);
  const enabled = optBoolean(st, 'enabled', true);
  const sa = optLong(st, 'statusAtMs', nowMs);
  const statusAt = sa > 0 ? sa : nowMs;

  let s = '';
  s += 'State: ' + phase;
  if (sleeping && sleepRem > 0) s += ` (${sleepRem}m left)`;
  else if (!sleeping && nextWakeRem > 0) s += ` (next moment ~${nextWakeRem}m)`;
  if (!enabled) s += ' · loop paused';
  s += ' · Energy: ' + clamp(energyPct, 0, 100) + '%';
  s += '\nMood: ' + (mood || '—');
  s += ' · Moments: ' + pulses;
  if (lastPulseMs > 0) s += ' · last ' + ago(nowMs - lastPulseMs);
  s += '\nFocus: ' + focus;
  if (intentions.trim()) s += '\nIntentions: ' + intentions;
  if (lastReply.trim() && lastReplyMs >= lastOutMs) {
    s += '\nLast message';
    if (lastReplyMs > 0) s += ' (' + ago(nowMs - lastReplyMs) + ')';
    s += ': ' + lastReply;
    if (lastOut.trim()) {
      s += '\nLast unprompted message';
      if (lastOutMs > 0) s += ' (' + ago(nowMs - lastOutMs) + ')';
      s += ': ' + lastOut;
    }
  } else if (lastOut.trim()) {
    s += '\nLast message (unprompted';
    if (lastOutMs > 0) s += ', ' + ago(nowMs - lastOutMs);
    s += '): ' + lastOut;
    if (lastReply.trim()) {
      s += '\nLast reply';
      if (lastReplyMs > 0) s += ' (' + ago(nowMs - lastReplyMs) + ')';
      s += ': ' + lastReply;
    }
  } else if (lastReply.trim()) {
    s += '\nLast message: ' + lastReply;
  }
  s += '\nSource: ' + sourceLabel(optString(st, 'source'));
  s += ' · updated ' + formatHms(statusAt);
  return s;
}

export const MindStatusFormatter = { format, sourceLabel, ago };
