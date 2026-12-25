// Helpers emulating org.json optX semantics for the mind/agent ports (JSONObject -> plain object).
export type JSONObject = Record<string, any>;
export type JSONArray = any[];

export function has(o: JSONObject | null | undefined, k: string): boolean {
  return !!o && Object.prototype.hasOwnProperty.call(o, k) && o[k] !== null && o[k] !== undefined;
}

export function optString(o: JSONObject | null | undefined, k: string, d = ''): string {
  if (!has(o, k)) return d;
  const v = o![k];
  if (typeof v === 'string') return v;
  if (typeof v === 'object') return JSON.stringify(v);
  return String(v);
}

export function optBoolean(o: JSONObject | null | undefined, k: string, d = false): boolean {
  if (!has(o, k)) return d;
  const v = o![k];
  if (typeof v === 'boolean') return v;
  if (typeof v === 'string') {
    const l = v.toLowerCase();
    if (l === 'true') return true;
    if (l === 'false') return false;
  }
  return d;
}

export function optDouble(o: JSONObject | null | undefined, k: string, d = NaN): number {
  if (!has(o, k)) return d;
  const n = Number(o![k]);
  return Number.isFinite(n) ? n : d;
}

export function optInt(o: JSONObject | null | undefined, k: string, d = 0): number {
  const n = optDouble(o, k, NaN);
  return Number.isNaN(n) ? d : Math.trunc(n);
}

export const optLong = optInt;

export function optJSONArray(o: JSONObject | null | undefined, k: string): JSONArray | null {
  return has(o, k) && Array.isArray(o![k]) ? o![k] : null;
}

export function optJSONObject(o: JSONObject | JSONArray | null | undefined, k: string | number): JSONObject | null {
  if (!o) return null;
  if (typeof k === 'number') {
    const v = Array.isArray(o) ? o[k] : undefined;
    return v && typeof v === 'object' && !Array.isArray(v) ? v : null;
  }
  return has(o as JSONObject, k) && typeof (o as JSONObject)[k] === 'object' && !Array.isArray((o as JSONObject)[k])
    ? (o as JSONObject)[k]
    : null;
}

export function pad2(n: number): string {
  return n < 10 ? '0' + n : String(n);
}

export function formatHms(ms: number): string {
  const d = new Date(ms);
  return `${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}`;
}
