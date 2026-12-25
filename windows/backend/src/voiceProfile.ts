import { JSONObject, optDouble, optInt, optJSONArray, optString } from './mindJson';

/**
 * Pure-TS acoustic analysis used for "voice training".
 * Reference clips are decoded to mono 16-bit PCM elsewhere; this file only does math.
 */

export interface ClipTraitsData {
  name: string;
  durationSec: number;
  voicedSec: number;
  medianF0: number;
  f0SpreadSemitones: number;
  syllablesPerSec: number;
  loudnessDb: number;
}

function round2(v: number): number {
  return Number.isNaN(v) || !Number.isFinite(v) ? 0.0 : Math.round(v * 100.0) / 100.0;
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

export class ClipTraits implements ClipTraitsData {
  constructor(
    public readonly name: string,
    public readonly durationSec: number,
    public readonly voicedSec: number,
    public readonly medianF0: number,
    public readonly f0SpreadSemitones: number,
    public readonly syllablesPerSec: number,
    public readonly loudnessDb: number,
  ) {}

  toJson(): JSONObject {
    return {
      name: this.name,
      duration_sec: round2(this.durationSec),
      voiced_sec: round2(this.voicedSec),
      median_f0_hz: round2(this.medianF0),
      f0_spread_semitones: round2(this.f0SpreadSemitones),
      syllables_per_sec: round2(this.syllablesPerSec),
      loudness_db: round2(this.loudnessDb),
    };
  }

  static fromJson(j: JSONObject): ClipTraits {
    return new ClipTraits(
      optString(j, 'name'),
      optDouble(j, 'duration_sec', 0.0),
      optDouble(j, 'voiced_sec', 0.0),
      optDouble(j, 'median_f0_hz', 0.0),
      optDouble(j, 'f0_spread_semitones', 0.0),
      optDouble(j, 'syllables_per_sec', 0.0),
      optDouble(j, 'loudness_db', -60.0),
    );
  }
}

export class VoiceProfile {
  static readonly DEFAULT_REFERENCE_HZ = 165.0;
  static readonly DEFAULT_SYLLABLE_RATE = 4.4;

  constructor(
    public readonly name: string = 'default',
    public readonly clips: ClipTraits[] = [],
    public readonly medianF0: number = 0.0,
    public readonly f0SpreadSemitones: number = 0.0,
    public readonly syllablesPerSec: number = 0.0,
    public readonly ttsPitch: number = 1.0,
    public readonly ttsRate: number = 1.0,
    public readonly voiceName: string = '',
    public readonly referenceHz: number = VoiceProfile.DEFAULT_REFERENCE_HZ,
    public readonly updatedAt: number = 0,
  ) {}

  get trained(): boolean {
    return this.clips.some((c) => c.voicedSec > 0.3);
  }

  toJson(): JSONObject {
    return {
      name: this.name,
      median_f0_hz: round2(this.medianF0),
      f0_spread_semitones: round2(this.f0SpreadSemitones),
      syllables_per_sec: round2(this.syllablesPerSec),
      tts_pitch: round2(this.ttsPitch),
      tts_rate: round2(this.ttsRate),
      voice_name: this.voiceName,
      reference_hz: this.referenceHz,
      updated_at: this.updatedAt,
      clips: this.clips.map((c) => c.toJson()),
    };
  }

  describe(): string {
    if (!this.trained) {
      return `Voice profile '${this.name}': untrained (pitch ${this.ttsPitch.toFixed(2)}, rate ${this.ttsRate.toFixed(2)}).`;
    }
    const register =
      this.medianF0 < 120
        ? 'low'
        : this.medianF0 < 175
          ? 'mid-low'
          : this.medianF0 < 230
            ? 'mid-high'
            : 'high';
    const liveliness =
      this.f0SpreadSemitones < 2.0
        ? 'flat / monotone'
        : this.f0SpreadSemitones < 4.5
          ? 'moderately expressive'
          : 'very animated';
    const voiceSuffix = this.voiceName.trim() ? `, voice ${this.voiceName}.` : '.';
    return (
      `Voice profile '${this.name}' from ${this.clips.length} clip(s): median pitch ${this.medianF0.toFixed(0)} Hz (${register} register), ` +
      `intonation ${liveliness} (${this.f0SpreadSemitones.toFixed(1)} st spread), ~${this.syllablesPerSec.toFixed(1)} syllables/s. ` +
      `On-device mapping: pitch ${this.ttsPitch.toFixed(2)}, rate ${this.ttsRate.toFixed(2)}${voiceSuffix}`
    );
  }

  static fromJson(j: JSONObject): VoiceProfile {
    const clips: ClipTraits[] = [];
    const arr = optJSONArray(j, 'clips') ?? [];
    for (const item of arr) {
      if (item && typeof item === 'object') clips.push(ClipTraits.fromJson(item));
    }
    return new VoiceProfile(
      optString(j, 'name', 'default'),
      clips,
      optDouble(j, 'median_f0_hz', 0.0),
      optDouble(j, 'f0_spread_semitones', 0.0),
      optDouble(j, 'syllables_per_sec', 0.0),
      optDouble(j, 'tts_pitch', 1.0),
      optDouble(j, 'tts_rate', 1.0),
      optString(j, 'voice_name', ''),
      optDouble(j, 'reference_hz', VoiceProfile.DEFAULT_REFERENCE_HZ),
      optInt(j, 'updated_at', 0),
    );
  }

  static aggregate(
    name: string,
    clips: ClipTraits[],
    referenceHz: number = VoiceProfile.DEFAULT_REFERENCE_HZ,
    voiceName = '',
    now: number = Date.now(),
  ): VoiceProfile {
    const useful = clips.filter((c) => c.voicedSec > 0.3 && c.medianF0 > 0.0);
    if (useful.length === 0) {
      return new VoiceProfile(name, clips, 0.0, 0.0, 0.0, 1.0, 1.0, voiceName, referenceHz, now);
    }
    const totalW = useful.reduce((acc, c) => acc + c.voicedSec, 0);
    const logF0 = useful.reduce((acc, c) => acc + Math.log(c.medianF0) * c.voicedSec, 0) / totalW;
    const f0 = Math.exp(logF0);
    const spread = useful.reduce((acc, c) => acc + c.f0SpreadSemitones * c.voicedSec, 0) / totalW;
    const rateClips = useful.filter((c) => c.syllablesPerSec > 0.0);
    const syl =
      rateClips.length === 0
        ? 0.0
        : rateClips.reduce((acc, c) => acc + c.syllablesPerSec * c.voicedSec, 0) /
          rateClips.reduce((acc, c) => acc + c.voicedSec, 0);
    return new VoiceProfile(
      name,
      clips,
      f0,
      spread,
      syl,
      VoiceProfile.mapPitch(f0, referenceHz),
      VoiceProfile.mapRate(syl),
      voiceName,
      referenceHz,
      now,
    );
  }

  static mapPitch(f0: number, referenceHz: number = VoiceProfile.DEFAULT_REFERENCE_HZ): number {
    if (f0 <= 0.0 || referenceHz <= 0.0) return 1.0;
    return clamp(f0 / referenceHz, 0.5, 2.0);
  }

  static mapRate(syllablesPerSec: number): number {
    if (syllablesPerSec <= 0.0) return 1.0;
    return clamp(syllablesPerSec / VoiceProfile.DEFAULT_SYLLABLE_RATE, 0.5, 2.2);
  }
}

export const VoiceAcoustics = {
  MIN_F0: 60.0,
  MAX_F0: 500.0,

  rms(pcm: Int16Array, start: number, len: number): number {
    const end = Math.min(start + len, pcm.length);
    if (end <= start) return 0.0;
    let acc = 0.0;
    for (let i = start; i < end; i++) {
      const v = pcm[i] / 32768.0;
      acc += v * v;
    }
    return Math.sqrt(acc / (end - start));
  },

  frameF0(pcm: Int16Array, start: number, len: number, sampleRate: number, clarity = 0.5): number {
    const end = Math.min(start + len, pcm.length);
    const n = end - start;
    const minLag = Math.max(2, Math.trunc(sampleRate / VoiceAcoustics.MAX_F0));
    const maxLag = Math.trunc(sampleRate / VoiceAcoustics.MIN_F0);
    if (n < maxLag * 2) return 0.0;
    let mean = 0.0;
    for (let i = start; i < end; i++) mean += pcm[i];
    mean /= n;
    const x = new Float64Array(n);
    for (let i = 0; i < n; i++) x[i] = pcm[start + i] - mean;
    const corr = new Float64Array(maxLag + 2);
    for (let lag = minLag; lag <= maxLag + 1; lag++) {
      let num = 0.0;
      let e1 = 0.0;
      let e2 = 0.0;
      const m = n - lag;
      for (let i = 0; i < m; i++) {
        const a = x[i];
        const b = x[i + lag];
        num += a * b;
        e1 += a * a;
        e2 += b * b;
      }
      const den = Math.sqrt(e1 * e2);
      corr[lag] = den > 1e-9 ? num / den : 0.0;
    }
    let globalMax = -Infinity;
    for (let lag = minLag; lag <= maxLag; lag++) {
      if (corr[lag] > globalMax) globalMax = corr[lag];
    }
    if (globalMax < clarity) return 0.0;
    let best = -1;
    for (let lag = minLag + 1; lag <= maxLag; lag++) {
      if (corr[lag] >= 0.9 * globalMax && corr[lag] >= corr[lag - 1] && corr[lag] >= corr[lag + 1]) {
        best = lag;
        break;
      }
    }
    if (best < 0) return 0.0;
    const y0 = corr[best - 1];
    const y1 = corr[best];
    const y2 = corr[best + 1];
    const denom = y0 - 2 * y1 + y2;
    const shift = Math.abs(denom) > 1e-12 ? clamp((0.5 * (y0 - y2)) / denom, -0.5, 0.5) : 0.0;
    return sampleRate / (best + shift);
  },

  syllableRate(envelope: Float64Array | number[], hopSec: number, voicedSec: number): number {
    if (envelope.length < 5 || voicedSec <= 0.2) return 0.0;
    const sm = new Float64Array(envelope.length);
    for (let i = 0; i < envelope.length; i++) {
      const a = envelope[Math.max(0, i - 1)];
      const b = envelope[i];
      const c = envelope[Math.min(envelope.length - 1, i + 1)];
      sm[i] = (a + 2 * b + c) / 4.0;
    }
    let peak = 0.0;
    for (let i = 0; i < sm.length; i++) {
      if (sm[i] > peak) peak = sm[i];
    }
    if (peak <= 0.0) return 0.0;
    const floor = peak * 0.18;
    const minGap = Math.max(1, Math.trunc(0.11 / hopSec));
    let count = 0;
    let lastIdx = -minGap;
    let valley = Number.MAX_VALUE;
    for (let i = 1; i < sm.length - 1; i++) {
      valley = Math.min(valley, sm[i]);
      const isPeak = sm[i] > floor && sm[i] >= sm[i - 1] && sm[i] > sm[i + 1];
      if (isPeak && i - lastIdx >= minGap && (count === 0 || sm[i] - valley > peak * 0.08)) {
        count++;
        lastIdx = i;
        valley = Number.MAX_VALUE;
      }
    }
    return count / voicedSec;
  },

  analyzeClip(name: string, pcm: Int16Array, sampleRate: number): ClipTraits {
    const duration = sampleRate > 0 ? pcm.length / sampleRate : 0.0;
    if (pcm.length === 0 || sampleRate < 4000) {
      return new ClipTraits(name, duration, 0.0, 0.0, 0.0, 0.0, -90.0);
    }
    const frame = Math.trunc(sampleRate * 0.04);
    const hop = Math.max(1, Math.trunc(sampleRate * 0.01));
    const frames = Math.max(0, Math.trunc((pcm.length - frame) / hop));
    const env = new Float64Array(frames);
    let loudest = 0.0;
    for (let f = 0; f < frames; f++) {
      const r = VoiceAcoustics.rms(pcm, f * hop, frame);
      env[f] = r;
      if (r > loudest) loudest = r;
    }
    const gate = Math.max(loudest * 0.12, 0.004);
    const f0s: number[] = [];
    let voicedFrames = 0;
    let activeFrames = 0;
    for (let f = 0; f < frames; f++) {
      if (env[f] < gate) continue;
      activeFrames++;
      if (f % 2 !== 0) continue;
      const hz = VoiceAcoustics.frameF0(pcm, f * hop, frame, sampleRate);
      if (hz >= VoiceAcoustics.MIN_F0 && hz <= VoiceAcoustics.MAX_F0) {
        f0s.push(hz);
        voicedFrames += 2;
      }
    }
    const voicedSec = (Math.min(voicedFrames, activeFrames) * hop) / sampleRate;
    const activeSec = (activeFrames * hop) / sampleRate;
    const med = VoiceAcoustics.median(f0s);
    let spread = 0.0;
    if (f0s.length >= 3 && med > 0) {
      const st = f0s.map((v) => (12.0 * Math.log(v / med)) / Math.LN2);
      const mu = st.reduce((a, b) => a + b, 0) / st.length;
      spread = Math.sqrt(st.reduce((a, b) => a + (b - mu) * (b - mu), 0) / st.length);
    }
    const gatedEnv = new Float64Array(frames);
    for (let i = 0; i < frames; i++) gatedEnv[i] = env[i] >= gate ? env[i] : 0.0;
    const syl = VoiceAcoustics.syllableRate(gatedEnv, hop / sampleRate, activeSec);
    const loud = loudest > 0 ? 20.0 * Math.log10(loudest) : -90.0;
    return new ClipTraits(name, duration, voicedSec, med, spread, syl, loud);
  },

  median(values: number[]): number {
    if (values.length === 0) return 0.0;
    const s = [...values].sort((a, b) => a - b);
    const mid = Math.floor(s.length / 2);
    return s.length % 2 === 1 ? s[mid] : (s[mid - 1] + s[mid]) / 2.0;
  },

  downmix(interleaved: Int16Array, channels: number): Int16Array {
    if (channels <= 1) return interleaved;
    const frames = Math.floor(interleaved.length / channels);
    const out = new Int16Array(frames);
    for (let f = 0; f < frames; f++) {
      let acc = 0;
      for (let c = 0; c < channels; c++) acc += interleaved[f * channels + c];
      out[f] = Math.trunc(acc / channels);
    }
    return out;
  },

  wavBytes(pcm: Int16Array, sampleRate: number): Buffer {
    const dataLen = pcm.length * 2;
    const buf = Buffer.alloc(44 + dataLen);
    buf.write('RIFF', 0, 'ascii');
    buf.writeUInt32LE(36 + dataLen, 4);
    buf.write('WAVE', 8, 'ascii');
    buf.write('fmt ', 12, 'ascii');
    buf.writeUInt32LE(16, 16);
    buf.writeUInt16LE(1, 20);
    buf.writeUInt16LE(1, 22);
    buf.writeUInt32LE(sampleRate, 24);
    buf.writeUInt32LE(sampleRate * 2, 28);
    buf.writeUInt16LE(2, 32);
    buf.writeUInt16LE(16, 34);
    buf.write('data', 36, 'ascii');
    buf.writeUInt32LE(dataLen, 40);
    for (let i = 0; i < pcm.length; i++) {
      buf.writeInt16LE(pcm[i], 44 + i * 2);
    }
    return buf;
  },

  speakableText(raw: string): string {
    let t = raw;
    t = t.replace(/```[\s\S]*?```/g, ' ');
    t = t.replace(/!\[[^\]]*\]\([^)]*\)/g, ' ');
    t = t.replace(/\[([^\]]+)\]\((?:https?|file)[^)]*\)/g, '$1');
    t = t.replace(/\[\[([^\]]*)\]\]/g, '$1');
    t = t.replace(/https?:\/\/\S+/g, ' link ');
    t = t.replace(/`([^`]*)`/g, '$1');
    t = t.replace(/^\s{0,3}#{1,6}\s*/gm, '');
    t = t.replace(/^\s*[-*+]\s+/gm, '');
    t = t.replace(/[*_~]{1,3}/g, '');
    t = t.replace(/<[^>]{1,40}>/g, ' ');
    t = t.replace(/\s+/g, ' ');
    return t.trim();
  },

  chunkForSpeech(text: string, maxLen = 3500): string[] {
    if (text.length <= maxLen) return text.trim() ? [text] : [];
    const parts = text.split(/(?<=[.!?])\s+/);
    const out: string[] = [];
    let cur = '';
    for (const p of parts) {
      if (cur.length + p.length + 1 > maxLen && cur.length > 0) {
        out.push(cur);
        cur = '';
      }
      if (p.length > maxLen) {
        for (let i = 0; i < p.length; i += maxLen) {
          out.push(p.slice(i, i + maxLen));
        }
        continue;
      }
      if (cur.length > 0) cur += ' ';
      cur += p;
    }
    if (cur.length > 0) out.push(cur);
    return out;
  },
};
