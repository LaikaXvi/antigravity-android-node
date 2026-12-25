import * as fs from 'fs';
import * as path from 'path';
import { execFileSync } from 'child_process';
import { JSONObject, optDouble, optInt, optJSONObject, optString } from './mindJson';
import { VoiceAcoustics } from './voiceProfile';

/**
 * Piper VITS `.onnx.json` configuration model and codec (pure TS, no mandatory native deps).
 * Runtime ONNX inference uses optional dynamic `import('onnxruntime-node')` so Linux tests and
 * environments without native ONNX bindings continue to work cleanly.
 */

export const DEFAULT_PIPER_PHONEME_ID_MAP: Record<string, number[]> = {
  _: [0], '^': [1], '$': [2], ' ': [3],
  '!': [4], "'": [5], '(': [6], ')': [7],
  ',': [8], '-': [9], '.': [10], ':': [11],
  ';': [12], '?': [13],
  a: [14], b: [15], c: [16], d: [17],
  e: [18], f: [19], h: [20], i: [21],
  j: [22], k: [23], l: [24], m: [25],
  n: [26], o: [27], p: [28], q: [29],
  r: [30], s: [31], t: [32], u: [33],
  v: [34], w: [35], x: [36], y: [37],
  z: [38],
  'æ': [39], 'ç': [40], 'ð': [41], 'ø': [42],
  'ħ': [43], 'ŋ': [44], 'œ': [45],
  'ɐ': [50], 'ɑ': [51], 'ɒ': [52], 'ɓ': [53],
  'ɔ': [54], 'ɕ': [55], 'ɖ': [56], 'ɗ': [57],
  'ɘ': [58], 'ə': [59], 'ɚ': [60], 'ɛ': [61],
  'ɜ': [62], 'ɝ': [63], 'ɞ': [64], 'ɟ': [65],
  'ɠ': [66], 'ɡ': [67], 'ɢ': [68], 'ɣ': [69],
  'ɤ': [70], 'ɥ': [71], 'ɦ': [72], 'ɧ': [73],
  'ɨ': [74], 'ɪ': [75], 'ɫ': [76], 'ɬ': [77],
  'ɭ': [78], 'ɮ': [79], 'ɯ': [80], 'ɰ': [81],
  'ɱ': [82], 'ɲ': [83], 'ɳ': [84], 'ɴ': [85],
  'ɵ': [86], 'ɶ': [87], 'ɸ': [88], 'ɹ': [89],
  'ɺ': [90], 'ɻ': [91], 'ɽ': [92], 'ɾ': [93],
  'ʀ': [94], 'ʁ': [95], 'ʂ': [96], 'ʃ': [97],
  'ʄ': [98], 'ʈ': [99], 'ʉ': [100], 'ʊ': [101],
  'ʋ': [102], 'ʌ': [103], 'ʍ': [104], 'ʎ': [105],
  'ʏ': [106], 'ʐ': [107], 'ʑ': [108], 'ʒ': [109],
  'ʔ': [110], 'ʕ': [111], 'ˈ': [120], 'ˌ': [121],
  'ː': [122], 'ˑ': [123], '\u0329': [128], '\u032a': [129],
  '\u0303': [130], 'ʲ': [131], g: [67],
};

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

export class PiperVoiceConfig {
  static readonly DEFAULT_PIPER_PHONEME_ID_MAP = DEFAULT_PIPER_PHONEME_ID_MAP;

  constructor(
    public readonly sampleRate: number = 22050,
    public readonly espeakVoice: string = 'en-us',
    public readonly phonemeType: string = 'espeak',
    public readonly noiseScale: number = 0.667,
    public readonly lengthScale: number = 1.0,
    public readonly noiseW: number = 0.8,
    public readonly numSpeakers: number = 1,
    public readonly speakerIdMap: Record<string, number> = {},
    public readonly phonemeIdMap: Record<string, number[]> = DEFAULT_PIPER_PHONEME_ID_MAP,
  ) {}

  static fromJson(raw: string): PiperVoiceConfig {
    const j = JSON.parse(raw) as JSONObject;
    const audio = optJSONObject(j, 'audio');
    const espeak = optJSONObject(j, 'espeak');
    const inf = optJSONObject(j, 'inference');
    const mapObj = optJSONObject(j, 'phoneme_id_map');
    const idMap: Record<string, number[]> = {};
    if (mapObj) {
      for (const k of Object.keys(mapObj)) {
        const arr = mapObj[k];
        if (Array.isArray(arr) && arr.length > 0) {
          idMap[k] = arr.map((x) => Math.trunc(Number(x)));
        }
      }
    }
    const spkObj = optJSONObject(j, 'speaker_id_map');
    const spkMap: Record<string, number> = {};
    if (spkObj) {
      for (const k of Object.keys(spkObj)) {
        spkMap[k] = optInt(spkObj, k, 0);
      }
    }
    return new PiperVoiceConfig(
      audio ? clamp(optInt(audio, 'sample_rate', 22050), 8000, 48000) : 22050,
      espeak ? optString(espeak, 'voice', 'en-us').trim() || 'en-us' : 'en-us',
      optString(j, 'phoneme_type', 'espeak').trim() || 'espeak',
      inf ? optDouble(inf, 'noise_scale', 0.667) : 0.667,
      inf ? optDouble(inf, 'length_scale', 1.0) : 1.0,
      inf ? optDouble(inf, 'noise_w', 0.8) : 0.8,
      Math.max(1, optInt(j, 'num_speakers', 1)),
      spkMap,
      Object.keys(idMap).length > 0 ? idMap : DEFAULT_PIPER_PHONEME_ID_MAP,
    );
  }

  static findConfigFile(onnxFile: string): string | null {
    const dir = path.dirname(onnxFile);
    const base = path.basename(onnxFile);
    const direct = path.join(dir, `${base}.json`);
    if (fs.existsSync(direct) && fs.statSync(direct).isFile()) return direct;
    const stem = path.basename(onnxFile, path.extname(onnxFile));
    const alt = path.join(dir, `${stem}.json`);
    if (fs.existsSync(alt) && fs.statSync(alt).isFile()) return alt;
    const cfg = path.join(dir, 'config.json');
    if (fs.existsSync(cfg) && fs.statSync(cfg).isFile()) return cfg;
    return null;
  }

  static loadForModel(onnxFile: string): [PiperVoiceConfig, boolean] {
    const cfgFile = PiperVoiceConfig.findConfigFile(onnxFile);
    if (cfgFile) {
      try {
        return [PiperVoiceConfig.fromJson(fs.readFileSync(cfgFile, 'utf8')), true];
      } catch {
        return [new PiperVoiceConfig(), false];
      }
    }
    return [new PiperVoiceConfig(), false];
  }
}

const KNOWN_ACRONYMS = new Set([
  'AI', 'API', 'USB', 'CPU', 'GPU', 'NPU', 'URL', 'URI', 'TTS', 'STT',
  'HTTP', 'HTTPS', 'JSON', 'HTML', 'CSS', 'SQL', 'RAM', 'ROM', 'PDF',
  'WAV', 'MP3', 'MP4', 'ONNX', 'OK', 'ID', 'TV', 'PC', 'UK', 'US', 'USA',
  'FAQ', 'DIY', 'VIP', 'CEO', 'DM', 'PM', 'AM', 'OS', 'UI', 'UX', 'APK', 'CLI',
]);

const COMMON_IPA: Record<string, string> = {
  the: 'ðə', a: 'ə', an: 'æn', and: 'ænd', to: 'tuː',
  of: 'ʌv', in: 'ɪn', is: 'ɪz', it: 'ɪt', you: 'juː',
  your: 'jʊɹ', are: 'ɑːɹ', was: 'wʌz', be: 'biː', have: 'hæv',
  this: 'ðɪs', that: 'ðæt', with: 'wɪð', for: 'fɔːɹ', not: 'nɑːt',
  on: 'ɑːn', but: 'bʌt', what: 'wʌt', all: 'ɔːl', we: 'wiː',
  can: 'kæn', now: 'naʊ', big: 'bɪɡ', shot: 'ʃɑːt',
  hello: 'həloʊ', hey: 'heɪ', deal: 'diːl', kromer: 'kɹoʊmɚ',
  spamton: 'spæmtən', voice: 'vɔɪs', testing: 'tɛstɪŋ',
  chance: 'tʃæns', hyperlink: 'haɪpɚlɪŋk', blocked: 'blɑːkt',
};

function wordToApproxIpa(w: string): string {
  if (!w) return '';
  if (COMMON_IPA[w]) return COMMON_IPA[w];
  let out = '';
  let i = 0;
  while (i < w.length) {
    const rest = w.slice(i);
    if (rest.startsWith('tion')) { out += 'ʃən'; i += 4; }
    else if (rest.startsWith('ch')) { out += 'tʃ'; i += 2; }
    else if (rest.startsWith('sh')) { out += 'ʃ'; i += 2; }
    else if (rest.startsWith('th')) { out += 'θ'; i += 2; }
    else if (rest.startsWith('ph')) { out += 'f'; i += 2; }
    else if (rest.startsWith('ng')) { out += 'ŋ'; i += 2; }
    else if (rest.startsWith('ee') || rest.startsWith('ea')) { out += 'iː'; i += 2; }
    else if (rest.startsWith('oo')) { out += 'uː'; i += 2; }
    else if (rest.startsWith('ou') || rest.startsWith('ow')) { out += 'aʊ'; i += 2; }
    else if (rest.startsWith('ai') || rest.startsWith('ay')) { out += 'eɪ'; i += 2; }
    else if (rest.startsWith('oi') || rest.startsWith('oy')) { out += 'ɔɪ'; i += 2; }
    else if (rest.startsWith('er') || rest.startsWith('ir') || rest.startsWith('ur')) { out += 'ɚ'; i += 2; }
    else if (rest.startsWith('ck')) { out += 'k'; i += 2; }
    else if (rest.startsWith('qu')) { out += 'kw'; i += 2; }
    else {
      const c = w[i];
      if (c === 'a') out += 'æ';
      else if (c === 'c') out += i + 1 < w.length && 'eiy'.includes(w[i + 1]) ? 's' : 'k';
      else if (c === 'e') { if (i < w.length - 1 || w.length <= 2) out += 'ɛ'; }
      else if (c === 'g') out += 'ɡ';
      else if (c === 'i') out += 'ɪ';
      else if (c === 'j') out += 'dʒ';
      else if (c === 'o') out += 'ɑ';
      else if (c === 'q') out += 'k';
      else if (c === 'r') out += 'ɹ';
      else if (c === 'u') out += 'ʌ';
      else if (c === 'x') out += 'ks';
      else if (c === 'y') out += i === 0 ? 'j' : 'i';
      else if (c >= 'a' && c <= 'z') out += c;
      i++;
    }
  }
  return out;
}

function applyRadioFxInPlace(buf: Float32Array, sr: number): void {
  const hpRc = 1.0 / (2.0 * Math.PI * 320.0);
  const dt = 1.0 / sr;
  const hpAlpha = hpRc / (hpRc + dt);
  const lpRc = 1.0 / (2.0 * Math.PI * 3600.0);
  const lpAlpha = dt / (lpRc + dt);
  const f0 = 1800.0;
  const w0 = (2.0 * Math.PI * f0) / sr;
  const alpha = Math.sin(w0) / (2.0 * 1.2);
  const aGain = 1.35;
  const b0 = (1.0 + alpha * aGain) / (1.0 + alpha / aGain);
  const b1 = (-2.0 * Math.cos(w0)) / (1.0 + alpha / aGain);
  const b2 = (1.0 - alpha * aGain) / (1.0 + alpha / aGain);
  const a1 = (-2.0 * Math.cos(w0)) / (1.0 + alpha / aGain);
  const a2 = (1.0 - alpha / aGain) / (1.0 + alpha / aGain);

  let hpPrevOut = 0;
  let hpPrevIn = 0;
  let lpPrev = 0;
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  const norm = Math.tanh(1.45);
  for (let i = 0; i < buf.length; i++) {
    const x = buf[i];
    const hp = hpAlpha * (hpPrevOut + x - hpPrevIn);
    hpPrevIn = x;
    hpPrevOut = hp;
    const lp = lpPrev + lpAlpha * (hp - lpPrev);
    lpPrev = lp;
    const y = b0 * lp + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    x2 = x1; x1 = lp; y2 = y1; y1 = y;
    buf[i] = Math.tanh(y * 1.45) / norm;
  }
}

export const PiperCodec = {
  normalizeForPhonemizer(raw: string): string {
    let s = VoiceAcoustics.speakableText(raw);
    if (!s.trim()) return '';
    s = s.replace(/\[([^\]]+)\]/g, (_m, inner: string) => {
      const t = inner.trim();
      return t ? `, ${t}, ` : '';
    });
    s = s.replace(/\b[A-Z]{2,}\b/g, (word: string) =>
      KNOWN_ACRONYMS.has(word) ? word : word.toLowerCase(),
    );
    return s.replace(/\s+/g, ' ').trim();
  },

  splitSentences(text: string): string[] {
    const clean = text.trim();
    if (!clean) return [];
    const rawParts = clean
      .split(/(?<=[.!?])\s+|\n+/)
      .map((p) => p.trim())
      .filter(Boolean);
    const out: string[] = [];
    for (const p of rawParts) {
      if (p.length <= 240) out.push(p);
      else out.push(...VoiceAcoustics.chunkForSpeech(p, 220));
    }
    return out;
  },

  encodePhonemesToIds(ipaOrText: string, config: PiperVoiceConfig): number[] {
    const map = config.phonemeIdMap;
    const bos = map['^'] ?? [1];
    const eos = map['$'] ?? [2];
    const pad = map['_'] ?? [0];

    const stripped = ipaOrText
      .replace(/\u200d/g, '')
      .replace(/\u0361/g, '')
      .replace(/[\r\n]/g, ' ')
      .replace(/\s+/g, ' ')
      .trim();
    const normalized = stripped.normalize('NFD');

    const ids: number[] = [...bos, ...pad];
    for (const ch of normalized) {
      const mapped =
        map[ch] ?? (ch === 'g' ? map['ɡ'] : undefined) ?? (ch === 'r' ? map['ɹ'] : undefined);
      if (mapped) {
        ids.push(...mapped, ...pad);
      }
    }
    ids.push(...eos);
    return ids;
  },

  fallbackEnglishToIpa(text: string): string {
    const words = text.toLowerCase().split(/\s+/);
    const parts: string[] = [];
    for (const raw of words) {
      let w = raw;
      let tail = '';
      while (w.length > 0 && '.,!?;:'.includes(w[w.length - 1])) {
        tail = w[w.length - 1] + tail;
        w = w.slice(0, -1);
      }
      let head = '';
      while (w.length > 0 && `"'(`.includes(w[0])) {
        head += w[0];
        w = w.slice(1);
      }
      parts.push(head + wordToApproxIpa(w) + tail);
    }
    return parts.join(' ').trim();
  },

  floatToPcm16(samples: Float32Array, sampleRate: number, radioFx = false): Int16Array {
    if (samples.length === 0) return new Int16Array(0);
    const work = new Float32Array(samples);
    if (radioFx && sampleRate >= 8000) {
      applyRadioFxInPlace(work, sampleRate);
    }
    let peak = 0;
    for (let i = 0; i < work.length; i++) {
      const a = Math.abs(work[i]);
      if (a > peak) peak = a;
    }
    const gain = peak > 0.96 ? 0.94 / peak : 1.0;
    const out = new Int16Array(work.length);
    for (let i = 0; i < work.length; i++) {
      const scaled = clamp(work[i] * gain, -1.0, 1.0);
      out[i] = clamp(Math.trunc(scaled * 32767.0), -32768, 32767);
    }
    return out;
  },
};

export interface DiscoveredOnnxModel {
  onnxFile: string;
  configFile: string | null;
  config: PiperVoiceConfig;
  sizeBytes: number;
  displayName: string;
}

export interface OnnxRuntimeSessionLike {
  inputNames: readonly string[];
  run(feeds: Record<string, unknown>): Promise<Record<string, { data: Float32Array }>>;
  release?(): Promise<void> | void;
}

export interface OnnxRuntimeAdapter {
  InferenceSession: {
    create(modelPath: string, opts?: Record<string, unknown>): Promise<OnnxRuntimeSessionLike>;
  };
  Tensor: new (type: string, data: BigInt64Array | Float32Array, dims: number[]) => unknown;
}

export interface OnnxVoiceEngineOptions {
  workspaceDir: string;
  espeakBin?: string;
  espeakDataDir?: string;
  extraRoots?: string[];
  ortLoader?: () => Promise<OnnxRuntimeAdapter | null>;
}

async function defaultOrtLoader(): Promise<OnnxRuntimeAdapter | null> {
  try {
    // Dynamic import keeps Linux/CI tests working without native onnxruntime-node installed.
    const mod = await (Function('return import("onnxruntime-node")')() as Promise<unknown>);
    const candidate = (mod as { default?: OnnxRuntimeAdapter }).default ?? (mod as OnnxRuntimeAdapter);
    if (candidate && candidate.InferenceSession && candidate.Tensor) return candidate;
    return null;
  } catch {
    return null;
  }
}

export class OnnxVoiceEngine {
  private session: OnnxRuntimeSessionLike | null = null;
  private ort: OnnxRuntimeAdapter | null = null;
  private loadedPath = '';
  private loadedMtime = 0;
  private loadedConfig: PiperVoiceConfig = new PiperVoiceConfig();
  private readonly ortLoader: () => Promise<OnnxRuntimeAdapter | null>;

  constructor(private readonly opts: OnnxVoiceEngineOptions) {
    this.ortLoader = opts.ortLoader ?? defaultOrtLoader;
  }

  hasEspeakBinary(): boolean {
    const bin = this.opts.espeakBin;
    if (!bin) return false;
    try {
      fs.accessSync(bin, fs.constants.X_OK);
      return true;
    } catch {
      return false;
    }
  }

  voiceModelsDir(): string {
    const dir = path.join(this.opts.workspaceDir, 'models', 'voice');
    fs.mkdirSync(dir, { recursive: true });
    return dir;
  }

  discoverModels(): DiscoveredOnnxModel[] {
    const ws = this.opts.workspaceDir;
    const roots = [
      path.join(ws, 'models', 'voice'),
      path.join(ws, 'models'),
      path.join(ws, 'uploads'),
      path.join(ws, '.agents', 'voice'),
      ws,
      ...(this.opts.extraRoots ?? []),
    ];
    const seen = new Map<string, { file: string; mtime: number; size: number }>();

    const scan = (dir: string, depthLeft: number): void => {
      if (depthLeft < 0) return;
      let entries: fs.Dirent[];
      try {
        entries = fs.readdirSync(dir, { withFileTypes: true });
      } catch {
        return;
      }
      for (const e of entries) {
        const full = path.join(dir, e.name);
        if (e.isDirectory() && depthLeft > 0) {
          scan(full, depthLeft - 1);
        } else if (e.isFile() && e.name.toLowerCase().endsWith('.onnx')) {
          try {
            const st = fs.statSync(full);
            if (st.size > 100_000) {
              const key = fs.realpathSync(full);
              if (!seen.has(key)) seen.set(key, { file: full, mtime: st.mtimeMs, size: st.size });
            }
          } catch { /* ignore */ }
        }
      }
    };

    for (const root of roots) {
      if (!fs.existsSync(root)) continue;
      scan(root, path.resolve(root) === path.resolve(ws) ? 0 : 2);
    }

    return Array.from(seen.values())
      .sort((a, b) => b.mtime - a.mtime)
      .map((entry) => {
        const configFile = PiperVoiceConfig.findConfigFile(entry.file);
        const [config] = PiperVoiceConfig.loadForModel(entry.file);
        return {
          onnxFile: entry.file,
          configFile,
          config,
          sizeBytes: entry.size,
          displayName: path.basename(entry.file, path.extname(entry.file)),
        };
      });
  }

  private phonemize(sentence: string, config: PiperVoiceConfig): string {
    if (config.phonemeType.toLowerCase() === 'text') return sentence;
    if (this.hasEspeakBinary() && this.opts.espeakBin) {
      try {
        const args = ['-q', '--ipa', '-v', config.espeakVoice, '--stdin'];
        if (this.opts.espeakDataDir) {
          args.unshift(`--path=${path.dirname(this.opts.espeakDataDir)}`);
        }
        const ipa = execFileSync(this.opts.espeakBin, args, {
          input: `${sentence}\n`,
          encoding: 'utf8',
          timeout: 10_000,
        }).trim();
        if (ipa) return ipa;
      } catch { /* fall through to built-in G2P */ }
    }
    return PiperCodec.fallbackEnglishToIpa(sentence);
  }

  private async getOrLoadSession(modelFile: string): Promise<[OnnxRuntimeSessionLike, PiperVoiceConfig, OnnxRuntimeAdapter]> {
    const canon = fs.realpathSync(modelFile);
    const mtime = fs.statSync(modelFile).mtimeMs;
    if (this.session && this.ort && this.loadedPath === canon && this.loadedMtime === mtime) {
      return [this.session, this.loadedConfig, this.ort];
    }
    await this.release();
    const ort = await this.ortLoader();
    if (!ort) {
      throw new Error('onnxruntime-node is not installed in this environment.');
    }
    const [cfg] = PiperVoiceConfig.loadForModel(modelFile);
    const session = await ort.InferenceSession.create(modelFile, { graphOptimizationLevel: 'all' });
    this.ort = ort;
    this.session = session;
    this.loadedPath = canon;
    this.loadedMtime = mtime;
    this.loadedConfig = cfg;
    return [session, cfg, ort];
  }

  async synthesizeToWav(
    rawText: string,
    modelFile: string,
    outFile: string,
    speedMultiplier = 1.0,
    speakerId = 0,
    radioFx = false,
  ): Promise<[boolean, string]> {
    if (!fs.existsSync(modelFile) || !fs.statSync(modelFile).isFile()) {
      return [false, `ONNX voice model not found: ${modelFile}`];
    }
    const cleanText = PiperCodec.normalizeForPhonemizer(rawText);
    if (!cleanText) return [false, 'Nothing to speak.'];

    try {
      const [sess, cfg, ort] = await this.getOrLoadSession(modelFile);
      const sentences = PiperCodec.splitSentences(cleanText);
      if (sentences.length === 0) return [false, 'Nothing to speak.'];

      const effectiveLengthScale = clamp(cfg.lengthScale / clamp(speedMultiplier, 0.5, 2.2), 0.4, 2.5);
      const scalesArr = new Float32Array([cfg.noiseScale, effectiveLengthScale, cfg.noiseW]);
      const needsSid = cfg.numSpeakers > 1 || sess.inputNames.includes('sid');
      const safeSid = BigInt(clamp(speakerId, 0, Math.max(0, cfg.numSpeakers - 1)));
      const pauseSamples = Math.trunc(cfg.sampleRate * 0.16);
      const chunks: Int16Array[] = [];
      let totalLen = 0;

      for (let sIdx = 0; sIdx < sentences.length; sIdx++) {
        const ipa = this.phonemize(sentences[sIdx], cfg);
        const ids = PiperCodec.encodePhonemesToIds(ipa, cfg);
        if (ids.length <= 2) continue;

        const idBig = BigInt64Array.from(ids.map((n) => BigInt(n)));
        const feeds: Record<string, unknown> = {
          input: new ort.Tensor('int64', idBig, [1, ids.length]),
          input_lengths: new ort.Tensor('int64', BigInt64Array.from([BigInt(ids.length)]), [1]),
          scales: new ort.Tensor('float32', scalesArr, [3]),
        };
        if (needsSid) {
          feeds.sid = new ort.Tensor('int64', BigInt64Array.from([safeSid]), [1]);
        }

        const outputs = await sess.run(feeds);
        const firstKey = Object.keys(outputs)[0];
        const floatSamples = firstKey ? outputs[firstKey].data : new Float32Array(0);
        const pcm = PiperCodec.floatToPcm16(floatSamples, cfg.sampleRate, radioFx);
        if (pcm.length > 0) {
          chunks.push(pcm);
          totalLen += pcm.length;
          if (sIdx < sentences.length - 1) {
            chunks.push(new Int16Array(pauseSamples));
            totalLen += pauseSamples;
          }
        }
      }

      if (totalLen === 0) return [false, 'ONNX voice produced empty audio.'];
      const finalPcm = new Int16Array(totalLen);
      let off = 0;
      for (const c of chunks) {
        finalPcm.set(c, off);
        off += c.length;
      }
      fs.mkdirSync(path.dirname(outFile), { recursive: true });
      fs.writeFileSync(outFile, VoiceAcoustics.wavBytes(finalPcm, cfg.sampleRate));
      return [true, `Synthesized ${(totalLen / cfg.sampleRate).toFixed(1)}s via ${path.basename(modelFile)}`];
    } catch (e) {
      return [false, `ONNX synthesis failed: ${e instanceof Error ? e.message : String(e)}`];
    }
  }

  async release(): Promise<void> {
    if (this.session?.release) {
      try { await this.session.release(); } catch { /* ignore */ }
    }
    this.session = null;
    this.loadedPath = '';
    this.loadedMtime = 0;
  }
}
