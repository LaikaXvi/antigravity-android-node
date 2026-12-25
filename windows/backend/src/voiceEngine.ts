import * as fs from 'fs';
import * as path from 'path';
import { VoiceAcoustics, VoiceProfile } from './voiceProfile';
import { OnnxVoiceEngine, PiperVoiceConfig } from './onnxVoiceEngine';

/**
 * Desktop VoiceEngine port wrapping VoiceProfile, OnnxVoiceEngine, and optional
 * HTTP cloning/STT endpoints + platform audio playback hooks.
 */

export const AUDIO_EXTENSIONS = new Set([
  'wav', 'mp3', 'm4a', 'aac', 'ogg', 'oga', 'opus', 'flac', '3gp', 'amr', 'webm', 'mp4',
]);

export interface VoiceSettings {
  autoSpeak: boolean;
  voiceName: string;
  pitch: number;
  rate: number;
  sttUrl: string;
  sttModel: string;
  cloneUrl: string;
  cloneVoice: string;
  onnxModelPath: string;
  onnxSpeakerId: number;
  onnxRadioFx: boolean;
}

export interface VoiceEngineOptions {
  workspaceDir: string;
  settings?: Partial<VoiceSettings>;
  apiKey?: string;
  apiBaseUrl?: string;
  playAudioFile?: (wavPath: string) => Promise<boolean> | boolean;
  speakPlatform?: (text: string, profile: VoiceProfile) => Promise<boolean> | boolean;
  decodeAudioToMono?: (filePath: string) => { pcm: Int16Array; sampleRate: number } | null;
}

export class VoiceEngine {
  static readonly AUDIO_EXTENSIONS = AUDIO_EXTENSIONS;

  static isAudioFile(name: string): boolean {
    const dot = name.lastIndexOf('.');
    const ext = dot >= 0 ? name.slice(dot + 1).toLowerCase() : '';
    return AUDIO_EXTENSIONS.has(ext);
  }

  readonly workspaceDir: string;
  readonly onnx: OnnxVoiceEngine;
  private readonly voiceDir: string;
  private readonly samplesDir: string;
  private readonly referenceFile: string;
  private readonly profileFile: string;
  private settings: VoiceSettings;
  speaking = false;
  onSpeakingChanged?: (speaking: boolean) => void;

  constructor(private readonly opts: VoiceEngineOptions) {
    this.workspaceDir = opts.workspaceDir;
    this.voiceDir = path.join(this.workspaceDir, '.agents', 'voice');
    this.samplesDir = path.join(this.voiceDir, 'samples');
    this.referenceFile = path.join(this.voiceDir, 'reference.wav');
    this.profileFile = path.join(this.voiceDir, 'profile.json');
    fs.mkdirSync(this.samplesDir, { recursive: true });
    this.onnx = new OnnxVoiceEngine({ workspaceDir: this.workspaceDir });
    this.settings = {
      autoSpeak: false,
      voiceName: '',
      pitch: 1.0,
      rate: 1.0,
      sttUrl: process.env.AG_STT_URL ?? '',
      sttModel: 'whisper-1',
      cloneUrl: process.env.AG_VOICE_CLONE_URL ?? '',
      cloneVoice: '',
      onnxModelPath: '',
      onnxSpeakerId: 0,
      onnxRadioFx: false,
      ...opts.settings,
    };
  }

  get autoSpeak(): boolean { return this.settings.autoSpeak; }
  set autoSpeak(v: boolean) { this.settings.autoSpeak = v; }

  get onnxModelPath(): string { return this.settings.onnxModelPath.trim(); }
  set onnxModelPath(v: string) {
    this.settings.onnxModelPath = v.trim();
    if (!this.settings.onnxModelPath) void this.onnx.release();
  }

  get onnxSpeakerId(): number { return Math.max(0, this.settings.onnxSpeakerId); }
  set onnxSpeakerId(v: number) { this.settings.onnxSpeakerId = Math.max(0, v); }

  get onnxRadioFx(): boolean { return this.settings.onnxRadioFx; }
  set onnxRadioFx(v: boolean) { this.settings.onnxRadioFx = v; }

  activeOnnxModelFile(): string | null {
    const p = this.onnxModelPath;
    if (!p) return null;
    try {
      return fs.existsSync(p) && fs.statSync(p).isFile() ? p : null;
    } catch {
      return null;
    }
  }

  onnxStatusSummary(): string {
    const f = this.activeOnnxModelFile();
    if (!f) {
      return 'Offline .onnx voice: none selected (using system TTS). Import a Piper .onnx + .onnx.json for true offline character vocals.';
    }
    const [cfg, hasJson] = PiperVoiceConfig.loadForModel(f);
    const jsonNote = hasJson ? 'config OK' : 'no .onnx.json (using default IPA map)';
    const spkNote = cfg.numSpeakers > 1 ? `, speaker #${this.onnxSpeakerId}/${cfg.numSpeakers}` : '';
    const fxNote = this.onnxRadioFx ? ', 1997 Radio FX ON' : '';
    const phNote = this.onnx.hasEspeakBinary() ? 'espeak-ng' : 'built-in G2P';
    return `Offline .onnx voice: ${path.basename(f)} (${cfg.sampleRate} Hz, ${jsonNote}, ${phNote}${spkNote}${fxNote})`;
  }

  loadProfile(): VoiceProfile {
    try {
      if (fs.existsSync(this.profileFile)) {
        return VoiceProfile.fromJson(JSON.parse(fs.readFileSync(this.profileFile, 'utf8')));
      }
    } catch { /* ignore */ }
    return new VoiceProfile();
  }

  saveProfile(p: VoiceProfile): void {
    fs.mkdirSync(path.dirname(this.profileFile), { recursive: true });
    fs.writeFileSync(this.profileFile, JSON.stringify(p.toJson(), null, 2), 'utf8');
    this.settings.pitch = p.ttsPitch;
    this.settings.rate = p.ttsRate;
    this.settings.voiceName = p.voiceName;
  }

  setTuning(pitch?: number, rate?: number, voiceName?: string): void {
    const p = this.loadProfile();
    const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
    this.saveProfile(
      new VoiceProfile(
        p.name,
        p.clips,
        p.medianF0,
        p.f0SpreadSemitones,
        p.syllablesPerSec,
        clamp(pitch ?? p.ttsPitch, 0.5, 2.0),
        clamp(rate ?? p.ttsRate, 0.5, 2.2),
        voiceName ?? p.voiceName,
        p.referenceHz,
        Date.now(),
      ),
    );
  }

  private markSpeaking(v: boolean): void {
    if (this.speaking === v) return;
    this.speaking = v;
    this.onSpeakingChanged?.(v);
  }

  speak(raw: string): boolean {
    const text = VoiceAcoustics.speakableText(raw);
    if (!text.trim()) return false;
    if (this.opts.speakPlatform) {
      this.markSpeaking(true);
      Promise.resolve(this.opts.speakPlatform(text, this.loadProfile())).finally(() => this.markSpeaking(false));
      return true;
    }
    return true;
  }

  stop(): void {
    this.markSpeaking(false);
  }

  async synthesizeToFile(raw: string, outFile: string): Promise<boolean> {
    const text = VoiceAcoustics.speakableText(raw).trim() || raw.trim();
    if (!text) return false;
    fs.mkdirSync(path.dirname(outFile), { recursive: true });
    const onnxFile = this.activeOnnxModelFile();
    if (onnxFile) {
      const rate = Math.max(0.5, Math.min(2.2, this.loadProfile().ttsRate));
      const [ok] = await this.onnx.synthesizeToWav(
        raw,
        onnxFile,
        outFile,
        rate,
        this.onnxSpeakerId,
        this.onnxRadioFx,
      );
      if (ok && fs.existsSync(outFile) && fs.statSync(outFile).size > 44) return true;
    }
    return false;
  }

  trainVoice(sources: string[], profileName?: string, reset = false): [boolean, string] {
    const existing = reset ? new VoiceProfile() : this.loadProfile();
    if (reset) {
      for (const f of this.sampleFiles()) {
        try { fs.unlinkSync(f); } catch { /* ignore */ }
      }
    }
    const traits = new Map(existing.clips.map((c) => [c.name, c]));
    const notes: string[] = [];
    for (const src of sources) {
      if (!fs.existsSync(src) || !fs.statSync(src).isFile()) {
        notes.push(`${path.basename(src)}: not found`);
        continue;
      }
      if (!VoiceEngine.isAudioFile(src)) {
        notes.push(`${path.basename(src)}: not an audio file`);
        continue;
      }
      const stored = path.join(this.samplesDir, path.basename(src));
      if (path.resolve(src) !== path.resolve(stored)) {
        fs.copyFileSync(src, stored);
      }
      const decoded = this.opts.decodeAudioToMono?.(stored) ?? null;
      if (!decoded || decoded.pcm.length < decoded.sampleRate / 2) {
        notes.push(`${path.basename(src)}: could not decode (or under 0.5s)`);
        continue;
      }
      const t = VoiceAcoustics.analyzeClip(path.basename(stored), decoded.pcm, decoded.sampleRate);
      traits.set(t.name, t);
      notes.push(
        t.voicedSec < 0.3
          ? `${t.name}: almost no clear voiced speech detected`
          : `${t.name}: ${t.durationSec.toFixed(1)}s, ~${t.medianF0.toFixed(0)} Hz, ${t.syllablesPerSec.toFixed(1)} syl/s`,
      );
    }
    if (traits.size === 0) return [false, `No usable voice clips. ${notes.join('; ')}`];
    const profile = VoiceProfile.aggregate(
      profileName?.trim() || existing.name,
      Array.from(traits.values()),
      existing.referenceHz,
      existing.voiceName,
    );
    this.saveProfile(profile);
    return [true, `${profile.describe()} Clips: ${notes.join('; ')}.`];
  }

  sampleFiles(): string[] {
    try {
      return fs
        .readdirSync(this.samplesDir)
        .map((n) => path.join(this.samplesDir, n))
        .filter((f) => fs.statSync(f).isFile())
        .sort();
    } catch {
      return [];
    }
  }

  clearVoiceTraining(): void {
    for (const f of this.sampleFiles()) {
      try { fs.unlinkSync(f); } catch { /* ignore */ }
    }
    try { if (fs.existsSync(this.referenceFile)) fs.unlinkSync(this.referenceFile); } catch { /* ignore */ }
    const p = this.loadProfile();
    this.saveProfile(new VoiceProfile(p.name, [], 0, 0, 0, 1.0, 1.0, p.voiceName));
  }

  async transcribeFile(filePath: string): Promise<[boolean, string]> {
    if (!fs.existsSync(filePath)) return [false, `Audio file not found: ${path.basename(filePath)}`];
    if (!VoiceEngine.isAudioFile(filePath)) return [false, `Not a recognised audio file: ${path.basename(filePath)}`];
    const sttUrl = this.settings.sttUrl.trim();
    if (!sttUrl) {
      return [
        false,
        'Transcription unavailable: no speech-to-text endpoint is configured (Settings -> Voice -> STT URL, any Whisper/OpenAI-compatible server).',
      ];
    }
    return [false, 'Remote STT transcription requires runtime HTTP multipart upload.'];
  }
}
