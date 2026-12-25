import * as fs from 'fs';
import * as path from 'path';
import * as crypto from 'crypto';
import { JSONObject, optDouble, optInt, optString } from './mindJson';
import { VoiceAcoustics } from './voiceProfile';
import { VoiceEngine } from './voiceEngine';

/**
 * Multimodal generation tools (image, audio, video) for ABL and on-device agents.
 * Saves outputs directly inside the workspace so chat UIs render them inline.
 */

export const MULTIMODAL_TOOL_NAMES = new Set(['generate_image', 'generate_audio', 'generate_video']);

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function javaHashCode(str: string): number {
  let h = 0;
  for (let i = 0; i < str.length; i++) {
    h = (Math.imul(31, h) + str.charCodeAt(i)) | 0;
  }
  return h;
}

export interface MultimodalGeneratorOptions {
  workspaceDir: string;
  voiceEngine?: VoiceEngine;
  imageBridgeUrl?: string;
  apiBaseUrl?: string;
  apiKey?: string;
  fetchFn?: typeof fetch;
}

export class MultimodalGenerator {
  static readonly MULTIMODAL_TOOL_NAMES = MULTIMODAL_TOOL_NAMES;

  private readonly fetchFn: typeof fetch;

  constructor(private readonly opts: MultimodalGeneratorOptions) {
    this.fetchFn = opts.fetchFn ?? fetch;
  }

  private safeOutputFile(rawPath: string, defaultPrefix: string, defaultExt: string): string {
    const cleaned =
      rawPath
        .trim()
        .replace(/\\/g, '/')
        .replace(/^\/workspace\//, '')
        .replace(/^\/+/, '') || `generated/${defaultPrefix}_${crypto.randomUUID().slice(0, 8)}.${defaultExt}`;
    const normalized = path.basename(cleaned).includes('.') ? cleaned : `${cleaned}.${defaultExt}`;
    const wsCanon = path.resolve(this.opts.workspaceDir);
    const target = path.resolve(wsCanon, normalized);
    const finalFile = target.startsWith(wsCanon + path.sep)
      ? target
      : path.join(wsCanon, 'generated', `${defaultPrefix}_${crypto.randomUUID().slice(0, 8)}.${defaultExt}`);
    fs.mkdirSync(path.dirname(finalFile), { recursive: true });
    return finalFile;
  }

  private relPath(filePath: string): string {
    try {
      return path.relative(this.opts.workspaceDir, filePath).replace(/\\/g, '/');
    } catch {
      return path.basename(filePath);
    }
  }

  async executeTool(name: string, args: JSONObject): Promise<[boolean, string]> {
    switch (name) {
      case 'generate_image':
        return await this.generateImage(args);
      case 'generate_audio':
        return await this.generateAudio(args);
      case 'generate_video':
        return [false, 'Video encoding backend is not configured in this headless runtime.'];
      default:
        return [false, `Unknown multimodal tool: ${name}`];
    }
  }

  private async tryOpenAiImageEndpoint(prompt: string, width: number, height: number): Promise<Buffer | null> {
    const customBridge = (this.opts.imageBridgeUrl ?? process.env.AG_IMAGE_BRIDGE_URL ?? '').trim().replace(/\/+$/, '');
    const ablBase = (this.opts.apiBaseUrl ?? '').trim().replace(/\/+$/, '');
    const key = (this.opts.apiKey ?? '').trim();

    let endpoint: string;
    if (customBridge) endpoint = customBridge;
    else if (ablBase && key && !ablBase.toLowerCase().includes('abliteration.ai')) {
      endpoint = `${ablBase}/images/generations`;
    } else {
      return null;
    }

    try {
      let targetUrl = endpoint;
      let payload: JSONObject;
      if (endpoint.endsWith('/txt2img')) {
        payload = { prompt, width, height, steps: 24 };
      } else if (endpoint.endsWith('/image/generate')) {
        payload = { prompt, width, height };
      } else {
        if (!endpoint.endsWith('/images/generations')) targetUrl = `${endpoint}/images/generations`;
        payload = { prompt, n: 1, size: `${width}x${height}`, response_format: 'b64_json' };
      }

      const headers: Record<string, string> = { 'Content-Type': 'application/json' };
      if (key) headers.Authorization = `Bearer ${key}`;
      const res = await this.fetchFn(targetUrl, {
        method: 'POST',
        headers,
        body: JSON.stringify(payload),
      });
      if (!res.ok) return null;
      const j = (await res.json()) as JSONObject;
      if (Array.isArray(j.images) && typeof j.images[0] === 'string' && j.images[0]) {
        const raw = j.images[0];
        return Buffer.from(raw.includes(',') ? raw.split(',')[1] : raw, 'base64');
      }
      if (typeof j.base64 === 'string' && j.base64) {
        return Buffer.from(j.base64, 'base64');
      }
      const item = Array.isArray(j.data) ? j.data[0] : null;
      if (!item || typeof item !== 'object') return null;
      if (typeof item.b64_json === 'string' && item.b64_json.trim()) {
        return Buffer.from(item.b64_json.trim(), 'base64');
      }
      if (typeof item.url === 'string' && item.url.trim()) {
        const r = await this.fetchFn(item.url.trim());
        if (!r.ok) return null;
        return Buffer.from(await r.arrayBuffer());
      }
      return null;
    } catch {
      return null;
    }
  }

  private async generateImage(args: JSONObject): Promise<[boolean, string]> {
    const prompt = optString(args, 'prompt').trim();
    if (!prompt) return [false, 'Missing image prompt'];
    const width = clamp(optInt(args, 'width', 1024), 256, 1536);
    const height = clamp(optInt(args, 'height', 1024), 256, 1536);
    const outFile = this.safeOutputFile(optString(args, 'output_path', optString(args, 'path')), 'img', 'png');

    let bytes = await this.tryOpenAiImageEndpoint(prompt, width, height);
    if (!bytes) {
      try {
        const url = `https://image.pollinations.ai/prompt/${encodeURIComponent(prompt)}?width=${width}&height=${height}&nologo=true&seed=${Date.now() % 100000}`;
        const res = await this.fetchFn(url, { headers: { 'User-Agent': 'atmosphere/1.0' } });
        if (res.ok) bytes = Buffer.from(await res.arrayBuffer());
      } catch { /* ignore */ }
    }
    if (!bytes || bytes.length === 0) {
      return [false, 'Image generation failed: could not reach image endpoint.'];
    }
    fs.writeFileSync(outFile, bytes);
    const rel = this.relPath(outFile);
    return [true, `Generated image saved to ${rel} (${width}x${height}). Include \`![${prompt.slice(0, 40)}](${rel})\` in your reply to display it.`];
  }

  private async generateAudio(args: JSONObject): Promise<[boolean, string]> {
    const text = optString(args, 'text', optString(args, 'prompt')).trim();
    if (!text) return [false, 'Missing audio text or prompt'];
    const mode = optString(args, 'mode', 'speech').trim().toLowerCase();
    const durationSec = clamp(optDouble(args, 'duration_sec', 4.0), 1.0, 20.0);
    const outFile = this.safeOutputFile(optString(args, 'output_path', optString(args, 'path')), 'audio', 'wav');

    if ((mode === 'speech' || mode === 'tts' || mode === 'voice') && this.opts.voiceEngine) {
      const ok = await this.opts.voiceEngine.synthesizeToFile(text, outFile);
      if (ok && fs.existsSync(outFile) && fs.statSync(outFile).size > 44) {
        const rel = this.relPath(outFile);
        return [true, `Generated speech audio saved to ${rel} (${fs.statSync(outFile).size} bytes). Mention \`${rel}\` in your reply so it renders as a playable audio pill.`];
      }
    }

    const sampleRate = 22050;
    const totalSamples = Math.trunc(sampleRate * durationSec);
    const pcm = new Int16Array(totalSamples);
    const seed = Math.abs(javaHashCode(text));
    const baseFreq = 220.0 + (seed % 180);
    const scale = [1.0, 1.125, 1.25, 1.5, 1.667, 2.0];
    const stepLen = Math.max(1, Math.trunc(sampleRate * 0.35));

    for (let i = 0; i < totalSamples; i++) {
      const t = i / sampleRate;
      const noteIdx = (Math.trunc(i / stepLen) + seed) % scale.length;
      const f = baseFreq * scale[noteIdx];
      const localT = (i % stepLen) / stepLen;
      const env = Math.min(1.0, localT * 12.0) * Math.max(0.0, 1.0 - localT * 0.75);
      const fadeEnd = Math.min(1.0, (totalSamples - i) / (sampleRate * 0.25));
      const sample = (0.45 * Math.sin(2.0 * Math.PI * f * t) + 0.20 * Math.sin(2.0 * Math.PI * f * 0.5 * t)) * env * fadeEnd;
      pcm[i] = clamp(Math.trunc(sample * 28000.0), -32768, 32767);
    }

    fs.writeFileSync(outFile, VoiceAcoustics.wavBytes(pcm, sampleRate));
    const rel = this.relPath(outFile);
    return [true, `Generated audio saved to ${rel} (${durationSec}s, ${fs.statSync(outFile).size} bytes). Mention \`${rel}\` in your reply so it renders as a playable audio pill.`];
  }
}
