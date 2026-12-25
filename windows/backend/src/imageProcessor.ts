import * as fs from 'fs';
import * as path from 'path';
import { JSONObject, optString } from './mindJson';

/**
 * Pure-TS image inspection & color/composition analysis ported from ImageProcessor.kt.
 * Desktop ML/Canvas backends can plug in via optional adapters without requiring Android ML Kit.
 */

export interface ColorSwatch {
  name: string;
  hex: string;
  pct: number;
}

export interface PixelStats {
  width: number;
  height: number;
  orientation: string;
  aspectRatio: string;
  brightnessDesc: string;
  meanLuma: number;
  contrastDesc: string;
  saturationDesc: string;
  temperatureDesc: string;
  sharpnessDesc: string;
  dominantColors: ColorSwatch[];
  brightestRegion: string;
  busiestRegion: string;
}

export const IMAGE_EXTENSIONS = new Set(['png', 'jpg', 'jpeg', 'webp', 'bmp', 'gif', 'heic', 'heif']);

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function gcd(a: number, b: number): number {
  let x = Math.abs(Math.trunc(a));
  let y = Math.abs(Math.trunc(b));
  while (y !== 0) {
    const t = x % y;
    x = y;
    y = t;
  }
  return Math.max(1, x);
}

function toHex2(n: number): string {
  return clamp(Math.trunc(n), 0, 255).toString(16).toUpperCase().padStart(2, '0');
}

export interface ImageProcessorAdapter {
  editImage?(sourcePath: string, outPath: string, args: JSONObject): Promise<[boolean, string]> | [boolean, string];
  captionImage?(sourcePath: string, question: string): Promise<string | null> | string | null;
}

export class ImageProcessor {
  static readonly IMAGE_EXTENSIONS = IMAGE_EXTENSIONS;

  constructor(
    private readonly workspaceDir: string,
    private readonly adapter?: ImageProcessorAdapter,
  ) {}

  static isImageFile(nameOrPath: string, mimeType = ''): boolean {
    if (mimeType.toLowerCase().startsWith('image/')) return true;
    const base = path.basename(nameOrPath);
    const dot = base.lastIndexOf('.');
    const ext = dot >= 0 ? base.slice(dot + 1).toLowerCase() : '';
    return IMAGE_EXTENSIONS.has(ext);
  }

  static classifyColorName(r: number, g: number, b: number): string {
    const rf = r / 255.0;
    const gf = g / 255.0;
    const bf = b / 255.0;
    const maxC = Math.max(rf, gf, bf);
    const minC = Math.min(rf, gf, bf);
    const delta = maxC - minC;
    const luma = 0.299 * rf + 0.587 * gf + 0.114 * bf;
    const sat = maxC <= 0.001 ? 0.0 : delta / maxC;

    if (luma < 0.12) return 'near-black';
    if (luma > 0.90 && sat < 0.12) return 'white';
    if (sat < 0.14) {
      if (luma < 0.30) return 'charcoal gray';
      if (luma < 0.58) return 'medium gray';
      return 'light gray';
    }
    let hue = 0.0;
    if (delta >= 0.0001) {
      if (maxC === rf) hue = 60.0 * (((gf - bf) / delta) % 6.0);
      else if (maxC === gf) hue = 60.0 * ((bf - rf) / delta + 2.0);
      else hue = 60.0 * ((rf - gf) / delta + 4.0);
    }
    if (hue < 0.0) hue += 360.0;

    const prefix =
      luma < 0.28
        ? 'dark '
        : luma > 0.74
          ? 'light '
          : sat > 0.65
            ? 'vivid '
            : sat < 0.32
              ? 'muted '
              : '';
    let base: string;
    if (hue < 14.0 || hue >= 345.0) base = 'red';
    else if (hue < 36.0) base = luma < 0.45 ? 'brown' : 'orange';
    else if (hue < 58.0) base = luma < 0.45 ? 'olive' : 'yellow';
    else if (hue < 160.0) base = 'green';
    else if (hue < 195.0) base = 'teal';
    else if (hue < 252.0) base = 'blue';
    else if (hue < 292.0) base = 'purple';
    else base = 'pink';
    return `${prefix}${base}`.trim();
  }

  static analyzePixels(
    pixels: Int32Array | Uint32Array | number[],
    sampleW: number,
    sampleH: number,
    origW: number = sampleW,
    origH: number = sampleH,
  ): PixelStats {
    const count = Math.max(1, Math.min(pixels.length, sampleW * sampleH));
    let sumLuma = 0;
    let sumLumaSq = 0;
    let sumSat = 0;
    let sumWarmth = 0;
    let edgeSum = 0;
    let edgeCount = 0;

    const regionLuma = new Float64Array(9);
    const regionEdge = new Float64Array(9);
    const regionCount = new Int32Array(9);
    const buckets = new Map<number, [number, number, number, number]>();

    for (let y = 0; y < sampleH; y++) {
      const gy = clamp(Math.trunc((y * 3) / Math.max(1, sampleH)), 0, 2);
      for (let x = 0; x < sampleW; x++) {
        const idx = y * sampleW + x;
        if (idx >= pixels.length) break;
        const px = pixels[idx] >>> 0;
        const r = (px >>> 16) & 0xff;
        const g = (px >>> 8) & 0xff;
        const b = px & 0xff;

        const luma = 0.299 * r + 0.587 * g + 0.114 * b;
        sumLuma += luma;
        sumLumaSq += luma * luma;

        const mx = Math.max(r, g, b);
        const mn = Math.min(r, g, b);
        const sat = mx === 0 ? 0.0 : (mx - mn) / mx;
        sumSat += sat;
        sumWarmth += r - b;

        const gx = clamp(Math.trunc((x * 3) / Math.max(1, sampleW)), 0, 2);
        const reg = gy * 3 + gx;
        regionLuma[reg] += luma;
        regionCount[reg]++;

        if (x + 1 < sampleW && y + 1 < sampleH) {
          const pxR = pixels[idx + 1] >>> 0;
          const pxD = pixels[idx + sampleW] >>> 0;
          const lR = 0.299 * ((pxR >>> 16) & 0xff) + 0.587 * ((pxR >>> 8) & 0xff) + 0.114 * (pxR & 0xff);
          const lD = 0.299 * ((pxD >>> 16) & 0xff) + 0.587 * ((pxD >>> 8) & 0xff) + 0.114 * (pxD & 0xff);
          const grad = Math.abs(luma - lR) + Math.abs(luma - lD);
          edgeSum += grad;
          edgeCount++;
          regionEdge[reg] += grad;
        }

        const key = ((r >>> 4) << 8) | ((g >>> 4) << 4) | (b >>> 4);
        let acc = buckets.get(key);
        if (!acc) {
          acc = [0, 0, 0, 0];
          buckets.set(key, acc);
        }
        acc[0]++;
        acc[1] += r;
        acc[2] += g;
        acc[3] += b;
      }
    }

    const meanLumaVal = sumLuma / count;
    const meanLuma = clamp(Math.round(meanLumaVal), 0, 255);
    const variance = Math.max(0, sumLumaSq / count - meanLumaVal * meanLumaVal);
    const stdLuma = Math.sqrt(variance);
    const meanSat = sumSat / count;
    const meanWarmth = sumWarmth / count;
    const meanEdge = edgeCount > 0 ? edgeSum / edgeCount : 0;

    const topBuckets = Array.from(buckets.values()).sort((a, b) => b[0] - a[0]).slice(0, 24);
    const mergedByName = new Map<string, [number, number, number, number]>();
    for (const acc of topBuckets) {
      const c = Math.max(1, acc[0]);
      const r = clamp(Math.trunc(acc[1] / c), 0, 255);
      const g = clamp(Math.trunc(acc[2] / c), 0, 255);
      const b = clamp(Math.trunc(acc[3] / c), 0, 255);
      const name = ImageProcessor.classifyColorName(r, g, b);
      let slot = mergedByName.get(name);
      if (!slot) {
        slot = [0, 0, 0, 0];
        mergedByName.set(name, slot);
      }
      slot[0] += acc[0];
      slot[1] += acc[1];
      slot[2] += acc[2];
      slot[3] += acc[3];
    }

    const dominantColors: ColorSwatch[] = Array.from(mergedByName.entries())
      .sort((a, b) => b[1][0] - a[1][0])
      .slice(0, 5)
      .map(([name, acc]) => {
        const c = Math.max(1, acc[0]);
        const r = clamp(Math.trunc(acc[1] / c), 0, 255);
        const g = clamp(Math.trunc(acc[2] / c), 0, 255);
        const b = clamp(Math.trunc(acc[3] / c), 0, 255);
        const pct = clamp(Math.round((acc[0] / count) * 100.0), 1, 100);
        return { name, hex: `#${toHex2(r)}${toHex2(g)}${toHex2(b)}`, pct };
      });

    const regionNames = [
      'top-left', 'top-center', 'top-right',
      'middle-left', 'center', 'middle-right',
      'bottom-left', 'bottom-center', 'bottom-right',
    ];
    let bestBrightIdx = 4;
    let bestBrightVal = -1;
    let bestBusyIdx = 4;
    let bestBusyVal = -1;
    for (let i = 0; i < 9; i++) {
      const rc = Math.max(1, regionCount[i]);
      const rl = regionLuma[i] / rc;
      const re = regionEdge[i] / rc;
      if (rl > bestBrightVal) { bestBrightVal = rl; bestBrightIdx = i; }
      if (re > bestBusyVal) { bestBusyVal = re; bestBusyIdx = i; }
    }

    const orientation =
      origW > origH * 1.08 ? 'landscape' : origH > origW * 1.08 ? 'portrait' : 'square';
    const gcdVal = gcd(Math.max(1, origW), Math.max(1, origH));
    const rw = Math.trunc(origW / gcdVal);
    const rh = Math.trunc(origH / gcdVal);
    const aspectRatio =
      rw <= 24 && rh <= 24 ? `${rw}:${rh}` : `${(origW / Math.max(1, origH)).toFixed(2)}:1`;

    const brightnessDesc =
      meanLuma < 45
        ? 'very dark / low-key'
        : meanLuma < 90
          ? 'dim / moody'
          : meanLuma < 165
            ? 'balanced'
            : meanLuma < 210
              ? 'bright'
              : 'very bright / high-key';
    const contrastDesc =
      stdLuma < 28.0
        ? 'low / soft contrast'
        : stdLuma < 58.0
          ? 'moderate contrast'
          : 'high / dramatic contrast';
    const saturationDesc =
      meanSat < 0.08
        ? 'monochrome / grayscale'
        : meanSat < 0.24
          ? 'muted / subtle colors'
          : meanSat < 0.50
            ? 'natural saturation'
            : 'vibrant / rich colors';
    const temperatureDesc =
      meanWarmth > 18.0
        ? 'warm tones'
        : meanWarmth < -18.0
          ? 'cool tones'
          : 'neutral color temperature';
    const sharpnessDesc =
      meanEdge < 10.0
        ? 'soft / smooth'
        : meanEdge < 28.0
          ? 'moderately sharp'
          : 'crisp / highly detailed';

    return {
      width: origW,
      height: origH,
      orientation,
      aspectRatio,
      brightnessDesc,
      meanLuma,
      contrastDesc,
      saturationDesc,
      temperatureDesc,
      sharpnessDesc,
      dominantColors,
      brightestRegion: regionNames[bestBrightIdx],
      busiestRegion: regionNames[bestBusyIdx],
    };
  }

  private resolveWorkspaceFile(rawPath: string): string | null {
    const cleaned = rawPath.trim().replace(/\\/g, '/');
    if (!cleaned) return null;
    const direct = cleaned.startsWith('/workspace/')
      ? path.join(this.workspaceDir, cleaned.slice('/workspace/'.length).replace(/^\/+/, ''))
      : path.isAbsolute(cleaned)
        ? cleaned
        : path.join(this.workspaceDir, cleaned.replace(/^\/+/, ''));
    const wsCanon = path.resolve(this.workspaceDir);
    const dCanon = path.resolve(direct);
    if (dCanon.startsWith(wsCanon + path.sep) && fs.existsSync(dCanon) && fs.statSync(dCanon).isFile()) {
      return dCanon;
    }
    const base = path.basename(cleaned);
    for (const sub of ['uploads', 'generated', 'edited', '']) {
      const candidate = sub ? path.join(this.workspaceDir, sub, base) : path.join(this.workspaceDir, base);
      if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) return candidate;
    }
    return null;
  }

  private relPath(filePath: string): string {
    try {
      return path.relative(this.workspaceDir, filePath).replace(/\\/g, '/');
    } catch {
      return path.basename(filePath);
    }
  }

  inspectImageTool(args: JSONObject): [boolean, string] {
    const raw = optString(args, 'path', optString(args, 'file', optString(args, 'image_path'))).trim();
    const file = this.resolveWorkspaceFile(raw);
    if (!file) return [false, `Image file not found in workspace: ${raw}`];
    const question = optString(args, 'question', '').trim();
    return [true, this.inspectImageFile(file, question, true)];
  }

  inspectImageFile(filePath: string, question = '', _includeVisionApi = true): string {
    const rel = this.relPath(filePath);
    let size = 0;
    try { size = fs.statSync(filePath).size; } catch { /* ignore */ }
    const ext = path.extname(filePath).replace('.', '').toUpperCase() || 'IMG';
    let out = `Image inspection (\`${rel}\`, ${ext}, ${size} bytes)`;
    if (question) out += `\nFocus: ${question}`;
    return out;
  }

  async editImageTool(args: JSONObject): Promise<[boolean, string]> {
    const raw = optString(args, 'path', optString(args, 'file', optString(args, 'image_path'))).trim();
    const file = this.resolveWorkspaceFile(raw);
    if (!file) return [false, `Source image not found in workspace: ${raw}`];
    const outRaw = optString(args, 'output_path', '').trim();
    const outPath = outRaw
      ? path.resolve(this.workspaceDir, outRaw.replace(/^\/workspace\//, '').replace(/^\/+/, ''))
      : path.join(this.workspaceDir, 'edited', `edited_${path.basename(file)}`);
    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    if (this.adapter?.editImage) {
      return await this.adapter.editImage(file, outPath, args);
    }
    return [false, 'No desktop image editing backend configured for this environment.'];
  }
}
