import { describe, it, expect } from 'vitest';
import { ImageProcessor } from '../src/imageProcessor';
import { VoiceAcoustics, VoiceProfile, ClipTraits } from '../src/voiceProfile';
import { SensesToolkit } from '../src/sensesToolkit';

describe('SensesTest', () => {
  it('classifies RGB colors and analyzes pixel stats accurately', () => {
    expect(ImageProcessor.classifyColorName(255, 0, 0)).toContain('red');
    expect(ImageProcessor.classifyColorName(250, 250, 250)).toBe('white');
    expect(ImageProcessor.classifyColorName(5, 5, 5)).toBe('near-black');

    const w = 16;
    const h = 16;
    const pixels = new Uint32Array(w * h);
    pixels.fill(0xff_ff_00_00); // pure red
    const stats = ImageProcessor.analyzePixels(pixels, w, h, 1600, 900);
    expect(stats.orientation).toBe('landscape');
    expect(stats.aspectRatio).toBe('16:9');
    expect(stats.dominantColors.length).toBeGreaterThan(0);
    expect(stats.dominantColors[0].name).toContain('red');
  });

  it('estimates fundamental frequency F0 for a synthetic sine wave and builds WAV header', () => {
    const sr = 16000;
    const len = sr; // 1s
    const pcm = new Int16Array(len);
    const freq = 220;
    for (let i = 0; i < len; i++) {
      pcm[i] = Math.trunc(Math.sin((2 * Math.PI * freq * i) / sr) * 20000);
    }
    const traits = VoiceAcoustics.analyzeClip('tone.wav', pcm, sr);
    expect(traits.voicedSec).toBeGreaterThan(0.5);
    expect(Math.abs(traits.medianF0 - freq)).toBeLessThan(8);

    const wav = VoiceAcoustics.wavBytes(pcm, sr);
    expect(wav.toString('ascii', 0, 4)).toBe('RIFF');
    expect(wav.toString('ascii', 8, 12)).toBe('WAVE');
    expect(wav.length).toBe(44 + pcm.length * 2);
  });

  it('aggregates VoiceProfile and strips markdown in speakableText', () => {
    const p = VoiceProfile.aggregate('companion', [
      new ClipTraits('a.wav', 3.0, 2.0, 220, 3.0, 4.4, -18),
    ]);
    expect(p.trained).toBe(true);
    expect(p.describe()).toContain('companion');
    expect(VoiceAcoustics.speakableText('Hello **world**! ```code``` [doc](https://example.com)')).toBe(
      'Hello world! doc',
    );
  });

  it('resolves SensesToolkit canonical aliases', () => {
    expect(SensesToolkit.canonicalAlias('look at image')).toBe('inspect_image');
    expect(SensesToolkit.canonicalAlias('tts')).toBe('speak');
    expect(SensesToolkit.canonicalAlias('stt')).toBe('transcribe_audio');
    expect(SensesToolkit.canonicalAlias('clone_voice')).toBe('train_voice');
  });
});
