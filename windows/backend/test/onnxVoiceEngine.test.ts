import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { PiperCodec, PiperVoiceConfig, OnnxVoiceEngine } from '../src/onnxVoiceEngine';

describe('OnnxVoiceEngineTest', () => {
  let tmpDir: string;

  beforeEach(() => {
    tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'atm-onnx-'));
  });

  afterEach(() => {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  it('normalizes ALL-CAPS stylized words while preserving acronyms', () => {
    const norm = PiperCodec.normalizeForPhonemizer('NOW IS YOUR CHANCE [BIG SHOT] with AI and TTS!');
    expect(norm).toContain('AI');
    expect(norm).toContain('TTS');
    expect(norm).toContain('big shot');
    expect(norm).not.toContain('[');
  });

  it('encodes IPA phonemes to BOS/PAD/.../EOS sequence', () => {
    const cfg = new PiperVoiceConfig();
    const ids = PiperCodec.encodePhonemesToIds('heɪ', cfg);
    expect(ids[0]).toBe(1);
    expect(ids[1]).toBe(0);
    expect(ids[ids.length - 1]).toBe(2);
    expect(ids.length).toBeGreaterThan(4);
  });

  it('converts float audio to PCM16 with optional radio FX', () => {
    const sr = 22050;
    const samples = new Float32Array(sr / 10);
    for (let i = 0; i < samples.length; i++) {
      samples[i] = Math.sin((2 * Math.PI * 1000 * i) / sr) * 0.5;
    }
    const clean = PiperCodec.floatToPcm16(samples, sr, false);
    const radio = PiperCodec.floatToPcm16(samples, sr, true);
    expect(clean.length).toBe(samples.length);
    expect(radio.length).toBe(samples.length);
    expect(clean.some((v) => v !== 0)).toBe(true);
    expect(radio.some((v) => v !== 0)).toBe(true);
  });

  it('loads companion .onnx.json config and falls back cleanly without native onnxruntime-node', async () => {
    const modelPath = path.join(tmpDir, 'test_voice.onnx');
    fs.writeFileSync(modelPath, Buffer.alloc(120_000, 1));
    fs.writeFileSync(
      `${modelPath}.json`,
      JSON.stringify({
        audio: { sample_rate: 16000 },
        espeak: { voice: 'en-gb' },
        num_speakers: 2,
      }),
    );

    const [cfg, found] = PiperVoiceConfig.loadForModel(modelPath);
    expect(found).toBe(true);
    expect(cfg.sampleRate).toBe(16000);
    expect(cfg.espeakVoice).toBe('en-gb');
    expect(cfg.numSpeakers).toBe(2);

    const engine = new OnnxVoiceEngine({
      workspaceDir: tmpDir,
      ortLoader: async () => null,
    });
    const discovered = engine.discoverModels();
    expect(discovered.length).toBeGreaterThanOrEqual(1);

    const [ok, msg] = await engine.synthesizeToWav('hello', modelPath, path.join(tmpDir, 'out.wav'));
    expect(ok).toBe(false);
    expect(msg).toContain('onnxruntime-node');
  });
});
