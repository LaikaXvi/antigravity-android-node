import * as fs from 'fs';
import * as path from 'path';
import { JSONObject, optBoolean, optJSONArray, optString } from './mindJson';
import { ImageProcessor } from './imageProcessor';
import { VoiceEngine } from './voiceEngine';

/**
 * JSON-args adapter that exposes VoiceEngine (speak / transcribe_audio / train_voice) and
 * ImageProcessor (inspect_image / edit_image) as agent tools. Shared by every model backend.
 */

export const SENSES_TOOL_NAMES = new Set([
  'inspect_image',
  'edit_image',
  'speak',
  'transcribe_audio',
  'train_voice',
]);

export const SENSES_PROMPT_BULLETS = `- inspect_image(path, question?) — look at a photo/image in the workspace (including user uploads in uploads/): returns vision analysis (objects/scene labels, faces & expressions, visible text via OCR, palette, lighting, composition, camera EXIF) plus a vision-model caption when one is configured.
- edit_image(path, operations | operation | filter | prompt, output_path?) — edit an existing image: resize, crop, rotate, flip, brightness, contrast, saturation, warmth, filter (grayscale/sepia/invert/vintage/vivid/noir/cool/warm), blur, sharpen, pixelate, vignette, border, text caption, draw_box, composite; or a free-form \`prompt\` for AI img2img when an image bridge is configured.
- speak(text) — say something out loud through the speaker in your own trained voice.
- transcribe_audio(path) — speech-to-text for an audio file in the workspace (voice notes, uploads).
- train_voice(path | paths, name?, reset?) — learn a voice from reference audio clips: measures pitch, intonation and tempo, retunes your speaking voice, and refreshes the reference clip used by a voice-cloning endpoint.`;

export class SensesToolkit {
  static readonly SENSES_TOOL_NAMES = SENSES_TOOL_NAMES;
  static readonly PROMPT_BULLETS = SENSES_PROMPT_BULLETS;

  static canonicalAlias(name: string): string | null {
    const key = name.trim().toLowerCase().replace(/[-\s]+/g, '_');
    switch (key) {
      case 'inspect_image':
      case 'analyze_image':
      case 'analyse_image':
      case 'describe_image':
      case 'view_image':
      case 'look_at_image':
      case 'see_image':
      case 'vision':
      case 'image_analysis':
      case 'observe_image':
      case 'read_image':
        return 'inspect_image';
      case 'edit_image':
      case 'modify_image':
      case 'photo_edit':
      case 'image_edit':
      case 'transform_image':
      case 'filter_image':
      case 'retouch_image':
        return 'edit_image';
      case 'speak':
      case 'say':
      case 'speak_aloud':
      case 'say_aloud':
      case 'voice':
      case 'talk':
      case 'tts':
      case 'text_to_speech':
      case 'read_aloud':
        return 'speak';
      case 'transcribe_audio':
      case 'transcribe':
      case 'stt':
      case 'speech_to_text':
      case 'listen':
      case 'listen_audio':
      case 'audio_to_text':
        return 'transcribe_audio';
      case 'train_voice':
      case 'learn_voice':
      case 'voice_train':
      case 'clone_voice':
      case 'voice_training':
      case 'tune_voice':
        return 'train_voice';
      default:
        return null;
    }
  }

  static actionLabel(name: string, args: JSONObject): string {
    const base = path.basename(optString(args, 'path', ''));
    switch (name) {
      case 'inspect_image': return base ? `Looking at ${base}…` : 'Looking at image…';
      case 'edit_image': return base ? `Editing image ${base}…` : 'Editing image…';
      case 'speak': return 'Speaking aloud…';
      case 'transcribe_audio': return base ? `Listening to ${base}…` : 'Transcribing audio…';
      case 'train_voice': return 'Training voice from clips…';
      default: return `Running ${name}…`;
    }
  }

  readonly images: ImageProcessor;
  readonly voice: VoiceEngine;

  constructor(private readonly workspaceDir: string, voice?: VoiceEngine, images?: ImageProcessor) {
    this.images = images ?? new ImageProcessor(workspaceDir);
    this.voice = voice ?? new VoiceEngine({ workspaceDir });
  }

  toolDefinitions(): JSONObject[] {
    const fn = (name: string, description: string, properties: JSONObject, required: string[]): JSONObject => ({
      type: 'function',
      function: { name, description, parameters: { type: 'object', properties, required } },
    });
    const s = (description: string) => ({ type: 'string', description });
    return [
      fn(
        'inspect_image',
        'Look at and analyze an image file: objects, scene, faces, text (OCR), colors, lighting, composition, EXIF, optional vision-model caption.',
        {
          path: s('Workspace path of the image, e.g. uploads/photo.jpg'),
          question: s('Optional specific thing to look for'),
        },
        ['path'],
      ),
      fn(
        'edit_image',
        'Edit an existing image and save a new file.',
        {
          path: s('Source image path'),
          operations: {
            type: 'array',
            items: { type: 'object' },
            description: 'Ordered edits, e.g. [{"op":"crop","aspect":"1:1"},{"op":"filter","name":"vintage"}]',
          },
          operation: s('Single op name when not using operations'),
          filter: s('grayscale|sepia|invert|vintage|vivid|noir|cool|warm'),
          prompt: s('Free-form AI edit instruction (img2img)'),
          output_path: s('Optional output path'),
        },
        ['path'],
      ),
      fn('speak', 'Speak text aloud through the speaker using your trained voice.', { text: s('What to say') }, ['text']),
      fn('transcribe_audio', 'Transcribe speech in an audio file to text.', { path: s('Workspace path of the audio file') }, ['path']),
      fn(
        'train_voice',
        'Learn a target voice from one or more reference audio clips and retune speech output.',
        {
          path: s('One clip path'),
          paths: { type: 'array', items: { type: 'string' }, description: 'Several clip paths' },
          name: s('Optional voice profile name'),
          reset: { type: 'boolean', description: 'Discard previously learned clips first' },
        },
        [],
      ),
    ];
  }

  async executeTool(name: string, args: JSONObject): Promise<[boolean, string]> {
    try {
      switch (name) {
        case 'inspect_image':
          return this.images.inspectImageTool(args);
        case 'edit_image':
          return await this.images.editImageTool(args);
        case 'speak': {
          const text = optString(args, 'text', optString(args, 'message', optString(args, 'content'))).trim();
          if (!text) return [false, 'Missing `text` to speak.'];
          const ok = this.voice.speak(text);
          return ok
            ? [true, `Spoke aloud (${text.length} chars). No need to repeat the words verbatim in your reply.`]
            : [false, 'Nothing speakable in that text.'];
        }
        case 'transcribe_audio': {
          const raw = optString(args, 'path', optString(args, 'file', optString(args, 'audio_path'))).trim();
          const file = this.resolve(raw);
          if (!file) return [false, `Audio file not found in workspace: ${raw}`];
          const [ok, text] = await this.voice.transcribeFile(file);
          return ok ? [true, `Transcript of ${this.rel(file)}: "${text}"`] : [false, text];
        }
        case 'train_voice': {
          const raws: string[] = [];
          const arr = optJSONArray(args, 'paths');
          if (arr) {
            for (const x of arr) {
              const s = String(x ?? '').trim();
              if (s) raws.push(s);
            }
          }
          const single = optString(args, 'path', '').trim();
          if (single) raws.push(single);
          const files =
            raws.length === 0
              ? this.voice.sampleFiles()
              : raws.map((r) => this.resolve(r)).filter((f): f is string => f !== null);
          if (files.length === 0) {
            return [false, 'No audio clips found. Upload reference clips (wav/mp3/m4a/ogg/flac) and pass their paths.'];
          }
          return this.voice.trainVoice(files, optString(args, 'name', '') || undefined, optBoolean(args, 'reset', false));
        }
        default:
          return [false, `Unknown senses tool: ${name}`];
      }
    } catch (e) {
      return [false, `${name} failed: ${e instanceof Error ? e.message : String(e)}`];
    }
  }

  private resolve(rawPath: string): string | null {
    const cleaned = rawPath.trim().replace(/\\/g, '/');
    if (!cleaned) return null;
    const direct = cleaned.startsWith('/workspace/')
      ? path.join(this.workspaceDir, cleaned.slice('/workspace/'.length))
      : path.isAbsolute(cleaned)
        ? cleaned
        : path.join(this.workspaceDir, cleaned);
    const ws = path.resolve(this.workspaceDir);
    const dc = path.resolve(direct);
    if (dc.startsWith(ws + path.sep) && fs.existsSync(dc) && fs.statSync(dc).isFile()) return dc;
    const base = path.basename(cleaned);
    for (const sub of ['uploads', 'generated', 'edited', '.agents/voice/samples', '']) {
      const c = sub ? path.join(this.workspaceDir, sub, base) : path.join(this.workspaceDir, base);
      if (fs.existsSync(c) && fs.statSync(c).isFile()) return c;
    }
    return null;
  }

  private rel(f: string): string {
    try {
      return path.relative(this.workspaceDir, f).replace(/\\/g, '/');
    } catch {
      return path.basename(f);
    }
  }

  async perceiveAttachment(filePath: string, includeVisionApi = true): Promise<string> {
    try {
      const name = path.basename(filePath);
      if (ImageProcessor.isImageFile(name)) {
        return this.images.inspectImageFile(filePath, '', includeVisionApi);
      }
      if (VoiceEngine.isAudioFile(name) && !name.toLowerCase().endsWith('.mp4')) {
        const [ok, text] = await this.voice.transcribeFile(filePath);
        return ok ? `Audio transcript (\`${this.rel(filePath)}\`): "${text}"` : '';
      }
      return '';
    } catch {
      return '';
    }
  }
}
