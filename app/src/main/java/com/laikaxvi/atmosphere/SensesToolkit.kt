package com.laikaxvi.atmosphere

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * JSON-args adapter that exposes [VoiceEngine] (speak / transcribe_audio / train_voice) and
 * [ImageProcessor] (inspect_image / edit_image) as agent tools. Shared by every model backend.
 */
class SensesToolkit(private val context: Context, private val workspaceDir: File) {

    companion object {
        val SENSES_TOOL_NAMES = setOf("inspect_image", "edit_image", "speak", "transcribe_audio", "train_voice")

        /** Alias table used by every agent's tool-name canonicaliser. */
        fun canonicalAlias(name: String): String? = when (name.trim().lowercase().replace('-', '_').replace(' ', '_')) {
            "inspect_image", "analyze_image", "analyse_image", "describe_image", "view_image", "look_at_image",
            "see_image", "vision", "image_analysis", "observe_image", "read_image" -> "inspect_image"
            "edit_image", "modify_image", "photo_edit", "image_edit", "transform_image", "filter_image", "retouch_image" -> "edit_image"
            "speak", "say", "speak_aloud", "say_aloud", "voice", "talk", "tts", "text_to_speech", "read_aloud" -> "speak"
            "transcribe_audio", "transcribe", "stt", "speech_to_text", "listen", "listen_audio", "audio_to_text" -> "transcribe_audio"
            "train_voice", "learn_voice", "voice_train", "clone_voice", "voice_training", "tune_voice" -> "train_voice"
            else -> null
        }

        fun actionLabel(name: String, args: JSONObject): String {
            val base = args.optString("path").substringAfterLast('/').ifBlank { "" }
            return when (name) {
                "inspect_image" -> if (base.isNotBlank()) "Looking at $base…" else "Looking at image…"
                "edit_image" -> if (base.isNotBlank()) "Editing image $base…" else "Editing image…"
                "speak" -> "Speaking aloud…"
                "transcribe_audio" -> if (base.isNotBlank()) "Listening to $base…" else "Transcribing audio…"
                "train_voice" -> "Training voice from clips…"
                else -> "Running $name…"
            }
        }

        const val PROMPT_BULLETS = """- inspect_image(path, question?) — look at a photo/image in the workspace (including user uploads in uploads/): returns on-device vision (objects/scene labels, faces & expressions, visible text via OCR, palette, lighting, composition, camera EXIF) plus a vision-model caption when one is configured. Use it whenever an image is mentioned or attached and form your own observations.
- edit_image(path, operations | operation | filter | prompt, output_path?) — edit an existing image: resize, crop, rotate, flip, brightness, contrast, saturation, warmth, filter (grayscale/sepia/invert/vintage/vivid/noir/cool/warm), blur, sharpen, pixelate, vignette, border, text caption, draw_box, composite; or a free-form `prompt` for AI img2img when an image bridge is configured. Include the returned ![Edited image](path) in your reply.
- speak(text) — say something out loud through the phone speaker in your own trained voice (voice output, not a file).
- transcribe_audio(path) — speech-to-text for an audio file in the workspace (voice notes, uploads).
- train_voice(path | paths, name?, reset?) — learn a voice from reference audio clips: measures pitch, intonation and tempo, retunes your speaking voice, and refreshes the reference clip used by a voice-cloning endpoint."""
    }

    val images = ImageProcessor(context, workspaceDir)
    val voice: VoiceEngine get() = VoiceEngine.shared(context)

    fun toolDefinitions(): List<JSONObject> {
        fun fn(name: String, desc: String, props: JSONObject, required: List<String>) = JSONObject()
            .put("type", "function")
            .put("function", JSONObject().put("name", name).put("description", desc)
                .put("parameters", JSONObject().put("type", "object").put("properties", props).put("required", JSONArray(required))))
        fun s(d: String) = JSONObject().put("type", "string").put("description", d)
        return listOf(
            fn("inspect_image", "Look at and analyze an image file: objects, scene, faces, text (OCR), colors, lighting, composition, EXIF, optional vision-model caption.",
                JSONObject().put("path", s("Workspace path of the image, e.g. uploads/photo.jpg")).put("question", s("Optional specific thing to look for")),
                listOf("path")),
            fn("edit_image", "Edit an existing image and save a new file. Provide `operations` (array of {op:..., ...}), a single `operation`, a `filter`, or a free-form `prompt` for AI editing.",
                JSONObject().put("path", s("Source image path"))
                    .put("operations", JSONObject().put("type", "array").put("items", JSONObject().put("type", "object"))
                        .put("description", "Ordered edits, e.g. [{\"op\":\"crop\",\"aspect\":\"1:1\"},{\"op\":\"filter\",\"name\":\"vintage\"},{\"op\":\"text\",\"text\":\"DEALS\"}]"))
                    .put("operation", s("Single op name when not using operations"))
                    .put("filter", s("grayscale|sepia|invert|vintage|vivid|noir|cool|warm"))
                    .put("prompt", s("Free-form AI edit instruction (img2img)"))
                    .put("output_path", s("Optional output path")),
                listOf("path")),
            fn("speak", "Speak text aloud through the device speaker using your trained voice.",
                JSONObject().put("text", s("What to say")), listOf("text")),
            fn("transcribe_audio", "Transcribe speech in an audio file to text.",
                JSONObject().put("path", s("Workspace path of the audio file")), listOf("path")),
            fn("train_voice", "Learn a target voice from one or more reference audio clips and retune speech output.",
                JSONObject().put("path", s("One clip path"))
                    .put("paths", JSONObject().put("type", "array").put("items", JSONObject().put("type", "string")).put("description", "Several clip paths"))
                    .put("name", s("Optional voice profile name"))
                    .put("reset", JSONObject().put("type", "boolean").put("description", "Discard previously learned clips first")),
                emptyList())
        )
    }

    fun executeTool(name: String, args: JSONObject): Pair<Boolean, String> = try {
        when (name) {
            "inspect_image" -> images.inspectImageTool(args)
            "edit_image" -> images.editImageTool(args)
            "speak" -> speakTool(args)
            "transcribe_audio" -> transcribeTool(args)
            "train_voice" -> trainTool(args)
            else -> false to "Unknown senses tool: $name"
        }
    } catch (e: Exception) {
        false to "$name failed: ${e.message ?: e.javaClass.simpleName}"
    }

    private fun speakTool(args: JSONObject): Pair<Boolean, String> {
        val text = args.optString("text", args.optString("message", args.optString("content"))).trim()
        if (text.isBlank()) return false to "Missing `text` to speak."
        val ok = voice.speak(text)
        return if (ok) true to "Spoke aloud on the device speaker (${text.length} chars). No need to repeat the words verbatim in your reply."
        else false to "Nothing speakable in that text."
    }

    private fun transcribeTool(args: JSONObject): Pair<Boolean, String> {
        val raw = args.optString("path", args.optString("file", args.optString("audio_path"))).trim()
        val file = resolve(raw) ?: return false to "Audio file not found in workspace: $raw"
        val (ok, text) = voice.transcribeFile(file)
        return if (ok) true to "Transcript of ${rel(file)}: \"$text\"" else false to text
    }

    private fun trainTool(args: JSONObject): Pair<Boolean, String> {
        val raws = mutableListOf<String>()
        args.optJSONArray("paths")?.let { a -> for (i in 0 until a.length()) a.optString(i).takeIf { it.isNotBlank() }?.let(raws::add) }
        args.optString("path").takeIf { it.isNotBlank() }?.let(raws::add)
        val files = if (raws.isEmpty()) voice.sampleFiles() else raws.mapNotNull { resolve(it) }
        if (files.isEmpty()) return false to "No audio clips found. Upload reference clips (wav/mp3/m4a/ogg/flac) and pass their paths."
        return voice.trainVoice(files, args.optString("name").takeIf { it.isNotBlank() }, args.optBoolean("reset", false))
    }

    private fun resolve(rawPath: String): File? {
        val cleaned = rawPath.trim().replace('\\', '/')
        if (cleaned.isBlank()) return null
        val direct = when {
            cleaned.startsWith("/workspace/") -> File(workspaceDir, cleaned.removePrefix("/workspace/"))
            cleaned.startsWith("/") -> File(cleaned)
            else -> File(workspaceDir, cleaned)
        }
        val ws = runCatching { workspaceDir.canonicalPath }.getOrDefault(workspaceDir.absolutePath)
        val dc = runCatching { direct.canonicalPath }.getOrDefault(direct.absolutePath)
        if (dc.startsWith("$ws${File.separator}") && direct.isFile) return direct
        val base = File(cleaned).name
        for (sub in listOf("uploads", "generated", "edited", ".agents/voice/samples", "")) {
            val c = if (sub.isEmpty()) File(workspaceDir, base) else File(File(workspaceDir, sub), base)
            if (c.isFile) return c
        }
        return null
    }

    private fun rel(f: File): String = runCatching { f.relativeTo(workspaceDir).path.replace('\\', '/') }.getOrDefault(f.name)

    /**
     * Turns saved attachments into perception notes so even text-only models can "see" and "hear" them.
     * Returns an empty string when there's nothing to add.
     */
    fun perceiveAttachment(file: File, includeVisionApi: Boolean = true): String = try {
        when {
            ImageProcessor.isImageFile(file.name) -> images.inspectImageFile(file, "", includeVisionApi)
            VoiceEngine.isAudioFile(file.name) && !file.name.endsWith(".mp4", true) -> {
                val (ok, text) = voice.transcribeFile(file)
                if (ok) "Audio transcript (`${rel(file)}`): \"$text\"" else ""
            }
            else -> ""
        }
    } catch (_: Exception) { "" }
}
