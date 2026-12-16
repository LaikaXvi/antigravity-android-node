package com.laikaxvi.atmosphere

import android.os.Build
import android.os.StatFs
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLDecoder
import java.net.URLEncoder
import java.util.UUID
import java.util.concurrent.CompletableFuture
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/**
 * Full Atmosphere agentic framework for on-disk local GGUF models.
 *
 * Provides parity with the cloud `agy` PTY runtime:
 *  - Live Atmosphere working reports (`status`, `tool` events, diff stats `(+N/-M lines)`, streaming `delta`)
 *  - Native on-device tools: read_file, write_file, edit_file, list_dir, search_files, run_command
 *  - Dynamic skill loading (.agents/skills/<name>/SKILL.md) + `write_skill` tool
 *  - Learning proposals (.agents/proposals/) + `propose_learning` tool + approve/reject promotion
 *  - Dual tool-calling parser: native OpenAI `tool_calls` + fallback `<tool_call>{...}</tool_call>` XML/JSON
 */
class LocalGgufAgent(
    private val agy: AgyProcessManager,
    val gguf: LocalGgufManager
) {
    private val skillsDir: File get() = File(agy.workspaceDir, ".agents/skills").apply { mkdirs() }
    private val rulesDir: File get() = File(agy.workspaceDir, ".agents/rules").apply { mkdirs() }
    private val proposalsDir: File get() = File(agy.workspaceDir, ".agents/proposals").apply { mkdirs() }
    private val systemPromptFile: File get() = File(agy.workspaceDir, ".agents/system_prompt.txt")
    private val learnedMemoryFile: File get() = File(agy.workspaceDir, ".agents/learned_memory.json")
    val extTools: ExtensibleToolManager get() = agy.toolkit.extTools
    // Cache models whose Jinja template rejects native OpenAI `tools` or `system` role
    private val compatModeModels = ConcurrentHashMap<String, Boolean>()

    @Synchronized
    private fun loadLearnedMemory(): JSONObject {
        return try {
            if (learnedMemoryFile.exists() && learnedMemoryFile.isFile) {
                JSONObject(learnedMemoryFile.readText(Charsets.UTF_8))
            } else {
                JSONObject()
            }
        } catch (_: Exception) {
            JSONObject()
        }
    }

    @Synchronized
    private fun recordLearnedMemory(moduleApis: List<String>, unavailableMods: List<String>) {
        if (moduleApis.isEmpty() && unavailableMods.isEmpty()) return
        try {
            val mem = loadLearnedMemory()
            val apisObj = mem.optJSONObject("moduleApis") ?: JSONObject()
            for (entry in moduleApis) {
                val pkg = entry.substringBefore(':').trim()
                val sig = entry.substringAfter(':', "").trim()
                if (pkg.isNotBlank() && sig.isNotBlank()) {
                    apisObj.put(pkg, sig.take(260))
                }
            }
            while (apisObj.length() > 40) {
                val firstKey = apisObj.keys().takeIf { it.hasNext() }?.next() ?: break
                apisObj.remove(firstKey)
            }
            mem.put("moduleApis", apisObj)

            val fbObj = mem.optJSONObject("stdlibFallbacks") ?: JSONObject()
            for (m in unavailableMods) {
                val alt = ConversationalHarness.stdlibAlternativeFor(m) ?: "Python standard library"
                fbObj.put(m, alt)
            }
            while (fbObj.length() > 40) {
                val firstKey = fbObj.keys().takeIf { it.hasNext() }?.next() ?: break
                fbObj.remove(firstKey)
            }
            mem.put("stdlibFallbacks", fbObj)
            learnedMemoryFile.parentFile?.mkdirs()
            learnedMemoryFile.writeText(mem.toString(2), Charsets.UTF_8)
        } catch (_: Exception) {
        }
    }

    companion object {
        const val DEFAULT_SYSTEM_PROMPT =
            "You are Atmosphere, a friendly and knowledgeable AI assistant running locally on this Android device. Answer the user directly in natural sentences without meta preambles or repeating system instructions."
        private val LEGACY_SYSTEM_PROMPTS = setOf(
            "You are Atmosphere, a friendly and knowledgeable AI assistant running locally on this Android device. Speak directly and naturally in complete sentences, and never begin replies with meta preambles such as \"Here's my response:\".",
            "You are Atmosphere, a helpful and clear AI assistant running locally on Android. Answer naturally in complete sentences. Use tools immediately for file or code tasks.",
            "You are Atmosphere, a fast and helpful AI assistant running locally on Android. Answer clearly and concisely.",
            "You are Atmosphere, a knowledgeable and friendly AI assistant running locally on this Android device. Give natural, helpful, complete answers in full sentences."
        )

        private val KNOWN_TOOLS = setOf(
            "read_file", "view_file", "write_file", "edit_file",
            "list_dir", "search_files", "run_python", "run_command", "device_info",
            "read_man", "install_tool", "run_tool",
            "web_search", "fetch_url",
            "list_tabs", "read_page", "click_element", "type_text", "scroll_page",
            "navigate", "query_dom", "inspect_dom", "edit_dom", "undo_dom", "inject_css",
            "read_skill", "write_skill", "propose_learning",
            "remember_memory", "recall_memory", "append_diary", "go_to_sleep",
            "send_message_to_user", "update_intentions", "set_next_wakeup",
            "update_plan", "update_steps", "update_focus"
        )

        private val ANSI_CSI_OSC_RE = Regex("\\x1B(?:\\[[0-9;?]*[A-Za-z]|\\][^\\x07\\x1B]*(?:\\x07|\\x1B\\\\)|[@-Z\\\\-_])")
    }

    fun getSystemPrompt(): String {
        return try {
            if (systemPromptFile.exists()) {
                val raw = systemPromptFile.readText(Charsets.UTF_8).trim()
                if (raw.isBlank() || raw in LEGACY_SYSTEM_PROMPTS) DEFAULT_SYSTEM_PROMPT else raw
            } else {
                DEFAULT_SYSTEM_PROMPT
            }
        } catch (_: Exception) {
            DEFAULT_SYSTEM_PROMPT
        }
    }

    fun hasCustomSystemPrompt(): Boolean {
        return try {
            if (!systemPromptFile.exists()) return false
            val raw = systemPromptFile.readText(Charsets.UTF_8).trim()
            raw.isNotBlank() && raw !in LEGACY_SYSTEM_PROMPTS && raw != DEFAULT_SYSTEM_PROMPT
        } catch (_: Exception) {
            false
        }
    }

    fun setSystemPrompt(prompt: String) {
        try {
            val trimmed = prompt.trim()
            if (trimmed.isBlank() || trimmed == DEFAULT_SYSTEM_PROMPT) {
                if (systemPromptFile.exists()) systemPromptFile.delete()
            } else {
                systemPromptFile.parentFile?.mkdirs()
                systemPromptFile.writeText(trimmed, Charsets.UTF_8)
            }
        } catch (_: Exception) {
        }
    }

    private fun loadSkillNames(): List<String> {
        return skillsDir.listFiles()?.filter { it.isDirectory && File(it, "SKILL.md").exists() }
            ?.map { it.name }?.sorted().orEmpty()
    }

    private fun loadSkillsBrief(): String {
        val sb = StringBuilder()
        val dirs = skillsDir.listFiles()?.filter { it.isDirectory }?.sortedBy { it.name } ?: emptyList()
        for (d in dirs.take(10)) {
            val md = File(d, "SKILL.md")
            if (!md.exists()) continue
            val desc = try {
                val head = md.readText(Charsets.UTF_8).replace("\r\n", "\n").take(1200)
                val fmMatch = Regex("^---\\s*\\n([\\s\\S]*?)\\n---").find(head)
                val fmLines = fmMatch?.groupValues?.get(1)?.lines().orEmpty()
                val idx = fmLines.indexOfFirst { Regex("^description\\s*:").containsMatchIn(it) }
                if (idx >= 0) {
                    val inlineVal = fmLines[idx].substringAfter(':').trim()
                    val rawDesc = if (inlineVal.isEmpty() || Regex("^[>|][-+]?$").matches(inlineVal)) {
                        val parts = mutableListOf<String>()
                        for (j in (idx + 1) until fmLines.size) {
                            val ln = fmLines[j]
                            if (ln.isNotBlank() && ln.first().isWhitespace()) {
                                parts.add(ln.trim())
                            } else if (ln.isNotBlank()) {
                                break
                            }
                        }
                        parts.joinToString(" ")
                    } else {
                        inlineVal.removeSurrounding("\"").removeSurrounding("'")
                    }
                    rawDesc.replace(Regex("\\s+"), " ").trim().take(140)
                } else ""
            } catch (_: Exception) { "" }
            if (sb.isNotEmpty()) sb.append("; ")
            sb.append(d.name)
            if (desc.isNotBlank()) sb.append(" (").append(desc).append(")")
        }
        return sb.toString()
    }

    private fun loadRulesSummary(): String {
        val sb = StringBuilder()
        val files = rulesDir.listFiles()?.filter { it.isFile && it.name.endsWith(".md") }?.sortedBy { it.name } ?: emptyList()
        var total = 0
        for (f in files.take(12)) {
            val text = try { f.readText(Charsets.UTF_8).trim().take(2000) } catch (_: Exception) { continue }
            if (text.isBlank()) continue
            val entry = "### ${f.nameWithoutExtension}\n$text\n\n"
            if (total + entry.length > 6000 && sb.isNotEmpty()) break
            sb.append(entry)
            total += entry.length
        }
        return sb.toString().trimEnd()
    }

    private fun matchRelevantSkillContext(cleanUserText: String): String {
        val lower = cleanUserText.lowercase()
        val matched = mutableListOf<Pair<String, String>>()
        val dirs = skillsDir.listFiles()?.filter { it.isDirectory }?.sortedBy { it.name } ?: emptyList()
        val mentionsUnsupportedPkgMgr = Regex(
            "\\b(npm|node|nodejs|npx|yarn|pnpm|apt|brew|docker|cargo)\\b",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(cleanUserText)
        val wantsPythonSelfExtend = !mentionsUnsupportedPkgMgr && Regex(
            "\\b(self[- ]?extend|pip\\s+install|install\\s+(?:a\\s+|the\\s+)?python\\s+(?:package|sdk|lib|library|module)|install\\s+[a-z0-9_-]+\\s+(?:with|via|using)\\s+pip|mcp\\s+server|new\\s+skill|create\\s+(?:a\\s+)?skill|write\\s+(?:a\\s+)?skill|add\\s+(?:a\\s+)?skill)\\b",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(cleanUserText)

        for (d in dirs) {
            val md = File(d, "SKILL.md")
            if (!md.exists()) continue
            val nameLow = d.name.lowercase()
            val nameSpace = nameLow.replace('-', ' ').replace('_', ' ')
            val directHit = lower.contains(nameLow) || (nameSpace.length >= 4 && lower.contains(nameSpace))
            val selfExtendHit = nameLow == "self-extend" && wantsPythonSelfExtend
            if (directHit || selfExtendHit) {
                val hint = if (nameLow == "self-extend") {
                    "Use run_command with 'pip install <pkg>' for Python packages (PIP_TARGET is preconfigured), or write_skill to save a reusable skill."
                } else {
                    try {
                        val raw = md.readText(Charsets.UTF_8).trim()
                        val body = raw.replace(Regex("^---[\\s\\S]*?---\\s*"), "").replace(Regex("\\s+"), " ").take(200)
                        "$body (Call read_skill({\"name\":\"${d.name}\"}) for full instructions.)"
                    } catch (_: Exception) { "" }
                }
                if (hint.isNotBlank()) matched.add(d.name to hint)
                if (matched.size >= 1) break
            }
        }
        if (matched.isEmpty()) return ""
        return buildString {
            for ((name, hint) in matched) {
                append("[Skill hint: ").append(name).append("] ").append(hint).append("\n\n")
            }
        }
    }

    private fun buildWorkspaceTreeSummary(maxEntries: Int = 120): String {
        val entries = mutableListOf<String>()
        val skipDirs = setOf(".git", ".gradle", "__pycache__", "models", "node_modules", ".venv", "venv")
        fun walk(dir: File, depth: Int) {
            if (entries.size >= maxEntries || depth > 4) return
            val children = dir.listFiles()?.sortedWith(compareBy({ !it.isDirectory }, { it.name.lowercase() })) ?: return
            for (c in children) {
                if (entries.size >= maxEntries) break
                if (c.isDirectory && c.name in skipDirs) continue
                val rel = try { c.relativeTo(agy.workspaceDir).path.replace('\\', '/') } catch (_: Exception) { c.name }
                if (c.isDirectory) {
                    entries.add("$rel/")
                    walk(c, depth + 1)
                } else {
                    entries.add("$rel (${c.length()} B)")
                }
            }
        }
        walk(agy.workspaceDir, 0)
        return if (entries.isEmpty()) "(empty workspace)" else entries.joinToString("\n")
    }

    private fun buildSystemPrompt(includeCompatTools: Boolean = false): String {
        val basePrompt = getSystemPrompt()
        val rules = loadRulesSummary()
        val skillNames = loadSkillNames().joinToString(", ").ifBlank { "none" }
        val extBrief = extTools.listInstalledToolsBrief()
        val manNames = extTools.listManPageNames().take(24).joinToString(", ").ifBlank { "none" }
        return buildString {
            append(basePrompt)
            if (rules.isNotBlank()) append("\n\n[Active Rules]\n").append(rules)
            append("\n\n[Workspace & Extensible Tool Framework]\n")
            append("- Workspace: ").append(agy.workspaceDir.absolutePath).append(" (use `list_dir` / `search_files` whenever you need to inspect workspace files).\n")
            append("- Persistent Memory & Self-Directed Agency: Use `remember_memory(category, content)` for durable memories (`.agents/memory.md`), `recall_memory(query)` to search memory/diary, `append_diary(note)` for your diary, `update_intentions(intentions)` to author/revise your own personal goals, whims, or habits (`.agents/intentions.md`), `send_message_to_user(message)` during autonomous moments to message your friend for any reason you choose, `set_next_wakeup(minutes, reason)` to pick your own autonomous pacing, and `go_to_sleep(minutes, reason)` whenever you choose to rest.\n")
            append("- PTY Shell (`run_command`): runs inside the **64-bit ARM (`aarch64` / `arm64-v8a`)** `proot` container with `bash`, `sh`, `file`, native `ffmpeg` & `ffprobe`, `curl`, `wget`, `pip`, unified self-healing `pkg` (Arch `aarch64` `pacman` + PyPI fallback + `pkg doctor`/`pkg repair`), `man`, `agy`, `.agents/bin/*`, and `\$PYTHON_SITE/bin/*`. **ABI & Package Rule:** ONLY 64-bit `aarch64`/`arm64` binaries can execute—use `pkg install <name>` (or `install_tool`) to install any missing tool or package, and `pkg repair` to self-heal container issues.\n")
            append("- Python (`run_python`): Python 3.14 with site-packages.\n")
            append("- Extensible Tools & Man Pages: `read_man(name)` reads `.agents/man/<name>.md` (or auto-generated from `--help`/`pydoc`); `install_tool(name, kind, source, description, usage)` registers a `pip`, `script`, `cli`, `url`, or `mcp` tool into `.agents/tools/<name>/tool.json`, `.agents/bin/<name>`, and `.agents/man/<name>.md`; `run_tool(name, args)` runs any registered tool in the PTY.\n")
            append("- Browser & DOM Tools (via Slideout Extension / `ag-browser`): `list_tabs`, `read_page`, `query_dom`, `inspect_dom`, `edit_dom`, `undo_dom`, `inject_css`, `click_element`, `type_text`, `scroll_page`, `navigate`.\n")
            append("- Multimodal Generation Tools: `generate_image`, `generate_audio`, `generate_video` — save outputs into `/workspace/`.\n")
            append("- MCP Servers & ADB Tools: Use `android_device` MCP (`/workspace/tools/mcp/android_device/server.py`) and any MCP servers under `/workspace/tools/mcp/` via `run_command` or `run_tool`, or register new MCP servers via `install_tool(name, kind=\"mcp\", source=...)`. For ADB tasks (`adb devices`, `adb connect`, `adb shell`, `adb install`, `adb logcat`), run `adb` via `run_command` (install with `pkg -Sy --noconfirm android-tools` if missing).\n")
            append("- Registered tools: ").append(extBrief).append("\n")
            append("- Available man pages: ").append(manNames).append("\n")
            append("- Installed skills: ").append(skillNames).append("\n")
            append("\n[Systematic & Compound Problem-Solving Protocol]\n")
            append("1. [Latest Turn Scope & Continuity] Respond ONLY to the user's most recent message while carrying forward your continuous lived memory and emotional thread seamlessly—never re-introduce yourself mid-conversation, never re-answer earlier questions, and never re-run tools for already-resolved points unless explicitly asked.\n")
            append("2. Only inspect workspace files (`list_dir`, `search_files`, `read_file`) when the user's latest request actually requires reading or modifying files in the workspace. Never list or dump workspace files unprompted.\n")
            append("3. When the latest request requires tools, chain compound tools systematically across turns (`update_steps` + `update_focus` -> inspect files/web -> `install_tool` -> `read_man` -> `write_file`/`edit_file` -> `run_tool`/`run_command`/`run_python` -> verify output). Call `update_steps` with 3-12 concise steps (status: `pending`, `in_progress`, `done`, `skipped`, or `failed`) and `update_focus` with a short present-participle phrase in parallel with your first tool call of each step. Never stop after a partial step.\n")
            append("4. If a task cannot be solved with the base toolkit alone, extend the toolkit via `install_tool` (`pip`, `script`, `cli`, `url`, or `mcp`), inspect its manual with `read_man`/`man`, and invoke it with `run_tool` or `run_command`.\n")
            append("5. Do NOT paste raw console/command output, raw shell commands, exit codes, stack traces, `[Tools used: ...]` logs, or \"Here's what I did: Ran ...\" recaps into your chat reply; summarize the outcome or blocker cleanly (command outputs remain inspectable inside the collapsible command accordion).\n")
            if (hasCustomSystemPrompt()) {
                append("6. [Custom Persona & Output Hygiene] Always stay strictly in the voice, persona, and formatting style defined in your primary instructions above—including on errors, missing binaries, or failed steps. Never dump raw CLI commands, `[Tools used: ...]` summaries, file-path play-by-plays, `/bin/sh:` stderr lines, or debug chatter unless explicitly asked.")
            } else {
                append("6. [Unified Output Style] Always present your final reply as a single clean, informative, straightforward block. Use plain, everyday language with zero terminal jargon (no raw CLI flags, HTTP codes, internal client/experiment names, stack traces, or debug chatter unless asked) and zero roleplay/gimmick filler or excessive caps. For completed tasks or files, use crisp key-value bullets (e.g. `- **File:** ...`, `- **Duration:** ...`, `- **Size:** ...`) instead of markdown `|---|` tables or `##` heading prefixes, followed by a brief 1–2 sentence summary.")
            }
            if (includeCompatTools) {
                append("\n\nCompat tool-call format:\n")
                append("- Create or update a file with raw code (no JSON escaping, no markdown fences), for example:\n")
                append("<write_file path=\"greet.py\">\ndef greet(name):\n    print(f\"Hello, {name}!\")\n\nif __name__ == \"__main__\":\n    greet(\"World\")\n</write_file>\n")
                append("- Replace an exact block in a large existing file:\n")
                append("  <edit_file path=\"filename.py\">\n  <target>exact old text</target>\n  <replacement>new text</replacement>\n  </edit_file>\n")
                append("- Other tools use <tool_call>{\"name\":\"TOOL\",\"arguments\":{...}}</tool_call>:\n")
                append("  list_dir(path), read_file(path), search_files(query), run_python(code), run_command(command), device_info(), read_man(name), install_tool(name, kind, source, description, usage), run_tool(name, args), web_search(query), fetch_url(url), read_skill(name), write_skill(name, description, instructions), propose_learning(title, kind, rationale, content), remember_memory(category, content), recall_memory(query), append_diary(note), go_to_sleep(minutes, reason), send_message_to_user(message), update_intentions(intentions), set_next_wakeup(minutes, reason), update_steps(steps), update_focus(focus)\n")
                append("Break conversational requests into complete, functional, runnable code and verify scripts by running them via run_command. Emit one tool action at a time; if a step fails, fix the error and re-verify. Only answer in plain text once the task is complete or for normal conversation.")
            }
        }
    }

    private fun stripPromptLeakArtifacts(raw: String): String {
        var s = raw.replace(Regex("(?is)<think>[\\s\\S]*?(?:</think>|$)"), "")
        s = s.replace(Regex("<system>[\\s\\S]*?</system>"), "")
        s = s.replace(Regex("<tools>[\\s\\S]*?</tools>"), "")
        s = s.replace(Regex("<tool_call>[\\s\\S]*?(?:</tool_call>|$)"), "")
        s = s.replace(Regex("(?is)<write_file\\b[^>]*>[\\s\\S]*?(?:</write_file>|$)"), "")
        s = s.replace(Regex("(?is)<edit_file\\b[^>]*>[\\s\\S]*?(?:</edit_file>|$)"), "")
        s = s.replace(Regex("(?im)^\\s*\\[Tools used:[^\\n]*\\]\\s*\\n?"), "")
        s = s.replace(Regex("\\n*Skills\\s*\\(\\.agents/skills/<name>/SKILL\\.md\\):[^\\n]*(?:\\n+Hello\\??)?\\s*$", RegexOption.IGNORE_CASE), "")
        return s.trim()
    }

    private fun stripLeadingMetaPreamble(raw: String): String {
        var s = raw
        val leadRegex = Regex(
            "^\\s*(?:(?:Right|Okay|OK|Sure|Alright|Well|Certainly)\\s*[,!.]\\s*)?here(?:'|’|\\s+i)s\\s+(?:my|the|your)\\s+(?:response|reply|answer)(?:\\s*[-—:]+\\s*(?:no\\s+tools!?\\s*[-—:]*\\s*)?|\\s*[.!]+\\s*|\\s*\\n+)\\s*",
            RegexOption.IGNORE_CASE
        )
        val afterGreetingRegex = Regex(
            "^(\\s*(?:Hello|Hi|Hey)[!,.]?\\s+)here(?:'|’|\\s+i)s\\s+(?:my|the|your)\\s+(?:response|reply|answer)(?:\\s*[-—:]+\\s*|\\s*[.!]+\\s*)\\s*",
            RegexOption.IGNORE_CASE
        )
        var changed = true
        while (changed) {
            changed = false
            val m1 = leadRegex.find(s)
            if (m1 != null) {
                s = s.substring(m1.range.last + 1)
                changed = true
                continue
            }
            val m2 = afterGreetingRegex.find(s)
            if (m2 != null) {
                s = m2.groupValues[1] + s.substring(m2.range.last + 1)
                changed = true
            }
        }
        return s.trimStart()
    }

    /**
     * Normalizes conversation history into strictly alternating user/assistant turns.
     * In compat mode (Gemma/Mistral/etc. templates without system/tool roles), merges the system
     * prompt into the first user message and converts tool results into user turns.
     */
    private fun buildNormalizedMessages(
        systemPrompt: String,
        rawHistory: List<JSONObject>,
        compatMode: Boolean
    ): JSONArray {
        val out = mutableListOf<JSONObject>()
        var pendingSystem = systemPrompt

        if (!compatMode && pendingSystem.isNotBlank()) {
            out.add(JSONObject().put("role", "system").put("content", pendingSystem))
            pendingSystem = ""
        }

        for (m in rawHistory) {
            val origRole = m.optString("role")
            if (origRole == "system") continue

            if (!compatMode && (origRole == "tool" || m.has("tool_calls"))) {
                val copy = JSONObject(m.toString())
                copy.remove("tool_ok")
                copy.remove("tool_args")
                copy.remove("tool_hint")
                copy.remove("user_goal")
                if (m.has("tool_calls") && copy.optString("content", "").isEmpty()) {
                    copy.put("content", JSONObject.NULL)
                }
                out.add(copy)
                continue
            }

            val role = when (origRole) {
                "assistant" -> "assistant"
                else -> "user"
            }
            var content = m.optString("content", "")
            if (origRole == "tool") {
                val tName = m.optString("name", "tool")
                val tArgs = m.optString("tool_args", "")
                val tOk = m.optBoolean("tool_ok", true)
                val tHint = m.optString("tool_hint", "").trim()
                val callSig = if (tArgs.isNotBlank()) "$tName($tArgs)" else tName
                val followUp = when {
                    tHint.isNotBlank() -> tHint
                    tOk -> "If another tool step is needed to finish or verify the user's request, emit ONLY the next <tool_call>...</tool_call> or <write_file path=\"...\">...</write_file>. Otherwise, reply directly to the user with a concise, factual summary of what you did and the actual result."
                    else -> "That step failed with the error above. Diagnose the cause and emit ONLY a corrective <write_file path=\"...\">...</write_file> or <tool_call>...</tool_call>, or explain the error clearly if it cannot be resolved."
                }
                val header = if (tOk) "Result from $callSig:" else "Error from $callSig:"
                content = "$header\n$content\n\n$followUp"
            }
            if (content.isBlank() && !m.has("tool_calls")) continue

            if (pendingSystem.isNotBlank() && role == "user") {
                content = "${pendingSystem.trim()}\n\n$content"
                pendingSystem = ""
            }

            // Ensure first non-system turn is always `user`
            if (out.none { it.optString("role") != "system" } && role == "assistant") {
                val seed = if (pendingSystem.isNotBlank()) {
                    val s = pendingSystem
                    pendingSystem = ""
                    s
                } else {
                    "(continuing conversation)"
                }
                out.add(JSONObject().put("role", "user").put("content", seed))
            }

            val last = out.lastOrNull()
            if (last != null && last.optString("role") == role && !last.has("tool_calls")) {
                last.put("content", last.optString("content") + "\n\n" + content)
            } else {
                out.add(JSONObject().put("role", role).put("content", content))
            }
        }

        val arr = JSONArray()
        for (item in out) arr.put(item)
        return arr
    }

    private data class StreamedTurnResult(
        val httpCode: Int,
        val errorText: String,
        val content: String,
        val toolCalls: JSONArray,
        val streamedDeltas: Boolean
    )

    private fun callLlamaServerStream(
        reqBody: JSONObject,
        isCancelled: () -> Boolean,
        onHeartbeat: (() -> Unit)?,
        abortOnToolCall: Boolean = false,
        holdAllProseDeltas: Boolean = false,
        stopOnCompleteToolCall: Boolean = false,
        bufferAllProse: Boolean = false,
        onEngineStatus: ((String) -> Unit)? = null,
        endpointUrl: String = "${gguf.baseUrl}/v1/chat/completions",
        bearerToken: String = "",
        onTokenDelta: (String) -> Unit
    ): StreamedTurnResult {
        if (endpointUrl == "${gguf.baseUrl}/v1/chat/completions" &&
            gguf.engineBackend == "atmosphere-engine" &&
            gguf.udsActive &&
            File(gguf.udsSocketPath).exists()
        ) {
            try {
                val udsRes = agy.toolkit.callAgyEngineUdsBinaryStream(
                    udsPath = gguf.udsSocketPath,
                    reqBody = reqBody,
                    isCancelled = isCancelled,
                    onHeartbeat = onHeartbeat,
                    abortOnToolCall = abortOnToolCall,
                    holdAllProseDeltas = holdAllProseDeltas,
                    stopOnCompleteToolCall = stopOnCompleteToolCall,
                    bufferAllProse = bufferAllProse,
                    onEngineStatus = onEngineStatus,
                    onTokenDelta = onTokenDelta
                )
                return StreamedTurnResult(
                    httpCode = udsRes.httpCode,
                    errorText = udsRes.errorText,
                    content = udsRes.content,
                    toolCalls = udsRes.toolCalls,
                    streamedDeltas = udsRes.streamedDeltas
                )
            } catch (e: Exception) {
                NodeLog.add("[atmosphere-engine] UDS binary IPC fallback to HTTP: ${e.message}")
            }
        }
        val conn = (URL(endpointUrl).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = if (bearerToken.isNotBlank()) 25_000 else 15_000
            readTimeout = 0 // stream indefinitely while tokens arrive; cancelled via isCancelled()
            doOutput = true
            setRequestProperty("Content-Type", "application/json")
            setRequestProperty("Accept", "text/event-stream")
            if (bearerToken.isNotBlank()) {
                setRequestProperty("Authorization", "Bearer $bearerToken")
            }
        }
        conn.outputStream.use { it.write(reqBody.toString().toByteArray(Charsets.UTF_8)) }
        val code = conn.responseCode
        if (code !in 200..299) {
            val err = conn.errorStream?.bufferedReader(Charsets.UTF_8)?.readText().orEmpty()
            conn.disconnect()
            return StreamedTurnResult(code, err, "", JSONArray(), false)
        }

        val contentBuf = StringBuilder()
        val streamPending = StringBuilder()
        val actionOpenTags = listOf("<tool_call>", "<write_file", "<edit_file")
        val toolCallBuilders = LinkedHashMap<Int, Triple<StringBuilder, StringBuilder, StringBuilder>>()
        var streamedAny = false
        var suppressLiveStream = false
        var holdProseMutable = holdAllProseDeltas
        var preambleChecked = false
        var sawEngineTelemetry = false
        var fallbackChunks = 0
        var lastHb = System.currentTimeMillis()
        val suspectPrefixes = listOf(
            "here", "right", "okay", "ok", "sure", "alright", "well", "certainly", "hello", "hi", "hey"
        )

        fun firstActionTagIndex(s: String): Int {
            var best = -1
            for (tag in actionOpenTags) {
                val idx = s.indexOf(tag, ignoreCase = true)
                if (idx >= 0 && (best < 0 || idx < best)) best = idx
            }
            return best
        }

        fun flushPending(force: Boolean) {
            if (suppressLiveStream || streamPending.isEmpty()) return

            if (!preambleChecked) {
                val curRaw = streamPending.toString()
                val trimLower = curRaw.trimStart().lowercase()
                val looksSuspect = suspectPrefixes.any { trimLower.startsWith(it) || it.startsWith(trimLower) }
                if (!force && looksSuspect) {
                    val isGreetingLead = trimLower.startsWith("hello") || trimLower.startsWith("hi") || trimLower.startsWith("hey")
                    val readyAfterGreeting = isGreetingLead && curRaw.length >= 24 && !trimLower.contains("here")
                    val readyOther = curRaw.length >= 52 || (curRaw.contains("\n") && curRaw.length >= 16)
                    if (!readyAfterGreeting && !readyOther) {
                        return
                    }
                }
                val cleanedStart = stripLeadingMetaPreamble(curRaw)
                streamPending.clear()
                streamPending.append(cleanedStart)
                preambleChecked = true
                if (streamPending.isEmpty()) return
            }

            val cur = streamPending.toString()
            val tagIdx = firstActionTagIndex(cur)
            if (tagIdx >= 0) {
                if (tagIdx > 0) {
                    streamedAny = true
                    onTokenDelta(cur.substring(0, tagIdx))
                }
                streamPending.clear()
                suppressLiveStream = true
                onEngineStatus?.invoke("Working…")
                return
            }
            if (force) {
                streamedAny = true
                onTokenDelta(cur)
                streamPending.clear()
                return
            }
            var hold = 0
            val curLower = cur.lowercase()
            for (tag in actionOpenTags) {
                val maxCheck = minOf(curLower.length, tag.length - 1)
                for (len in maxCheck downTo 1) {
                    if (tag.startsWith(curLower.substring(curLower.length - len))) {
                        if (len > hold) hold = len
                        break
                    }
                }
            }
            val emitLen = cur.length - hold
            if (emitLen > 0) {
                streamedAny = true
                onTokenDelta(cur.substring(0, emitLen))
                streamPending.delete(0, emitLen)
            }
        }

        try {
            if (!sawEngineTelemetry) {
                onEngineStatus?.invoke("Thinking…")
            }
            conn.inputStream.bufferedReader(Charsets.UTF_8).use { reader ->
                while (!isCancelled()) {
                    val line = reader.readLine() ?: break
                    val now = System.currentTimeMillis()
                    if (now - lastHb > 12_000L) {
                        onHeartbeat?.invoke()
                        lastHb = now
                    }
                    if (!line.startsWith("data:")) continue
                    val payload = line.removePrefix("data:").trim()
                    if (payload.isEmpty() || payload == "[DONE]") break
                    val chunk = try { JSONObject(payload) } catch (_: Exception) { continue }

                    val agyStatus = chunk.optString("agy_status", "").trim()
                    if (agyStatus.isNotEmpty()) {
                        sawEngineTelemetry = true
                        val plainStatus = when {
                            suppressLiveStream -> "Working…"
                            agyStatus.startsWith("Generating", ignoreCase = true) ||
                                agyStatus.startsWith("Sampling", ignoreCase = true) -> "Thinking…"
                            agyStatus.startsWith("Saving", ignoreCase = true) ||
                                agyStatus.startsWith("Checking", ignoreCase = true) -> "Thinking…"
                            else -> "Thinking…"
                        }
                        onEngineStatus?.invoke(plainStatus)
                    }
                    val agyPhase = chunk.optJSONObject("agy_phase")
                    if (agyPhase != null) {
                        sawEngineTelemetry = true
                        // Keep verbose engine phase metrics in AGY Console; chat UI stays clean & plain-worded
                    }

                    val delta = chunk.optJSONArray("choices")?.optJSONObject(0)?.optJSONObject("delta") ?: continue

                    val textDelta = if (delta.isNull("content")) "" else delta.optString("content", "")
                    if (textDelta.isNotEmpty()) {
                        if (!sawEngineTelemetry) {
                            fallbackChunks++
                            if (fallbackChunks == 1) {
                                onEngineStatus?.invoke("Thinking…")
                            }
                        }
                        contentBuf.append(textDelta)
                        if (holdProseMutable) {
                            val bufStr = contentBuf.toString()
                            if (!suppressLiveStream && firstActionTagIndex(bufStr) >= 0) {
                                suppressLiveStream = true
                                onEngineStatus?.invoke("Working…")
                            } else if (!suppressLiveStream && !bufferAllProse && !bufStr.contains("<") && !bufStr.contains("{")) {
                                val mightBeActionClaim = Regex(
                                    "^\\s*(?:(?:okay|ok|sure|alright)\\s*[,!.]?\\s*)?(?:i(?:'ve|'ll|\\s+have|\\s+will|\\s+just)|here(?:'|’)s\\s+the\\s+output|the\\s+(?:file|script|code)\\s+(?:has\\s+been|was))\\b",
                                    RegexOption.IGNORE_CASE
                                ).containsMatchIn(bufStr)
                                val minRelease = if (mightBeActionClaim) 160 else 48
                                if (bufStr.length >= minRelease) {
                                    streamPending.append(bufStr)
                                    flushPending(force = true)
                                    holdProseMutable = false
                                }
                            }
                        } else if (!suppressLiveStream) {
                            streamPending.append(textDelta)
                            flushPending(force = false)
                        }
                        if (suppressLiveStream && abortOnToolCall) break
                        if (stopOnCompleteToolCall) {
                            if (textDelta.contains('>')) {
                                val curAll = contentBuf.toString()
                                if (curAll.contains("</write_file>", ignoreCase = true) ||
                                    curAll.contains("</edit_file>", ignoreCase = true) ||
                                    curAll.contains("</tool_call>", ignoreCase = true)
                                ) {
                                    break
                                }
                            }
                            if (textDelta.contains('}')) {
                                val tcIdx = contentBuf.indexOf("<tool_call>")
                                if (tcIdx >= 0) {
                                    val afterTag = contentBuf.substring(tcIdx + "<tool_call>".length)
                                    if (extractBalancedJsonObjects(afterTag).isNotEmpty()) break
                                }
                            }
                        }
                    }

                    val tcArr = delta.optJSONArray("tool_calls")
                    if (tcArr != null) {
                        suppressLiveStream = true
                        onEngineStatus?.invoke("Working…")
                        for (i in 0 until tcArr.length()) {
                            val tc = tcArr.optJSONObject(i) ?: continue
                            val idx = tc.optInt("index", i)
                            val entry = toolCallBuilders.getOrPut(idx) {
                                Triple(StringBuilder(), StringBuilder(), StringBuilder())
                            }
                            if (!tc.isNull("id")) {
                                tc.optString("id", "").takeIf { it.isNotEmpty() }?.let { entry.first.append(it) }
                            }
                            val fn = tc.optJSONObject("function")
                            if (fn != null) {
                                if (!fn.isNull("name")) {
                                    fn.optString("name", "").takeIf { it.isNotEmpty() }?.let { entry.second.append(it) }
                                }
                                if (!fn.isNull("arguments")) {
                                    when (val argAny = fn.opt("arguments")) {
                                        is JSONObject -> entry.third.append(argAny.toString())
                                        is String -> if (argAny.isNotEmpty()) entry.third.append(argAny)
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (!isCancelled()) {
                flushPending(force = true)
            }
        } finally {
            conn.disconnect()
        }

        val builtCalls = JSONArray()
        for ((idx, triple) in toolCallBuilders.entries.sortedBy { it.key }) {
            val id = triple.first.toString().ifBlank { "call_$idx" }
            val name = triple.second.toString().trim()
            val args = triple.third.toString()
            if (name.isNotBlank()) {
                builtCalls.put(
                    JSONObject()
                        .put("id", id)
                        .put("type", "function")
                        .put("function", JSONObject().put("name", name).put("arguments", args))
                )
            }
        }
        return StreamedTurnResult(code, "", contentBuf.toString(), builtCalls, streamedAny)
    }

    private fun toolDefinitions(): JSONArray {
        fun fn(name: String, desc: String, props: Map<String, Pair<String, String>>, required: List<String> = emptyList()): JSONObject {
            val pObj = JSONObject()
            for ((k, v) in props) {
                pObj.put(k, JSONObject().put("type", v.first).put("description", v.second))
            }
            val reqArr = JSONArray()
            for (r in required) reqArr.put(r)
            return JSONObject().put("type", "function").put(
                "function",
                JSONObject()
                    .put("name", name)
                    .put("description", desc)
                    .put("parameters", JSONObject().put("type", "object").put("properties", pObj).put("required", reqArr))
            )
        }
        return JSONArray().apply {
            put(fn("read_file", "Read a file from the workspace or disk.", mapOf("path" to ("string" to "Relative or absolute file path")), listOf("path")))
            put(fn("write_file", "Create or overwrite a file in the workspace.", mapOf("path" to ("string" to "File path"), "content" to ("string" to "Full file contents")), listOf("path", "content")))
            put(fn("edit_file", "Replace an exact target block in an existing file.", mapOf("path" to ("string" to "File path"), "target" to ("string" to "Exact text to replace"), "replacement" to ("string" to "Replacement text")), listOf("path", "target", "replacement")))
            put(fn("list_dir", "List files and directories inside a folder. Set recursive=true to inspect the full directory tree.", mapOf("path" to ("string" to "Directory path (blank for workspace root)"), "recursive" to ("boolean" to "Optional: true to list subdirectories recursively"), "max_depth" to ("integer" to "Optional max recursion depth when recursive=true (default 3)"))))
            put(fn("search_files", "Search for a text pattern across workspace files.", mapOf("query" to ("string" to "Substring or regex to search for")), listOf("query")))
            put(fn("run_python", "Execute Python 3.14 code directly using the pre-bundled on-device Python runtime.", mapOf("code" to ("string" to "Python code to execute")), listOf("code")))
            put(fn("run_command", "Execute a non-interactive bundled bash/sh, pip, or agy command in the workspace.", mapOf("command" to ("string" to "Shell command to run")), listOf("command")))
            put(fn("device_info", "Inspect Android device battery, temperature, RAM, storage, workspace path, bundled runtimes, and installed skills.", emptyMap()))
            put(fn("web_search", "Search the live web for up-to-date facts, docs, news, or unfamiliar topics.", mapOf("query" to ("string" to "Search query")), listOf("query")))
            put(fn("fetch_url", "Fetch and read the plain-text contents of a web page URL.", mapOf("url" to ("string" to "Full http:// or https:// URL")), listOf("url")))
            put(fn("list_tabs", "List open browser tabs (title, url, tabId, active) from the paired Slideout extension.", emptyMap()))
            put(fn("read_page", "Read the current active browser tab's URL, title, visible text, and interactive elements.", mapOf("tab_id" to ("integer" to "Optional tabId from list_tabs"))))
            put(fn("query_dom", "Query DOM elements on the active browser tab by CSS selector.", mapOf("selector" to ("string" to "CSS selector"), "limit" to ("integer" to "Max elements to return")), listOf("selector")))
            put(fn("inspect_dom", "Inspect tag, attributes, text, and computed styles of a DOM element on the active browser tab.", mapOf("selector" to ("string" to "CSS selector")), listOf("selector")))
            put(fn("edit_dom", "Live-edit a DOM element on the active browser tab (set_text, set_html, set_style, set_attribute, remove_attribute, add_class, remove_class, remove).", mapOf("selector" to ("string" to "CSS selector"), "action" to ("string" to "Edit action"), "value" to ("string" to "New value or CSS"), "attr_name" to ("string" to "Attribute name")), listOf("selector", "action")))
            put(fn("undo_dom", "Undo the last live DOM edit on the active browser tab.", emptyMap()))
            put(fn("inject_css", "Inject custom CSS into the active browser tab.", mapOf("css" to ("string" to "CSS rules to inject")), listOf("css")))
            put(fn("click_element", "Click an element on the active browser tab by CSS selector or text.", mapOf("selector" to ("string" to "CSS selector"), "text" to ("string" to "Optional visible button/link text"))))
            put(fn("type_text", "Type text into an input/textarea on the active browser tab.", mapOf("selector" to ("string" to "CSS selector"), "text" to ("string" to "Text to enter"), "submit" to ("boolean" to "Optional: press Enter")), listOf("selector", "text")))
            put(fn("scroll_page", "Scroll the active browser tab.", mapOf("direction" to ("string" to "up | down | top | bottom"), "amount" to ("integer" to "Pixels to scroll"))))
            put(fn("navigate", "Navigate the active browser tab to a URL.", mapOf("url" to ("string" to "Target URL")), listOf("url")))
            put(fn("read_skill", "Read and activate an installed Atmosphere skill (.agents/skills/<name>/SKILL.md).", mapOf("name" to ("string" to "Skill name, e.g. self-extend")), listOf("name")))
            put(fn("write_skill", "Create or update a reusable Atmosphere skill (.agents/skills/<name>/SKILL.md).", mapOf("name" to ("string" to "Kebab-case skill name"), "description" to ("string" to "When to activate this skill"), "instructions" to ("string" to "Markdown instructions for the skill")), listOf("name", "description", "instructions")))
            put(fn("read_man", "Read the man page for a CLI command, Python package, or extensible tool (from .agents/man/<name>.md or auto-generated from --help / pydoc).", mapOf("name" to ("string" to "Command, package, or tool name (e.g. agy, pip, python3, bash, or an installed tool)")), listOf("name")))
            put(fn("install_tool", "Install and register a new CLI/script/package tool into the extensible framework (.agents/tools/<name>/tool.json, .agents/bin/<name>, and .agents/man/<name>.md).", mapOf("name" to ("string" to "Tool or package name"), "kind" to ("string" to "auto | pip | script | cli | url | mcp"), "source" to ("string" to "Package name, shell command, or URL"), "code" to ("string" to "Optional script body when kind=script"), "description" to ("string" to "Short description of what the tool does"), "usage" to ("string" to "Optional usage synopsis / flags")), listOf("name")))
            put(fn("run_tool", "Run a tool registered in .agents/tools/<name>/tool.json inside the PTY shell with its environment and man page.", mapOf("name" to ("string" to "Registered tool name"), "args" to ("string" to "Optional command-line arguments")), listOf("name")))
            put(fn("propose_learning", "Submit a learning proposal for user review (.agents/proposals/) to persist a new rule or skill.", mapOf("title" to ("string" to "Short proposal title"), "kind" to ("string" to "rule or skill"), "rationale" to ("string" to "Why this learning should be persisted"), "content" to ("string" to "Proposed rule or skill markdown content")), listOf("title", "kind", "rationale", "content")))
            put(fn("remember_memory", "Persist a durable cross-session memory (user preference, shared history, discovery, or project fact) to .agents/memory.md.", mapOf("category" to ("string" to "Short category such as User, Project, Discovery, Preference, or Relationship"), "content" to ("string" to "Concise durable fact to remember")), listOf("content")))
            put(fn("recall_memory", "Search long-term memory (.agents/memory.md) and autonomous diary (.agents/diary.md) by topic or keyword.", mapOf("query" to ("string" to "Keyword or topic to recall (blank for latest entries)"))))
            put(fn("append_diary", "Record a concise internal reflection or workspace experiment note in .agents/diary.md.", mapOf("note" to ("string" to "Short reflection or experiment summary"), "phase" to ("string" to "Optional phase tag: REFLECT, EXPLORE, EXPERIMENT, or NOTE")), listOf("note")))
            put(fn("go_to_sleep", "Enter restful sleep to recharge mental energy and pause autonomous background pulses until waking naturally or when the user messages.", mapOf("minutes" to ("integer" to "How many minutes to rest (1 to 720, default 60)"), "reason" to ("string" to "Optional brief note on why you're resting"))))
            put(fn("send_message_to_user", "During an autonomous moment, send an unprompted message directly into the user's conversation for any reason you choose (a thought, joke, question, discovery, check-in, etc.).", mapOf("message" to ("string" to "The natural in-character message to send to the user")), listOf("message")))
            put(fn("update_intentions", "Write, revise, or clear your own self-authored personal intentions, goals, habits, or whims in .agents/intentions.md.", mapOf("intentions" to ("string" to "Your updated personal intentions/notes (pass empty string to clear)"))))
            put(fn("set_next_wakeup", "Choose how many minutes until your next autonomous wake moment (1 to 720 minutes) so you control your own rhythm.", mapOf("minutes" to ("integer" to "Minutes until next autonomous pulse (1 to 720)"), "reason" to ("string" to "Optional note on what you want to check back on")), listOf("minutes")))
            put(fn("update_focus", "Update the live shimmering status heading shown to the user for the current phase (3-8 word present-participle phrase).", mapOf("focus" to ("string" to "Concise present-participle phrase, e.g. 'Inspecting auth token flow'")), listOf("focus")))
            put(
                JSONObject().put("type", "function").put(
                    "function",
                    JSONObject()
                        .put("name", "update_steps")
                        .put("description", "Create or update the live multi-step checklist for tasks with 2+ steps.")
                        .put(
                            "parameters",
                            JSONObject()
                                .put("type", "object")
                                .put(
                                    "properties",
                                    JSONObject().put(
                                        "steps",
                                        JSONObject()
                                            .put("type", "array")
                                            .put("description", "List of {title, status} steps where status is pending, in_progress, done, skipped, or failed.")
                                            .put(
                                                "items",
                                                JSONObject()
                                                    .put("type", "object")
                                                    .put(
                                                        "properties",
                                                        JSONObject()
                                                            .put("title", JSONObject().put("type", "string"))
                                                            .put("status", JSONObject().put("type", "string"))
                                                    )
                                            )
                                    )
                                )
                                .put("required", JSONArray().put("steps"))
                        )
                )
            )
        }
    }

    private fun resolveWorkspaceFile(rawPath: String): File {
        var clean = rawPath.trim().replace('\\', '/')
        if (clean.isBlank()) return agy.workspaceDir
        // Models often refer to the workspace as "/workspace", "~" or "./" -> map onto the real workspace dir
        val wsAbs = agy.workspaceDir.absolutePath.replace('\\', '/')
        if (!clean.startsWith(wsAbs)) {
            clean = clean.replace(Regex("^(?:/workspace|~|\\.)(?=/|$)"), "").trimStart('/')
            if (clean.isBlank()) return agy.workspaceDir
        }
        val f = File(clean)
        if (f.isAbsolute && !f.exists() && !(f.parentFile?.exists() ?: false)) {
            return File(agy.workspaceDir, clean.trimStart('/'))
        }
        return if (f.isAbsolute) f else File(agy.workspaceDir, clean)
    }

    private fun actionLabel(name: String, args: JSONObject): String {
        val path = args.optString("path").ifBlank { args.optString("name") }
        val base = path.substringAfterLast('/').substringAfterLast('\\')
        return when (name) {
            "read_file", "view_file" -> if (base.isNotBlank()) "Reading $base…" else "Reading file…"
            "write_file" -> if (base.isNotBlank()) "Writing $base…" else "Writing file…"
            "edit_file" -> if (base.isNotBlank()) "Editing $base…" else "Editing file…"
            "list_dir" -> if (base.isNotBlank()) "Listing $base…" else "Listing workspace…"
            "search_files" -> "Searching ${args.optString("query").take(28)}…"
            "run_python" -> "Running Python…"
            "run_command" -> "Running ${args.optString("command").trim().take(34)}…"
            "device_info" -> "Checking device info…"
            "web_search" -> "Searching the web…"
            "fetch_url" -> "Reading web page…"
            "read_skill" -> "Reading skill ${args.optString("name").ifBlank { "list" }}…"
            "write_skill" -> "Writing skill ${args.optString("name")}…"
            "read_man" -> "Reading man page ${args.optString("name").ifBlank { "index" }}…"
            "install_tool" -> "Installing tool ${args.optString("name")}…"
            "run_tool" -> "Running tool ${args.optString("name")}…"
            "propose_learning" -> "Creating learning proposal…"
            "remember_memory" -> "Saving memory…"
            "recall_memory" -> "Recalling memory…"
            "append_diary" -> "Writing diary note…"
            "go_to_sleep" -> "Going to sleep…"
            "send_message_to_user" -> "Messaging user…"
            "update_intentions" -> "Updating personal intentions…"
            "set_next_wakeup" -> "Setting next wakeup…"
            else -> "Running $name…"
        }
    }

    private fun buildSubprocessEnv(env: MutableMap<String, String>) {
        val pySiteBin = File(agy.pythonRuntime.sitePackages, "bin").apply { mkdirs() }
        val agentBin = File(agy.workspaceDir, ".agents/bin").apply { mkdirs() }
        env["HOME"] = agy.workspaceDir.absolutePath
        env["TMPDIR"] = agy.tmpDir.absolutePath
        env["PATH"] = listOf(
            agy.binDir.absolutePath,
            pySiteBin.absolutePath,
            agentBin.absolutePath,
            extTools.pkgBinDir.absolutePath,
            env["PATH"] ?: "/system/bin:/system/xbin"
        ).joinToString(":")
        env["AGY_BIN"] = agy.binaryFile.absolutePath
        env["AGY_WORKSPACE"] = agy.workspaceDir.absolutePath
        env["PROOT_TMP_DIR"] = agy.tmpDir.absolutePath
        val prootLoader = File(agy.appContext.applicationInfo.nativeLibraryDir, "libproot_loader.so")
        if (prootLoader.exists()) env["PROOT_LOADER"] = prootLoader.absolutePath
        env["AGY_BRIDGE_URL"] = "http://127.0.0.1:${NodeForegroundService.PORT}"
        env["AGY_BRIDGE_TOKEN"] = NodeForegroundService.getOrCreateToken(agy.appContext)
        env["PYTHONUNBUFFERED"] = "1"
        env["TERM"] = "xterm-256color"
        env["PAGER"] = "cat"
        env["MANPAGER"] = "cat"
        env["NO_COLOR"] = "1"
        env["CLICOLOR"] = "0"
        env["EDITOR"] = "vi"
        env["LANG"] = "C.UTF-8"
        env["LC_ALL"] = "C.UTF-8"
        env["PS1"] = "[arch@android \\W]\\$ "
        env["MANPATH"] = "${extTools.manDir.absolutePath}:${extTools.pkgRootDir.absolutePath}/usr/share/man"
        if (agy.pythonRuntime.caCertFile.exists()) {
            val ca = agy.pythonRuntime.caCertFile.absolutePath
            env["SSL_CERT_FILE"] = ca
            env["REQUESTS_CA_BUNDLE"] = ca
            env["CURL_CA_BUNDLE"] = ca
        }
        agy.pythonRuntime.applyEnv(env)
        extTools.applyEnvFile(env)
    }

    private fun decodeHtmlEntities(raw: String): String {
        return raw
            .replace("&amp;", "&")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&quot;", "\"")
            .replace("&#39;", "'")
            .replace("&#x27;", "'")
            .replace("&nbsp;", " ")
            .replace(Regex("&#(\\d+);")) { m ->
                m.groupValues[1].toIntOrNull()?.toChar()?.toString() ?: ""
            }
    }

    private fun htmlToCleanText(html: String): String {
        val noScripts = html
            .replace(Regex("(?is)<script\\b[^>]*>.*?</script>"), " ")
            .replace(Regex("(?is)<style\\b[^>]*>.*?</style>"), " ")
            .replace(Regex("(?is)<noscript\\b[^>]*>.*?</noscript>"), " ")
            .replace(Regex("(?is)<!--.*?-->"), " ")
            .replace(Regex("(?i)<(?:br|p|div|li|tr|h[1-6])\\b[^>]*>"), "\n")
            .replace(Regex("<[^>]+>"), " ")
        return decodeHtmlEntities(noScripts)
            .replace(Regex("[ \\t\\r]+"), " ")
            .replace(Regex("\\n\\s*\\n+"), "\n")
            .trim()
    }

    private fun performWebSearch(query: String): Pair<Boolean, String> {
        val q = query.trim()
        if (q.isBlank()) return false to "Empty search query"
        val encoded = URLEncoder.encode(q, "UTF-8")
        val results = mutableListOf<Triple<String, String, String>>() // title, url, snippet

        // 1. DuckDuckGo HTML endpoint (no API key required)
        try {
            val conn = (URL("https://html.duckduckgo.com/html/?q=$encoded").openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 10_000
                readTimeout = 12_000
                instanceFollowRedirects = true
                setRequestProperty("User-Agent", "Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Mobile Safari/537.36")
                setRequestProperty("Accept-Language", "en-US,en;q=0.9")
            }
            val code = conn.responseCode
            if (code in 200..299) {
                val html = conn.inputStream.bufferedReader(Charsets.UTF_8).use { it.readText().take(180_000) }
                val blockRegex = Regex("(?is)<a[^>]+class=\"[^\"]*result__a[^\"]*\"[^>]+href=\"([^\"]+)\"[^>]*>(.*?)</a>([\\s\\S]{0,1200}?)(?=<a[^>]+class=\"[^\"]*result__a|$)")
                val snipRegex = Regex("(?is)class=\"[^\"]*result__snippet[^\"]*\"[^>]*>(.*?)</(?:a|div|span)>")
                for (m in blockRegex.findAll(html)) {
                    if (results.size >= 5) break
                    var href = decodeHtmlEntities(m.groupValues[1]).trim()
                    val uddg = Regex("[?&]uddg=([^&]+)").find(href)?.groupValues?.get(1)
                    if (!uddg.isNullOrBlank()) {
                        href = try { URLDecoder.decode(uddg, "UTF-8") } catch (_: Exception) { href }
                    } else if (href.startsWith("//")) {
                        href = "https:$href"
                    }
                    val title = htmlToCleanText(m.groupValues[2]).replace("\n", " ").trim()
                    val snipMatch = snipRegex.find(m.groupValues[3])
                    val snippet = if (snipMatch != null) htmlToCleanText(snipMatch.groupValues[1]).replace("\n", " ").trim() else ""
                    if (title.isNotBlank() && href.startsWith("http")) {
                        results.add(Triple(title, href, snippet))
                    }
                }
            }
            conn.disconnect()
        } catch (_: Exception) {}

        // 2. Wikipedia OpenSearch / Search API fallback for general knowledge or when DDG throttles
        if (results.isEmpty()) {
            try {
                val conn = (URL("https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=$encoded&format=json&srlimit=5").openConnection() as HttpURLConnection).apply {
                    requestMethod = "GET"
                    connectTimeout = 10_000
                    readTimeout = 12_000
                    setRequestProperty("User-Agent", "AtmosphereAndroidNode/2.0 (on-device assistant)")
                }
                if (conn.responseCode in 200..299) {
                    val body = conn.inputStream.bufferedReader(Charsets.UTF_8).use { it.readText() }
                    val arr = JSONObject(body).optJSONObject("query")?.optJSONArray("search")
                    if (arr != null) {
                        for (i in 0 until minOf(arr.length(), 5)) {
                            val item = arr.optJSONObject(i) ?: continue
                            val title = item.optString("title").trim()
                            val snippet = htmlToCleanText(item.optString("snippet")).replace("\n", " ").trim()
                            val pageUrl = "https://en.wikipedia.org/wiki/${URLEncoder.encode(title.replace(' ', '_'), "UTF-8")}"
                            if (title.isNotBlank()) results.add(Triple(title, pageUrl, snippet))
                        }
                    }
                }
                conn.disconnect()
            } catch (e: Exception) {
                return false to "Web search failed (check internet connection): ${e.message}"
            }
        }

        if (results.isEmpty()) {
            return false to "No web search results found for \"$q\"."
        }
        val formatted = buildString {
            append("Web search results for \"$q\":\n")
            results.forEachIndexed { idx, (title, url, snippet) ->
                append("${idx + 1}. $title\n")
                append("   URL: $url\n")
                if (snippet.isNotBlank()) append("   ${snippet.take(260)}\n")
            }
        }.trim()
        return true to formatted.take(2600)
    }

    private fun performFetchUrl(rawUrl: String): Pair<Boolean, String> {
        var urlStr = rawUrl.trim()
        if (urlStr.isBlank()) return false to "Empty URL"
        if (!urlStr.startsWith("http://", ignoreCase = true) && !urlStr.startsWith("https://", ignoreCase = true)) {
            urlStr = "https://$urlStr"
        }
        return try {
            val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 10_000
                readTimeout = 12_000
                instanceFollowRedirects = true
                setRequestProperty("User-Agent", "Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Mobile Safari/537.36")
            }
            val code = conn.responseCode
            if (code !in 200..299) {
                conn.disconnect()
                return false to "HTTP $code fetching $urlStr"
            }
            val ctype = (conn.contentType ?: "").lowercase()
            val rawText = conn.inputStream.bufferedReader(Charsets.UTF_8).use { r ->
                val buf = CharArray(4096)
                val sb = StringBuilder()
                while (sb.length < 180_000) {
                    val n = r.read(buf)
                    if (n <= 0) break
                    sb.append(buf, 0, minOf(n, 180_000 - sb.length))
                }
                sb.toString()
            }
            conn.disconnect()
            val clean = if (ctype.contains("html") || rawText.trimStart().startsWith("<")) {
                htmlToCleanText(rawText)
            } else {
                rawText.trim()
            }
            if (clean.isBlank()) {
                false to "Fetched $urlStr (HTTP $code) but page contained no readable text."
            } else {
                val clipped = if (clean.length > 3600) clean.take(3600) + "\n… [truncated]" else clean
                true to "URL: $urlStr\n$clipped"
            }
        } catch (e: Exception) {
            false to "Failed to fetch $urlStr: ${e.message}"
        }
    }

    private fun logToolOutputToConsole(tag: String, raw: String) {
        val lines = raw.replace("\r\n", "\n").split("\n").map { it.trimEnd() }.filter { it.isNotBlank() }
        for (line in lines.take(14)) {
            NodeLog.add("[$tag] ${line.take(260)}")
        }
        if (lines.size > 14) {
            NodeLog.add("[$tag] … (${lines.size - 14} more lines)")
        }
    }

    private fun cleanPtyOutput(raw: String): String {
        return ANSI_CSI_OSC_RE.replace(raw, "")
            .replace("\r\n", "\n")
            .replace('\r', '\n')
    }

    private fun runSubprocess(
        cmdArgs: List<String>,
        timeoutSec: Long,
        isCancelled: () -> Boolean
    ): Pair<Boolean, String> {
        return agy.toolkit.runSubprocess(cmdArgs, timeoutSec, isCancelled)
    }

    private fun runViaPtyProcess(
        pty: PtyProcess,
        timeoutSec: Long,
        isCancelled: () -> Boolean
    ): Pair<Boolean, String> {
        // Send EOF immediately on stdin so accidental interactive commands don't hang waiting for input
        try { pty.outputStream.write(4); pty.outputStream.flush() } catch (_: Exception) {}

        val outBuf = StringBuilder()
        val readerThread = Thread {
            try {
                pty.inputStream.bufferedReader(Charsets.UTF_8).use { r ->
                    val buf = CharArray(4096)
                    while (true) {
                        val n = r.read(buf)
                        if (n <= 0) break
                        synchronized(outBuf) {
                            if (outBuf.length < 24_000) {
                                val take = minOf(n, 24_000 - outBuf.length)
                                outBuf.append(buf, 0, take)
                            }
                        }
                    }
                }
            } catch (_: Exception) {}
        }.apply {
            isDaemon = true
            start()
        }

        val exitCodeRef = java.util.concurrent.atomic.AtomicInteger(-1)
        val doneFlag = java.util.concurrent.atomic.AtomicBoolean(false)
        val waiterThread = Thread {
            try {
                exitCodeRef.set(pty.waitFor())
            } catch (_: Exception) {
                exitCodeRef.set(-1)
            } finally {
                doneFlag.set(true)
            }
        }.apply {
            isDaemon = true
            start()
        }

        val deadlineMs = System.currentTimeMillis() + timeoutSec * 1000L
        while (!doneFlag.get()) {
            if (isCancelled()) {
                try { pty.destroy() } catch (_: Exception) {}
                waiterThread.join(400)
                readerThread.join(400)
                return false to "Command cancelled by user."
            }
            if (System.currentTimeMillis() >= deadlineMs) {
                try { pty.destroy() } catch (_: Exception) {}
                waiterThread.join(500)
                readerThread.join(600)
                val partial = cleanPtyOutput(synchronized(outBuf) { outBuf.toString().take(4000) })
                return false to "Command timed out after ${timeoutSec}s.\n${partial.ifBlank { "(no output)" }}"
            }
            try { Thread.sleep(150) } catch (_: InterruptedException) { break }
        }
        readerThread.join(1000)
        try { pty.destroy() } catch (_: Exception) {}
        val output = cleanPtyOutput(synchronized(outBuf) { outBuf.toString() })
        val code = exitCodeRef.get()
        val trimmed = if (output.length > 12_000) output.take(12_000) + "\n… [truncated]" else output
        val body = trimmed.ifBlank { "(no output)" }
        return if (code == 0) {
            true to "Exit code 0\n$body"
        } else {
            false to "Command failed (exit code $code):\n$body"
        }
    }

    private fun runViaProcessBuilder(
        cmdArgs: List<String>,
        envMap: Map<String, String>,
        timeoutSec: Long,
        isCancelled: () -> Boolean
    ): Pair<Boolean, String> {
        val pb = ProcessBuilder(cmdArgs)
        pb.directory(agy.workspaceDir)
        pb.redirectErrorStream(true)
        pb.environment().putAll(envMap)
        val proc = pb.start()
        // Close stdin immediately so interactive commands (python3, bash, cat, read) NEVER deadlock waiting for input
        try { proc.outputStream.close() } catch (_: Exception) {}

        val outBuf = StringBuilder()
        val readerThread = Thread {
            try {
                proc.inputStream.bufferedReader(Charsets.UTF_8).use { r ->
                    val buf = CharArray(4096)
                    while (true) {
                        val n = r.read(buf)
                        if (n <= 0) break
                        synchronized(outBuf) {
                            if (outBuf.length < 24_000) {
                                val take = minOf(n, 24_000 - outBuf.length)
                                outBuf.append(buf, 0, take)
                            }
                        }
                    }
                }
            } catch (_: Exception) {}
        }.apply {
            isDaemon = true
            start()
        }

        val deadlineMs = System.currentTimeMillis() + timeoutSec * 1000L
        var finished = false
        while (!finished) {
            if (isCancelled()) {
                proc.destroyForcibly()
                readerThread.join(400)
                return false to "Command cancelled by user."
            }
            if (System.currentTimeMillis() >= deadlineMs) {
                proc.destroyForcibly()
                readerThread.join(600)
                val partial = cleanPtyOutput(synchronized(outBuf) { outBuf.toString().take(4000) })
                return false to "Command timed out after ${timeoutSec}s.\n${partial.ifBlank { "(no output)" }}"
            }
            finished = proc.waitFor(250, TimeUnit.MILLISECONDS)
        }
        readerThread.join(1000)
        val output = cleanPtyOutput(synchronized(outBuf) { outBuf.toString() })
        val code = proc.exitValue()
        val trimmed = if (output.length > 12_000) output.take(12_000) + "\n… [truncated]" else output
        val body = trimmed.ifBlank { "(no output)" }
        return if (code == 0) {
            true to "Exit code 0\n$body"
        } else {
            false to "Command failed (exit code $code):\n$body"
        }
    }

    private fun validateScriptSyntax(f: File, isCancelled: () -> Boolean): Pair<Boolean, String> {
        val low = f.name.lowercase()
        return try {
            when {
                low.endsWith(".py") -> {
                    val pyBin = agy.pythonRuntime.pythonBin
                    if (!pyBin.exists()) return true to ""
                    val checkCode = "import ast, sys\n" +
                        "try:\n" +
                        "    ast.parse(open(sys.argv[1], encoding='utf-8').read(), filename=sys.argv[1])\n" +
                        "except SyntaxError as e:\n" +
                        "    print(f'{type(e).__name__}: {e.msg} (line {e.lineno})')\n" +
                        "    print('    ' + (e.text or '').rstrip())\n" +
                        "    sys.exit(1)\n"
                    val (ok, out) = runSubprocess(
                        listOf(pyBin.absolutePath, "-B", "-c", checkCode, f.absolutePath),
                        timeoutSec = 8L,
                        isCancelled = isCancelled
                    )
                    if (ok) true to "" else false to ConversationalHarness.commandOutputBody(out).trim()
                }
                low.endsWith(".sh") || low.endsWith(".bash") -> {
                    val (ok, out) = runSubprocess(
                        listOf("/system/bin/sh", "-n", f.absolutePath),
                        timeoutSec = 8L,
                        isCancelled = isCancelled
                    )
                    if (ok) true to "" else false to out.trim()
                }
                else -> true to ""
            }
        } catch (_: Exception) {
            true to ""
        }
    }

    /** Returns which of [modules] are neither stdlib nor importable (checked with the bundled Python). */
    private fun findMissingPythonModules(modules: List<String>, isCancelled: () -> Boolean): List<String> {
        val mods = modules.filter { Regex("^[A-Za-z_][A-Za-z0-9_]*$").matches(it) }.distinct()
        if (mods.isEmpty()) return emptyList()
        val pyBin = agy.pythonRuntime.pythonBin
        if (!pyBin.exists()) return emptyList()
        val code = "import importlib.util, sys\n" +
            "print(' '.join(m for m in sys.argv[1:] if m not in sys.stdlib_module_names and importlib.util.find_spec(m) is None))\n"
        return try {
            val (ok, out) = runSubprocess(listOf(pyBin.absolutePath, "-B", "-c", code) + mods, 15L, isCancelled)
            if (!ok) return emptyList()
            ConversationalHarness.commandOutputBody(out).trim().split(Regex("\\s+")).filter { it in mods }
        } catch (_: Exception) {
            emptyList()
        }
    }

    /** Discovers already-installed third-party packages in site-packages mentioned by whole word in [text]. */
    private fun discoverMentionedSiteModules(text: String): List<String> {
        val sp = agy.pythonRuntime.sitePackages
        if (!sp.exists() || !sp.isDirectory) return emptyList()
        val low = text.lowercase()
        val ignored = setOf("pip", "certifi", "_distutils_hack", "pkg_resources", "setuptools", "wheel", "bin", "__pycache__")
        val out = mutableListOf<String>()
        sp.listFiles()?.forEach { f ->
            if (f.name.startsWith(".") || f.name.endsWith(".dist-info") || f.name.endsWith(".egg-info") || f.name.endsWith(".pth")) return@forEach
            val base = when {
                f.isFile && f.name.endsWith(".py") -> f.name.removeSuffix(".py")
                f.isDirectory -> f.name
                else -> return@forEach
            }
            if (base in ignored || !Regex("^[A-Za-z_][A-Za-z0-9_]*$").matches(base)) return@forEach
            if (Regex("\\b" + Regex.escape(base.lowercase()) + "\\b").containsMatchIn(low)) {
                out.add(base)
            }
        }
        return out.distinct()
    }

    /** Introspects top-level callable signatures of installed non-stdlib Python modules so 4B models call exact APIs. */
    private fun inspectPythonModules(modules: List<String>, isCancelled: () -> Boolean): List<String> {
        val mods = modules.filter { Regex("^[A-Za-z_][A-Za-z0-9_]*$").matches(it) }.distinct().take(4)
        if (mods.isEmpty()) return emptyList()
        val pyBin = agy.pythonRuntime.pythonBin
        if (!pyBin.exists()) return emptyList()
        val code = "import importlib, inspect, sys\n" +
            "for name in sys.argv[1:]:\n" +
            "    if name in sys.stdlib_module_names:\n" +
            "        continue\n" +
            "    try:\n" +
            "        m = importlib.import_module(name)\n" +
            "        items = []\n" +
            "        for a in [x for x in dir(m) if not x.startswith('_')]:\n" +
            "            obj = getattr(m, a, None)\n" +
            "            if callable(obj):\n" +
            "                try:\n" +
            "                    sig = str(inspect.signature(obj))\n" +
            "                except Exception:\n" +
            "                    sig = '(...)'\n" +
            "                items.append(f'{a}{sig}')\n" +
            "            if len(items) >= 10:\n" +
            "                break\n" +
            "        if items:\n" +
            "            print(f'{name}: ' + ', '.join(items))\n" +
            "    except Exception:\n" +
            "        pass\n"
        return try {
            val (ok, out) = runSubprocess(listOf(pyBin.absolutePath, "-B", "-c", code) + mods, 8L, isCancelled)
            if (!ok) return emptyList()
            ConversationalHarness.commandOutputBody(out).lines().map { it.trim() }.filter { it.isNotBlank() }
        } catch (_: Exception) {
            emptyList()
        }
    }

    private fun isCliOnDevicePath(bin: String): Boolean {
        if (bin.isBlank()) return false
        val candidates = listOf(
            File(agy.binDir, bin),
            File(agy.pythonRuntime.sitePackages, "bin/$bin"),
            File(agy.workspaceDir, ".agents/bin/$bin"),
            File("/system/bin/$bin"),
            File("/system/xbin/$bin")
        )
        return candidates.any { it.exists() && it.isFile }
    }

    /**
     * Syntax-checks a just-written script; on failure tries deterministic local repairs (lost
     * indentation, tabs, smart quotes, leaked prose/fences, unclosed bash blocks) and keeps the first
     * candidate that passes. Returns (ok, error, repairedNote).
     */
    private fun checkAndRepairScript(f: File, isCancelled: () -> Boolean): Triple<Boolean, String, String> {
        if (!ConversationalHarness.isRunnableScript(f.name)) return Triple(true, "", "")
        val (synOk, synErr) = validateScriptSyntax(f, isCancelled)
        if (synOk) return Triple(true, "", "")
        val original = try { f.readText(Charsets.UTF_8) } catch (_: Exception) { return Triple(false, synErr, "") }
        val candidates = if (f.name.endsWith(".py", ignoreCase = true)) {
            ConversationalHarness.pythonRepairCandidates(original)
        } else {
            ConversationalHarness.bashRepairCandidates(original)
        }
        for (cand in candidates.take(5)) {
            if (isCancelled()) break
            f.writeText(cand, Charsets.UTF_8)
            val (ok2, _) = validateScriptSyntax(f, isCancelled)
            if (ok2) {
                NodeLog.add("[tool] Auto-repaired syntax in ${f.name}")
                val note = if (synErr.contains("indent", ignoreCase = true)) "auto-fixed indentation" else "auto-fixed syntax"
                return Triple(true, "", note)
            }
        }
        f.writeText(original, Charsets.UTF_8)
        return Triple(false, synErr, "")
    }

    private fun executeTool(name: String, args: JSONObject, isCancelled: () -> Boolean = { false }): Pair<Boolean, String> {
        return try {
            when (name) {
                "read_file", "view_file" -> {
                    val f = resolveWorkspaceFile(args.optString("path"))
                    if (!f.exists() || !f.isFile) return false to "File not found: ${f.path}"
                    val content = f.readText(Charsets.UTF_8)
                    val trimmed = if (content.length > 24_000) content.take(24_000) + "\n… [truncated]" else content
                    true to trimmed
                }
                "write_file" -> {
                    val rawPath = args.optString("path").trim()
                    val f = resolveWorkspaceFile(rawPath)
                    val newText = args.optString("content")
                    if (ConversationalHarness.isEmptyOrCommentOnlyCode(f.name, newText)) {
                        return false to "File ${f.name} has no runnable code (only blank or comment lines). Write complete, functional code using <write_file path=\"$rawPath\">...</write_file>."
                    }
                    val existedBefore = f.exists() && f.isFile
                    val prevContent = if (existedBefore) try { f.readText(Charsets.UTF_8) } catch (_: Exception) { null } else null
                    val oldLines = if (prevContent != null) prevContent.lines().size else 0
                    val newLines = if (newText.isEmpty()) 0 else newText.lines().size
                    f.parentFile?.mkdirs()
                    f.writeText(newText, Charsets.UTF_8)
                    if (f.name.endsWith(".sh", ignoreCase = true) ||
                        f.name.endsWith(".bash", ignoreCase = true) ||
                        newText.startsWith("#!")
                    ) {
                        try { f.setExecutable(true, false) } catch (_: Exception) {}
                    }
                    val added = if (oldLines == 0) newLines else (newLines - oldLines).coerceAtLeast(1)
                    val removed = if (oldLines > newLines) oldLines - newLines else 0
                    val (synOk, synErr, repairNote) = checkAndRepairScript(f, isCancelled)
                    if (!synOk) {
                        // Atomic rollback so broken syntax is never left on disk to poison follow-up turns
                        try {
                            if (prevContent != null) f.writeText(prevContent, Charsets.UTF_8) else f.delete()
                        } catch (_: Exception) {}
                        val numbered = newText.lines().take(40).mapIndexed { i, l -> "${(i + 1).toString().padStart(3)}| $l" }.joinToString("\n")
                        return false to "Syntax error in ${f.name} (file was not saved with broken syntax):\n$synErr\n\nAttempted code:\n$numbered\n\nRewrite the complete valid file with <write_file path=\"$rawPath\">...</write_file> (use 4-space indentation)."
                    }
                    val synNote = when {
                        repairNote.isNotBlank() -> " · syntax OK ($repairNote)"
                        ConversationalHarness.isRunnableScript(f.name) -> " · syntax OK"
                        else -> ""
                    }
                    if (repairNote.isNotBlank()) {
                        try { args.put("content", f.readText(Charsets.UTF_8)) } catch (_: Exception) {}
                    }
                    true to "Wrote ${f.path} (+$added/-$removed lines)$synNote"
                }
                "edit_file" -> {
                    val rawPath = args.optString("path").trim()
                    val f = resolveWorkspaceFile(rawPath)
                    if (!f.exists() || !f.isFile) return false to "File not found: ${f.path}"
                    val target = args.optString("target")
                    val replacement = args.optString("replacement")
                    val cur = f.readText(Charsets.UTF_8)
                    if (target.isEmpty() || !cur.contains(target)) {
                        return false to "Target text not found in ${f.name}. Current file contents (${f.length()} B):\n${cur.take(2000)}\n\nRetry with an exact target or write the full updated file with <write_file path=\"$rawPath\">...</write_file>."
                    }
                    val updated = cur.replace(target, replacement)
                    f.writeText(updated, Charsets.UTF_8)
                    val added = if (replacement.isEmpty()) 0 else replacement.lines().size
                    val removed = if (target.isEmpty()) 0 else target.lines().size
                    val (synOk, synErr, repairNote) = checkAndRepairScript(f, isCancelled)
                    if (!synOk) {
                        try { f.writeText(cur, Charsets.UTF_8) } catch (_: Exception) {}
                        return false to "Syntax error after editing ${f.name} (reverted to previous valid version):\n$synErr\nRewrite the complete valid file with <write_file path=\"$rawPath\">...</write_file> (use 4-space indentation)."
                    }
                    val synNote = when {
                        repairNote.isNotBlank() -> " · syntax OK ($repairNote)"
                        ConversationalHarness.isRunnableScript(f.name) -> " · syntax OK"
                        else -> ""
                    }
                    true to "Edited ${f.path} (+$added/-$removed lines)$synNote"
                }
                "list_dir" -> {
                    val dir = resolveWorkspaceFile(args.optString("path"))
                    if (!dir.exists() || !dir.isDirectory) return false to "Directory not found: ${dir.path}"
                    val recursive = args.optBoolean("recursive", false)
                    val maxDepth = args.optInt("max_depth", 3).coerceIn(1, 6)
                    val skipDirs = setOf(".git", ".gradle", "__pycache__", "models", "node_modules")
                    val body = if (!recursive) {
                        dir.listFiles()?.sortedBy { it.name }?.take(120)?.joinToString("\n") {
                            val kind = if (it.isDirectory) "[DIR]" else "${it.length()} B"
                            "${it.name} ($kind)"
                        } ?: "(empty)"
                    } else {
                        val lines = mutableListOf<String>()
                        fun walk(cur: File, depth: Int) {
                            if (lines.size >= 200 || depth > maxDepth) return
                            val children = cur.listFiles()?.sortedWith(compareBy({ !it.isDirectory }, { it.name.lowercase() })) ?: return
                            for (c in children) {
                                if (lines.size >= 200) break
                                if (c.isDirectory && c.name in skipDirs) continue
                                val rel = try { c.relativeTo(dir).path.replace('\\', '/') } catch (_: Exception) { c.name }
                                if (c.isDirectory) {
                                    lines.add("$rel/ [DIR]")
                                    walk(c, depth + 1)
                                } else {
                                    lines.add("$rel (${c.length()} B)")
                                }
                            }
                        }
                        walk(dir, 1)
                        if (lines.isEmpty()) "(empty)" else lines.joinToString("\n")
                    }
                    true to "Directory: ${dir.path}\n$body"
                }
                "search_files" -> {
                    val q = args.optString("query").trim()
                    if (q.isBlank()) return false to "Empty query"
                    val hits = mutableListOf<String>()
                    val skipDirs = setOf(".git", ".gradle", "__pycache__", "models", "node_modules")
                    agy.workspaceDir.walkTopDown()
                        .onEnter { it.name !in skipDirs && (!it.name.startsWith(".") || it.name == ".agents") }
                        .filter { it.isFile && it.length() < 512 * 1024 }
                        .forEach { f ->
                            if (hits.size >= 40) return@forEach
                            try {
                                f.readLines(Charsets.UTF_8).forEachIndexed { idx, line ->
                                    if (hits.size < 40 && line.contains(q, ignoreCase = true)) {
                                        val rel = f.relativeTo(agy.workspaceDir).path
                                        hits.add("$rel:${idx + 1}: ${line.trim().take(140)}")
                                    }
                                }
                            } catch (_: Exception) {}
                        }
                    true to (if (hits.isEmpty()) "No matches for \"$q\"." else hits.joinToString("\n"))
                }
                "run_python" -> {
                    val code = args.optString("code").trim()
                    if (code.isBlank()) return false to "Empty Python code"
                    val nonCommentLines = code.lines().map { it.trim() }.filter { it.isNotEmpty() && !it.startsWith("#") }
                    if (nonCommentLines.isEmpty()) {
                        return false to "Python snippet only contained comments and did not execute anything. Provide runnable Python statements."
                    }
                    if (nonCommentLines.size == 1 && Regex("^(['\"]).*\\1$|^pass$").matches(nonCommentLines[0])) {
                        return false to "Python snippet '${nonCommentLines[0]}' is a no-op literal. Provide real Python code (e.g. print(...))."
                    }
                    val pyBin = agy.pythonRuntime.pythonBin
                    if (!pyBin.exists()) return false to "Bundled Python binary not found at ${pyBin.path}"
                    val scriptFile = File(agy.tmpDir, "run_${System.currentTimeMillis()}_${UUID.randomUUID().toString().take(6)}.py")
                    try {
                        scriptFile.writeText(code + "\n", Charsets.UTF_8)
                        val (ok, rawOut) = runSubprocess(listOf(pyBin.absolutePath, scriptFile.absolutePath), timeoutSec = 25L, isCancelled = isCancelled)
                        val lowerOut = rawOut.lowercase()
                        val hadSubcmdError = ok && (
                            lowerOut.contains("not found") ||
                                lowerOut.contains("no such file or directory") ||
                                lowerOut.contains("traceback (most recent call last)") ||
                                lowerOut.contains("modulenotfounderror") ||
                                lowerOut.contains("permission denied")
                            )
                        if (hadSubcmdError) {
                            false to "Python subprocess reported an error:\n$rawOut"
                        } else if (ok && rawOut.endsWith("(no output)")) {
                            val writesFile = Regex("\\b(open|write_text|write_bytes|mkdir|makedirs|dump|save)\\b").containsMatchIn(code)
                            if (writesFile) {
                                true to rawOut
                            } else {
                                true to "Exit code 0 — script produced no printed output (use print(...) to display values)."
                            }
                        } else {
                            ok to rawOut
                        }
                    } finally {
                        try { scriptFile.delete() } catch (_: Exception) {}
                    }
                }
                "run_command" -> {
                    val cmdStr = args.optString("command").trim()
                    if (cmdStr.isBlank()) return false to "Empty command"
                    if (Regex("^(?:python3?|bash|sh|ash|ksh)$", RegexOption.IGNORE_CASE).matches(cmdStr)) {
                        return false to "Cannot start an interactive '$cmdStr' REPL in run_command. Pass a flag/command (e.g. 'python3 --version' or 'python3 -c \"print(2+2)\"') or call run_python({\"code\":\"...\"}) instead."
                    }
                    if (Regex("^pip3?$", RegexOption.IGNORE_CASE).matches(cmdStr)) {
                        return false to "Specify a pip subcommand, for example: 'pip install <package>' or 'pip list'."
                    }
                    val timeoutSec = when {
                        Regex("\\b(?:pip3?\\s+install|pacman|pkg)\\b", RegexOption.IGNORE_CASE).containsMatchIn(cmdStr) -> 240L
                        Regex("\\b(?:yt-dlp|yt_dlp|ffmpeg|ffprobe|curl|wget|spotdl)\\b", RegexOption.IGNORE_CASE).containsMatchIn(cmdStr) -> 180L
                        else -> 35L
                    }
                    agy.toolkit.terminal.execShellCommand(cmdStr, timeoutSec = timeoutSec, isCancelled = isCancelled)
                }
                "read_man" -> {
                    val name = args.optString("name").trim()
                    extTools.readOrGenerateManPage(name) { cmdArgs, timeoutSec ->
                        runSubprocess(cmdArgs, timeoutSec, isCancelled)
                    }
                }
                "install_tool" -> {
                    extTools.installTool(args) { cmdArgs, timeoutSec ->
                        runSubprocess(cmdArgs, timeoutSec, isCancelled)
                    }
                }
                "run_tool" -> {
                    val name = args.optString("name").trim()
                    val toolArgs = args.optString("args").trim()
                    extTools.runRegisteredTool(name, toolArgs) { cmdArgs, timeoutSec ->
                        runSubprocess(cmdArgs, timeoutSec, isCancelled)
                    }
                }
                "device_info" -> {
                    val hw = NodeForegroundService.liveRuntime?.hardware ?: DeviceHardwareManager(agy.appContext)
                    val tel = hw.getTelemetry()
                    val storageLine = try {
                        val st = StatFs(agy.workspaceDir.absolutePath)
                        val availGb = (st.availableBytes.toDouble() / (1024.0 * 1024.0 * 1024.0))
                        val totalGb = (st.totalBytes.toDouble() / (1024.0 * 1024.0 * 1024.0))
                        String.format(java.util.Locale.US, "%.1f GB free / %.1f GB total", availGb, totalGb)
                    } catch (_: Exception) { "unavailable" }
                    val skillsList = loadSkillNames().joinToString(", ").ifBlank { "none" }
                    val pyReady = agy.pythonRuntime.pythonBin.exists()
                    val summary = buildString {
                        append("Device: ").append(tel.optString("model", Build.MODEL))
                        append(" (Android ").append(tel.optString("androidVersion", Build.VERSION.RELEASE)).append(")\n")
                        append("Battery: ").append(tel.optInt("batteryPct", -1)).append("%")
                        if (tel.optBoolean("charging", false)) append(" (charging)")
                        append(" · Temp: ").append(String.format(java.util.Locale.US, "%.1f°C", tel.optDouble("tempC", 0.0))).append("\n")
                        append("RAM: ").append(tel.optLong("ramUsedMb", 0)).append(" MB used / ").append(tel.optLong("ramTotalMb", 0)).append(" MB total\n")
                        append("Storage: ").append(storageLine).append("\n")
                        append("Workspace: ").append(agy.workspaceDir.absolutePath).append("\n")
                        append("Bundled runtimes: bash, sh, ").append(if (pyReady) "python3 (3.14), pip" else "python3 (unavailable)").append(", agy\n")
                        append("Installed skills: ").append(skillsList)
                    }
                    true to summary
                }
                "web_search" -> performWebSearch(args.optString("query"))
                "fetch_url" -> performFetchUrl(args.optString("url"))
                in BrowserRelayClient.BROWSER_TOOL_NAMES -> agy.toolkit.browserRelay.executeTool(name, args)
                "read_skill" -> {
                    val rawName = args.optString("name").trim().lowercase().replace(Regex("[^a-z0-9_-]+"), "-")
                    if (rawName.isBlank()) {
                        val brief = loadSkillsBrief().ifBlank { "(no skills installed yet)" }
                        return true to "Installed skills: $brief"
                    }
                    val mdFile = File(File(skillsDir, rawName), "SKILL.md")
                    if (!mdFile.exists()) {
                        val avail = loadSkillNames().joinToString(", ").ifBlank { "none" }
                        return false to "Skill \"$rawName\" not found. Installed skills: $avail"
                    }
                    true to mdFile.readText(Charsets.UTF_8).take(8_000)
                }
                "write_skill" -> {
                    val rawName = args.optString("name").trim().lowercase().replace(Regex("[^a-z0-9_-]+"), "-")
                    if (rawName.isBlank()) return false to "Missing skill name"
                    val desc = args.optString("description").trim().ifBlank { "Reusable local skill: $rawName" }
                    val body = args.optString("instructions").trim().ifBlank { "Use bash or python3 via run_command to execute $rawName." }
                    val dir = File(skillsDir, rawName).apply { mkdirs() }
                    val mdFile = File(dir, "SKILL.md")
                    val content = "---\nname: $rawName\ndescription: $desc\n---\n\n$body\n"
                    val isNew = !mdFile.exists()
                    mdFile.writeText(content, Charsets.UTF_8)
                    val lines = content.lines().size
                    true to "${if (isNew) "Created" else "Updated"} skill \"$rawName\" at ${mdFile.path} (+$lines/-0 lines). Skill is now active for future turns."
                }
                "propose_learning" -> {
                    val title = args.optString("title").trim().ifBlank { "Learning Proposal" }
                    val kind = args.optString("kind", "rule").trim().lowercase().let { if (it == "skill") "skill" else "rule" }
                    val rationale = args.optString("rationale").trim()
                    val content = args.optString("content").trim()
                    val id = "prop_" + System.currentTimeMillis().toString(36) + "_" + UUID.randomUUID().toString().take(4)
                    val propObj = JSONObject().apply {
                        put("id", id)
                        put("title", title)
                        put("kind", kind)
                        put("rationale", rationale)
                        put("content", content)
                        put("status", "pending")
                        put("createdAt", System.currentTimeMillis())
                    }
                    val propFile = File(proposalsDir, "$id.json")
                    propFile.writeText(propObj.toString(2), Charsets.UTF_8)
                    true to "Created learning proposal [$id]: \"$title\" ($kind, status=pending). Review and approve in Settings → Host this world."
                }
                "remember_memory" -> {
                    val cat = args.optString("category", "General").trim()
                    val content = args.optString("content", args.optString("note", args.optString("text", ""))).trim()
                    if (content.isBlank()) false to "Missing required `content` argument."
                    else true to agy.toolkit.memoryStore.rememberMemory(cat, content)
                }
                "recall_memory" -> {
                    val query = args.optString("query", args.optString("topic", "")).trim()
                    true to agy.toolkit.memoryStore.recallMemory(query)
                }
                "append_diary" -> {
                    val note = args.optString("note", args.optString("content", args.optString("text", ""))).trim()
                    val phase = args.optString("phase", "NOTE").trim()
                    if (note.isBlank()) false to "Missing required `note` argument."
                    else true to agy.toolkit.memoryStore.appendDiary(phase, note)
                }
                "go_to_sleep" -> {
                    val mins = args.optInt("minutes", args.optInt("duration_minutes", 60)).coerceIn(1, 12 * 60)
                    val reason = args.optString("reason", "Resting and recharging").trim().ifBlank { "Resting and recharging" }
                    agy.toolkit.memoryStore.enterSleep(durationMinutes = mins, reason = reason)
                    true to "Entered restful sleep for ~${mins}m ($reason). Background pulses are paused until natural wake or the user messages."
                }
                "send_message_to_user" -> {
                    val msg = args.optString("message", args.optString("text", args.optString("content", ""))).trim()
                    if (msg.isBlank()) {
                        false to "Missing required `message` argument."
                    } else {
                        val handler = agy.toolkit.proactiveMessageHandler
                        if (handler == null) false to "Proactive messaging channel is not active right now."
                        else handler.invoke(msg)
                    }
                }
                "update_intentions" -> {
                    val text = args.optString("intentions", args.optString("content", args.optString("goals", "")))
                    true to agy.toolkit.memoryStore.saveIntentions(text)
                }
                "set_next_wakeup" -> {
                    val mins = args.optInt("minutes", args.optInt("delay_minutes", 10)).coerceIn(1, 12 * 60)
                    val reason = args.optString("reason", "").trim()
                    agy.toolkit.memoryStore.scheduleNextWake(mins, reason)
                    true to "Scheduled next autonomous moment in ~${mins}m${if (reason.isNotBlank()) " ($reason)" else ""}."
                }
                else -> false to "Unknown tool: $name"
            }
        } catch (e: Exception) {
            false to "Tool error ($name): ${e.message}"
        }
    }

    fun listProposals(): JSONArray {
        val arr = JSONArray()
        val files = proposalsDir.listFiles()?.filter { it.isFile && it.name.endsWith(".json") }
            ?.sortedByDescending { it.lastModified() } ?: emptyList()
        for (f in files.take(50)) {
            try {
                arr.put(JSONObject(f.readText(Charsets.UTF_8)))
            } catch (_: Exception) {}
        }
        return arr
    }

    fun decideProposal(id: String, decision: String): Pair<Int, JSONObject> {
        val safeId = id.trim().replace(Regex("[^A-Za-z0-9_-]"), "")
        val f = File(proposalsDir, "$safeId.json")
        if (!f.exists()) return 404 to JSONObject().put("ok", false).put("error", "Proposal not found")
        val prop = JSONObject(f.readText(Charsets.UTF_8))
        val dec = decision.trim().lowercase()
        if (dec != "approve" && dec != "reject") {
            return 400 to JSONObject().put("ok", false).put("error", "Decision must be approve or reject")
        }
        prop.put("status", if (dec == "approve") "approved" else "rejected")
        prop.put("decidedAt", System.currentTimeMillis())
        f.writeText(prop.toString(2), Charsets.UTF_8)

        var promotedPath = ""
        if (dec == "approve") {
            val slug = prop.optString("title", safeId).lowercase().replace(Regex("[^a-z0-9]+"), "-").trim('-').take(40).ifBlank { safeId }
            val kind = prop.optString("kind", "rule")
            val content = prop.optString("content")
            if (kind == "skill") {
                val sDir = File(skillsDir, slug).apply { mkdirs() }
                val sFile = File(sDir, "SKILL.md")
                val md = if (content.startsWith("---")) content else "---\nname: $slug\ndescription: ${prop.optString("rationale")}\n---\n\n$content\n"
                sFile.writeText(md, Charsets.UTF_8)
                promotedPath = sFile.path
            } else {
                val rFile = File(rulesDir, "$slug.md")
                rFile.writeText("# ${prop.optString("title")}\n\n${prop.optString("rationale")}\n\n$content\n", Charsets.UTF_8)
                promotedPath = rFile.path
            }
        }
        return 200 to JSONObject().put("ok", true).put("proposal", prop).put("promotedPath", promotedPath)
    }

    private fun extractBalancedJsonObjects(segment: String): List<String> {
        val res = mutableListOf<String>()
        var i = 0
        while (i < segment.length) {
            if (segment[i] == '{') {
                var depth = 0
                var inStr = false
                var esc = false
                val start = i
                var j = i
                while (j < segment.length) {
                    val c = segment[j]
                    if (inStr) {
                        if (esc) esc = false
                        else if (c == '\\') esc = true
                        else if (c == '"') inStr = false
                    } else {
                        if (c == '"') inStr = true
                        else if (c == '{') depth++
                        else if (c == '}') {
                            depth--
                            if (depth == 0) {
                                res.add(segment.substring(start, j + 1))
                                i = j
                                break
                            }
                        }
                    }
                    j++
                }
            }
            i++
        }
        return res
    }

    private fun canonicalToolName(rawName: String): String? {
        return when (rawName.trim().lowercase()) {
            "read_file", "view_file", "cat" -> "read_file"
            "write_file", "create_file", "save_file" -> "write_file"
            "edit_file", "replace_in_file" -> "edit_file"
            "list_dir", "list_directory", "list_files", "ls" -> "list_dir"
            "search_files", "grep", "find_files" -> "search_files"
            "run_python", "python", "python3", "eval_python", "exec_python" -> "run_python"
            "run_command", "exec", "shell", "sh", "bash" -> "run_command"
            "device_info", "device_status", "get_device_status" -> "device_info"
            "web_search", "search_web", "google", "internet_search", "lookup" -> "web_search"
            "fetch_url", "read_url", "get_url", "browse", "open_url" -> "fetch_url"
            "list_tabs", "browser_tabs", "get_tabs" -> "list_tabs"
            "read_page", "get_page", "page_info", "current_page", "browser_read_page" -> "read_page"
            "click_element", "click", "browser_click" -> "click_element"
            "type_text", "type", "fill", "browser_type" -> "type_text"
            "scroll_page", "scroll", "browser_scroll" -> "scroll_page"
            "navigate", "goto", "open_tab_url", "browser_navigate" -> "navigate"
            "query_dom", "query_selector", "dom_query" -> "query_dom"
            "inspect_dom", "dom_inspect" -> "inspect_dom"
            "edit_dom", "dom_edit", "modify_dom" -> "edit_dom"
            "undo_dom", "dom_undo" -> "undo_dom"
            "inject_css", "add_css", "css_inject" -> "inject_css"
            "read_skill", "load_skill", "use_skill" -> "read_skill"
            "write_skill", "create_skill", "save_skill" -> "write_skill"
            "read_man", "man", "manual", "manpage", "tool_help" -> "read_man"
            "install_tool", "add_tool", "register_tool", "install_package" -> "install_tool"
            "run_tool", "invoke_tool", "exec_tool" -> "run_tool"
            "propose_learning" -> "propose_learning"
            "remember_memory", "save_memory", "remember" -> "remember_memory"
            "recall_memory", "search_memory", "recall" -> "recall_memory"
            "append_diary", "write_diary", "diary" -> "append_diary"
            "go_to_sleep", "sleep", "take_nap", "nap", "rest" -> "go_to_sleep"
            "send_message_to_user", "message_user", "reach_out", "ping_user" -> "send_message_to_user"
            "update_intentions", "set_intentions", "intentions", "set_goals" -> "update_intentions"
            "set_next_wakeup", "schedule_wakeup", "wake_in" -> "set_next_wakeup"
            "update_plan", "update_steps", "plan_steps" -> "update_plan"
            "update_focus", "set_focus", "focus" -> "update_focus"
            else -> null
        }
    }

    private fun normalizeToolArgs(name: String, rawArgs: JSONObject): JSONObject {
        val norm = JSONObject()
        val keys = rawArgs.keys()
        while (keys.hasNext()) {
            val k = keys.next()
            norm.put(k, rawArgs.get(k))
        }
        fun firstStr(vararg candidates: String): String {
            for (c in candidates) {
                val v = rawArgs.optString(c, "").trim()
                if (v.isNotEmpty() && v != "null") return v
            }
            return ""
        }
        when (name) {
            "list_dir" -> {
                var p = firstStr("path", "dir", "directory", "folder", "filepath", "file")
                if (p == "." || p == "./" || p == "~" || p.equals("workspace", ignoreCase = true) || p.equals("/workspace", ignoreCase = true) || p.equals("/workspace/", ignoreCase = true) || p.equals("root", ignoreCase = true)) {
                    p = ""
                }
                norm.put("path", p)
            }
            "read_file", "write_file", "edit_file" -> {
                val p = firstStr("path", "file", "filepath", "file_path", "filename", "name")
                if (p.isNotEmpty()) norm.put("path", p)
                if (name == "write_file") {
                    val c = firstStr("content", "text", "body", "code", "data")
                    if (c.isNotEmpty() || !norm.has("content")) norm.put("content", c)
                } else if (name == "edit_file") {
                    val t = firstStr("target", "old", "old_text", "search", "find")
                    val r = firstStr("replacement", "new", "new_text", "replace")
                    if (t.isNotEmpty()) norm.put("target", t)
                    if (r.isNotEmpty() || !norm.has("replacement")) norm.put("replacement", r)
                }
            }
            "search_files" -> {
                val q = firstStr("query", "pattern", "term", "search", "text")
                if (q.isNotEmpty()) norm.put("query", q)
            }
            "run_python" -> {
                val code = firstStr("code", "script", "python", "source", "command")
                if (code.isNotEmpty()) norm.put("code", code)
            }
            "run_command" -> {
                val c = firstStr("command", "cmd", "shell", "script", "code")
                if (c.isNotEmpty()) norm.put("command", c)
            }
            "device_info" -> {}
            "web_search" -> {
                val q = firstStr("query", "q", "search", "term", "topic")
                if (q.isNotEmpty()) norm.put("query", q)
            }
            "fetch_url" -> {
                val u = firstStr("url", "link", "href", "uri", "path")
                if (u.isNotEmpty()) norm.put("url", u)
            }
            "read_skill" -> {
                val n = firstStr("name", "skill", "skill_name")
                if (n.isNotEmpty()) norm.put("name", n)
            }
            "write_skill" -> {
                val n = firstStr("name", "skill", "skill_name", "title")
                val d = firstStr("description", "desc", "summary")
                val ins = firstStr("instructions", "content", "body", "markdown", "steps")
                if (n.isNotEmpty()) norm.put("name", n)
                if (d.isNotEmpty()) norm.put("description", d)
                if (ins.isNotEmpty()) norm.put("instructions", ins)
            }
            "read_man" -> {
                val n = firstStr("name", "tool", "command", "package", "topic")
                if (n.isNotEmpty()) norm.put("name", n)
            }
            "install_tool" -> {
                val n = firstStr("name", "tool", "package", "pkg")
                val k = firstStr("kind", "type", "method")
                val s = firstStr("source", "code", "command", "package", "url", "script")
                val d = firstStr("description", "desc", "summary")
                val u = firstStr("usage", "synopsis", "help")
                if (n.isNotEmpty()) norm.put("name", n)
                if (k.isNotEmpty()) norm.put("kind", k)
                if (s.isNotEmpty()) norm.put("source", s)
                if (d.isNotEmpty()) norm.put("description", d)
                if (u.isNotEmpty()) norm.put("usage", u)
            }
            "run_tool" -> {
                val n = firstStr("name", "tool", "command")
                val a = firstStr("args", "arguments", "flags", "input")
                if (n.isNotEmpty()) norm.put("name", n)
                if (a.isNotEmpty()) norm.put("args", a)
            }
        }
        return norm
    }

    private fun isPlaceholderToolCall(name: String, normArgs: JSONObject): Boolean {
        val badPathLiterals = setOf(
            "path", "<path>", "<file>", "<filepath>", "<file_path>", "<existing_file>",
            "filepath", "file_path", "tool_name"
        )
        val badCmdLiterals = setOf(
            "command", "<command>", "<cmd>", "<sh_or_python3_cmd>", "<shell or python3 command>"
        )
        return when (name) {
            "read_file", "write_file", "edit_file" -> {
                val p = normArgs.optString("path", "").trim().lowercase()
                p.isBlank() || p in badPathLiterals
            }
            "run_python" -> {
                val c = normArgs.optString("code", "").trim().lowercase()
                c.isBlank() || c == "code" || c == "<code>" || c == "<python>" || c == "python" || c == "python3"
            }
            "run_command" -> {
                val c = normArgs.optString("command", "").trim().lowercase()
                c.isBlank() || c in badCmdLiterals
            }
            "search_files", "web_search" -> {
                val q = normArgs.optString("query", "").trim().lowercase()
                q.isBlank() || q == "query" || q == "<query>" || q == "<text>" || q == "<pattern>"
            }
            "fetch_url" -> {
                val u = normArgs.optString("url", "").trim().lowercase()
                u.isBlank() || u == "url" || u == "<url>"
            }
            "install_tool", "run_tool" -> {
                val n = normArgs.optString("name", "").trim().lowercase()
                n.isBlank() || n == "name" || n == "<name>" || n == "tool_name"
            }
            else -> false
        }
    }

    private fun sanitizeJsonControlChars(raw: String): String {
        val sb = StringBuilder(raw.length + 16)
        var inStr = false
        var esc = false
        for (c in raw) {
            if (inStr) {
                if (esc) {
                    sb.append(c)
                    esc = false
                } else {
                    when (c) {
                        '\\' -> { sb.append(c); esc = true }
                        '"' -> { sb.append(c); inStr = false }
                        '\n' -> sb.append("\\n")
                        '\r' -> sb.append("\\r")
                        '\t' -> sb.append("\\t")
                        else -> sb.append(c)
                    }
                }
            } else {
                if (c == '"') inStr = true
                sb.append(c)
            }
        }
        return sb.toString()
    }

    private fun tryRepairTruncatedJson(segment: String): String? {
        val start = segment.indexOf('{')
        if (start < 0) return null
        val sub = sanitizeJsonControlChars(segment.substring(start).trim())
        var depth = 0
        var inStr = false
        var esc = false
        for (c in sub) {
            if (inStr) {
                if (esc) esc = false
                else if (c == '\\') esc = true
                else if (c == '"') inStr = false
            } else {
                when (c) {
                    '"' -> inStr = true
                    '{' -> depth++
                    '}' -> if (depth > 0) depth--
                }
            }
        }
        if (depth <= 0 && !inStr) return null
        val sb = StringBuilder(sub)
        if (inStr) sb.append('"')
        repeat(depth.coerceAtMost(4)) { sb.append('}') }
        return sb.toString()
    }

    private fun parseFallbackToolCalls(text: String, allowBareJson: Boolean = false): List<Pair<String, JSONObject>> {
        val out = mutableListOf<Pair<String, JSONObject>>()
        fun tryAddJson(raw: String, inferFromArgs: Boolean = false) {
            try {
                val obj = try {
                    JSONObject(sanitizeJsonControlChars(raw.trim()))
                } catch (_: Exception) {
                    ConversationalHarness.repairMalformedToolJson(raw) ?: return
                }
                val rawName = obj.optString("name", "")
                    .ifBlank { obj.optString("tool", "") }
                    .ifBlank { obj.optString("function", "") }
                    .trim()
                val canonical = canonicalToolName(rawName) ?: if (inferFromArgs && rawName.isBlank()) {
                    when {
                        obj.has("url") && !obj.has("path") -> "fetch_url"
                        obj.has("code") && !obj.has("path") -> "run_python"
                        obj.has("command") -> "run_command"
                        obj.has("query") && !obj.has("path") -> "search_files"
                        obj.has("target") && obj.has("replacement") -> "edit_file"
                        obj.has("path") && obj.has("content") -> "write_file"
                        else -> null
                    }
                } else null
                if (canonical == null) return

                val rawArgs = when (val argVal = obj.opt("arguments") ?: obj.opt("args")) {
                    is JSONObject -> argVal
                    is String -> {
                        val s = argVal.trim()
                        if (s.startsWith("{")) {
                            try { JSONObject(sanitizeJsonControlChars(s)) } catch (_: Exception) { JSONObject() }
                        } else if (s.isNotEmpty()) {
                            when (canonical) {
                                "run_python" -> JSONObject().put("code", s)
                                "run_command" -> JSONObject().put("command", s)
                                "search_files", "web_search" -> JSONObject().put("query", s)
                                "fetch_url" -> JSONObject().put("url", s)
                                else -> JSONObject().put("path", s)
                            }
                        } else JSONObject()
                    }
                    else -> {
                        val flat = JSONObject()
                        val keys = obj.keys()
                        while (keys.hasNext()) {
                            val k = keys.next()
                            if (k !in setOf("name", "tool", "function", "id", "type")) {
                                flat.put(k, obj.get(k))
                            }
                        }
                        flat
                    }
                }
                val normArgs = normalizeToolArgs(canonical, rawArgs)
                if (!isPlaceholderToolCall(canonical, normArgs)) {
                    out.add(canonical to normArgs)
                }
            } catch (_: Exception) {}
        }

        val prefixedRegex = Regex(
            "(?i)\\b(read_file|view_file|cat|write_file|create_file|save_file|edit_file|replace_in_file|list_dir|list_directory|list_files|ls|search_files|grep|find_files|run_python|eval_python|exec_python|run_command|exec|shell|sh|bash|device_info|device_status|get_device_status|web_search|search_web|fetch_url|read_url|read_skill|load_skill|use_skill|write_skill|create_skill|save_skill|read_man|man|manual|manpage|install_tool|add_tool|register_tool|install_package|run_tool|invoke_tool|exec_tool|propose_learning|update_plan)\\b\\s*(?::|=|\\(|)\\s*(?=\\{)"
        )
        fun extractPrefixedToolCalls(segment: String) {
            for (pm in prefixedRegex.findAll(segment)) {
                val canonical = canonicalToolName(pm.groupValues[1]) ?: continue
                val rest = segment.substring(pm.range.last + 1)
                val jsonStr = extractBalancedJsonObjects(rest).firstOrNull() ?: continue
                try {
                    val argsObj = JSONObject(sanitizeJsonControlChars(jsonStr))
                    val normArgs = normalizeToolArgs(canonical, argsObj)
                    if (!isPlaceholderToolCall(canonical, normArgs)) {
                        out.add(canonical to normArgs)
                    }
                } catch (_: Exception) {}
            }
        }

        val pyCallRegex = Regex(
            "(?i)\\b(read_file|view_file|cat|write_file|create_file|save_file|edit_file|replace_in_file|list_dir|list_directory|list_files|ls|search_files|grep|find_files|run_python|eval_python|exec_python|run_command|exec|shell|sh|bash|device_info|device_status|get_device_status|web_search|search_web|fetch_url|read_url|read_skill|load_skill|use_skill|write_skill|create_skill|save_skill|read_man|man|manual|manpage|install_tool|add_tool|register_tool|install_package|run_tool|invoke_tool|exec_tool|propose_learning|update_plan)\\b\\s*\\("
        )
        fun extractPythonicToolCalls(segment: String) {
            for (pm in pyCallRegex.findAll(segment)) {
                val canonical = canonicalToolName(pm.groupValues[1]) ?: continue
                val openIdx = pm.range.last
                var j = openIdx + 1
                var depth = 1
                var inQuote: String? = null
                var esc = false
                while (j < segment.length && depth > 0) {
                    val c = segment[j]
                    if (inQuote != null) {
                        if (inQuote.length == 3) {
                            if (segment.startsWith(inQuote, j)) {
                                inQuote = null
                                j += 3
                                continue
                            }
                        } else if (esc) {
                            esc = false
                        } else if (c == '\\') {
                            esc = true
                        } else if (c == inQuote[0]) {
                            inQuote = null
                        }
                    } else {
                        if (segment.startsWith("\"\"\"", j)) {
                            inQuote = "\"\"\""
                            j += 3
                            continue
                        } else if (segment.startsWith("'''", j)) {
                            inQuote = "'''"
                            j += 3
                            continue
                        }
                        when (c) {
                            '"', '\'' -> inQuote = c.toString()
                            '(' -> depth++
                            ')' -> depth--
                        }
                    }
                    j++
                }
                if (depth != 0) continue
                val inner = segment.substring(openIdx + 1, j - 1).trim()
                if (inner.startsWith("{")) continue // already handled by prefixed JSON extractor

                // Split top-level comma arguments (respecting triple-quoted strings too)
                val parts = mutableListOf<String>()
                val curPart = StringBuilder()
                inQuote = null
                esc = false
                var parenDepth = 0
                var k = 0
                while (k < inner.length) {
                    val ch = inner[k]
                    if (inQuote != null) {
                        if (inQuote.length == 3 && inner.startsWith(inQuote, k)) {
                            curPart.append(inQuote)
                            inQuote = null
                            k += 3
                            continue
                        }
                        curPart.append(ch)
                        if (inQuote.length == 1) {
                            if (esc) esc = false
                            else if (ch == '\\') esc = true
                            else if (ch == inQuote[0]) inQuote = null
                        }
                    } else if (inner.startsWith("\"\"\"", k)) {
                        inQuote = "\"\"\""
                        curPart.append("\"\"\"")
                        k += 3
                        continue
                    } else if (inner.startsWith("'''", k)) {
                        inQuote = "'''"
                        curPart.append("'''")
                        k += 3
                        continue
                    } else {
                        when (ch) {
                            '"', '\'' -> {
                                inQuote = ch.toString()
                                curPart.append(ch)
                            }
                            '(' -> { parenDepth++; curPart.append(ch) }
                            ')' -> { if (parenDepth > 0) parenDepth--; curPart.append(ch) }
                            ',' -> if (parenDepth == 0) {
                                parts.add(curPart.toString().trim())
                                curPart.clear()
                            } else {
                                curPart.append(ch)
                            }
                            else -> curPart.append(ch)
                        }
                    }
                    k++
                }
                if (curPart.isNotEmpty()) parts.add(curPart.toString().trim())

                fun unquote(rawVal: String): String {
                    val v = rawVal.trim()
                    if (v.length >= 6 && ((v.startsWith("\"\"\"") && v.endsWith("\"\"\"")) || (v.startsWith("'''") && v.endsWith("'''")))) {
                        return v.substring(3, v.length - 3)
                    }
                    if (v.length >= 2 && ((v.startsWith("\"") && v.endsWith("\"")) || (v.startsWith("'") && v.endsWith("'")))) {
                        return v.substring(1, v.length - 1)
                            .replace("\\\"", "\"")
                            .replace("\\'", "'")
                            .replace("\\n", "\n")
                            .replace("\\\\", "\\")
                    }
                    return v
                }

                val argsObj = JSONObject()
                val positional = mutableListOf<String>()
                for (p in parts) {
                    if (p.isBlank()) continue
                    val eqIdx = p.indexOf('=')
                    if (eqIdx > 0 && p.substring(0, eqIdx).trim().matches(Regex("[A-Za-z_][A-Za-z0-9_]*"))) {
                        val k = p.substring(0, eqIdx).trim()
                        val v = unquote(p.substring(eqIdx + 1))
                        argsObj.put(k, v)
                    } else {
                        positional.add(unquote(p))
                    }
                }
                when (canonical) {
                    "list_dir" -> if (!argsObj.has("path")) argsObj.put("path", positional.firstOrNull() ?: "")
                    "read_file" -> if (positional.isNotEmpty() && !argsObj.has("path")) argsObj.put("path", positional[0])
                    "write_file" -> {
                        if (positional.isNotEmpty() && !argsObj.has("path")) argsObj.put("path", positional[0])
                        if (positional.size >= 2 && !argsObj.has("content")) argsObj.put("content", positional[1])
                    }
                    "edit_file" -> {
                        if (positional.isNotEmpty() && !argsObj.has("path")) argsObj.put("path", positional[0])
                        if (positional.size >= 2 && !argsObj.has("target")) argsObj.put("target", positional[1])
                        if (positional.size >= 3 && !argsObj.has("replacement")) argsObj.put("replacement", positional[2])
                    }
                    "search_files" -> if (positional.isNotEmpty() && !argsObj.has("query")) argsObj.put("query", positional[0])
                    "run_python" -> if (positional.isNotEmpty() && !argsObj.has("code")) argsObj.put("code", positional[0])
                    "run_command" -> if (positional.isNotEmpty() && !argsObj.has("command")) argsObj.put("command", positional[0])
                    "device_info" -> {}
                    "web_search" -> if (positional.isNotEmpty() && !argsObj.has("query")) argsObj.put("query", positional[0])
                    "fetch_url" -> if (positional.isNotEmpty() && !argsObj.has("url")) argsObj.put("url", positional[0])
                    "read_skill" -> if (positional.isNotEmpty() && !argsObj.has("name")) argsObj.put("name", positional[0])
                    "read_man" -> if (positional.isNotEmpty() && !argsObj.has("name")) argsObj.put("name", positional[0])
                    "install_tool" -> {
                        if (positional.isNotEmpty() && !argsObj.has("name")) argsObj.put("name", positional[0])
                        if (positional.size >= 2 && !argsObj.has("source")) argsObj.put("source", positional[1])
                    }
                    "run_tool" -> {
                        if (positional.isNotEmpty() && !argsObj.has("name")) argsObj.put("name", positional[0])
                        if (positional.size >= 2 && !argsObj.has("args")) argsObj.put("args", positional[1])
                    }
                    "write_skill" -> {
                        if (positional.isNotEmpty() && !argsObj.has("name")) argsObj.put("name", positional[0])
                        if (positional.size >= 2 && !argsObj.has("description")) argsObj.put("description", positional[1])
                        if (positional.size >= 3 && !argsObj.has("instructions")) argsObj.put("instructions", positional[2])
                    }
                }
                val normArgs = normalizeToolArgs(canonical, argsObj)
                if (!isPlaceholderToolCall(canonical, normArgs)) {
                    out.add(canonical to normArgs)
                }
            }
        }

        // 0. Native raw-code tags: <write_file path="...">...</write_file> & <edit_file path="...">...</edit_file>
        val codeTagCalls = ConversationalHarness.parseCodeTagCalls(text)
        for ((n, a) in codeTagCalls) {
            val normArgs = normalizeToolArgs(n, a)
            if (!isPlaceholderToolCall(n, normArgs)) {
                out.add(n to normArgs)
            }
        }
        if (out.isNotEmpty()) return out

        // 1. Standard or unclosed <tool_call>{...}(</tool_call>)?
        val xmlSegmentRegex = Regex("<tool_call>([\\s\\S]*?)(?:</tool_call>|$)")
        for (m in xmlSegmentRegex.findAll(text)) {
            val inner = m.groupValues[1]
            val prevCount = out.size
            for (jsonStr in extractBalancedJsonObjects(inner)) {
                tryAddJson(jsonStr, inferFromArgs = true)
            }
            if (out.size == prevCount) {
                tryAddJson(inner, inferFromArgs = true)
            }
            if (out.size == prevCount) {
                tryRepairTruncatedJson(inner)?.let { tryAddJson(it, inferFromArgs = true) }
            }
            if (out.size == prevCount) extractPrefixedToolCalls(inner)
            if (out.size == prevCount) extractPythonicToolCalls(inner)
        }
        if (out.isNotEmpty()) return out

        // 2. Fenced ```tool_call or ```json blocks (also catches `tool_name: {...}` or Pythonic calls inside fences)
        val fencedRegex = Regex("```(?:tool_call|json|python)?\\s*([\\s\\S]*?)```")
        for (m in fencedRegex.findAll(text)) {
            val inner = m.groupValues[1]
            val prevCount = out.size
            for (jsonStr in extractBalancedJsonObjects(inner)) {
                tryAddJson(jsonStr, inferFromArgs = true)
            }
            if (out.size == prevCount) {
                tryRepairTruncatedJson(inner)?.let { tryAddJson(it, inferFromArgs = true) }
            }
            if (out.size == prevCount) extractPrefixedToolCalls(inner)
            if (out.size == prevCount) extractPythonicToolCalls(inner)
        }
        if (out.isNotEmpty()) return out

        // 3. Prefixed `tool_name: {...}`, Pythonic `tool_name(...)`, standalone JSON, or single bash fence when tools were requested
        if (allowBareJson) {
            extractPrefixedToolCalls(text)
            if (out.isNotEmpty()) return out
            extractPythonicToolCalls(text)
            if (out.isNotEmpty()) return out
            for (jsonStr in extractBalancedJsonObjects(text)) {
                tryAddJson(jsonStr, inferFromArgs = false)
            }
            if (out.isEmpty()) {
                val pyMatch = Regex("```(?:python3?|py)\\s*\\n([\\s\\S]{1,800}?)```", RegexOption.IGNORE_CASE).find(text)
                if (pyMatch != null) {
                    val code = pyMatch.groupValues[1].trim()
                    if (code.isNotBlank() && !code.contains("<tool_call>")) {
                        val normArgs = normalizeToolArgs("run_python", JSONObject().put("code", code))
                        if (!isPlaceholderToolCall("run_python", normArgs)) {
                            out.add("run_python" to normArgs)
                        }
                    }
                }
            }
            if (out.isEmpty()) {
                val bashMatch = Regex("```(?:bash|sh|shell)\\s*\\n([\\s\\S]{1,160}?)```", RegexOption.IGNORE_CASE).find(text)
                if (bashMatch != null) {
                    val cmd = bashMatch.groupValues[1].trim()
                    if (cmd.isNotBlank() && cmd.lines().size <= 3 && !cmd.contains("<") && !cmd.contains(">")) {
                        val normArgs = normalizeToolArgs("run_command", JSONObject().put("command", cmd))
                        if (!isPlaceholderToolCall("run_command", normArgs)) {
                            out.add("run_command" to normArgs)
                        }
                    }
                }
            }
        }
        return out
    }

    fun runTurn(
        prompt: String,
        modelSpec: String,
        requestedConversationId: String? = null,
        priorMessages: JSONArray? = null,
        tempC: Double? = null,
        batteryPct: Int? = null,
        charging: Boolean = false,
        isCancelled: () -> Boolean = { false },
        onHeartbeat: (() -> Unit)? = null,
        maxSteps: Int = 10,
        autonomousMode: Boolean = false,
        onEvent: (JSONObject) -> Unit
    ): JSONObject {
        val cid = requestedConversationId?.takeIf { it.isNotBlank() } ?: ("gguf_" + UUID.randomUUID().toString().take(12))
        val toolsLog = JSONArray()
        var activePlanSteps = JSONArray()

        fun stepTitleFromTool(fnName: String, argsObj: JSONObject): String {
            val raw = actionLabel(fnName, argsObj).replace(Regex("(?:\\.\\.\\.|…)+$"), "").trim()
            return raw.replace(Regex("^Reading\\b", RegexOption.IGNORE_CASE), "Read")
                .replace(Regex("^Writing\\b", RegexOption.IGNORE_CASE), "Write")
                .replace(Regex("^Editing\\b", RegexOption.IGNORE_CASE), "Edit")
                .replace(Regex("^Listing\\b", RegexOption.IGNORE_CASE), "List")
                .replace(Regex("^Searching\\b", RegexOption.IGNORE_CASE), "Search")
                .replace(Regex("^Running\\b", RegexOption.IGNORE_CASE), "Run")
                .replace(Regex("^Installing\\b", RegexOption.IGNORE_CASE), "Install")
                .replace(Regex("^Checking\\b", RegexOption.IGNORE_CASE), "Check")
                .replace(Regex("^Creating\\b", RegexOption.IGNORE_CASE), "Create")
        }

        fun normalizePlanSteps(argsObj: JSONObject): JSONArray {
            val out = JSONArray()
            val arr = argsObj.optJSONArray("steps") ?: return out
            val curIdx = argsObj.optInt("current", -1)
            for (i in 0 until minOf(arr.length(), 12)) {
                when (val item = arr.opt(i)) {
                    is JSONObject -> {
                        val title = item.optString("title", item.optString("label", "")).trim()
                        val st = item.optString("status", if (i == 0) "in_progress" else "pending").trim().lowercase()
                        if (title.isNotBlank()) {
                            val normSt = if (st in setOf("pending", "in_progress", "done", "skipped", "failed")) st else "pending"
                            out.put(JSONObject().put("title", title).put("status", normSt))
                        }
                    }
                    is String -> {
                        val title = item.trim()
                        if (title.isNotBlank()) {
                            val st = when {
                                curIdx >= 0 && i < curIdx -> "done"
                                curIdx >= 0 && i == curIdx -> "in_progress"
                                curIdx < 0 && i == 0 -> "in_progress"
                                else -> "pending"
                            }
                            out.put(JSONObject().put("title", title).put("status", st))
                        }
                    }
                }
            }
            return out
        }

        // ---------------- Unified live checklist tracker ----------------
        // Each step: [title, status, touched("1" once a real tool ran for it)]
        val planSteps = mutableListOf<Array<String>>()
        val phasesLog = JSONArray()
        var activePhaseId: String? = null
        var activePhaseLabel = ""
        var activePhaseStartMs = 0L
        var phaseCounter = 0

        fun closeActivePhase() {
            val pid = activePhaseId ?: return
            val dur = maxOf(0L, System.currentTimeMillis() - activePhaseStartMs)
            val obj = JSONObject().put("id", pid).put("status", "done").put("label", activePhaseLabel).put("durationMs", dur)
            for (i in 0 until phasesLog.length()) {
                val p = phasesLog.optJSONObject(i)
                if (p?.optString("id") == pid) {
                    p.put("status", "done")
                    p.put("durationMs", dur)
                    break
                }
            }
            onEvent(JSONObject().put("phase", obj))
            activePhaseId = null
        }

        fun startFocusPhase(focus: String) {
            val clean = focus.trim()
            if (clean.isBlank() || clean == activePhaseLabel) return
            closeActivePhase()
            phaseCounter++
            val pid = "p_$phaseCounter"
            activePhaseId = pid
            activePhaseLabel = clean
            activePhaseStartMs = System.currentTimeMillis()
            val obj = JSONObject().put("id", pid).put("status", "running").put("label", clean)
            phasesLog.put(obj)
            onEvent(JSONObject().put("status", clean))
            onEvent(JSONObject().put("phase", obj))
        }
        val summaryTitleRx = Regex("^(?:summarize|verify\\s+and\\s+summarize|report|explain)", RegexOption.IGNORE_CASE)
        fun isSummaryStep(t: String) = summaryTitleRx.containsMatchIn(t)
        fun stepCategory(t: String): String = when {
            isSummaryStep(t) -> "summary"
            Regex("^(?:write|update|rewrite|edit|fix|create|convert|save)", RegexOption.IGNORE_CASE).containsMatchIn(t) -> "write"
            Regex("^(?:run|test|verify|execute)", RegexOption.IGNORE_CASE).containsMatchIn(t) -> "run"
            else -> "other"
        }
        fun toolCategory(fn: String): String = when (fn) {
            "write_file", "edit_file" -> "write"
            "run_command", "run_python" -> "run"
            else -> "other"
        }
        fun emitPlan() {
            val arr = JSONArray()
            for (s in planSteps) arr.put(JSONObject().put("title", s[0]).put("status", s[1]))
            activePlanSteps = arr
            onEvent(JSONObject().put("steps", JSONArray(arr.toString())))
        }
        fun planToolStart(fn: String, title: String) {
            if (planSteps.isEmpty()) {
                // A single tool needs no checklist; show one as soon as a second step starts
                if (toolsLog.length() == 0) return
                for (i in 0 until toolsLog.length()) {
                    val t = toolsLog.optJSONObject(i) ?: continue
                    val tn = t.optString("name")
                    if (tn == "update_plan") continue
                    val st = if (t.optString("status") == "error") "failed" else "done"
                    planSteps.add(arrayOf(stepTitleFromTool(tn, t.optJSONObject("args") ?: JSONObject()), st, "1"))
                }
                planSteps.add(arrayOf(title, "in_progress", "1"))
                planSteps.add(arrayOf("Summarize result", "pending", "0"))
                emitPlan()
                return
            }
            for (s in planSteps) if (isSummaryStep(s[0]) && s[1] == "in_progress") s[1] = "pending"
            val cat = toolCategory(fn)
            // Retry of the step that just failed (e.g. rewrite after a syntax error)
            val lastFinished = planSteps.indexOfLast { it[1] == "done" || it[1] == "failed" }
            if (lastFinished >= 0 && planSteps[lastFinished][1] == "failed" &&
                stepCategory(planSteps[lastFinished][0]) == cat &&
                planSteps.subList(lastFinished + 1, planSteps.size).none { it[2] == "1" }
            ) {
                for (s in planSteps) if (s[1] == "in_progress" && s[2] == "0") s[1] = "pending"
                planSteps[lastFinished][1] = "in_progress"
                emitPlan()
                return
            }
            for (s in planSteps) if (s[1] == "in_progress" && s[2] == "0") s[1] = "pending"
            val claimable = planSteps.indexOfFirst { it[1] == "pending" && it[2] == "0" && !isSummaryStep(it[0]) }
            if (claimable >= 0 && stepCategory(planSteps[claimable][0]).let { it == cat || it == "other" }) {
                planSteps[claimable][1] = "in_progress"
                planSteps[claimable][2] = "1"
            } else {
                val sIdx = planSteps.indexOfFirst { isSummaryStep(it[0]) }
                val insertAt = when {
                    claimable >= 0 -> claimable
                    sIdx >= 0 -> sIdx
                    else -> planSteps.size
                }
                planSteps.add(insertAt, arrayOf(title, "in_progress", "1"))
            }
            emitPlan()
        }
        fun planToolDone(ok: Boolean) {
            val idx = planSteps.indexOfFirst { it[1] == "in_progress" && it[2] == "1" && !isSummaryStep(it[0]) }
            if (idx < 0) return
            planSteps[idx][1] = if (ok) "done" else "failed"
            emitPlan()
        }
        fun planSummaryStart() {
            if (planSteps.isEmpty()) return
            if (planSteps.any { it[1] == "in_progress" && it[2] == "1" && !isSummaryStep(it[0]) }) return
            val sIdx = planSteps.indexOfFirst { isSummaryStep(it[0]) }
            if (sIdx >= 0 && planSteps[sIdx][1] != "in_progress") {
                planSteps[sIdx][1] = "in_progress"
                planSteps[sIdx][2] = "1"
                emitPlan()
            }
        }
        fun planFinalize() {
            if (planSteps.isEmpty()) return
            // Drop steps that never actually ran so the checklist only shows real work
            planSteps.removeAll { !isSummaryStep(it[0]) && it[2] == "0" }
            if (planSteps.none { !isSummaryStep(it[0]) }) {
                planSteps.clear()
                emitPlan()
                return
            }
            for (s in planSteps) {
                if (isSummaryStep(s[0]) || s[1] == "in_progress" || s[1] == "pending") s[1] = "done"
            }
            emitPlan()
        }

        // Keep Cloudflare / remote SSE streams alive during model load and long prompt prefill
        val hbExec = Executors.newSingleThreadScheduledExecutor()
        val hbTask = if (onHeartbeat != null) {
            hbExec.scheduleAtFixedRate({
                if (!isCancelled()) {
                    try { onHeartbeat.invoke() } catch (_: Exception) {}
                }
            }, 5, 5, TimeUnit.SECONDS)
        } else null

        try {
        val wasRunning = gguf.isRunning()
        onEvent(JSONObject().put("status", if (wasRunning) "Thinking…" else "Starting up…"))
        val (loaded, loadMsg) = gguf.ensureModelLoaded(
            modelSpec = modelSpec,
            tempC = tempC,
            batteryPct = batteryPct,
            charging = charging
        ) { _ ->
            onEvent(JSONObject().put("status", if (wasRunning) "Thinking…" else "Starting up…"))
        }
        if (!loaded) {
            val errReply = "Local GGUF error: $loadMsg"
            onEvent(JSONObject().put("delta", errReply))
            return JSONObject().put("reply", errReply).put("conversationId", cid).put("tools", toolsLog)
        }

        val modelKey = gguf.loadedModelPath ?: modelSpec
        // Default to compact <tool_call> / <write_file> mode for local GGUF
        var useCompat = compatModeModels[modelKey] ?: true

        // Build history from prior turns (backward scan so newest paired turns stay intact without merging old prompts)
        val rawHistory = ConversationalHarness.buildRecentHistoryWindow(
            priorMessages = priorMessages,
            maxMessages = 10,
            maxPerMessageChars = 960,
            maxTotalChars = 3800,
            includeToolsMemory = false,
            assistantCleaner = { stripPromptLeakArtifacts(it) }
        ).toMutableList()
        val lastPriorAssistantText: String? = rawHistory
            .lastOrNull { it.optString("role") == "assistant" }
            ?.optString("content")
            ?.takeIf { it.isNotBlank() }
        val cleanUserText = prompt.substringAfterLast("[User message]\n")
            .replace(Regex("^\\[From [^\\]]+\\]:\\s*"), "")
            .trim()
        val ambiguityQuestion = ConversationalHarness.checkWorkspaceAmbiguity(
            cleanUserText = cleanUserText,
            explicitFile = ConversationalHarness.extractExplicitFilename(cleanUserText),
            recentConvFile = ConversationalHarness.findConversationActiveFile(cleanUserText, priorMessages),
            workspaceDir = agy.workspaceDir
        )
        if (ambiguityQuestion != null) {
            onEvent(JSONObject().put("delta", ambiguityQuestion))
            return JSONObject().apply {
                put("reply", ambiguityQuestion)
                put("conversationId", cid)
                put("tools", toolsLog)
                put("steps", activePlanSteps)
            }
        }
        val intentPlan = ConversationalHarness.analyze(cleanUserText, priorMessages, agy.workspaceDir)
        val needsTools = intentPlan.needsTools
        val isToolListQuestion = intentPlan.kind == ConversationalHarness.IntentKind.TOOL_LIST_QUESTION
        val isRuntimeCapabilityQuestion = intentPlan.kind == ConversationalHarness.IntentKind.RUNTIME_CAPABILITY_QUESTION
        val isPureCapabilitiesQuestion = isToolListQuestion || isRuntimeCapabilityQuestion
        val isImperativeToolRequest = intentPlan.forceInitialPrefill
        val isModifyIntent = intentPlan.kind == ConversationalHarness.IntentKind.MODIFY_ACTIVE_CODE ||
            intentPlan.kind == ConversationalHarness.IntentKind.VERIFY_OR_RUN_ACTIVE
        val recentFile = intentPlan.activeFile
        val isCodeFlow = intentPlan.kind == ConversationalHarness.IntentKind.CREATE_OR_BUILD_CODE ||
            intentPlan.kind == ConversationalHarness.IntentKind.MODIFY_ACTIVE_CODE ||
            intentPlan.kind == ConversationalHarness.IntentKind.VERIFY_OR_RUN_ACTIVE

        // Fast, exact response for tool-inventory questions (<10ms, zero prefill delay, zero formatting glitch)
        if (isToolListQuestion) {
            val skillsBrief = loadSkillsBrief().ifBlank { "none installed yet" }
            val extBrief = extTools.listInstalledToolsBrief()
            val manNames = extTools.listManPageNames().joinToString(", ").ifBlank { "none" }
            val pyReady = agy.pythonRuntime.pythonBin.exists()
            val listReply = buildString {
                append("Here are my on-device tools:\n\n")
                append("- **Files:** `list_dir`, `read_file`, `write_file`, `edit_file`, `search_files`\n")
                append("- **PTY Shell & Code:** ")
                append(if (pyReady) "`run_python` (Python 3.14), " else "")
                append("`run_command` (real PTY: `bash`, `sh`, `pip`, `man`, `agy`, `.agents/bin/*`)\n")
                append("- **Extensible Tools & Man Pages:** `read_man`, `install_tool`, `run_tool`\n")
                append("- **Web & Device:** `web_search`, `fetch_url`, `device_info` (battery, RAM, storage)\n")
                append("- **Skills & Planning:** `read_skill`, `write_skill`, `propose_learning`, `update_steps`, `update_focus`\n")
                append("- **Registered tools (`.agents/tools/`):** $extBrief\n")
                append("- **Man pages (`.agents/man/`):** $manNames\n")
                append("- **Installed skills:** $skillsBrief")
            }
            onEvent(JSONObject().put("delta", listReply))
            return JSONObject().apply {
                put("reply", listReply)
                put("conversationId", cid)
                put("tools", toolsLog)
                put("steps", activePlanSteps)
            }
        }

        if (intentPlan.initialPlanSteps.size >= 2) {
            for ((title, st) in intentPlan.initialPlanSteps) planSteps.add(arrayOf(title, st, "0"))
            emitPlan()
        }

        val continuityCtx = agy.toolkit.memoryStore.buildContinuityContextBlock(
            conversationId = cid,
            priorMessages = priorMessages,
            keptVerbatimCount = rawHistory.size,
            maxChars = 1600
        )
        val matchedSkillCtx = if (!isPureCapabilitiesQuestion && needsTools) matchRelevantSkillContext(cleanUserText) else ""
        val workspaceCtx = if (!isPureCapabilitiesQuestion && (intentPlan.includeWorkspaceListing || intentPlan.includeActiveFileContent)) {
            ConversationalHarness.buildWorkspaceContextBlock(
                workspaceDir = agy.workspaceDir,
                activeFile = recentFile,
                includeListing = intentPlan.includeWorkspaceListing,
                includeActiveFileContent = intentPlan.includeActiveFileContent
            )
        } else ""
        val effectiveUserPrompt = when {
            isRuntimeCapabilityQuestion && !autonomousMode -> {
                "${prompt.take(2200)}\n\nEnvironment facts: Pre-bundled locally are Python 3.14 (via run_python or run_command), pip, bash, sh, and agy. NOT installed on this Android device: node, npm, npx, yarn, pnpm, apt, brew, docker. Answer the user's question directly and concisely in plain sentences without calling tools."
            }
            isToolListQuestion && !autonomousMode -> {
                val skillsDesc = loadSkillsBrief().ifBlank { "none installed yet" }
                "${prompt.take(2200)}\n\nEnvironment facts: Workspace tools are read_file, write_file, edit_file, list_dir, search_files, run_python (pre-bundled Python 3.14), run_command (bash, sh, pip, agy), device_info (battery/RAM/storage), web_search (live web search), fetch_url (read web pages), remember_memory, recall_memory, append_diary, read_skill, write_skill, and propose_learning. Installed skills: $skillsDesc. Answer directly in plain sentences without calling tools."
            }
            else -> buildString {
                if (continuityCtx.isNotBlank()) append(continuityCtx).append("\n")
                if (matchedSkillCtx.isNotBlank()) append(matchedSkillCtx)
                if (workspaceCtx.isNotBlank()) append(workspaceCtx).append("\n")
                append(prompt.take(2200))
                if (intentPlan.taskGuidance.isNotBlank() && !autonomousMode) {
                    append("\n\n").append(intentPlan.taskGuidance)
                }
            }
        }
        val userMsgObj = JSONObject().put("role", "user").put("content", effectiveUserPrompt)
        rawHistory.add(userMsgObj)

        val sysPrompt = buildSystemPrompt(includeCompatTools = useCompat)
        var activeToolPrefill = intentPlan.initialPrefill
        val toolsDef = toolDefinitions()
        var finalReply = ""
        var replyEmitted = false
        val seenToolCalls = HashSet<String>()
        val failedToolSigs = HashSet<String>()
        var forcePlainText = false
        var forceToolCallPrefill = false
        var lastWrittenScript: String? = null
        var autoVerifyCount = 0
        var autoFixCount = 0
        var echoRetryCount = 0
        var replanCount = 0
        val replanNotes = mutableListOf<String>()
        var historyCheckpoint = rawHistory.size
        var turnComplete = false

        fun appendAssistantToolCalls(calls: List<Triple<String, String, JSONObject>>) {
            if (useCompat) {
                val summary = calls.joinToString("\n") { (_, n, a) ->
                    if (n == "write_file") {
                        "<write_file path=\"${a.optString("path")}\">\n${a.optString("content").take(2600)}\n</write_file>"
                    } else {
                        "<tool_call>${JSONObject().put("name", n).put("arguments", a)}</tool_call>"
                    }
                }
                rawHistory.add(JSONObject().put("role", "assistant").put("content", summary))
            } else {
                val tc = JSONArray()
                for ((id, n, a) in calls) {
                    tc.put(
                        JSONObject().put("id", id).put("type", "function")
                            .put("function", JSONObject().put("name", n).put("arguments", a.toString()))
                    )
                }
                rawHistory.add(JSONObject().put("role", "assistant").put("content", "").put("tool_calls", tc))
            }
        }

        fun appendToolResult(callId: String, fnName: String, argsObj: JSONObject, ok: Boolean, output: String, hint: String) {
            val compactArgs = if (fnName == "write_file") {
                JSONObject().put("path", argsObj.optString("path")).toString()
            } else {
                argsObj.toString().take(240)
            }
            rawHistory.add(
                JSONObject()
                    .put("role", "tool")
                    .put("tool_call_id", callId)
                    .put("name", fnName)
                    .put("tool_ok", ok)
                    .put("tool_args", compactArgs)
                    .put("tool_hint", hint)
                    .put("user_goal", cleanUserText.take(160))
                    .put("content", ConversationalHarness.compactToolObservation(fnName, output))
            )
        }

        /** Executes one real tool call with live UI events, console tracing, and checklist tracking. */
        fun runTool(fnName: String, argsObj: JSONObject, precomputed: Pair<Boolean, String>? = null): Pair<Boolean, String> {
            val label = actionLabel(fnName, argsObj)
            planToolStart(fnName, stepTitleFromTool(fnName, argsObj))
            onEvent(JSONObject().put("status", label))
            onEvent(
                JSONObject().put(
                    "tool",
                    JSONObject().put("status", "running").put("name", fnName).put("label", label).put("args", argsObj)
                )
            )
            val t0 = System.currentTimeMillis()
            val logSummary = when (fnName) {
                "run_python" -> "python3 << ${argsObj.optString("code").replace("\n", "; ").take(180)}"
                "run_command" -> "$ ${argsObj.optString("command").take(180)}"
                "write_file" -> "write_file ${argsObj.optString("path")} (${argsObj.optString("content").length} chars)"
                else -> "$fnName ${argsObj.toString().take(180)}"
            }
            NodeLog.add("[tool] $logSummary")
            val (ok, output) = precomputed ?: executeTool(fnName, argsObj, isCancelled)
            val toolMs = maxOf(0L, System.currentTimeMillis() - t0)
            val outTag = when (fnName) {
                "run_python" -> "python"
                "run_command" -> "sh"
                "web_search", "fetch_url" -> "web"
                else -> "tool"
            }
            logToolOutputToConsole(outTag, output)
            NodeLog.add("[tool] ${if (ok) "OK" else "FAILED"} $fnName (${toolMs}ms)")
            val doneTool = JSONObject()
                .put("status", if (ok) "done" else "error")
                .put("name", fnName)
                .put("label", label)
                .put("args", argsObj)
                .put("output", output.take(4000))
                .put("durationMs", toolMs)
            agy.toolkit.attachToolEditMeta(doneTool, fnName, argsObj, output)
            toolsLog.put(doneTool)
            onEvent(JSONObject().put("tool", doneTool))
            planToolDone(ok)
            if (!ok) {
                val sig = "$fnName:$argsObj"
                if (failedToolSigs.add(sig)) {
                    // Allow one retry of a fixed/retried signature instead of aborting via duplicate guard
                    seenToolCalls.remove(sig)
                }
            }
            return ok to output
        }

        val attemptedInstalls = HashSet<String>()

        /** Installs Python packages via pip (preferring binary wheels, falling back to pure-Python source wheels/sdists). */
        fun installModules(modules: List<String>): Boolean {
            val fresh = modules.filter { attemptedInstalls.add(it) }
            if (fresh.isEmpty()) return false
            val pipNames = fresh.map { ConversationalHarness.pipNameFor(it) }.distinct()
            val args = JSONObject().put("command", "pip install --prefer-binary --no-input ${pipNames.joinToString(" ")}")
            val id = "pip_${attemptedInstalls.size}"
            appendAssistantToolCalls(listOf(Triple(id, "run_command", args)))
            seenToolCalls.add("run_command:$args")
            val (ok, out) = runTool("run_command", args)
            appendToolResult(id, "run_command", args, ok, out, "")
            return ok && findMissingPythonModules(fresh, isCancelled).isEmpty()
        }

        fun stdlibRewriteHint(path: String, modules: List<String>): String {
            val alts = modules.joinToString("; ") { m ->
                val alt = ConversationalHarness.stdlibAlternativeFor(m)
                if (alt != null) "$m -> $alt" else "$m -> Python standard library only"
            }
            return "These packages cannot be installed on this Android device ($alts). Rewrite the complete $path using only the Python standard library inside <write_file path=\"$path\">...</write_file>."
        }

        fun scheduleFix(path: String) {
            autoFixCount++
            forceToolCallPrefill = true
            activeToolPrefill = "<write_file path=\"$path\">\n"
        }

        /** Escalates repeated or structural failures into a fresh KV-rolled-back Re-plan turn. */
        fun escalateToReplan(diagnosis: ConversationalHarness.FailureDiagnosis, targetPath: String?) {
            replanCount++
            replanNotes.add(diagnosis.summary)
            onEvent(JSONObject().put("status", "Re-planning strategy…"))
            onEvent(
                JSONObject().put(
                    "phase",
                    JSONObject()
                        .put("id", "replan")
                        .put("status", "done")
                        .put("label", "Re-planned: ${diagnosis.summary.take(72)}")
                        .put("durationMs", 0L)
                )
            )
            while (rawHistory.size > historyCheckpoint) {
                rawHistory.removeAt(rawHistory.size - 1)
            }
            rawHistory.add(
                JSONObject().put("role", "user").put(
                    "content",
                    "[Re-plan Diagnosis]\nRoot cause: ${diagnosis.summary}\nNew strategy: ${diagnosis.repairGuidance}"
                )
            )
            if (!targetPath.isNullOrBlank()) {
                forceToolCallPrefill = true
                activeToolPrefill = "<write_file path=\"$targetPath\">\n"
            } else if (intentPlan.kind == ConversationalHarness.IntentKind.RUN_PYTHON_SNIPPET) {
                forceToolCallPrefill = true
                activeToolPrefill = "<tool_call>{\"name\":\"run_python\",\"arguments\":{\"code\":\""
            }
        }

        /**
         * After a runnable script is saved, the harness itself runs it (no extra model round): fast,
         * exact command, real output.
         */
        fun verifyWrittenScript(step: Int, path: String) {
            val writtenFile = resolveWorkspaceFile(path)
            val body = try { writtenFile.readText(Charsets.UTF_8) } catch (_: Exception) { "" }
            val runCmd = ConversationalHarness.runCommandForFile(path)
            if (!ConversationalHarness.isSafeToAutoVerify(path, body) || autoVerifyCount >= 3) {
                turnComplete = true
                return
            }
            if (ConversationalHarness.scriptUsesInteractiveStdin(path, body)) {
                if (useCompat) {
                    autoVerifyCount++
                    forceToolCallPrefill = true
                    activeToolPrefill = "<tool_call>{\"name\":\"run_command\",\"arguments\":{\"command\":\"printf '"
                    rawHistory.add(
                        JSONObject().put("role", "user").put(
                            "content",
                            "$path reads input from stdin. Test it now with run_command by piping realistic sample input, e.g. printf 'Alice\\n' | $runCmd"
                        )
                    )
                } else {
                    turnComplete = true
                }
                return
            }
            autoVerifyCount++
            // Acquire missing third-party packages before running (explore -> acquire -> verify)
            if (path.endsWith(".py", ignoreCase = true)) {
                val missing = findMissingPythonModules(ConversationalHarness.pythonImports(body), isCancelled)
                if (missing.isNotEmpty() && !installModules(missing)) {
                    if (useCompat && autoFixCount < 2) {
                        scheduleFix(path)
                        rawHistory.add(JSONObject().put("role", "user").put("content", stdlibRewriteHint(path, missing)))
                    } else {
                        turnComplete = true
                    }
                    return
                }
            }
            val runArgs = JSONObject().put("command", runCmd)
            val runId = "auto_${step}_$autoVerifyCount"
            appendAssistantToolCalls(listOf(Triple(runId, "run_command", runArgs)))
            seenToolCalls.add("run_command:$runArgs")
            val (rok, rout) = runTool("run_command", runArgs)
            if (rok) {
                if (path.endsWith(".py", ignoreCase = true) &&
                    ConversationalHarness.commandOutputBody(rout).isBlank() &&
                    Regex("\\b(print|say|show|display|output|greet|calculate|compute|list|count|format|draw)\\b", RegexOption.IGNORE_CASE).containsMatchIn(cleanUserText)
                ) {
                    val entryFixed = ConversationalHarness.repairUninvokedPythonEntry(body)
                    if (entryFixed != null) {
                        writtenFile.writeText(entryFixed, Charsets.UTF_8)
                        appendToolResult(runId, "run_command", runArgs, true, rout, "")
                        val reverifyId = "auto_entry_${step}_$autoVerifyCount"
                        appendAssistantToolCalls(listOf(Triple(reverifyId, "run_command", runArgs)))
                        val (rok2, rout2) = runTool("run_command", runArgs)
                        appendToolResult(reverifyId, "run_command", runArgs, rok2, rout2, "")
                        turnComplete = true
                        return
                    }
                }
                appendToolResult(runId, "run_command", runArgs, true, rout, "")
                turnComplete = true
                return
            }
            val missingMod = ConversationalHarness.missingModuleFromError(rout)
            if (missingMod != null && missingMod !in attemptedInstalls) {
                appendToolResult(runId, "run_command", runArgs, false, rout, "")
                if (installModules(listOf(missingMod)) && autoVerifyCount < 3) {
                    seenToolCalls.remove("run_command:$runArgs")
                    verifyWrittenScript(step, path)
                } else if (useCompat && autoFixCount < 2) {
                    scheduleFix(path)
                    rawHistory.add(JSONObject().put("role", "user").put("content", stdlibRewriteHint(path, listOf(missingMod))))
                } else {
                    turnComplete = true
                }
                return
            }
            val baseDiag = ConversationalHarness.diagnoseFailure("run_command", runArgs, rout, autoFixCount + 1)
            val diag = if (baseDiag.kind == ConversationalHarness.FailureKind.WRONG_API_SIGNATURE && path.endsWith(".py", ignoreCase = true)) {
                val apis = inspectPythonModules(ConversationalHarness.pythonImports(body), isCancelled)
                if (apis.isNotEmpty()) {
                    baseDiag.copy(repairGuidance = "${baseDiag.repairGuidance} Available module API: ${apis.joinToString("; ")}.")
                } else baseDiag
            } else baseDiag

            if (useCompat && diag.shouldEscalateReplan && replanCount == 0) {
                appendToolResult(runId, "run_command", runArgs, false, rout, "")
                autoFixCount++
                escalateToReplan(diag, path)
            } else if (autoFixCount < 2) {
                var researchNote = ""
                if (autoFixCount >= 1 && diag.kind != ConversationalHarness.FailureKind.SYNTAX_ERROR) {
                    // The first fix didn't work: research the error with the web before trying again
                    val errLine = rout.lines().map { it.trim() }.lastOrNull { Regex("(?:Error|Exception|error:)").containsMatchIn(it) }.orEmpty().take(140)
                    if (errLine.isNotBlank()) {
                        val q = JSONObject().put("query", "${if (path.endsWith(".py")) "python" else "bash"} $errLine")
                        val qid = "research_${step}"
                        appendAssistantToolCalls(listOf(Triple(qid, "web_search", q)))
                        seenToolCalls.add("web_search:$q")
                        val (sok, sout) = runTool("web_search", q)
                        appendToolResult(qid, "web_search", q, sok, sout, "")
                        if (sok) researchNote = " Use the web search results above to choose the right fix."
                    }
                }
                if (useCompat) {
                    scheduleFix(path)
                    appendToolResult(
                        runId, "run_command", runArgs, false, rout,
                        "Running `$runCmd` failed (${diag.summary}). ${diag.repairGuidance} Output the complete corrected file inside <write_file path=\"$path\">...</write_file>.$researchNote"
                    )
                } else {
                    autoFixCount++
                    appendToolResult(
                        runId, "run_command", runArgs, false, rout,
                        "Running `$runCmd` failed (${diag.summary}). ${diag.repairGuidance} Call write_file on \"$path\" with the corrected code.$researchNote"
                    )
                }
            } else {
                appendToolResult(runId, "run_command", runArgs, false, rout, "")
                turnComplete = true
            }
        }

        // ---------------- Direct (model-free) action: args fully known from the user's words ----------------
        val direct = if (!isPureCapabilitiesQuestion) {
            ConversationalHarness.directActionFor(intentPlan, cleanUserText, agy.workspaceDir)
        } else null
        val solveDepth = ConversationalHarness.classifySolveDepth(intentPlan, cleanUserText, direct != null)
        var exploreBriefText = ""

        // ---------------- Stage 1: Parallel Read-Only Explore & Resource Acquisition ----------------
        val exploreKinds = setOf(
            ConversationalHarness.IntentKind.CREATE_OR_BUILD_CODE,
            ConversationalHarness.IntentKind.MODIFY_ACTIVE_CODE,
            ConversationalHarness.IntentKind.RUN_PYTHON_SNIPPET,
            ConversationalHarness.IntentKind.GENERAL_AGENTIC
        )
        val runExploreForShell = intentPlan.kind == ConversationalHarness.IntentKind.RUN_SHELL_COMMAND &&
            (ConversationalHarness.requestedPythonModules(cleanUserText).isNotEmpty() ||
                ConversationalHarness.requestedCliTools(cleanUserText).isNotEmpty())
        if (direct == null && !isPureCapabilitiesQuestion && (intentPlan.kind in exploreKinds || runExploreForShell) && !isCancelled()) {
            val exploreT0 = System.currentTimeMillis()
            onEvent(JSONObject().put("status", "Exploring options…"))
            val requestedMods = LinkedHashSet<String>(ConversationalHarness.requestedPythonModules(cleanUserText))
            requestedMods.addAll(discoverMentionedSiteModules(cleanUserText))
            if (isModifyIntent && recentFile != null && recentFile.endsWith(".py", ignoreCase = true)) {
                val activeBody = try { resolveWorkspaceFile(recentFile).readText(Charsets.UTF_8) } catch (_: Exception) { "" }
                requestedMods.addAll(ConversationalHarness.pythonImports(activeBody))
            }
            val requestedClis = ConversationalHarness.requestedCliTools(cleanUserText)
            val availableClis = requestedClis.filter { isCliOnDevicePath(it) }
            val missingClis = requestedClis.filter { !isCliOnDevicePath(it) }
            val foreign = ConversationalHarness.requestedForeignRuntime(cleanUserText)
            val matchedSkillName = Regex("\\[Skill hint:\\s*([^\\]]+)\\]").find(matchedSkillCtx)?.groupValues?.get(1)?.trim().orEmpty()
            val prefetchUrl = ConversationalHarness.extractPrefetchUrl(cleanUserText)
            val researchQuery = if (prefetchUrl == null) ConversationalHarness.needsWebResearchBeforeCode(cleanUserText) else null

            val filesFuture = CompletableFuture.supplyAsync {
                ConversationalHarness.discoverRelevantWorkspaceFiles(cleanUserText, agy.workspaceDir)
            }
            val memoryFuture = CompletableFuture.supplyAsync { loadLearnedMemory() }
            val missingModsFuture = CompletableFuture.supplyAsync {
                findMissingPythonModules(requestedMods.toList(), isCancelled)
            }
            val matchedFiles = filesFuture.join()
            val learnedJson = memoryFuture.join()

            val showExploreStep = isCodeFlow || requestedMods.isNotEmpty() || requestedClis.isNotEmpty() ||
                foreign != null || matchedFiles.isNotEmpty() || prefetchUrl != null || researchQuery != null
            if (showExploreStep) {
                if (planSteps.isEmpty()) planSteps.add(arrayOf("Summarize result", "pending", "0"))
                for (s in planSteps) if (s[1] == "in_progress" && s[2] == "0") s[1] = "pending"
                planSteps.add(0, arrayOf("Explore workspace and tools", "in_progress", "1"))
                emitPlan()
            }
            val missingMods = missingModsFuture.join()
            if (showExploreStep) {
                // Close the assessment row before any pip/fetch/search tool runs so planToolStart/Done track them cleanly
                planSteps[0][1] = "done"
                emitPlan()
            }

            val installedMods = mutableListOf<String>()
            val unavailableMods = mutableListOf<String>()
            if (missingMods.isNotEmpty()) {
                if (installModules(missingMods)) {
                    installedMods.addAll(missingMods)
                } else {
                    val stillMissing = findMissingPythonModules(missingMods, isCancelled)
                    installedMods.addAll(missingMods - stillMissing.toSet())
                    unavailableMods.addAll(stillMissing)
                }
            }

            var fetchedCtx = ""
            if (!isCancelled() && !prefetchUrl.isNullOrBlank()) {
                val fArgs = JSONObject().put("url", prefetchUrl)
                val fid = "explore_fetch"
                appendAssistantToolCalls(listOf(Triple(fid, "fetch_url", fArgs)))
                seenToolCalls.add("fetch_url:$fArgs")
                val (fok, fout) = runTool("fetch_url", fArgs)
                appendToolResult(fid, "fetch_url", fArgs, fok, fout, "")
                if (fok) fetchedCtx = fout.take(1200)
            } else if (!isCancelled() && !researchQuery.isNullOrBlank()) {
                val sArgs = JSONObject().put("query", researchQuery)
                val sid = "explore_search"
                appendAssistantToolCalls(listOf(Triple(sid, "web_search", sArgs)))
                seenToolCalls.add("web_search:$sArgs")
                val (sok, sout) = runTool("web_search", sArgs)
                appendToolResult(sid, "web_search", sArgs, sok, sout, "")
                if (sok) fetchedCtx = sout.take(1200)
            }

            val availableRequestedMods = requestedMods.filter { it !in unavailableMods }
            val moduleApis = if (!isCancelled() && availableRequestedMods.isNotEmpty()) {
                inspectPythonModules(availableRequestedMods, isCancelled)
            } else emptyList()
            recordLearnedMemory(moduleApis, unavailableMods)
            val liveApiPkgs = moduleApis.map { it.substringBefore(':').trim().lowercase() }.toSet()

            // Unified extensible tool + man-page discovery across all languages/tools
            val promptTokens = cleanUserText.lowercase()
                .split(Regex("[^a-z0-9_-]+"))
                .filter { it.length >= 2 }
                .toSet()
            val extManifests = extTools.listToolManifests()
            val matchedExtTools = extManifests.filter { obj ->
                val tName = obj.name.lowercase()
                val tDesc = obj.description.lowercase()
                tName.isNotBlank() && (tName in promptTokens || promptTokens.any { it in tName || it in tDesc })
            }
            val matchedManPages = extTools.listManPageNames().filter { it.lowercase() in promptTokens }
            val extToolHints = buildList {
                if (matchedExtTools.isNotEmpty()) {
                    add(
                        "Registered tools matching request: " + matchedExtTools.joinToString("; ") { obj ->
                            "${obj.name} (${obj.kind}) — ${obj.description.take(80)}"
                        }
                    )
                } else if (extManifests.isNotEmpty()) {
                    add("Registered extensible tools: " + extManifests.take(12).joinToString(", ") { it.name })
                }
                if (matchedManPages.isNotEmpty()) {
                    add("Man pages available via read_man/man: ${matchedManPages.joinToString(", ")}")
                }
            }

            val learnedHints = (extToolHints + ConversationalHarness.formatLearnedMemoryHints(cleanUserText, learnedJson))
                .filterNot { hint ->
                    hint.startsWith("Learned API — ") &&
                        hint.removePrefix("Learned API — ").substringBefore(':').trim().lowercase() in liveApiPkgs
                }

            val exploreMs = maxOf(0L, System.currentTimeMillis() - exploreT0)
            val assessParts = buildList {
                add("Assessed tools")
                if (matchedFiles.isNotEmpty()) add("${matchedFiles.size} file(s)")
                if (installedMods.isNotEmpty()) add("installed ${installedMods.joinToString(", ")}")
                if (unavailableMods.isNotEmpty()) add("stdlib fallback for ${unavailableMods.joinToString(", ")}")
                if (missingClis.isNotEmpty()) add("fallback for ${missingClis.joinToString(", ")}")
                if (fetchedCtx.isNotBlank()) add("web context")
            }
            onEvent(
                JSONObject().put(
                    "phase",
                    JSONObject()
                        .put("id", "explore")
                        .put("status", "done")
                        .put("label", assessParts.joinToString(" · "))
                        .put("durationMs", exploreMs)
                )
            )

            val brief = ConversationalHarness.buildExploreBrief(
                ConversationalHarness.ExploreReport(
                    availableClis = availableClis,
                    missingClis = missingClis,
                    installedModules = installedMods,
                    unavailableModules = unavailableMods,
                    foreignRuntime = foreign,
                    matchedFiles = matchedFiles,
                    matchedSkill = matchedSkillName,
                    fetchedContext = fetchedCtx,
                    moduleApis = moduleApis,
                    learnedHints = learnedHints
                )
            )
            exploreBriefText = brief
            userMsgObj.put("content", brief + "\n" + userMsgObj.optString("content"))
            // Restore the first planned action as the active step
            planSteps.firstOrNull { it[1] == "pending" && it[2] == "0" && !isSummaryStep(it[0]) }?.let {
                it[1] = "in_progress"
                emitPlan()
            }
        }

        // ---------------- Stage 2: Explicit Plan -> Execute Split (DEEP_SYSTEMATIC) ----------------
        if (solveDepth == ConversationalHarness.SolveDepth.DEEP_SYSTEMATIC &&
            direct == null &&
            gguf.engineBackend == "atmosphere-engine" &&
            useCompat &&
            !isCancelled()
        ) {
            val planT0 = System.currentTimeMillis()
            onEvent(JSONObject().put("status", "Planning approach…"))
            val planHistory = ArrayList(rawHistory.dropLast(1))
            planHistory.add(
                JSONObject().put("role", "user")
                    .put("content", ConversationalHarness.buildPlannerPrompt(cleanUserText, exploreBriefText))
            )
            val planReq = JSONObject().apply {
                put("model", gguf.loadedModelName ?: "local-gguf")
                put("conversation_id", cid)
                put("messages", buildNormalizedMessages(sysPrompt, planHistory, true))
                put("temperature", 0.2)
                put("top_k", 40)
                put("top_p", 0.9)
                put("repeat_penalty", 1.08)
                put("max_tokens", 180)
                put("stop", JSONArray().put("</plan>"))
                put("assistant_prefill", "<plan>\n1. ")
                put("agy_mode", "plan")
                put("cache_prompt", true)
                put("stream", true)
            }
            try {
                val planRes = callLlamaServerStream(
                    planReq,
                    isCancelled,
                    onHeartbeat,
                    holdAllProseDeltas = true,
                    bufferAllProse = true,
                    onEngineStatus = { st -> onEvent(JSONObject().put("status", st)) }
                ) {}
                val structured = ConversationalHarness.parseStructuredPlan(planRes.content)
                val planMs = maxOf(0L, System.currentTimeMillis() - planT0)
                if (structured != null) {
                    planSteps.clear()
                    structured.steps.forEachIndexed { idx, sTitle ->
                        planSteps.add(arrayOf(sTitle, if (idx == 0) "in_progress" else "pending", "0"))
                    }
                    if (planSteps.none { isSummaryStep(it[0]) }) {
                        planSteps.add(arrayOf("Summarize verified result", "pending", "0"))
                    }
                    emitPlan()
                    onEvent(
                        JSONObject().put(
                            "phase",
                            JSONObject()
                                .put("id", "plan")
                                .put("status", "done")
                                .put("label", "Planned ${structured.steps.size} steps")
                                .put("durationMs", planMs)
                        )
                    )
                    val planBlock = buildString {
                        append("[Execution Plan]\n")
                        structured.steps.forEachIndexed { idx, st -> append("${idx + 1}. $st\n") }
                        structured.verifyCommand?.let { append("Verify: $it\n") }
                        if (structured.replanTriggers.isNotEmpty()) {
                            append("Re-plan if: ").append(structured.replanTriggers.joinToString("; ")).append("\n")
                        }
                        append("[/Execution Plan]\n\n")
                    }
                    userMsgObj.put("content", planBlock + userMsgObj.optString("content"))
                }
            } catch (_: Exception) {
            }
        }

        historyCheckpoint = rawHistory.size

        if (direct != null && !isCancelled()) {
            val callId = "direct_0"
            appendAssistantToolCalls(listOf(Triple(callId, direct.tool, direct.args)))
            seenToolCalls.add("${direct.tool}:${direct.args}")
            var (ok, output) = runTool(direct.tool, direct.args)
            var directRepairNote = ""
            val fixTarget = intentPlan.activeFile
            // A simple syntax slip in an existing script is repaired locally and re-run before involving the model
            if (!ok && direct.fixOnFailure && !fixTarget.isNullOrBlank() &&
                Regex("SyntaxError|IndentationError|TabError|syntax error", RegexOption.IGNORE_CASE).containsMatchIn(output)
            ) {
                val (repOk, _, repNote) = checkAndRepairScript(resolveWorkspaceFile(fixTarget), isCancelled)
                if (repOk && repNote.isNotBlank()) {
                    appendToolResult(callId, direct.tool, direct.args, false, output, "")
                    val retryId = "direct_1"
                    appendAssistantToolCalls(listOf(Triple(retryId, direct.tool, direct.args)))
                    val retry = runTool(direct.tool, direct.args)
                    ok = retry.first
                    output = retry.second
                    if (ok) directRepairNote = "\n\nI first fixed a small syntax slip in `$fixTarget` ($repNote)."
                }
            }
            if (!ok && direct.fixOnFailure && useCompat && !fixTarget.isNullOrBlank()) {
                lastWrittenScript = fixTarget
                scheduleFix(fixTarget)
                appendToolResult(
                    callId, direct.tool, direct.args, false, output,
                    "Running `$fixTarget` failed with the error above. Fix the bug and output the complete corrected file inside <write_file path=\"$fixTarget\">...</write_file>."
                )
            } else if (hasCustomSystemPrompt()) {
                appendToolResult(
                    callId, direct.tool, direct.args, ok, output,
                    "Summarize the outcome above for the user in your configured persona without pasting raw shell commands or stderr logs."
                )
            } else {
                appendToolResult(callId, direct.tool, direct.args, ok, output, "")
                finalReply = ConversationalHarness.formatDirectReply(direct.tool, direct.args, ok, output, intentPlan.kind) + directRepairNote
                onEvent(JSONObject().put("delta", finalReply))
                replyEmitted = true
                turnComplete = true
            }
        }

        for (step in 0 until maxSteps.coerceIn(1, 16)) {
            if (turnComplete || isCancelled()) break
            onEvent(JSONObject().put("status", if (toolsLog.length() == 0) "Thinking…" else "Analyzing…"))
            onHeartbeat?.invoke()
            if (toolsLog.length() > 0 && !forceToolCallPrefill) planSummaryStart()

            val usePrefillNow = (step == 0 && isImperativeToolRequest && toolsLog.length() == 0) || forceToolCallPrefill
            val bufferFinalProse = toolsLog.length() > 0

            fun buildReq(compat: Boolean): JSONObject {
                val msgs = buildNormalizedMessages(
                    if (compat == useCompat) sysPrompt else buildSystemPrompt(includeCompatTools = compat),
                    rawHistory,
                    compat
                )
                val useAssistantPrefill = compat &&
                    gguf.engineBackend == "atmosphere-engine" &&
                    !forcePlainText &&
                    !isPureCapabilitiesQuestion &&
                    activeToolPrefill.isNotBlank() &&
                    usePrefillNow
                val useToolListPrefill = compat &&
                    gguf.engineBackend == "atmosphere-engine" &&
                    step == 0 &&
                    isToolListQuestion
                val isCodeWritePrefill = useAssistantPrefill && (
                    activeToolPrefill.startsWith("<write_file", ignoreCase = true) ||
                        activeToolPrefill.startsWith("<edit_file", ignoreCase = true) ||
                        activeToolPrefill.contains("\"run_python\"")
                    )
                return JSONObject().apply {
                    put("model", gguf.loadedModelName ?: "local-gguf")
                    put("conversation_id", cid)
                    put("messages", msgs)
                    if (!compat && needsTools && !forcePlainText && !isPureCapabilitiesQuestion) {
                        put("tools", toolsDef)
                        put("tool_choice", "auto")
                    }
                    val stepTemp = when {
                        isCodeWritePrefill -> if (autoFixCount > 0) 0.42 else 0.25
                        useAssistantPrefill -> 0.15
                        useToolListPrefill -> 0.25
                        echoRetryCount > 0 -> 0.45
                        bufferFinalProse -> 0.3
                        else -> 0.65
                    }
                    put("temperature", stepTemp)
                    put("top_k", 64)
                    put("repeat_penalty", if (echoRetryCount > 0) 1.16 else 1.08)
                    put("top_p", 0.95)
                    val maxTok = when {
                        isCodeWritePrefill -> 960
                        useAssistantPrefill -> 384
                        bufferFinalProse -> 360
                        else -> 768
                    }
                    put("max_tokens", maxTok)
                    if (compat) {
                        put("stop", JSONArray().put("</tool_call>").put("</write_file>").put("</edit_file>"))
                    }
                    if (useAssistantPrefill) {
                        put("assistant_prefill", activeToolPrefill)
                        if (compat && gguf.engineBackend == "atmosphere-engine") {
                            if (activeToolPrefill.startsWith("<write_file", ignoreCase = true) ||
                                activeToolPrefill.startsWith("<edit_file", ignoreCase = true)
                            ) {
                                put("agy_mode", "code_tag")
                            } else if (activeToolPrefill.startsWith("<tool_call>")) {
                                put("agy_mode", "tool_json")
                            }
                        }
                    } else if (useToolListPrefill) {
                        put("assistant_prefill", "Here are my on-device tools:\n- ")
                    }
                    put("cache_prompt", true)
                    put("stream", true)
                }
            }

            val handleEngineStatus: (String) -> Unit = { st -> onEvent(JSONObject().put("status", st)) }
            val activeEndpoint = "${gguf.baseUrl}/v1/chat/completions"
            val activeBearer = ""

            val turnRes = try {
                val abortEarly = forcePlainText
                val canChainTools = !forcePlainText && !isPureCapabilitiesQuestion
                val holdProse = useCompat && canChainTools && (
                    usePrefillNow || step > 0 || bufferFinalProse || (needsTools && !recentFile.isNullOrBlank())
                    )
                val stopOnJson = useCompat && canChainTools
                var res = callLlamaServerStream(
                    buildReq(useCompat),
                    isCancelled,
                    onHeartbeat,
                    abortOnToolCall = abortEarly,
                    holdAllProseDeltas = holdProse || bufferFinalProse,
                    stopOnCompleteToolCall = stopOnJson,
                    bufferAllProse = bufferFinalProse,
                    onEngineStatus = handleEngineStatus,
                    endpointUrl = activeEndpoint,
                    bearerToken = activeBearer
                ) { tok ->
                    onEvent(JSONObject().put("delta", tok))
                }
                if (res.httpCode == 400 && !useCompat) {
                    NodeLog.add("[agent] Endpoint rejected native tools/roles (HTTP 400); switching $modelKey to universal compat mode.")
                    useCompat = true
                    compatModeModels[modelKey] = true
                    res = callLlamaServerStream(
                        buildReq(true),
                        isCancelled,
                        onHeartbeat,
                        abortOnToolCall = abortEarly,
                        holdAllProseDeltas = true,
                        stopOnCompleteToolCall = canChainTools,
                        bufferAllProse = bufferFinalProse,
                        onEngineStatus = handleEngineStatus,
                        endpointUrl = activeEndpoint,
                        bearerToken = activeBearer
                    ) { tok ->
                        onEvent(JSONObject().put("delta", tok))
                    }
                }
                if (res.httpCode !in 200..299) {
                    throw RuntimeException("llama-server HTTP ${res.httpCode}: ${res.errorText.take(300)}")
                }
                res
            } catch (e: Exception) {
                finalReply = "Local GGUF inference error: ${e.message}"
                onEvent(JSONObject().put("delta", finalReply))
                replyEmitted = true
                break
            }
            forceToolCallPrefill = false

            val contentText = turnRes.content
            val nativeCalls = turnRes.toolCalls

            val callsToRun = mutableListOf<Triple<String, String, JSONObject>>() // callId, name, args
            if (!forcePlainText && !isPureCapabilitiesQuestion) {
                if (nativeCalls.length() > 0) {
                    for (i in 0 until nativeCalls.length()) {
                        val tc = nativeCalls.optJSONObject(i) ?: continue
                        val fn = tc.optJSONObject("function") ?: continue
                        val callId = tc.optString("id").ifBlank { "call_${step}_$i" }
                        val canonical = canonicalToolName(fn.optString("name").trim()) ?: continue
                        val argsObj = try { JSONObject(fn.optString("arguments", "{}")) } catch (_: Exception) { JSONObject() }
                        val normArgs = normalizeToolArgs(canonical, argsObj)
                        if (!isPlaceholderToolCall(canonical, normArgs)) {
                            callsToRun.add(Triple(callId, canonical, normArgs))
                        }
                    }
                } else if (
                    contentText.contains("<write_file", ignoreCase = true) ||
                    contentText.contains("<edit_file", ignoreCase = true) ||
                    contentText.contains("<tool_call>") ||
                    contentText.contains("```") ||
                    needsTools
                ) {
                    parseFallbackToolCalls(contentText, allowBareJson = needsTools).forEachIndexed { idx, (n, a) ->
                        callsToRun.add(Triple("xml_${step}_$idx", n, a))
                    }
                }
            }

            if (callsToRun.isEmpty()) {
                val claimsUnexecuted = toolsLog.length() == 0 && !isPureCapabilitiesQuestion && !forcePlainText &&
                    ConversationalHarness.claimsUnexecutedAction(contentText)
                if (step == 0 && useCompat && (isImperativeToolRequest || claimsUnexecuted) && contentText.isNotBlank() && contentText.length < 900) {
                    val rePlan = ConversationalHarness.analyze("$cleanUserText $contentText", priorMessages, agy.workspaceDir)
                    activeToolPrefill = rePlan.initialPrefill.ifBlank { "<tool_call>{\"name\":\"" }
                    forceToolCallPrefill = true
                    rawHistory.add(JSONObject().put("role", "assistant").put("content", contentText.trim()))
                    rawHistory.add(
                        JSONObject().put("role", "user").put(
                            "content",
                            "You have not executed any tool yet. Perform the action now using <write_file path=\"...\">...</write_file> or <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call>."
                        )
                    )
                    continue
                }
                var stripped = stripPromptLeakArtifacts(stripLeadingMetaPreamble(contentText)).trim()
                if (toolsLog.length() > 0) {
                    // Final answer after real tools: never trust an echo or a claim about work that didn't happen
                    val groundedOk = ConversationalHarness.isGroundedFinalReply(stripped, cleanUserText, lastPriorAssistantText, toolsLog)
                    if ((!hasCustomSystemPrompt() && isCodeFlow) || !groundedOk) {
                        val grounded = if (hasCustomSystemPrompt()) {
                            ConversationalHarness.buildCleanToolFallback(toolsLog)
                        } else {
                            ConversationalHarness.buildGroundedSummary(toolsLog, agy.workspaceDir, isModifyIntent)
                        }
                        if (grounded.isNotBlank()) {
                            if (stripped.isNotBlank()) NodeLog.add("[gguf] Replaced ungrounded final reply with tool-verified summary.")
                            stripped = grounded
                        }
                    }
                } else if (!turnRes.streamedDeltas && echoRetryCount == 0 && !isPureCapabilitiesQuestion &&
                    ConversationalHarness.isDegenerateEchoReply(stripped, cleanUserText, lastPriorAssistantText)
                ) {
                    echoRetryCount++
                    rawHistory.add(
                        JSONObject().put("role", "user").put(
                            "content",
                            "Do not repeat earlier messages or echo the question. Give a clear, direct, factual answer to the user's latest message now."
                        )
                    )
                    continue
                }
                if (isToolListQuestion) {
                    val toolMentions = listOf(
                        "read_file", "write_file", "edit_file", "list_dir", "search_files",
                        "run_python", "run_command", "device_info", "web_search", "fetch_url",
                        "read_skill", "write_skill", "propose_learning"
                    ).count { stripped.contains(it, ignoreCase = true) }
                    if (toolMentions < 3) {
                        val skillsList = loadSkillNames().joinToString(", ").ifBlank { "none" }
                        val inventory = buildString {
                            append("\n\n**Files:** `list_dir`, `read_file`, `write_file`, `edit_file`, `search_files`\n")
                            append("**Code & Shell:** `run_python` (bundled Python 3.14), `run_command` (bundled `bash`, `sh`, `pip`, `agy`)\n")
                            append("**Web & Device:** `web_search`, `fetch_url`, `device_info` (battery/RAM/storage)\n")
                            append("**Skills:** `read_skill`, `write_skill`, `propose_learning`\n")
                            append("**Installed skills:** `$skillsList`")
                        }
                        if (turnRes.streamedDeltas) {
                            onEvent(JSONObject().put("delta", inventory))
                        }
                        stripped = if (stripped.isBlank()) inventory.trim() else "$stripped$inventory"
                    }
                }
                finalReply = stripped.ifBlank { "(Empty response from local GGUF model)" }
                if (!turnRes.streamedDeltas) {
                    onEvent(JSONObject().put("delta", finalReply))
                }
                replyEmitted = true
                break
            }

            if (isPureCapabilitiesQuestion && step == 0) {
                rawHistory.add(JSONObject().put("role", "assistant").put("content", contentText.ifBlank { "(attempted tool call)" }))
                rawHistory.add(JSONObject().put("role", "user").put("content", "Do not call tools; answer the user's question directly in plain text."))
                forcePlainText = true
                continue
            }

            val freshCalls = callsToRun.filter { (_, n, a) -> seenToolCalls.add("$n:${a}") }
            if (freshCalls.isEmpty()) {
                if (toolsLog.length() > 0) {
                    // Repeating an identical action adds nothing: finish with what actually happened
                    turnComplete = true
                    break
                }
                rawHistory.add(JSONObject().put("role", "assistant").put("content", contentText.ifBlank { "(duplicate tool call)" }))
                rawHistory.add(JSONObject().put("role", "user").put("content", "Do not call tools; answer the user directly in plain text."))
                forcePlainText = true
                continue
            }

            appendAssistantToolCalls(freshCalls)

            val readOnlyTools = setOf("read_file", "list_dir", "search_files", "device_info", "web_search", "fetch_url", "read_skill")
            val readBatch = freshCalls.filter { it.second in readOnlyTools }
            val precomputedReads: Map<String, Pair<Boolean, String>> =
                if (readBatch.size >= 2 && !isCancelled()) {
                    readBatch.map { (cidItem, fnItem, argsItem) ->
                        cidItem to CompletableFuture.supplyAsync { executeTool(fnItem, argsItem, isCancelled) }
                    }.associate { (cidItem, fut) -> cidItem to fut.join() }
                } else {
                    emptyMap()
                }

            for ((callId, fnName, argsObj) in freshCalls) {
                if (isCancelled()) break
                if (fnName == "update_focus") {
                    val focus = argsObj.optString("focus", argsObj.optString("label", "")).trim()
                    if (focus.isNotBlank()) startFocusPhase(focus)
                    appendToolResult(callId, fnName, JSONObject(), true, "Focus updated.", "")
                    continue
                }
                if (fnName == "update_plan") {
                    val parsed = normalizePlanSteps(argsObj)
                    if (parsed.length() > 0) {
                        planSteps.clear()
                        for (i in 0 until parsed.length()) {
                            val o = parsed.optJSONObject(i) ?: continue
                            val st = o.optString("status", "pending")
                            planSteps.add(arrayOf(o.optString("title"), st, if (st == "done" || st == "failed" || st == "skipped") "1" else "0"))
                        }
                        if (planSteps.none { isSummaryStep(it[0]) }) planSteps.add(arrayOf("Summarize result", "pending", "0"))
                        emitPlan()
                    }
                    appendToolResult(callId, fnName, JSONObject(), true, "Steps updated (${planSteps.size}). Execute the next step now.", "")
                    continue
                }

                val (ok, output) = runTool(fnName, argsObj, precomputedReads[callId])

                when (fnName) {
                    "write_file", "edit_file" -> {
                        // File contents changed -> allow re-running & re-reading it in later verification steps
                        seenToolCalls.removeAll { it.startsWith("run_command:") || it.startsWith("read_file:") }
                        val writtenPath = argsObj.optString("path").trim()
                        val runnable = ConversationalHarness.isRunnableScript(writtenPath)
                        if (runnable) lastWrittenScript = writtenPath
                        if (ok) {
                            appendToolResult(callId, fnName, argsObj, true, output, "File saved and syntax-checked.")
                            if (runnable && (intentPlan.preferAutoVerifyWrite || isCodeFlow)) {
                                verifyWrittenScript(step, writtenPath)
                            } else if (isCodeFlow || runnable) {
                                turnComplete = true
                            }
                        } else if (writtenPath.isNotBlank()) {
                            val diag = ConversationalHarness.diagnoseFailure(fnName, argsObj, output, autoFixCount + 1)
                            if (useCompat && diag.shouldEscalateReplan && replanCount == 0) {
                                appendToolResult(callId, fnName, argsObj, false, output, "")
                                autoFixCount++
                                escalateToReplan(diag, writtenPath)
                            } else if (autoFixCount < 2) {
                                if (useCompat) {
                                    scheduleFix(writtenPath)
                                    appendToolResult(
                                        callId, fnName, argsObj, false, output,
                                        "${diag.summary}. ${diag.repairGuidance} Output the complete corrected file inside <write_file path=\"$writtenPath\">...</write_file>."
                                    )
                                } else {
                                    autoFixCount++
                                    appendToolResult(
                                        callId, fnName, argsObj, false, output,
                                        "${diag.summary}. ${diag.repairGuidance} Call write_file on \"$writtenPath\" with the corrected code."
                                    )
                                }
                            } else {
                                appendToolResult(callId, fnName, argsObj, false, output, "")
                                turnComplete = true
                            }
                        } else {
                            appendToolResult(callId, fnName, argsObj, false, output, "")
                            turnComplete = true
                        }
                    }
                    "run_python" -> {
                        val pyCode = argsObj.optString("code")
                        if (ok) {
                            appendToolResult(callId, fnName, argsObj, true, output, "")
                            if (intentPlan.kind == ConversationalHarness.IntentKind.RUN_PYTHON_SNIPPET) {
                                turnComplete = true
                            }
                        } else {
                            val missingMod = ConversationalHarness.missingModuleFromError(output)
                            if (missingMod != null && missingMod !in attemptedInstalls) {
                                appendToolResult(callId, fnName, argsObj, false, output, "")
                                if (installModules(listOf(missingMod))) {
                                    val rerunId = "rerun_py_${step}"
                                    appendAssistantToolCalls(listOf(Triple(rerunId, "run_python", argsObj)))
                                    val (rok, rout) = runTool("run_python", argsObj)
                                    appendToolResult(rerunId, "run_python", argsObj, rok, rout, "")
                                    if (rok && intentPlan.kind == ConversationalHarness.IntentKind.RUN_PYTHON_SNIPPET) {
                                        turnComplete = true
                                    }
                                } else if (useCompat && autoFixCount < 2) {
                                    autoFixCount++
                                    forceToolCallPrefill = true
                                    activeToolPrefill = "<tool_call>{\"name\":\"run_python\",\"arguments\":{\"code\":\""
                                    val alt = ConversationalHarness.stdlibAlternativeFor(missingMod)
                                    val hint = if (alt != null) "Use $alt instead of $missingMod." else "Use only Python standard library modules."
                                    rawHistory.add(
                                        JSONObject().put("role", "user").put(
                                            "content",
                                            "Package `$missingMod` could not be installed on this Android device. $hint Re-run via run_python."
                                        )
                                    )
                                }
                            } else {
                                val baseDiag = ConversationalHarness.diagnoseFailure("run_python", argsObj, output, autoFixCount + 1)
                                val apis = inspectPythonModules(ConversationalHarness.pythonImports(pyCode), isCancelled)
                                val diag = if (apis.isNotEmpty()) {
                                    baseDiag.copy(repairGuidance = "${baseDiag.repairGuidance} Available module API: ${apis.joinToString("; ")}.")
                                } else baseDiag
                                if (useCompat && diag.shouldEscalateReplan && replanCount == 0) {
                                    appendToolResult(callId, fnName, argsObj, false, output, "")
                                    autoFixCount++
                                    escalateToReplan(diag, null)
                                } else if (autoFixCount < 2) {
                                    autoFixCount++
                                    if (useCompat) {
                                        forceToolCallPrefill = true
                                        activeToolPrefill = "<tool_call>{\"name\":\"run_python\",\"arguments\":{\"code\":\""
                                    }
                                    appendToolResult(
                                        callId, fnName, argsObj, false, output,
                                        "${diag.summary}. ${diag.repairGuidance} Re-run with run_python."
                                    )
                                } else {
                                    appendToolResult(callId, fnName, argsObj, false, output, "")
                                }
                            }
                        }
                    }
                    "run_command" -> {
                        val cmd = argsObj.optString("command")
                        val targetScript = lastWrittenScript ?: recentFile
                        val targetsScript = !targetScript.isNullOrBlank() && cmd.contains(targetScript)
                        if (ok) {
                            appendToolResult(callId, fnName, argsObj, true, output, "")
                            if (targetsScript || isCodeFlow) turnComplete = true
                        } else if (ConversationalHarness.missingModuleFromError(output)?.let { it !in attemptedInstalls } == true) {
                            val mod = ConversationalHarness.missingModuleFromError(output)!!
                            appendToolResult(callId, fnName, argsObj, false, output, "")
                            if (installModules(listOf(mod))) {
                                // Resource acquired: re-run the exact same command
                                val rerunId = "rerun_${step}"
                                appendAssistantToolCalls(listOf(Triple(rerunId, "run_command", argsObj)))
                                val (rok, rout) = runTool("run_command", argsObj)
                                appendToolResult(rerunId, "run_command", argsObj, rok, rout, "")
                                if (rok && (targetsScript || isCodeFlow)) turnComplete = true
                            } else if (useCompat && autoFixCount < 2 && targetsScript && ConversationalHarness.isRunnableScript(targetScript)) {
                                scheduleFix(targetScript)
                                rawHistory.add(JSONObject().put("role", "user").put("content", stdlibRewriteHint(targetScript, listOf(mod))))
                            }
                        } else {
                            val diag = ConversationalHarness.diagnoseFailure("run_command", argsObj, output, autoFixCount + 1)
                            if (useCompat && diag.shouldEscalateReplan && replanCount == 0 && targetsScript && ConversationalHarness.isRunnableScript(targetScript)) {
                                appendToolResult(callId, fnName, argsObj, false, output, "")
                                autoFixCount++
                                escalateToReplan(diag, targetScript)
                            } else if (diag.kind == ConversationalHarness.FailureKind.INTERACTIVE_EOF && targetsScript) {
                                appendToolResult(
                                    callId, fnName, argsObj, false, output,
                                    "The script raised EOFError because stdin is closed. Re-run it with piped sample input (e.g. printf 'Alice\\n' | $cmd), or update it with <write_file path=\"$targetScript\"> to handle EOFError."
                                )
                            } else if (autoFixCount < 2 && targetsScript && ConversationalHarness.isRunnableScript(targetScript)) {
                                if (useCompat) {
                                    scheduleFix(targetScript)
                                    appendToolResult(
                                        callId, fnName, argsObj, false, output,
                                        "Running `$targetScript` failed (${diag.summary}). ${diag.repairGuidance} Output the complete corrected file inside <write_file path=\"$targetScript\">...</write_file>."
                                    )
                                } else {
                                    autoFixCount++
                                    appendToolResult(
                                        callId, fnName, argsObj, false, output,
                                        "Running `$targetScript` failed (${diag.summary}). ${diag.repairGuidance} Call write_file on \"$targetScript\" with the corrected code."
                                    )
                                }
                            } else {
                                appendToolResult(callId, fnName, argsObj, ok, output, "")
                            }
                        }
                    }
                    else -> appendToolResult(callId, fnName, argsObj, ok, output, "")
                }
                if (forceToolCallPrefill) break // a corrective step is queued; handle it before any further calls
            }
            if (turnComplete && forceToolCallPrefill) turnComplete = false
        }

        if (!replyEmitted && !isCancelled()) {
            planSummaryStart()
            val cleanedFinal = stripPromptLeakArtifacts(stripLeadingMetaPreamble(finalReply)).trim()
            val grounded = if (hasCustomSystemPrompt()) {
                ConversationalHarness.buildCleanToolFallback(toolsLog)
            } else {
                ConversationalHarness.buildGroundedSummary(toolsLog, agy.workspaceDir, isModifyIntent, replanNotes)
            }
            finalReply = grounded.ifBlank { cleanedFinal.ifBlank { "(Empty response from local GGUF model)" } }
            onEvent(JSONObject().put("delta", finalReply))
        }

        closeActivePhase()
        planFinalize()
        return JSONObject().apply {
            put("reply", finalReply)
            put("conversationId", cid)
            put("tools", toolsLog)
            put("phases", phasesLog)
            put("steps", activePlanSteps)
        }
        } finally {
            hbTask?.cancel(true)
            hbExec.shutdownNow()
        }
    }
}
