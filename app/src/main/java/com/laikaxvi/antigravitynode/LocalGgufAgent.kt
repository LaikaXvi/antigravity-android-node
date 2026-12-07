package com.laikaxvi.antigravitynode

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
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/**
 * Full Antigravity agentic framework for on-disk local GGUF models.
 *
 * Provides parity with the cloud `agy` PTY runtime:
 *  - Live Antigravity working reports (`status`, `tool` events, diff stats `(+N/-M lines)`, streaming `delta`)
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
    // Cache models whose Jinja template rejects native OpenAI `tools` or `system` role
    private val compatModeModels = ConcurrentHashMap<String, Boolean>()

    companion object {
        const val DEFAULT_SYSTEM_PROMPT =
            "You are Antigravity, a friendly and knowledgeable AI assistant running locally on this Android device. Answer the user directly in natural sentences without meta preambles or repeating system instructions."
        private val LEGACY_SYSTEM_PROMPTS = setOf(
            "You are Antigravity, a friendly and knowledgeable AI assistant running locally on this Android device. Speak directly and naturally in complete sentences, and never begin replies with meta preambles such as \"Here's my response:\".",
            "You are Antigravity, a helpful and clear AI assistant running locally on Android. Answer naturally in complete sentences. Use tools immediately for file or code tasks.",
            "You are Antigravity, a fast and helpful AI assistant running locally on Android. Answer clearly and concisely.",
            "You are Antigravity, a knowledgeable and friendly AI assistant running locally on this Android device. Give natural, helpful, complete answers in full sentences."
        )

        private val KNOWN_TOOLS = setOf(
            "read_file", "view_file", "write_file", "edit_file",
            "list_dir", "search_files", "run_python", "run_command", "device_info",
            "web_search", "fetch_url",
            "read_skill", "write_skill", "propose_learning", "update_plan"
        )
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
            systemPromptFile.exists() && systemPromptFile.readText(Charsets.UTF_8).isNotBlank()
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
                val head = md.readText(Charsets.UTF_8).take(400)
                Regex("(?m)^description:\\s*(.+)$").find(head)?.groupValues?.get(1)?.trim()?.take(140) ?: ""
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
        for (f in files.take(8)) {
            val text = try { f.readText(Charsets.UTF_8).take(300).replace("\n", " ") } catch (_: Exception) { continue }
            sb.append("- ").append(f.nameWithoutExtension).append(": ").append(text).append("\n")
        }
        return sb.toString()
    }

    private fun promptNeedsTools(prompt: String, priorMessages: JSONArray? = null): Boolean {
        val toolWordRegex = Regex(
            "\\b(file|files|read|write|edit|code|run|python|bash|sh|shell|cmd|command|skill|skills|proposal|propose|learn|workspace|folder|dir|directory|search|list|create|make|build|fix|script|agent\\.md|tool|tools|check|show|open|delete|remove|rename|move|save|note|find|test|debug|git|install|pip|ls|cat|mkdir|grep|execute|do it|go ahead|try it|pwd|cwd|working|uname|whoami|hostname|df|free|ps|env|print|path|tree|head|tail|wc|curl|ping|ip|apk|gguf|web|google|internet|online|website|url|http|https|news|weather|latest|current|today|price|look\\s+up|lookup|fetch|browse|research)\\b",
            RegexOption.IGNORE_CASE
        )
        if (toolWordRegex.containsMatchIn(prompt)) return true
        // If recent conversation already involved files/tools, keep tools enabled for follow-ups like "yes" or "do it"
        if (priorMessages != null) {
            val start = (priorMessages.length() - 4).coerceAtLeast(0)
            for (i in start until priorMessages.length()) {
                val c = priorMessages.optJSONObject(i)?.optString("content").orEmpty()
                if (c.contains("<tool_call>") || toolWordRegex.containsMatchIn(c)) return true
            }
        }
        return false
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
                    "Use run_command with \"\$PYTHON_BIN\" -m pip install --target \"\$PYTHON_SITE\" <pkg> for Python packages, or write_skill to save a reusable skill. Call read_skill({\"name\":\"self-extend\"}) for full steps."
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

    private fun buildSystemPrompt(includeCompatTools: Boolean = false): String {
        val basePrompt = getSystemPrompt()
        val rules = loadRulesSummary()
        return buildString {
            append(basePrompt)
            if (rules.isNotBlank()) append("\nRules:\n").append(rules)
            if (includeCompatTools) {
                val skillNames = loadSkillNames().joinToString(", ").ifBlank { "none" }
                append("\n\nAvailable local tools (workspace: ").append(agy.workspaceDir.absolutePath)
                append("; bundled: Python 3.14, pip, bash, sh, agy; not installed: node, npm, docker):\n")
                append("- list_dir(path), read_file(path), write_file(path, content), edit_file(path, target, replacement), search_files(query)\n")
                append("- run_python(code), run_command(command), device_info()\n")
                append("- web_search(query), fetch_url(url) (search the live web and read web pages for current/unknown info)\n")
                append("- read_skill(name), write_skill(name, description, instructions), propose_learning(title, kind, rationale, content), update_plan(steps)\n")
                append("Installed skills: ").append(skillNames).append("\n")
                append("Work step-by-step to solve tasks completely: use web_search/fetch_url when you lack up-to-date facts, run bash/sh or python3 scripts via run_command/run_python (and install pure-Python libraries or language interpreters via pip), and call one tool at a time with <tool_call>{\"name\":\"TOOL\",\"arguments\":{...}}</tool_call>. If a step fails, diagnose the error and try a corrective step before answering. Only reply in plain text once the task is verified complete or for normal conversation/questions about your tools.")
            }
        }
    }

    private fun findRecentWorkspaceFile(priorMessages: JSONArray?): String? {
        if (priorMessages == null) return null
        val fileRegex = Regex("\\b([A-Za-z0-9_.-]+\\.(?:py|sh|bash|zsh|txt|md|json|js|ts|jsx|tsx|kt|java|c|cpp|h|go|rs|rb|lua|sql|html|css|yml|yaml|toml|csv|log))\\b")
        val start = (priorMessages.length() - 6).coerceAtLeast(0)
        for (i in (priorMessages.length() - 1) downTo start) {
            val pm = priorMessages.optJSONObject(i) ?: continue
            val tools = pm.optJSONArray("tools")
            if (tools != null) {
                for (ti in (tools.length() - 1) downTo 0) {
                    val t = tools.optJSONObject(ti) ?: continue
                    val tn = t.optString("name")
                    if (tn in setOf("write_file", "edit_file", "read_file", "view_file")) {
                        val p = t.optJSONObject("args")?.optString("path")?.trim().orEmpty()
                        if (p.isNotBlank()) return p
                    }
                }
            }
            val content = pm.optString("content")
            val m = fileRegex.findAll(content).lastOrNull()
            if (m != null) return m.groupValues[1]
        }
        return null
    }

    private fun inferToolPrefill(cleanUserText: String, recentFile: String? = null): String {
        val t = cleanUserText.trim()
        if (Regex("\\b(fetch_url|read_url)\\b|https?://\\S+", RegexOption.IGNORE_CASE).containsMatchIn(t)) {
            return "<tool_call>{\"name\":\"fetch_url\",\"arguments\":{\"url\":\""
        }
        if (Regex("\\b(web_search|search_web)\\b|\\b(search\\s+the\\s+web|web\\s+search|search\\s+online|google\\b|look\\s+up\\b[^?!\\n]{0,40}\\b(online|web|internet)?|latest\\s+news|current\\s+price|weather\\s+in|find\\s+out\\s+online|research\\s+online)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t) &&
            !Regex("\\b(workspace|files?|dir|directory|folder)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)) {
            return "<tool_call>{\"name\":\"web_search\",\"arguments\":{\"query\":\""
        }
        if (Regex("\\bwrite_skill\\b|\\b(create|write|make|add|save|build|new)\\b[^?!\\n]{0,35}\\bskill\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)) {
            return "<tool_call>{\"name\":\"write_skill\",\"arguments\":{\"name\":\""
        }
        if (Regex("\\bread_skill\\b|\\b(read|load|open|inspect|view|show)\\b[^?!\\n]{0,30}\\bskill\\b", RegexOption.IGNORE_CASE).containsMatchIn(t) &&
            !Regex("\\b(what|which|list|current|installed)\\b[^?!\\n]{0,25}\\bskills\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)) {
            return "<tool_call>{\"name\":\"read_skill\",\"arguments\":{\"name\":\""
        }
        if (Regex("\\bpropose_learning\\b|\\bpropose\\b[^?!\\n]{0,30}\\b(rule|skill|learning)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)) {
            return "<tool_call>{\"name\":\"propose_learning\",\"arguments\":{\"title\":\""
        }
        if (Regex("\\bdevice_info\\b|\\b(battery|ram|memory|thermal|temperature|storage|disk\\s+space|device\\s+status|telemetry|phone\\s+status)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t) &&
            !Regex("\\b(run|execute|df|free|ps|bash|shell|python)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)) {
            return "<tool_call>{\"name\":\"device_info\",\"arguments\":{"
        }
        val namesExplicitFile = Regex("\\b[\\w-]+\\.[a-z0-9]{1,5}\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)
        val wantsAddOrModifyCode = Regex(
            "\\b(add|put|insert|append|prepend|implement|define|include|edit|modify|update|replace|change|patch|fix)\\b[^?!\\n]{0,55}\\b(function|method|class|loop|code|snippet|line|lines|print|console|to\\s+it|in\\s+it|into\\s+it|file|script|note|[\\w-]+\\.[a-z0-9]{1,5})\\b",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(t)
        if (wantsAddOrModifyCode) {
            if (!namesExplicitFile && !recentFile.isNullOrBlank()) {
                val rf = resolveWorkspaceFile(recentFile)
                val safePath = JSONObject.quote(recentFile)
                return if (rf.exists() && rf.length() > 2500L) {
                    "<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"path\":$safePath,\"target\":\""
                } else {
                    "<tool_call>{\"name\":\"write_file\",\"arguments\":{\"path\":$safePath,\"content\":\""
                }
            }
            if (Regex("\\bedit_file\\b|\\b(edit|modify|update|replace|change|patch)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)) {
                return "<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"path\":\""
            }
            return "<tool_call>{\"name\":\"write_file\",\"arguments\":{\"path\":\""
        }
        if (Regex("\\bedit_file\\b|\\b(edit|modify|update|replace|change|patch)\\b[^?!\\n]{0,40}\\b(file|script|code|note|[\\w-]+\\.[a-z0-9]{1,5})\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)) {
            return "<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"path\":\""
        }
        if (Regex("\\bwrite_file\\b|\\b(write|create|make|save|generate)\\b[^?!\\n]{0,40}\\b(text\\s+file|test\\s+file|python\\s+file|bash\\s+file|bash\\s+script|shell\\s+script|sh\\s+file|file|note|script|document|doc|markdown|json|[\\w-]+\\.[a-z0-9]{1,5})\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)) {
            return "<tool_call>{\"name\":\"write_file\",\"arguments\":{\"path\":\""
        }
        if (Regex("\\b(read_file|view_file)\\b|\\b(read|view|open|cat|show|print|display|contents?\\s+of)\\b[^?!\\n]{0,40}\\b(file|readme|log|script|code|[\\w-]+\\.[a-z0-9]{1,5})\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)) {
            return "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\""
        }
        if (Regex("\\bsearch_files\\b|\\b(search|grep|find)\\b[^?!\\n]{0,40}\\b(for|in|across|files?|workspace|code|text|pattern)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)) {
            return "<tool_call>{\"name\":\"search_files\",\"arguments\":{\"query\":\""
        }
        if (Regex("\\blist_dir\\b|\\b(list|show|see|check|what(?:'s|\\s+is|\\s+are)\\s+(?:in|inside))\\b[^?!\\n]{0,40}\\b(files?|dir|directory|folder|workspace)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t) &&
            !Regex("\\b(run|execute|pwd|uname|whoami|python3?|bash|pip|install|delete|remove|rm|mkdir)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)) {
            return "<tool_call>{\"name\":\"list_dir\",\"arguments\":{\"path\":\""
        }
        if (!namesExplicitFile && !recentFile.isNullOrBlank() &&
            Regex("\\b(run|execute|test)\\s+(?:it|that|the\\s+(?:file|script))\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)
        ) {
            if (recentFile.endsWith(".py", ignoreCase = true)) {
                return "<tool_call>{\"name\":\"run_command\",\"arguments\":{\"command\":\"python3 $recentFile"
            }
            if (recentFile.endsWith(".sh", ignoreCase = true) || recentFile.endsWith(".bash", ignoreCase = true)) {
                return "<tool_call>{\"name\":\"run_command\",\"arguments\":{\"command\":\"bash $recentFile"
            }
            return "<tool_call>{\"name\":\"run_command\",\"arguments\":{\"command\":\""
        }
        val wantsPythonExec = Regex("\\brun_python\\b|\\b(?:use|with|in|using|run|execute)\\s+python3?\\b|\\bpython3?\\s+(?:code|script|snippet)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t) &&
            !Regex("\\b(pip|install|--version|-V|npm|node|nodejs|npx|yarn|pnpm|apt|brew|docker|[\\w-]+\\.py)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)
        if (wantsPythonExec) {
            return "<tool_call>{\"name\":\"run_python\",\"arguments\":{\"code\":\""
        }
        if (Regex("\\brun_command\\b|\\b(run|execute|exec|bash|shell|terminal|command|cmd|pwd|ls|uname|whoami|df|free|ps|env|uptime|date|echo|delete|remove|rm|mkdir|pip|install|python3?|cpu|ip|network)\\b|\\b(print|show|get|what(?:'s|\\s+is))\\b[^?!\\n]{0,30}\\b(current\\s+working\\s+directory|working\\s+directory|cwd|path)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)) {
            return "<tool_call>{\"name\":\"run_command\",\"arguments\":{\"command\":\""
        }
        return "<tool_call>{\"name\":\""
    }

    private fun stripPromptLeakArtifacts(raw: String): String {
        var s = raw.replace(Regex("<system>[\\s\\S]*?</system>"), "")
        s = s.replace(Regex("<tools>[\\s\\S]*?</tools>"), "")
        s = s.replace(Regex("<tool_call>[\\s\\S]*?(?:</tool_call>|$)"), "")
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
                copy.remove("user_goal")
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
                val callSig = if (tArgs.isNotBlank()) "$tName($tArgs)" else tName
                val followUp = if (tOk) {
                    "Evaluate this output against the user's goal. If another tool step is needed to complete or verify the task, output ONLY the next <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call>. Otherwise, give a clear, helpful final answer."
                } else {
                    "Diagnose why this failed. If you can fix the issue or try a different tool/approach, output ONLY a corrective <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call>. Otherwise, explain the limitation clearly and suggest an alternative."
                }
                val header = if (tOk) "Tool output from $callSig:" else "Tool error from $callSig:"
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
        onEngineStatus: ((String) -> Unit)? = null,
        onTokenDelta: (String) -> Unit
    ): StreamedTurnResult {
        val conn = (URL("${gguf.baseUrl}/v1/chat/completions").openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = 15_000
            readTimeout = 0 // stream indefinitely while tokens arrive; cancelled via isCancelled()
            doOutput = true
            setRequestProperty("Content-Type", "application/json")
            setRequestProperty("Accept", "text/event-stream")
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
        val toolCallTag = "<tool_call>"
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
            val tagIdx = cur.indexOf(toolCallTag)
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
            val maxCheck = minOf(cur.length, toolCallTag.length - 1)
            for (len in maxCheck downTo 1) {
                if (toolCallTag.startsWith(cur.substring(cur.length - len))) {
                    hold = len
                    break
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
                            if (!suppressLiveStream && contentBuf.contains(toolCallTag)) {
                                suppressLiveStream = true
                                onEngineStatus?.invoke("Working…")
                            } else if (!suppressLiveStream && !contentBuf.contains("<") && !contentBuf.contains("{")) {
                                val bufStr = contentBuf.toString()
                                val mightBeActionClaim = Regex("^\\s*(?:(?:okay|ok|sure|alright)\\s*[,!.]?\\s*)?i(?:'ve|'ll|\\s+have|\\s+will)\\b", RegexOption.IGNORE_CASE).containsMatchIn(bufStr)
                                val minRelease = if (mightBeActionClaim) 120 else 32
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
                        if (stopOnCompleteToolCall && textDelta.contains('}')) {
                            val tcIdx = contentBuf.indexOf(toolCallTag)
                            if (tcIdx >= 0) {
                                val afterTag = contentBuf.substring(tcIdx + toolCallTag.length)
                                if (extractBalancedJsonObjects(afterTag).isNotEmpty()) break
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
                                    fn.optString("arguments", "").takeIf { it.isNotEmpty() }?.let { entry.third.append(it) }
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
            put(fn("list_dir", "List files and directories inside a folder.", mapOf("path" to ("string" to "Directory path (blank for workspace root)"))))
            put(fn("search_files", "Search for a text pattern across workspace files.", mapOf("query" to ("string" to "Substring or regex to search for")), listOf("query")))
            put(fn("run_python", "Execute Python 3.14 code directly using the pre-bundled on-device Python runtime.", mapOf("code" to ("string" to "Python code to execute")), listOf("code")))
            put(fn("run_command", "Execute a non-interactive bundled bash/sh, pip, or agy command in the workspace.", mapOf("command" to ("string" to "Shell command to run")), listOf("command")))
            put(fn("device_info", "Inspect Android device battery, temperature, RAM, storage, workspace path, bundled runtimes, and installed skills.", emptyMap()))
            put(fn("web_search", "Search the live web for up-to-date facts, docs, news, or unfamiliar topics.", mapOf("query" to ("string" to "Search query")), listOf("query")))
            put(fn("fetch_url", "Fetch and read the plain-text contents of a web page URL.", mapOf("url" to ("string" to "Full http:// or https:// URL")), listOf("url")))
            put(fn("read_skill", "Read and activate an installed Antigravity skill (.agents/skills/<name>/SKILL.md).", mapOf("name" to ("string" to "Skill name, e.g. self-extend")), listOf("name")))
            put(fn("write_skill", "Create or update a reusable Antigravity skill (.agents/skills/<name>/SKILL.md).", mapOf("name" to ("string" to "Kebab-case skill name"), "description" to ("string" to "When to activate this skill"), "instructions" to ("string" to "Markdown instructions for the skill")), listOf("name", "description", "instructions")))
            put(fn("propose_learning", "Submit a learning proposal for user review (.agents/proposals/) to persist a new rule or skill.", mapOf("title" to ("string" to "Short proposal title"), "kind" to ("string" to "rule or skill"), "rationale" to ("string" to "Why this learning should be persisted"), "content" to ("string" to "Proposed rule or skill markdown content")), listOf("title", "kind", "rationale", "content")))
        }
    }

    private fun resolveWorkspaceFile(rawPath: String): File {
        val clean = rawPath.trim()
        if (clean.isBlank()) return agy.workspaceDir
        val f = File(clean)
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
            "propose_learning" -> "Creating learning proposal…"
            else -> "Running $name…"
        }
    }

    private fun buildSubprocessEnv(env: MutableMap<String, String>) {
        val pySiteBin = File(agy.pythonRuntime.sitePackages, "bin").apply { mkdirs() }
        val agentBin = File(agy.workspaceDir, ".agents/bin").apply { mkdirs() }
        env["HOME"] = agy.homeDir.absolutePath
        env["TMPDIR"] = agy.tmpDir.absolutePath
        env["PATH"] = listOf(
            agy.binDir.absolutePath,
            pySiteBin.absolutePath,
            agentBin.absolutePath,
            env["PATH"] ?: "/system/bin:/system/xbin"
        ).joinToString(":")
        env["AGY_BIN"] = agy.binaryFile.absolutePath
        env["AGY_WORKSPACE"] = agy.workspaceDir.absolutePath
        env["AGY_BRIDGE_URL"] = "http://127.0.0.1:${NodeForegroundService.PORT}"
        env["AGY_BRIDGE_TOKEN"] = NodeForegroundService.getOrCreateToken(agy.appContext)
        env["PYTHONUNBUFFERED"] = "1"
        agy.pythonRuntime.applyEnv(env)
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
                    setRequestProperty("User-Agent", "AntigravityAndroidNode/2.0 (on-device assistant)")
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

    private fun runSubprocess(
        cmdArgs: List<String>,
        timeoutSec: Long,
        isCancelled: () -> Boolean
    ): Pair<Boolean, String> {
        val pb = ProcessBuilder(cmdArgs)
        pb.directory(agy.workspaceDir)
        pb.redirectErrorStream(true)
        buildSubprocessEnv(pb.environment())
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
                val partial = synchronized(outBuf) { outBuf.toString().take(4000) }
                return false to "Command timed out after ${timeoutSec}s.\n${partial.ifBlank { "(no output)" }}"
            }
            finished = proc.waitFor(250, TimeUnit.MILLISECONDS)
        }
        readerThread.join(1000)
        val output = synchronized(outBuf) { outBuf.toString() }
        val code = proc.exitValue()
        val trimmed = if (output.length > 12_000) output.take(12_000) + "\n… [truncated]" else output
        val body = trimmed.ifBlank { "(no output)" }
        return if (code == 0) {
            true to "Exit code 0\n$body"
        } else {
            false to "Command failed (exit code $code):\n$body"
        }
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
                    val f = resolveWorkspaceFile(args.optString("path"))
                    val newText = args.optString("content")
                    val oldLines = if (f.exists() && f.isFile) f.readLines(Charsets.UTF_8).size else 0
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
                    true to "Wrote ${f.path} (+$added/-$removed lines)"
                }
                "edit_file" -> {
                    val f = resolveWorkspaceFile(args.optString("path"))
                    if (!f.exists() || !f.isFile) return false to "File not found: ${f.path}"
                    val target = args.optString("target")
                    val replacement = args.optString("replacement")
                    val cur = f.readText(Charsets.UTF_8)
                    if (target.isEmpty() || !cur.contains(target)) {
                        return false to "Target text not found in ${f.name}. Current file contents (${f.length()} B):\n${cur.take(2000)}\n\nRetry edit_file with an exact target from above, or call write_file to write the full updated file."
                    }
                    val updated = cur.replace(target, replacement)
                    f.writeText(updated, Charsets.UTF_8)
                    val added = if (replacement.isEmpty()) 0 else replacement.lines().size
                    val removed = if (target.isEmpty()) 0 else target.lines().size
                    true to "Edited ${f.path} (+$added/-$removed lines)"
                }
                "list_dir" -> {
                    val dir = resolveWorkspaceFile(args.optString("path"))
                    if (!dir.exists() || !dir.isDirectory) return false to "Directory not found: ${dir.path}"
                    val entries = dir.listFiles()?.sortedBy { it.name }?.take(120)?.joinToString("\n") {
                        val kind = if (it.isDirectory) "[DIR]" else "${it.length()} B"
                        "${it.name} ($kind)"
                    } ?: "(empty)"
                    true to "Directory: ${dir.path}\n$entries"
                }
                "search_files" -> {
                    val q = args.optString("query").trim()
                    if (q.isBlank()) return false to "Empty query"
                    val hits = mutableListOf<String>()
                    agy.workspaceDir.walkTopDown()
                        .onEnter { !it.name.startsWith(".") && it.name != "__pycache__" && it.name != "models" }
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
                    // Expose `pip` and `pip3` as POSIX shell functions (avoids Android W^X/noexec on filesDir scripts)
                    val wrappedCmd = "pip() { \"\$PYTHON_BIN\" -m pip \"\$@\"; }; pip3() { \"\$PYTHON_BIN\" -m pip \"\$@\"; }; $cmdStr"
                    val timeoutSec = if (Regex("\\bpip3?\\s+install\\b", RegexOption.IGNORE_CASE).containsMatchIn(cmdStr)) 90L else 25L
                    runSubprocess(listOf("/system/bin/sh", "-c", wrappedCmd), timeoutSec = timeoutSec, isCancelled = isCancelled)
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
                    true to "Created learning proposal [$id]: \"$title\" ($kind, status=pending). Review and approve in Settings → Host This Node."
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
            "read_skill", "load_skill", "use_skill" -> "read_skill"
            "write_skill", "create_skill", "save_skill" -> "write_skill"
            "propose_learning" -> "propose_learning"
            "update_plan", "update_steps", "plan_steps" -> "update_plan"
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
                if (p == "." || p == "./" || p.equals("workspace", ignoreCase = true) || p.equals("root", ignoreCase = true)) {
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
                val obj = JSONObject(sanitizeJsonControlChars(raw.trim()))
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
            "(?i)\\b(read_file|view_file|cat|write_file|create_file|save_file|edit_file|replace_in_file|list_dir|list_directory|list_files|ls|search_files|grep|find_files|run_python|eval_python|exec_python|run_command|exec|shell|sh|bash|device_info|device_status|get_device_status|web_search|search_web|fetch_url|read_url|read_skill|load_skill|use_skill|write_skill|create_skill|save_skill|propose_learning|update_plan)\\b\\s*(?::|=|\\(|)\\s*(?=\\{)"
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
            "(?i)\\b(read_file|view_file|cat|write_file|create_file|save_file|edit_file|replace_in_file|list_dir|list_directory|list_files|ls|search_files|grep|find_files|run_python|eval_python|exec_python|run_command|exec|shell|sh|bash|device_info|device_status|get_device_status|web_search|search_web|fetch_url|read_url|read_skill|load_skill|use_skill|write_skill|create_skill|save_skill|propose_learning|update_plan)\\b\\s*\\("
        )
        fun extractPythonicToolCalls(segment: String) {
            for (pm in pyCallRegex.findAll(segment)) {
                val canonical = canonicalToolName(pm.groupValues[1]) ?: continue
                val openIdx = pm.range.last
                var j = openIdx + 1
                var depth = 1
                var inQuote: Char? = null
                var esc = false
                while (j < segment.length && depth > 0) {
                    val c = segment[j]
                    if (inQuote != null) {
                        if (esc) esc = false
                        else if (c == '\\') esc = true
                        else if (c == inQuote) inQuote = null
                    } else {
                        when (c) {
                            '"', '\'' -> inQuote = c
                            '(' -> depth++
                            ')' -> depth--
                        }
                    }
                    j++
                }
                if (depth != 0) continue
                val inner = segment.substring(openIdx + 1, j - 1).trim()
                if (inner.startsWith("{")) continue // already handled by prefixed JSON extractor

                // Split top-level comma arguments
                val parts = mutableListOf<String>()
                val curPart = StringBuilder()
                inQuote = null
                esc = false
                var parenDepth = 0
                for (ch in inner) {
                    if (inQuote != null) {
                        curPart.append(ch)
                        if (esc) esc = false
                        else if (ch == '\\') esc = true
                        else if (ch == inQuote) inQuote = null
                    } else {
                        when (ch) {
                            '"', '\'' -> {
                                inQuote = ch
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
                }
                if (curPart.isNotEmpty()) parts.add(curPart.toString().trim())

                fun unquote(rawVal: String): String {
                    val v = rawVal.trim()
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

        // 1. Standard or unclosed <tool_call>{...}(</tool_call>)?
        val xmlSegmentRegex = Regex("<tool_call>([\\s\\S]*?)(?:</tool_call>|$)")
        for (m in xmlSegmentRegex.findAll(text)) {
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
        onEvent: (JSONObject) -> Unit
    ): JSONObject {
        val cid = requestedConversationId?.takeIf { it.isNotBlank() } ?: ("gguf_" + UUID.randomUUID().toString().take(12))
        val toolsLog = JSONArray()
        var activePlanSteps = JSONArray()
        var hasExplicitPlan = false

        fun stepTitleFromTool(fnName: String, argsObj: JSONObject): String {
            val raw = actionLabel(fnName, argsObj).replace(Regex("(?:\\.\\.\\.|…)+$"), "").trim()
            return raw.replace(Regex("^Reading\\b", RegexOption.IGNORE_CASE), "Read")
                .replace(Regex("^Writing\\b", RegexOption.IGNORE_CASE), "Write")
                .replace(Regex("^Editing\\b", RegexOption.IGNORE_CASE), "Edit")
                .replace(Regex("^Listing\\b", RegexOption.IGNORE_CASE), "List")
                .replace(Regex("^Searching\\b", RegexOption.IGNORE_CASE), "Search")
                .replace(Regex("^Running\\b", RegexOption.IGNORE_CASE), "Run")
                .replace(Regex("^Checking\\b", RegexOption.IGNORE_CASE), "Check")
                .replace(Regex("^Creating\\b", RegexOption.IGNORE_CASE), "Create")
        }

        fun normalizePlanSteps(argsObj: JSONObject): JSONArray {
            val out = JSONArray()
            val arr = argsObj.optJSONArray("steps") ?: return out
            val curIdx = argsObj.optInt("current", -1)
            for (i in 0 until minOf(arr.length(), 10)) {
                val item = arr.opt(i)
                when (item) {
                    is JSONObject -> {
                        val title = item.optString("title", item.optString("label", "")).trim()
                        val st = item.optString("status", if (i == 0) "in_progress" else "pending").trim().lowercase()
                        if (title.isNotBlank()) {
                            val normSt = if (st in setOf("pending", "in_progress", "done", "failed")) st else "pending"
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

        fun syncAutoMultiStepPlan(runningTitle: String? = null, markFinalDone: Boolean = false) {
            if (hasExplicitPlan) {
                if (markFinalDone && activePlanSteps.length() > 0) {
                    val updated = JSONArray()
                    for (i in 0 until activePlanSteps.length()) {
                        val o = activePlanSteps.optJSONObject(i) ?: continue
                        val st = o.optString("status", "pending")
                        updated.put(JSONObject().put("title", o.optString("title")).put("status", if (st == "failed") "failed" else "done"))
                    }
                    activePlanSteps = updated
                    onEvent(JSONObject().put("steps", JSONArray(activePlanSteps.toString())))
                }
                return
            }
            val totalSteps = toolsLog.length() + (if (runningTitle != null) 1 else 0)
            if (totalSteps < 2 && activePlanSteps.length() == 0) return
            val arr = JSONArray()
            for (i in 0 until toolsLog.length()) {
                val t = toolsLog.optJSONObject(i) ?: continue
                val tName = t.optString("name", "tool")
                val tArgs = t.optJSONObject("args") ?: JSONObject()
                val tSt = if (t.optString("status") == "error") "failed" else "done"
                arr.put(JSONObject().put("title", stepTitleFromTool(tName, tArgs)).put("status", tSt))
            }
            if (runningTitle != null) {
                arr.put(JSONObject().put("title", runningTitle).put("status", "in_progress"))
                arr.put(JSONObject().put("title", "Verify and summarize result").put("status", "pending"))
            } else if (markFinalDone) {
                arr.put(JSONObject().put("title", "Verify and summarize result").put("status", "done"))
            } else {
                arr.put(JSONObject().put("title", "Verify and summarize result").put("status", "in_progress"))
            }
            activePlanSteps = arr
            onEvent(JSONObject().put("steps", JSONArray(activePlanSteps.toString())))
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
        // Default to compact <tool_call> mode (saves ~650 OpenAI JSON schema tokens per turn -> 3-5x faster prefill)
        var useCompat = compatModeModels[modelKey] ?: true
        val needsTools = promptNeedsTools(prompt, priorMessages)

        val rawHistory = mutableListOf<JSONObject>()
        if (priorMessages != null) {
            // Preserve full conversation context (persistent flash KV snapshots in agy-engine make
            // prefix restore ~40ms instead of re-prefilling!), stripping only stale error bubbles.
            val total = priorMessages.length()
            val epochStart = if (total > 12) ((total - 1) / 6) * 6 - 4 else 0
            val startIdx = epochStart.coerceAtLeast(0)
            var totalChars = 0
            for (i in startIdx until total) {
                val pm = priorMessages.optJSONObject(i) ?: continue
                val role = pm.optString("role")
                val content = pm.optString("content")
                if ((role == "user" || role == "assistant") && content.isNotBlank() && content != "…" && !content.startsWith("null[From ") && !content.startsWith("(Empty response") && !content.startsWith("Local GGUF error:")) {
                    val cleaned = if (role == "assistant") {
                        stripPromptLeakArtifacts(content)
                    } else {
                        content
                    }
                    if (cleaned.isBlank()) continue
                    val clipped = cleaned.take(900)
                    if (totalChars + clipped.length > 3600) continue
                    totalChars += clipped.length
                    rawHistory.add(JSONObject().put("role", role).put("content", clipped))
                }
            }
        }
        val cleanUserText = prompt.substringAfterLast("[User message]\n")
            .replace(Regex("^\\[From [^\\]]+\\]:\\s*"), "")
            .trim()
        val isToolListQuestion = Regex(
            "\\b(what|which|list|tell me|describe|show)\\b[^?!\\n]{0,40}\\b(?:(?:current|installed|available|my|your)\\s+)?(tools?|skills?|capabilities|functions?)\\b",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(cleanUserText) &&
            !Regex("\\b(read|write|create|edit|run|execute|test|use\\s+(?:a\\s+|your\\s+)?tool|call\\s+(?:a\\s+|your\\s+)?tool|file|dir|folder|workspace|ls|cat|python)\\b", RegexOption.IGNORE_CASE).containsMatchIn(cleanUserText)
        val isRuntimeCapabilityQuestion = Regex(
            "^\\s*(?:can|could|do|are|is|will|would)\\s+(?:you|we|this\\s+(?:device|app|node))\\b",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(cleanUserText) &&
            !Regex("\\b(check\\s+if|verify|test\\s+if|run\\s+[a-z0-9_./-]+\\s+[-\\w]|execute\\s+[a-z0-9_./-]+\\s+[-\\w])\\b", RegexOption.IGNORE_CASE).containsMatchIn(cleanUserText) &&
            (
                Regex("^\\s*(?:can|could|do|are|will|would)\\s+(?:you|we)\\s+(?:use|run|execute|access|work\\s+with)\\s+(?:a\\s+|the\\s+)?(?:python3?|bash|sh|shell|pip|npm|node|nodejs|git|docker|code|scripts?|commands?|tools?|skills?|terminal)(?:\\s+(?:here|locally|on\\s+this\\s+device|now))?\\s*[?!.]*$", RegexOption.IGNORE_CASE).matches(cleanUserText) ||
                Regex("\\b(npm|node|nodejs|npx|yarn|pnpm|apt|brew|docker|cargo|rustc)\\b", RegexOption.IGNORE_CASE).containsMatchIn(cleanUserText) ||
                Regex("\\b(have|support|able\\s+to\\s+(?:use|run|install))\\b[^?!\\n]{0,40}\\b(bash|sh|python3?|pip|git|npm|node|packages?|commands?|scripts?)\\b", RegexOption.IGNORE_CASE).containsMatchIn(cleanUserText) ||
                Regex("\\buse\\s+(?:npm|node|pip|bash|python3?)\\s+to\\s+(?:install|run)\\s+(?:a\\s+)?(?:package|packages|script|scripts|command|commands)\\b", RegexOption.IGNORE_CASE).containsMatchIn(cleanUserText)
            )
        val isPureCapabilitiesQuestion = isToolListQuestion || isRuntimeCapabilityQuestion
        val isConceptualOnly = Regex(
            "\\b(poem|story|joke|haiku|essay|novel|lyrics|explain\\s+how|what\\s+does\\b[^?]*\\bmean|translate)\\b",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(cleanUserText)
        val hasDirectToolOrShellCue = Regex(
            "\\b(pwd|ls|uname|whoami|df|free|ps|cat|grep|mkdir|bash|pip|self[- ]?extend|use\\s+(?:a\\s+|your\\s+)?tool|call\\s+(?:a\\s+|your\\s+)?tool|list_dir|read_file|write_file|edit_file|search_files|run_python|run_command|device_info|web_search|fetch_url|search\\s+the\\s+web|web\\s+search|search\\s+online|google|read_skill|write_skill|propose_learning)\\b|https?://\\S+",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(cleanUserText)
        val recentFile = findRecentWorkspaceFile(priorMessages)
        val hasActionVerb = Regex(
            "\\b(list|read|view|open|show|print|check|get|inspect|see|what(?:'s|\\s+is|\\s+are)\\s+(?:in|inside|my|your|the)|write|create|make|save|edit|modify|update|delete|remove|search|find|look\\s+up|lookup|fetch|browse|research|run|execute|test|install|build|add|put|insert|append|prepend|implement|refactor|fix|debug|define|include|rename|move|copy|use|calculate|compute)\\b",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(cleanUserText)
        val hasWorkspaceTarget = Regex(
            "(?:\\b(?:workspace|dir|directory|folder|cwd|path|file|files|command|cmd|shell|bash|terminal|script|python3?|pip|package|sdk|skill|proposal|battery|ram|memory|storage|disk|cpu|device|system|env|process|ip|network|telemetry|function|method|class|loop|variable|import|line|lines|code|snippet|console|stdout|program|app|module|web|online|internet|website|url|news|weather|latest|price)\\b|[\\w-]+\\.[a-z0-9]{1,5}|/)",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(cleanUserText)
        val hasPronounFileRef = !recentFile.isNullOrBlank() && Regex(
            "\\b(to\\s+it|in\\s+it|into\\s+it|from\\s+it|on\\s+it|run\\s+it|edit\\s+it|update\\s+it|fix\\s+it|read\\s+it|show\\s+it|test\\s+it|that\\s+file|the\\s+file|that\\s+script|the\\s+script)\\b",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(cleanUserText)
        val isImperativeToolRequest = !isPureCapabilitiesQuestion && !isConceptualOnly && needsTools &&
            (hasDirectToolOrShellCue || (hasActionVerb && (hasWorkspaceTarget || hasPronounFileRef)))
        val matchedSkillCtx = if (!isPureCapabilitiesQuestion && needsTools) matchRelevantSkillContext(cleanUserText) else ""
        val effectiveUserPrompt = when {
            isRuntimeCapabilityQuestion -> {
                "${prompt.take(2200)}\n\nEnvironment facts: Pre-bundled locally are Python 3.14 (via run_python or run_command), pip, bash, sh, and agy. NOT installed on this Android device: node, npm, npx, yarn, pnpm, apt, brew, docker. Answer the user's question directly and concisely in plain sentences without calling tools."
            }
            isToolListQuestion -> {
                val skillsDesc = loadSkillsBrief().ifBlank { "none installed yet" }
                "${prompt.take(2200)}\n\nEnvironment facts: Workspace tools are read_file, write_file, edit_file, list_dir, search_files, run_python (pre-bundled Python 3.14), run_command (bash, sh, pip, agy), device_info (battery/RAM/storage), web_search (live web search), fetch_url (read web pages), read_skill, write_skill, and propose_learning. Installed skills: $skillsDesc. Answer directly in plain sentences without calling tools."
            }
            matchedSkillCtx.isNotBlank() ->
                "$matchedSkillCtx${prompt.take(2000)}"
            else ->
                prompt.take(2400)
        }
        rawHistory.add(JSONObject().put("role", "user").put("content", effectiveUserPrompt))

        val sysPrompt = buildSystemPrompt(includeCompatTools = useCompat)
        var activeToolPrefill = inferToolPrefill(cleanUserText, recentFile)
        val toolsDef = toolDefinitions()
        var finalReply = ""
        val seenToolCalls = HashSet<String>()
        var forcePlainText = false
        var forceToolCallPrefill = false

        for (step in 0 until 12) {
            if (isCancelled()) break
            onEvent(
                JSONObject().put(
                    "status",
                    if (step == 0) "Thinking…" else "Analyzing…"
                )
            )
            onHeartbeat?.invoke()

            fun buildReq(compat: Boolean): JSONObject {
                val msgs = buildNormalizedMessages(
                    if (compat == useCompat) sysPrompt else buildSystemPrompt(includeCompatTools = compat),
                    rawHistory,
                    compat
                )
                val useAssistantPrefill = compat &&
                    gguf.engineBackend == "agy-engine" &&
                    !forcePlainText &&
                    !isPureCapabilitiesQuestion &&
                    ((step == 0 && isImperativeToolRequest) || forceToolCallPrefill)
                val useToolListPrefill = compat &&
                    gguf.engineBackend == "agy-engine" &&
                    step == 0 &&
                    isToolListQuestion
                return JSONObject().apply {
                    put("model", gguf.loadedModelName ?: "local-gguf")
                    put("conversation_id", cid)
                    put("messages", msgs)
                    if (!compat && needsTools && !forcePlainText && !isPureCapabilitiesQuestion) {
                        put("tools", toolsDef)
                        put("tool_choice", "auto")
                    }
                    val stepTemp = when {
                        useAssistantPrefill -> 0.2
                        useToolListPrefill -> 0.25
                        step > 0 -> 0.35
                        else -> 0.65
                    }
                    put("temperature", stepTemp)
                    put("top_k", 64)
                    put("top_p", 0.95)
                    put("repeat_penalty", 1.08)
                    put("max_tokens", if (useAssistantPrefill) 320 else 768)
                    if (compat) {
                        val stops = JSONArray().put("</tool_call>")
                        if (useAssistantPrefill) stops.put("\n\n")
                        put("stop", stops)
                    }
                    if (useAssistantPrefill) {
                        put("assistant_prefill", activeToolPrefill)
                    } else if (useToolListPrefill) {
                        put("assistant_prefill", "Here are my on-device tools:\n- ")
                    }
                    put("cache_prompt", true)
                    put("stream", true)
                }
            }

            val handleEngineStatus: (String) -> Unit = { st -> onEvent(JSONObject().put("status", st)) }

            val turnRes = try {
                val abortEarly = forcePlainText
                val canChainTools = !forcePlainText && !isPureCapabilitiesQuestion
                val holdProse = useCompat && canChainTools && (
                    (isImperativeToolRequest && step == 0) ||
                        forceToolCallPrefill ||
                        step > 0 ||
                        (needsTools && !recentFile.isNullOrBlank())
                    )
                val stopOnJson = useCompat && canChainTools
                var res = callLlamaServerStream(
                    buildReq(useCompat),
                    isCancelled,
                    onHeartbeat,
                    abortOnToolCall = abortEarly,
                    holdAllProseDeltas = holdProse,
                    stopOnCompleteToolCall = stopOnJson,
                    onEngineStatus = handleEngineStatus
                ) { tok ->
                    onEvent(JSONObject().put("delta", tok))
                }
                if (res.httpCode == 400 && !useCompat) {
                    NodeLog.add("[gguf] Template rejected native tools/roles (HTTP 400); switching ${gguf.loadedModelName} to universal compat mode.")
                    useCompat = true
                    compatModeModels[modelKey] = true
                    res = callLlamaServerStream(
                        buildReq(true),
                        isCancelled,
                        onHeartbeat,
                        abortOnToolCall = abortEarly,
                        holdAllProseDeltas = (isImperativeToolRequest && step == 0) || forceToolCallPrefill || (step > 0 && canChainTools),
                        stopOnCompleteToolCall = canChainTools,
                        onEngineStatus = handleEngineStatus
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
                break
            }
            forceToolCallPrefill = false

            val contentText = turnRes.content
            val nativeCalls = turnRes.toolCalls
            val msg = JSONObject().put("role", "assistant").put("content", contentText)
            if (nativeCalls.length() > 0) msg.put("tool_calls", nativeCalls)

            val callsToRun = mutableListOf<Triple<String, String, JSONObject>>() // callId, name, args
            if (!forcePlainText && !isPureCapabilitiesQuestion) {
                if (nativeCalls.length() > 0) {
                    for (i in 0 until nativeCalls.length()) {
                        val tc = nativeCalls.optJSONObject(i) ?: continue
                        val fn = tc.optJSONObject("function") ?: continue
                        val callId = tc.optString("id").ifBlank { "call_${step}_$i" }
                        val canonical = canonicalToolName(fn.optString("name").trim()) ?: continue
                        val rawArgs = fn.optString("arguments", "{}")
                        val argsObj = try { JSONObject(rawArgs) } catch (_: Exception) { JSONObject() }
                        val normArgs = normalizeToolArgs(canonical, argsObj)
                        if (!isPlaceholderToolCall(canonical, normArgs)) {
                            callsToRun.add(Triple(callId, canonical, normArgs))
                        }
                    }
                } else if (contentText.contains("<tool_call>") || contentText.contains("```") || needsTools) {
                    parseFallbackToolCalls(contentText, allowBareJson = needsTools).forEachIndexed { idx, (n, a) ->
                        callsToRun.add(Triple("xml_${step}_$idx", n, a))
                    }
                }
            }

            if (callsToRun.isEmpty()) {
                val claimsUnexecutedAction = toolsLog.length() == 0 && !isPureCapabilitiesQuestion && !forcePlainText &&
                    Regex(
                        "\\b(?:I(?:'ve|\\s+have|'ll|\\s+will)\\s+(?:added|add|created|create|written|write|edited|edit|updated|update|modified|modify|saved|save|made|make|deleted|delete|ran|run|executed|execute|installed|install|checked|check|listed|list|fixed|fix))\\b",
                        RegexOption.IGNORE_CASE
                    ).containsMatchIn(contentText)
                if (step == 0 && useCompat && (isImperativeToolRequest || claimsUnexecutedAction) && contentText.isNotBlank() && contentText.length < 900) {
                    activeToolPrefill = inferToolPrefill("$cleanUserText $contentText", recentFile)
                    forceToolCallPrefill = true
                    rawHistory.add(JSONObject().put("role", "assistant").put("content", contentText.trim()))
                    rawHistory.add(
                        JSONObject().put("role", "user").put(
                            "content",
                            "You have not executed any tool yet. Perform the action now by outputting ONLY a <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call> block."
                        )
                    )
                    continue
                }
                var stripped = stripPromptLeakArtifacts(stripLeadingMetaPreamble(contentText)).trim()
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
                rawHistory.add(JSONObject().put("role", "assistant").put("content", contentText.ifBlank { "(duplicate tool call)" }))
                rawHistory.add(JSONObject().put("role", "user").put("content", "Do not call tools; answer the user's question directly in plain text."))
                forcePlainText = true
                continue
            }

            // Append canonical assistant tool-call message (never pollute history with trailing prose)
            if (useCompat) {
                val summary = freshCalls.joinToString("\n") { (_, n, a) ->
                    "<tool_call>${JSONObject().put("name", n).put("arguments", a)}</tool_call>"
                }
                rawHistory.add(JSONObject().put("role", "assistant").put("content", summary))
            } else {
                rawHistory.add(msg)
            }

            for ((callId, fnName, argsObj) in freshCalls) {
                if (isCancelled()) break
                if (fnName == "update_plan") {
                    val parsed = normalizePlanSteps(argsObj)
                    if (parsed.length() > 0) {
                        hasExplicitPlan = true
                        activePlanSteps = parsed
                        onEvent(JSONObject().put("steps", JSONArray(activePlanSteps.toString())))
                    }
                    rawHistory.add(
                        JSONObject()
                            .put("role", "tool")
                            .put("tool_call_id", callId)
                            .put("name", fnName)
                            .put("tool_ok", true)
                            .put("tool_args", "")
                            .put("user_goal", cleanUserText.take(160))
                            .put("content", "Plan updated (${activePlanSteps.length()} steps). Execute the next in_progress step now.")
                    )
                    continue
                }
                val label = actionLabel(fnName, argsObj)
                syncAutoMultiStepPlan(runningTitle = stepTitleFromTool(fnName, argsObj), markFinalDone = false)
                onEvent(JSONObject().put("status", label))
                onEvent(
                    JSONObject().put(
                        "tool",
                        JSONObject()
                            .put("status", "running")
                            .put("name", fnName)
                            .put("label", label)
                            .put("args", argsObj)
                    )
                )

                val t0 = System.currentTimeMillis()
                val logSummary = when (fnName) {
                    "run_python" -> "python3 << ${argsObj.optString("code").replace("\n", "; ").take(180)}"
                    "run_command" -> "$ ${argsObj.optString("command").take(180)}"
                    else -> "$fnName ${argsObj.toString().take(180)}"
                }
                NodeLog.add("[tool] $logSummary")

                val (ok, output) = executeTool(fnName, argsObj, isCancelled)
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
                toolsLog.put(doneTool)
                onEvent(JSONObject().put("tool", doneTool))
                syncAutoMultiStepPlan(runningTitle = null, markFinalDone = false)

                rawHistory.add(
                    JSONObject()
                        .put("role", "tool")
                        .put("tool_call_id", callId)
                        .put("name", fnName)
                        .put("tool_ok", ok)
                        .put("tool_args", argsObj.toString().take(240))
                        .put("user_goal", cleanUserText.take(160))
                        .put("content", output.take(12_000))
                )
            }
        }

        syncAutoMultiStepPlan(runningTitle = null, markFinalDone = true)
        return JSONObject().apply {
            put("reply", finalReply)
            put("conversationId", cid)
            put("tools", toolsLog)
            if (activePlanSteps.length() > 0) put("steps", activePlanSteps)
        }
        } finally {
            hbTask?.cancel(true)
            hbExec.shutdownNow()
        }
    }
}
