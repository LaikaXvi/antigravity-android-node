package com.laikaxvi.antigravitynode

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.util.UUID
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

    private fun loadSkillsSummary(): String {
        val sb = StringBuilder()
        val dirs = skillsDir.listFiles()?.filter { it.isDirectory }?.sortedBy { it.name } ?: emptyList()
        for (d in dirs) {
            val md = File(d, "SKILL.md")
            if (!md.exists()) continue
            val text = try { md.readText(Charsets.UTF_8).take(1600) } catch (_: Exception) { continue }
            sb.append("\n### Skill: ").append(d.name).append("\n").append(text).append("\n")
        }
        return sb.toString()
    }

    private fun loadRulesSummary(): String {
        val sb = StringBuilder()
        val files = rulesDir.listFiles()?.filter { it.isFile && it.name.endsWith(".md") }?.sortedBy { it.name } ?: emptyList()
        for (f in files) {
            val text = try { f.readText(Charsets.UTF_8).take(1200) } catch (_: Exception) { continue }
            sb.append("\n### Rule: ").append(f.nameWithoutExtension).append("\n").append(text).append("\n")
        }
        return sb.toString()
    }

    private fun buildSystemPrompt(): String {
        val skills = loadSkillsSummary()
        val rules = loadRulesSummary()
        return buildString {
            append("You are Antigravity running locally on an Android Node via an on-disk GGUF model.\n")
            append("Workspace root: ").append(agy.workspaceDir.absolutePath).append("\n")
            append("Bundled Python 3.14 & shell commands are available via `run_command`.\n\n")
            append("You have native tools to inspect/edit files, run commands, author reusable skills (`write_skill`), and submit learning proposals (`propose_learning`) when you discover a workflow improvement or persistent preference.\n")
            append("If you call a tool, use the native tool-calling format OR emit:\n")
            append("<tool_call>{\"name\":\"tool_name\",\"arguments\":{...}}</tool_call>\n")
            append("Always give concise, accurate answers after inspecting results.\n")
            if (rules.isNotBlank()) {
                append("\n## Approved Workspace Rules\n").append(rules)
            }
            if (skills.isNotBlank()) {
                append("\n## Available Workspace Skills\n").append(skills)
            }
        }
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
            put(fn("run_command", "Execute a shell or Python 3.14 command in the workspace.", mapOf("command" to ("string" to "Shell command to run")), listOf("command")))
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
            "run_command" -> "Running ${args.optString("command").trim().take(34)}…"
            "write_skill" -> "Writing skill ${args.optString("name")}…"
            "propose_learning" -> "Creating learning proposal…"
            else -> "Running $name…"
        }
    }

    private fun executeTool(name: String, args: JSONObject): Pair<Boolean, String> {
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
                        return false to "Target text not found in ${f.name}"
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
                    true to entries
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
                "run_command" -> {
                    val cmdStr = args.optString("command").trim()
                    if (cmdStr.isBlank()) return false to "Empty command"
                    val pb = ProcessBuilder("/system/bin/sh", "-c", cmdStr)
                    pb.directory(agy.workspaceDir)
                    pb.redirectErrorStream(true)
                    val env = pb.environment()
                    env["HOME"] = agy.homeDir.absolutePath
                    env["TMPDIR"] = agy.tmpDir.absolutePath
                    env["PATH"] = "${agy.binDir.absolutePath}:${env["PATH"] ?: "/system/bin:/system/xbin"}"
                    agy.pythonRuntime.applyEnv(env)
                    val proc = pb.start()
                    val output = proc.inputStream.bufferedReader(Charsets.UTF_8).readText()
                    val finished = proc.waitFor(45, TimeUnit.SECONDS)
                    if (!finished) {
                        proc.destroyForcibly()
                        return false to "Command timed out after 45s.\n${output.take(4000)}"
                    }
                    val code = proc.exitValue()
                    val trimmed = if (output.length > 12_000) output.take(12_000) + "\n… [truncated]" else output
                    (code == 0) to "Exit code $code\n$trimmed"
                }
                "write_skill" -> {
                    val rawName = args.optString("name").trim().lowercase().replace(Regex("[^a-z0-9_-]+"), "-")
                    if (rawName.isBlank()) return false to "Missing skill name"
                    val desc = args.optString("description").trim()
                    val body = args.optString("instructions").trim()
                    val dir = File(skillsDir, rawName).apply { mkdirs() }
                    val mdFile = File(dir, "SKILL.md")
                    val content = "---\nname: $rawName\ndescription: $desc\n---\n\n$body\n"
                    val isNew = !mdFile.exists()
                    mdFile.writeText(content, Charsets.UTF_8)
                    val lines = content.lines().size
                    true to "${if (isNew) "Created" else "Updated"} skill at ${mdFile.path} (+$lines/-0 lines)"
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

    private fun parseFallbackToolCalls(text: String): List<Pair<String, JSONObject>> {
        val out = mutableListOf<Pair<String, JSONObject>>()
        val regex = Regex("<tool_call>\\s*(\\{[\\s\\S]*?\\})\\s*</tool_call>")
        for (m in regex.findAll(text)) {
            try {
                val obj = JSONObject(m.groupValues[1])
                val name = obj.optString("name").trim()
                val args = obj.optJSONObject("arguments") ?: obj.optJSONObject("args") ?: JSONObject()
                if (name.isNotBlank()) out.add(name to args)
            } catch (_: Exception) {}
        }
        return out
    }

    fun runTurn(
        prompt: String,
        modelSpec: String,
        requestedConversationId: String? = null,
        priorMessages: JSONArray? = null,
        isCancelled: () -> Boolean = { false },
        onHeartbeat: (() -> Unit)? = null,
        onEvent: (JSONObject) -> Unit
    ): JSONObject {
        val cid = requestedConversationId?.takeIf { it.isNotBlank() } ?: ("gguf_" + UUID.randomUUID().toString().take(12))
        val toolsLog = JSONArray()

        onEvent(JSONObject().put("status", "Preparing local GGUF model…"))
        val (loaded, loadMsg) = gguf.ensureModelLoaded(modelSpec) { st ->
            onEvent(JSONObject().put("status", st))
        }
        if (!loaded) {
            val errReply = "Local GGUF error: $loadMsg"
            onEvent(JSONObject().put("delta", errReply))
            return JSONObject().put("reply", errReply).put("conversationId", cid).put("tools", toolsLog)
        }

        val chatMessages = JSONArray()
        chatMessages.put(JSONObject().put("role", "system").put("content", buildSystemPrompt()))
        if (priorMessages != null) {
            val startIdx = (priorMessages.length() - 16).coerceAtLeast(0)
            for (i in startIdx until priorMessages.length()) {
                val pm = priorMessages.optJSONObject(i) ?: continue
                val role = pm.optString("role")
                val content = pm.optString("content")
                if ((role == "user" || role == "assistant") && content.isNotBlank() && content != "…") {
                    chatMessages.put(JSONObject().put("role", role).put("content", content.take(4000)))
                }
            }
        }
        chatMessages.put(JSONObject().put("role", "user").put("content", prompt))

        val toolsDef = toolDefinitions()
        var finalReply = ""

        for (step in 0 until 12) {
            if (isCancelled()) break
            onEvent(JSONObject().put("status", if (step == 0) "Thinking locally…" else "Working locally…"))
            onHeartbeat?.invoke()

            val reqBody = JSONObject().apply {
                put("model", gguf.loadedModelName ?: "local-gguf")
                put("messages", chatMessages)
                put("tools", toolsDef)
                put("tool_choice", "auto")
                put("temperature", 0.4)
                put("stream", false)
            }

            val respJson = try {
                val conn = (URL("${gguf.baseUrl}/v1/chat/completions").openConnection() as HttpURLConnection).apply {
                    requestMethod = "POST"
                    connectTimeout = 10_000
                    readTimeout = 180_000
                    doOutput = true
                    setRequestProperty("Content-Type", "application/json")
                }
                conn.outputStream.use { it.write(reqBody.toString().toByteArray(Charsets.UTF_8)) }
                val code = conn.responseCode
                val stream = if (code in 200..299) conn.inputStream else conn.errorStream
                val text = stream?.bufferedReader(Charsets.UTF_8)?.readText().orEmpty()
                if (code !in 200..299) {
                    throw RuntimeException("llama-server HTTP $code: ${text.take(260)}")
                }
                JSONObject(text)
            } catch (e: Exception) {
                finalReply = "Local GGUF inference error: ${e.message}"
                onEvent(JSONObject().put("delta", finalReply))
                break
            }

            val msg = respJson.optJSONArray("choices")?.optJSONObject(0)?.optJSONObject("message") ?: JSONObject()
            val contentText = msg.optString("content", "")
            val nativeCalls = msg.optJSONArray("tool_calls")

            val callsToRun = mutableListOf<Triple<String, String, JSONObject>>() // callId, name, args
            if (nativeCalls != null && nativeCalls.length() > 0) {
                for (i in 0 until nativeCalls.length()) {
                    val tc = nativeCalls.optJSONObject(i) ?: continue
                    val fn = tc.optJSONObject("function") ?: continue
                    val callId = tc.optString("id").ifBlank { "call_${step}_$i" }
                    val fnName = fn.optString("name").trim()
                    val rawArgs = fn.optString("arguments", "{}")
                    val argsObj = try { JSONObject(rawArgs) } catch (_: Exception) { JSONObject() }
                    if (fnName.isNotBlank()) callsToRun.add(Triple(callId, fnName, argsObj))
                }
            } else if (contentText.contains("<tool_call>")) {
                parseFallbackToolCalls(contentText).forEachIndexed { idx, (n, a) ->
                    callsToRun.add(Triple("xml_${step}_$idx", n, a))
                }
            }

            if (callsToRun.isEmpty()) {
                finalReply = contentText.trim().ifBlank { "(Empty response from local GGUF model)" }
                // Stream out in small chunks for smooth top-down reveal
                val chunkSize = 48
                var pos = 0
                while (pos < finalReply.length && !isCancelled()) {
                    val end = (pos + chunkSize).coerceAtMost(finalReply.length)
                    onEvent(JSONObject().put("delta", finalReply.substring(pos, end)))
                    pos = end
                }
                break
            }

            // Append assistant tool-call message
            chatMessages.put(msg)

            for ((callId, fnName, argsObj) in callsToRun) {
                if (isCancelled()) break
                val label = actionLabel(fnName, argsObj)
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

                val (ok, output) = executeTool(fnName, argsObj)
                val doneTool = JSONObject()
                    .put("status", if (ok) "done" else "error")
                    .put("name", fnName)
                    .put("label", label)
                    .put("args", argsObj)
                    .put("output", output.take(4000))
                toolsLog.put(doneTool)
                onEvent(JSONObject().put("tool", doneTool))

                chatMessages.put(
                    JSONObject()
                        .put("role", "tool")
                        .put("tool_call_id", callId)
                        .put("name", fnName)
                        .put("content", output.take(12_000))
                )
            }
        }

        return JSONObject().apply {
            put("reply", finalReply)
            put("conversationId", cid)
            put("tools", toolsLog)
        }
    }
}
