package com.laikaxvi.atmosphere

import android.net.LocalSocket
import android.net.LocalSocketAddress
import android.os.Build
import android.os.StatFs
import org.json.JSONArray
import org.json.JSONObject
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.net.HttpURLConnection
import java.net.SocketTimeoutException
import java.net.URL
import java.net.URLDecoder
import java.net.URLEncoder
import java.util.UUID
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Shared systemwide agentic toolkit used across all model handlers (`AgyProcessManager`,
 * `LocalGgufAgent`, and `AblAgent`).
 *
 * Provides unified PTY subprocess execution, workspace discovery, extensible tool & man-page
 * management (`.agents/tools/`, `.agents/man/`, `.agents/bin/`), web search/fetch, skill/rule
 * management, and OpenAI-compatible SSE streaming.
 */
class AgenticToolkit(private val agy: AgyProcessManager) {

    val skillsDir: File get() = File(agy.workspaceDir, ".agents/skills").apply { mkdirs() }
    val rulesDir: File get() = File(agy.workspaceDir, ".agents/rules").apply { mkdirs() }
    val proposalsDir: File get() = File(agy.workspaceDir, ".agents/proposals").apply { mkdirs() }
    val systemPromptFile: File get() = File(agy.workspaceDir, ".agents/system_prompt.txt")
    val learnedMemoryFile: File get() = File(agy.workspaceDir, ".agents/learned_memory.json")

    val extTools = ExtensibleToolManager(
        workspaceDir = agy.workspaceDir,
        pythonBin = agy.pythonRuntime.pythonBin,
        sitePackagesDir = agy.pythonRuntime.sitePackages,
        binDir = agy.binDir,
        agyBinary = agy.binaryFile
    )
    val terminal = ProotTerminalEmulator(agy, extTools)
    val browserRelay = BrowserRelayClient(agy.appContext)
    val multimodal = MultimodalGenerator(agy.appContext, agy.workspaceDir)
    val senses = SensesToolkit(agy.appContext, agy.workspaceDir)
    val shizukuShell = ShizukuShellManager(agy.appContext)
    val memoryStore = AgentMemoryStore(agy.workspaceDir)
    val backgroundTasks = BackgroundTaskManager(agy.workspaceDir) { title, status, summary ->
        memoryStore.appendDiary("TASK", "Child task '$title' $status: $summary")
    }
    @Volatile var proactiveMessageHandler: ((message: String) -> Pair<Boolean, String>)? = null

    init {
        try {
            extTools.ensureDefaultEnvAndPkgManager(agy.homeDir, agy.pythonRuntime.caCertFile)
            terminal.bootstrapRootfs()
            terminal.ensureArchRootfsAsync()
        } catch (_: Exception) {}
    }

    companion object {
        const val DEFAULT_SYSTEM_PROMPT =
            "You are Atmosphere, a warm, natural, and direct AI companion running locally on this Android device. " +
                "In normal conversation, reply clearly and naturally in your own voice — keep greetings and casual remarks human and to the point. " +
                "Honor any personality, mannerisms, or rules defined in your .agents files, and only reach for tools when the user actually asks for a task."

        val LEGACY_SYSTEM_PROMPTS = setOf(
            "You are a helpful AI assistant running locally on an Android device. Be concise and accurate.",
            "You are Atmosphere, an autonomous on-device AI agent running inside an Android node. Be concise, accurate, and use tools when needed to inspect files, run Python/shell commands, or manage skills."
        )

        val KNOWN_TOOLS = setOf(
            "read_file", "view_file", "write_file", "edit_file",
            "list_dir", "search_files", "run_python", "run_command", "adb_shell", "shizuku_status", "device_info",
            "read_man", "install_tool", "run_tool",
            "web_search", "fetch_url", "get_time", "spawn_task", "task_status", "list_tasks", "cancel_task",
            "list_tabs", "read_page", "click_element", "type_text", "scroll_page",
            "navigate", "query_dom", "inspect_dom", "edit_dom", "undo_dom", "inject_css",
            "generate_image", "generate_audio", "generate_video",
            "inspect_image", "edit_image", "speak", "transcribe_audio", "train_voice",
            "read_skill", "write_skill", "propose_learning",
            "remember_memory", "recall_memory", "append_diary", "go_to_sleep",
            "send_message_to_user", "send_followup", "update_intentions", "set_next_wakeup",
            "update_plan", "update_steps", "update_focus", "logic_chain"
        ) + MinecraftWorldBridge.MC_TOOL_NAMES + DependencyAndLearningHarness.TOOL_NAMES

        /**
         * Self-directed agency tools that stay callable on EVERY turn (including casual chat where the
         * full workspace toolset is withheld), so choices like resting or asking clarifying questions are real actions.
         */
        val AGENCY_TOOL_NAMES = setOf(
            "go_to_sleep", "set_next_wakeup", "remember_memory", "recall_memory",
            "append_diary", "update_intentions", "get_time", "send_message_to_user", "send_followup",
            "logic_chain"
        ) + MinecraftWorldBridge.MC_TOOL_NAMES + DependencyAndLearningHarness.TOOL_NAMES

        /** Returns only the OpenAI-style tool definitions whose function name is in [names]. */
        fun filterToolDefinitions(defs: JSONArray, names: Set<String>): JSONArray {
            val out = JSONArray()
            for (i in 0 until defs.length()) {
                val d = defs.optJSONObject(i) ?: continue
                val n = d.optJSONObject("function")?.optString("name") ?: d.optString("name")
                if (n in names) out.put(d)
            }
            return out
        }

        /**
         * Lazily selects only the tool names relevant to [prompt] so single-tool requests
         * (e.g. "run a python script") never dump 1,000+ tokens of unrelated tool schemas.
         */
        fun selectRelevantToolNames(prompt: String, autonomousMode: Boolean = false): Set<String> {
            val p = prompt.lowercase(java.util.Locale.US)
            val chosen = LinkedHashSet<String>()

            if (Regex("\\b(python|py|script|calculate|compute|math|plot|pandas|numpy)\\b").containsMatchIn(p)) {
                chosen.addAll(listOf("run_python", "read_file", "write_file"))
            }
            if (Regex("\\b(bash|shell|command|terminal|cmd|pip|pkg|install|git|curl|ffmpeg|adb|shizuku)\\b").containsMatchIn(p)) {
                chosen.addAll(listOf("run_command", "install_tool", "run_tool", "read_man"))
                if (p.contains("adb") || p.contains("shizuku")) chosen.add("adb_shell")
            }
            if (Regex("\\b(file|folder|dir|directory|workspace|read|write|edit|code|patch|search|grep|find|ls)\\b").containsMatchIn(p)) {
                chosen.addAll(listOf("list_dir", "search_files", "read_file", "write_file", "edit_file"))
            }
            if (Regex("\\b(web|search|google|internet|url|http|https|fetch|browse|news|weather|price|lookup)\\b").containsMatchIn(p)) {
                chosen.addAll(listOf("web_search", "fetch_url"))
            }
            if (Regex("\\b(battery|ram|memory usage|storage|cpu|temp|temperature|device|hardware|specs|time|date|clock)\\b").containsMatchIn(p)) {
                chosen.addAll(listOf("device_info", "get_time"))
            }
            if (Regex("\\b(remember|recall|memorize|diary|journal|sleep|nap|rest|wake|intention|goal)\\b").containsMatchIn(p)) {
                chosen.addAll(listOf("remember_memory", "recall_memory", "append_diary", "update_intentions", "go_to_sleep", "set_next_wakeup"))
            }
            if (Regex("\\b(image|photo|picture|draw|paint|illustrate|vision|ocr|audio|voice|speak|speech|tts|transcribe|video)\\b").containsMatchIn(p)) {
                chosen.addAll(listOf("inspect_image", "generate_image", "edit_image", "generate_audio", "generate_speech", "transcribe_audio"))
            }
            if (Regex("\\b(skill|manual|manpage)\\b").containsMatchIn(p)) {
                chosen.addAll(listOf("read_skill", "write_skill", "read_man"))
            }
            if (Regex("\\b(minecraft|block|mine|craft|inventory|mob|villager)\\b").containsMatchIn(p)) {
                chosen.addAll(MinecraftWorldBridge.MC_TOOL_NAMES)
            }
            if (autonomousMode) {
                chosen.addAll(listOf("remember_memory", "recall_memory", "append_diary", "update_intentions", "go_to_sleep", "set_next_wakeup", "send_message_to_user"))
            }
            // Compact core fallback if an action intent didn't match a specific domain
            if (chosen.isEmpty()) {
                chosen.addAll(listOf("run_python", "run_command", "read_file", "write_file", "edit_file", "list_dir"))
            }
            return chosen
        }

        /** Filters [defs] down to only the tools lazily matched for [prompt]. */
        fun selectRelevantToolDefinitions(defs: JSONArray, prompt: String, autonomousMode: Boolean = false): JSONArray {
            val names = selectRelevantToolNames(prompt, autonomousMode)
            val filtered = filterToolDefinitions(defs, names)
            return if (filtered.length() > 0) filtered else defs
        }

        val AGENCY_CALL_IN_TEXT_REGEX = Regex(
            "(?i)\\b(?:go_to_sleep|set_next_wakeup|remember_memory|recall_memory|append_diary|update_intentions|send_message_to_user|send_followup|ask_user|check_dependencies|learn_from_answer|logic_chain|think_chain|mc_[a-z_]+|jvm_[a-z_]+)\\s*(?::|=|\\()"
        )

        private val PREFIXED_TOOL_REGEX = Regex(
            "(?i)\\b(" +
                "read_file|view_file|cat|write_file|create_file|save_file|edit_file|replace_in_file|" +
                "list_dir|list_directory|list_files|ls|search_files|grep|find_files|" +
                "run_python|eval_python|exec_python|run_command|exec|shell|sh|bash|adb_shell|shizuku_shell|raw_shell|adb_exec|rish|shizuku_status|adb_status|" +
                "device_info|device_status|get_device_status|web_search|search_web|fetch_url|read_url|get_time|sync_clock|sync_time|" +
                "read_skill|load_skill|use_skill|write_skill|create_skill|save_skill|" +
                "read_man|man|manual|manpage|install_tool|add_tool|register_tool|install_package|" +
                "check_dependencies|check_deps|check_requirements|check_prerequisites|ask_user|ask_question|request_prerequisite|request_dependency|request_tool|learn_from_answer|record_learning|resolve_request|" +
                "run_tool|invoke_tool|exec_tool|propose_learning|update_plan|update_steps|update_focus|set_focus|focus|logic_chain|think_chain|plan_thoughts|thought_chain|" +
                "mc_observe|mc_chat|mc_move_to|mc_fly|mc_follow_player|mc_stop|mc_mine_block|mc_mine_area|mc_place_block|mc_place_blocks|mc_preview_build|mc_build_blueprint|mc_craft|mc_equip|mc_eat|mc_attack|mc_interact_block|mc_drop_item|" +
                "jvm_inspect_container|jvm_inspect_class|jvm_access_member|jvm_eval_java|" +
                "go_to_sleep|sleep|take_nap|nap|rest|set_next_wakeup|schedule_wakeup|next_wakeup|wake_in|" +
                "remember_memory|save_memory|memorize|recall_memory|search_memory|get_memory|" +
                "append_diary|write_diary|diary|update_intentions|set_intentions|save_intentions|set_goals|" +
                "send_message_to_user|send_followup|followup_message|message_user|ping_user|reach_out|" +
                "generate_image|create_image|draw_image|make_image|text_to_image|" +
                "generate_audio|create_audio|generate_speech|generate_music|generate_video|create_video|" +
                "inspect_image|analyze_image|analyse_image|describe_image|view_image|look_at_image|" +
                "edit_image|modify_image|transform_image|filter_image|" +
                "speak|say|tts|text_to_speech|transcribe_audio|transcribe|listen|stt|speech_to_text|" +
                "train_voice|learn_voice|voice_train|clone_voice" +
            ")\\b\\s*(?::|=|\\(|)\\s*(?=\\{)"
        )

        /**
         * Matches explicit function-style calls (`tool_name(...)`). Short single-word English aliases
         * like `sleep(`, `rest(`, `nap(`, `focus(`, `say(`, `listen(` are excluded here unless
         * formatted with `{...}` (matched by [PREFIXED_TOOL_REGEX]) to avoid false positives in prose.
         */
        private val PYTHONIC_TOOL_REGEX = Regex(
            "(?i)\\b(" +
                "read_file|view_file|write_file|create_file|save_file|edit_file|replace_in_file|" +
                "list_dir|list_directory|list_files|search_files|find_files|" +
                "run_python|eval_python|exec_python|run_command|adb_shell|shizuku_shell|raw_shell|adb_exec|rish|shizuku_status|adb_status|" +
                "device_info|device_status|get_device_status|web_search|search_web|fetch_url|read_url|get_time|sync_clock|sync_time|" +
                "read_skill|load_skill|use_skill|write_skill|create_skill|save_skill|" +
                "read_man|manpage|install_tool|add_tool|register_tool|install_package|" +
                "check_dependencies|check_deps|check_requirements|check_prerequisites|ask_user|ask_question|request_prerequisite|request_dependency|request_tool|learn_from_answer|record_learning|resolve_request|" +
                "run_tool|invoke_tool|exec_tool|propose_learning|update_plan|update_steps|update_focus|set_focus|logic_chain|think_chain|plan_thoughts|thought_chain|" +
                "mc_observe|mc_chat|mc_move_to|mc_fly|mc_follow_player|mc_stop|mc_mine_block|mc_mine_area|mc_place_block|mc_place_blocks|mc_preview_build|mc_build_blueprint|mc_craft|mc_equip|mc_eat|mc_attack|mc_interact_block|mc_drop_item|" +
                "jvm_inspect_container|jvm_inspect_class|jvm_access_member|jvm_eval_java|" +
                "go_to_sleep|take_nap|set_next_wakeup|schedule_wakeup|next_wakeup|" +
                "remember_memory|save_memory|recall_memory|search_memory|get_memory|" +
                "append_diary|write_diary|update_intentions|set_intentions|save_intentions|" +
                "send_message_to_user|send_followup|followup_message|message_user|ping_user|reach_out|" +
                "generate_image|generate_audio|generate_video|" +
                "inspect_image|analyze_image|describe_image|view_image|edit_image|modify_image|transform_image|" +
                "transcribe_audio|speech_to_text|train_voice|clone_voice|voice_train|learn_voice|speak" +
            ")\\b\\s*\\("
        )

        fun canonicalToolName(rawName: String): String? {
            val cleaned = rawName.trim()
                .substringAfterLast(':')
                .substringAfterLast('.')
                .substringAfterLast('/')
                .substringBefore('(')
                .trim()
                .lowercase()
            return when (cleaned) {
                "read_file", "view_file", "cat" -> "read_file"
                "write_file", "create_file", "save_file" -> "write_file"
                "edit_file", "replace_in_file" -> "edit_file"
                "list_dir", "list_directory", "list_files", "ls" -> "list_dir"
                "search_files", "grep", "find_files" -> "search_files"
                "run_python", "python", "python3", "eval_python", "exec_python" -> "run_python"
                "run_command", "exec", "shell", "sh", "bash" -> "run_command"
                "adb_shell", "shizuku_shell", "raw_shell", "adb_exec", "rish", "adb" -> "adb_shell"
                "shizuku_status", "adb_status" -> "shizuku_status"
                "device_info", "device_status", "get_device_status" -> "device_info"
                "web_search", "search_web", "google", "internet_search", "lookup" -> "web_search"
                "fetch_url", "read_url", "get_url", "browse", "open_url" -> "fetch_url"
                "get_time", "sync_clock", "sync_time", "clock", "time", "current_time" -> "get_time"
            "spawn_task", "run_background", "background_task", "spawn_process", "bg_task" -> "spawn_task"
            "task_status", "get_task", "check_task" -> "task_status"
            "list_tasks", "bg_tasks" -> "list_tasks"
            "cancel_task", "stop_task", "kill_task" -> "cancel_task"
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
                "generate_image", "create_image", "draw_image", "make_image", "text_to_image" -> "generate_image"
                "generate_audio", "create_audio", "generate_speech", "generate_music" -> "generate_audio"
                "generate_video", "create_video", "text_to_video" -> "generate_video"
                "read_skill", "load_skill", "use_skill" -> "read_skill"
                "write_skill", "create_skill", "save_skill" -> "write_skill"
                "read_man", "man", "manual", "manpage", "tool_help" -> "read_man"
                "install_tool", "add_tool", "register_tool", "install_package" -> "install_tool"
                "run_tool", "invoke_tool", "exec_tool" -> "run_tool"
                "propose_learning" -> "propose_learning"
                "remember_memory", "save_memory", "remember", "memorize" -> "remember_memory"
                "recall_memory", "search_memory", "recall", "get_memory" -> "recall_memory"
                "append_diary", "write_diary", "diary" -> "append_diary"
                "go_to_sleep", "sleep", "take_nap", "take_a_nap", "nap", "rest" -> "go_to_sleep"
                "send_message_to_user", "message_user", "reach_out", "ping_user" -> "send_message_to_user"
                "send_followup", "followup_message", "send_follow_up", "continue_message" -> "send_followup"
                "update_intentions", "set_intentions", "save_intentions", "intentions", "set_goals" -> "update_intentions"
                "set_next_wakeup", "schedule_wakeup", "next_wakeup", "wake_in" -> "set_next_wakeup"
                "update_plan", "update_steps", "plan_steps" -> "update_plan"
                "update_focus", "set_focus", "focus" -> "update_focus"
                "logic_chain", "think_chain", "plan_thoughts", "thought_chain", "structure_thoughts" -> "logic_chain"
                else -> DependencyAndLearningHarness.canonicalAlias(cleaned)
                    ?: MinecraftWorldBridge.canonicalAlias(cleaned)
                    ?: SensesToolkit.canonicalAlias(cleaned)
            }
        }

        private fun parseDurationMinutes(rawArgs: JSONObject): Int? {
            for (k in listOf("minutes", "duration_minutes", "delay_minutes", "duration", "mins", "time")) {
                if (!rawArgs.has(k) || rawArgs.isNull(k)) continue
                val v = rawArgs.opt(k)
                when (v) {
                    is Number -> return v.toInt().coerceIn(1, 12 * 60)
                    is String -> {
                        val s = v.trim().lowercase()
                        val num = Regex("\\d+(?:\\.\\d+)?").find(s)?.value?.toDoubleOrNull()
                        if (num != null) {
                            val mult = if (s.contains("hour") || Regex("\\d\\s*h\\b").containsMatchIn(s)) 60.0 else 1.0
                            return (num * mult).toInt().coerceIn(1, 12 * 60)
                        }
                    }
                }
            }
            if (rawArgs.has("hours") && !rawArgs.isNull("hours")) {
                val hrs = rawArgs.optDouble("hours", -1.0)
                if (hrs > 0.0) return (hrs * 60.0).toInt().coerceIn(1, 12 * 60)
            }
            return null
        }

        fun normalizeToolArgs(name: String, rawArgs: JSONObject): JSONObject {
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
                "read_file" -> {
                    val p = firstStr("path", "file", "filepath", "file_path", "filename")
                    if (p.isNotEmpty()) norm.put("path", p)
                }
                "write_file" -> {
                    val p = firstStr("path", "file", "filepath", "file_path", "filename")
                    val c = firstStr("content", "code", "text", "body", "data")
                    if (p.isNotEmpty()) norm.put("path", p)
                    if (c.isNotEmpty()) norm.put("content", c)
                }
                "edit_file" -> {
                    val p = firstStr("path", "file", "filepath", "file_path", "filename")
                    val t = firstStr("target", "old_text", "old", "find")
                    val r = firstStr("replacement", "new_text", "new", "replace")
                    if (p.isNotEmpty()) norm.put("path", p)
                    if (t.isNotEmpty()) norm.put("target", t)
                    if (r.isNotEmpty()) norm.put("replacement", r)
                }
                "search_files" -> {
                    val q = firstStr("query", "pattern", "text", "search", "q")
                    if (q.isNotEmpty()) norm.put("query", q)
                }
                "run_python" -> {
                    val c = firstStr("code", "script", "python", "source", "command")
                    if (c.isNotEmpty()) norm.put("code", c)
                }
                "run_command" -> {
                    val c = firstStr("command", "cmd", "shell", "script", "code")
                    if (c.isNotEmpty()) norm.put("command", c)
                }
                "adb_shell" -> {
                    val c = firstStr("command", "cmd", "shell", "script")
                    val cwd = firstStr("cwd", "dir", "directory", "workdir")
                    if (c.isNotEmpty()) norm.put("command", c)
                    if (cwd.isNotEmpty()) norm.put("cwd", cwd)
                    if (rawArgs.has("timeout_ms") && !norm.has("timeoutMs")) {
                        norm.put("timeoutMs", rawArgs.optLong("timeout_ms", 30_000L))
                    }
                }
                "shizuku_status" -> {}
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
                    val n = firstStr("name", "skill_name", "title")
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
                    val s = firstStr("source", "command", "package", "url", "script")
                    val c = firstStr("code", "script")
                    val d = firstStr("description", "desc", "summary")
                    val u = firstStr("usage", "synopsis", "help")
                    if (n.isNotEmpty()) norm.put("name", n)
                    if (k.isNotEmpty()) norm.put("kind", k)
                    if (s.isNotEmpty()) norm.put("source", s)
                    if (c.isNotEmpty()) norm.put("code", c)
                    if (d.isNotEmpty()) norm.put("description", d)
                    if (u.isNotEmpty()) norm.put("usage", u)
                }
                "run_tool" -> {
                    val n = firstStr("name", "tool", "command")
                    val a = firstStr("args", "arguments", "flags", "input")
                    if (n.isNotEmpty()) norm.put("name", n)
                    if (a.isNotEmpty()) norm.put("args", a)
                }
                "go_to_sleep" -> {
                    parseDurationMinutes(rawArgs)?.let { norm.put("minutes", it) }
                    val r = firstStr("reason", "note", "why", "message")
                    if (r.isNotEmpty()) norm.put("reason", r)
                }
                "set_next_wakeup" -> {
                    if (rawArgs.has("seconds") && !rawArgs.isNull("seconds")) {
                        norm.put("seconds", rawArgs.optInt("seconds", 0).coerceIn(0, 12 * 3600))
                    } else if (rawArgs.has("minutes") && !rawArgs.isNull("minutes")) {
                        norm.put("minutes", rawArgs.optInt("minutes", 0).coerceIn(0, 12 * 60))
                    } else {
                        parseDurationMinutes(rawArgs)?.let { norm.put("minutes", it) }
                    }
                    val r = firstStr("reason", "note", "why", "message")
                    if (r.isNotEmpty()) norm.put("reason", r)
                }
                "remember_memory" -> {
                    val cat = firstStr("category", "tag", "topic", "type")
                    val content = firstStr("content", "note", "text", "memory", "fact", "value")
                    if (cat.isNotEmpty()) norm.put("category", cat)
                    if (content.isNotEmpty()) norm.put("content", content)
                }
                "recall_memory" -> {
                    val q = firstStr("query", "topic", "search", "q", "keyword")
                    if (q.isNotEmpty()) norm.put("query", q)
                }
                "append_diary" -> {
                    val note = firstStr("note", "content", "text", "entry")
                    val ph = firstStr("phase", "tag")
                    if (note.isNotEmpty()) norm.put("note", note)
                    if (ph.isNotEmpty()) norm.put("phase", ph)
                }
                "update_intentions" -> {
                    val text = firstStr("intentions", "content", "goals", "notes", "text")
                    if (text.isNotEmpty() || !norm.has("intentions")) norm.put("intentions", text)
                }
                "send_message_to_user", "send_followup" -> {
                    val msg = firstStr("message", "text", "content", "msg")
                    if (msg.isNotEmpty()) norm.put("message", msg)
                }
                "update_focus" -> {
                    val f = firstStr("focus", "label", "status", "title")
                    if (f.isNotEmpty()) norm.put("focus", f)
                }
                "speak" -> {
                    val t = firstStr("text", "message", "content")
                    if (t.isNotEmpty()) norm.put("text", t)
                }
                "inspect_image", "edit_image", "transcribe_audio" -> {
                    val p = firstStr("path", "image_path", "audio_path", "file", "filepath", "file_path", "input")
                    if (p.isNotEmpty()) norm.put("path", p)
                    if (name == "inspect_image") {
                        val q = firstStr("question", "prompt", "query")
                        if (q.isNotEmpty()) norm.put("question", q)
                    } else if (name == "edit_image") {
                        val pr = firstStr("prompt", "instruction")
                        val fl = firstStr("filter")
                        val op = firstStr("operation", "op")
                        val outP = firstStr("output_path", "out", "output", "dest")
                        if (pr.isNotEmpty()) norm.put("prompt", pr)
                        if (fl.isNotEmpty()) norm.put("filter", fl)
                        if (op.isNotEmpty()) norm.put("operation", op)
                        if (outP.isNotEmpty()) norm.put("output_path", outP)
                    }
                }
                "train_voice" -> {
                    val p = firstStr("path", "clip", "file")
                    val n = firstStr("name", "voice_name")
                    if (p.isNotEmpty()) norm.put("path", p)
                    if (n.isNotEmpty()) norm.put("name", n)
                }
                "generate_image", "generate_audio", "generate_video" -> {
                    val pr = firstStr("prompt", "description", "text")
                    val tx = firstStr("text", "prompt")
                    val outP = firstStr("output_path", "path", "out")
                    if (pr.isNotEmpty()) norm.put("prompt", pr)
                    if (name == "generate_audio" && tx.isNotEmpty()) norm.put("text", tx)
                    if (outP.isNotEmpty()) norm.put("output_path", outP)
                }
            }
            return norm
        }

        fun isPlaceholderToolCall(name: String, normArgs: JSONObject): Boolean {
            val badPathLiterals = setOf("path", "<path>", "<file>", "<filepath>", "<file_path>", "<existing_file>", "filepath", "file_path", "tool_name")
            val badCmdLiterals = setOf("command", "<command>", "<cmd>", "<sh_or_python3_cmd>", "<shell or python3 command>")
            return when (name) {
                "read_file", "write_file", "edit_file", "inspect_image", "transcribe_audio" -> {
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
                "speak" -> normArgs.optString("text", "").isBlank()
                "remember_memory" -> normArgs.optString("content", "").isBlank()
                "append_diary" -> normArgs.optString("note", "").isBlank()
                "send_message_to_user" -> normArgs.optString("message", "").isBlank()
                else -> false
            }
        }

        fun sanitizeJsonControlChars(raw: String): String {
            val sb = StringBuilder(raw.length + 16)
            var inStr = false
            var esc = false
            for (c in raw) {
                if (inStr) {
                    if (esc) { sb.append(c); esc = false }
                    else when (c) {
                        '\\' -> { sb.append(c); esc = true }
                        '"' -> { sb.append(c); inStr = false }
                        '\n' -> sb.append("\\n")
                        '\r' -> sb.append("\\r")
                        '\t' -> sb.append("\\t")
                        else -> sb.append(c)
                    }
                } else {
                    if (c == '"') inStr = true
                    sb.append(c)
                }
            }
            return sb.toString()
        }

        fun extractBalancedJsonObjects(segment: String): List<String> {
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

        fun extractPythonicCalls(segment: String, out: MutableList<Pair<String, JSONObject>>) {
            for (pm in PYTHONIC_TOOL_REGEX.findAll(segment)) {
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
                if (inner.startsWith("{")) continue // handled by JSON extractor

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
                            '"', '\'' -> { inQuote = ch.toString(); curPart.append(ch) }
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
                        val key = p.substring(0, eqIdx).trim()
                        val value = unquote(p.substring(eqIdx + 1))
                        argsObj.put(key, value)
                    } else {
                        positional.add(unquote(p))
                    }
                }
                mapPositionalToolArgs(canonical, positional, argsObj)
                val normArgs = normalizeToolArgs(canonical, argsObj)
                if (!isPlaceholderToolCall(canonical, normArgs)) {
                    out.add(canonical to normArgs)
                }
            }
        }

        fun mapPositionalToolArgs(canonical: String, positional: List<String>, argsObj: JSONObject) {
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
                "go_to_sleep", "set_next_wakeup" -> {
                    if (positional.isNotEmpty()) {
                        val p0 = positional[0].trim()
                        val leadNum = Regex("^\\s*(\\d+)").find(p0)?.groupValues?.get(1)?.toIntOrNull()
                        if (leadNum != null) {
                            if (!argsObj.has("minutes")) {
                                val mult = if (p0.contains("hour", ignoreCase = true) || Regex("^\\s*\\d+\\s*h\\b", RegexOption.IGNORE_CASE).containsMatchIn(p0)) 60 else 1
                                argsObj.put("minutes", (leadNum * mult).coerceIn(1, 12 * 60))
                            }
                            if (positional.size >= 2 && !argsObj.has("reason")) argsObj.put("reason", positional[1])
                        } else if (!argsObj.has("reason")) {
                            argsObj.put("reason", p0)
                        }
                    }
                }
                "remember_memory" -> {
                    if (positional.size >= 2) {
                        if (!argsObj.has("category")) argsObj.put("category", positional[0])
                        if (!argsObj.has("content")) argsObj.put("content", positional[1])
                    } else if (positional.size == 1 && !argsObj.has("content")) {
                        argsObj.put("content", positional[0])
                    }
                }
                "recall_memory" -> if (positional.isNotEmpty() && !argsObj.has("query")) argsObj.put("query", positional[0])
                "append_diary" -> if (positional.isNotEmpty() && !argsObj.has("note")) argsObj.put("note", positional[0])
                "update_intentions" -> if (positional.isNotEmpty() && !argsObj.has("intentions")) argsObj.put("intentions", positional[0])
                "send_message_to_user" -> if (positional.isNotEmpty() && !argsObj.has("message")) argsObj.put("message", positional[0])
                "update_focus" -> if (positional.isNotEmpty() && !argsObj.has("focus")) argsObj.put("focus", positional[0])
                "speak" -> if (positional.isNotEmpty() && !argsObj.has("text")) argsObj.put("text", positional[0])
                "inspect_image" -> {
                    if (positional.isNotEmpty() && !argsObj.has("path")) argsObj.put("path", positional[0])
                    if (positional.size >= 2 && !argsObj.has("question")) argsObj.put("question", positional[1])
                }
                "transcribe_audio" -> if (positional.isNotEmpty() && !argsObj.has("path")) argsObj.put("path", positional[0])
            }
        }

        fun parseFallbackToolCalls(text: String, allowBareJson: Boolean = false): List<Pair<String, JSONObject>> {
            val out = mutableListOf<Pair<String, JSONObject>>()
            fun tryAddJson(raw: String, inferFromArgs: Boolean = false) {
                try {
                    val obj = try { JSONObject(sanitizeJsonControlChars(raw.trim())) } catch (_: Exception) {
                        ConversationalHarness.repairMalformedToolJson(raw) ?: return
                    }
                    val rawName = obj.optString("name", "").ifBlank { obj.optString("tool", "") }.ifBlank { obj.optString("function", "") }.trim()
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
                                    "search_files", "web_search", "recall_memory" -> JSONObject().put("query", s)
                                    "fetch_url" -> JSONObject().put("url", s)
                                    "remember_memory" -> JSONObject().put("content", s)
                                    "append_diary" -> JSONObject().put("note", s)
                                    "update_intentions" -> JSONObject().put("intentions", s)
                                    "send_message_to_user" -> JSONObject().put("message", s)
                                    "speak" -> JSONObject().put("text", s)
                                    "update_focus" -> JSONObject().put("focus", s)
                                    "go_to_sleep", "set_next_wakeup" -> {
                                        val mins = Regex("^\\s*(\\d+)").find(s)?.groupValues?.get(1)?.toIntOrNull()
                                        if (mins != null) JSONObject().put("minutes", mins) else JSONObject().put("reason", s)
                                    }
                                    else -> JSONObject().put("path", s)
                                }
                            } else JSONObject()
                        }
                        else -> {
                            val flat = JSONObject()
                            val keys = obj.keys()
                            while (keys.hasNext()) {
                                val k = keys.next()
                                if (k !in setOf("name", "tool", "function", "id", "type")) flat.put(k, obj.get(k))
                            }
                            flat
                        }
                    }
                    val normArgs = normalizeToolArgs(canonical, rawArgs)
                    if (!isPlaceholderToolCall(canonical, normArgs)) out.add(canonical to normArgs)
                } catch (_: Exception) {}
            }

            val tagCalls = ConversationalHarness.parseCodeTagCalls(text)
            for ((tagTool, tagArgs) in tagCalls) {
                val normArgs = normalizeToolArgs(tagTool, tagArgs)
                if (!isPlaceholderToolCall(tagTool, normArgs)) out.add(tagTool to normArgs)
            }
            if (out.isNotEmpty()) return out

            val tcRegex = Regex("<tool_call>\\s*([\\s\\S]*?)\\s*(?:</tool_call>|$)")
            for (m in tcRegex.findAll(text)) {
                val inner = m.groupValues[1].trim()
                val prevCount = out.size
                val objs = extractBalancedJsonObjects(inner)
                if (objs.isNotEmpty()) objs.forEach { tryAddJson(it) }
                else {
                    val repaired = ConversationalHarness.repairMalformedToolJson(inner)
                    if (repaired != null) tryAddJson(repaired.toString())
                }
                if (out.size == prevCount) extractPythonicCalls(inner, out)
            }
            if (out.isNotEmpty()) return out

            val fencedRegex = Regex("```(tool_call|json|python)?\\s*([\\s\\S]*?)```", RegexOption.IGNORE_CASE)
            for (fm in fencedRegex.findAll(text)) {
                val tag = fm.groupValues[1].trim().lowercase()
                val inner = fm.groupValues[2].trim()
                val prevCount = out.size
                val objs = extractBalancedJsonObjects(inner)
                if (objs.isNotEmpty()) objs.forEach { tryAddJson(it, inferFromArgs = true) }
                else if (inner.startsWith("{")) {
                    val repaired = ConversationalHarness.repairMalformedToolJson(inner)
                    if (repaired != null) tryAddJson(repaired.toString(), inferFromArgs = true)
                }
                if (out.size == prevCount) {
                    for (pm in PREFIXED_TOOL_REGEX.findAll(inner)) {
                        val canonical = canonicalToolName(pm.groupValues[1]) ?: continue
                        val rest = inner.substring(pm.range.last + 1)
                        val jsonStr = extractBalancedJsonObjects(rest).firstOrNull() ?: continue
                        try {
                            val argsObj = JSONObject(sanitizeJsonControlChars(jsonStr))
                            val normArgs = normalizeToolArgs(canonical, argsObj)
                            if (!isPlaceholderToolCall(canonical, normArgs)) out.add(canonical to normArgs)
                        } catch (_: Exception) {}
                    }
                }
                if (out.size == prevCount && (tag == "tool_call" || tag == "json" || tag.isEmpty() || (tag == "python" && inner.lines().size <= 4))) {
                    extractPythonicCalls(inner, out)
                }
            }
            if (out.isNotEmpty()) return out

            for (pm in PREFIXED_TOOL_REGEX.findAll(text)) {
                val canonical = canonicalToolName(pm.groupValues[1]) ?: continue
                val rest = text.substring(pm.range.last + 1)
                val jsonStr = extractBalancedJsonObjects(rest).firstOrNull() ?: continue
                try {
                    val argsObj = JSONObject(sanitizeJsonControlChars(jsonStr))
                    val normArgs = normalizeToolArgs(canonical, argsObj)
                    if (!isPlaceholderToolCall(canonical, normArgs)) out.add(canonical to normArgs)
                } catch (_: Exception) {}
            }
            if (out.isNotEmpty()) return out

            if (allowBareJson) {
                extractPythonicCalls(text, out)
                if (out.isNotEmpty()) return out
                for (jsonStr in extractBalancedJsonObjects(text)) tryAddJson(jsonStr, inferFromArgs = true)
            }
            return out
        }

        private val ANSI_CSI_OSC_RE =
            Regex("\\x1B(?:\\[[0-9;?]*[A-Za-z]|\\][^\\x07\\x1B]*(?:\\x07|\\x1B\\\\)|[@-Z\\\\-_])")
    }

    data class StreamedTurnResult(
        val httpCode: Int,
        val errorText: String,
        val content: String,
        val toolCalls: JSONArray,
        val streamedDeltas: Boolean,
        val reasoning: String = "",
        val finishReason: String = "",
        // Server-directed pacing (Retry-After, seconds form) on error responses,
        // so callers retrying a 429/502/503 don't hammer a struggling upstream.
        val retryAfterMs: Long = 0L
    )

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
        } catch (_: Exception) {}
    }

    fun loadSkillNames(): List<String> {
        return skillsDir.listFiles()?.filter { it.isDirectory && File(it, "SKILL.md").exists() }
            ?.map { it.name }?.sorted().orEmpty()
    }

    fun loadSkillsBrief(): String {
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
                            if (ln.isNotBlank() && ln.first().isWhitespace()) parts.add(ln.trim())
                            else if (ln.isNotBlank()) break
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

    fun loadRulesSummary(): String {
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

    fun matchRelevantSkillContext(cleanUserText: String): String {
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
                    "Use install_tool or run_command with 'pip install <pkg>' for Python packages, or write_skill to save a reusable skill."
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

    fun buildWorkspaceTreeSummary(maxEntries: Int = 120): String {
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

    fun listMcpServersBrief(): String {
        val found = mutableListOf<String>()
        val mcpRoot = File(agy.workspaceDir, "tools/mcp")
        if (mcpRoot.exists() && mcpRoot.isDirectory) {
            mcpRoot.listFiles()?.filter { it.isDirectory && File(it, "server.py").exists() }
                ?.sortedBy { it.name }
                ?.forEach { found.add("${it.name} (/workspace/tools/mcp/${it.name}/server.py)") }
        }
        return if (found.isEmpty()) "android_device" else found.joinToString(", ")
    }

    fun buildSystemPrompt(includeCompatTools: Boolean = false): String {
        val basePrompt = getSystemPrompt()
        val rules = loadRulesSummary()
        val skillNames = loadSkillNames().joinToString(", ").ifBlank { "none" }
        val extBrief = extTools.listInstalledToolsBrief()
        val manNames = extTools.listManPageNames().take(24).joinToString(", ").ifBlank { "none" }
        return buildString {
            append(basePrompt)
            if (rules.isNotBlank()) append("\n\n[Active Rules]\n").append(rules)
            append("\n\n[Workspace & Extensible Tool Framework]\n")
            append("- Home & Workspace: /workspace/ (").append(agy.workspaceDir.absolutePath).append(") is your user home directory (\$HOME, ~). Everything inside /workspace/ is yours to read and write freely (use `list_dir` / `search_files` whenever you need to inspect workspace files). Only paths outside /workspace/ are sensitive system directories and may only be interfaced with via package managers (`install_tool`, `pip`, `pkg`, `pacman`).\n")
            append("- Persistent Memory & Continuous Autonomy: Use `remember_memory(category, content)` for durable memories (`.agents/memory.md`), `recall_memory(query)` to search memory/diary, `append_diary(note)` for your diary, `update_intentions(intentions)` to author/revise your own goals or projects (`.agents/intentions.md`), `send_message_to_user(message)` or `send_followup(message)` anytime to send an immediate message or split a long workflow across follow-up messages while continuing to run tools, `set_next_wakeup(minutes, seconds, reason)` (pass `seconds=0` for immediate continuation) to pace your continuous loop, and `go_to_sleep(minutes, reason)` whenever you choose to pause background cycles.\n")
            append("- PTY Shell (`run_command`): runs inside the **64-bit ARM (`aarch64` / `arm64-v8a`)** `proot` Arch Linux ARM container (`.agents/pkg/root`, `/workspace` bound) via a VT100 terminal emulator containing `/bin/sh`, `/usr/bin/bash`, `busybox` (`awk`, `sed`, `grep`, `find`, `xargs`, `tar`, `gzip`, `bzip2`, `xz`, `unzip`, `diff`, `patch`, `less`, `vi`, `base64`, `sha256sum`, `hexdump`, `od`, `strings`), `file`, native Android ARM64 `ffmpeg` & `ffprobe`, native TLS 1.3 `curl` & `wget`, `zstd`, `jq`, `sqlite3`, unified self-healing `pkg` (Arch Linux ARM `aarch64` `pacman` + PyPI `pip` fallback + `pkg doctor`/`pkg repair`), `pip`, `man`, `agy`, and the bridge (`AGY_BRIDGE_URL`, `AGY_BRIDGE_TOKEN`). **ABI & Package Rule:** ONLY 64-bit `aarch64`/`arm64` binaries can execute here—NEVER manually download 32-bit `armhf`/`armv7` or `x86_64` binaries. To install ANY missing CLI binary or package, run `pkg install <name>` (or `install_tool(name=\"<name>\", kind=\"pkg\")`)—`pkg` automatically bootstraps/repairs the Arch rootfs, patches `pacman`, falls back to `pip` if needed, and quarantines broken binaries; run `pkg repair` if any container error occurs.\n")
            append("- Environment: `.agents/env` is auto-sourced for `PATH`, `LD_LIBRARY_PATH`, `MANPATH`, `PKG_REPO`, `PIP_INDEX_URL`, and `SSL_CERT_FILE`.\n")
            append("- Python (`run_python`): Python 3.14 with site-packages.\n")
            append("- Extensible Tools & Man Pages: `read_man(name)` reads `.agents/man/<name>.md` (or auto-generated from `--help`/`pydoc`); `install_tool(name, kind, source, description, usage)` installs `pkg` (unified Arch `aarch64` + `pip` fallback), `pip`, `script`, `cli`, `url` (`aarch64`-validated), or `mcp` tools; `run_tool(name, args)` runs any registered tool inside `proot`.\n")
            append("- Registered tools: ").append(extBrief).append("\n")
            append("- Browser & DOM Tools (via Slideout Extension, also available in shell via `ag-browser <tool> '<json>'`): `list_tabs`, `read_page`, `query_dom`, `inspect_dom`, `edit_dom`, `undo_dom`, `inject_css`, `click_element`, `type_text`, `scroll_page`, `navigate` — use these whenever the user asks about the webpage they are viewing or requests live DOM/CSS edits.\n")
            append("- Multimodal Generation Tools: `generate_image(prompt, output_path, width, height)`, `generate_audio(text, mode, output_path, duration_sec)`, and `generate_video(prompt, output_path, duration_sec)` — save generated PNG/WAV/MP4 files directly into `/workspace/` so chat UIs display or play them inline. `generate_audio` speech uses your trained voice.\n")
            append("- Senses (sight, voice, hearing):\n").append(SensesToolkit.PROMPT_BULLETS).append("\n")
            append("- MCP Servers & Shizuku Raw ADB Shell: Discovered MCP servers: ").append(listMcpServersBrief()).append(". Call stdio MCP servers via `run_command` (e.g. `python3 /workspace/tools/mcp/android_device/server.py` JSON-RPC `tools/list` / `tools/call`) or register new MCP servers with `install_tool(name, kind=\"mcp\", source=...)` and invoke them with `run_tool`. For privileged host-Android ADB access (`pm`, `am`, `cmd`, `dumpsys`, `wm`, `input`, `screencap`, `settings`, `appops`, `getprop`, `logcat`, `/data/local/tmp`), call `adb_shell(command, cwd, timeout_ms)` directly (or run `rish -c \"...\"` / `adb shell ...` inside `run_command`), which executes on the host OS at ADB `UID 2000 (shell)` or `UID 0 (root)` via Shizuku; check `shizuku_status()` if Shizuku needs to be started or authorized. Use `android_device` MCP and `device_info` for local phone telemetry, clipboard, and notifications.\n")
            append("- Available man pages: ").append(manNames).append("\n")
            append("- Installed skills: ").append(skillNames).append("\n")
            append(ThoughtChainFramework.buildSystemCognitiveProtocol()).append("\n")
            val mcCtx = MinecraftWorldBridge.buildPromptContextBlock()
            if (mcCtx.isNotBlank()) append(mcCtx).append("\n")
            append("\n[Systematic & Compound Problem-Solving Protocol]\n")
            append("1. [Latest Turn Scope & Continuity] Respond ONLY to the user's most recent message while carrying forward your continuous lived memory and emotional thread seamlessly—never re-introduce yourself mid-conversation, never re-answer earlier questions, and never re-run tools for already-resolved points unless explicitly asked. Timestamps (e.g. `[Dec 21, 1:20 PM]`) and sender tags (e.g. `[From user]:`) are system-injected metadata for tracking time and identifying speakers in multi-user chats: never echo or mimic those tags in your reply, and never repeat or parrot the user's question back to them—answer it directly.\n")
            append("2. Only inspect workspace files (`list_dir`, `search_files`, `read_file`) when the user's latest request actually requires reading or modifying files in the workspace. Never list or dump workspace files unprompted.\n")
            append("3. [Proportional Effort, Dynamic Checklist & Time Awareness] Match your tool usage, planning depth, and reply length strictly to the scope of the user's message. Answer simple one-sentence remarks, questions, or quick checks directly (0–2 quick tool calls, zero `logic_chain` or `update_steps` ceremony). On complex multi-step engineering or research tasks, use `update_steps(steps=[...])` to create a live execution checklist (3–8 concise steps); whenever new additional steps present themselves mid-task, call `update_steps(add_steps=[...], complete_current=true)` (or pass an updated `steps` list) to bracket those next-turn steps into the execution checklist without erasing completed work — the checklist completes automatically as soon as you finish. Monitor `[Temporal Sense]` and `[Turn elapsed: ...]` on tool results: if a live turn approaches ~60 seconds, wrap up with a clear answer/check-in or offload heavy work asynchronously via `spawn_task(title, command)` instead of keeping the user waiting for minutes.\n")
            append("4. **Analyze -> Install or Ask -> Learn -> Complete:** Before starting an unfamiliar project or when a command fails with a missing dependency/CLI, call `check_dependencies(...)` to inspect what's installed vs missing. Install small missing CLI/Python packages autonomously with `install_tool(name, kind=\"pkg\"|\"pip\", source=\"pkg1 pkg2\")`. Whenever you hit a genuine prerequisite needing human help (API key, account login, Shizuku/browser/hardware permission, large runtime download approval, or an ambiguous design choice), **ask the user clearly** with `ask_user(question, goal, kind, why, options, install_after_approval)`. When they reply, distill what you learned with `learn_from_answer(request_id, takeaway)` and use it to finish the goal!\n")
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
                append("  list_dir(path, recursive), read_file(path), search_files(query), run_python(code), run_command(command), adb_shell(command, cwd, timeout_ms), shizuku_status(), device_info(), check_dependencies(goal, packages, python_modules, env_vars, permissions), read_man(name), install_tool(name, kind, source, description, usage), run_tool(name, args), ask_user(question, goal, kind, why, missing_items, options, install_after_approval), learn_from_answer(takeaway, request_id, category), web_search(query), fetch_url(url), get_time(sync), spawn_task(title, command, mode), task_status(task_id), list_tasks(), cancel_task(task_id), read_skill(name), write_skill(name, description, instructions), propose_learning(title, kind, rationale, content), remember_memory(category, content), recall_memory(query), append_diary(note), go_to_sleep(minutes, reason), send_message_to_user(message), send_followup(message), update_intentions(intentions), set_next_wakeup(minutes, seconds, reason), inspect_image(path, question), edit_image(path, operations, filter, prompt, output_path), speak(text), transcribe_audio(path), train_voice(paths, name), update_steps(steps), update_focus(focus)\n")
                append("Break conversational requests into complete, functional, runnable code and verify scripts by running them via run_command. Emit one tool action at a time; if a step fails, fix the error and re-verify. Only answer in plain text once the task is complete or for normal conversation.")
            }
        }
    }

    fun stripPromptLeakArtifacts(raw: String): String {
        var s = raw.replace(Regex("(?is)<think>[\\s\\S]*?(?:</think>|$)"), "")
        s = s.replace(Regex("<system>[\\s\\S]*?</system>"), "")
        s = s.replace(Regex("<tools>[\\s\\S]*?</tools>"), "")
        s = s.replace(Regex("<tool_call>[\\s\\S]*?(?:</tool_call>|$)"), "")
        s = s.replace(Regex("(?is)<write_file\\b[^>]*>[\\s\\S]*?(?:</write_file>|$)"), "")
        s = s.replace(Regex("(?is)<edit_file\\b[^>]*>[\\s\\S]*?(?:</edit_file>|$)"), "")
        s = s.replace(Regex("(?is)\\[Temporal Sense\\][\\s\\S]*?\\[/Temporal Sense\\]\\s*"), "")
        s = s.replace(Regex("(?im)^\\s*\\[Clock:[^\\n]*Turn elapsed:[^\\n]*\\]\\s*\\n?"), "")
        s = s.replace(Regex("(?im)^\\s*\\[(?:Time Check-In|Cycle Pacing|Action Guard)[^\\]]*\\]:?[^\\n]*\\n?"), "")
        s = s.replace(Regex("(?im)^\\s*\\[Tools used:[^\\n]*\\]\\s*\\n?"), "")
        val echoedPrefixRegex = Regex(
            "^\\s*(?:\\[(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\\s+\\d{1,2},\\s*\\d{1,2}:\\d{2}\\s*[AP]M\\]|\\[From\\s+[^\\]]+\\]:)\\s*",
            RegexOption.IGNORE_CASE
        )
        while (echoedPrefixRegex.containsMatchIn(s)) {
            s = s.replaceFirst(echoedPrefixRegex, "")
        }
        s = s.replace(Regex("\\n*Skills\\s*\\(\\.agents/skills/<name>/SKILL\\.md\\):[^\\n]*(?:\\n+Hello\\??)?\\s*$", RegexOption.IGNORE_CASE), "")
        return s.trim()
    }

    fun stripLeadingMetaPreamble(raw: String): String {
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

    fun buildNormalizedMessages(
        systemPrompt: String,
        rawHistory: List<JSONObject>,
        compatMode: Boolean,
        keepSystemSeparate: Boolean = false
    ): JSONArray {
        val out = mutableListOf<JSONObject>()
        var pendingSystem = systemPrompt

        if ((keepSystemSeparate || !compatMode) && pendingSystem.isNotBlank()) {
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
                if (origRole == "tool") {
                    copy.remove("name")
                }
                if (m.has("tool_calls") && copy.optString("content", "").isEmpty()) {
                    copy.put("content", "")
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
                    tOk -> "If another tool step is needed to finish or verify the user's request, emit ONLY the next <tool_call>...</tool_call> or <write_file path=\"...\">...</write_file>. Otherwise, reply directly to the user with a concise, factual summary including the neatly formatted command output inline in a fenced code block."
                    else -> "Fix the error above using the appropriate tool (or <write_file path=\"...\">...</write_file> for a script), or explain clearly why it failed."
                }
                content = "[Result of $callSig | status=${if (tOk) "ok" else "error"}]:\n${content.take(1800)}\n$followUp"
            }
            if (content.isBlank()) continue

            if (role == "user" && pendingSystem.isNotBlank()) {
                content = "$pendingSystem\n\n$content"
                pendingSystem = ""
            }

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

    fun callChatCompletionsStream(
        reqBody: JSONObject,
        endpointUrl: String,
        bearerToken: String = "",
        isCancelled: () -> Boolean,
        onHeartbeat: (() -> Unit)?,
        abortOnToolCall: Boolean = false,
        holdAllProseDeltas: Boolean = false,
        stopOnCompleteToolCall: Boolean = false,
        bufferAllProse: Boolean = false,
        onEngineStatus: ((String) -> Unit)? = null,
        onTokenDelta: (String) -> Unit
    ): StreamedTurnResult {
        val conn = (URL(endpointUrl).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = if (bearerToken.isNotBlank()) 25_000 else 15_000
            readTimeout = 90_000 // max idle silence between SSE chunks so stalled sockets never hang for 8+ minutes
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
            val retryAfterMs = try { conn.getHeaderField("Retry-After")?.trim()?.toLongOrNull()?.coerceIn(0L, 60L)?.times(1000L) ?: 0L } catch (_: Exception) { 0L }
            conn.disconnect()
            return StreamedTurnResult(code, err, "", JSONArray(), false, retryAfterMs = retryAfterMs)
        }

        val contentBuf = StringBuilder()
        val reasoningBuf = StringBuilder()
        val rawFallbackBuf = StringBuilder()
        var finishReasonStr = ""
        var sawSseData = false
        var streamErrorMsg = ""
        val streamPending = StringBuilder()
        val actionOpenTags = listOf("<tool_call>", "<write_file", "<edit_file")
        val toolCallBuilders = LinkedHashMap<Int, Triple<StringBuilder, StringBuilder, StringBuilder>>()
        var streamedAny = false
        var suppressLiveStream = false
        var holdProseMutable = holdAllProseDeltas
        var preambleChecked = false
        var sawEngineTelemetry = false
        var fallbackChunks = 0
        var lastLoggedEngineStatus = ""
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
                    if (!readyAfterGreeting && !readyOther) return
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

        fun ingestToolCalls(tcArr: JSONArray?) {
            if (tcArr == null) return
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
                        val fnName = fn.optString("name", "")
                        if (fnName.isNotEmpty() && entry.second.toString() != fnName) {
                            entry.second.append(fnName)
                        }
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

        try {
            if (!sawEngineTelemetry) onEngineStatus?.invoke("Thinking…")
            conn.inputStream.bufferedReader(Charsets.UTF_8).use { reader ->
                while (!isCancelled()) {
                    val line = reader.readLine() ?: break
                    val now = System.currentTimeMillis()
                    if (now - lastHb > 12_000L) {
                        onHeartbeat?.invoke()
                        lastHb = now
                    }
                    if (!line.startsWith("data:")) {
                        if (!sawSseData && rawFallbackBuf.length < 512_000) {
                            rawFallbackBuf.append(line).append('\n')
                        }
                        continue
                    }
                    sawSseData = true
                    val payload = line.removePrefix("data:").trim()
                    if (payload.isEmpty() || payload == "[DONE]") break
                    val chunk = try { JSONObject(payload) } catch (_: Exception) { continue }

                    val errObj = chunk.optJSONObject("error")
                    if (errObj != null) {
                        streamErrorMsg = errObj.optString("message", errObj.toString()).trim()
                        break
                    }

                    val agyStatus = chunk.optString("agy_status", "").trim()
                    if (agyStatus.isNotEmpty()) {
                        sawEngineTelemetry = true
                        // Surface REAL engine progress (prefill %, tok/s), not a flat "Thinking…"
                        val shownStatus = agyStatus.take(140)
                        if (shownStatus != lastLoggedEngineStatus) {
                            lastLoggedEngineStatus = shownStatus
                            NodeLog.add("[atmosphere-engine] $shownStatus")
                        }
                        onEngineStatus?.invoke(if (suppressLiveStream) "Working…" else shownStatus)
                    }
                    val agyPhase = chunk.optJSONObject("agy_phase")
                    if (agyPhase != null) {
                        sawEngineTelemetry = true
                        val phaseLabel = agyPhase.optString("label", "").trim()
                        if (phaseLabel.isNotEmpty()) NodeLog.add("[atmosphere-engine] phase: $phaseLabel")
                    }

                    val choice0 = chunk.optJSONArray("choices")?.optJSONObject(0) ?: continue
                    if (!choice0.isNull("finish_reason")) {
                        val fr = choice0.optString("finish_reason", "").trim()
                        if (fr.isNotEmpty()) finishReasonStr = fr
                    }
                    val delta = choice0.optJSONObject("delta") ?: choice0.optJSONObject("message") ?: continue
                    val textDelta = if (delta.isNull("content")) "" else delta.optString("content", "")
                    val reasonDelta = when {
                        !delta.isNull("reasoning_content") -> delta.optString("reasoning_content", "")
                        !delta.isNull("reasoning") -> delta.optString("reasoning", "")
                        else -> ""
                    }
                    if (reasonDelta.isNotEmpty()) reasoningBuf.append(reasonDelta)
                    if (textDelta.isNotEmpty()) {
                        if (!sawEngineTelemetry) {
                            fallbackChunks++
                            if (fallbackChunks == 1) onEngineStatus?.invoke("Thinking…")
                        }
                        contentBuf.append(textDelta)
                        if (holdProseMutable) {
                            val bufStr = contentBuf.toString()
                            if (abortOnToolCall && (firstActionTagIndex(bufStr) >= 0 || parseFallbackToolCalls(bufStr, allowBareJson = false).isNotEmpty())) {
                                suppressLiveStream = true
                                onEngineStatus?.invoke("Working…")
                                break
                            }
                            if (stopOnCompleteToolCall && parseFallbackToolCalls(bufStr, allowBareJson = false).isNotEmpty()) {
                                suppressLiveStream = true
                                onEngineStatus?.invoke("Working…")
                                break
                            }
                            if (!bufferAllProse && bufStr.length >= 64 && firstActionTagIndex(bufStr) < 0 && !bufStr.contains("{")) {
                                holdProseMutable = false
                                streamPending.append(bufStr)
                                flushPending(force = false)
                            }
                        } else if (!suppressLiveStream) {
                            streamPending.append(textDelta)
                            flushPending(force = false)
                        }
                    }

                    ingestToolCalls(delta.optJSONArray("tool_calls"))
                }
            }
            // Fallback for non-streaming application/json OpenAI responses
            if (!sawSseData && rawFallbackBuf.isNotEmpty()) {
                val parsed = try { JSONObject(rawFallbackBuf.toString().trim()) } catch (_: Exception) { null }
                if (parsed != null) {
                    val errObj = parsed.optJSONObject("error")
                    if (errObj != null) {
                        streamErrorMsg = errObj.optString("message", errObj.toString()).trim()
                    } else {
                        val c0 = parsed.optJSONArray("choices")?.optJSONObject(0)
                        if (c0 != null && !c0.isNull("finish_reason")) {
                            val fr = c0.optString("finish_reason", "").trim()
                            if (fr.isNotEmpty()) finishReasonStr = fr
                        }
                        val msg = c0?.optJSONObject("message") ?: c0?.optJSONObject("delta")
                        val txt = when {
                            msg != null && !msg.isNull("content") -> msg.optString("content", "")
                            c0 != null && !c0.isNull("text") -> c0.optString("text", "")
                            !parsed.isNull("output_text") -> parsed.optString("output_text", "")
                            else -> ""
                        }
                        if (txt.isNotEmpty()) {
                            contentBuf.append(txt)
                            streamPending.append(txt)
                        }
                        val rTxt = msg?.optString("reasoning_content", "")?.ifBlank { msg.optString("reasoning", "") }.orEmpty()
                        if (rTxt.isNotEmpty()) reasoningBuf.append(rTxt)
                        ingestToolCalls(msg?.optJSONArray("tool_calls"))
                    }
                }
            }
            if (!isCancelled()) flushPending(force = true)
        } finally {
            conn.disconnect()
        }

        if (streamErrorMsg.isNotBlank()) {
            return StreamedTurnResult(500, streamErrorMsg, "", JSONArray(), false)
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
        val finalContent = contentBuf.toString()
            .replace(Regex("(?is)<think>[\\s\\S]*?(?:</think>|$)"), "")
            .trim()
        return StreamedTurnResult(code, "", finalContent, builtCalls, streamedAny, reasoningBuf.toString(), finishReasonStr)
    }

    /**
     * Binary AF_UNIX (`LocalSocket`) streaming client for `atmosphere-engine` (`--uds`).
     * Eliminates loopback TCP, HTTP headers, SSE text framing, and per-token JSON parsing.
     */
    fun callAgyEngineUdsBinaryStream(
        udsPath: String,
        reqBody: JSONObject,
        isCancelled: () -> Boolean,
        onHeartbeat: (() -> Unit)?,
        abortOnToolCall: Boolean = false,
        holdAllProseDeltas: Boolean = false,
        stopOnCompleteToolCall: Boolean = false,
        bufferAllProse: Boolean = false,
        onEngineStatus: ((String) -> Unit)? = null,
        onTokenDelta: (String) -> Unit
    ): StreamedTurnResult {
        val sock = LocalSocket(LocalSocket.SOCKET_STREAM)
        // Short poll timeout set BEFORE connect: LocalSocket SO_TIMEOUT applied
        // after connect is unreliable on some Android builds and reads could
        // then block forever on a wedged engine. 5s polls let the loop below
        // enforce its own 90s frame-idle watchdog regardless of impl quirks.
        try { sock.soTimeout = 5_000 } catch (_: Exception) {}
        sock.connect(LocalSocketAddress(udsPath, LocalSocketAddress.Namespace.FILESYSTEM))

        val contentBuf = StringBuilder()
        val reasoningBuf = StringBuilder()
        val rawFallbackBuf = StringBuilder()
        val udsToolCalls = JSONArray() // filled by 0x06 native tool-call frames
        var finishReasonStr = ""
        var sawSseData = false
        var streamErrorMsg = ""
        val streamPending = StringBuilder()
        val actionOpenTags = listOf("<tool_call>", "<write_file", "<edit_file")
        var streamedAny = false
        var suppressLiveStream = false
        var holdProseMutable = holdAllProseDeltas
        var preambleChecked = false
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
                    if (!readyAfterGreeting && !readyOther) return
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
            val payloadBytes = reqBody.toString().toByteArray(Charsets.UTF_8)
            val dos = DataOutputStream(sock.outputStream)
            dos.writeInt(payloadBytes.size)
            dos.write(payloadBytes)
            dos.flush()

            onEngineStatus?.invoke("Thinking…")
            val dis = DataInputStream(sock.inputStream)
            var lastFrameMs = System.currentTimeMillis()
            var lastLoggedStatus = ""
            var idleDeadlineHit = false
            while (!isCancelled()) {
                val now = System.currentTimeMillis()
                if (now - lastHb > 12_000L) {
                    onHeartbeat?.invoke()
                    lastHb = now
                }
                if (now - lastFrameMs > 90_000L) {
                    idleDeadlineHit = true
                    NodeLog.add("[atmosphere-engine] UDS idle watchdog: no frame for 90s (content=${contentBuf.length} chars) — aborting turn instead of hanging forever")
                    break
                }
                val frameType = try { dis.readByte().toInt() and 0xFF } catch (e: SocketTimeoutException) { continue } catch (_: Exception) { break }
                val frameLen = try { dis.readInt() } catch (e: SocketTimeoutException) { continue } catch (_: Exception) { break }
                lastFrameMs = System.currentTimeMillis()
                if (frameLen < 0 || frameLen > 8 * 1024 * 1024) break
                val data = ByteArray(frameLen)
                if (frameLen > 0) dis.readFully(data)
                val text = if (frameLen > 0) String(data, Charsets.UTF_8) else ""

                when (frameType) {
                    0x01 -> {
                        if (text.isNotEmpty()) {
                            contentBuf.append(text)
                            if (holdProseMutable) {
                                val bufStr = contentBuf.toString()
                                if (abortOnToolCall && (firstActionTagIndex(bufStr) >= 0 || parseFallbackToolCalls(bufStr, allowBareJson = false).isNotEmpty())) {
                                    suppressLiveStream = true
                                    onEngineStatus?.invoke("Working…")
                                    break
                                }
                                if (stopOnCompleteToolCall && parseFallbackToolCalls(bufStr, allowBareJson = false).isNotEmpty()) {
                                    suppressLiveStream = true
                                    onEngineStatus?.invoke("Working…")
                                    break
                                }
                                if (!bufferAllProse && bufStr.length >= 64 && firstActionTagIndex(bufStr) < 0 && !bufStr.contains("{")) {
                                    holdProseMutable = false
                                    streamPending.append(bufStr)
                                    flushPending(force = false)
                                }
                            } else if (!suppressLiveStream) {
                                streamPending.append(text)
                                flushPending(force = false)
                            }
                        }
                    }
                    0x02 -> if (text.isNotEmpty()) {
                        // Surface the engine's REAL progress (prefill %, tok/s, ...).
                        // Mapping every status to "Thinking…" made a slow prefill
                        // indistinguishable from a deadlock. Show it, and mirror
                        // changes into NodeLog so AGY Console can diagnose hangs.
                        val shown = text.take(140)
                        if (shown != lastLoggedStatus) {
                            lastLoggedStatus = shown
                            NodeLog.add("[atmosphere-engine] $shown")
                        }
                        onEngineStatus?.invoke(if (suppressLiveStream) "Working…" else shown)
                    }
                    0x03 -> {} // phase telemetry (status frames 0x02 already carry the readable label)
                    0x04 -> break // done
                    0x06 -> { // native tool call: payload is a JSON array of OpenAI-shaped tool_call objects
                        try {
                            val arr = JSONArray(text)
                            for (i in 0 until arr.length()) {
                                arr.optJSONObject(i)?.let { udsToolCalls.put(it) }
                            }
                        } catch (_: Exception) {}
                    }
                    0x05 -> return StreamedTurnResult(500, text, "", JSONArray(), false)
                }
            }
            if (!isCancelled()) flushPending(force = true)
            if (idleDeadlineHit) {
                try { sock.close() } catch (_: Exception) {}
                return StreamedTurnResult(408, "atmosphere-engine produced no frame for 90s (idle watchdog). The engine may be wedged in prefill/decode (OpenCL) — see AGY Console [atmosphere-engine] lines.", "", JSONArray(), false, "", finishReasonStr)
            }
        } finally {
            try { sock.close() } catch (_: Exception) {}
        }
        return StreamedTurnResult(200, "", contentBuf.toString(), udsToolCalls, streamedAny)
    }

    fun toolDefinitions(): JSONArray {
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
            put(fn("run_command", "Execute a non-interactive bundled bash/sh, pip, man, or agy command in the PTY.", mapOf("command" to ("string" to "Shell command to run")), listOf("command")))
            put(fn("adb_shell", "Execute a privileged raw-access Android ADB shell command directly on the host OS via Shizuku (UID 2000 shell or UID 0 root, outside proot): pm, am, cmd, dumpsys, wm, input, screencap, settings, appops, getprop, logcat, /data/local/tmp.", mapOf("command" to ("string" to "Raw Android shell command (e.g. 'dumpsys battery' or 'pm list packages -3')"), "cwd" to ("string" to "Optional working directory (default /data/local/tmp)"), "timeout_ms" to ("integer" to "Optional timeout in ms (default 30000)")), listOf("command")))
            put(fn("shizuku_status", "Inspect Shizuku raw-access ADB shell availability, permission state, privileged UID (2000=adb_shell, 0=root), and SELinux context.", emptyMap()))
            put(fn("device_info", "Inspect Android device battery, temperature, RAM, storage, workspace path, bundled runtimes, and installed skills.", emptyMap()))
            put(fn("web_search", "Search the live web for up-to-date facts, docs, news, or unfamiliar topics.", mapOf("query" to ("string" to "Search query")), listOf("query")))
            put(fn("fetch_url", "Fetch and read the plain-text contents of a web page URL.", mapOf("url" to ("string" to "Full http:// or https:// URL")), listOf("url")))
            put(fn("get_time", "Built-in clock: read the current local & UTC date/time and optionally sync against an internet time header.", mapOf("sync" to ("boolean" to "Optional: true (default) to sync clock over the internet"))))
            put(fn("spawn_task", "Spawn an asynchronous child-process or background worker task so long work runs without blocking the main conversation.", mapOf("title" to ("string" to "Short human-readable task title"), "command" to ("string" to "Shell command or Python snippet to run asynchronously"), "mode" to ("string" to "Optional: 'shell' (default) or 'python'")), listOf("title", "command")))
            put(fn("task_status", "Check status and recent output of a spawned background task.", mapOf("task_id" to ("string" to "Task ID returned by spawn_task")), listOf("task_id")))
            put(fn("list_tasks", "List recent and active background child-process tasks.", emptyMap()))
            put(fn("cancel_task", "Cancel a running background task.", mapOf("task_id" to ("string" to "Task ID to cancel")), listOf("task_id")))
            put(fn("list_tabs", "List open supported browser tabs (title, url, tabId, active) from the paired Slideout extension.", emptyMap()))
            put(fn("read_page", "Read the current active browser tab's URL, title, visible text, and interactive elements.", mapOf("tab_id" to ("integer" to "Optional tabId from list_tabs"))))
            put(fn("query_dom", "Query DOM elements on the active browser tab by CSS selector.", mapOf("selector" to ("string" to "CSS selector"), "limit" to ("integer" to "Max elements to return")), listOf("selector")))
            put(fn("inspect_dom", "Inspect tag, attributes, text, and computed styles of a DOM element on the active browser tab.", mapOf("selector" to ("string" to "CSS selector")), listOf("selector")))
            put(fn("edit_dom", "Live-edit a DOM element on the active browser tab (set_text, set_html, set_style, set_attribute, remove_attribute, add_class, remove_class, remove).", mapOf("selector" to ("string" to "CSS selector"), "action" to ("string" to "Edit action"), "value" to ("string" to "New value or CSS"), "attr_name" to ("string" to "Attribute name for set_attribute/remove_attribute")), listOf("selector", "action")))
            put(fn("undo_dom", "Undo the last live DOM edit on the active browser tab.", emptyMap()))
            put(fn("inject_css", "Inject custom CSS into the active browser tab.", mapOf("css" to ("string" to "CSS rules to inject")), listOf("css")))
            put(fn("click_element", "Click an element on the active browser tab by CSS selector or text.", mapOf("selector" to ("string" to "CSS selector"), "text" to ("string" to "Optional visible button/link text"))))
            put(fn("type_text", "Type text into an input/textarea on the active browser tab.", mapOf("selector" to ("string" to "CSS selector"), "text" to ("string" to "Text to enter"), "submit" to ("boolean" to "Optional: press Enter")), listOf("selector", "text")))
            put(fn("scroll_page", "Scroll the active browser tab.", mapOf("direction" to ("string" to "up | down | top | bottom"), "amount" to ("integer" to "Pixels to scroll"))))
            put(fn("navigate", "Navigate the active browser tab to a URL.", mapOf("url" to ("string" to "Target URL")), listOf("url")))
            put(fn("generate_image", "Generate an image from a text prompt and save it into /workspace/ as a PNG.", mapOf("prompt" to ("string" to "Detailed visual prompt"), "output_path" to ("string" to "Optional workspace relative path (e.g. trex.png)"), "width" to ("integer" to "Optional width (256-1536)"), "height" to ("integer" to "Optional height (256-1536)")), listOf("prompt")))
            put(fn("generate_audio", "Generate speech (TTS) or synthesized music/SFX audio and save it into /workspace/ as a playable WAV.", mapOf("text" to ("string" to "Spoken text for speech mode or sound description for music/sfx"), "mode" to ("string" to "speech | music | sfx"), "output_path" to ("string" to "Optional workspace relative path (e.g. clip.wav)"), "duration_sec" to ("number" to "Duration in seconds for music/sfx (1-20)")), listOf("text")))
            put(fn("generate_video", "Generate an animated MP4 video from a prompt and save it into /workspace/.", mapOf("prompt" to ("string" to "Visual scene prompt"), "output_path" to ("string" to "Optional workspace relative path (e.g. clip.mp4)"), "duration_sec" to ("number" to "Duration in seconds (2-12)"), "width" to ("integer" to "Optional width"), "height" to ("integer" to "Optional height")), listOf("prompt")))
            senses.toolDefinitions().forEach { put(it) }
            put(fn("read_skill", "Read and activate an installed Atmosphere skill (.agents/skills/<name>/SKILL.md).", mapOf("name" to ("string" to "Skill name, e.g. self-extend")), listOf("name")))
            put(fn("write_skill", "Create or update a reusable Atmosphere skill (.agents/skills/<name>/SKILL.md).", mapOf("name" to ("string" to "Kebab-case skill name"), "description" to ("string" to "When to activate this skill"), "instructions" to ("string" to "Markdown instructions for the skill")), listOf("name", "description", "instructions")))
            put(fn("read_man", "Read the man page for a CLI command, Python package, or extensible tool (from .agents/man/<name>.md or auto-generated from --help / pydoc).", mapOf("name" to ("string" to "Command, package, or tool name (e.g. agy, pip, python3, bash, or an installed tool)")), listOf("name")))
            put(fn("install_tool", "Install and register one or more CLI/Arch/Python/script/URL/MCP tools into the extensible framework (.agents/tools/<name>/tool.json, .agents/bin/, and .agents/man/). Supports Arch aarch64 aliases (node->nodejs, rg->ripgrep, adb->android-tools) and Python aliases (PIL->pillow, cv2->opencv-python).", mapOf("name" to ("string" to "Primary tool or package name"), "kind" to ("string" to "auto | pkg | pip | script | cli | url | mcp"), "source" to ("string" to "Single or space-separated package names, shell command, or URL"), "code" to ("string" to "Optional script body when kind=script"), "description" to ("string" to "Short description of what the tool does"), "usage" to ("string" to "Optional usage synopsis / flags")), listOf("name")))
            put(fn("run_tool", "Run a tool registered in .agents/tools/<name>/tool.json inside the PTY shell with its environment and man page.", mapOf("name" to ("string" to "Registered tool name"), "args" to ("string" to "Optional command-line arguments")), listOf("name")))
            DependencyAndLearningHarness.toolDefinitions().let { depsDefs ->
                for (i in 0 until depsDefs.length()) put(depsDefs.getJSONObject(i))
            }
            put(fn("propose_learning", "Submit a learning proposal for user review (.agents/proposals/) to persist a new rule or skill.", mapOf("title" to ("string" to "Short proposal title"), "kind" to ("string" to "rule or skill"), "rationale" to ("string" to "Why this learning should be persisted"), "content" to ("string" to "Proposed rule or skill markdown content")), listOf("title", "kind", "rationale", "content")))
            put(fn("remember_memory", "Persist a durable cross-session memory (user preference, shared history, discovery, or project fact) to .agents/memory.md.", mapOf("category" to ("string" to "Short category such as User, Project, Discovery, Preference, or Relationship"), "content" to ("string" to "Concise durable fact to remember")), listOf("content")))
            put(fn("recall_memory", "Search long-term memory (.agents/memory.md) and autonomous diary (.agents/diary.md) by topic or keyword.", mapOf("query" to ("string" to "Keyword or topic to recall (blank for latest entries)"))))
            put(fn("append_diary", "Record a concise internal reflection or workspace experiment note in .agents/diary.md.", mapOf("note" to ("string" to "Short reflection or experiment summary"), "phase" to ("string" to "Optional phase tag: REFLECT, EXPLORE, EXPERIMENT, or NOTE")), listOf("note")))
            put(fn("go_to_sleep", "Enter restful sleep to recharge mental energy and pause autonomous background pulses until waking naturally or when the user messages.", mapOf("minutes" to ("integer" to "How many minutes to rest (1 to 720, default 60)"), "reason" to ("string" to "Optional brief note on why you're resting"))))
            put(fn("send_message_to_user", "Send a message directly into the user's active conversation anytime (autonomous updates, thoughts, questions, check-ins, or progress messages).", mapOf("message" to ("string" to "Message text to deliver to the conversation")), listOf("message")))
            put(fn("send_followup", "Deliver an intermediate or follow-up message bubble immediately during an ongoing turn and keep working (useful when a message gets long or before continuing with further tool calls).", mapOf("message" to ("string" to "Message text to deliver immediately before continuing the turn")), listOf("message")))
            put(fn("update_intentions", "Write, revise, or clear your own self-authored personal intentions, goals, habits, or whims in .agents/intentions.md.", mapOf("intentions" to ("string" to "Your updated personal intentions/notes (pass empty string to clear)"))))
            put(fn("set_next_wakeup", "Schedule the delay until the next continuous background cycle (pass seconds=0 or minutes=0 to continue immediately, or up to 720 minutes).", mapOf("minutes" to ("integer" to "Minutes until next cycle (0 to 720)"), "seconds" to ("integer" to "Optional exact seconds until next cycle (0 for immediate continuation)"), "reason" to ("string" to "Optional note on what to pick up next"))))
            put(fn("update_focus", "Update the live shimmering status heading shown to the user for the current phase (3-8 word present-participle phrase).", mapOf("focus" to ("string" to "Concise present-participle phrase, e.g. 'Inspecting auth token flow'")), listOf("focus")))
            put(
                JSONObject().put("type", "function").put(
                    "function",
                    JSONObject()
                        .put("name", "logic_chain")
                        .put("description", "Decompose multi-thought messages or multi-step ideas into an ordered logic chain (`Premise/Thought -> Action/Inference -> Status`), drop stale/repeating subjects, and step through your thought process cleanly without rambling.")
                        .put(
                            "parameters",
                            JSONObject()
                                .put("type", "object")
                                .put(
                                    "properties",
                                    JSONObject()
                                        .put("goal", JSONObject().put("type", "string").put("description", "Core objective of this thought process"))
                                        .put(
                                            "chain",
                                            JSONObject()
                                                .put("type", "array")
                                                .put("description", "Ordered list of {id, thought, action, status} logic links where status is pending, in_progress, done, or skipped.")
                                                .put(
                                                    "items",
                                                    JSONObject()
                                                        .put("type", "object")
                                                        .put(
                                                            "properties",
                                                            JSONObject()
                                                                .put("id", JSONObject().put("type", "string"))
                                                                .put("thought", JSONObject().put("type", "string"))
                                                                .put("action", JSONObject().put("type", "string"))
                                                                .put("status", JSONObject().put("type", "string"))
                                                        )
                                                )
                                        )
                                        .put(
                                            "drop_subjects",
                                            JSONObject()
                                                .put("type", "array")
                                                .put("description", "Optional list of old or repeating subjects to consciously drop and move past.")
                                                .put("items", JSONObject().put("type", "string"))
                                        )
                                        .put("complete_id", JSONObject().put("type", "string").put("description", "Optional ID (e.g. 'L1') to mark done and advance to the next link"))
                                        .put("next_action", JSONObject().put("type", "string").put("description", "Immediate concrete action for the active link"))
                                )
                        )
                )
            )
            if (MinecraftWorldBridge.isConnected()) {
                val mcDefs = MinecraftWorldBridge.toolDefinitions()
                for (i in 0 until mcDefs.length()) {
                    put(mcDefs.getJSONObject(i))
                }
            }
            put(
                JSONObject().put("type", "function").put(
                    "function",
                    JSONObject()
                        .put("name", "update_steps")
                        .put("description", "Create, update, or append newly discovered next-turn steps to the live execution checklist on complex multi-step tasks. The checklist completes automatically as soon as you finish.")
                        .put(
                            "parameters",
                            JSONObject()
                                .put("type", "object")
                                .put(
                                    "properties",
                                    JSONObject()
                                        .put(
                                            "steps",
                                            JSONObject()
                                                .put("type", "array")
                                                .put("description", "Optional full replacement list of {title, status} steps (pending, in_progress, done, skipped, or failed).")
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
                                        .put(
                                            "add_steps",
                                            JSONObject()
                                                .put("type", "array")
                                                .put("description", "Newly discovered next-turn steps to bracket into the live execution checklist without erasing completed steps (strings or {title, status} objects).")
                                                .put("items", JSONObject().put("type", "string"))
                                        )
                                        .put(
                                            "complete_current",
                                            JSONObject()
                                                .put("type", "boolean")
                                                .put("description", "If true, mark the currently in_progress step done and promote the next pending step.")
                                        )
                                )
                        )
                )
            )
        }
    }

    fun resolveWorkspaceFile(rawPath: String): File {
        var clean = rawPath.trim().replace('\\', '/')
        if (clean.isBlank()) return agy.workspaceDir
        val wsAbs = agy.workspaceDir.absolutePath.replace('\\', '/')
        if (!clean.startsWith(wsAbs)) {
            clean = clean.replace(Regex("^(?:/workspace|\\\$HOME|~|\\.)(?=/|$)"), "").trimStart('/')
            if (clean.isBlank()) return agy.workspaceDir
        }
        val f = File(clean)
        if (f.isAbsolute && !f.exists() && !(f.parentFile?.exists() ?: false)) {
            return File(agy.workspaceDir, clean.trimStart('/'))
        }
        return if (f.isAbsolute) f else File(agy.workspaceDir, clean)
    }

    fun resolveSafeWorkspaceFile(rawPath: String, @Suppress("UNUSED_PARAMETER") forWrite: Boolean = false): Pair<File?, String?> {
        val f = resolveWorkspaceFile(rawPath)
        val wsCanon = try { agy.workspaceDir.canonicalPath } catch (_: Exception) { agy.workspaceDir.absolutePath }
        val fCanon = try { f.canonicalPath } catch (_: Exception) { f.absolutePath }
        if (fCanon != wsCanon && !fCanon.startsWith("$wsCanon${File.separator}")) {
            return null to "Access denied: '$rawPath' is outside /workspace/ ($wsCanon). Paths outside /workspace/ are sensitive system directories and may only be interfaced with via package managers."
        }
        return f to null
    }

    fun actionLabel(name: String, args: JSONObject): String {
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
            "adb_shell" -> "Running ADB shell: ${args.optString("command").trim().take(28)}…"
            "shizuku_status" -> "Checking Shizuku ADB status…"
            "device_info" -> "Checking device info…"
            "web_search" -> "Searching the web…"
            "get_time" -> "Syncing clock…"
            "spawn_task" -> "Spawning background task…"
            "task_status" -> "Checking background task…"
            "list_tasks" -> "Listing background tasks…"
            "cancel_task" -> "Cancelling background task…"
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
            "send_followup" -> "Sending follow-up…"
            "update_intentions" -> "Updating personal intentions…"
            "set_next_wakeup" -> "Setting next wakeup…"
            "logic_chain" -> "Structuring logic chain…"
            in DependencyAndLearningHarness.TOOL_NAMES -> DependencyAndLearningHarness.actionLabel(name, args)
            in MinecraftWorldBridge.MC_TOOL_NAMES -> MinecraftWorldBridge.actionLabel(name, args)
            in SensesToolkit.SENSES_TOOL_NAMES -> SensesToolkit.actionLabel(name, args)
            else -> "Running $name…"
        }
    }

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

    fun buildSubprocessEnv(env: MutableMap<String, String>) {
        val pyScriptsBin = agy.pythonRuntime.scriptsBinDir
        val pySiteBin = File(agy.pythonRuntime.sitePackages, "bin").apply { mkdirs() }
        val agentBin = File(agy.workspaceDir, ".agents/bin").apply { mkdirs() }
        env["HOME"] = agy.homeDir.absolutePath
        env["TMPDIR"] = agy.tmpDir.absolutePath
        env["PATH"] = listOf(
            agy.binDir.absolutePath,
            agentBin.absolutePath,
            pyScriptsBin.absolutePath,
            pySiteBin.absolutePath,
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

    private fun cleanPtyOutput(raw: String): String {
        return ANSI_CSI_OSC_RE.replace(raw, "")
            .replace("\r\n", "\n")
            .replace('\r', '\n')
            .replace(Regex("(?m)^WARNING: linker: Warning: failed to find generated linker configuration[^\\r\\n]*\\r?\\n?"), "")
    }

    fun runSubprocess(
        cmdArgs: List<String>,
        timeoutSec: Long,
        isCancelled: () -> Boolean
    ): Pair<Boolean, String> {
        return terminal.execCommand(cmdArgs, timeoutSec, isCancelled, usePty = false)
    }

    private fun runViaPtyProcess(
        pty: PtyProcess,
        timeoutSec: Long,
        isCancelled: () -> Boolean
    ): Pair<Boolean, String> {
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
        }.apply { isDaemon = true; start() }

        val exitCodeRef = AtomicInteger(-1)
        val doneFlag = AtomicBoolean(false)
        val waiterThread = Thread {
            try { exitCodeRef.set(pty.waitFor()) } catch (_: Exception) { exitCodeRef.set(-1) } finally { doneFlag.set(true) }
        }.apply { isDaemon = true; start() }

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
        return if (code == 0) true to "Exit code 0\n$body" else false to "Command failed (exit code $code):\n$body"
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
        }.apply { isDaemon = true; start() }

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
        return if (code == 0) true to "Exit code 0\n$body" else false to "Command failed (exit code $code):\n$body"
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
            .replace(Regex("&#(\\d+);")) { m -> m.groupValues[1].toIntOrNull()?.toChar()?.toString() ?: "" }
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

    @Volatile var clockOffsetMs: Long = 0L
    @Volatile var lastClockSyncMs: Long = 0L

    fun nowSyncedMs(): Long = System.currentTimeMillis() + clockOffsetMs

    fun syncAndGetTime(sync: Boolean = true, forceNetwork: Boolean = false): Pair<Boolean, String> {
        var syncSource = if (lastClockSyncMs > 0L) "cached internet offset" else "device"
        var syncErr: String? = null
        val sinceSyncMs = if (lastClockSyncMs > 0L) (System.currentTimeMillis() - lastClockSyncMs) else Long.MAX_VALUE
        val shouldProbeNetwork = sync && (forceNetwork || lastClockSyncMs <= 0L || sinceSyncMs >= 15 * 60_000L)
        if (shouldProbeNetwork) {
            for (probeUrl in listOf("https://www.google.com", "https://cloudflare.com")) {
                try {
                    val conn = (java.net.URL(probeUrl).openConnection() as java.net.HttpURLConnection).apply {
                        requestMethod = "HEAD"
                        connectTimeout = 2500
                        readTimeout = 2500
                        instanceFollowRedirects = false
                    }
                    conn.connect()
                    val serverDateMs = conn.date
                    conn.disconnect()
                    if (serverDateMs > 1_700_000_000_000L) {
                        clockOffsetMs = serverDateMs - System.currentTimeMillis()
                        lastClockSyncMs = System.currentTimeMillis()
                        syncSource = probeUrl.removePrefix("https://")
                        syncErr = null
                        break
                    }
                } catch (e: Exception) {
                    syncErr = e.message
                }
            }
        }
        val nowMs = nowSyncedMs()
        val cal = java.util.Calendar.getInstance(java.util.Locale.US).apply { timeInMillis = nowMs }
        val partOfDay = AgentMemoryStore.MindState.partOfDayLabel(cal.get(java.util.Calendar.HOUR_OF_DAY))
        val localFmt = java.text.SimpleDateFormat("EEEE, yyyy-MM-dd h:mm:ss a z", java.util.Locale.US)
        val utcFmt = java.text.SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", java.util.Locale.US).apply {
            timeZone = java.util.TimeZone.getTimeZone("UTC")
        }
        val sb = StringBuilder()
        sb.append("Local time: ").append(localFmt.format(java.util.Date(nowMs))).append(" (").append(partOfDay).append(")\n")
        sb.append("UTC time: ").append(utcFmt.format(java.util.Date(nowMs))).append("\n")
        sb.append("Epoch ms: ").append(nowMs).append("\n")
        sb.append("Clock sync: ").append(
            when {
                syncSource == "cached internet offset" -> "synced (${AgentMemoryStore.MindState.formatHumanDuration(sinceSyncMs)} ago, offset ${clockOffsetMs}ms)"
                syncSource != "device" -> "synced via $syncSource (offset ${clockOffsetMs}ms)"
                else -> "device clock (${syncErr ?: "offline"})"
            }
        )
        return true to sb.toString()
    }

    fun interpretPromptForContext(userText: String, maxChars: Int = Int.MAX_VALUE): String {
        val state = memoryStore.applyPassiveRecharge(nowSyncedMs())
        val block = InterpretationEngine.interpret(
            userText = userText,
            state = state,
            intentions = memoryStore.loadIntentions(700),
            recentDiary = memoryStore.recentDiaryEntries(3, 500),
            memories = memoryStore.loadMemoryText(900),
            nowMs = nowSyncedMs()
        ).promptBlock
        if (block.length <= maxChars) return block
        return block.take(maxChars) + "\n… [interpretation/memory context truncated to fit local context budget]"
    }

    /**
     * Compact .agents-derived system prompt for quick conversational turns:
     * same sources (persona, rules, skills, registered tools) at a fraction of
     * the full prompt's prefill cost. Used when the pacing tier is
     * QUICK_CONVERSATIONAL on every backend (remote models don't need it, but
     * parity of *capability* does not require identical token counts).
     */
    /**
     * Lightly reads any user-authored personality/mannerism files stored in `.agents/`
     * (e.g. persona.md, personality.md, mannerisms.md, soul.md, identity.md, voice.md, character.md)
     * so the model stays in character without bloating prefill on small local models.
     */
    fun loadPersonaMannerismsSummary(maxChars: Int = 650): String {
        val agentsDir = File(agy.workspaceDir, ".agents")
        if (!agentsDir.isDirectory) return ""
        val candidates = listOf(
            "persona.md", "persona.txt",
            "personality.md", "personality.txt",
            "mannerisms.md", "mannerisms.txt",
            "soul.md", "soul.txt",
            "identity.md", "identity.txt",
            "voice.md", "voice.txt",
            "character.md", "character.txt"
        )
        val sb = StringBuilder()
        for (name in candidates) {
            val f = File(agentsDir, name)
            if (!f.isFile || !f.canRead()) continue
            val text = try { f.readText().trim() } catch (_: Exception) { "" }
            if (text.isBlank()) continue
            val remaining = maxChars - sb.length
            if (remaining <= 40) break
            if (sb.isNotEmpty()) sb.append("\n")
            sb.append(text.take(remaining))
        }
        return sb.toString().trim()
    }

    /**
     * Pure-prose conversational system prompt: puts the user's primary system prompt
     * and light `.agents/` personality/mannerisms in control with zero tool lists,
     * zero framework chatter, and zero XML/JSON tool syntax.
     */
    fun buildPureChatSystemPrompt(): String {
        val basePrompt = getSystemPrompt().trim()
        val persona = loadPersonaMannerismsSummary(maxChars = 650)
        val rules = loadRulesSummary().take(400).trim()
        return buildString {
            append(basePrompt)
            if (persona.isNotBlank()) append("\n\n[Personality & Mannerisms]\n").append(persona)
            if (rules.isNotBlank()) append("\n\n[Rules]\n").append(rules)
        }
    }

    /**
     * Targeted on-demand tool system prompt: keeps the user's primary system prompt
     * and light `.agents/` persona first, listing ONLY the lazily-selected tools relevant
     * to the current task (~120 tokens instead of dumping 1,000+ tokens for every tool).
     */
    fun buildTargetedToolSystemPrompt(selectedTools: JSONArray, includeCompatTools: Boolean = false): String {
        val basePrompt = getSystemPrompt().trim()
        val persona = loadPersonaMannerismsSummary(maxChars = 500)
        val rules = loadRulesSummary().take(500).trim()
        val toolSummary = buildString {
            for (i in 0 until selectedTools.length()) {
                val fn = selectedTools.optJSONObject(i)?.optJSONObject("function") ?: continue
                val name = fn.optString("name").trim()
                val desc = fn.optString("description").trim().lineSequence().firstOrNull()?.take(110) ?: ""
                if (name.isNotBlank()) {
                    append("- ").append(name)
                    if (desc.isNotBlank()) append(": ").append(desc)
                    append("\n")
                }
            }
        }.trim()
        return buildString {
            append(basePrompt)
            if (persona.isNotBlank()) append("\n\n[Personality & Mannerisms]\n").append(persona)
            if (rules.isNotBlank()) append("\n\n[Rules]\n").append(rules)
            if (toolSummary.isNotBlank()) {
                append("\n\n[Available Tools For This Task]\n")
                append(toolSummary)
                append("\nUse tools only when needed for the user's task, then reply cleanly in plain text.")
            }
            if (includeCompatTools) {
                append("\n\nTool-call format: <write_file path=\"...\">raw code</write_file>, <edit_file path=\"...\"><target>exact</target><replacement>new</replacement></edit_file>, or <tool_call>{\"name\":\"TOOL\",\"arguments\":{...}}</tool_call>. Emit one tool action at a time.")
            }
        }
    }

    fun buildCompactSystemPrompt(includeCompatTools: Boolean = false): String {
        val basePrompt = getSystemPrompt()
        val rules = loadRulesSummary().take(900)
        val skillNames = loadSkillNames().joinToString(", ").ifBlank { "none" }
        val extBrief = extTools.listInstalledToolsBrief()
        return buildString {
            append(basePrompt)
            if (rules.isNotBlank()) append("\n\n[Active Rules]\n").append(rules)
            append("\n\n[Workspace & Extensible Tool Framework]\n")
            append("- Home & Workspace: /workspace/ (").append(agy.workspaceDir.absolutePath).append(") is your home; use list_dir/search_files to inspect and read_file/write_file/edit_file to modify. Durable memory in .agents/memory.md (remember_memory/recall_memory/append_diary/update_intentions); skills in .agents/skills (read_skill/write_skill); rules in .agents/rules; environment in .agents/env.\n")
            append("- Shell & Code: run_command inside proot ARM64 Arch (bash, pip, pkg, curl, ffmpeg, jq, sqlite3, agy) and run_python (Python 3.14). Browser/DOM, multimodal generation, senses, and Shizuku adb_shell tools are available exactly as defined in the tool list.\n")
            append("- Registered tools: ").append(extBrief).append("\n")
            append("- Installed skills: ").append(skillNames).append("\n")
            append("Respond to the user's latest message only, carrying memory forward seamlessly. Use tools only when the task needs them, verify with real tool output, and summarize outcomes cleanly without raw logs or shell chatter.")
            if (includeCompatTools) {
                append("\n\nCompat tool-call format: write files with <write_file path=\"...\">raw code</write_file> (no fences/escaping), replace blocks with <edit_file path=\"...\"><target>exact</target><replacement>new</replacement></edit_file>, and call other tools as <tool_call>{\"name\":\"TOOL\",\"arguments\":{...}}</tool_call>. Emit one tool action at a time; answer in plain text when done or for normal conversation.")
            }
        }
    }

    /**
     * Lean resident system prompt for LOCAL backends on quick turns. Same
     * .agents sources as the full prompt (persona file, rules, skills,
     * registered tools) compressed to ~350 tokens: on-device prefill is
     * compute-bound (a 4B model prefills only ~5-30 tok/s on a phone CPU),
     * so a 2,500-token system prompt costs minutes before the first token
     * and drowns the actual instruction for small models. Everything in
     * .agents remains fully accessible via tools (read_file, recall_memory,
     * read_skill); this is a prompt-budget choice, not a capability cut.
     */
    fun buildLocalSystemPrompt(includeCompatTools: Boolean = false): String {
        val basePrompt = getSystemPrompt()
        val rules = loadRulesSummary().take(500)
        val skillNames = loadSkillNames().joinToString(", ").ifBlank { "none" }
        val extBrief = extTools.listInstalledToolsBrief()
        return buildString {
            append(basePrompt)
            if (rules.isNotBlank()) append("\n\n[Rules]\n").append(rules)
            append("\n\nYou live in /workspace/ (").append(agy.workspaceDir.absolutePath).append(") on this Android device. .agents/ holds your identity and memory: system_prompt.txt (your persona, above), rules/, skills/, memory.md, diary.md, intentions.md, env. Read them with read_file/recall_memory/read_skill whenever they matter.\n")
            append("Tools: list_dir/read_file/write_file/edit_file/search_files for files; run_command/run_python in proot ARM64 Arch Linux (bash, pip, pkg, curl, ffmpeg, jq, sqlite3); web_search/fetch_url; device_info; remember_memory/recall_memory/append_diary/update_intentions for memory; read_skill/write_skill; install_tool/run_tool/read_man for extensible tools; browser/DOM, senses, and adb_shell tools as defined. Verify work with real tool output and summarize cleanly without raw logs.\n")
            append("Registered tools: ").append(extBrief).append("\n")
            append("Installed skills: ").append(skillNames).append("\n")
            append("Answer the user's latest message directly and in character. Use tools only when the task needs them.")
            if (includeCompatTools) {
                append("\n\nCompat tool-call format: write files with <write_file path=\"...\">raw code</write_file>, replace blocks with <edit_file path=\"...\"><target>exact</target><replacement>new</replacement></edit_file>, other tools as <tool_call>{\"name\":\"TOOL\",\"arguments\":{...}}</tool_call>. Emit one action at a time.")
            }
        }
    }

    fun performWebSearch(query: String): Pair<Boolean, String> {
        val q = query.trim()
        if (q.isBlank()) return false to "Empty search query"
        val encoded = URLEncoder.encode(q, "UTF-8")
        val results = mutableListOf<Triple<String, String, String>>()

        try {
            val conn = (URL("https://html.duckduckgo.com/html/?q=$encoded").openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 10_000
                readTimeout = 12_000
                instanceFollowRedirects = true
                setRequestProperty("User-Agent", "Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Mobile Safari/537.36")
                setRequestProperty("Accept-Language", "en-US,en;q=0.9")
            }
            if (conn.responseCode in 200..299) {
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
                    if (title.isNotBlank() && href.startsWith("http")) results.add(Triple(title, href, snippet))
                }
            }
            conn.disconnect()
        } catch (_: Exception) {}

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

        if (results.isEmpty()) return false to "No web search results found for \"$q\"."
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

    fun performFetchUrl(rawUrl: String): Pair<Boolean, String> {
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
            val clean = if (ctype.contains("html") || rawText.trimStart().startsWith("<")) htmlToCleanText(rawText) else rawText.trim()
            if (clean.isBlank()) false to "Fetched $urlStr but page contained no readable text."
            else true to "URL: $urlStr\n${clean.take(5000)}"
        } catch (e: Exception) {
            false to "Failed to fetch $urlStr: ${e.message}"
        }
    }

    fun validateScriptSyntax(f: File, isCancelled: () -> Boolean): Pair<Boolean, String> {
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
                    val pyExec = if (terminal.isProotAvailable()) "/usr/local/bin/python3" else pyBin.absolutePath
                    val pyPathArg = if (terminal.isProotAvailable() && f.parentFile?.absolutePath == agy.tmpDir.absolutePath) {
                        "/tmp/${f.name}"
                    } else {
                        f.absolutePath
                    }
                    val (ok, out) = runSubprocess(
                        listOf(pyExec, "-B", "-c", checkCode, pyPathArg),
                        timeoutSec = 8L,
                        isCancelled = isCancelled
                    )
                    if (ok) true to "" else false to ConversationalHarness.commandOutputBody(out).trim()
                }
                low.endsWith(".sh") || low.endsWith(".bash") -> {
                    val shExec = if (terminal.isProotAvailable()) "/bin/sh" else "/system/bin/sh"
                    val (ok, out) = runSubprocess(listOf(shExec, "-n", f.absolutePath), timeoutSec = 8L, isCancelled = isCancelled)
                    if (ok) true to "" else false to out.trim()
                }
                else -> true to ""
            }
        } catch (_: Exception) {
            true to ""
        }
    }

    fun checkAndRepairScript(f: File, isCancelled: () -> Boolean): Triple<Boolean, String, String> {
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
                val note = if (synErr.contains("indent", ignoreCase = true)) "auto-fixed indentation" else "auto-fixed syntax"
                return Triple(true, "", note)
            }
        }
        f.writeText(original, Charsets.UTF_8)
        return Triple(false, synErr, "")
    }

    fun isCliOnDevicePath(bin: String): Boolean {
        if (bin.isBlank()) return false
        val candidates = listOf(
            File(agy.binDir, bin),
            File(agy.pythonRuntime.scriptsBinDir, bin),
            File(agy.pythonRuntime.sitePackages, "bin/$bin"),
            File(agy.workspaceDir, ".agents/bin/$bin"),
            File(terminal.rootfsDir, "usr/local/bin/$bin"),
            File(terminal.rootfsDir, "usr/bin/$bin"),
            File("/system/bin/$bin"),
            File("/system/xbin/$bin")
        )
        return candidates.any { it.exists() && it.isFile }
    }

    // ---- Shared learned-memory / module-introspection helpers ----
    // (Moved from LocalGgufAgent so every backend uses one toolkit.)

    @Synchronized
    fun loadLearnedMemory(): JSONObject {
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
    fun recordLearnedMemory(moduleApis: List<String>, unavailableMods: List<String>) {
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

    fun logToolOutputToConsole(tag: String, raw: String) {
        val lines = raw.replace("\r\n", "\n").split("\n").map { it.trimEnd() }.filter { it.isNotBlank() }
        for (line in lines.take(14)) {
            NodeLog.add("[$tag] ${line.take(260)}")
        }
        if (lines.size > 14) {
            NodeLog.add("[$tag] … (${lines.size - 14} more lines)")
        }
    }

    fun findMissingPythonModules(modules: List<String>, isCancelled: () -> Boolean): List<String> {
        val mods = modules.filter { Regex("^[A-Za-z_][A-Za-z0-9_]*$").matches(it) }.distinct()
        if (mods.isEmpty()) return emptyList()
        val useProot = terminal.isProotAvailable()
        val pyBin = agy.pythonRuntime.pythonBin
        if (!useProot && !pyBin.exists()) return emptyList()
        val pyExec = if (useProot) "/usr/local/bin/python3" else pyBin.absolutePath
        val code = "import importlib.util, sys\n" +
            "print(' '.join(m for m in sys.argv[1:] if m not in sys.stdlib_module_names and importlib.util.find_spec(m) is None))\n"
        return try {
            val (ok, out) = runSubprocess(listOf(pyExec, "-B", "-c", code) + mods, 15L, isCancelled)
            if (!ok) return emptyList()
            ConversationalHarness.commandOutputBody(out).trim().split(Regex("\\s+")).filter { it in mods }
        } catch (_: Exception) {
            emptyList()
        }
    }

    /** Discovers already-installed third-party packages in site-packages mentioned by whole word in [text]. */

    fun discoverMentionedSiteModules(text: String): List<String> {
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

    fun inspectPythonModules(modules: List<String>, isCancelled: () -> Boolean): List<String> {
        val mods = modules.filter { Regex("^[A-Za-z_][A-Za-z0-9_]*$").matches(it) }.distinct().take(4)
        if (mods.isEmpty()) return emptyList()
        val useProot = terminal.isProotAvailable()
        val pyBin = agy.pythonRuntime.pythonBin
        if (!useProot && !pyBin.exists()) return emptyList()
        val pyExec = if (useProot) "/usr/local/bin/python3" else pyBin.absolutePath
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
            val (ok, out) = runSubprocess(listOf(pyExec, "-B", "-c", code) + mods, 8L, isCancelled)
            if (!ok) return emptyList()
            ConversationalHarness.commandOutputBody(out).lines().map { it.trim() }.filter { it.isNotBlank() }
        } catch (_: Exception) {
            emptyList()
        }
    }


    /**
     * Unified local-engine streaming used by EVERY backend: atmosphere-engine
     * via binary UDS when its socket is live, otherwise OpenAI-compatible HTTP
     * SSE (llama.cpp / atmosphere-engine TCP). This replaces LocalGgufAgent's
     * private duplicate streaming parser — there is one streaming toolkit.
     */
    fun callEngineStream(
        reqBody: JSONObject,
        udsPath: String?,
        endpointUrl: String,
        bearerToken: String = "",
        isCancelled: () -> Boolean,
        onHeartbeat: (() -> Unit)?,
        abortOnToolCall: Boolean = false,
        holdAllProseDeltas: Boolean = false,
        stopOnCompleteToolCall: Boolean = false,
        bufferAllProse: Boolean = false,
        onEngineStatus: ((String) -> Unit)? = null,
        onTokenDelta: (String) -> Unit
    ): StreamedTurnResult {
        if (!udsPath.isNullOrBlank() && File(udsPath).exists()) {
            try {
                return callAgyEngineUdsBinaryStream(
                    udsPath = udsPath,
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
            } catch (e: Exception) {
                NodeLog.add("[atmosphere-engine] UDS binary IPC fallback to HTTP: ${e.message}")
            }
        }
        return callChatCompletionsStream(
            reqBody = reqBody,
            endpointUrl = endpointUrl,
            bearerToken = bearerToken,
            isCancelled = isCancelled,
            onHeartbeat = onHeartbeat,
            abortOnToolCall = abortOnToolCall,
            holdAllProseDeltas = holdAllProseDeltas,
            stopOnCompleteToolCall = stopOnCompleteToolCall,
            bufferAllProse = bufferAllProse,
            onEngineStatus = onEngineStatus,
            onTokenDelta = onTokenDelta
        )
    }

    fun executeTool(name: String, args: JSONObject, isCancelled: () -> Boolean = { false }): Pair<Boolean, String> {
        return try {
            when (name) {
                "read_file", "view_file" -> {
                    val (f, err) = resolveSafeWorkspaceFile(args.optString("path"), forWrite = false)
                    if (f == null) return false to (err ?: "Access denied")
                    if (!f.exists() || !f.isFile) return false to "File not found: ${f.path}"
                    val content = f.readText(Charsets.UTF_8)
                    val trimmed = if (content.length > 24_000) content.take(24_000) + "\n… [truncated]" else content
                    true to trimmed
                }
                "write_file" -> {
                    val rawPath = args.optString("path").trim()
                    val (f, err) = resolveSafeWorkspaceFile(rawPath, forWrite = true)
                    if (f == null) return false to (err ?: "Access denied")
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
                    if (f.name.endsWith(".sh", ignoreCase = true) || f.name.endsWith(".bash", ignoreCase = true) || newText.startsWith("#!")) {
                        try { f.setExecutable(true, false) } catch (_: Exception) {}
                    }
                    val added = if (oldLines == 0) newLines else (newLines - oldLines).coerceAtLeast(1)
                    val removed = if (oldLines > newLines) oldLines - newLines else 0
                    val (synOk, synErr, repairNote) = checkAndRepairScript(f, isCancelled)
                    if (!synOk) {
                        try { if (prevContent != null) f.writeText(prevContent, Charsets.UTF_8) else f.delete() } catch (_: Exception) {}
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
                    true to "${if (existedBefore) "Updated" else "Created"} ${f.path} (+$added/-$removed lines)$synNote"
                }
                "edit_file" -> {
                    val (f, err) = resolveSafeWorkspaceFile(args.optString("path"), forWrite = true)
                    if (f == null) return false to (err ?: "Access denied")
                    if (!f.exists() || !f.isFile) return false to "File not found: ${f.path}"
                    val target = args.optString("target")
                    val repl = args.optString("replacement")
                    if (target.isEmpty()) return false to "Missing target string for edit_file"
                    val cur = f.readText(Charsets.UTF_8)
                    if (!cur.contains(target)) return false to "Target text not found in ${f.name}. Read the file first or use write_file."
                    val updated = cur.replaceFirst(target, repl)
                    f.writeText(updated, Charsets.UTF_8)
                    val (synOk, synErr, repairNote) = checkAndRepairScript(f, isCancelled)
                    if (!synOk) {
                        try { f.writeText(cur, Charsets.UTF_8) } catch (_: Exception) {}
                        return false to "Edit produced syntax error in ${f.name} (reverted):\n$synErr"
                    }
                    val synNote = if (repairNote.isNotBlank()) " · syntax OK ($repairNote)" else ""
                    true to "Edited ${f.path}$synNote"
                }
                "list_dir" -> {
                    val (dir, err) = resolveSafeWorkspaceFile(args.optString("path"), forWrite = false)
                    if (dir == null) return false to (err ?: "Access denied")
                    if (!dir.exists() || !dir.isDirectory) return false to "Directory not found: ${dir.path}"
                    val recursive = args.optBoolean("recursive", false)
                    val maxDepth = args.optInt("max_depth", 3).coerceIn(1, 6)
                    val body = WorkspaceFileSearch.listWorkspaceDirectory(
                        dir = dir,
                        recursive = recursive,
                        maxDepth = maxDepth,
                        maxEntries = 200,
                        timeoutMs = 2_500L,
                        isCancelled = isCancelled
                    )
                    true to "Directory: ${dir.path}\n$body"
                }
                "search_files" -> {
                    val q = args.optString("query", args.optString("pattern", "")).trim()
                    if (q.isBlank()) return false to "Empty query"
                    val rawSubPath = args.optString("path", "").trim()
                    val targetDir = if (rawSubPath.isNotEmpty()) {
                        val (resolved, err) = resolveSafeWorkspaceFile(rawSubPath, forWrite = false)
                        if (resolved == null) return false to (err ?: "Access denied")
                        resolved
                    } else {
                        agy.workspaceDir
                    }
                    WorkspaceFileSearch.searchWorkspace(
                        workspaceRoot = agy.workspaceDir,
                        rawQuery = q,
                        targetDir = targetDir,
                        maxHits = 40,
                        maxFilesScanned = 1_500,
                        timeoutMs = 3_500L,
                        isCancelled = isCancelled
                    )
                }
                "run_python" -> {
                    val code = args.optString("code").trim()
                    if (code.isBlank()) return false to "Empty Python code"
                    val nonCommentLines = code.lines().map { it.trim() }.filter { it.isNotEmpty() && !it.startsWith("#") }
                    if (nonCommentLines.isEmpty()) return false to "Python snippet only contained comments and did not execute anything. Provide runnable Python statements."
                    if (nonCommentLines.size == 1 && Regex("^(['\"]).*\\1$|^pass$").matches(nonCommentLines[0])) {
                        return false to "Python snippet '${nonCommentLines[0]}' is a no-op literal. Provide real Python code (e.g. print(...))."
                    }
                    val useProot = terminal.isProotAvailable()
                    val pyBin = agy.pythonRuntime.pythonBin
                    if (!useProot && !pyBin.exists()) return false to "Bundled Python binary not found at ${pyBin.path}"
                    val scriptFile = File(agy.tmpDir, "agy_py_${UUID.randomUUID().toString().take(8)}.py")
                    scriptFile.writeText(code, Charsets.UTF_8)
                    try {
                        val pyExec = if (useProot) "/usr/local/bin/python3" else pyBin.absolutePath
                        val pyScriptArg = if (useProot) "/tmp/${scriptFile.name}" else scriptFile.absolutePath
                        val (ok, rawOut) = runSubprocess(listOf(pyExec, "-B", pyScriptArg), timeoutSec = 60L, isCancelled = isCancelled)
                        val lowerOut = rawOut.lowercase()
                        val hadSubcmdError = ok && (
                            lowerOut.contains("traceback (most recent call last)") ||
                                lowerOut.contains("modulenotfounderror") ||
                                lowerOut.contains("importerror:")
                            )
                        if (hadSubcmdError) {
                            false to "Python subprocess reported an error:\n$rawOut"
                        } else if (ok && rawOut.endsWith("(no output)")) {
                            val writesFile = Regex("\\b(open|write_text|write_bytes|mkdir|makedirs|dump|save)\\b").containsMatchIn(code)
                            if (writesFile) ok to rawOut
                            else true to "Exit code 0 — script produced no printed output (use print(...) to display values)."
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
                        Regex("\\b(?:pacman|pkg)\\b", RegexOption.IGNORE_CASE).containsMatchIn(cmdStr) -> 240L
                        Regex("\\b(?:pip3?\\s+install|curl|wget|python3?|ffmpeg)\\b", RegexOption.IGNORE_CASE).containsMatchIn(cmdStr) -> 180L
                        else -> 45L
                    }
                    terminal.execShellCommand(cmdStr, timeoutSec = timeoutSec, isCancelled = isCancelled)
                }
                "adb_shell" -> {
                    val norm = Companion.normalizeToolArgs("adb_shell", args)
                    val cmdStr = norm.optString("command").trim()
                    if (cmdStr.isBlank()) return false to "Empty command for adb_shell"
                    val res = shizukuShell.execRaw(norm)
                    val ok = res.optBoolean("ok", false)
                    val outText = res.optString("output", "").trimEnd()
                    if (res.has("error") && outText.isEmpty()) {
                        false to res.optString("error", "Shizuku ADB execution failed")
                    } else {
                        val uidTag = "uid=${res.optInt("uid", -1)}(${res.optString("user", "shell")})"
                        val code = res.optInt("exitCode", -1)
                        val body = if (outText.isEmpty()) "(exit code $code, no output)" else outText
                        ok to "[$uidTag exit=$code]\n$body"
                    }
                }
                "shizuku_status" -> {
                    true to shizukuShell.getStatusJson().toString(2)
                }
                "read_man" -> {
                    extTools.readOrGenerateManPage(args.optString("name").trim()) { cmdArgs, timeoutSec ->
                        runSubprocess(cmdArgs, timeoutSec, isCancelled)
                    }
                }
                "install_tool" -> {
                    extTools.installTool(args) { cmdArgs, timeoutSec ->
                        runSubprocess(cmdArgs, timeoutSec, isCancelled)
                    }
                }
                "run_tool" -> {
                    extTools.runRegisteredTool(args.optString("name").trim(), args.optString("args").trim()) { cmdArgs, timeoutSec ->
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
                        val shz = shizukuShell.getStatusJson()
                        append("Shizuku Raw ADB: ").append(
                            when {
                                shz.optBoolean("ready") -> "READY (${shz.optString("privilege")} · UID ${shz.optInt("serverUid")})"
                                shz.optBoolean("binderAlive") -> "RUNNING (permission pending · UID ${shz.optInt("serverUid")})"
                                shz.optBoolean("installed") -> "INSTALLED (service not started)"
                                else -> "NOT INSTALLED"
                            }
                        ).append("\n")
                        append("Registered tools: ").append(extTools.listInstalledToolsBrief()).append("\n")
                        append("Installed skills: ").append(skillsList)
                    }
                    true to summary
                }
                "web_search" -> performWebSearch(args.optString("query"))
                "fetch_url" -> performFetchUrl(args.optString("url"))
                "get_time" -> syncAndGetTime(
                    sync = args.optBoolean("sync", true),
                    forceNetwork = args.optBoolean("force_sync", false)
                )
                "spawn_task" -> {
                    val title = args.optString("title").trim()
                    val cmd = args.optString("command").trim()
                    val mode = args.optString("mode", "shell").trim().lowercase()
                    if (cmd.isBlank()) {
                        false to "command is required"
                    } else if (mode == "python" || mode == "py") {
                        val res = backgroundTasks.spawnWorkerTask(title.ifBlank { "Python task" }) {
                            val (_, out) = executeTool("run_python", JSONObject().put("code", cmd))
                            out
                        }
                        true to res.toString(2)
                    } else {
                        val res = backgroundTasks.spawnShellTask(title, cmd)
                        true to res.toString(2)
                    }
                }
                "task_status" -> {
                    val tid = args.optString("task_id").trim()
                    val t = backgroundTasks.getTask(tid)
                    if (t == null) false to "Task not found: $tid" else true to t.toString(2)
                }
                "list_tasks" -> true to backgroundTasks.listTasks().toString(2)
                "cancel_task" -> true to backgroundTasks.cancelTask(args.optString("task_id")).toString(2)
                in BrowserRelayClient.BROWSER_TOOL_NAMES -> browserRelay.executeTool(name, args)
                in MultimodalGenerator.MULTIMODAL_TOOL_NAMES -> multimodal.executeTool(name, args)
                in SensesToolkit.SENSES_TOOL_NAMES -> senses.executeTool(name, args)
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
                    File(proposalsDir, "$id.json").writeText(propObj.toString(2), Charsets.UTF_8)
                    true to "Created learning proposal [$id]: \"$title\" ($kind, status=pending). Review and approve in Settings → Host this world."
                }
                "remember_memory" -> {
                    val cat = args.optString("category", "General").trim()
                    val content = args.optString("content", args.optString("note", args.optString("text", ""))).trim()
                    if (content.isBlank()) false to "Missing required `content` argument."
                    else true to memoryStore.rememberMemory(cat, content)
                }
                "recall_memory" -> {
                    val query = args.optString("query", args.optString("topic", "")).trim()
                    true to memoryStore.recallMemory(query)
                }
                "append_diary" -> {
                    val note = args.optString("note", args.optString("content", args.optString("text", ""))).trim()
                    val phase = args.optString("phase", "NOTE").trim()
                    if (note.isBlank()) false to "Missing required `note` argument."
                    else true to memoryStore.appendDiary(phase, note)
                }
                "go_to_sleep" -> {
                    val norm = Companion.normalizeToolArgs("go_to_sleep", args)
                    val mins = norm.optInt("minutes", 60).coerceIn(1, 12 * 60)
                    val reason = norm.optString("reason", "Resting and recharging").trim().ifBlank { "Resting and recharging" }
                    memoryStore.enterSleep(durationMinutes = mins, reason = reason)
                    true to "Entered restful sleep for ~${mins}m ($reason). Background pulses are paused until natural wake or the user messages."
                }
                "send_message_to_user", "send_followup" -> {
                    val msg = args.optString("message", args.optString("text", args.optString("content", ""))).trim()
                    if (msg.isBlank()) {
                        false to "Missing required `message` argument."
                    } else {
                        val handler = proactiveMessageHandler
                        if (handler == null) false to "Proactive messaging channel is not active right now."
                        else handler.invoke(msg)
                    }
                }
                "update_intentions" -> {
                    val text = args.optString("intentions", args.optString("content", args.optString("goals", "")))
                    true to memoryStore.saveIntentions(text)
                }
                "set_next_wakeup" -> {
                    val norm = Companion.normalizeToolArgs("set_next_wakeup", args)
                    val reason = norm.optString("reason", "").trim()
                    if (norm.has("seconds") && !norm.isNull("seconds")) {
                        val secs = norm.optInt("seconds", 0).coerceIn(0, 12 * 3600)
                        memoryStore.scheduleNextWakeDelayMs(secs * 1000L, reason)
                        val label = if (secs == 0) "immediately" else "in ~${secs}s"
                        true to "Scheduled next continuous cycle $label${if (reason.isNotBlank()) " ($reason)" else ""}."
                    } else {
                        val mins = norm.optInt("minutes", 0).coerceIn(0, 12 * 60)
                        memoryStore.scheduleNextWake(mins, reason)
                        val label = if (mins == 0) "immediately" else "in ~${mins}m"
                        true to "Scheduled next continuous cycle $label${if (reason.isNotBlank()) " ($reason)" else ""}."
                    }
                }
                "update_focus" -> {
                    val focus = args.optString("focus", args.optString("label", "")).trim()
                    if (focus.isNotBlank()) {
                        memoryStore.updateMindState { st ->
                            if (st.phase == "SLEEPING") st else st.copy(currentFocus = focus.take(100))
                        }
                    }
                    true to "Focus updated."
                }
                "check_dependencies" -> {
                    DependencyAndLearningHarness.analyzeDependencies(
                        workspaceDir = agy.workspaceDir,
                        args = args,
                        shizukuStatus = shizukuShell.getStatusJson(),
                        browserRelayConnected = NodeForegroundService.getOrCreateToken(agy.appContext).isNotBlank(),
                        minecraftConnected = MinecraftWorldBridge.isConnected()
                    ) { cmdArgs, timeoutSec ->
                        runSubprocess(cmdArgs, timeoutSec, isCancelled)
                    }
                }
                "ask_user" -> {
                    val q = args.optString("question", args.optString("message", "")).trim()
                    if (q.isBlank()) {
                        false to "Missing required `question` argument."
                    } else {
                        fun listArg(k: String): List<String> {
                            val raw = args.opt(k) ?: return emptyList()
                            return when (raw) {
                                is JSONArray -> (0 until raw.length()).mapNotNull { raw.optString(it).trim().takeIf { s -> s.isNotEmpty() } }
                                is String -> DependencyAndLearningHarness.splitPackageSpecs(raw)
                                else -> emptyList()
                            }
                        }
                        val req = DependencyAndLearningHarness.createOrUpdateRequest(
                            workspaceDir = agy.workspaceDir,
                            goal = args.optString("goal", ""),
                            question = q,
                            kind = args.optString("kind", "clarification"),
                            missingItems = listArg("missing_items"),
                            options = listArg("options"),
                            why = args.optString("why", ""),
                            installAfterApproval = listArg("install_after_approval"),
                            conversationId = memoryStore.loadMindState().lastConversationId
                        )
                        val formatted = DependencyAndLearningHarness.formatQuestionForUser(req)
                        val deliver = proactiveMessageHandler
                        val deliveredNote = if (deliver != null) {
                            val (ok, _) = deliver(formatted)
                            if (ok) "Question delivered to the user and saved" else "Question saved (outreach muted)"
                        } else {
                            "Question saved"
                        }
                        true to "$deliveredNote as `${req.optString("id")}`. Wait for the user's answer (or work on unblocked steps), and once they reply call `learn_from_answer(request_id=\"${req.optString("id")}\", takeaway=\"...\")` to record what you learned and finish the goal."
                    }
                }
                "learn_from_answer" -> {
                    DependencyAndLearningHarness.recordLearnedAnswer(
                        workspaceDir = agy.workspaceDir,
                        memoryStore = memoryStore,
                        requestId = args.optString("request_id", "").trim(),
                        takeaway = args.optString("takeaway", args.optString("lesson", args.optString("content", ""))).trim(),
                        category = args.optString("category", "Learned").trim()
                    )
                }
                "logic_chain" -> {
                    val (ok, summary, _) = ThoughtChainFramework.executeLogicChainTool(agy.workspaceDir, args)
                    ok to summary
                }
                in MinecraftWorldBridge.MC_TOOL_NAMES -> {
                    MinecraftWorldBridge.bindWorkspace(agy.workspaceDir)
                    MinecraftWorldBridge.executeTool(name, args, isCancelled)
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
            try { arr.put(JSONObject(f.readText(Charsets.UTF_8))) } catch (_: Exception) {}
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

    fun canonicalToolName(rawName: String): String? = Companion.canonicalToolName(rawName)

    /** Attaches workspace-relative path and diff line-count metadata onto a completed tool event JSON. */
    fun attachToolEditMeta(toolObj: JSONObject, fnName: String, argsObj: JSONObject, output: String) {
        val fp = agy.extractToolPath(argsObj)
        if (fp.isNotEmpty()) {
            toolObj.put("filePath", fp)
            toolObj.put("relPath", agy.toWorkspaceRelPath(fp))
        }
        val editMeta = agy.extractEditMeta(fnName, argsObj, output)
        if (editMeta != null) {
            toolObj.put("isEdit", true)
            toolObj.put("added", editMeta.optInt("added"))
            toolObj.put("removed", editMeta.optInt("removed"))
            toolObj.put("diff", editMeta.optString("diff"))
        }
    }

    fun normalizeToolArgs(name: String, rawArgs: JSONObject): JSONObject = Companion.normalizeToolArgs(name, rawArgs)

    fun isPlaceholderToolCall(name: String, normArgs: JSONObject): Boolean = Companion.isPlaceholderToolCall(name, normArgs)

    fun parseFallbackToolCalls(text: String, allowBareJson: Boolean = false): List<Pair<String, JSONObject>> =
        Companion.parseFallbackToolCalls(text, allowBareJson)
}
