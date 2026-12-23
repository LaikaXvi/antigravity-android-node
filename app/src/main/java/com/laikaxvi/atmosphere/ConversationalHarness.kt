package com.laikaxvi.atmosphere

import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * Conversational intent-to-action decomposition harness for local on-device GGUF models.
 *
 * Bridges regular everyday conversational prose ("Will that actually run?",
 * "Can you make something that converts Celsius to Fahrenheit?",
 * "Actually make it handle negative numbers too", "Turn that into a bash script instead")
 * into concrete, grounded file/code/command actions without brittle JSON-escaping traps.
 *
 * Pure Kotlin (no Android framework dependencies) so it can be thoroughly unit-tested on JVM.
 */
object ConversationalHarness {

    enum class IntentKind {
        PURE_CHAT,
        TOOL_LIST_QUESTION,
        RUNTIME_CAPABILITY_QUESTION,
        CONCEPTUAL_CREATIVE,
        VERIFY_OR_RUN_ACTIVE,
        CREATE_OR_BUILD_CODE,
        MODIFY_ACTIVE_CODE,
        INSPECT_FILE,
        LIST_OR_SEARCH_WORKSPACE,
        RUN_PYTHON_SNIPPET,
        RUN_SHELL_COMMAND,
        WEB_RESEARCH,
        FETCH_URL,
        DEVICE_INFO,
        SKILL_OR_PROPOSAL,
        GENERAL_AGENTIC
    }

    data class IntentPlan(
        val kind: IntentKind,
        val activeFile: String?,
        val needsTools: Boolean,
        val forceInitialPrefill: Boolean,
        val initialPrefill: String,
        val initialPlanSteps: List<Pair<String, String>>, // title to status
        val taskGuidance: String,
        val preferAutoVerifyWrite: Boolean,
        val includeActiveFileContent: Boolean,
        val includeWorkspaceListing: Boolean,
        val preferredLanguage: String? = null // "python" | "bash" | null
    )

    private val WORKSPACE_FILE_REGEX = Regex(
        "\\b([A-Za-z0-9_.-]+\\.(?:py|sh|bash|zsh|txt|md|json|js|ts|jsx|tsx|kt|java|c|cpp|h|go|rs|rb|lua|sql|html|css|yml|yaml|toml|csv|log))\\b"
    )

    private val PURE_CHAT_REGEX = Regex(
        "^\\s*(?:(?:hi|hey|hello|yo|sup|howdy|good\\s+(?:morning|afternoon|evening|night)|thanks?|thank\\s+you|thx|ty|cool|nice|awesome|great|sounds\\s+good|got\\s+it|ok|okay|alright|bye|goodbye|see\\s+ya|how\\s+are\\s+you|who\\s+are\\s+you|what(?:'s|\\s+is)\\s+your\\s+name)(?:[,!.?\\s]+|$)){1,3}$",
        RegexOption.IGNORE_CASE
    )

    private val CONCEPTUAL_CREATIVE_REGEX = Regex(
        "\\b(poem|story|joke|haiku|essay|novel|lyrics|riddle|fable|limerick|sonnet|explain\\s+(?:how|what|why)|what\\s+does\\b[^?]*\\bmean|what\\s+is\\s+(?:a|an|the)\\s+(?:difference|meaning|definition)|define\\s+[a-z]+|translate\\s+into)\\b",
        RegexOption.IGNORE_CASE
    )

    private val EVERYDAY_BUILD_PHRASE_REGEX = Regex(
        "\\b(?:make|build|create|write|code(?:\\s+up)?|put\\s+together|whip\\s+up|hack\\s+together|generate|draft|craft|implement|develop|set\\s+up)\\s+(?:me\\s+)?(?:a\\s+|an\\s+|the\\s+|some\\s+|quick\\s+|simple\\s+|small\\s+|little\\s+|basic\\s+|working\\s+|new\\s+){0,3}(?:something\\s+(?:that|to|for)|way\\s+to|thing\\s+(?:that|to)|[a-z0-9_-]+\\s+(?:that|which|to)\\s+(?:will\\s+|can\\s+)?(?:converts?|calculates?|computes?|counts?|sorts?|filters?|parses?|scrapes?|fetch(?:es)?|tracks?|logs?|saves?|reads?|writes?|checks?|verif(?:y|ies)|tests?|backs?\\s+up|backups?|organizes?|renames?|cleans?|search(?:es)?|finds?|generates?|rolls?|plays?|simulates?|formats?|validates?|summarizes?|monitors?|watch(?:es)?|downloads?|reminds?|schedules?|greets?|asks?|prints?|displays?|shows?|runs?|solves?|encrypts?|decrypts?|hash(?:es)?|compress(?:es)?))\\b",
        RegexOption.IGNORE_CASE
    )

    private val EVERYDAY_NEED_CODE_REGEX = Regex(
        "\\b(?:i\\s+need|can\\s+you\\s+(?:make|build|write|create|code|give\\s+me)|could\\s+you\\s+(?:make|build|write|create|code)|let(?:'s|\\s+us)\\s+(?:make|build|write|create|code)|help\\s+me\\s+(?:make|build|write|create|code|automate))\\b[^?!\\n]{0,70}\\b(?:something\\s+(?:that|to)|script|file|program|tool|app|cli|bot|game|calculator|converter|parser|scraper|tracker|timer|generator|checker|counter|quiz|todo|to-do|backup|automation|function|python|bash|shell|\\.py|\\.sh)\\b",
        RegexOption.IGNORE_CASE
    )

    private val TOOL_WORD_REGEX = Regex(
        "\\b(file|files|read_file|write_file|edit_file|code|python|python3|bash|sh|shell|cmd|command|skill|skills|proposal|propose|workspace|folder|dir|directory|search_files|list_dir|compile|debug|broken|bug|error|crash|crashes|script|agent\\.md|tools|delete|rename|git|install|pip|pip3|ls|cat|mkdir|grep|execute|pwd|cwd|uname|whoami|hostname|df|ps|printenv|tree|curl|ping|apk|gguf|web|google|internet|online|website|url|http|https|news|weather|price|look\\s+up|lookup|fetch|browse|research|get_time|sync_clock|sync_time|refactor|scrape|cli|go_to_sleep|set_next_wakeup|remember_memory|recall_memory|append_diary|update_intentions|send_message_to_user|inspect_image|edit_image|transcribe_audio|train_voice|generate_image|generate_audio|generate_video|go\\s+to\\s+sleep|take\\s+a\\s+nap|get\\s+some\\s+(?:sleep|rest)|wake\\s+up)\\b",
        RegexOption.IGNORE_CASE
    )

    fun extractExplicitFilename(text: String): String? {
        return WORKSPACE_FILE_REGEX.findAll(text)
            .map { it.groupValues[1] }
            .firstOrNull { !it.startsWith("http", ignoreCase = true) }
    }

    /** Resolves active file only from current text or conversation history (never disk-mtime guess). */
    fun findConversationActiveFile(cleanUserText: String, priorMessages: JSONArray?): String? {
        extractExplicitFilename(cleanUserText)?.let { return it }
        if (priorMessages != null) {
            val start = (priorMessages.length() - 8).coerceAtLeast(0)
            for (i in (priorMessages.length() - 1) downTo start) {
                val pm = priorMessages.optJSONObject(i) ?: continue
                val tools = pm.optJSONArray("tools")
                if (tools != null) {
                    for (ti in (tools.length() - 1) downTo 0) {
                        val t = tools.optJSONObject(ti) ?: continue
                        val tn = t.optString("name")
                        val args = t.optJSONObject("args")
                        if (tn in setOf("write_file", "edit_file", "read_file", "view_file")) {
                            val p = args?.optString("path")?.trim().orEmpty()
                            if (p.isNotBlank()) return p
                        } else if (tn == "run_command") {
                            val cmd = args?.optString("command").orEmpty()
                            extractExplicitFilename(cmd)?.let { return it }
                        }
                    }
                }
                val content = pm.optString("content")
                val m = WORKSPACE_FILE_REGEX.findAll(content).lastOrNull()
                if (m != null) return m.groupValues[1]
            }
        }
        return null
    }

    fun findActiveWorkspaceFile(
        cleanUserText: String,
        priorMessages: JSONArray?,
        workspaceDir: File?
    ): String? {
        // 1. Explicitly named file or recent conversation file
        findConversationActiveFile(cleanUserText, priorMessages)?.let { return it }

        // 3. Fallback: most recently modified user code/script file on disk in workspaceDir
        if (workspaceDir != null && workspaceDir.exists() && workspaceDir.isDirectory) {
            val recentOnDisk = workspaceDir.walkTopDown()
                .maxDepth(2)
                .onEnter { dir ->
                    dir == workspaceDir || (!dir.name.startsWith(".") && dir.name !in setOf("__pycache__", "models", "uploads"))
                }
                .filter { f ->
                    f.isFile && !f.name.startsWith(".") && WORKSPACE_FILE_REGEX.matches(f.name)
                }
                .maxByOrNull { it.lastModified() }
            if (recentOnDisk != null) {
                val rel = try { recentOnDisk.relativeTo(workspaceDir).path.replace('\\', '/') } catch (_: Exception) { recentOnDisk.name }
                if (rel.isNotBlank()) return rel
            }
        }
        return null
    }

    fun hasConversationalBackReference(cleanUserText: String): Boolean {
        return Regex(
            "\\b(?:to\\s+it|in\\s+it|into\\s+it|from\\s+it|on\\s+it|with\\s+it|for\\s+it|about\\s+it|run\\s+it|test\\s+it|try\\s+it|fix\\s+it|edit\\s+it|update\\s+it|change\\s+it|modify\\s+it|clean\\s+it|rewrite\\s+it|convert\\s+it|turn\\s+it|make\\s+it|have\\s+it|let\\s+it|show\\s+(?:me\\s+)?it|see\\s+it|read\\s+it|open\\s+it|check\\s+it|verify\\s+it|does\\s+it|will\\s+it|did\\s+it|can\\s+it|is\\s+it|it(?:'s|\\s+is)\\s+(?:broken|failing|crashing|not\\s+working|empty|wrong)|(?:will|does|did|can|should|is|run|test|try|fix|edit|update|change|modify|rewrite|convert|turn|check|verify|show|read|open|delete|remove|make|have|let|in|into|to|from|on|with)\\s+that|that(?:'s|\\s+(?:file|script|code|program|function|tool|app|is|was|looks|doesn't|didn't|won't|runs?|works?|crashes?|fails?))|the\\s+(?:file|script|code|program|function|tool|app)|what\\s+you\\s+(?:wrote|made|created|just\\s+wrote|just\\s+made)|the\\s+one\\s+you\\s+(?:wrote|made|created))\\b",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(cleanUserText)
    }

    fun isRunnableScript(path: String?): Boolean {
        if (path.isNullOrBlank()) return false
        val low = path.lowercase()
        return low.endsWith(".py") || low.endsWith(".sh") || low.endsWith(".bash")
    }

    fun runCommandForFile(path: String): String {
        val safePath = if (path.contains(' ')) "\"$path\"" else path
        return when {
            path.endsWith(".py", ignoreCase = true) -> "python3 $safePath"
            path.endsWith(".sh", ignoreCase = true) || path.endsWith(".bash", ignoreCase = true) -> "bash $safePath"
            else -> "cat $safePath"
        }
    }

    /**
     * Detects conversational remarks or rhetorical complaints about the agent's own latency/state
     * (e.g. "you're hung searching for a file in the root of your workspace?") that happen to
     * mention words like "file", "command", or "workspace" without requesting a tool action.
     */
    fun isConversationalMetaRemark(cleanUserText: String): Boolean {
        val t = cleanUserText.trim()
        if (t.isEmpty() || t.length > 360 || t.contains("```")) return false
        if (extractExplicitFilename(t) != null || extractPrefetchUrl(t) != null) return false
        val aboutAgentStallOrPacing = Regex(
            "\\b(?:you(?:'re|\\s+are|\\s+were|\\s+got)|still)\\s+(?:hung|stuck|stalled|looping|spinning|frozen|grinding|taking\\s+(?:so\\s+long|\\d+\\s+minutes?))\\b|" +
                "\\bwhy\\s+(?:are|were|did)\\s+you\\s+(?:hung|stuck|stalled|take|taking|lose|losing|spend|spending)\\b|" +
                "\\b(?:lose|lost|wasting|spent|took)\\s+\\d+\\s+(?:minutes?|mins?|seconds?|secs?)\\s+on\\s+a\\b",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(t)
        if (!aboutAgentStallOrPacing) return false
        val hasDirectImperative = Regex(
            "(?:^|[.!;]\\s*)(?:please\\s+|now\\s+|go\\s+ahead\\s+and\\s+)?(?:search|grep|find|list|ls|read|open|cat|write|create|edit|fix|run|execute|delete|install)\\b",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(t)
        return !hasDirectImperative
    }

    fun promptNeedsTools(prompt: String, priorMessages: JSONArray? = null, activeFile: String? = null): Boolean {
        val clean = prompt.substringAfterLast("[User message]\n")
            .replace(Regex("^\\[From [^\\]]+\\]:\\s*"), "")
            .trim()
        if (PURE_CHAT_REGEX.matches(clean) || isConversationalMetaRemark(clean)) return false
        if (TOOL_WORD_REGEX.containsMatchIn(clean)) return true
        if (EVERYDAY_BUILD_PHRASE_REGEX.containsMatchIn(clean) || EVERYDAY_NEED_CODE_REGEX.containsMatchIn(clean)) return true
        if (!activeFile.isNullOrBlank() && hasConversationalBackReference(clean)) return true
        if (priorMessages != null && hasConversationalBackReference(clean)) {
            val start = (priorMessages.length() - 4).coerceAtLeast(0)
            for (i in start until priorMessages.length()) {
                val pm = priorMessages.optJSONObject(i) ?: continue
                if (pm.optJSONArray("tools")?.length() ?: 0 > 0) return true
                val c = pm.optString("content")
                if (c.contains("<tool_call>") || c.contains("<write_file") || TOOL_WORD_REGEX.containsMatchIn(c)) return true
            }
        }
        return false
    }

    fun analyze(
        cleanUserText: String,
        priorMessages: JSONArray? = null,
        workspaceDir: File? = null
    ): IntentPlan {
        val t = cleanUserText.trim()
        val explicitFile = extractExplicitFilename(t)
        val activeFile = findActiveWorkspaceFile(t, priorMessages, workspaceDir)
        val hasBackRef = hasConversationalBackReference(t)
        val priorHadCodeOrTools = priorMessages != null && run {
            val start = (priorMessages.length() - 4).coerceAtLeast(0)
            (start until priorMessages.length()).any { idx ->
                val pm = priorMessages.optJSONObject(idx)
                (pm?.optJSONArray("tools")?.length() ?: 0) > 0 ||
                    WORKSPACE_FILE_REGEX.containsMatchIn(pm?.optString("content").orEmpty())
            }
        }

        // 0. Fast-path pure chat greetings, acknowledgements, & conversational meta-remarks about agent pacing
        if (PURE_CHAT_REGEX.matches(t) || isConversationalMetaRemark(t)) {
            return IntentPlan(
                kind = IntentKind.PURE_CHAT,
                activeFile = activeFile,
                needsTools = false,
                forceInitialPrefill = false,
                initialPrefill = "",
                initialPlanSteps = emptyList(),
                taskGuidance = "",
                preferAutoVerifyWrite = false,
                includeActiveFileContent = false,
                includeWorkspaceListing = false
            )
        }

        // 1. Tool-list & runtime capability meta-questions
        val isToolListQuestion = Regex(
            "\\b(what|which|list|tell me|describe|show)\\b[^?!\\n]{0,40}\\b(?:(?:current|installed|available|my|your)\\s+)?(tools?|skills?|capabilities|functions?)\\b",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(t) &&
            !Regex("\\b(read|write|create|edit|run|execute|test|use\\s+(?:a\\s+|your\\s+)?tool|call\\s+(?:a\\s+|your\\s+)?tool|file|dir|folder|workspace|ls|cat|python)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)
        if (isToolListQuestion) {
            return IntentPlan(
                kind = IntentKind.TOOL_LIST_QUESTION,
                activeFile = activeFile,
                needsTools = false,
                forceInitialPrefill = false,
                initialPrefill = "",
                initialPlanSteps = emptyList(),
                taskGuidance = "",
                preferAutoVerifyWrite = false,
                includeActiveFileContent = false,
                includeWorkspaceListing = false
            )
        }

        val hasUnsupportedRuntimeWord = Regex("\\b(npm|node|nodejs|npx|yarn|pnpm|apt|brew|docker|cargo|rustc)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)
        val isRuntimeCapabilityQuestion = Regex(
            "^\\s*(?:can|could|do|are|is|will|would)\\s+(?:you|we|this\\s+(?:device|app|node))\\b",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(t) &&
            !Regex("\\b(check\\s+if|verify|test\\s+if|run\\s+[a-z0-9_./-]+\\s+[-\\w]|execute\\s+[a-z0-9_./-]+\\s+[-\\w])\\b", RegexOption.IGNORE_CASE).containsMatchIn(t) &&
            (hasUnsupportedRuntimeWord || requestedPythonModules(t).isEmpty()) &&
            (
                Regex("^\\s*(?:can|could|do|are|will|would)\\s+(?:you|we)\\s+(?:use|run|execute|access|work\\s+with)\\s+(?:a\\s+|the\\s+)?(?:python3?|bash|sh|shell|pip|npm|node|nodejs|git|docker|code|scripts?|commands?|tools?|skills?|terminal)(?:\\s+(?:here|locally|on\\s+this\\s+device|now))?\\s*[?!.]*$", RegexOption.IGNORE_CASE).matches(t) ||
                Regex("\\b(npm|node|nodejs|npx|yarn|pnpm|apt|brew|docker|cargo|rustc)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t) ||
                Regex("\\b(have|support|able\\s+to\\s+(?:use|run|install))\\b[^?!\\n]{0,40}\\b(bash|sh|python3?|pip|git|npm|node|packages?|commands?|scripts?)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t) ||
                Regex("\\buse\\s+(?:npm|node|pip|bash|python3?)\\s+to\\s+(?:install|run)\\s+(?:a\\s+)?(?:package|packages|script|scripts|command|commands)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)
            )
        if (isRuntimeCapabilityQuestion) {
            return IntentPlan(
                kind = IntentKind.RUNTIME_CAPABILITY_QUESTION,
                activeFile = activeFile,
                needsTools = false,
                forceInitialPrefill = false,
                initialPrefill = "",
                initialPlanSteps = emptyList(),
                taskGuidance = "",
                preferAutoVerifyWrite = false,
                includeActiveFileContent = false,
                includeWorkspaceListing = false
            )
        }

        // 2. Explicit URL fetch / Web research
        if (Regex("\\b(fetch_url|read_url)\\b|https?://\\S+", RegexOption.IGNORE_CASE).containsMatchIn(t)) {
            return IntentPlan(
                kind = IntentKind.FETCH_URL,
                activeFile = activeFile,
                needsTools = true,
                forceInitialPrefill = true,
                initialPrefill = "<tool_call>{\"name\":\"fetch_url\",\"arguments\":{\"url\":\"",
                initialPlanSteps = emptyList(),
                taskGuidance = "",
                preferAutoVerifyWrite = false,
                includeActiveFileContent = false,
                includeWorkspaceListing = false
            )
        }
        val wantsWebSearch = Regex(
            "\\b(web_search|search_web)\\b|\\b(search\\s+the\\s+web|web\\s+search|search\\s+online|google\\b|look\\s+up\\b|lookup\\b|latest\\s+news|current\\s+price|weather\\s+in|find\\s+out\\s+online|research\\s+online|search\\s+for\\s+(?:how|what|why|when|who|latest))\\b",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(t) &&
            !Regex("\\b(workspace|my\\s+files?|in\\s+files?|dir|directory|folder|across\\s+files?)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)
        if (wantsWebSearch) {
            return IntentPlan(
                kind = IntentKind.WEB_RESEARCH,
                activeFile = activeFile,
                needsTools = true,
                forceInitialPrefill = true,
                initialPrefill = "<tool_call>{\"name\":\"web_search\",\"arguments\":{\"query\":\"",
                initialPlanSteps = emptyList(),
                taskGuidance = "",
                preferAutoVerifyWrite = false,
                includeActiveFileContent = false,
                includeWorkspaceListing = false
            )
        }

        // 3. Skills & Learning Proposals
        if (Regex("\\bwrite_skill\\b|\\b(create|write|make|add|save|build|new)\\b[^?!\\n]{0,35}\\bskill\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)) {
            return IntentPlan(
                kind = IntentKind.SKILL_OR_PROPOSAL,
                activeFile = activeFile,
                needsTools = true,
                forceInitialPrefill = true,
                initialPrefill = "<tool_call>{\"name\":\"write_skill\",\"arguments\":{\"name\":\"",
                initialPlanSteps = emptyList(),
                taskGuidance = "",
                preferAutoVerifyWrite = false,
                includeActiveFileContent = false,
                includeWorkspaceListing = false
            )
        }
        if (Regex("\\bread_skill\\b|\\b(read|load|open|inspect|view|show)\\b[^?!\\n]{0,30}\\bskill\\b", RegexOption.IGNORE_CASE).containsMatchIn(t) &&
            !Regex("\\b(what|which|list|current|installed)\\b[^?!\\n]{0,25}\\bskills\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)
        ) {
            return IntentPlan(
                kind = IntentKind.SKILL_OR_PROPOSAL,
                activeFile = activeFile,
                needsTools = true,
                forceInitialPrefill = true,
                initialPrefill = "<tool_call>{\"name\":\"read_skill\",\"arguments\":{\"name\":\"",
                initialPlanSteps = emptyList(),
                taskGuidance = "",
                preferAutoVerifyWrite = false,
                includeActiveFileContent = false,
                includeWorkspaceListing = false
            )
        }
        if (Regex("\\bpropose_learning\\b|\\bpropose\\b[^?!\\n]{0,30}\\b(rule|skill|learning)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)) {
            return IntentPlan(
                kind = IntentKind.SKILL_OR_PROPOSAL,
                activeFile = activeFile,
                needsTools = true,
                forceInitialPrefill = true,
                initialPrefill = "<tool_call>{\"name\":\"propose_learning\",\"arguments\":{\"title\":\"",
                initialPlanSteps = emptyList(),
                taskGuidance = "",
                preferAutoVerifyWrite = false,
                includeActiveFileContent = false,
                includeWorkspaceListing = false
            )
        }

        // 4. Device Info (battery, RAM, temp, storage)
        if (Regex("\\bdevice_info\\b|\\b(battery|ram|memory|thermal|temperature|storage|disk\\s+space|device\\s+status|telemetry|phone\\s+status)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t) &&
            !Regex("\\b(run|execute|df|free|ps|bash|shell|python|script|file|convert|celsius|fahrenheit)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)
        ) {
            return IntentPlan(
                kind = IntentKind.DEVICE_INFO,
                activeFile = activeFile,
                needsTools = true,
                forceInitialPrefill = true,
                initialPrefill = "<tool_call>{\"name\":\"device_info\",\"arguments\":{",
                initialPlanSteps = emptyList(),
                taskGuidance = "",
                preferAutoVerifyWrite = false,
                includeActiveFileContent = false,
                includeWorkspaceListing = false
            )
        }

        // 5. Conceptual / Creative-only prompts (ONLY when not referencing an active/explicit file or coding request)
        val hasCodingBuildCue = EVERYDAY_BUILD_PHRASE_REGEX.containsMatchIn(t) ||
            EVERYDAY_NEED_CODE_REGEX.containsMatchIn(t) ||
            explicitFile != null
        if (CONCEPTUAL_CREATIVE_REGEX.containsMatchIn(t) && !hasCodingBuildCue && !(hasBackRef && activeFile != null)) {
            return IntentPlan(
                kind = IntentKind.CONCEPTUAL_CREATIVE,
                activeFile = activeFile,
                needsTools = false,
                forceInitialPrefill = false,
                initialPrefill = "",
                initialPlanSteps = emptyList(),
                taskGuidance = "",
                preferAutoVerifyWrite = false,
                includeActiveFileContent = false,
                includeWorkspaceListing = false
            )
        }

        // Language hint for coding/rewriting requests
        val preferredLang = when {
            Regex("\\b(bash|shell\\s+script|sh\\s+(?:file|script)|\\.sh|\\.bash)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t) -> "bash"
            Regex("\\b(python3?|\\.py)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t) -> "python"
            else -> null
        }

        // 6. Everyday VERIFICATION / EXECUTION questions about the active or named script:
        //    "Will that actually run?", "Does it work?", "Try running it", "Test it with 42",
        //    "What does it print?", "Run test.py", "Check if it actually works", "See if it runs"
        val wantsVerifyOrRunActive = !activeFile.isNullOrBlank() && isRunnableScript(activeFile) && (
            Regex(
                "\\b(?:will|does|did|can|should)\\s+(?:that|it|this|the\\s+(?:file|script|code|program)|[\\w.-]+\\.(?:py|sh|bash))\\s+(?:actually\\s+|even\\s+|really\\s+)?(?:run|work|execute|compile|pass|succeed|output|print)\\b",
                RegexOption.IGNORE_CASE
            ).containsMatchIn(t) ||
            Regex(
                "\\b(?:run|execute|test|try|verify|check)\\s+(?:it|that|this|the\\s+(?:file|script|code|program)|if\\s+(?:it|that|this)\\s+(?:runs?|works?)|whether\\s+(?:it|that)\\s+(?:runs?|works?)|[\\w.-]+\\.(?:py|sh|bash))\\b",
                RegexOption.IGNORE_CASE
            ).containsMatchIn(t) ||
            Regex(
                "\\b(?:let(?:'s|\\s+us)\\s+(?:see\\s+(?:it|that)\\s+run|run\\s+(?:it|that)|test\\s+(?:it|that))|try\\s+running\\s+(?:it|that)|what\\s+(?:does|will)\\s+(?:it|that)\\s+(?:output|print|do|return)|what\\s+happens\\s+(?:if|when)\\s+(?:i|we|you)\\s+(?:run|pass|give|feed))\\b",
                RegexOption.IGNORE_CASE
            ).containsMatchIn(t)
        ) && !Regex("\\b(add|change|edit|modify|update|rewrite|create|make\\s+it\\s+(?:ask|print|take|handle|return|also|save|read|do))\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)

        if (wantsVerifyOrRunActive) {
            val baseCmd = runCommandForFile(activeFile)
            val prefill = "<tool_call>{\"name\":\"run_command\",\"arguments\":{\"command\":\"$baseCmd"
            return IntentPlan(
                kind = IntentKind.VERIFY_OR_RUN_ACTIVE,
                activeFile = activeFile,
                needsTools = true,
                forceInitialPrefill = true,
                initialPrefill = prefill,
                initialPlanSteps = listOf(
                    "Run $activeFile to verify" to "in_progress",
                    "Report result or fix errors" to "pending"
                ),
                taskGuidance = "Run $activeFile with run_command to verify whether it executes cleanly. If it fails, inspect the error, fix $activeFile using <write_file path=\"$activeFile\">...</write_file>, and re-run it.",
                preferAutoVerifyWrite = true,
                includeActiveFileContent = true,
                includeWorkspaceListing = false,
                preferredLanguage = preferredLang
            )
        }

        // 7. Everyday INSPECT active/named file ("what's inside it?", "show me what you wrote", "read test.py")
        val wantsInspectFile = (
            Regex("\\b(read_file|view_file)\\b|\\b(read|view|open|cat|show|display|print|see|inspect|what(?:'s|\\s+is)\\s+(?:in|inside))\\b[^?!\\n]{0,40}\\b(file|readme|log|script|code|[\\w-]+\\.[a-z0-9]{1,5})\\b", RegexOption.IGNORE_CASE).containsMatchIn(t) ||
            (!activeFile.isNullOrBlank() && Regex("\\b(what(?:'s|\\s+is)\\s+(?:in|inside)\\s+(?:it|that|this)|show\\s+me\\s+(?:it|that|the\\s+code|what\\s+you\\s+wrote)|let\\s+me\\s+see\\s+(?:it|that|the\\s+code))\\b", RegexOption.IGNORE_CASE).containsMatchIn(t))
        ) && !Regex("\\b(create|write|make|add|edit|modify|update|change|fix|run|execute|list\\s+(?:the\\s+)?files?|workspace|folder|dir|directory)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)

        if (wantsInspectFile) {
            val targetPath = explicitFile ?: activeFile
            val prefill = if (!targetPath.isNullOrBlank()) {
                "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":${JSONObject.quote(targetPath)}}"
            } else {
                "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\""
            }
            return IntentPlan(
                kind = IntentKind.INSPECT_FILE,
                activeFile = targetPath,
                needsTools = true,
                forceInitialPrefill = true,
                initialPrefill = prefill,
                initialPlanSteps = emptyList(),
                taskGuidance = "",
                preferAutoVerifyWrite = false,
                includeActiveFileContent = false,
                includeWorkspaceListing = targetPath.isNullOrBlank()
            )
        }

        // 8. Everyday MODIFY / ITERATE / FIX / REWRITE active or explicit file!
        //    Covers: "Add a small function to it", "Actually make it ask for my name",
        //    "Make it handle negative numbers too", "Can you add error handling so it doesn't crash?",
        //    "That's broken, fix it", "Clean it up", "Turn that into a bash script instead",
        //    "A python function silly" (follow-up correction after failed/incomplete attempt!)
        val wantsLanguageSwitch = !activeFile.isNullOrBlank() && (
            (preferredLang == "bash" && activeFile.endsWith(".py", ignoreCase = true)) ||
            (preferredLang == "python" && (activeFile.endsWith(".sh", ignoreCase = true) || activeFile.endsWith(".bash", ignoreCase = true)))
        ) && Regex("\\b(turn|convert|rewrite|port|switch|translate|instead|in\\s+bash|in\\s+python|as\\s+a\\s+bash|as\\s+a\\s+python)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)

        val wantsNewArtifact = Regex(
            "\\b(?:brand\\s+new|a\\s+new|another|separate|different)\\s+(?:file|script|program|tool|app|python|bash)\\b",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(t)

        val wantsModifyExisting = !wantsNewArtifact && (
            (hasBackRef && Regex(
                "\\b(add|put|insert|append|prepend|implement|define|include|edit|modify|update|replace|change|patch|fix|repair|debug|refactor|clean\\s+up|improve|extend|expand|upgrade|rewrite|wrap|handle|support|catch|validate|remove|delete|make|have|let|also|instead|broken|failing|crashing|not\\s+working)\\b",
                RegexOption.IGNORE_CASE
            ).containsMatchIn(t)) ||
            (explicitFile != null && Regex(
                "\\b(add|put|insert|append|prepend|edit|modify|update|replace|change|patch|fix|repair|debug|refactor|clean\\s+up|improve|extend|rewrite|remove)\\b",
                RegexOption.IGNORE_CASE
            ).containsMatchIn(t)) ||
            (!activeFile.isNullOrBlank() && Regex(
                "\\b(edit|modify|update|patch|fix|repair|debug|refactor|clean\\s+up|add\\s+(?:error\\s+handling|comments|logging|validation|tests?|a\\s+function|a\\s+method|a\\s+loop|a\\s+class|support\\s+for|cli\\s+args?)|also\\s+(?:handle|support|print|save|check|validate|ask|accept|return)|handle\\s+(?:negative|zero|empty|invalid|errors?|exceptions?)|why\\s+didn(?:'t|\\s+not)\\s+(?:it|that)\\s+work)\\b",
                RegexOption.IGNORE_CASE
            ).containsMatchIn(t)) ||
            (!activeFile.isNullOrBlank() && priorHadCodeOrTools && Regex(
                "^\\s*(?:a\\s+)?(?:python|bash|shell)\\s+(?:function|method|class|loop|script)\\b",
                RegexOption.IGNORE_CASE
            ).containsMatchIn(t))
        )

        val wantsExplicitCreate = Regex(
            "\\bwrite_file\\b|\\b(write|create|make|save|generate|build|code(?:\\s+up)?|put\\s+together|whip\\s+up|draft)\\b[^?!\\n]{0,50}\\b(text\\s+file|test\\s+file|python\\s+file|bash\\s+file|bash\\s+script|shell\\s+script|sh\\s+file|new\\s+file|new\\s+script|python|bash|shell|file|note|script|program|app|cli|tool|utility|bot|game|calculator|converter|parser|scraper|tracker|timer|stopwatch|countdown|generator|roller|simulator|solver|checker|sorter|counter|quiz|todo|to-do|budget|backup|analyzer|formatter|validator|document|doc|markdown|json|[\\w-]+\\.[a-z0-9]{1,5})\\b",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(t) || EVERYDAY_BUILD_PHRASE_REGEX.containsMatchIn(t) || EVERYDAY_NEED_CODE_REGEX.containsMatchIn(t)

        val isBuildingNewThing = (EVERYDAY_BUILD_PHRASE_REGEX.containsMatchIn(t) ||
            EVERYDAY_NEED_CODE_REGEX.containsMatchIn(t) ||
            Regex("\\b(?:create|write|make|build|generate|draft)\\s+(?:me\\s+)?(?:a\\s+|an\\s+)(?:new\\s+|quick\\s+|simple\\s+|small\\s+|little\\s+|basic\\s+|test\\s+)?(?:python|bash|shell|sh|text)?\\s*(?:file|script|program|tool|app|cli|calculator|converter|tracker|generator|game|parser|scraper|backup|timer|roller)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)) &&
            !Regex("\\b(?:to\\s+it|in\\s+it|into\\s+it|on\\s+it|the\\s+(?:file|script|code)|that\\s+(?:file|script|code))\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)

        val targetForModify = explicitFile ?: activeFile
        val targetFileExistsOnDisk = targetForModify != null && workspaceDir != null && File(workspaceDir, targetForModify).let { it.exists() && it.isFile }
        val targetFileSize = if (targetFileExistsOnDisk) File(workspaceDir, targetForModify).length() else 0L

        if (wantsLanguageSwitch) {
            val baseStem = activeFile.substringBeforeLast('.')
            val newPath = if (preferredLang == "bash") "$baseStem.sh" else "$baseStem.py"
            val langLabel = if (preferredLang == "bash") "Bash" else "Python"
            return IntentPlan(
                kind = IntentKind.CREATE_OR_BUILD_CODE,
                activeFile = activeFile,
                needsTools = true,
                forceInitialPrefill = true,
                initialPrefill = "<write_file path=\"$newPath\">\n",
                initialPlanSteps = listOf(
                    "Rewrite $activeFile in $langLabel as $newPath" to "in_progress",
                    "Run $newPath to verify" to "pending",
                    "Summarize code and output" to "pending"
                ),
                taskGuidance = "Convert $activeFile into a complete, runnable $langLabel script saved to $newPath using <write_file path=\"$newPath\">...</write_file>. Include clean structure, error handling, and runnable output.",
                preferAutoVerifyWrite = true,
                includeActiveFileContent = true,
                includeWorkspaceListing = false,
                preferredLanguage = preferredLang
            )
        }

        if (wantsModifyExisting && !isBuildingNewThing && !targetForModify.isNullOrBlank() && (targetFileExistsOnDisk || !wantsExplicitCreate || hasBackRef)) {
            val prefill = if (targetFileSize > 3500L) {
                "<edit_file path=\"$targetForModify\">\n<target>\n"
            } else {
                "<write_file path=\"$targetForModify\">\n"
            }
            val runnable = isRunnableScript(targetForModify)
            val steps = if (runnable) {
                listOf(
                    "Update $targetForModify" to "in_progress",
                    "Run $targetForModify to verify" to "pending",
                    "Summarize changes and output" to "pending"
                )
            } else {
                listOf(
                    "Update $targetForModify" to "in_progress",
                    "Summarize changes" to "pending"
                )
            }
            return IntentPlan(
                kind = IntentKind.MODIFY_ACTIVE_CODE,
                activeFile = targetForModify,
                needsTools = true,
                forceInitialPrefill = true,
                initialPrefill = prefill,
                initialPlanSteps = steps,
                taskGuidance = "Update $targetForModify to fulfill the user's request while keeping all code complete, clean, and runnable. Output the complete updated file inside <write_file path=\"$targetForModify\">...</write_file> (raw code, no JSON escaping, no markdown backticks).",
                preferAutoVerifyWrite = runnable,
                includeActiveFileContent = true,
                includeWorkspaceListing = false,
                preferredLanguage = preferredLang
            )
        }

        // 9. Everyday CREATE / BUILD new code or file
        if (wantsExplicitCreate) {
            val langHint = when (preferredLang) {
                "bash" -> "Bash (`.sh`, starting with `#!/usr/bin/env bash` and `set -euo pipefail`)"
                else -> "Python 3 (`.py`) unless another file format was requested"
            }
            val prefill = if (!explicitFile.isNullOrBlank()) {
                "<write_file path=\"$explicitFile\">\n"
            } else {
                "<write_file path=\""
            }
            val fileLabel = explicitFile ?: if (preferredLang == "bash") "Bash script" else "code file"
            val looksNonCodeFile = explicitFile != null && !isRunnableScript(explicitFile) &&
                Regex("\\.(txt|md|json|csv|yaml|yml|toml|html|css|xml|log)$", RegexOption.IGNORE_CASE).containsMatchIn(explicitFile)
            val steps = if (looksNonCodeFile) {
                listOf(
                    "Write $fileLabel" to "in_progress",
                    "Summarize result" to "pending"
                )
            } else {
                listOf(
                    "Write $fileLabel" to "in_progress",
                    "Run and verify code" to "pending",
                    "Summarize code and output" to "pending"
                )
            }
            return IntentPlan(
                kind = IntentKind.CREATE_OR_BUILD_CODE,
                activeFile = explicitFile ?: activeFile,
                needsTools = true,
                forceInitialPrefill = true,
                initialPrefill = prefill,
                initialPlanSteps = steps,
                taskGuidance = "Break the user's request into complete, functional, idiomatic $langHint code inside <write_file path=\"filename.ext\">...</write_file> (raw code, no JSON escaping, no markdown backticks). Include well-named functions, input/edge-case handling, and a runnable main block that prints clear output (never a 1-line stub unless explicitly requested). If the script reads user input, accept CLI args or gracefully fall back when stdin is EOF so automated tests pass.",
                preferAutoVerifyWrite = !looksNonCodeFile,
                includeActiveFileContent = false,
                includeWorkspaceListing = true,
                preferredLanguage = preferredLang
            )
        }

        // 10. Search / List workspace
        if (Regex("\\bsearch_files\\b|\\b(search|grep|find)\\b[^?!\\n]{0,40}\\b(for|in|across|files?|workspace|code|text|pattern)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)) {
            return IntentPlan(
                kind = IntentKind.LIST_OR_SEARCH_WORKSPACE,
                activeFile = activeFile,
                needsTools = true,
                forceInitialPrefill = true,
                initialPrefill = "<tool_call>{\"name\":\"search_files\",\"arguments\":{\"query\":\"",
                initialPlanSteps = emptyList(),
                taskGuidance = "",
                preferAutoVerifyWrite = false,
                includeActiveFileContent = false,
                includeWorkspaceListing = false
            )
        }
        if (Regex("\\blist_dir\\b|^\\s*ls\\b|\\b(list|what(?:'s|\\s+is|\\s+are)\\s+in)\\s+(?:the\\s+)?(?:my\\s+)?(files?|dir|directory|folder|workspace)\\b|\\bwhat\\s+files?\\s+(?:do\\s+i\\s+have|are\\s+(?:there|in\\s+[^?!\\n]{0,30}(?:files?|dir|directory|folder|workspace)))\\b", RegexOption.IGNORE_CASE).containsMatchIn(t) &&
            !Regex("\\b(run|execute|pwd|uname|whoami|python3?|bash|pip|install|delete|remove|rm|mkdir)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)
        ) {
            return IntentPlan(
                kind = IntentKind.LIST_OR_SEARCH_WORKSPACE,
                activeFile = activeFile,
                needsTools = true,
                forceInitialPrefill = true,
                initialPrefill = "<tool_call>{\"name\":\"list_dir\",\"arguments\":{\"path\":\"",
                initialPlanSteps = emptyList(),
                taskGuidance = "",
                preferAutoVerifyWrite = false,
                includeActiveFileContent = false,
                includeWorkspaceListing = false
            )
        }

        // 11. Install-and-run Python package OR inline Python execution
        val reqPyMods = if (!hasUnsupportedRuntimeWord) requestedPythonModules(t) else emptyList()
        val mentionsInstall = Regex("\\b(?:pip3?\\s+install|install\\s+(?:the\\s+)?[a-z][a-z0-9_-]*)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)
        if (!hasUnsupportedRuntimeWord && mentionsInstall && reqPyMods.isNotEmpty() && hasSecondaryTaskAfterInstall(t)) {
            val pkgLabel = reqPyMods.joinToString(", ")
            return IntentPlan(
                kind = IntentKind.RUN_PYTHON_SNIPPET,
                activeFile = activeFile,
                needsTools = true,
                forceInitialPrefill = true,
                initialPrefill = "<tool_call>{\"name\":\"run_python\",\"arguments\":{\"code\":\"",
                initialPlanSteps = listOf(
                    "Install $pkgLabel with pip" to "in_progress",
                    "Run Python to produce output" to "pending",
                    "Summarize result" to "pending"
                ),
                taskGuidance = "The Explore phase installs $pkgLabel first. Execute real Python code via run_python that imports ${reqPyMods.first()} (use the exact callable names shown under Module API in [Explore & Strategy]) and prints the requested output to stdout.",
                preferAutoVerifyWrite = false,
                includeActiveFileContent = false,
                includeWorkspaceListing = false
            )
        }

        val wantsPythonExec = Regex(
            "\\brun_python\\b|\\b(?:use|with|in|using|run|execute)\\s+python3?\\b|\\bpython3?\\s+(?:code|script|snippet)\\b|\\b(calculate|compute)\\b[^?!\\n]{0,50}\\d",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(t) &&
            !Regex("\\b(pip|install|--version|-V|npm|node|nodejs|npx|yarn|pnpm|apt|brew|docker|[\\w-]+\\.py)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t)
        if (wantsPythonExec) {
            return IntentPlan(
                kind = IntentKind.RUN_PYTHON_SNIPPET,
                activeFile = activeFile,
                needsTools = true,
                forceInitialPrefill = true,
                initialPrefill = "<tool_call>{\"name\":\"run_python\",\"arguments\":{\"code\":\"",
                initialPlanSteps = emptyList(),
                taskGuidance = "Run real Python code with print(...) so the computed result appears in stdout.",
                preferAutoVerifyWrite = false,
                includeActiveFileContent = false,
                includeWorkspaceListing = false
            )
        }

        // 12. Shell / Bash / Pip / CLI command (require genuine CLI/shell phrasing so casual chat words like "free", "date", "run", or "network" never force run_command)
        val hasDirectShellCmd = extractShellCommand(t) != null || extractPurePipInstallCommand(t) != null
        val hasExplicitShellIntent = hasDirectShellCmd ||
            (mentionsInstall && !hasUnsupportedRuntimeWord) ||
            Regex(
                "\\brun_command\\b|\\b(?:in|using|via|open|run|execute)\\s+(?:a\\s+|the\\s+)?(?:bash|shell|terminal|pty|cli)\\b|\\b(?:run|execute|exec)\\s+(?:a\\s+|the\\s+)?(?:command|cmd|shell\\s+command|bash\\s+command|cli\\s+command)\\b|\\b(?:pwd|uname|whoami|df\\s+-h|ps\\s+aux|pip3?\\s+(?:list|show|freeze|install)|python3?\\s+(?:--version|-V|-c|-m))\\b|\\b(?:print|show|get|what(?:'s|\\s+is))\\b[^?!\\n]{0,30}\\b(?:current\\s+working\\s+directory|working\\s+directory|cwd)\\b|^\\s*(?:ls|pwd|whoami|uname|uptime)(?:\\s+[-\\w./]+)?\\s*$",
                RegexOption.IGNORE_CASE
            ).containsMatchIn(t)
        if (hasExplicitShellIntent) {
            val cmdPrefill = if (mentionsInstall && !hasUnsupportedRuntimeWord) {
                "<tool_call>{\"name\":\"run_command\",\"arguments\":{\"command\":\"pip install "
            } else {
                "<tool_call>{\"name\":\"run_command\",\"arguments\":{\"command\":\""
            }
            return IntentPlan(
                kind = IntentKind.RUN_SHELL_COMMAND,
                activeFile = activeFile,
                needsTools = true,
                forceInitialPrefill = true,
                initialPrefill = cmdPrefill,
                initialPlanSteps = emptyList(),
                taskGuidance = "",
                preferAutoVerifyWrite = false,
                includeActiveFileContent = !activeFile.isNullOrBlank() && hasBackRef,
                includeWorkspaceListing = false
            )
        }

        // 13. Fallback: general conversational turn (tools enabled only if current turn requests/references them)
        val needs = promptNeedsTools(t, priorMessages, activeFile)
        val looksLikeCodeFollowup = needs && !activeFile.isNullOrBlank() && (hasBackRef || explicitFile != null)
        return IntentPlan(
            kind = if (needs) IntentKind.GENERAL_AGENTIC else IntentKind.PURE_CHAT,
            activeFile = activeFile,
            needsTools = needs,
            forceInitialPrefill = false,
            initialPrefill = "",
            initialPlanSteps = emptyList(),
            taskGuidance = if (looksLikeCodeFollowup) {
                "If the user is asking you to modify $activeFile, output <write_file path=\"$activeFile\">...</write_file>. If they are asking whether it runs or what it outputs, call run_command with \"${runCommandForFile(activeFile!!)}\". Otherwise answer concisely using the actual file contents."
            } else "",
            preferAutoVerifyWrite = looksLikeCodeFollowup,
            includeActiveFileContent = looksLikeCodeFollowup,
            includeWorkspaceListing = false
        )
    }

    /**
     * Parses native `<write_file ...>...</write_file>` and
     * `<edit_file ...><target>...</target><replacement>...</replacement></edit_file>` blocks
     * (zero JSON escaping needed -> dramatically higher code quality on 4B local models).
     */
    fun parseCodeTagCalls(text: String): List<Pair<String, JSONObject>> {
        val out = mutableListOf<Pair<String, JSONObject>>()
        val placeholders = setOf("path", "filename", "filename.ext", "filename.py", "<path>", "file")

        // 1. <write_file path="..."> | <write_file file="..."> | <write_file name="..."> | <write_file path=foo.py> | <write_file="foo.py">
        val writeRegex = Regex(
            "(?is)<write_file(?:\\s+[^>]*?(?:path|file|name)\\s*=\\s*(?:[\"']([^\"'<>\\n]+)[\"']|([^\\s\"'<>\\n]+))|\\s*=\\s*[\"']([^\"'<>\\n]+)[\"']|\\s+[\"']([^\"'<>\\n]+)[\"'])[^>]*>([\\s\\S]*?)(?:</write_file>|$)"
        )
        for (m in writeRegex.findAll(text)) {
            val rawPath = listOf(1, 2, 3, 4).firstNotNullOfOrNull { idx ->
                m.groupValues.getOrNull(idx)?.takeIf { it.isNotBlank() }
            }?.trim() ?: continue
            if (rawPath.lowercase() in placeholders) continue
            val content = cleanExtractedCodeBody(m.groupValues[5])
            if (content.isNotBlank()) {
                out.add("write_file" to JSONObject().put("path", rawPath).put("content", content))
            }
        }
        if (out.isNotEmpty()) return out

        // 2. <edit_file path="..."><target>...</target><replacement>...</replacement></edit_file>
        val editRegex = Regex(
            "(?is)<edit_file(?:\\s+[^>]*?(?:path|file|name)\\s*=\\s*(?:[\"']([^\"'<>\\n]+)[\"']|([^\\s\"'<>\\n]+))|\\s*=\\s*[\"']([^\"'<>\\n]+)[\"']|\\s+[\"']([^\"'<>\\n]+)[\"'])[^>]*>([\\s\\S]*?)(?:</edit_file>|$)"
        )
        for (m in editRegex.findAll(text)) {
            val rawPath = listOf(1, 2, 3, 4).firstNotNullOfOrNull { idx ->
                m.groupValues.getOrNull(idx)?.takeIf { it.isNotBlank() }
            }?.trim() ?: continue
            if (rawPath.lowercase() in placeholders) continue
            val body = m.groupValues[5]
            val target = Regex("(?is)<target>([\\s\\S]*?)</target>").find(body)?.groupValues?.get(1)?.let { trimOuterSingleNewlines(it) }
            val replacement = Regex("(?is)<replacement>([\\s\\S]*?)(?:</replacement>|$)").find(body)?.groupValues?.get(1)?.let { trimOuterSingleNewlines(it) }
            if (!target.isNullOrEmpty() && replacement != null) {
                out.add(
                    "edit_file" to JSONObject()
                        .put("path", rawPath)
                        .put("target", target)
                        .put("replacement", replacement)
                )
            }
        }
        return out
    }

    /**
     * Recovers malformed `<tool_call>` JSON emitted by small models (raw control chars inside strings,
     * truncated closing braces, or unescaped inner quotes like `"command":"python3 -c "print('hi')""`).
     */
    fun repairMalformedToolJson(raw: String): JSONObject? {
        val trimmed = raw.trim()
        val start = trimmed.indexOf('{')
        if (start < 0) return null
        val slice = trimmed.substring(start)

        fun sanitize(src: String): String {
            val sb = StringBuilder(src.length + 16)
            var inStr = false
            var esc = false
            for (c in src) {
                if (inStr) {
                    if (esc) {
                        sb.append(c); esc = false
                    } else when (c) {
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

        fun closeTruncated(src: String): String {
            var depth = 0
            var inStr = false
            var esc = false
            for (c in src) {
                if (inStr) {
                    if (esc) esc = false
                    else if (c == '\\') esc = true
                    else if (c == '"') inStr = false
                } else when (c) {
                    '"' -> inStr = true
                    '{' -> depth++
                    '}' -> if (depth > 0) depth--
                }
            }
            if (depth <= 0 && !inStr) return src
            val sb = StringBuilder(src)
            if (inStr) sb.append('"')
            repeat(depth.coerceIn(0, 4)) { sb.append('}') }
            return sb.toString()
        }

        // Fast path: sanitize + close braces
        try {
            val sanitized = sanitize(slice)
            return JSONObject(closeTruncated(sanitized))
        } catch (_: Exception) {}

        // Recovery path for unescaped inner quotes inside argument string values
        val nameMatch = Regex("\"(?:name|tool|function)\"\\s*:\\s*\"([A-Za-z0-9_]+)\"").find(slice) ?: return null
        val toolName = nameMatch.groupValues[1].trim()
        if (toolName.isBlank()) return null

        val argsObj = JSONObject()
        val argsSlice = Regex("\"(?:arguments|args)\"\\s*:\\s*\\{").find(slice)?.let { slice.substring(it.range.last) }
            ?: slice.substring(nameMatch.range.last + 1)
        val candidateKeys = listOf(
            "command", "code", "content", "path", "target", "replacement",
            "query", "url", "name", "description", "instructions", "title", "kind", "rationale"
        )
        for (key in candidateKeys) {
            val keyMatch = Regex("\"${Regex.escape(key)}\"\\s*:\\s*\"").find(argsSlice) ?: continue
            val valStart = keyMatch.range.last + 1
            if (valStart >= argsSlice.length) continue
            val after = argsSlice.substring(valStart)
            // Find the structural end quote followed by `, "otherKey":` or closing `}` / `}}`
            val endMatch = Regex("\"\\s*(?:,\\s*\"[A-Za-z0-9_]+\"\\s*:|\\}\\s*\\}?\\s*(?:</tool_call>)?\\s*$)").find(after)
            val rawVal = if (endMatch != null) after.substring(0, endMatch.range.first) else after.trimEnd('}', '"', ' ')
            val unescaped = rawVal
                .replace("\\n", "\n")
                .replace("\\r", "\r")
                .replace("\\t", "\t")
                .replace("\\\"", "\"")
                .replace("\\\\", "\\")
            argsObj.put(key, unescaped)
        }
        return JSONObject().put("name", toolName).put("arguments", argsObj)
    }

    /**
     * Strips accidental outer Markdown code fences (` ```python ... ``` `) that 4B models sometimes
     * wrap inside `<write_file>`, while preserving indentation and clean trailing newline.
     */
    fun cleanExtractedCodeBody(raw: String): String {
        var s = raw.replace("\r\n", "\n")
        s = trimOuterSingleNewlines(s)
        val fenced = Regex("^```[A-Za-z0-9_+-]*\\s*\\n([\\s\\S]*?)\\n```\\s*$").find(s.trim())
        if (fenced != null) {
            s = fenced.groupValues[1]
        } else if (s.trimStart().startsWith("```") && s.trimEnd().endsWith("```")) {
            val lines = s.trim().lines()
            if (lines.size >= 3) {
                s = lines.subList(1, lines.size - 1).joinToString("\n")
            }
        }
        s = trimOuterSingleNewlines(s)
        return if (s.isNotEmpty() && !s.endsWith("\n")) "$s\n" else s
    }

    private fun trimOuterSingleNewlines(raw: String): String {
        var s = raw
        if (s.startsWith("\n")) s = s.substring(1)
        if (s.endsWith("\n")) s = s.dropLast(1)
        return s
    }

    /**
     * Checks whether a written script is safe to auto-run for verification (avoids infinite server
     * loops or destructive shell commands).
     */
    fun isSafeToAutoVerify(path: String, content: String): Boolean {
        if (!isRunnableScript(path)) return false
        val low = content.lowercase()
        val dangerousOrBlocking = listOf(
            "rm -rf", "rm -fr", "mkfs", "dd if=", ":(){",
            "serve_forever(", "app.run(", "uvicorn.run(", "http.server",
            "socketserver", "flask(", "fastapi(", "while true:", "while 1:",
            "while true;", "sleep 60", "sleep 300"
        )
        return dangerousOrBlocking.none { low.contains(it) }
    }

    /**
     * Checks whether a script appears to require interactive stdin (e.g. `input()` or bash `read`),
     * so the verification step knows to pipe sample input or let the model choose test args.
     */
    fun scriptUsesInteractiveStdin(path: String, content: String): Boolean {
        val low = path.lowercase()
        return if (low.endsWith(".py")) {
            Regex("\\binput\\s*\\(|sys\\.stdin\\.read").containsMatchIn(content) &&
                !Regex("\\b(?:EOFError|sys\\.argv|argparse)\\b").containsMatchIn(content)
        } else if (low.endsWith(".sh") || low.endsWith(".bash")) {
            Regex("(?m)^\\s*read\\s+").containsMatchIn(content)
        } else {
            false
        }
    }

    /**
     * Checks whether a written Python/Bash file is empty or comment-only (a classic 4B stub failure).
     */
    fun isEmptyOrCommentOnlyCode(path: String, content: String): Boolean {
        if (!isRunnableScript(path)) return false
        val codeLines = content.lines()
            .map { it.trim() }
            .filter { line ->
                line.isNotEmpty() &&
                    !line.startsWith("#") &&
                    line != "pass" &&
                    line != "..." &&
                    !Regex("^(['\"]).*\\1$").matches(line)
            }
        return codeLines.isEmpty()
    }

    /**
     * Formats a compact 1-line summary of tools executed on a prior assistant turn so subsequent
     * turns never suffer from context amnesia about created files or command outputs.
     */
    fun formatPriorToolsMemory(tools: JSONArray?): String {
        if (tools == null || tools.length() == 0) return ""
        val parts = mutableListOf<String>()
        for (i in 0 until minOf(tools.length(), 4)) {
            val t = tools.optJSONObject(i) ?: continue
            val name = t.optString("name").trim()
            if (name.isBlank() || name == "update_plan") continue
            val args = t.optJSONObject("args") ?: JSONObject()
            val outLine = t.optString("output", "")
                .replace("\r\n", "\n")
                .lines()
                .map { it.trim() }
                .firstOrNull { it.isNotBlank() }
                .orEmpty()
                .take(90)
            val argHint = when (name) {
                "write_file", "edit_file", "read_file", "view_file", "list_dir" -> args.optString("path").take(40)
                "run_command" -> args.optString("command").take(50)
                "run_python" -> "python"
                "web_search", "search_files" -> args.optString("query").take(40)
                "fetch_url" -> args.optString("url").take(50)
                else -> ""
            }
            val sig = if (argHint.isNotBlank()) "$name($argHint)" else name
            parts.add(if (outLine.isNotBlank()) "$sig -> $outLine" else sig)
        }
        return if (parts.isEmpty()) "" else "[Tools used: ${parts.joinToString("; ")}]"
    }

    /**
     * Strips leaked `[Tools used: ...]` lines that models sometimes imitate from prior-turn memory.
     */
    fun stripToolsUsedLines(raw: String): String {
        return raw.replace(Regex("(?im)^\\s*\\[Tools used:[^\\n]*\\]\\s*\\n?"), "").trim()
    }

    /**
     * Collapses overly fragmented single-phrase lines (e.g. `... phrase.\n\n... next.`)
     * into readable, cohesive paragraphs while preserving code blocks, headings, lists,
     * and intentional paragraph breaks.
     */
    fun normalizeLegibleFormatting(raw: String): String {
        if (raw.isBlank()) return raw
        val fenceSplit = Regex("```[\\s\\S]*?```")
        val segments = mutableListOf<Pair<Boolean, String>>()
        var lastEnd = 0
        for (m in fenceSplit.findAll(raw)) {
            if (m.range.first > lastEnd) {
                segments.add(false to raw.substring(lastEnd, m.range.first))
            }
            segments.add(true to m.value)
            lastEnd = m.range.last + 1
        }
        if (lastEnd < raw.length) {
            segments.add(false to raw.substring(lastEnd))
        }

        val sb = StringBuilder()
        for ((isCode, seg) in segments) {
            if (isCode) {
                sb.append(seg)
                continue
            }
            val lines = seg.lines()
            val nonBlank = lines.map { it.trim() }.filter { it.isNotEmpty() }
            val leadingEllipsisCount = nonBlank.count { it.startsWith("...") }
            val isStructLine: (String) -> Boolean = { s ->
                s.startsWith("#") || s.startsWith("- ") || s.startsWith("* ") && !s.endsWith("*") ||
                    s.startsWith("+ ") || s.startsWith(">") || s.startsWith("|") ||
                    Regex("^\\d+\\.\\s").containsMatchIn(s)
            }
            val shortFragCount = nonBlank.count { it.length <= 60 && !isStructLine(it) }
            val shouldReflow = (leadingEllipsisCount >= 3) ||
                (nonBlank.size >= 6 && shortFragCount >= (nonBlank.size * 2) / 3)

            if (!shouldReflow) {
                sb.append(seg.replace(Regex("\\n{3,}"), "\n\n"))
                continue
            }

            val outParas = mutableListOf<String>()
            val curPara = StringBuilder()
            fun flushPara() {
                val p = curPara.toString().trim()
                if (p.isNotEmpty()) outParas.add(p)
                curPara.setLength(0)
            }

            for (rawLine in lines) {
                val t = rawLine.trim()
                if (t.isEmpty()) continue
                if (isStructLine(t)) {
                    flushPara()
                    outParas.add(t)
                    continue
                }
                val cleaned = t.replace(Regex("^\\.{2,3}\\s*"), "").trim()
                if (cleaned.isEmpty() || cleaned == "..." || cleaned == "..") continue

                if (curPara.isNotEmpty()) {
                    val prev = curPara.toString()
                    val prevEndsSentence = prev.endsWith(".") || prev.endsWith("!") || prev.endsWith("?")
                    val prevIsEllipsis = prev.endsWith("...")
                    if (!prevIsEllipsis && prevEndsSentence && curPara.length >= 220) {
                        flushPara()
                    } else {
                        curPara.append(' ')
                    }
                }
                curPara.append(cleaned)
            }
            flushPara()
            sb.append(outParas.joinToString("\n\n"))
        }
        return sb.toString().replace(Regex("\\n{3,}"), "\n\n").trim()
    }

    /**
     * Builds a chronologically ordered window of the most recent valid prior turns within [maxMessages]
     * and [maxTotalChars], scanning backwards from the newest turn and stopping on overflow (never
     * using `continue` in a forward scan, which can skip long assistant replies while retaining short
     * trailing user prompts that later merge into the current user turn).
     *
     * Also drops orphaned prior user prompts whose assistant reply failed/was empty, and avoids
     * leaving dangling trailing prior user messages that would fuse into the new turn.
     */
    const val USER_CANCELLED_INLINE_NOTE =
        "[USER_CANCELLED: The user manually paused/cancelled this reply mid-generation (e.g. to fix a typo, reword, or redirect). You did NOT fail, crash, or hit a roadblock — do not apologize or panic; just respond naturally to the user's next message.]"

    const val USER_CANCELLED_EMPTY_NOTE =
        "[USER_CANCELLED: The user manually cancelled this turn before a reply was generated (e.g. to fix a typo, reword, or change direction). Nothing went wrong and you did NOT fail — just respond naturally to the user's next message.]"

    fun isUserCancelledMessage(pm: JSONObject?): Boolean {
        if (pm == null) return false
        if (pm.optBoolean("userCancelled", false)) return true
        val raw = pm.optString("content").trim()
        return raw == "(Stopped)" || raw == "(Stopped by user)" || raw == "(Paused by user)"
    }

    fun formatUserCancelledAssistantText(cleanedContent: String, maxChars: Int = Int.MAX_VALUE): String {
        val trimmed = cleanedContent.trim()
        if (trimmed.isBlank() ||
            trimmed == "…" ||
            trimmed == "(Stopped)" ||
            trimmed == "(Stopped by user)" ||
            trimmed == "(Paused by user)"
        ) {
            return USER_CANCELLED_EMPTY_NOTE
        }
        val suffix = "\n\n$USER_CANCELLED_INLINE_NOTE"
        if (maxChars == Int.MAX_VALUE || trimmed.length + suffix.length <= maxChars) {
            return trimmed + suffix
        }
        val bodyBudget = (maxChars - suffix.length - 1).coerceAtLeast(0)
        return if (bodyBudget > 0) trimmed.take(bodyBudget).trimEnd() + "…" + suffix else USER_CANCELLED_INLINE_NOTE
    }

    fun buildRecentHistoryWindow(
        priorMessages: JSONArray?,
        maxMessages: Int = 10,
        maxPerMessageChars: Int = 1200,
        maxTotalChars: Int = 5000,
        // >1: quantize the window start to multiples of this many messages
        // so the prompt prefix stays byte-identical for stretches of turns
        // (sliding by one message per turn busts the local engine's KV
        // prefix cache and forces a full history re-prefill every turn).
        stableWindowAlign: Int = 1,
        includeToolsMemory: Boolean = false,
        assistantCleaner: (String) -> String = { it }
    ): List<JSONObject> {
        if (priorMessages == null || priorMessages.length() == 0) return emptyList()

        fun isBadAssistantContent(c: String): Boolean {
            return c.isBlank() ||
                c == "…" ||
                c.startsWith("null[From ") ||
                c.startsWith("(Empty response") ||
                c.startsWith("Local GGUF error:") ||
                c.startsWith("Abliteration.ai API error")
        }

        val valid = mutableListOf<Pair<String, String>>()
        var i = 0
        while (i < priorMessages.length()) {
            val pm = priorMessages.optJSONObject(i)
            if (pm == null) {
                i++
                continue
            }
            val role = pm.optString("role")
            val rawContent = pm.optString("content").trim()
            val msgTs = pm.optLong(
                "createdAt",
                pm.optLong(
                    "completedAt",
                    pm.optLong("timestamp", pm.optLong("ts", pm.optLong("startedAt", 0L)))
                )
            )
            val tsTag = if (msgTs > 0L) {
                try {
                    val fmt = java.text.SimpleDateFormat("MMM d, h:mm a", java.util.Locale.US)
                    "[${fmt.format(java.util.Date(msgTs))}] "
                } catch (_: Exception) { "" }
            } else ""
            if (role == "user") {
                if (rawContent.isBlank() || rawContent == "…" || rawContent.startsWith("null[From ")) {
                    i++
                    continue
                }
                val next = if (i + 1 < priorMessages.length()) priorMessages.optJSONObject(i + 1) else null
                if (next != null && next.optString("role") == "assistant") {
                    val nextCancelled = isUserCancelledMessage(next)
                    val nextRaw = next.optString("content").trim()
                    val nextCleaned = stripToolsUsedLines(assistantCleaner(nextRaw))
                    val nextTools = if (includeToolsMemory) formatPriorToolsMemory(next.optJSONArray("tools")) else ""
                    if (!nextCancelled && (isBadAssistantContent(nextRaw) || (nextCleaned.isBlank() && nextTools.isBlank()))) {
                        i += 2
                        continue
                    }
                }
                valid.add("user" to (tsTag + rawContent))
            } else if (role == "assistant") {
                val cancelled = isUserCancelledMessage(pm)
                if (cancelled) {
                    val cleaned = if (isBadAssistantContent(rawContent)) "" else stripToolsUsedLines(assistantCleaner(rawContent))
                    val toolMem = if (includeToolsMemory) formatPriorToolsMemory(pm.optJSONArray("tools")) else ""
                    val body = when {
                        toolMem.isNotBlank() && cleaned.isNotBlank() -> "$toolMem\n$cleaned"
                        cleaned.isNotBlank() -> cleaned
                        toolMem.isNotBlank() -> toolMem
                        else -> ""
                    }
                    val noted = formatUserCancelledAssistantText(body, maxChars = (maxPerMessageChars - tsTag.length).coerceAtLeast(320))
                    valid.add("assistant" to (tsTag + noted))
                } else if (!isBadAssistantContent(rawContent)) {
                    val cleaned = stripToolsUsedLines(assistantCleaner(rawContent))
                    val toolMem = if (includeToolsMemory) formatPriorToolsMemory(pm.optJSONArray("tools")) else ""
                    val combined = when {
                        toolMem.isNotBlank() && cleaned.isNotBlank() -> "$toolMem\n$cleaned"
                        cleaned.isNotBlank() -> cleaned
                        toolMem.isNotBlank() -> toolMem
                        else -> ""
                    }
                    if (combined.isNotBlank()) {
                        valid.add("assistant" to (tsTag + combined))
                    }
                }
            }
            i++
        }

        // Drop dangling trailing prior user messages (unless explicitly from another group sender)
        // so old prompts never merge into the new user turn.
        while (valid.isNotEmpty() && valid.last().first == "user" && !valid.last().second.contains("[From ")) {
            valid.removeAt(valid.lastIndex)
        }
        if (valid.isEmpty()) return emptyList()

        val selectedReversed = mutableListOf<Pair<String, String>>()
        if (stableWindowAlign > 1) {
            // Prefix-stable selection: start index quantized to align
            // multiples, advanced only when the char budget requires it.
            val clippedAll = valid.map { (role, content) ->
                if (role == "assistant" && content.contains("[USER_CANCELLED:")) role to content
                else role to content.take(maxPerMessageChars)
            }
            val prefixSums = LongArray(clippedAll.size + 1)
            for (i in clippedAll.indices) prefixSums[i + 1] = prefixSums[i] + clippedAll[i].second.length
            var start = if (clippedAll.size > maxMessages) {
                ((clippedAll.size - maxMessages) / stableWindowAlign) * stableWindowAlign
            } else 0
            while (start < clippedAll.size - 1 &&
                (prefixSums[clippedAll.size] - prefixSums[start]) > maxTotalChars) {
                start += stableWindowAlign
            }
            // Oversize fallback (single huge messages): advance by one.
            while (start < clippedAll.size - 1 &&
                (prefixSums[clippedAll.size] - prefixSums[start]) > maxTotalChars) {
                start++
            }
            for (idx in clippedAll.size - 1 downTo start) selectedReversed.add(clippedAll[idx])
        } else {
            val recentSlice = if (valid.size > maxMessages) valid.subList(valid.size - maxMessages, valid.size) else valid
            var totalChars = 0
            for (idx in recentSlice.size - 1 downTo 0) {
                val (role, content) = recentSlice[idx]
                val clipped = if (role == "assistant" && content.contains("[USER_CANCELLED:")) content else content.take(maxPerMessageChars)
                if (totalChars + clipped.length > maxTotalChars) {
                    if (selectedReversed.isEmpty() && maxTotalChars > 0) {
                        selectedReversed.add(role to clipped.take(maxTotalChars))
                    }
                    break
                }
                totalChars += clipped.length
                selectedReversed.add(role to clipped)
            }
        }
        selectedReversed.reverse()

        // Avoid starting mid-turn on a dangling oldest assistant message when newer turns exist.
        if (selectedReversed.size > 1 && selectedReversed.first().first == "assistant") {
            selectedReversed.removeAt(0)
        }

        // Merge directly adjacent assistant messages (e.g. a normal reply followed later by an
        // autonomous proactive outreach message) so strict user/assistant templates stay valid.
        val merged = mutableListOf<Pair<String, String>>()
        for ((role, content) in selectedReversed) {
            if (role == "assistant" && merged.isNotEmpty() && merged.last().first == "assistant") {
                val prev = merged.removeAt(merged.lastIndex)
                merged.add("assistant" to (prev.second + "\n\n" + content).take(maxPerMessageChars * 2))
            } else {
                merged.add(role to content)
            }
        }

        return merged.map { (role, content) ->
            JSONObject().put("role", role).put("content", content)
        }
    }

    /**
     * Detects degenerate 4B echo loops where the model repeats its previous assistant message
     * verbatim or echoes the user's question back without answering.
     */
    fun isDegenerateEchoReply(
        candidate: String,
        userText: String,
        lastAssistantText: String?
    ): Boolean {
        val cand = candidate.trim()
        if (cand.isBlank()) return true
        val normCand = cand.replace(Regex("\\s+"), " ").lowercase()
        val normUser = userText.trim().replace(Regex("\\s+"), " ").lowercase()
        if (normUser.length >= 8 && (normCand == normUser || normCand.endsWith("\n$normUser") || normCand.endsWith(normUser) && normCand.length <= normUser.length + 60)) {
            return true
        }
        val normPrev = lastAssistantText?.trim()?.replace(Regex("\\s+"), " ")?.lowercase().orEmpty()
        if (normPrev.length >= 16 && (normCand == normPrev || normCand.startsWith(normPrev))) {
            return true
        }
        if (Regex("^here(?:'|’)s\\s+the\\s+output,?\\s+ready\\s+for\\s+your\\s+evaluation!?$", RegexOption.IGNORE_CASE).matches(normCand)) {
            return true
        }
        // Fuzzy re-hash of the previous assistant answer (e.g. "Okay, here's the list..." -> "Here's the list...")
        if (normPrev.isNotBlank()) {
            val prevWords = wordSet(normPrev)
            val candWords = wordSet(normCand)
            if (prevWords.size >= 8 && candWords.size >= 6) {
                val overlap = candWords.count { it in prevWords }.toDouble() / candWords.size.toDouble()
                if (overlap >= 0.72) return true
            }
        }
        // Intra-reply loop: the same sentence repeated 3+ times within one
        // reply (greeting monologues circling on identical exclamations).
        // Exact-duplicate only — paraphrase drift is left to temperature /
        // repetition-penalty tuning, not this deterministic guard.
        val sentences = normCand.split(Regex("[.!?]+"))
            .map { it.trim() }
            .filter { it.length >= 3 }
        if (sentences.size >= 4 && sentences.groupingBy { it }.eachCount().values.any { it >= 3 }) return true
        return false
    }

    private fun wordSet(s: String): Set<String> =
        Regex("[a-z0-9_.]{2,}").findAll(s.lowercase()).map { it.value }.toSet()

    // ------------------------------------------------------------------------------------------
    // Explore phase: assess available options, detect missing resources, plan how to acquire them
    // ------------------------------------------------------------------------------------------

    private val PIP_NAME_MAP = mapOf(
        "bs4" to "beautifulsoup4", "yaml" to "pyyaml", "PIL" to "pillow", "sklearn" to "scikit-learn",
        "cv2" to "opencv-python", "dateutil" to "python-dateutil", "dotenv" to "python-dotenv",
        "Crypto" to "pycryptodome", "serial" to "pyserial", "jwt" to "pyjwt", "magic" to "python-magic"
    )

    /** Stdlib fallbacks the model can switch to when a package cannot be installed on Android. */
    private val STDLIB_ALTERNATIVES = mapOf(
        "requests" to "urllib.request + json",
        "httpx" to "urllib.request",
        "bs4" to "html.parser",
        "lxml" to "html.parser / xml.etree.ElementTree",
        "yaml" to "json or configparser",
        "numpy" to "math, statistics and plain lists",
        "pandas" to "csv + statistics",
        "rich" to "plain print with ANSI escape codes",
        "colorama" to "ANSI escape codes",
        "click" to "argparse",
        "typer" to "argparse",
        "tqdm" to "a simple printed counter",
        "dateutil" to "datetime",
        "pytz" to "zoneinfo",
        "psutil" to "os and /proc files",
        "matplotlib" to "a text/ASCII chart",
        "PIL" to "no image library (describe instead)",
        "flask" to "http.server",
        "simplejson" to "json"
    )

    private val LIBRARY_MENTION_REGEX = Regex(
        "\\b(requests|httpx|beautifulsoup4?|bs4|numpy|pandas|scipy|matplotlib|pyyaml|yaml|rich|colorama|click|typer|tqdm|flask|fastapi|pillow|PIL|sympy|dateutil|pytz|psutil|lxml|tabulate|faker|emoji|pyfiglet|termcolor|art|cowsay|qrcode|markdown|jinja2|pydantic|attrs|toml|chardet|urllib3|dnspython|humanize|pendulum|arrow|more_itertools|networkx|prettytable|ascii_magic|pyjokes)\\b",
        RegexOption.IGNORE_CASE
    )

    private val PY_STDLIB_NAMES = setOf(
        "os", "sys", "json", "math", "re", "time", "datetime", "csv", "sqlite3", "urllib",
        "pathlib", "subprocess", "argparse", "random", "collections", "itertools", "functools",
        "hashlib", "unittest", "io", "typing", "shutil", "glob", "tempfile", "asyncio",
        "threading", "logging", "html", "xml", "http", "email", "base64", "socket", "struct",
        "statistics", "decimal", "fractions", "copy", "enum", "dataclasses", "abc", "contextlib",
        "string", "textwrap", "difflib", "zipfile", "tarfile", "gzip", "configparser", "pickle",
        "getpass", "platform", "inspect", "ast", "python", "python3"
    )

    private val NON_PKG_STOPWORDS = setOf(
        "a", "an", "the", "my", "your", "our", "this", "that", "some", "any", "new",
        "code", "file", "script", "standard", "built", "builtin", "local", "external", "third", "party",
        "package", "packages", "library", "libraries", "module", "modules", "lib", "libs",
        "sdk", "sdks", "tool", "tools", "cli", "app", "apps", "program", "programs",
        "dependencies", "requirements", "something", "anything", "everything", "it", "them",
        "pip", "pip3", "npm", "node", "nodejs", "npx", "yarn", "pnpm", "apt", "brew",
        "cargo", "rust", "rustc", "go", "golang", "java", "docker", "bash", "sh", "zsh"
    )

    private val CLI_FALLBACK_MAP = mapOf(
        "jq" to "python3 json module (import json / python3 -m json.tool)",
        "sqlite3" to "python3 built-in sqlite3 module (import sqlite3)",
        "curl" to "fetch_url(url) tool or Python urllib.request",
        "wget" to "fetch_url(url) tool or Python urllib.request",
        "zip" to "python3 zipfile module",
        "unzip" to "python3 zipfile module",
        "tar" to "python3 tarfile module",
        "node" to "Python 3.14 or bash for runnable scripts",
        "npm" to "Python 3.14 or bash for runnable scripts",
        "npx" to "Python 3.14 or bash for runnable scripts",
        "docker" to "pip install for pure-Python packages/CLIs in \$PYTHON_SITE",
        "apt" to "pip install for pure-Python packages/CLIs in \$PYTHON_SITE",
        "brew" to "pip install for pure-Python packages/CLIs in \$PYTHON_SITE"
    )

    private val CLI_TOOL_REGEX = Regex(
        "\\b(jq|sqlite3|curl|wget|git|tar|unzip|zip|awk|sed|ffmpeg|node|npm|npx|ruby|go|cargo|rustc|gcc|clang|make|cmake|docker|apt|brew)\\b",
        RegexOption.IGNORE_CASE
    )

    /** Python modules explicitly named in the user's request (import names). */
    fun requestedPythonModules(text: String): List<String> {
        val out = LinkedHashSet<String>()
        LIBRARY_MENTION_REGEX.findAll(text).forEach { m ->
            val norm = when (m.value.lowercase()) {
                "beautifulsoup", "beautifulsoup4" -> "bs4"
                "pyyaml" -> "yaml"
                "pillow", "pil" -> "PIL"
                else -> m.value.lowercase()
            }
            out.add(norm)
        }
        val pkgPhraseRx = Regex(
            "\\b(?:using|with|via|import|use|uses)\\s+([a-z][a-z0-9_]{1,28})\\s+(?:package|library|module|lib)\\b|\\bpip3?\\s+install\\s+(?:(?:--[a-z0-9-]+|-[A-Za-z]+)\\s+)*([a-z][a-z0-9_-]{1,28})\\b|\\binstall\\s+(?:the\\s+)?([a-z][a-z0-9_-]{1,28})\\b",
            RegexOption.IGNORE_CASE
        )
        for (m in pkgPhraseRx.findAll(text)) {
            val cand = listOf(1, 2, 3).firstNotNullOfOrNull { idx ->
                m.groupValues.getOrNull(idx)?.takeIf { it.isNotBlank() }
            }?.trim()?.lowercase()?.replace('-', '_').orEmpty()
            if (cand.isNotBlank() && cand !in PY_STDLIB_NAMES && cand !in NON_PKG_STOPWORDS) {
                out.add(cand)
            }
        }
        return out.toList()
    }

    /** True when the prompt asks to install something AND also use it to print/draw/compute/write/etc. */
    fun hasSecondaryTaskAfterInstall(text: String): Boolean = Regex(
        "\\b(?:(?:to|and|then)\\s+(?:use\\s+(?:it|[a-z0-9_-]+)\\s+to\\s+|also\\s+)?(?:print|show|display|draw|render|say|output|write|make|build|create|generate|format|fetch|parse|scrape|compute|calculate|plot|run|execute|test|demo|demonstrate)|in\\s+the\\s+(?:console|terminal)|on\\s+the\\s+screen)\\b",
        RegexOption.IGNORE_CASE
    ).containsMatchIn(text)

    /** Direct `pip install ...` command when the user only wants to install a Python package via pip. */
    fun extractPurePipInstallCommand(text: String): String? {
        if (Regex("\\b(npm|node|nodejs|npx|yarn|pnpm|apt|brew|docker|cargo)\\b", RegexOption.IGNORE_CASE).containsMatchIn(text)) return null
        if (hasSecondaryTaskAfterInstall(text) || extractExplicitFilename(text) != null) return null
        val asksPipInstall = Regex(
            "\\b(?:pip3?\\s+install|use\\s+pip3?\\s+to\\s+install)\\b|\\binstall\\b[^?!\\n]{0,40}\\b(?:with|via|using)\\s+pip3?\\b",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(text)
        if (!asksPipInstall) return null
        val mods = requestedPythonModules(text)
        if (mods.isEmpty()) return null
        val pipNames = mods.map { pipNameFor(it) }.distinct()
        return "pip install --prefer-binary --no-input ${pipNames.joinToString(" ")}"
    }

    /** CLI binaries mentioned in the user's request. */
    fun requestedCliTools(text: String): List<String> =
        CLI_TOOL_REGEX.findAll(text).map { it.groupValues[1].lowercase() }.distinct().toList()

    fun cliFallbackFor(tool: String): String? = CLI_FALLBACK_MAP[tool.lowercase()]

    /** Returns up to 2 relevant workspace files paired with a compact 6-line preview when mentioned or matching data words. */
    fun discoverRelevantWorkspaceFiles(text: String, workspaceDir: File?): List<Pair<String, String>> {
        if (workspaceDir == null || !workspaceDir.exists() || !workspaceDir.isDirectory) return emptyList()
        val low = text.lowercase()
        val wantsCsv = Regex("\\bcsv\\b|spreadsheet|table\\b", RegexOption.IGNORE_CASE).containsMatchIn(low)
        val wantsJson = Regex("\\bjson\\b|config\\b", RegexOption.IGNORE_CASE).containsMatchIn(low)
        val wantsLog = Regex("\\blogs?\\b", RegexOption.IGNORE_CASE).containsMatchIn(low)
        val wantsNotes = Regex("\\bnotes?\\b|markdown\\b|txt\\b|readme\\b", RegexOption.IGNORE_CASE).containsMatchIn(low)
        val wantsData = Regex("\\bdata(?:set|\\s+file)?\\b|database|sqlite|records?|rows?\\b", RegexOption.IGNORE_CASE).containsMatchIn(low)
        val explicitNames = WORKSPACE_FILE_REGEX.findAll(text).map { it.groupValues[1].lowercase() }.toSet()

        if (!wantsCsv && !wantsJson && !wantsLog && !wantsNotes && !wantsData && explicitNames.isEmpty()) {
            return emptyList()
        }

        val candidates = workspaceDir.listFiles()
            ?.filter { f -> f.isFile && !f.name.startsWith(".") && f.length() in 1L..200_000L }
            ?.sortedByDescending { it.lastModified() }
            .orEmpty()

        val matched = mutableListOf<Pair<String, String>>()
        for (f in candidates) {
            if (matched.size >= 2) break
            val fn = f.name.lowercase()
            val ext = fn.substringAfterLast('.', "")
            val hit = fn in explicitNames ||
                (wantsCsv && ext == "csv") ||
                (wantsJson && ext == "json") ||
                (wantsLog && ext == "log") ||
                (wantsNotes && (ext == "txt" || ext == "md")) ||
                (wantsData && ext in setOf("csv", "json", "txt", "sql", "db", "tsv"))
            if (!hit) continue
            val preview = try {
                f.readLines(Charsets.UTF_8).take(6).joinToString("\n") { it.take(140) }
            } catch (_: Exception) {
                ""
            }
            if (preview.isNotBlank()) matched.add(f.name to preview)
        }
        return matched
    }

    /** Extracts a URL from a coding/automation prompt when the user wants to use its content. */
    fun extractPrefetchUrl(text: String): String? =
        Regex("https?://[^\\s\"'<>)]+", RegexOption.IGNORE_CASE).find(text)?.value

    /** Returns a search query when a coding prompt explicitly asks to look up / research online first. */
    fun needsWebResearchBeforeCode(text: String): String? {
        val m = Regex(
            "(?:look\\s+up|search\\s+(?:the\\s+web|online)\\s+for|research)\\s+([^,.?!\\n]{4,80})",
            RegexOption.IGNORE_CASE
        ).find(text) ?: return null
        return m.groupValues[1].trim().ifBlank { null }
    }

    /** Top-level module names imported by a Python source file. */
    fun pythonImports(code: String): List<String> {
        val out = LinkedHashSet<String>()
        for (m in Regex("(?m)^\\s*import\\s+([A-Za-z_][\\w.]*(?:\\s*,\\s*[A-Za-z_][\\w.]*)*)").findAll(code)) {
            m.groupValues[1].split(',').map { it.trim().substringBefore(' ').substringBefore('.') }
                .filter { it.isNotBlank() }.forEach { out.add(it) }
        }
        for (m in Regex("(?m)^\\s*from\\s+([A-Za-z_][\\w]*)[\\w.]*\\s+import\\b").findAll(code)) {
            out.add(m.groupValues[1])
        }
        return out.filter { it != "__future__" }
    }

    fun pipNameFor(module: String): String = PIP_NAME_MAP[module] ?: module

    fun stdlibAlternativeFor(module: String): String? = STDLIB_ALTERNATIVES[module]

    /** Extracts the missing module from a `ModuleNotFoundError: No module named 'x'` traceback. */
    fun missingModuleFromError(output: String): String? =
        Regex("No module named ['\"]([A-Za-z_][\\w]*)").find(output)?.groupValues?.get(1)

    /** Non-bundled language runtimes the user asked for (so the plan can pick a working route). */
    fun requestedForeignRuntime(text: String): String? {
        val low = text.lowercase()
        return when {
            Regex("\\b(javascript|node(?:\\.?js)?|typescript|npm)\\b|\\.js\\b|\\.ts\\b").containsMatchIn(low) -> "Node.js"
            Regex("\\bruby\\b|\\.rb\\b").containsMatchIn(low) -> "Ruby"
            Regex("\\b(golang|go\\s+program|go\\s+script)\\b|\\.go\\b").containsMatchIn(low) -> "Go"
            Regex("\\brust\\b|\\.rs\\b|\\bcargo\\b").containsMatchIn(low) -> "Rust"
            Regex("\\bjava\\b|\\.java\\b").containsMatchIn(low) -> "Java"
            Regex("\\b(c\\+\\+|cpp|gcc|clang)\\b|\\.cpp\\b|\\.c\\b").containsMatchIn(low) -> "a C/C++ compiler"
            else -> null
        }
    }

    data class ExploreReport(
        val availableClis: List<String> = emptyList(),
        val missingClis: List<String> = emptyList(),
        val installedModules: List<String> = emptyList(),
        val unavailableModules: List<String> = emptyList(),
        val foreignRuntime: String? = null,
        val matchedFiles: List<Pair<String, String>> = emptyList(),
        val matchedSkill: String = "",
        val fetchedContext: String = "",
        val moduleApis: List<String> = emptyList(),
        val learnedHints: List<String> = emptyList()
    )

    /** Compact [Explore & Strategy] brief injected before the model acts, so it knows its real options & resources. */
    fun buildExploreBrief(report: ExploreReport): String {
        val sb = StringBuilder("[Explore & Strategy]\n")
        sb.append("Available: python3 (3.14 stdlib), pip, bash/sh, web_search, fetch_url")
        if (report.availableClis.isNotEmpty()) {
            sb.append(", ").append(report.availableClis.joinToString(", "))
        }
        sb.append(".\n")
        if (report.installedModules.isNotEmpty()) {
            sb.append("Installed Python packages: ").append(report.installedModules.joinToString(", ")).append(".\n")
        }
        for (api in report.moduleApis) {
            sb.append("Module API — ").append(api).append("\n")
        }
        for (hint in report.learnedHints) {
            sb.append(hint).append("\n")
        }
        for (m in report.unavailableModules) {
            val pipPkg = DependencyAndLearningHarness.resolvePipPackageName(pipNameFor(m))
            val alt = stdlibAlternativeFor(m)
            sb.append("Missing Python package: ").append(m)
            sb.append(" -> install with `install_tool(name=\"").append(pipPkg).append("\", kind=\"pip\")`")
            if (alt != null) sb.append(" (or use stdlib ").append(alt).append(")")
            sb.append(".\n")
        }
        for (cli in report.missingClis) {
            val archPkg = DependencyAndLearningHarness.resolveArchPackageName(cli)
            val fb = cliFallbackFor(cli)
            sb.append("Missing CLI: ").append(cli)
            if (DependencyAndLearningHarness.isLargeDownload(cli)) {
                sb.append(" -> installable via Arch (`install_tool(name=\"").append(archPkg).append("\", kind=\"pkg\")`), or ask user approval first via `ask_user`")
            } else {
                sb.append(" -> install with `install_tool(name=\"").append(archPkg).append("\", kind=\"pkg\")`")
            }
            if (fb != null) sb.append(" (fallback: ").append(fb).append(")")
            sb.append(".\n")
        }
        if (report.foreignRuntime != null) {
            sb.append(report.foreignRuntime)
                .append(" is not pre-bundled, but CAN be installed inside the Arch aarch64 container via `install_tool(kind=\"pkg\")` (e.g. `nodejs`, `go`, `rust`, `gcc`, `jdk-openjdk`, `ruby`) — ask the user via `ask_user` if you want to confirm installing it vs writing in Python/bash.\n")
        }
        if (report.matchedSkill.isNotBlank()) {
            sb.append("Relevant skill: ").append(report.matchedSkill).append(".\n")
        }
        for ((name, preview) in report.matchedFiles) {
            sb.append("[File preview: ").append(name).append("]\n").append(preview.trimEnd()).append("\n[/File preview]\n")
        }
        if (report.fetchedContext.isNotBlank()) {
            sb.append("[Fetched reference]\n").append(report.fetchedContext.take(1200).trimEnd()).append("\n[/Fetched reference]\n")
        }
        sb.append("Use 4-space indentation for every Python block.\n")
        return sb.toString()
    }

    // ------------------------------------------------------------------------------------------
    // Local syntax repair: fix the simple mistakes small models make instead of failing the task
    // ------------------------------------------------------------------------------------------

    private val PY_DEDENT_KEYWORDS = Regex("^(?:elif\\b|else\\s*:|except\\b|except\\s*:|finally\\s*:)")
    private val PY_TOP_LEVEL_START = Regex("^(?:def |async def |class |@|import |from \\S+ import |if __name__\\b)")
    private val PY_BLOCK_END = Regex("^(?:return\\b|break\\b|continue\\b|pass\\b|raise\\b)")

    private fun stripPyComment(s: String): String {
        var inQ: Char? = null
        for ((i, c) in s.withIndex()) {
            if (inQ != null) {
                if (c == inQ) inQ = null
            } else if (c == '"' || c == '\'') {
                inQ = c
            } else if (c == '#') {
                return s.substring(0, i).trimEnd()
            }
        }
        return s.trimEnd()
    }

    /** Removes stray prose lines and Markdown fences that leaked around the code. */
    fun stripNonCodeWrapper(code: String): String {
        val lines = code.replace("\r\n", "\n").lines().toMutableList()
        while (lines.isNotEmpty() && (lines.first().isBlank() || lines.first().trim().startsWith("```") ||
                Regex("^(?:here(?:(?:'|’)s|\\s+is|\\s+are)|this\\s+is|below|sure|okay|ok)\\b.*[:.]\\s*$", RegexOption.IGNORE_CASE).matches(lines.first().trim()))
        ) {
            lines.removeAt(0)
        }
        while (lines.isNotEmpty() && (lines.last().isBlank() || lines.last().trim().startsWith("```") || lines.last().trim().startsWith("</"))) {
            lines.removeAt(lines.size - 1)
        }
        return lines.joinToString("\n").trimEnd() + "\n"
    }

    /**
     * Re-indents Python whose block indentation was lost (e.g. `def f():\nprint(1)`), using block
     * openers (`:`), dedent keywords, block terminators and top-level statements as cues.
     * [resetOnBlankLine] controls whether a blank line closes the current block.
     */
    fun reindentPython(code: String, resetOnBlankLine: Boolean): String {
        val out = StringBuilder()
        var level = 0
        var classLevel = -1
        var sawBlank = false
        var pendingDedent = false
        var currentTopDef: String? = null
        var topDefBodyCount = 0
        for (raw in code.replace("\t", "    ").lines()) {
            val s = raw.trim()
            if (s.isEmpty()) {
                out.append('\n')
                sawBlank = true
                continue
            }
            var lineLevel = level
            if (pendingDedent && lineLevel > 0) lineLevel -= 1
            pendingDedent = false
            when {
                s.startsWith("if __name__") -> {
                    lineLevel = 0
                    classLevel = -1
                    currentTopDef = null
                    topDefBodyCount = 0
                }
                PY_TOP_LEVEL_START.containsMatchIn(s) -> {
                    lineLevel = if ((s.startsWith("def ") || s.startsWith("async def ") || s.startsWith("@")) && classLevel >= 0 && !(sawBlank && level == 0)) {
                        classLevel + 1
                    } else {
                        if (!s.startsWith("@")) classLevel = -1
                        0
                    }
                    if (s.startsWith("class ")) {
                        classLevel = 0
                        currentTopDef = null
                        topDefBodyCount = 0
                    } else if (lineLevel == 0 && (s.startsWith("def ") || s.startsWith("async def "))) {
                        currentTopDef = Regex("^(?:async\\s+)?def\\s+([A-Za-z_]\\w*)\\s*\\(").find(s)?.groupValues?.get(1)
                        topDefBodyCount = 0
                    } else if (lineLevel == 0 && !s.startsWith("@")) {
                        currentTopDef = null
                        topDefBodyCount = 0
                    }
                }
                PY_DEDENT_KEYWORDS.containsMatchIn(s) -> lineLevel = (level - 1).coerceAtLeast(0)
                lineLevel == 1 && topDefBodyCount >= 1 &&
                    currentTopDef?.let { fn -> Regex("^${Regex.escape(fn)}\\s*\\(").containsMatchIn(s) } == true -> {
                    lineLevel = 0
                    currentTopDef = null
                    topDefBodyCount = 0
                }
                sawBlank && resetOnBlankLine -> {
                    lineLevel = if (classLevel >= 0) classLevel + 1 else 0
                    if (lineLevel == 0) {
                        currentTopDef = null
                        topDefBodyCount = 0
                    }
                }
            }
            out.append("    ".repeat(lineLevel)).append(s).append('\n')
            if (currentTopDef != null && lineLevel >= 1) topDefBodyCount++
            val body = stripPyComment(s)
            level = if (body.endsWith(":")) lineLevel + 1 else lineLevel
            if (PY_BLOCK_END.containsMatchIn(s) && !body.endsWith(":")) pendingDedent = true
            sawBlank = false
        }
        return out.toString().trimEnd() + "\n"
    }

    /** True when a block opener is followed by a line that is not indented deeper (lost indentation). */
    fun looksFlattenedPython(code: String): Boolean {
        val lines = code.replace("\t", "    ").lines()
        for (i in lines.indices) {
            val body = stripPyComment(lines[i].trim())
            if (!body.endsWith(":")) continue
            val ind = lines[i].length - lines[i].trimStart().length
            val next = lines.drop(i + 1).firstOrNull { it.isNotBlank() } ?: continue
            val nextInd = next.length - next.trimStart().length
            if (nextInd <= ind) return true
        }
        return false
    }

    /** Appends missing `:` to single-line Python headers (`def foo()`, `if x == 1`, `else`, etc.). */
    fun repairMissingPythonColons(code: String): String {
        fun parensBalanced(s: String): Boolean {
            var d = 0
            var inQ: Char? = null
            var esc = false
            for (c in s) {
                if (inQ != null) {
                    if (esc) esc = false
                    else if (c == '\\') esc = true
                    else if (c == inQ) inQ = null
                } else when (c) {
                    '"', '\'' -> inQ = c
                    '(', '[', '{' -> d++
                    ')', ']', '}' -> if (d > 0) d--
                }
            }
            return d == 0 && inQ == null
        }
        val headerRx = Regex(
            "^(?:(?:async\\s+)?def\\s+[A-Za-z_]\\w*\\s*\\(.*\\)(?:\\s*->\\s*[^#\\n:]+)?|class\\s+[A-Za-z_]\\w*(?:\\s*\\(.*\\))?|(?:if|elif|while)\\s+.+|else|try|finally|for\\s+.+\\s+in\\s+.+|except(?:\\s+.+)?|with\\s+.+)$"
        )
        val out = StringBuilder()
        for (raw in code.replace("\r\n", "\n").lines()) {
            val lead = raw.takeWhile { it == ' ' || it == '\t' }
            val trimmed = raw.trim()
            if (trimmed.isEmpty() || trimmed.startsWith("#")) {
                out.append(raw).append('\n')
                continue
            }
            val codeOnly = stripPyComment(trimmed)
            val commentSuffix = trimmed.substring(codeOnly.length)
            val tailChar = codeOnly.lastOrNull()
            if (codeOnly.isNotEmpty() &&
                tailChar !in setOf(':', ',', '\\', '(', '[', '{') &&
                parensBalanced(codeOnly) &&
                headerRx.matches(codeOnly)
            ) {
                out.append(lead).append(codeOnly).append(':').append(commentSuffix).append('\n')
            } else {
                out.append(raw).append('\n')
            }
        }
        return out.toString().trimEnd() + "\n"
    }

    /** Fixes Python-2 `print "hi"` statements and closes truncated string/paren on the final line. */
    fun repairSimplePythonPrintAndQuotes(code: String): String {
        val py2PrintRx = Regex("^(\\s*)print\\s+(\"[^\"\\n]*\"|'[^'\\n]*')\\s*$")
        val lines = code.replace("\r\n", "\n").lines().map { line ->
            val m = py2PrintRx.find(line)
            if (m != null) "${m.groupValues[1]}print(${m.groupValues[2]})" else line
        }.toMutableList()

        // Close unclosed trailing quote/paren on truncated last non-blank line
        val lastIdx = lines.indexOfLast { it.isNotBlank() }
        if (lastIdx >= 0) {
            val last = lines[lastIdx]
            var inQ: Char? = null
            var esc = false
            var parenD = 0
            for (c in last) {
                if (inQ != null) {
                    if (esc) esc = false
                    else if (c == '\\') esc = true
                    else if (c == inQ) inQ = null
                } else when (c) {
                    '"', '\'' -> inQ = c
                    '(' -> parenD++
                    ')' -> if (parenD > 0) parenD--
                }
            }
            if (inQ != null || parenD > 0) {
                val fixedLast = StringBuilder(last)
                if (inQ != null) fixedLast.append(inQ)
                repeat(parenD.coerceAtMost(3)) { fixedLast.append(')') }
                lines[lastIdx] = fixedLast.toString()
            }
        }
        return lines.joinToString("\n").trimEnd() + "\n"
    }

    /** Ordered repair candidates for a Python file that failed `ast.parse` (verified by the caller). */
    fun pythonRepairCandidates(code: String): List<String> {
        val out = LinkedHashSet<String>()
        val unwrapped = stripNonCodeWrapper(code)
        val tabsFixed = unwrapped.replace("\t", "    ")
        if (tabsFixed != code) out.add(tabsFixed)
        if (looksFlattenedPython(tabsFixed)) {
            out.add(reindentPython(tabsFixed, resetOnBlankLine = true))
            out.add(reindentPython(tabsFixed, resetOnBlankLine = false))
        }
        val printFixed = repairSimplePythonPrintAndQuotes(tabsFixed)
        if (printFixed != tabsFixed) {
            out.add(printFixed)
            if (looksFlattenedPython(printFixed)) out.add(reindentPython(printFixed, resetOnBlankLine = true))
        }
        val colonFixed = repairMissingPythonColons(printFixed)
        if (colonFixed != printFixed) {
            out.add(colonFixed)
            if (looksFlattenedPython(colonFixed)) {
                out.add(reindentPython(colonFixed, resetOnBlankLine = true))
                out.add(reindentPython(colonFixed, resetOnBlankLine = false))
            }
        }
        // Smart quotes / non-breaking spaces copied from prose
        val normalized = colonFixed
            .replace('\u201C', '"').replace('\u201D', '"')
            .replace('\u2018', '\'').replace('\u2019', '\'')
            .replace('\u00A0', ' ')
        if (normalized != colonFixed) {
            out.add(normalized)
            if (looksFlattenedPython(normalized)) out.add(reindentPython(normalized, resetOnBlankLine = true))
        }
        out.remove(code)
        return out.toList()
    }

    /** Repair candidates for a Bash script that failed `sh -n`. */
    fun bashRepairCandidates(code: String): List<String> {
        val out = LinkedHashSet<String>()
        val unwrapped = stripNonCodeWrapper(code)
        if (unwrapped != code) out.add(unwrapped)
        val normalized = unwrapped
            .replace('\u201C', '"').replace('\u201D', '"')
            .replace('\u2018', '\'').replace('\u2019', '\'')
            .replace('\u00A0', ' ')
        if (normalized != code) out.add(normalized)
        // Close unbalanced if/fi, do/done, case/esac blocks at end of file
        fun count(rx: String) = Regex(rx, RegexOption.MULTILINE).findAll(normalized).count()
        val sb = StringBuilder(normalized.trimEnd())
        repeat((count("(?:^|;|\\s)if\\s") - count("(?:^|;|\\s)fi\\b")).coerceIn(0, 3)) { sb.append("\nfi") }
        repeat((count("(?:^|;|\\s)do\\b") - count("(?:^|;|\\s)done\\b")).coerceIn(0, 3)) { sb.append("\ndone") }
        val closed = sb.append('\n').toString()
        if (closed != normalized) out.add(closed)
        out.remove(code)
        return out.toList()
    }

    // ------------------------------------------------------------------------------------------
    // Direct (model-free) tool actions & grounded replies: fast, accurate, zero hallucination
    // ------------------------------------------------------------------------------------------

    data class DirectAction(
        val tool: String,
        val args: JSONObject,
        val deterministicReply: Boolean,
        val fixOnFailure: Boolean = false
    )

    private val SHELL_BIN_REGEX = Regex(
        "^(?:ls|pwd|cat|echo|python3?|pip3?|bash|sh|uname|whoami|df|free|ps|env|printenv|date|uptime|mkdir|rm|rmdir|touch|head|tail|wc|grep|find|curl|ping|which|agy|cp|mv|du|id|hostname|printf|sort|uniq|tree|stat|chmod|getprop|nproc|ip|ifconfig|netstat)(?:\\s|$)"
    )

    /** Extracts an explicit shell command the user asked to run ("run ls -la", "execute `pip list`"). */
    fun extractShellCommand(text: String): String? {
        val t = text.trim()
        fun accept(raw: String): String? {
            var c = raw.trim()
            if (c.length >= 2 && c.first() == c.last() && (c.first() == '"' || c.first() == '\'')) {
                c = c.substring(1, c.length - 1).trim()
            }
            if (c.isBlank() || c.length > 300) return null
            if (Regex("^(?:python3?|bash|sh|pip3?)$", RegexOption.IGNORE_CASE).matches(c)) return null // interactive REPLs or bare pip
            return if (SHELL_BIN_REGEX.containsMatchIn(c)) c else null
        }
        Regex("`([^`\\n]{1,300})`").find(t)?.let { m -> accept(m.groupValues[1])?.let { return it } }
        val m = Regex(
            "^(?:please\\s+|can\\s+you\\s+|could\\s+you\\s+|go\\s+ahead\\s+and\\s+)?(?:run|execute|exec)\\s+(?:the\\s+)?(?:command\\s+|cmd\\s+)?(.+?)\\s*(?:for\\s+me)?\\s*[?.!]*$",
            RegexOption.IGNORE_CASE
        ).find(t) ?: return null
        return accept(m.groupValues[1])
    }

    private fun resolveIn(workspaceDir: File?, path: String): File {
        val f = File(path)
        return if (f.isAbsolute || workspaceDir == null) f else File(workspaceDir, path)
    }

    /** Picks a workspace sub-directory explicitly mentioned by the user (else the workspace root). */
    fun extractListPath(text: String, workspaceDir: File?): String {
        if (workspaceDir == null) return ""
        val low = text.lowercase()
        val dirs = workspaceDir.listFiles()?.filter { it.isDirectory && !it.name.startsWith(".") }.orEmpty()
        for (d in dirs.sortedByDescending { it.name.length }) {
            val n = d.name.lowercase()
            if (n.length >= 2 && Regex("(?:^|[\\s/'\"`])" + Regex.escape(n) + "(?:$|[\\s/?.!,'\"`])").containsMatchIn(low)) {
                return d.name
            }
        }
        return ""
    }

    /**
     * Returns a tool action whose arguments are already fully determined by the user's words, so it
     * can run immediately without a slow (and error-prone) tool-selection generation round.
     */
    fun directActionFor(plan: IntentPlan, cleanUserText: String, workspaceDir: File?): DirectAction? {
        return when (plan.kind) {
            IntentKind.VERIFY_OR_RUN_ACTIVE -> {
                val path = plan.activeFile ?: return null
                val f = resolveIn(workspaceDir, path)
                if (!f.isFile) return null
                val body = try { f.readText(Charsets.UTF_8) } catch (_: Exception) { return null }
                if (!isSafeToAutoVerify(path, body) || scriptUsesInteractiveStdin(path, body)) return null
                DirectAction(
                    tool = "run_command",
                    args = JSONObject().put("command", runCommandForFile(path)),
                    deterministicReply = true,
                    fixOnFailure = true
                )
            }
            IntentKind.INSPECT_FILE -> {
                val path = plan.activeFile ?: return null
                if (!resolveIn(workspaceDir, path).isFile) return null
                DirectAction("read_file", JSONObject().put("path", path), deterministicReply = true)
            }
            IntentKind.DEVICE_INFO -> DirectAction("device_info", JSONObject(), deterministicReply = true)
            IntentKind.LIST_OR_SEARCH_WORKSPACE -> {
                if (!plan.initialPrefill.contains("\"list_dir\"")) return null
                DirectAction("list_dir", JSONObject().put("path", extractListPath(cleanUserText, workspaceDir)), deterministicReply = true)
            }
            IntentKind.RUN_SHELL_COMMAND -> {
                val cmd = extractShellCommand(cleanUserText) ?: extractPurePipInstallCommand(cleanUserText) ?: return null
                DirectAction("run_command", JSONObject().put("command", cmd), deterministicReply = true)
            }
            else -> null
        }
    }

    /** Strips the harness's `Exit code 0` / `Command failed (exit code N):` header from subprocess output. */
    fun commandOutputBody(output: String): String {
        val o = output.replace("\r\n", "\n")
        val body = when {
            o.startsWith("Exit code 0") -> o.substringAfter("\n", "")
            o.startsWith("Command failed") || o.startsWith("Command timed out") || o.startsWith("Python subprocess reported") ->
                o.substringAfter("\n", "")
            else -> o
        }.trimEnd()
        return if (body == "(no output)") "" else body
    }

    private fun humanSize(bytes: Long): String = when {
        bytes < 1024L -> "$bytes B"
        bytes < 1024L * 1024L -> String.format(java.util.Locale.US, "%.1f KB", bytes / 1024.0)
        else -> String.format(java.util.Locale.US, "%.1f MB", bytes / (1024.0 * 1024.0))
    }

    private fun codeFenceLang(path: String): String = when (path.substringAfterLast('.', "").lowercase()) {
        "py" -> "python"
        "sh", "bash", "zsh" -> "bash"
        "js" -> "javascript"
        "ts" -> "typescript"
        "kt" -> "kotlin"
        "json" -> "json"
        "md" -> "markdown"
        "html" -> "html"
        "css" -> "css"
        "yml", "yaml" -> "yaml"
        "toml" -> "toml"
        "sql" -> "sql"
        else -> "text"
    }

    private fun fenced(body: String, lang: String = "text", maxChars: Int = 3000): String {
        val clipped = if (body.length > maxChars) body.take(maxChars).trimEnd() + "\n… (truncated)" else body
        return "```$lang\n${clipped.trimEnd()}\n```"
    }

    /** Formats an accurate, model-free reply for a direct tool action using the tool's real output. */
    fun formatDirectReply(tool: String, args: JSONObject, ok: Boolean, output: String, kind: IntentKind): String {
        return when (tool) {
            "run_command" -> {
                val cmd = args.optString("command").trim()
                val body = commandOutputBody(output)
                if (ok) {
                    val lead = if (kind == IntentKind.VERIFY_OR_RUN_ACTIVE) {
                        "Yes — `$cmd` runs cleanly (exit code 0)."
                    } else {
                        "Ran `$cmd` (exit code 0)."
                    }
                    if (body.isBlank()) "$lead It didn't print any output." else "$lead Output:\n\n${fenced(body)}"
                } else {
                    val code = Regex("exit code (-?\\d+)").find(output)?.groupValues?.get(1)
                    val lead = when {
                        output.startsWith("Command timed out") -> "`$cmd` timed out."
                        output.startsWith("Command cancelled") -> "`$cmd` was cancelled."
                        code != null -> "`$cmd` failed (exit code $code)."
                        else -> "`$cmd` failed."
                    }
                    lead + if (body.isNotBlank()) "\n\n${fenced(body)}" else ""
                }
            }
            "list_dir" -> {
                if (!ok) return "I couldn't list that folder: ${output.lineSequence().firstOrNull().orEmpty()}"
                val lines = output.lines()
                val dirLabel = args.optString("path").ifBlank { "workspace" }
                val entries = lines.drop(1).map { it.trim() }.filter { it.isNotBlank() && it != "(empty)" }
                if (entries.isEmpty()) return "The `$dirLabel` folder is empty."
                val bullets = entries.take(60).map { e ->
                    val m = Regex("^(.*) \\((\\[DIR\\]|(\\d+) B)\\)$").find(e)
                    if (m == null) {
                        "- `$e`"
                    } else if (m.groupValues[2] == "[DIR]") {
                        "- `${m.groupValues[1]}/`"
                    } else {
                        "- `${m.groupValues[1]}` — ${humanSize(m.groupValues[3].toLongOrNull() ?: 0L)}"
                    }
                }
                val more = if (entries.size > 60) "\n- … and ${entries.size - 60} more" else ""
                "Here's what's in `$dirLabel` (${entries.size} item${if (entries.size == 1) "" else "s"}):\n\n${bullets.joinToString("\n")}$more"
            }
            "read_file" -> {
                val path = args.optString("path")
                if (!ok) return "I couldn't open `$path`: ${output.lineSequence().firstOrNull().orEmpty()}"
                val n = output.trimEnd().lines().size
                "Here's `$path` ($n line${if (n == 1) "" else "s"}):\n\n${fenced(output, codeFenceLang(path), 4000)}"
            }
            "device_info" -> {
                if (!ok) return "I couldn't read device status: $output"
                "Here's the current device status:\n\n" + output.lines().filter { it.isNotBlank() }.joinToString("\n") { "- $it" }
            }
            else -> output
        }
    }

    private fun definedNames(path: String, body: String): List<String> {
        val low = path.lowercase()
        val rx = when {
            low.endsWith(".py") -> Regex("(?m)^\\s*(?:async\\s+)?(?:def|class)\\s+([A-Za-z_][A-Za-z0-9_]*)")
            low.endsWith(".sh") || low.endsWith(".bash") -> Regex("(?m)^\\s*(?:function\\s+)?([A-Za-z_][A-Za-z0-9_]*)\\s*\\(\\)\\s*\\{")
            else -> return emptyList()
        }
        return rx.findAll(body).map { it.groupValues[1] }.distinct().take(4).toList()
    }

    /**
     * Builds a factual end-of-turn summary strictly from executed tool results (what was written,
     * what ran, real exit status and output). Used for code flows and as a fallback whenever the
     * model's own summary is an echo, hallucinated, or ungrounded.
     */
    fun buildGroundedSummary(
        toolsLog: JSONArray,
        workspaceDir: File?,
        isModify: Boolean,
        replanNotes: List<String> = emptyList()
    ): String {
        data class T(val idx: Int, val name: String, val args: JSONObject, val ok: Boolean, val output: String)
        val tools = (0 until toolsLog.length()).mapNotNull { i ->
            val o = toolsLog.optJSONObject(i) ?: return@mapNotNull null
            T(i, o.optString("name"), o.optJSONObject("args") ?: JSONObject(), o.optString("status") != "error", o.optString("output"))
        }.filter { it.name != "update_plan" }
        if (tools.isEmpty()) return ""

        val writes = tools.filter { it.name == "write_file" || it.name == "edit_file" }
        val runs = tools.filter { it.name == "run_command" || it.name == "run_python" }
        val lastGoodWrite = writes.lastOrNull { it.ok }
        val replanSuffix = if (replanNotes.isNotEmpty()) "\n\n*(Adapted strategy: ${replanNotes.last()})*" else ""

        if (lastGoodWrite != null) {
            val path = lastGoodWrite.args.optString("path")
            val f = resolveIn(workspaceDir, path)
            val body = try { if (f.isFile) f.readText(Charsets.UTF_8) else lastGoodWrite.args.optString("content") } catch (_: Exception) { "" }
            val lineCount = body.trimEnd().lines().size
            val verb = if (isModify || lastGoodWrite.name == "edit_file") "Updated" else "Created"
            val names = definedNames(path, body)
            val hadFailure = tools.any { !it.ok && it.idx < lastGoodWrite.idx }
            val sb = StringBuilder()
            sb.append(verb).append(" `").append(path).append("` (").append(lineCount).append(" line").append(if (lineCount == 1) "" else "s").append(")")
            if (names.isNotEmpty()) sb.append(" with ").append(names.joinToString(", ") { "`$it`" })
            val runAfter = runs.lastOrNull { it.idx > lastGoodWrite.idx }
            if (runAfter != null) {
                val cmd = if (runAfter.name == "run_python") "python" else runAfter.args.optString("command")
                val outBody = commandOutputBody(runAfter.output)
                if (runAfter.ok) {
                    sb.append(" and verified it runs with `").append(cmd).append("`")
                    if (hadFailure) sb.append(" after fixing an error")
                    sb.append(".")
                    if (outBody.isNotBlank()) sb.append(" Output:\n\n").append(fenced(outBody)) else sb.append(" It ran without printing output.")
                } else {
                    sb.append(", but `").append(cmd).append("` still fails:")
                    if (outBody.isNotBlank()) sb.append("\n\n").append(fenced(outBody))
                }
            } else if (isRunnableScript(path)) {
                if (!isSafeToAutoVerify(path, body)) {
                    sb.append(" (syntax verified; live run skipped for long-running or blocking script — run with `").append(runCommandForFile(path)).append("`).")
                } else {
                    sb.append(". Run it with `").append(runCommandForFile(path)).append("`.")
                }
            } else {
                sb.append(".")
            }
            return sb.toString() + replanSuffix
        }

        if (writes.isNotEmpty()) {
            val w = writes.last()
            return "I couldn't save `${w.args.optString("path")}`:\n\n${fenced(w.output.take(1200))}$replanSuffix"
        }

        val lastRun = runs.lastOrNull()
        if (lastRun != null && tools.size == 1) {
            val cmdArgs = JSONObject().put("command", lastRun.args.optString("command").ifBlank { if (lastRun.name == "run_python") "python" else lastRun.name })
            return formatDirectReply("run_command", cmdArgs, lastRun.ok, lastRun.output, IntentKind.RUN_SHELL_COMMAND) + replanSuffix
        }

        val pipInstalled = if (lastRun != null) {
            runs.filter { it.ok && it.idx < lastRun.idx && it.name == "run_command" }
                .flatMap { r ->
                    val cmd = r.args.optString("command").trim()
                    val m = Regex("(?:^|\\s)pip3?\\s+install\\s+(.+)$", RegexOption.IGNORE_CASE).find(cmd)
                    if (m != null) {
                        m.groupValues[1].trim().split(Regex("\\s+")).filter { tok -> tok.isNotBlank() && !tok.startsWith("-") }
                    } else {
                        emptyList()
                    }
                }
                .distinct()
        } else {
            emptyList()
        }
        if (lastRun != null && tools.last() == lastRun && pipInstalled.isNotEmpty() && tools.all { it.name == "run_command" || it.name == "run_python" }) {
            val outBody = commandOutputBody(lastRun.output)
            val runnerLabel = if (lastRun.name == "run_python") "Python" else "`${lastRun.args.optString("command").trim()}`"
            val pkgStr = pipInstalled.joinToString(", ") { "`$it`" }
            return if (lastRun.ok) {
                val lead = "Installed $pkgStr via `pip` and ran $runnerLabel."
                (if (outBody.isBlank()) "$lead It ran without printing output." else "$lead Output:\n\n${fenced(outBody)}") + replanSuffix
            } else {
                val lead = "Installed $pkgStr via `pip`, but running $runnerLabel failed."
                (if (outBody.isBlank()) lead else "$lead\n\n${fenced(outBody)}") + replanSuffix
            }
        }

        return buildCleanToolFallback(toolsLog) + replanSuffix
    }

    /**
     * Jargon-free last-resort fallback summary when tool execution ends without a model-authored
     * final response. Never dumps raw shell commands, file paths, exit codes, or `/bin/sh:` stderr
     * lines into chat (those remain inspectable in the collapsible command accordion).
     */
    fun buildCleanToolFallback(toolsLog: JSONArray): String {
        var okCount = 0
        var failCount = 0
        val writtenFiles = mutableListOf<String>()
        for (i in 0 until toolsLog.length()) {
            val o = toolsLog.optJSONObject(i) ?: continue
            val name = o.optString("name")
            if (name in setOf("update_plan", "update_steps", "update_focus")) continue
            val ok = o.optString("status") != "error"
            if (ok) {
                okCount++
                if (name == "write_file" || name == "edit_file") {
                    val p = o.optJSONObject("args")?.optString("path").orEmpty().trim()
                    if (p.isNotBlank() && p !in writtenFiles) writtenFiles.add(p)
                }
            } else {
                failCount++
            }
        }
        if (okCount == 0 && failCount == 0) return ""
        return when {
            failCount > 0 && okCount == 0 ->
                "I couldn't complete that because the required tool step failed. Check the command details above or let me know how you'd like to proceed."
            failCount > 0 && writtenFiles.isNotEmpty() ->
                "Updated ${writtenFiles.joinToString(", ") { "`$it`" }}, though a follow-up step failed before everything could finish. Check the command details above or let me know how you'd like to proceed."
            failCount > 0 ->
                "Some steps completed, but a later step hit an error before I could finish. Check the command details above or tell me how you'd like to continue."
            writtenFiles.isNotEmpty() ->
                "Finished updating ${writtenFiles.joinToString(", ") { "`$it`" }}."
            else ->
                "Finished running the requested steps."
        }
    }

    /**
     * Validates a model-written final answer against what actually happened this turn: rejects echoes
     * of earlier answers and claims about files/commands that were never touched.
     */
    fun isGroundedFinalReply(reply: String, userText: String, lastAssistantText: String?, toolsLog: JSONArray): Boolean {
        if (reply.isBlank()) return false
        if (isDegenerateEchoReply(reply, userText, lastAssistantText)) return false
        if (toolsLog.length() == 0) return true
        val touched = StringBuilder()
        for (i in 0 until toolsLog.length()) {
            val o = toolsLog.optJSONObject(i) ?: continue
            touched.append(' ').append(o.optJSONObject("args")?.toString().orEmpty())
            touched.append(' ').append(o.optString("output").take(1500))
        }
        val touchedStr = touched.toString()
        val mentionedFiles = WORKSPACE_FILE_REGEX.findAll(reply).map { it.groupValues[1] }.toSet()
        if (mentionedFiles.any { !touchedStr.contains(it) } && claimsUnexecutedAction(reply)) return false
        return true
    }

    /**
     * Detects when a 4B model claims it created, modified, fixed, or verified code/files
     * without actually calling any tool during the turn.
     */
    fun claimsUnexecutedAction(reply: String): Boolean {
        return Regex(
            "\\b(?:I(?:'ve|\\s+have|'ll|\\s+will|\\s+just)\\s+(?:added|add|created|create|written|write|wrote|edited|edit|updated|update|modified|modify|saved|save|made|make|deleted|delete|ran|run|executed|execute|tested|test|verified|verify|installed|install|checked|check|listed|list|fixed|fix|built|build|rewrote|rewrite)|(?:the\\s+(?:file|script|code)\\s+(?:has\\s+been|was)\\s+(?:created|updated|modified|saved|fixed|tested|verified)))\\b",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(reply)
    }

    /**
     * Builds a compact grounded workspace snapshot for the current user turn (injected AFTER cached
     * history so KV-cache prefix reuse stays intact!).
     */
    fun buildWorkspaceContextBlock(
        workspaceDir: File?,
        activeFile: String?,
        includeListing: Boolean,
        includeActiveFileContent: Boolean
    ): String {
        if (workspaceDir == null || !workspaceDir.exists()) return ""
        val sb = StringBuilder()

        if (includeListing) {
            val entries = workspaceDir.listFiles()
                ?.filter { !it.name.startsWith(".") && it.name !in setOf("__pycache__", "models") }
                ?.sortedByDescending { it.lastModified() }
                ?.take(10)
                .orEmpty()
            if (entries.isNotEmpty()) {
                val summary = entries.joinToString(", ") { f ->
                    if (f.isDirectory) "${f.name}/" else "${f.name} (${f.length()} B)"
                }
                sb.append("[Workspace files: ").append(summary).append("]\n")
            }
        }

        if (includeActiveFileContent && !activeFile.isNullOrBlank()) {
            val f = File(activeFile).let { if (it.isAbsolute) it else File(workspaceDir, activeFile) }
            if (f.exists() && f.isFile && f.length() in 1L..2400L) {
                try {
                    val text = f.readText(Charsets.UTF_8)
                    sb.append("[Active file: ").append(activeFile).append(" (").append(text.lines().size).append(" lines)]\n")
                    sb.append(text.trimEnd()).append("\n")
                    sb.append("[/Active file]\n")
                } catch (_: Exception) {}
            }
        }
        return sb.toString()
    }

    // ------------------------------------------------------------------------------------------
    // Systematic 5-Stage Atmosphere Problem-Solving Architecture (Stages 1, 2, 4, 5)
    // ------------------------------------------------------------------------------------------

    enum class SolveDepth {
        INSTANT,
        DIRECT_TOOL,
        STANDARD,
        DEEP_SYSTEMATIC
    }

    fun classifySolveDepth(plan: IntentPlan, cleanUserText: String, hasDirectAction: Boolean): SolveDepth {
        if (!plan.needsTools) return SolveDepth.INSTANT
        if (hasDirectAction) return SolveDepth.DIRECT_TOOL
        val deepKinds = setOf(
            IntentKind.CREATE_OR_BUILD_CODE,
            IntentKind.MODIFY_ACTIVE_CODE,
            IntentKind.GENERAL_AGENTIC
        )
        if (plan.kind in deepKinds) {
            val distinctFiles = WORKSPACE_FILE_REGEX.findAll(cleanUserText)
                .map { it.groupValues[1].lowercase() }
                .distinct()
                .count()
            val architecturalCue = Regex(
                "\\b(unit\\s+tests?|test\\s+suite|pytest|unittest|sqlite|database|cli\\s+app|multi[- ]?step|end[- ]?to[- ]?end|refactor|architecture|module|class\\s+and|with\\s+tests?|subcommands?|crud|api\\s+and)\\b",
                RegexOption.IGNORE_CASE
            ).containsMatchIn(cleanUserText)
            val wordCount = cleanUserText.trim().split(Regex("\\s+")).count { it.isNotBlank() }
            if (distinctFiles >= 2 || architecturalCue || wordCount >= 22) {
                return SolveDepth.DEEP_SYSTEMATIC
            }
        }
        return SolveDepth.STANDARD
    }

    /** Asks one concise disambiguation question when an unqualified mutation hits 2+ matching workspace files. */
    fun checkWorkspaceAmbiguity(
        cleanUserText: String,
        explicitFile: String?,
        recentConvFile: String?,
        workspaceDir: File?
    ): String? {
        if (explicitFile != null || recentConvFile != null) return null
        if (workspaceDir == null || !workspaceDir.exists() || !workspaceDir.isDirectory) return null
        val m = Regex(
            "^\\s*(?:please\\s+|can\\s+you\\s+|could\\s+you\\s+)?(delete|remove|wipe|overwrite|reset|fix|edit|update|modify|refactor)\\s+(?:the|my)\\s+(script|file|python\\s+file|bash\\s+script|config(?:\\s+file)?)\\s*[?.!]*$",
            RegexOption.IGNORE_CASE
        ).find(cleanUserText) ?: return null
        val verb = m.groupValues[1].lowercase()
        val noun = m.groupValues[2].lowercase()
        val systemFiles = setOf("agy_conversations.json", "agy_users.json", "agy_node_id.txt")
        val allUserFiles = workspaceDir.listFiles()
            ?.filter { f -> f.isFile && !f.name.startsWith(".") && f.name.lowercase() !in systemFiles }
            ?.sortedByDescending { it.lastModified() }
            .orEmpty()
        val candidates = when {
            noun.contains("python") -> allUserFiles.filter { it.name.endsWith(".py", ignoreCase = true) }
            noun.contains("bash") -> allUserFiles.filter { it.name.endsWith(".sh", ignoreCase = true) || it.name.endsWith(".bash", ignoreCase = true) }
            noun.contains("script") -> allUserFiles.filter { isRunnableScript(it.name) }
            noun.contains("config") -> allUserFiles.filter {
                val ext = it.name.substringAfterLast('.', "").lowercase()
                ext in setOf("json", "yaml", "yml", "toml", "ini")
            }
            else -> allUserFiles
        }.map { it.name }
        if (candidates.size < 2) return null
        val listStr = candidates.take(4).joinToString(", ") { "`$it`" }
        return "I found multiple matching files in your workspace ($listStr) — which one would you like me to $verb?"
    }

    data class StructuredPlan(
        val steps: List<String>,
        val targetFiles: List<String>,
        val verifyCommand: String?,
        val replanTriggers: List<String>
    )

    fun buildPlannerPrompt(userGoal: String, exploreSummary: String = ""): String = buildString {
        append("Write a concise <plan> before executing any tools for this goal:\n")
        append(userGoal.trim().take(400))
        if (exploreSummary.isNotBlank()) {
            append("\n\nEnvironment:\n").append(exploreSummary.trim().take(500))
        }
        append("\n\nFormat strictly inside <plan>...</plan>:\n")
        append("1. <short imperative step>\n2. <short imperative step>\n3. <verify step>\n")
        append("Verify: <exact command or test>\n")
        append("Re-plan if: <condition meaning assumption failed>")
    }

    fun parseStructuredPlan(raw: String): StructuredPlan? {
        val inner = Regex("(?is)<plan>([\\s\\S]*?)(?:</plan>|$)").find(raw)?.groupValues?.get(1) ?: raw
        val steps = mutableListOf<String>()
        var verifyCmd: String? = null
        val replanTriggers = mutableListOf<String>()
        for (rawLine in inner.lines()) {
            val s = rawLine.trim()
            if (s.isBlank() || s.startsWith("<")) continue
            when {
                s.startsWith("Verify:", ignoreCase = true) -> {
                    verifyCmd = s.substringAfter(':').trim().removeSurrounding("`").ifBlank { null }
                }
                s.startsWith("Re-plan if:", ignoreCase = true) || s.startsWith("Replan if:", ignoreCase = true) -> {
                    s.substringAfter(':').trim().takeIf { it.isNotBlank() }?.let { replanTriggers.add(it) }
                }
                else -> {
                    val stepMatch = Regex("^(?:\\d+[.)]|[-*•])\\s+(.+)$").find(s)
                    val clean = (stepMatch?.groupValues?.get(1) ?: if (steps.isEmpty()) "" else s)
                        .trim()
                        .removeSurrounding("`")
                    if (clean.length in 3..80 && !clean.startsWith("Format strictly", ignoreCase = true)) {
                        steps.add(clean)
                    }
                }
            }
        }
        if (steps.size < 2) return null
        val targetFiles = WORKSPACE_FILE_REGEX.findAll(inner).map { it.groupValues[1] }.distinct().toList()
        return StructuredPlan(
            steps = steps.take(6),
            targetFiles = targetFiles,
            verifyCommand = verifyCmd,
            replanTriggers = replanTriggers.take(3)
        )
    }

    /** Context-isolates large tool outputs (web, search, reads) so head, error/match lines, and tail survive compaction. */
    fun compactToolObservation(toolName: String, output: String, maxChars: Int = 1800): String {
        val clean = output.replace("\r\n", "\n")
        if (clean.length <= maxChars) return clean
        val headBudget = (maxChars * 3) / 5
        val tailBudget = maxChars / 4
        val head = clean.take(headBudget).trimEnd()
        val tail = clean.takeLast(tailBudget).trimStart()
        val middle = clean.substring(head.length, (clean.length - tail.length).coerceAtLeast(head.length))
        val signalRx = Regex("(?:Error|Exception|Traceback|FAILED|SyntaxError|AssertionError|Exit code|line \\d+|ModuleNotFoundError)", RegexOption.IGNORE_CASE)
        val signalLines = middle.lines()
            .filter { signalRx.containsMatchIn(it) }
            .take(5)
            .joinToString("\n") { it.take(140) }
        val omitted = (clean.length - head.length - tail.length).coerceAtLeast(0)
        return buildString {
            append(head)
            append("\n\n[... compacted ").append(omitted).append(" chars of ").append(toolName).append(" output ...]\n")
            if (signalLines.isNotBlank()) {
                append(signalLines).append("\n...\n")
            }
            append(tail)
        }
    }

    enum class FailureKind {
        SYNTAX_ERROR,
        MISSING_MODULE,
        MISSING_CLI,
        WRONG_API_SIGNATURE,
        ANDROID_SANDBOX_PATH,
        INTERACTIVE_EOF,
        ASSERTION_OR_LOGIC,
        EMPTY_OUTPUT_UNINVOKED,
        UNKNOWN
    }

    data class FailureDiagnosis(
        val kind: FailureKind,
        val summary: String,
        val repairGuidance: String,
        val shouldEscalateReplan: Boolean
    )

    fun diagnoseFailure(toolName: String, args: JSONObject, output: String, attemptCount: Int): FailureDiagnosis {
        val low = output.lowercase()
        val cmd = args.optString("command").trim()
        val path = args.optString("path").trim()
        val targetLabel = path.ifBlank { cmd.ifBlank { toolName } }
        val lastErrLine = output.replace("\r\n", "\n").lines()
            .map { it.trim() }
            .lastOrNull { Regex("(?:Error|Exception|error:|FAILED|denied|not found)", RegexOption.IGNORE_CASE).containsMatchIn(it) }
            .orEmpty()
            .take(140)

        val (kind, summary, guidance) = when {
            Regex("SyntaxError|IndentationError|TabError|syntax error", RegexOption.IGNORE_CASE).containsMatchIn(output) -> Triple(
                FailureKind.SYNTAX_ERROR,
                "Syntax/indentation error in $targetLabel",
                "Fix the exact syntax line shown above${if (lastErrLine.isNotBlank()) " ($lastErrLine)" else ""} using 4-space Python indentation."
            )
            missingModuleFromError(output) != null -> {
                val mod = missingModuleFromError(output)!!
                val pipPkg = DependencyAndLearningHarness.resolvePipPackageName(pipNameFor(mod))
                Triple(
                    FailureKind.MISSING_MODULE,
                    "Missing Python module `$mod`",
                    "Install it with `install_tool(name=\"$pipPkg\", kind=\"pip\")` (or switch to Python stdlib${stdlibAlternativeFor(mod)?.let { ": $it" } ?: ""}). If it's a large package or needs user preference, ask via `ask_user`."
                )
            }
            low.contains("command not found") || low.contains(": not found") || low.contains("exit code 127") -> {
                val missingBin = Regex("(?:sh|bash)[^:]*:\\s*(?:line\\s+\\d+:\\s*)?([A-Za-z0-9_.+-]+):\\s*(?:command\\s+)?not found", RegexOption.IGNORE_CASE)
                    .find(output)?.groupValues?.get(1)
                    ?: cmd.substringBefore(' ').substringAfterLast('/').takeIf { it.matches(Regex("[A-Za-z0-9_.+-]+")) }
                    ?: ""
                val archPkg = if (missingBin.isNotBlank()) DependencyAndLearningHarness.resolveArchPackageName(missingBin) else ""
                val installHint = if (archPkg.isNotBlank()) {
                    if (DependencyAndLearningHarness.isLargeDownload(missingBin)) {
                        "Ask the user via `ask_user` whether to install `$archPkg` (large download) or use Python/bash, OR call `install_tool(name=\"$archPkg\", kind=\"pkg\")` if already approved."
                    } else {
                        "Install `$archPkg` with `install_tool(name=\"$archPkg\", kind=\"pkg\")` (or `pkg install $archPkg`), or ask the user via `ask_user` if unsure."
                    }
                } else {
                    "Install the missing tool via `install_tool(name=\"...\", kind=\"pkg\")`, or ask the user via `ask_user` if you need guidance or approval."
                }
                Triple(
                    FailureKind.MISSING_CLI,
                    "CLI binary unavailable on PATH (${missingBin.ifBlank { targetLabel }})",
                    installHint
                )
            }
            Regex("AttributeError|TypeError:.*(?:unexpected keyword|positional argument|required|takes \\d+)", RegexOption.IGNORE_CASE).containsMatchIn(output) -> Triple(
                FailureKind.WRONG_API_SIGNATURE,
                "Wrong function/argument API (${lastErrLine.ifBlank { "TypeError/AttributeError" }})",
                "Use the exact callable name and parameter signature from the Module API hint instead of guessing."
            )
            low.contains("read-only file system") || low.contains("permission denied") || low.contains("operation not permitted") -> Triple(
                FailureKind.ANDROID_SANDBOX_PATH,
                "Android sandbox permission/noexec restriction",
                "Write only using relative filenames inside the workspace directory, and run scripts via `python3 file.py` or `bash file.sh` rather than direct `./file`."
            )
            low.contains("eoferror") -> Triple(
                FailureKind.INTERACTIVE_EOF,
                "Script blocked/failed reading closed stdin (EOFError)",
                "Pipe sample input (e.g. `printf 'sample\\n' | ...`) or guard `input()` with `try/except EOFError` / CLI args."
            )
            Regex("AssertionError|FAILED \\((?:failures|errors)=|Traceback", RegexOption.IGNORE_CASE).containsMatchIn(output) -> Triple(
                FailureKind.ASSERTION_OR_LOGIC,
                lastErrLine.ifBlank { "Runtime/test assertion failure in $targetLabel" },
                "Trace why `$targetLabel` raised ${lastErrLine.ifBlank { "that error" }} and correct the logic or edge-case handling."
            )
            else -> Triple(
                FailureKind.UNKNOWN,
                lastErrLine.ifBlank { "Execution failed for $targetLabel" },
                "Inspect the full command output and address the root cause cleanly."
            )
        }
        val escalate = attemptCount >= 2
        return FailureDiagnosis(
            kind = kind,
            summary = summary,
            repairGuidance = guidance,
            shouldEscalateReplan = escalate
        )
    }

    /**
     * Appends `if __name__ == "__main__": <entry>()` when a runnable Python file defines a single
     * zero-arg function (or `main()`) but has no top-level call, so executing it actually produces output.
     */
    fun repairUninvokedPythonEntry(code: String): String? {
        if (code.contains("if __name__")) return null
        val norm = code.replace("\r\n", "\n")
        val hasTopLevelCall = norm.lines().any { ln ->
            ln.isNotEmpty() && !ln.first().isWhitespace() &&
                !ln.startsWith("#") && !ln.startsWith("import ") && !ln.startsWith("from ") &&
                !ln.startsWith("def ") && !ln.startsWith("async def ") &&
                !ln.startsWith("class ") && !ln.startsWith("@") &&
                Regex("[A-Za-z_]\\w*\\s*\\(").containsMatchIn(ln)
        }
        if (hasTopLevelCall) return null
        val zeroArgDefs = Regex("(?m)^def\\s+([A-Za-z_]\\w*)\\s*\\(\\s*\\)\\s*(?:->[^:\\n]+)?:")
            .findAll(norm)
            .map { it.groupValues[1] }
            .filter { !it.startsWith("test_") }
            .toList()
        val entry = zeroArgDefs.firstOrNull { it == "main" }
            ?: if (zeroArgDefs.size == 1) zeroArgDefs.first() else return null
        return norm.trimEnd() + "\n\nif __name__ == \"__main__\":\n    $entry()\n"
    }

    /** Extracts relevant environment learnings from `.agents/learned_memory.json` for Stage 1 Explore. */
    fun formatLearnedMemoryHints(cleanUserText: String, memoryJson: JSONObject?): List<String> {
        if (memoryJson == null) return emptyList()
        val low = cleanUserText.lowercase()
        val reqMods = requestedPythonModules(cleanUserText).map { it.lowercase() }.toSet()
        val out = mutableListOf<String>()
        val apis = memoryJson.optJSONObject("moduleApis")
        if (apis != null) {
            val keys = apis.keys()
            while (keys.hasNext()) {
                val pkg = keys.next()
                val pl = pkg.lowercase()
                if (pl in reqMods || Regex("\\b" + Regex.escape(pl) + "\\b").containsMatchIn(low)) {
                    val sig = apis.optString(pkg).trim()
                    if (sig.isNotBlank()) out.add("Learned API — $pkg: $sig")
                }
            }
        }
        val fallbacks = memoryJson.optJSONObject("stdlibFallbacks")
        if (fallbacks != null) {
            val keys = fallbacks.keys()
            while (keys.hasNext()) {
                val pkg = keys.next()
                val pl = pkg.lowercase()
                if (pl in reqMods || Regex("\\b" + Regex.escape(pl) + "\\b").containsMatchIn(low)) {
                    val alt = fallbacks.optString(pkg).trim()
                    if (alt.isNotBlank()) out.add("Learned Android fallback — $pkg -> $alt")
                }
            }
        }
        return out.distinct().take(4)
    }
}
