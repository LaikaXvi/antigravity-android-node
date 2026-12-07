package com.laikaxvi.antigravitynode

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
        "\\b(file|files|read|write|edit|code|run|runs|running|work|works|working|python|bash|sh|shell|cmd|command|skill|skills|proposal|propose|learn|workspace|folder|dir|directory|search|list|create|make|build|fix|broken|bug|error|crash|crashes|script|agent\\.md|tool|tools|check|show|open|delete|remove|rename|move|save|note|find|test|debug|git|install|pip|ls|cat|mkdir|grep|execute|do\\s+it|go\\s+ahead|try\\s+it|pwd|cwd|uname|whoami|hostname|df|free|ps|env|print|path|tree|head|tail|wc|curl|ping|ip|apk|gguf|web|google|internet|online|website|url|http|https|news|weather|latest|current|today|price|look\\s+up|lookup|fetch|browse|research|add|update|change|modify|improve|refactor|clean\\s+up|handle|support|convert|calculate|parse|scrape|track|generate|program|app|cli|function|method|class|loop|input|output)\\b",
        RegexOption.IGNORE_CASE
    )

    fun extractExplicitFilename(text: String): String? {
        return WORKSPACE_FILE_REGEX.findAll(text)
            .map { it.groupValues[1] }
            .firstOrNull { !it.startsWith("http", ignoreCase = true) }
    }

    fun findActiveWorkspaceFile(
        cleanUserText: String,
        priorMessages: JSONArray?,
        workspaceDir: File?
    ): String? {
        // 1. Explicitly named file in the current message
        extractExplicitFilename(cleanUserText)?.let { return it }

        // 2. Most recently touched file in recent conversation history (tools first, then message text)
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

    fun promptNeedsTools(prompt: String, priorMessages: JSONArray? = null, activeFile: String? = null): Boolean {
        val clean = prompt.substringAfterLast("[User message]\n")
            .replace(Regex("^\\[From [^\\]]+\\]:\\s*"), "")
            .trim()
        if (PURE_CHAT_REGEX.matches(clean)) return false
        if (TOOL_WORD_REGEX.containsMatchIn(clean)) return true
        if (EVERYDAY_BUILD_PHRASE_REGEX.containsMatchIn(clean) || EVERYDAY_NEED_CODE_REGEX.containsMatchIn(clean)) return true
        if (!activeFile.isNullOrBlank() && hasConversationalBackReference(clean)) return true
        if (priorMessages != null) {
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

        // 0. Fast-path pure chat greetings & acknowledgements
        if (PURE_CHAT_REGEX.matches(t)) {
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

        val isRuntimeCapabilityQuestion = Regex(
            "^\\s*(?:can|could|do|are|is|will|would)\\s+(?:you|we|this\\s+(?:device|app|node))\\b",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(t) &&
            !Regex("\\b(check\\s+if|verify|test\\s+if|run\\s+[a-z0-9_./-]+\\s+[-\\w]|execute\\s+[a-z0-9_./-]+\\s+[-\\w])\\b", RegexOption.IGNORE_CASE).containsMatchIn(t) &&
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

        if (wantsVerifyOrRunActive && activeFile != null) {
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
        val targetFileSize = if (targetFileExistsOnDisk && workspaceDir != null && targetForModify != null) File(workspaceDir, targetForModify).length() else 0L

        if (wantsLanguageSwitch && activeFile != null) {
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
        if (Regex("\\blist_dir\\b|\\b(list|show|see|check|what(?:'s|\\s+is|\\s+are)\\s+(?:in|inside|files?))\\b[^?!\\n]{0,40}\\b(files?|dir|directory|folder|workspace)\\b", RegexOption.IGNORE_CASE).containsMatchIn(t) &&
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

        // 11. Inline Python execution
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

        // 12. Shell / Bash / Pip / CLI command
        if (Regex(
                "\\brun_command\\b|\\b(run|execute|exec|bash|shell|terminal|command|cmd|pwd|ls|uname|whoami|df|free|ps|env|uptime|date|echo|delete|remove|rm|mkdir|pip|install|python3?|cpu|ip|network)\\b|\\b(print|show|get|what(?:'s|\\s+is))\\b[^?!\\n]{0,30}\\b(current\\s+working\\s+directory|working\\s+directory|cwd|path)\\b",
                RegexOption.IGNORE_CASE
            ).containsMatchIn(t)
        ) {
            return IntentPlan(
                kind = IntentKind.RUN_SHELL_COMMAND,
                activeFile = activeFile,
                needsTools = true,
                forceInitialPrefill = true,
                initialPrefill = "<tool_call>{\"name\":\"run_command\",\"arguments\":{\"command\":\"",
                initialPlanSteps = emptyList(),
                taskGuidance = "",
                preferAutoVerifyWrite = false,
                includeActiveFileContent = !activeFile.isNullOrBlank() && hasBackRef,
                includeWorkspaceListing = false
            )
        }

        // 13. Fallback: general conversational turn (tools enabled if workspace/code/follow-up context exists)
        val needs = promptNeedsTools(t, priorMessages, activeFile)
        val looksLikeCodeFollowup = needs && !activeFile.isNullOrBlank() && (hasBackRef || priorHadCodeOrTools)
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
            includeWorkspaceListing = needs && !looksLikeCodeFollowup
        )
    }

    /**
     * Parses native `<write_file path="...">...</write_file>` and
     * `<edit_file path="..."><target>...</target><replacement>...</replacement></edit_file>` blocks
     * (zero JSON escaping needed -> dramatically higher code quality on 4B local models).
     */
    fun parseCodeTagCalls(text: String): List<Pair<String, JSONObject>> {
        val out = mutableListOf<Pair<String, JSONObject>>()

        // 1. <write_file path="...">raw content</write_file> (also tolerates truncated closing tag)
        val writeRegex = Regex(
            "(?is)<write_file\\s+[^>]*?path\\s*=\\s*[\"']([^\"'<>\\n]+)[\"'][^>]*>([\\s\\S]*?)(?:</write_file>|$)"
        )
        for (m in writeRegex.findAll(text)) {
            val rawPath = m.groupValues[1].trim()
            if (rawPath.isBlank() || rawPath in setOf("path", "filename", "filename.ext", "filename.py", "<path>")) continue
            val content = cleanExtractedCodeBody(m.groupValues[2])
            if (content.isNotBlank()) {
                out.add("write_file" to JSONObject().put("path", rawPath).put("content", content))
            }
        }
        if (out.isNotEmpty()) return out

        // 2. <edit_file path="..."><target>...</target><replacement>...</replacement></edit_file>
        val editRegex = Regex(
            "(?is)<edit_file\\s+[^>]*?path\\s*=\\s*[\"']([^\"'<>\\n]+)[\"'][^>]*>([\\s\\S]*?)(?:</edit_file>|$)"
        )
        for (m in editRegex.findAll(text)) {
            val rawPath = m.groupValues[1].trim()
            val body = m.groupValues[2]
            val target = Regex("(?is)<target>([\\s\\S]*?)</target>").find(body)?.groupValues?.get(1)?.let { trimOuterSingleNewlines(it) }
            val replacement = Regex("(?is)<replacement>([\\s\\S]*?)(?:</replacement>|$)").find(body)?.groupValues?.get(1)?.let { trimOuterSingleNewlines(it) }
            if (rawPath.isNotBlank() && !target.isNullOrEmpty() && replacement != null) {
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
        return false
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
}
