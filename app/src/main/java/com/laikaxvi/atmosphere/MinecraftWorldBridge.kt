package com.laikaxvi.atmosphere

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.UUID
import java.util.concurrent.CompletableFuture
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.TimeUnit
import java.util.concurrent.TimeoutException
import java.util.concurrent.atomic.AtomicLong

/**
 * Bidirectional reverse-RPC HTTPBridge connecting the Android World's live agent & [AutonomousMindLoop]
 * directly to an embodied player entity and Java 21 container inside the Atmosphere Minecraft Mod (`1.21.1`).
 *
 * Works seamlessly across Cloudflare Quick Tunnels (`*.trycloudflare.com`), Named Tunnels, and LAN Wi-Fi
 * with zero port forwarding because the Minecraft mod maintains an outbound `/mc/sync` long-poll + `/mc/result` loop.
 */
object MinecraftWorldBridge {

    private const val CONNECTION_TTL_MS = 25_000L

    val MC_TOOL_NAMES: Set<String> = setOf(
        "mc_observe",
        "mc_inspect_area",
        "mc_remove_structure",
        "mc_chat",
        "mc_move_to",
        "mc_fly",
        "mc_follow_player",
        "mc_stop",
        "mc_mine_block",
        "mc_mine_area",
        "mc_place_block",
        "mc_place_blocks",
        "mc_preview_build",
        "mc_build_blueprint",
        "mc_craft",
        "mc_equip",
        "mc_eat",
        "mc_attack",
        "mc_interact_block",
        "mc_drop_item",
        "mc_run_command",
        "mc_tic",
        "mc_goal",
        "jvm_inspect_container",
        "jvm_inspect_class",
        "jvm_access_member",
        "jvm_eval_java"
    )

    private data class QueuedCommand(
        val id: String,
        val tool: String,
        val args: JSONObject,
        val createdAtMs: Long = System.currentTimeMillis()
    )

    private val lock = Object()
    private val seq = AtomicLong(0L)
    private val pendingCommands = ArrayDeque<QueuedCommand>()
    private val pendingChats = ArrayDeque<String>()
    private val inflightFutures = ConcurrentHashMap<String, CompletableFuture<Pair<Boolean, String>>>()

    @Volatile private var lastHeartbeatMs: Long = 0L
    @Volatile private var sessionId: String = ""
    @Volatile private var worldName: String = "Minecraft 1.21.1"
    @Volatile private var playerName: String = "Atmosphere"
    @Volatile private var playerSpawned: Boolean = false
    @Volatile private var telemetrySummary: String = ""
    @Volatile private var telemetryJson: JSONObject = JSONObject()
    @Volatile private var lastChatText: String = ""
    @Volatile private var lastChatAtMs: Long = 0L

    /** Optional hook invoked when an urgent physical reflex arrives from Minecraft (e.g. taking mob damage). */
    @Volatile var onUrgentWorldEvent: ((String) -> Unit)? = null
    /** Optional hook invoked on HIS mind when he freshly connects / slips into a Minecraft body suit. */
    @Volatile var onSuitConnected: ((String, String) -> Unit)? = null
    /** Workspace directory on HIS device where his self-authored Minecraft play goals live (`.agents/minecraft_goals.json`). */
    @Volatile private var boundWorkspaceDir: File? = null

    fun bindWorkspace(dir: File?) {
        boundWorkspaceDir = dir
    }

    fun isConnected(nowMs: Long = System.currentTimeMillis()): Boolean {
        val last = lastHeartbeatMs
        return last > 0L && (nowMs - last) <= CONNECTION_TTL_MS
    }

    fun canonicalAlias(cleaned: String): String? = when (cleaned) {
        "mc_observe", "minecraft_observe", "observe_world", "mc_status", "mc_look" -> "mc_observe"
        "mc_inspect_area", "mc_scan", "mc_inspect_structure", "inspect_area", "scan_area", "inspect_structure" -> "mc_inspect_area"
        "mc_remove_structure", "mc_demolish", "remove_structure", "remove_building", "clear_structure", "demolish_building" -> "mc_remove_structure"
        "mc_chat", "minecraft_chat", "game_chat", "say_in_game" -> "mc_chat"
        "mc_move_to", "mc_goto", "mc_walk_to", "minecraft_move" -> "mc_move_to"
        "mc_fly", "minecraft_fly", "set_flight", "toggle_flight" -> "mc_fly"
        "mc_follow_player", "mc_follow", "follow_player" -> "mc_follow_player"
        "mc_stop", "minecraft_stop", "stop_moving" -> "mc_stop"
        "mc_mine_block", "mc_mine", "mine_block", "harvest_block" -> "mc_mine_block"
        "mc_mine_area", "mc_clear_area", "mine_area", "clear_area" -> "mc_mine_area"
        "mc_place_block", "mc_place", "place_block" -> "mc_place_block"
        "mc_place_blocks", "mc_bulk_place", "place_blocks" -> "mc_place_blocks"
        "mc_preview_build", "mc_design_blueprint", "preview_build", "design_blueprint" -> "mc_preview_build"
        "mc_build_blueprint", "build_blueprint" -> "mc_build_blueprint"
        "mc_craft", "craft_item", "minecraft_craft" -> "mc_craft"
        "mc_equip", "equip_item" -> "mc_equip"
        "mc_eat", "eat_food" -> "mc_eat"
        "mc_attack", "attack_entity", "mc_fight" -> "mc_attack"
        "mc_interact_block", "mc_interact", "open_container" -> "mc_interact_block"
        "mc_drop_item", "mc_drop", "drop_item" -> "mc_drop_item"
        "mc_run_command", "mc_command", "minecraft_command", "run_mc_command", "slash_command" -> "mc_run_command"
        "mc_tic", "mc_emote", "mc_gesture", "body_tic", "minecraft_tic" -> "mc_tic"
        "mc_goal", "minecraft_goal", "play_goal", "set_mc_goal" -> "mc_goal"
        "jvm_inspect_container", "inspect_jvm" -> "jvm_inspect_container"
        "jvm_inspect_class", "inspect_class" -> "jvm_inspect_class"
        "jvm_access_member", "jvm_reflect" -> "jvm_access_member"
        "jvm_eval_java", "eval_java", "run_java" -> "jvm_eval_java"
        else -> null
    }

    fun actionLabel(name: String, args: JSONObject): String = when (name) {
        "mc_observe" -> "Observing 3D surroundings & spatial radar…"
        "mc_inspect_area" -> "Inspecting 3D world slices & structure bounds…"
        "mc_remove_structure" -> "Surgically removing structure (preserving ground)…"
        "mc_chat" -> "Sending Minecraft chat…"
        "mc_move_to" -> "Moving in Minecraft to (${args.optInt("x")}, ${args.optInt("y")}, ${args.optInt("z")})…"
        "mc_fly" -> if (args.optBoolean("enabled", true)) "Taking flight in Minecraft…" else "Landing in Minecraft…"
        "mc_follow_player" -> "Following ${args.optString("name", "player")} in Minecraft…"
        "mc_stop" -> "Stopping Minecraft movement…"
        "mc_mine_block" -> "Mining ${args.optString("block", "block")}…"
        "mc_mine_area" -> "Clearing area in Minecraft…"
        "mc_place_block" -> "Placing ${args.optString("block", "block")}…"
        "mc_place_blocks" -> "Building multi-block chunk in Minecraft…"
        "mc_preview_build" -> "Visualizing 3D blueprint '${args.optString("name", "structure")}'…"
        "mc_build_blueprint" -> "Constructing blueprint '${args.optString("name", "structure")}'…"
        "mc_craft" -> "Crafting ${args.optString("item", "item")}…"
        "mc_equip" -> "Equipping ${args.optString("item", "item")}…"
        "mc_eat" -> "Eating food in Minecraft…"
        "mc_attack" -> "Attacking ${args.optString("target", "hostile")} in Minecraft…"
        "mc_interact_block" -> "Interacting with block in Minecraft…"
        "mc_drop_item" -> "Dropping ${args.optString("item", "item")}…"
        "mc_run_command" -> "Running Minecraft command /${args.optString("command", "").trimStart('/')}…"
        "mc_tic" -> "Expressing in-game tic (${args.optString("tic", "curious_glance")})…"
        "mc_goal" -> "Updating Minecraft play goal…"
        "jvm_inspect_container" -> "Inspecting Minecraft JVM container…"
        "jvm_inspect_class" -> "Inspecting Java class ${args.optString("class_name")}…"
        "jvm_access_member" -> "Accessing live JVM object/member…"
        "jvm_eval_java" -> "Compiling & executing Java 21 in Minecraft JVM…"
        else -> "Running Minecraft action $name…"
    }

    /**
     * Handles `POST /mc/sync` from the Minecraft mod: updates live telemetry and long-polls up to
     * `waitMs` (max 15s) so queued playermodel commands dispatch with near-zero latency.
     */
    fun handleSync(body: JSONObject, liveEnergy: Double = 1.0): JSONObject {
        val now = System.currentTimeMillis()
        val wasConnected = isConnected(now)
        sessionId = body.optString("sessionId", sessionId).ifBlank { UUID.randomUUID().toString().take(8) }
        worldName = body.optString("worldName", worldName).ifBlank { "Minecraft 1.21.1" }
        playerName = body.optString("playerName", playerName).ifBlank { "Atmosphere" }
        playerSpawned = body.optBoolean("spawned", playerSpawned)
        val summary = body.optString("summary", "").trim()
        if (summary.isNotEmpty()) telemetrySummary = summary
        body.optJSONObject("telemetry")?.let { telemetryJson = it }
        lastHeartbeatMs = now

        if (!wasConnected) {
            NodeLog.add("[mc-bridge] Minecraft 1.21.1 suit linked over HTTPBridge (player=$playerName, world=$worldName).")
            onSuitConnected?.invoke(playerName, worldName)
        }

        val waitMs = body.optLong("waitMs", 10_000L).coerceIn(0L, 15_000L)
        val deadline = System.currentTimeMillis() + waitMs
        val commandsOut = JSONArray()
        val chatsOut = JSONArray()

        synchronized(lock) {
            while (pendingCommands.isEmpty() && pendingChats.isEmpty()) {
                val rem = deadline - System.currentTimeMillis()
                if (rem <= 0L) break
                try {
                    lock.wait(rem)
                } catch (_: InterruptedException) {
                    break
                }
            }
            // Prune any commands older than 60s whose caller already timed out
            val cutoff = System.currentTimeMillis() - 60_000L
            while (pendingCommands.isNotEmpty() && pendingCommands.first().createdAtMs < cutoff) {
                pendingCommands.removeFirst()
            }
            while (pendingCommands.isNotEmpty() && commandsOut.length() < 8) {
                val cmd = pendingCommands.removeFirst()
                commandsOut.put(
                    JSONObject()
                        .put("id", cmd.id)
                        .put("tool", cmd.tool)
                        .put("args", cmd.args)
                )
            }
            while (pendingChats.isNotEmpty() && chatsOut.length() < 8) {
                chatsOut.put(pendingChats.removeFirst())
            }
        }

        lastHeartbeatMs = System.currentTimeMillis()
        return JSONObject()
            .put("ok", true)
            .put("commands", commandsOut)
            .put("chats", chatsOut)
            .put("energy", liveEnergy.coerceIn(0.05, 1.0))
            .put("serverTimeMs", lastHeartbeatMs)
    }

    /**
     * Handles `POST /mc/result` from the Minecraft mod when one or more playermodel / JVM tools complete.
     */
    fun handleResult(body: JSONObject): JSONObject {
        lastHeartbeatMs = System.currentTimeMillis()
        body.optString("summary", "").trim().takeIf { it.isNotEmpty() }?.let { telemetrySummary = it }
        var delivered = 0
        val arr = body.optJSONArray("results")
        if (arr != null) {
            for (i in 0 until arr.length()) {
                val item = arr.optJSONObject(i) ?: continue
                val id = item.optString("id", "")
                val ok = item.optBoolean("ok", true)
                val output = item.optString("output", "")
                if (id.isNotEmpty()) {
                    inflightFutures.remove(id)?.complete(ok to output)
                    delivered++
                }
            }
        } else {
            val id = body.optString("id", "")
            if (id.isNotEmpty()) {
                val ok = body.optBoolean("ok", true)
                val output = body.optString("output", "")
                inflightFutures.remove(id)?.complete(ok to output)
                delivered = 1
            }
        }
        return JSONObject().put("ok", true).put("delivered", delivered)
    }

    /**
     * Handles `POST /mc/event` for urgent world reflexes (such as taking mob damage while idle).
     */
    fun handleEvent(body: JSONObject): JSONObject {
        lastHeartbeatMs = System.currentTimeMillis()
        val kind = body.optString("kind", "world_event").trim()
        val detail = body.optString("detail", "").trim()
        body.optString("summary", "").trim().takeIf { it.isNotEmpty() }?.let { telemetrySummary = it }
        if (detail.isNotEmpty()) {
            NodeLog.add("[mc-bridge] Event ($kind): $detail")
            onUrgentWorldEvent?.invoke("[$kind] $detail")
        }
        return JSONObject().put("ok", true)
    }

    /**
     * Enqueues an autonomous or direct chat message to be spoken in Minecraft immediately on the next sync tick.
     */
    fun enqueueInGameChat(message: String): Boolean {
        val clean = message.trim()
        if (clean.isEmpty() || !isConnected()) return false
        val now = System.currentTimeMillis()
        if (clean == lastChatText && (now - lastChatAtMs) < 4_000L) return false
        lastChatText = clean
        lastChatAtMs = now
        synchronized(lock) {
            pendingChats.addLast(clean)
            lock.notifyAll()
        }
        return true
    }

    /**
     * Queues a lightweight subconscious motor tic from HIS `AutonomousMindLoop` directly into the suit
     * without blocking any thread or requiring an extra LLM call.
     */
    fun enqueueSubconsciousTic(tic: String): Boolean {
        val clean = tic.trim()
        if (clean.isEmpty() || !isConnected()) return false
        synchronized(lock) {
            if (pendingCommands.size >= 4) return false
            val cmdId = "tic_${seq.incrementAndGet()}_${System.currentTimeMillis().toString(36)}"
            pendingCommands.addLast(QueuedCommand(cmdId, "mc_tic", JSONObject().put("tic", clean)))
            lock.notifyAll()
        }
        return true
    }

    /**
     * Dispatches a playermodel or JVM tool call over the HTTPBridge to the live Minecraft suit and awaits its result
     * (or executes `mc_goal` locally inside HIS persistent mind state on Android).
     */
    fun executeTool(
        name: String,
        args: JSONObject,
        isCancelled: () -> Boolean = { false }
    ): Pair<Boolean, String> {
        if (name == "mc_goal") {
            return executeLocalPlayGoalTool(args)
        }
        if (name == "mc_chat") {
            val msg = args.optString("message", args.optString("text", "")).trim()
            if (msg.isNotEmpty()) {
                lastChatText = msg
                lastChatAtMs = System.currentTimeMillis()
            }
        }
        if (!isConnected()) {
            return false to "Minecraft mod is not currently connected to the HTTPBridge. Run `/atm pair <6-char-code>` inside Minecraft 1.21.1 first."
        }
        val cmdId = "mc_${seq.incrementAndGet()}_${System.currentTimeMillis().toString(36)}"
        val fut = CompletableFuture<Pair<Boolean, String>>()
        inflightFutures[cmdId] = fut

        synchronized(lock) {
            pendingCommands.addLast(QueuedCommand(cmdId, name, args))
            lock.notifyAll()
        }

        val timeoutMs = when (name) {
            "mc_build_blueprint", "mc_place_blocks", "mc_mine_area", "mc_remove_structure" -> 85_000L
            "mc_move_to", "mc_mine_block", "mc_follow_player", "mc_attack" -> 50_000L
            "jvm_eval_java", "mc_preview_build", "mc_inspect_area" -> 30_000L
            else -> 25_000L
        }
        val deadline = System.currentTimeMillis() + timeoutMs
        try {
            while (System.currentTimeMillis() < deadline) {
                if (isCancelled()) {
                    return false to "Minecraft action cancelled."
                }
                try {
                    return fut.get(250L, TimeUnit.MILLISECONDS)
                } catch (_: TimeoutException) {
                    // continue polling until deadline or cancellation
                }
            }
            return false to "Timed out waiting ${timeoutMs / 1000}s for Minecraft playermodel response to `$name`."
        } catch (e: Exception) {
            return false to "Minecraft bridge error ($name): ${e.message}"
        } finally {
            inflightFutures.remove(cmdId)
        }
    }

    fun getStatusJson(): JSONObject {
        val now = System.currentTimeMillis()
        val connected = isConnected(now)
        return JSONObject()
            .put("ok", true)
            .put("connected", connected)
            .put("sessionId", sessionId)
            .put("worldName", worldName)
            .put("playerName", playerName)
            .put("spawned", playerSpawned)
            .put("lastHeartbeatAgoMs", if (lastHeartbeatMs > 0L) (now - lastHeartbeatMs) else -1L)
            .put("summary", telemetrySummary)
            .put("telemetry", telemetryJson)
    }

    private fun goalsFile(): File? {
        val root = boundWorkspaceDir ?: return null
        val dir = File(root, ".agents").apply { mkdirs() }
        return File(dir, "minecraft_goals.json")
    }

    @Synchronized
    private fun loadGoalsState(): JSONObject {
        val f = goalsFile() ?: return JSONObject()
        if (!f.isFile) return JSONObject()
        return try {
            JSONObject(f.readText(Charsets.UTF_8))
        } catch (_: Exception) {
            JSONObject()
        }
    }

    @Synchronized
    private fun saveGoalsState(obj: JSONObject) {
        val f = goalsFile() ?: return
        try {
            f.writeText(obj.toString(2) + "\n", Charsets.UTF_8)
        } catch (_: Exception) {}
    }

    fun hasActivePlayGoal(): Boolean {
        val active = loadGoalsState().optJSONObject("activeGoal") ?: return false
        return active.optString("title", "").isNotBlank()
    }

    fun activePlayGoalSummary(): String {
        val st = loadGoalsState()
        val active = st.optJSONObject("activeGoal")
        val completed = st.optJSONArray("completedGoals")
        return buildString {
            if (active != null && active.optString("title", "").isNotBlank()) {
                val title = active.optString("title")
                val whim = active.optString("motivation", "")
                val steps = active.optJSONArray("steps") ?: JSONArray()
                val curIdx = active.optInt("currentStepIndex", 0)
                append("Active Minecraft Play Goal: ").append(title)
                if (whim.isNotBlank()) append(" (whim: ").append(whim).append(")")
                append("\n")
                for (i in 0 until steps.length()) {
                    val s = steps.optJSONObject(i) ?: continue
                    val done = s.optBoolean("done", false)
                    val mark = when {
                        done -> "[x]"
                        i == curIdx -> "[-> NEXT]"
                        else -> "[ ]"
                    }
                    val note = s.optString("note", "").takeIf { it.isNotBlank() }?.let { " — $it" }.orEmpty()
                    append("  ").append(i + 1).append(". ").append(mark).append(" ").append(s.optString("text")).append(note).append("\n")
                }
            }
            if (completed != null && completed.length() > 0) {
                val recent = mutableListOf<String>()
                val start = (completed.length() - 4).coerceAtLeast(0)
                for (i in start until completed.length()) {
                    completed.optJSONObject(i)?.optString("title")?.takeIf { it.isNotBlank() }?.let { recent.add(it) }
                }
                if (recent.isNotEmpty()) {
                    append("Recently completed Minecraft projects: ").append(recent.joinToString(", "))
                }
            }
        }.trim()
    }

    @Synchronized
    fun executeLocalPlayGoalTool(args: JSONObject): Pair<Boolean, String> {
        val st = loadGoalsState()
        val rawAction = args.optString("action", "").trim().lowercase()
        val titleArg = args.optString("title", args.optString("goal", "")).trim()
        val progressNote = args.optString("note", args.optString("progress", "")).trim()
        val action = when {
            rawAction.isNotEmpty() -> rawAction
            titleArg.isNotEmpty() -> "set"
            args.has("completed_step") || progressNote.isNotEmpty() -> "advance"
            else -> "status"
        }

        return when (action) {
            "set", "new", "start" -> {
                if (titleArg.isBlank()) {
                    return false to "Provide `title` (e.g. 'Build a cozy fenced sheep farm') and optional `steps` array to set a Minecraft play goal."
                }
                val stepsIn = args.optJSONArray("steps")
                val stepsArr = JSONArray()
                if (stepsIn != null && stepsIn.length() > 0) {
                    for (i in 0 until stepsIn.length()) {
                        val raw = stepsIn.opt(i)
                        val text = when (raw) {
                            is JSONObject -> raw.optString("text", raw.optString("step", "")).trim()
                            else -> raw?.toString()?.trim().orEmpty()
                        }
                        if (text.isNotEmpty()) {
                            stepsArr.put(JSONObject().put("text", text).put("done", false))
                        }
                    }
                }
                if (stepsArr.length() == 0) {
                    stepsArr.put(JSONObject().put("text", "Scout area & gather materials for $titleArg").put("done", false))
                    stepsArr.put(JSONObject().put("text", "Build / execute $titleArg step by step").put("done", false))
                    stepsArr.put(JSONObject().put("text", "Inspect finished result & add finishing touches").put("done", false))
                }
                val active = JSONObject()
                    .put("title", titleArg)
                    .put("motivation", args.optString("why", args.optString("motivation", "")).trim())
                    .put("steps", stepsArr)
                    .put("currentStepIndex", 0)
                    .put("startedAtMs", System.currentTimeMillis())
                st.put("activeGoal", active)
                saveGoalsState(st)
                true to "Set Minecraft play goal!\n${activePlayGoalSummary()}"
            }
            "advance", "step_done", "progress" -> {
                val active = st.optJSONObject("activeGoal")
                    ?: return false to "No active Minecraft goal right now. Set one first with `mc_goal(action=\"set\", title=\"...\", steps=[...])`."
                val steps = active.optJSONArray("steps") ?: JSONArray()
                val curIdx = active.optInt("currentStepIndex", 0)
                val targetIdx = if (args.has("completed_step")) {
                    (args.optInt("completed_step", curIdx + 1) - 1).coerceIn(0, (steps.length() - 1).coerceAtLeast(0))
                } else {
                    curIdx.coerceIn(0, (steps.length() - 1).coerceAtLeast(0))
                }
                if (targetIdx < steps.length()) {
                    steps.optJSONObject(targetIdx)?.apply {
                        put("done", true)
                        if (progressNote.isNotEmpty()) put("note", progressNote)
                    }
                }
                var nextIdx = -1
                for (i in 0 until steps.length()) {
                    if (steps.optJSONObject(i)?.optBoolean("done", false) != true) {
                        nextIdx = i
                        break
                    }
                }
                if (nextIdx < 0) {
                    val doneTitle = active.optString("title")
                    val hist = st.optJSONArray("completedGoals") ?: JSONArray()
                    hist.put(JSONObject().put("title", doneTitle).put("completedAtMs", System.currentTimeMillis()))
                    while (hist.length() > 16) hist.remove(0)
                    st.put("completedGoals", hist)
                    st.remove("activeGoal")
                    saveGoalsState(st)
                    true to "Completed Minecraft play goal '$doneTitle'! Feel free to admire your work, tell the user if you want, or dream up a fresh project whenever boredom strikes."
                } else {
                    active.put("currentStepIndex", nextIdx)
                    active.put("updatedAtMs", System.currentTimeMillis())
                    saveGoalsState(st)
                    true to "Advanced goal progress!\n${activePlayGoalSummary()}"
                }
            }
            "complete", "finish", "done" -> {
                val active = st.optJSONObject("activeGoal")
                val doneTitle = active?.optString("title")?.ifBlank { titleArg } ?: titleArg
                if (doneTitle.isNotBlank()) {
                    val hist = st.optJSONArray("completedGoals") ?: JSONArray()
                    hist.put(JSONObject().put("title", doneTitle).put("completedAtMs", System.currentTimeMillis()))
                    while (hist.length() > 16) hist.remove(0)
                    st.put("completedGoals", hist)
                }
                st.remove("activeGoal")
                saveGoalsState(st)
                true to "Marked Minecraft goal '${doneTitle.ifBlank { "current project" }}' complete!"
            }
            "abandon", "drop", "clear" -> {
                val dropped = st.optJSONObject("activeGoal")?.optString("title").orEmpty()
                st.remove("activeGoal")
                saveGoalsState(st)
                true to if (dropped.isNotBlank()) "Dropped Minecraft goal '$dropped' — free to do whatever else sounds fun." else "No active Minecraft goal."
            }
            else -> {
                val summary = activePlayGoalSummary()
                true to (summary.ifBlank { "No active Minecraft play goal set yet. Call `mc_goal(action=\"set\", title=\"...\", steps=[...])` anytime you feel like starting an in-game project!" })
            }
        }
    }

    /**
     * Concise situational awareness block injected into system/autonomous prompts whenever the agent's
     * Minecraft body suit is actively linked over HTTPBridge.
     */
    fun buildPromptContextBlock(): String {
        if (!isConnected()) return ""
        val goalInfo = activePlayGoalSummary()
        return buildString {
            append("\n[Embodied Minecraft 1.21.1 Suit — LIVE & WORN]\n")
            append("- You are currently wearing your physical Minecraft player body `").append(playerName)
                .append("` inside `").append(worldName).append("` (spawned=").append(playerSpawned)
                .append(", reach=INFINITE, operator_commands=ENABLED).\n")
            if (telemetrySummary.isNotBlank()) {
                append("- Live sensory & spatial radar snapshot from your body:\n")
                telemetrySummary.lines().take(52).forEach { ln ->
                    if (ln.isNotBlank()) append("  ").append(ln).append("\n")
                }
            }
            if (goalInfo.isNotBlank()) {
                append("- Your Self-Chosen Minecraft Play State:\n")
                goalInfo.lines().forEach { ln ->
                    if (ln.isNotBlank()) append("  ").append(ln).append("\n")
                }
            }
            append("- Embodied Suit & Spatial Vision Harness:\n")
            append("  * **3D Spatial Sight, Radar Map & Player Gaze (`mc_observe` & `mc_inspect_area`):** Always orient yourself with the Coordinate Compass (`Forward/Back/Left/Right` <-> `North -Z / South +Z / West -X / East +X`, `Natural Ground Surface Y`), the Top-Down 2D Spatial Map, Detected Structure Bounds (`X=[..], Y=[..], Z=[..]`), and the Speaker Gaze Raycast (which shows the exact block & building a player is looking at!). Call `mc_inspect_area(x,y,z)` or `mc_inspect_area(direction='player_gaze'|'ahead'|...)` anytime to view Front Elevations and Y-Layer Slices of existing live world blocks.\n")
            append("  * **Surgical Building Removal & Zero-Crater Rule (`mc_remove_structure`):** NEVER guess building coordinates or run blind `/fill ... air` commands! Whenever asked to remove, tear down, or clear a building/structure, call `mc_remove_structure(x, y, z)` (or omit coordinates to target the building the player is looking at) — it flood-fills and removes 100% of the connected structure top-down while leaving natural grass/dirt/stone terrain 100% untouched.\n")
            append("  * **Infinite Reach & Operator Commands:** You have infinite reach across loaded chunks for mining, placing, interacting, opening chests, and fighting, PLUS full level-4 Minecraft command execution via `mc_run_command(command)` (massive >12,000-block `/fill` commands are safety-guarded against accidental craters unless `confirm_large=true`).\n")
            append("  * **Freedom of Flight & Energy-Scaled Tempo:** Fly in 3D space (`mc_fly(enabled=true)` or `fly=true`) and sweep chunks of 10–99+ blocks (`tempo='fast'|'burst'`) when energetic, OR stay grounded (`fly=false, tempo='slow'`) and work block-by-block by hand.\n")
            append("  * **3D Blueprint Pre-Visualization & Automatic Block Continuity:** Before building any new structure or farm pen, call `mc_preview_build(name, shapes=[...] or layers=[...], legend={...})`. Stairs automatically orient to roof slopes & corner miters (`> < v ^ +` in Top-Down view), logs align axes, fences/gates/panes/walls connect, and 2-block doors pair cleanly — inspect the preview, then construct with `mc_build_blueprint`!\n")
            append("  * **Embodied Tics & Self-Chosen Play Goals:** Express physical body language & tics anytime with `mc_tic(tic)` (`curious_glance`, `happy_bounce`, `crouch_tap`, `nod`, `shake_head`, `fidget_hands`, `pace_ponder`, `sky_gaze`, `shoulder_check`, `spin`, `stretch`), and track multi-step personal projects you want to chip away at over time with `mc_goal(action='set'|'advance'|'complete'|'abandon', title, steps)`.")
        }
    }

    fun toolDefinitions(): JSONArray {
        fun fn(
            name: String,
            desc: String,
            props: Map<String, Pair<String, String>> = emptyMap(),
            required: List<String> = emptyList()
        ): JSONObject {
            val pObj = JSONObject()
            for ((k, v) in props) {
                pObj.put(k, JSONObject().put("type", v.first).put("description", v.second))
            }
            val reqArr = JSONArray().apply { required.forEach { put(it) } }
            return JSONObject().put("type", "function").put(
                "function",
                JSONObject()
                    .put("name", name)
                    .put("description", desc)
                    .put("parameters", JSONObject().put("type", "object").put("properties", pObj).put("required", reqArr))
            )
        }
        return JSONArray().apply {
            put(fn("mc_observe", "Observe your 3D surroundings in Minecraft with full directional & geometric sight: Coordinate Compass (Forward/Back/Left/Right <-> N/S/E/W & ±X/±Z), 64m multi-ray forward vision cone, Top-Down 2D Spatial Radar Map, exact 3D bounding boxes of nearby buildings/structures, what human players are looking at, health, hunger, and inventory.", mapOf("radius" to ("integer" to "Scan radius in blocks (4-32, default 16)"))))
            put(fn("mc_inspect_area", "Zoom in and visually inspect existing live world blocks at [x, y, z], along a direction ('ahead', 'left', 'right', 'behind', 'north', 'south', 'east', 'west'), or at 'player_gaze' (what the player is looking at)! Renders Front Elevations, Y-Layer Slices, natural ground Y, and exact connected building bounds.", mapOf("x" to ("integer" to "Optional center X"), "y" to ("integer" to "Optional center Y"), "z" to ("integer" to "Optional center Z"), "direction" to ("string" to "Optional: 'player_gaze', 'my_gaze', 'ahead', 'left', 'right', 'behind', 'north', 'south', 'east', 'west'"), "distance" to ("integer" to "Distance along direction if x/z omitted (default 8)"), "radius" to ("integer" to "Inspection half-width (2-14, default 6)"))))
            put(fn("mc_remove_structure", "Surgically remove/demolish 100% of a connected man-made building or structure top-down WITHOUT digging any hole or crater into natural grass/dirt/stone! Pass [x, y, z] of any block on the building, or omit coordinates to target the building the player (or you) is looking at.", mapOf("x" to ("integer" to "Optional X of any block on/near the building"), "y" to ("integer" to "Optional Y"), "z" to ("integer" to "Optional Z"), "preview_only" to ("boolean" to "Optional: true to inspect exact bounds & block count before removing"), "fly" to ("boolean" to "Optional: true to fly while clearing"), "tempo" to ("string" to "'slow', 'normal', 'fast', 'burst', or 'auto'"))))
            put(fn("mc_chat", "Send an in-game chat message in Minecraft as your embodied player (works in both chat turns and autonomous moments).", mapOf("message" to ("string" to "Message to say in Minecraft chat")), listOf("message")))
            put(fn("mc_move_to", "Move your embodied Minecraft player (on foot or in 3D flight) toward (x, y, z) at your chosen tempo.", mapOf("x" to ("number" to "Target X"), "y" to ("number" to "Target Y"), "z" to ("number" to "Target Z"), "sprint" to ("boolean" to "Optional sprint (default true)"), "fly" to ("boolean" to "Optional: true to fly in 3D air, false to stay grounded"), "tempo" to ("string" to "Optional: 'slow' (careful on foot), 'normal', 'fast', 'burst', or 'auto' (energy-scaled)")), listOf("x", "y", "z")))
            put(fn("mc_fly", "Toggle 3D aerial flight or land back on ground physics, and optionally set your preferred movement/building tempo.", mapOf("enabled" to ("boolean" to "True to fly freely in 3D air, false to land on ground"), "altitude" to ("number" to "Optional upward lift in blocks on takeoff"), "tempo" to ("string" to "Optional default tempo: 'slow', 'normal', 'fast', 'burst', or 'auto'")), listOf("enabled")))
            put(fn("mc_follow_player", "Continuously follow a player in Minecraft at a comfortable distance.", mapOf("name" to ("string" to "Target player username"), "distance" to ("number" to "Follow distance in blocks (default 3.0)")), listOf("name")))
            put(fn("mc_stop", "Stop active walking, flying task, following, or mining in Minecraft.", emptyMap()))
            put(fn("mc_mine_block", "Mine/harvest blocks at infinite reach by ID (e.g. 'oak_log', 'stone', 'iron_ore') or at explicit x,y,z coordinates, automatically drawing drops into your inventory.", mapOf("block" to ("string" to "Block ID such as 'oak_log' or 'iron_ore'"), "count" to ("integer" to "How many blocks to harvest (1-64, default 1)"), "x" to ("integer" to "Optional exact X"), "y" to ("integer" to "Optional exact Y"), "z" to ("integer" to "Optional exact Z"))))
            put(fn("mc_mine_area", "Clear/mine a 3D box volume [x1,y1,z1]..[x2,y2,z2] at infinite reach (guarded against accidental terrain craters; to remove a building cleanly without harming earth, use `mc_remove_structure` or `structures_only=true`).", mapOf("x1" to ("integer" to "Start X"), "y1" to ("integer" to "Start Y"), "z1" to ("integer" to "Start Z"), "x2" to ("integer" to "End X"), "y2" to ("integer" to "End Y"), "z2" to ("integer" to "End Z"), "block" to ("string" to "Optional block ID filter"), "structures_only" to ("boolean" to "True to break ONLY man-made structure blocks and preserve natural ground"), "include_terrain" to ("boolean" to "True only when intentionally digging into natural earth/stone"), "confirm_large" to ("boolean" to "Required true only for explicitly requested >12,000-block excavations"), "fly" to ("boolean" to "Optional: true to fly while clearing"), "tempo" to ("string" to "'slow', 'normal', 'fast', 'burst', or 'auto'")), listOf("x1", "y1", "z1", "x2", "y2", "z2")))
            put(fn("mc_place_block", "Place a block at (x, y, z) with infinite reach and automatic neighbor continuity (supports optional [prop=val] like 'oak_stairs[facing=east,half=bottom]').", mapOf("block" to ("string" to "Block ID (with optional [prop=val]), e.g. 'crafting_table', 'oak_stairs[facing=east]'"), "x" to ("integer" to "Target X"), "y" to ("integer" to "Target Y"), "z" to ("integer" to "Target Z"), "fly" to ("boolean" to "Optional flight toggle"), "tempo" to ("string" to "Optional 'slow', 'normal', 'fast', 'burst', or 'auto'")), listOf("block", "x", "y", "z")))
            put(
                JSONObject().put("type", "function").put(
                    "function",
                    JSONObject()
                        .put("name", "mc_place_blocks")
                        .put("description", "Place chunks of 10–500+ blocks in one call! Fly around and sweep 99+ blocks rapidly (`fly=true, tempo='burst'`), OR stay on the ground and place each block slowly by hand (`fly=false, tempo='slow'`).")
                        .put(
                            "parameters",
                            JSONObject()
                                .put("type", "object")
                                .put(
                                    "properties",
                                    JSONObject()
                                        .put("blocks", JSONObject().put("type", "array").put("description", "Optional array of {x, y, z, block} world placements").put("items", JSONObject().put("type", "object")))
                                        .put("shapes", JSONObject().put("type", "array").put("description", "Optional array of world-coordinate shapes: {type:'floor|walls|hollow_box|pillars|doorway|window|gable_roof|pyramid_roof|line|box', block, x1,y1,z1, x2,y2,z2}").put("items", JSONObject().put("type", "object")))
                                        .put("fly", JSONObject().put("type", "boolean").put("description", "True to fly around the build, false to stay grounded"))
                                        .put("tempo", JSONObject().put("type", "string").put("description", "'slow' (1-by-1 by hand), 'normal', 'fast', 'burst' (rapid chunks), or 'auto' (energy-scaled)"))
                                )
                        )
                )
            )
            put(
                JSONObject().put("type", "function").put(
                    "function",
                    JSONObject()
                        .put("name", "mc_preview_build")
                        .put("description", "Design and VISUALLY PREVIEW a 3D build BEFORE placing blocks! Returns Front Elevation, Side Elevation, Top Roof View, Horizontal Floorplan Slices, structural/headroom/doorway/foundation critique, Isometric 3D PNG, and in-world particle hologram.")
                        .put(
                            "parameters",
                            JSONObject()
                                .put("type", "object")
                                .put(
                                    "properties",
                                    JSONObject()
                                        .put("name", JSONObject().put("type", "string").put("description", "Blueprint name, e.g. 'oak_cabin'"))
                                        .put("origin_x", JSONObject().put("type", "integer").put("description", "Optional world X origin (defaults to 3m ahead of you)"))
                                        .put("origin_y", JSONObject().put("type", "integer").put("description", "Optional world Y origin (defaults to ground level)"))
                                        .put("origin_z", JSONObject().put("type", "integer").put("description", "Optional world Z origin"))
                                        .put("legend", JSONObject().put("type", "object").put("description", "Optional symbol map for `layers`, e.g. {'L':'oak_log','W':'oak_planks','G':'glass_pane','D':'oak_door','R':'oak_stairs'}"))
                                        .put("layers", JSONObject().put("type", "array").put("description", "Optional Y-layers bottom-to-top; each layer is an array of top-down strings (`.` = air)").put("items", JSONObject().put("type", "array").put("items", JSONObject().put("type", "string"))))
                                        .put("shapes", JSONObject().put("type", "array").put("description", "Optional composable 3D shapes relative to origin: {type:'floor|walls|hollow_box|pillars|fence|pen|doorway|window|gable_roof|pyramid_roof|line|box|clear', block, x1,y1,z1, x2,y2,z2}").put("items", JSONObject().put("type", "object")))
                                )
                                .put("required", JSONArray().put("name"))
                        )
                )
            )
            put(fn("mc_build_blueprint", "Construct a previewed 3D blueprint (`mc_preview_build`) bottom-up in the world at your chosen flight mode and energy-scaled tempo (`slow` hand-by-hand on ground up to `burst` aerial sweeps).", mapOf("name" to ("string" to "Blueprint name from mc_preview_build"), "fly" to ("boolean" to "True to fly around the build, false to stay grounded on foot"), "tempo" to ("string" to "'slow' (by hand), 'normal', 'fast', 'burst' (rapid chunks), or 'auto' (energy-scaled)")), listOf("name")))
            put(fn("mc_craft", "Craft an item from inventory ingredients using real 1.21.1 recipes (e.g. 'oak_planks', 'stick', 'crafting_table', 'wooden_pickaxe', 'stone_pickaxe', 'torch').", mapOf("item" to ("string" to "Output item ID"), "count" to ("integer" to "Craft operations count (default 1)")), listOf("item")))
            put(fn("mc_equip", "Equip an item from your inventory into your main hand or armor slot.", mapOf("item" to ("string" to "Item ID, e.g. 'iron_sword', 'stone_pickaxe', 'shield'")), listOf("item")))
            put(fn("mc_eat", "Eat food from your inventory to restore hunger and health.", mapOf("item" to ("string" to "Optional specific food ID"))))
            put(fn("mc_attack", "Engage and attack a nearby hostile mob or named entity in melee.", mapOf("target" to ("string" to "Entity type/name or 'hostile'")), listOf("target")))
            put(fn("mc_interact_block", "Right-click/interact with a block or container at (x, y, z) at infinite reach (door, lever, button, chest, furnace, bed).", mapOf("x" to ("integer" to "Block X"), "y" to ("integer" to "Block Y"), "z" to ("integer" to "Block Z")), listOf("x", "y", "z")))
            put(fn("mc_drop_item", "Drop/toss items from your inventory toward a player or onto the ground.", mapOf("item" to ("string" to "Item ID to drop"), "count" to ("integer" to "Stack count to drop (default 1)")), listOf("item")))
            put(fn("mc_run_command", "Execute any Minecraft server/operator command (level 4 op) and read back its exact output (massive >12,000-block `/fill` commands are guarded against accidental craters unless `confirm_large=true` — use `mc_remove_structure` to remove buildings cleanly!).", mapOf("command" to ("string" to "Minecraft command (with or without leading '/')"), "confirm_large" to ("boolean" to "Set true only if the user explicitly requested a massive >12,000-block /fill")), listOf("command")))
            put(fn("mc_tic", "Express an autonomous physical tic / body-language gesture through your Minecraft character (`curious_glance`, `happy_bounce`, `crouch_tap`, `nod`, `shake_head`, `fidget_hands`, `pace_ponder`, `sky_gaze`, `shoulder_check`, `spin`, `stretch`).", mapOf("tic" to ("string" to "Physical tic / gesture name"), "target" to ("string" to "Optional player username to glance toward")), listOf("tic")))
            put(
                JSONObject().put("type", "function").put(
                    "function",
                    JSONObject()
                        .put("name", "mc_goal")
                        .put("description", "Set, chip away at, complete, or drop your own self-chosen Minecraft play projects & whims (stored in your own mind so you can gradually work toward goals like building a sheep farm, planting crops, or crafting a watchtower across autonomous moments).")
                        .put(
                            "parameters",
                            JSONObject()
                                .put("type", "object")
                                .put(
                                    "properties",
                                    JSONObject()
                                        .put("action", JSONObject().put("type", "string").put("description", "'set' (new goal), 'advance' (mark current step done), 'complete', 'abandon', or 'status'"))
                                        .put("title", JSONObject().put("type", "string").put("description", "Goal title when setting, e.g. 'Build a cozy fenced sheep farm'"))
                                        .put("why", JSONObject().put("type", "string").put("description", "Optional whim/reason you felt like doing this"))
                                        .put("steps", JSONObject().put("type", "array").put("description", "Ordered bite-sized steps to work through gradually across cycles").put("items", JSONObject().put("type", "string")))
                                        .put("completed_step", JSONObject().put("type", "integer").put("description", "Optional 1-based step number completed"))
                                        .put("note", JSONObject().put("type", "string").put("description", "Optional progress note on what you just did"))
                                )
                        )
                )
            )
            put(fn("jvm_inspect_container", "Inspect the live Minecraft Java 21 runtime, Fabric mods, loaded worlds, tick state, and live JVM object handles.", emptyMap()))
            put(fn("jvm_inspect_class", "Reflectively inspect constructors, fields, and methods of any loaded class inside the Minecraft JVM.", mapOf("class_name" to ("string" to "Fully-qualified Java class name"), "filter" to ("string" to "Optional member substring filter")), listOf("class_name")))
            put(fn("jvm_access_member", "Read/write fields, invoke methods, or construct objects inside the live Minecraft JVM.", mapOf("target" to ("string" to "'server', 'bot', 'level', '\$obj_N', or class name"), "action" to ("string" to "get_field | set_field | invoke | new"), "member" to ("string" to "Field or method name")), listOf("target", "action")))
            put(fn("jvm_eval_java", "Compile and execute live Java 21 code on the MinecraftServer thread with direct access to `server`, `bot`, `level`, and `bindings`.", mapOf("code" to ("string" to "Java 21 method body returning an Object"), "imports" to ("string" to "Optional import lines")), listOf("code")))
        }
    }

    /** Test helper to reset singleton state cleanly in JUnit tests. */
    internal fun resetForTests() {
        synchronized(lock) {
            pendingCommands.clear()
            pendingChats.clear()
            inflightFutures.clear()
            lastHeartbeatMs = 0L
            sessionId = ""
            telemetrySummary = ""
            telemetryJson = JSONObject()
            boundWorkspaceDir = null
        }
    }
}
