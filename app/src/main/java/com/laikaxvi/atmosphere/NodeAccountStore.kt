package com.laikaxvi.atmosphere

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.security.SecureRandom
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import kotlin.math.abs

/**
 * Persistent account, session, cross-session settings sync, and role-based access control (RBAC)
 * store for Atmosphere.
 *
 * Roles:
 *  - owner / developer: full platform permissions (manage_roles, manage_users, execute_tools, host_controls, chat)
 *  - member: standard authenticated user (chat)
 *  - guest: limited user (chat)
 *
 * The first account created on a node automatically receives the "developer" role so the node
 * operator can immediately manage roles and groups for subsequent users.
 */
class NodeAccountStore(baseDir: File) {

    private val accountsFile = File(baseDir, "agy_accounts.json")
    private val sessionsFile = File(baseDir, "agy_sessions.json")
    private val lock = Any()
    private val rng = SecureRandom()

    companion object {
        const val FIREBASE_PROJECT_ID = "bm-01-bde63"
        const val FIREBASE_WEB_API_KEY = "AIzaSyAH88jLmfYbD57DxpRr2y24NmsdHz8mZsI"
    }

    private data class CachedFirebaseUser(val accountJson: String, val expiresAt: Long)
    private val firebaseCache = ConcurrentHashMap<String, CachedFirebaseUser>()

    private val validRoles = setOf("owner", "developer", "member", "guest")
    private val palette = listOf(
        "#8ab4f8", "#f472b6", "#34d399", "#fbbf24", "#c084fc",
        "#38bdf8", "#fb7185", "#4ade80", "#fb923c", "#a78bfa"
    )

    private fun colorFor(seed: String): String = palette[abs(seed.hashCode()) % palette.size]

    private fun tagFor(seed: String): String = (abs(seed.hashCode()) % 10000).toString().padStart(4, '0')

    private fun allocateUniqueTagLocked(seed: String, accounts: List<JSONObject>, excludeId: String = ""): String {
        val taken = accounts
            .filter { it.optString("id") != excludeId }
            .mapNotNull { it.optString("tag").takeIf { t -> Regex("^\\d{4}$").matches(t) } }
            .toSet()
        val base = abs(seed.hashCode()) % 10000
        for (offset in 0 until 10000) {
            val cand = ((base + offset) % 10000).toString().padStart(4, '0')
            if (cand !in taken) return cand
        }
        return tagFor(seed)
    }

    private fun deriveUniqueFallbackUsernameLocked(
        rawBase: String,
        uid: String,
        tag: String,
        accounts: List<JSONObject>
    ): String {
        val takenLower = accounts
            .filter { it.optString("id") != uid }
            .mapNotNull { cleanUsername(it.optString("username")).lowercase().takeIf { u -> u.isNotEmpty() } }
            .toSet()
        val base = cleanUsername(rawBase).ifBlank { "Client" }
        if (base.lowercase() !in takenLower && !base.equals("Client", ignoreCase = true)) return base
        val taggedCandidate = cleanUsername("${base.take(22)}_$tag")
        if (taggedCandidate.lowercase() !in takenLower) return taggedCandidate
        var suffix = 2
        while (suffix < 9999) {
            val cand = cleanUsername("${base.take(21)}_$suffix")
            if (cand.lowercase() !in takenLower) return cand
            suffix++
        }
        return cleanUsername("User_${uid.takeLast(6)}")
    }

    fun isUsernameAvailable(rawUsername: String, excludeAccountId: String = ""): Boolean {
        val cleaned = cleanUsername(rawUsername)
        if (cleaned.length < 2) return false
        synchronized(lock) {
            return loadAccountsLocked().none {
                it.optString("id") != excludeAccountId &&
                    cleanUsername(it.optString("username")).equals(cleaned, ignoreCase = true)
            }
        }
    }

    private fun cleanUsername(raw: String): String =
        raw.trim().replace(Regex("#\\d{4}$"), "").trim().take(27)

    private fun randomHex(bytes: Int): String {
        val buf = ByteArray(bytes)
        rng.nextBytes(buf)
        return buf.joinToString("") { "%02x".format(it) }
    }

    private fun sha256Hex(input: String): String {
        val digest = MessageDigest.getInstance("SHA-256").digest(input.toByteArray(Charsets.UTF_8))
        return digest.joinToString("") { "%02x".format(it) }
    }

    private fun constantTimeEquals(a: String, b: String): Boolean {
        if (a.length != b.length) return false
        var diff = 0
        for (i in a.indices) diff = diff or (a[i].code xor b[i].code)
        return diff == 0
    }

    fun permissionsForRole(role: String): List<String> = when (role.lowercase()) {
        "owner", "developer" -> listOf("chat", "execute_tools", "manage_users", "manage_roles", "host_controls")
        "member" -> listOf("chat")
        else -> listOf("chat")
    }

    private fun loadAccountsLocked(): MutableList<JSONObject> {
        if (!accountsFile.exists()) return mutableListOf()
        return try {
            val arr = JSONArray(accountsFile.readText(Charsets.UTF_8))
            val out = mutableListOf<JSONObject>()
            for (i in 0 until arr.length()) arr.optJSONObject(i)?.let { out.add(it) }
            out
        } catch (_: Exception) {
            mutableListOf()
        }
    }

    private fun saveAccountsLocked(list: List<JSONObject>) {
        try {
            val arr = JSONArray()
            for (a in list) arr.put(a)
            val tmp = File(accountsFile.parentFile, "${accountsFile.name}.tmp")
            tmp.writeText(arr.toString(), Charsets.UTF_8)
            java.nio.file.Files.move(
                tmp.toPath(),
                accountsFile.toPath(),
                java.nio.file.StandardCopyOption.REPLACE_EXISTING
            )
        } catch (e: Exception) {
            NodeLog.add("[auth] Save accounts warning: ${e.message}")
        }
    }

    private fun loadSessionsLocked(): JSONObject {
        if (!sessionsFile.exists()) return JSONObject()
        return try {
            JSONObject(sessionsFile.readText(Charsets.UTF_8))
        } catch (_: Exception) {
            JSONObject()
        }
    }

    private fun saveSessionsLocked(obj: JSONObject) {
        try {
            val tmp = File(sessionsFile.parentFile, "${sessionsFile.name}.tmp")
            tmp.writeText(obj.toString(), Charsets.UTF_8)
            java.nio.file.Files.move(
                tmp.toPath(),
                sessionsFile.toPath(),
                java.nio.file.StandardCopyOption.REPLACE_EXISTING
            )
        } catch (e: Exception) {
            NodeLog.add("[auth] Save sessions warning: ${e.message}")
        }
    }

    private fun cleanAvatar(raw: String?): String {
        val v = raw?.trim().orEmpty()
        if (v.isEmpty()) return ""
        if (v.length > 140_000) return ""
        return if (v.startsWith("data:image/", ignoreCase = true) ||
            v.startsWith("https://", ignoreCase = true) ||
            v.startsWith("http://", ignoreCase = true)
        ) v else ""
    }

    private fun sanitizeAccount(acc: JSONObject): JSONObject {
        val role = acc.optString("role", "member").lowercase()
        val perms = JSONArray()
        for (p in permissionsForRole(role)) perms.put(p)
        val groups = acc.optJSONArray("groups") ?: JSONArray().put(if (role == "developer" || role == "owner") "developers" else "members")
        val settings = acc.optJSONObject("settings") ?: JSONObject()
        val username = acc.optString("username", "Client")
        val tag = acc.optString("tag", tagFor(acc.optString("id", username)))
        return JSONObject().apply {
            put("id", acc.optString("id"))
            put("tag", tag)
            put("username", username)
            put("displayName", "$username#$tag")
            put("usernameLocked", acc.optBoolean("usernameLocked", true))
            put("email", acc.optString("email", ""))
            put("color", acc.optString("color", colorFor(acc.optString("id"))))
            put("avatar", acc.optString("avatar", ""))
            put("role", role)
            put("groups", JSONArray(groups.toString()))
            put("permissions", perms)
            put("settings", JSONObject(settings.toString()))
            put("createdAt", acc.optLong("createdAt", 0L))
            put("lastLoginAt", acc.optLong("lastLoginAt", 0L))
        }
    }

    private fun createSessionLocked(accountId: String): String {
        val sessions = loadSessionsLocked()
        val token = "agsess_" + UUID.randomUUID().toString().replace("-", "") + randomHex(8)
        val now = System.currentTimeMillis()
        sessions.put(token, JSONObject().apply {
            put("accountId", accountId)
            put("createdAt", now)
            put("expiresAt", now + 30L * 24L * 3600L * 1000L) // 30 days
        })
        saveSessionsLocked(sessions)
        return token
    }

    fun hasAnyAccounts(): Boolean = synchronized(lock) { loadAccountsLocked().isNotEmpty() }

    fun register(
        rawUsername: String,
        password: String,
        email: String = "",
        preferredColor: String = "",
        preferredAvatar: String = "",
        preferredClientId: String = "",
        preferredTag: String = "",
        initialSettings: JSONObject? = null
    ): Pair<Int, JSONObject> {
        val username = cleanUsername(rawUsername)
        val cleanEmail = email.trim().lowercase().take(120)
        if (username.length < 2) {
            return 400 to JSONObject().put("ok", false).put("error", "Username must be at least 2 characters.")
        }
        if (cleanEmail.isNotEmpty() && (!cleanEmail.contains("@") || !cleanEmail.contains("."))) {
            return 400 to JSONObject().put("ok", false).put("error", "Enter a valid email address.")
        }
        if (password.length < 4) {
            return 400 to JSONObject().put("ok", false).put("error", "Password must be at least 4 characters.")
        }
        val now = System.currentTimeMillis()
        synchronized(lock) {
            val accounts = loadAccountsLocked()
            if (accounts.any { it.optString("username").equals(username, ignoreCase = true) }) {
                return 409 to JSONObject().put("ok", false).put("error", "Username \"$username\" is already registered on this world.")
            }
            if (cleanEmail.isNotEmpty() && accounts.any { it.optString("email").equals(cleanEmail, ignoreCase = true) }) {
                return 409 to JSONObject().put("ok", false).put("error", "An account with email \"$cleanEmail\" already exists.")
            }
            val isFirst = accounts.isEmpty()
            val role = if (isFirst) "developer" else "member"
            val groups = JSONArray().put(if (isFirst) "developers" else "members")
            val id = preferredClientId.trim().take(48).ifBlank {
                "cli_" + UUID.randomUUID().toString().replace("-", "").take(10)
            }
            if (accounts.any { it.optString("id") == id }) {
                return 409 to JSONObject().put("ok", false).put("error", "Account identifier already exists.")
            }
            val requestedTag = preferredTag.trim()
            val tagTaken = accounts.any { it.optString("tag") == requestedTag }
            val tag = if (Regex("^\\d{4}$").matches(requestedTag) && !tagTaken) {
                requestedTag
            } else {
                allocateUniqueTagLocked(id, accounts, id)
            }
            val color = if (Regex("^#[0-9a-fA-F]{6}$").matches(preferredColor.trim())) preferredColor.trim() else colorFor(id)
            val avatar = cleanAvatar(preferredAvatar)
            val salt = randomHex(16)
            val hash = sha256Hex("$salt:$password")

            val acc = JSONObject().apply {
                put("id", id)
                put("tag", tag)
                put("username", username)
                put("usernameLocked", true)
                put("email", cleanEmail)
                put("color", color)
                put("avatar", avatar)
                put("role", role)
                put("groups", groups)
                put("passwordSalt", salt)
                put("passwordHash", hash)
                put("settings", initialSettings?.let { JSONObject(it.toString()) } ?: JSONObject())
                put("createdAt", now)
                put("lastLoginAt", now)
            }
            accounts.add(acc)
            saveAccountsLocked(accounts)
            val sessionToken = createSessionLocked(id)
            val sanitized = sanitizeAccount(acc)
            return 200 to JSONObject().apply {
                put("ok", true)
                put("sessionToken", sessionToken)
                put("account", sanitized)
            }
        }
    }

    fun login(rawIdentifier: String, password: String): Pair<Int, JSONObject> {
        val trimmed = rawIdentifier.trim()
        val username = cleanUsername(trimmed)
        if (trimmed.isBlank() || password.isBlank()) {
            return 400 to JSONObject().put("ok", false).put("error", "Enter both email/username and password.")
        }
        val now = System.currentTimeMillis()
        synchronized(lock) {
            val accounts = loadAccountsLocked()
            val acc = accounts.firstOrNull {
                val accEmail = it.optString("email").trim()
                (accEmail.isNotBlank() && accEmail.equals(trimmed, ignoreCase = true)) ||
                    it.optString("username").equals(username, ignoreCase = true) ||
                    "${it.optString("username")}#${it.optString("tag")}".equals(trimmed, ignoreCase = true)
            } ?: return 401 to JSONObject().put("ok", false).put("error", "Invalid credentials.")

            val salt = acc.optString("passwordSalt")
            val expected = acc.optString("passwordHash")
            val actual = sha256Hex("$salt:$password")
            if (!constantTimeEquals(expected, actual)) {
                return 401 to JSONObject().put("ok", false).put("error", "Invalid credentials.")
            }
            acc.put("lastLoginAt", now)
            saveAccountsLocked(accounts)
            val sessionToken = createSessionLocked(acc.optString("id"))
            return 200 to JSONObject().apply {
                put("ok", true)
                put("sessionToken", sessionToken)
                put("account", sanitizeAccount(acc))
            }
        }
    }

    /**
     * Binds or updates an external (Firebase Auth) account keyed strictly by its immutable `uid`,
     * enforcing 1-to-1 uniqueness of `id`, `username` (case-insensitive), and 4-digit `tag` across
     * all accounts on this node so switching accounts can never poison or duplicate another user's identity.
     */
    fun bindOrSyncExternalAccount(
        uidRaw: String,
        emailRaw: String,
        authDisplayNameRaw: String = "",
        requestedUsernameRaw: String = "",
        strictClaim: Boolean = false,
        preferredColor: String = "",
        preferredAvatar: String? = null,
        settingsPatch: JSONObject? = null,
        externalRoleHint: String = "",
        externalGroupsHint: JSONArray? = null
    ): Pair<Int, JSONObject> {
        val uid = uidRaw.trim()
        if (uid.isBlank()) {
            return 400 to JSONObject().put("ok", false).put("error", "Missing account UID.")
        }
        val email = emailRaw.trim().lowercase().take(120)
        val authTagMatch = Regex("#(\\d{4})$").find(authDisplayNameRaw.trim())?.groupValues?.getOrNull(1).orEmpty()
        val authUsername = cleanUsername(authDisplayNameRaw)
        val requestedUsername = cleanUsername(requestedUsernameRaw)
        val now = System.currentTimeMillis()

        synchronized(lock) {
            val accounts = loadAccountsLocked()
            val existing = accounts.firstOrNull { it.optString("id") == uid }
            val otherTakenNames = accounts
                .filter { it.optString("id") != uid }
                .mapNotNull { cleanUsername(it.optString("username")).lowercase().takeIf { n -> n.isNotEmpty() } }
                .toSet()

            if (strictClaim) {
                if (requestedUsername.length < 2) {
                    return 400 to JSONObject().put("ok", false).put("error", "Username must be at least 2 characters.")
                }
                if (existing != null && existing.optBoolean("usernameLocked", false) &&
                    !cleanUsername(existing.optString("username")).equals(requestedUsername, ignoreCase = true)
                ) {
                    return 409 to JSONObject().put("ok", false).put("error", "This account already has a permanent static username.")
                }
                if (requestedUsername.lowercase() in otherTakenNames) {
                    return 409 to JSONObject().put("ok", false).put("error", "Username \"$requestedUsername\" is already claimed by another account.")
                }
            }

            if (email.isNotEmpty() && accounts.any { it.optString("id") != uid && it.optString("email").equals(email, ignoreCase = true) }) {
                return 409 to JSONObject().put("ok", false).put("error", "An account with email \"$email\" is already bound to a different UID.")
            }

            val acc = if (existing != null) {
                val curTag = existing.optString("tag").takeIf { t ->
                    Regex("^\\d{4}$").matches(t) && accounts.none { it.optString("id") != uid && it.optString("tag") == t }
                } ?: allocateUniqueTagLocked(authTagMatch.ifBlank { uid }, accounts, uid)
                existing.put("tag", curTag)
                if (email.isNotEmpty()) existing.put("email", email)

                val wasLocked = existing.optBoolean("usernameLocked", false)
                val curName = cleanUsername(existing.optString("username"))
                val curCollides = curName.isBlank() || curName.lowercase() in otherTakenNames
                when {
                    strictClaim && (!wasLocked || curCollides) -> {
                        existing.put("username", requestedUsername)
                        existing.put("usernameLocked", true)
                    }
                    !wasLocked && authUsername.length >= 2 && authUsername.lowercase() !in otherTakenNames -> {
                        existing.put("username", authUsername)
                        existing.put("usernameLocked", true)
                    }
                    curCollides -> {
                        val candidate = authUsername.takeIf { it.length >= 2 && it.lowercase() !in otherTakenNames }
                            ?: requestedUsername.takeIf { it.length >= 2 && it.lowercase() !in otherTakenNames }
                            ?: deriveUniqueFallbackUsernameLocked(email.substringBefore("@"), uid, curTag, accounts)
                        existing.put("username", candidate)
                        existing.put("usernameLocked", authUsername.length >= 2 && candidate.equals(authUsername, ignoreCase = true))
                    }
                }

                if (Regex("^#[0-9a-fA-F]{6}$").matches(preferredColor.trim())) {
                    existing.put("color", preferredColor.trim())
                }
                if (preferredAvatar != null) {
                    existing.put("avatar", cleanAvatar(preferredAvatar))
                }
                if (externalRoleHint in validRoles && existing.optString("role") != "owner") {
                    existing.put("role", externalRoleHint)
                }
                if (externalGroupsHint != null && externalGroupsHint.length() > 0) {
                    existing.put("groups", externalGroupsHint)
                }
                if (settingsPatch != null) {
                    val merged = existing.optJSONObject("settings") ?: JSONObject()
                    val keys = settingsPatch.keys()
                    while (keys.hasNext()) {
                        val k = keys.next()
                        merged.put(k, settingsPatch.get(k))
                    }
                    existing.put("settings", merged)
                }
                existing.put("lastLoginAt", now)
                existing
            } else {
                val isFirst = accounts.isEmpty()
                val role = when {
                    externalRoleHint in validRoles -> externalRoleHint
                    isFirst -> "developer"
                    else -> "member"
                }
                val groups = externalGroupsHint?.takeIf { it.length() > 0 }
                    ?: JSONArray().put(if (role == "developer" || role == "owner") "developers" else "members")
                val preferredTag = authTagMatch.takeIf { t ->
                    Regex("^\\d{4}$").matches(t) && accounts.none { it.optString("tag") == t }
                }
                val tag = preferredTag ?: allocateUniqueTagLocked(uid, accounts, uid)

                val chosenValid = when {
                    strictClaim -> requestedUsername
                    authUsername.length >= 2 && authUsername.lowercase() !in otherTakenNames -> authUsername
                    requestedUsername.length >= 2 && requestedUsername.lowercase() !in otherTakenNames -> requestedUsername
                    else -> ""
                }
                val finalUsername = chosenValid.ifBlank {
                    deriveUniqueFallbackUsernameLocked(email.substringBefore("@"), uid, tag, accounts)
                }
                val locked = strictClaim || (authUsername.length >= 2 && finalUsername.equals(authUsername, ignoreCase = true))
                val color = if (Regex("^#[0-9a-fA-F]{6}$").matches(preferredColor.trim())) preferredColor.trim() else colorFor(uid)
                val avatar = cleanAvatar(preferredAvatar)

                JSONObject().apply {
                    put("id", uid)
                    put("tag", tag)
                    put("username", finalUsername)
                    put("usernameLocked", locked)
                    put("email", email)
                    put("color", color)
                    put("avatar", avatar)
                    put("role", role)
                    put("groups", groups)
                    put("provider", "firebase")
                    put("settings", settingsPatch?.let { JSONObject(it.toString()) } ?: JSONObject())
                    put("createdAt", now)
                    put("lastLoginAt", now)
                }.also { accounts.add(it) }
            }

            saveAccountsLocked(accounts)
            val sanitized = sanitizeAccount(acc).apply { put("provider", "firebase") }
            return 200 to JSONObject().apply {
                put("ok", true)
                put("account", sanitized)
            }
        }
    }

    private fun lookupFirebaseIdentity(idToken: String): JSONObject? {
        val lookupUrl = URL("https://identitytoolkit.googleapis.com/v1/accounts:lookup?key=$FIREBASE_WEB_API_KEY")
        val conn = (lookupUrl.openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = 6000
            readTimeout = 6000
            doOutput = true
            setRequestProperty("Content-Type", "application/json")
        }
        return try {
            conn.outputStream.use { os ->
                os.write(JSONObject().put("idToken", idToken).toString().toByteArray(Charsets.UTF_8))
            }
            if (conn.responseCode !in 200..299) return null
            val respText = conn.inputStream.bufferedReader(Charsets.UTF_8).readText()
            JSONObject(respText).optJSONArray("users")?.optJSONObject(0)
        } finally {
            try { conn.disconnect() } catch (_: Exception) {}
        }
    }

    fun syncFirebaseAccount(
        idTokenRaw: String?,
        requestedUsername: String = "",
        strictClaim: Boolean = false,
        preferredColor: String = "",
        preferredAvatar: String? = null,
        settingsPatch: JSONObject? = null
    ): Pair<Int, JSONObject> {
        val idToken = idTokenRaw?.trim().orEmpty()
        if (idToken.isBlank()) {
            return 401 to JSONObject().put("ok", false).put("error", "Missing Firebase ID token.")
        }
        val fbUser = try {
            lookupFirebaseIdentity(idToken)
        } catch (e: Exception) {
            NodeLog.add("[auth] Firebase token lookup failed: ${e.message}")
            null
        } ?: return 401 to JSONObject().put("ok", false).put("error", "Invalid or expired Firebase ID token.")

        val uid = fbUser.optString("localId").trim()
        val email = fbUser.optString("email").trim()
        val authDisplayName = fbUser.optString("displayName").trim()
        val (code, resp) = bindOrSyncExternalAccount(
            uidRaw = uid,
            emailRaw = email,
            authDisplayNameRaw = authDisplayName,
            requestedUsernameRaw = requestedUsername,
            strictClaim = strictClaim,
            preferredColor = preferredColor,
            preferredAvatar = preferredAvatar,
            settingsPatch = settingsPatch
        )
        if (code == 200) {
            resp.optJSONObject("account")?.let { acc ->
                firebaseCache[idToken] = CachedFirebaseUser(acc.toString(), System.currentTimeMillis() + 180_000L)
                if (firebaseCache.size > 64) firebaseCache.clear()
            }
        }
        return code to resp
    }

    private fun verifyFirebaseIdToken(idToken: String): JSONObject? {
        val now = System.currentTimeMillis()
        val cached = firebaseCache[idToken]
        if (cached != null && cached.expiresAt > now) {
            return try { JSONObject(cached.accountJson) } catch (_: Exception) { null }
        }
        return try {
            val fbUser = lookupFirebaseIdentity(idToken) ?: return null
            val uid = fbUser.optString("localId").trim()
            if (uid.isBlank()) return null
            val email = fbUser.optString("email").trim()
            val authDisplayName = fbUser.optString("displayName").trim()
            val (code, resp) = bindOrSyncExternalAccount(
                uidRaw = uid,
                emailRaw = email,
                authDisplayNameRaw = authDisplayName
            )
            if (code != 200) return null
            val acc = resp.optJSONObject("account") ?: return null
            firebaseCache[idToken] = CachedFirebaseUser(acc.toString(), now + 180_000L)
            if (firebaseCache.size > 64) firebaseCache.clear()
            acc
        } catch (e: Exception) {
            NodeLog.add("[auth] Firebase token lookup failed: ${e.message}")
            null
        }
    }

    fun getSessionAccount(sessionToken: String?): JSONObject? {
        val tok = sessionToken?.trim().orEmpty()
        if (tok.isBlank()) return null
        // Firebase ID tokens are JWTs (three dot-separated base64url segments)
        if (!tok.startsWith("agsess_") && tok.count { it == '.' } == 2) {
            return verifyFirebaseIdToken(tok)
        }
        val now = System.currentTimeMillis()
        synchronized(lock) {
            val sessions = loadSessionsLocked()
            val s = sessions.optJSONObject(tok) ?: return null
            if (s.optLong("expiresAt", 0L) < now) {
                sessions.remove(tok)
                saveSessionsLocked(sessions)
                return null
            }
            val accountId = s.optString("accountId")
            val acc = loadAccountsLocked().firstOrNull { it.optString("id") == accountId } ?: return null
            return sanitizeAccount(acc)
        }
    }

    fun logout(sessionToken: String?): Boolean {
        val tok = sessionToken?.trim().orEmpty()
        if (tok.isBlank()) return false
        synchronized(lock) {
            val sessions = loadSessionsLocked()
            if (sessions.has(tok)) {
                sessions.remove(tok)
                saveSessionsLocked(sessions)
                return true
            }
            return false
        }
    }

    fun updateSettings(
        sessionToken: String?,
        settingsPatch: JSONObject?,
        newColor: String = "",
        newAvatar: String? = null
    ): Pair<Int, JSONObject> {
        val tok = sessionToken?.trim().orEmpty()
        if (tok.isBlank()) return 401 to JSONObject().put("ok", false).put("error", "Sign in required.")
        if (!tok.startsWith("agsess_") && tok.count { it == '.' } == 2) {
            return syncFirebaseAccount(
                idTokenRaw = tok,
                preferredColor = newColor,
                preferredAvatar = newAvatar,
                settingsPatch = settingsPatch
            )
        }
        synchronized(lock) {
            val sessions = loadSessionsLocked()
            val s = sessions.optJSONObject(tok)
                ?: return 401 to JSONObject().put("ok", false).put("error", "Session expired. Please sign in again.")
            val accountId = s.optString("accountId")
            val accounts = loadAccountsLocked()
            val acc = accounts.firstOrNull { it.optString("id") == accountId }
                ?: return 404 to JSONObject().put("ok", false).put("error", "Account not found.")

            if (Regex("^#[0-9a-fA-F]{6}$").matches(newColor.trim())) {
                acc.put("color", newColor.trim())
            }
            if (newAvatar != null) {
                acc.put("avatar", cleanAvatar(newAvatar))
            }
            // Username is intentionally static once created and cannot be modified here.
            if (settingsPatch != null) {
                val merged = acc.optJSONObject("settings") ?: JSONObject()
                val keys = settingsPatch.keys()
                while (keys.hasNext()) {
                    val k = keys.next()
                    merged.put(k, settingsPatch.get(k))
                }
                acc.put("settings", merged)
            }
            saveAccountsLocked(accounts)
            return 200 to JSONObject().apply {
                put("ok", true)
                put("account", sanitizeAccount(acc))
            }
        }
    }

    fun listAccounts(): JSONArray = synchronized(lock) {
        val arr = JSONArray()
        for (a in loadAccountsLocked()) {
            arr.put(sanitizeAccount(a))
        }
        arr
    }

    fun hasPermission(sessionToken: String?, permission: String): Boolean {
        val acc = getSessionAccount(sessionToken) ?: return false
        val perms = acc.optJSONArray("permissions") ?: return false
        for (i in 0 until perms.length()) {
            if (perms.optString(i) == permission) return true
        }
        return false
    }

    fun setAccountRole(
        actorSessionToken: String?,
        targetAccountId: String,
        newRoleRaw: String,
        groupsArr: JSONArray? = null
    ): Pair<Int, JSONObject> {
        if (!hasPermission(actorSessionToken, "manage_roles")) {
            return 403 to JSONObject().put("ok", false).put("error", "Forbidden: Developer role required to manage user roles.")
        }
        val newRole = newRoleRaw.trim().lowercase()
        if (newRole !in validRoles) {
            return 400 to JSONObject().put("ok", false).put("error", "Invalid role: $newRoleRaw")
        }
        synchronized(lock) {
            val accounts = loadAccountsLocked()
            val target = accounts.firstOrNull { it.optString("id") == targetAccountId }
                ?: return 404 to JSONObject().put("ok", false).put("error", "Target account not found.")
            target.put("role", newRole)
            if (groupsArr != null) {
                target.put("groups", groupsArr)
            } else {
                val defaultGroup = if (newRole == "developer" || newRole == "owner") "developers" else "${newRole}s"
                target.put("groups", JSONArray().put(defaultGroup))
            }
            saveAccountsLocked(accounts)
            return 200 to JSONObject().apply {
                put("ok", true)
                put("account", sanitizeAccount(target))
            }
        }
    }
}
