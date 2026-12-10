package com.laikaxvi.antigravitynode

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
 * store for Antigravity Node.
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
            tmp.renameTo(accountsFile)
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
            tmp.renameTo(sessionsFile)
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
                return 409 to JSONObject().put("ok", false).put("error", "Username \"$username\" is already registered on this node.")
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
            val tag = if (Regex("^\\d{4}$").matches(preferredTag.trim())) preferredTag.trim() else tagFor(id)
            val color = if (Regex("^#[0-9a-fA-F]{6}$").matches(preferredColor.trim())) preferredColor.trim() else colorFor(id)
            val avatar = cleanAvatar(preferredAvatar)
            val salt = randomHex(16)
            val hash = sha256Hex("$salt:$password")

            val acc = JSONObject().apply {
                put("id", id)
                put("tag", tag)
                put("username", username)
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

    private fun verifyFirebaseIdToken(idToken: String): JSONObject? {
        val now = System.currentTimeMillis()
        val cached = firebaseCache[idToken]
        if (cached != null && cached.expiresAt > now) {
            return try { JSONObject(cached.accountJson) } catch (_: Exception) { null }
        }
        return try {
            val lookupUrl = URL("https://identitytoolkit.googleapis.com/v1/accounts:lookup?key=$FIREBASE_WEB_API_KEY")
            val conn = (lookupUrl.openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 6000
                readTimeout = 6000
                doOutput = true
                setRequestProperty("Content-Type", "application/json")
            }
            conn.outputStream.use { os ->
                os.write(JSONObject().put("idToken", idToken).toString().toByteArray(Charsets.UTF_8))
            }
            if (conn.responseCode !in 200..299) return null
            val respText = conn.inputStream.bufferedReader(Charsets.UTF_8).readText()
            val users = JSONObject(respText).optJSONArray("users") ?: return null
            val fbUser = users.optJSONObject(0) ?: return null
            val uid = fbUser.optString("localId").trim()
            if (uid.isBlank()) return null
            val email = fbUser.optString("email").trim()
            var username = cleanUsername(fbUser.optString("displayName").ifBlank { email.substringBefore("@") })
            if (username.isBlank()) username = "Client"
            var tag = tagFor(uid)
            var color = colorFor(uid)
            var avatar = ""
            var role = "member"
            var groups = JSONArray().put("members")

            // Try reading role/profile from Firestore /users/{uid}
            try {
                val fsUrl = URL("https://firestore.googleapis.com/v1/projects/$FIREBASE_PROJECT_ID/databases/(default)/documents/users/$uid")
                val fsConn = (fsUrl.openConnection() as HttpURLConnection).apply {
                    requestMethod = "GET"
                    connectTimeout = 4000
                    readTimeout = 4000
                    setRequestProperty("Authorization", "Bearer $idToken")
                }
                if (fsConn.responseCode in 200..299) {
                    val doc = JSONObject(fsConn.inputStream.bufferedReader(Charsets.UTF_8).readText())
                    val fields = doc.optJSONObject("fields")
                    if (fields != null) {
                        val fsRole = fields.optJSONObject("role")?.optString("stringValue")?.trim()?.lowercase().orEmpty()
                        if (fsRole in validRoles) role = fsRole
                        val fsName = fields.optJSONObject("username")?.optString("stringValue")?.trim().orEmpty()
                        if (fsName.isNotBlank()) username = cleanUsername(fsName)
                        val fsTag = fields.optJSONObject("tag")?.optString("stringValue")?.trim().orEmpty()
                        if (Regex("^\\d{4}$").matches(fsTag)) tag = fsTag
                        val fsColor = fields.optJSONObject("color")?.optString("stringValue")?.trim().orEmpty()
                        if (Regex("^#[0-9a-fA-F]{6}$").matches(fsColor)) color = fsColor
                        val fsAvatar = fields.optJSONObject("avatar")?.optString("stringValue")?.trim().orEmpty()
                        if (fsAvatar.isNotBlank()) avatar = cleanAvatar(fsAvatar)
                        val fsGroups = fields.optJSONObject("groups")?.optJSONObject("arrayValue")?.optJSONArray("values")
                        if (fsGroups != null && fsGroups.length() > 0) {
                            val gArr = JSONArray()
                            for (i in 0 until fsGroups.length()) {
                                val g = fsGroups.optJSONObject(i)?.optString("stringValue")?.trim().orEmpty()
                                if (g.isNotBlank()) gArr.put(g)
                            }
                            if (gArr.length() > 0) groups = gArr
                        }
                    }
                }
            } catch (_: Exception) {
                // Firestore optional / not yet enabled; default role=member
            }

            val perms = JSONArray()
            for (p in permissionsForRole(role)) perms.put(p)
            val acc = JSONObject().apply {
                put("id", uid)
                put("tag", tag)
                put("username", username)
                put("displayName", "$username#$tag")
                put("email", email)
                put("color", color)
                put("avatar", avatar)
                put("role", role)
                put("groups", groups)
                put("permissions", perms)
                put("provider", "firebase")
            }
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
