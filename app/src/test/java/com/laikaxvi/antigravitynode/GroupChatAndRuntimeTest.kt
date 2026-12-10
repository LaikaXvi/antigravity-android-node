package com.laikaxvi.antigravitynode

import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class GroupChatAndRuntimeTest {

    @get:Rule
    val tmpDir = TemporaryFolder()

    @Test
    fun accountRegistrationSupportsEmailStaticUsernameColorAndAvatar() {
        val store = NodeAccountStore(tmpDir.root)
        val avatarData = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQ=="
        val (code, resp) = store.register(
            rawUsername = "Layla",
            password = "secret123",
            email = "layla@example.com",
            preferredColor = "#F472B6",
            preferredAvatar = avatarData
        )
        assertEquals(200, code)
        assertTrue(resp.optBoolean("ok"))
        val token = resp.optString("sessionToken")
        assertTrue(token.startsWith("agsess_"))
        val acc = resp.getJSONObject("account")
        assertEquals("Layla", acc.optString("username"))
        assertEquals("layla@example.com", acc.optString("email"))
        assertEquals("#F472B6", acc.optString("color"))
        assertEquals(avatarData, acc.optString("avatar"))
        assertTrue(acc.optString("displayName").startsWith("Layla#"))

        // Login works by email or username
        val (emailLoginCode, _) = store.login("layla@example.com", "secret123")
        assertEquals(200, emailLoginCode)
        val (userLoginCode, _) = store.login("Layla", "secret123")
        assertEquals(200, userLoginCode)

        // Accent color and avatar can be updated, while username stays static
        val newAvatar = "data:image/png;base64,iVBORw0KGgo="
        val (updCode, updResp) = store.updateSettings(
            sessionToken = token,
            settingsPatch = JSONObject().put("compact", true),
            newColor = "#34D399",
            newAvatar = newAvatar
        )
        assertEquals(200, updCode)
        val updated = updResp.getJSONObject("account")
        assertEquals("Layla", updated.optString("username"))
        assertEquals("#34D399", updated.optString("color"))
        assertEquals(newAvatar, updated.optString("avatar"))
    }

    @Test
    fun groupChatPreservesSlideoutClientTagAvatarsAndTypingIndicators() {
        val convStore = NodeConversationStore(tmpDir.root)
        val slideoutPeer = convStore.parseSender(
            JSONObject()
                .put("id", "cli_slideout01")
                .put("tag", "4821")
                .put("name", "Client")
                .put("color", "#C58AF9")
        )!!
        assertEquals("Client#4821", slideoutPeer.name)

        val androidUser = convStore.parseSender(
            JSONObject()
                .put("id", "cli_android01")
                .put("tag", "1029")
                .put("name", "Layla")
                .put("color", "#8AB4F8")
                .put("avatar", "data:image/jpeg;base64,/9j/4AAQ==")
        )!!
        assertEquals("Layla#1029", androidUser.name)

        val cid = convStore.appendUserOnlyMessage("room-1", "Hey from slideout!", slideoutPeer, null)
        convStore.setTyping(cid, slideoutPeer, isTyping = true)

        val typingForAndroid = convStore.getTyping(cid, excludeUserId = androidUser.id)
        assertEquals(1, typingForAndroid.length())
        assertEquals("Client#4821", typingForAndroid.getJSONObject(0).optString("name"))
        assertEquals("#C58AF9", typingForAndroid.getJSONObject(0).optString("color"))

        // Exclude self works
        assertEquals(0, convStore.getTyping(cid, excludeUserId = slideoutPeer.id).length())

        // Sending a message clears typing for that sender and preserves avatar/color
        convStore.appendUserOnlyMessage(cid, "Hey back!", androidUser, null)
        val conv = convStore.getConversation(cid)!!
        val msgs = conv.getJSONArray("messages")
        assertEquals(2, msgs.length())
        assertEquals("Client#4821", msgs.getJSONObject(0).optString("senderName"))
        assertEquals("#C58AF9", msgs.getJSONObject(0).optString("senderColor"))
        assertEquals("Layla#1029", msgs.getJSONObject(1).optString("senderName"))
        assertEquals("data:image/jpeg;base64,/9j/4AAQ==", msgs.getJSONObject(1).optString("senderAvatar"))
        assertTrue(conv.optBoolean("isGroup"))
    }

    @Test
    fun applyEnvFileInsideProotDoesNotPolluteLdLibraryPathOrPath() {
        val ws = File(tmpDir.root, "ws").apply { mkdirs() }
        val bin = File(tmpDir.root, "bin").apply { mkdirs() }
        val ext = ExtensibleToolManager(
            workspaceDir = ws,
            pythonBin = File(bin, "libpy3.so"),
            sitePackagesDir = File(tmpDir.root, "site"),
            binDir = bin,
            agyBinary = File(bin, "libagy.so")
        )
        ext.envFile.parentFile?.mkdirs()
        ext.envFile.writeText(
            "export LD_LIBRARY_PATH=\"/bad/host/lib:/system/lib64\"\n" +
                "export PATH=\"/bad/host/bin:\$PATH\"\n" +
                "export CUSTOM_FLAG=\"ok\"\n",
            Charsets.UTF_8
        )

        val env = LinkedHashMap<String, String>()
        env["PATH"] = "/usr/local/bin:/usr/bin:/bin"
        ext.applyEnvFile(env, insideProot = true)

        assertNull("LD_LIBRARY_PATH must not be injected into proot", env["LD_LIBRARY_PATH"])
        assertEquals("/usr/local/bin:/usr/bin:/bin", env["PATH"])
        assertEquals("ok", env["CUSTOM_FLAG"])
    }
}
