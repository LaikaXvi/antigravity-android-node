package com.laikaxvi.atmosphere

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.file.Files

class AccountIsolationAndUniquenessTest {

    @Test
    fun switchingExternalAccountsPreservesDistinctUniqueUsernamesAndTags() {
        val dir = Files.createTempDirectory("acct-isolation-test").toFile()
        try {
            val store = NodeAccountStore(dir)

            // Account A claims static username "AlphaBot"
            val (codeA, respA) = store.bindOrSyncExternalAccount(
                uidRaw = "fb_uid_alpha_001",
                emailRaw = "alpha@example.com",
                requestedUsernameRaw = "AlphaBot",
                strictClaim = true
            )
            assertEquals(200, codeA)
            val accA = respA.optJSONObject("account")!!
            assertEquals("fb_uid_alpha_001", accA.optString("id"))
            assertEquals("AlphaBot", accA.optString("username"))
            assertTrue(accA.optBoolean("usernameLocked"))

            // Account B attempts to claim the exact same username (case-insensitive) -> must 409
            val (conflictCode, _) = store.bindOrSyncExternalAccount(
                uidRaw = "fb_uid_beta_002",
                emailRaw = "beta@example.com",
                requestedUsernameRaw = "alphabot",
                strictClaim = true
            )
            assertEquals(409, conflictCode)

            // Account B passively logs in while carrying a poisoned requestedUsernameRaw = "AlphaBot"
            // -> must NOT inherit "AlphaBot"; must fall back cleanly to its own unique email prefix
            val (codeB, respB) = store.bindOrSyncExternalAccount(
                uidRaw = "fb_uid_beta_002",
                emailRaw = "beta@example.com",
                requestedUsernameRaw = "AlphaBot",
                strictClaim = false
            )
            assertEquals(200, codeB)
            val accB = respB.optJSONObject("account")!!
            assertEquals("fb_uid_beta_002", accB.optString("id"))
            assertEquals("beta", accB.optString("username"))
            assertNotEquals(accA.optString("username").lowercase(), accB.optString("username").lowercase())
            assertNotEquals(accA.optString("tag"), accB.optString("tag"))

            // Switching back to Account A keeps "AlphaBot" untouched even if Account B's name is passed passively
            val (codeA2, respA2) = store.bindOrSyncExternalAccount(
                uidRaw = "fb_uid_alpha_001",
                emailRaw = "alpha@example.com",
                requestedUsernameRaw = "beta",
                strictClaim = false
            )
            assertEquals(200, codeA2)
            assertEquals("AlphaBot", respA2.optJSONObject("account")!!.optString("username"))
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun lockedAccountCannotChangeStaticUsernameAndTagsNeverCollide() {
        val dir = Files.createTempDirectory("acct-tag-unique-test").toFile()
        try {
            val store = NodeAccountStore(dir)

            // Local registration #1 with explicit tag 4242
            val (c1, r1) = store.register(
                rawUsername = "FirstOwner",
                password = "password123",
                email = "first@example.com",
                preferredClientId = "uid_one",
                preferredTag = "4242"
            )
            assertEquals(200, c1)
            assertEquals("4242", r1.optJSONObject("account")!!.optString("tag"))

            // Local registration #2 requesting the SAME tag 4242 must receive a DIFFERENT unique 4-digit tag
            val (c2, r2) = store.register(
                rawUsername = "SecondMember",
                password = "password123",
                email = "second@example.com",
                preferredClientId = "uid_two",
                preferredTag = "4242"
            )
            assertEquals(200, c2)
            assertNotEquals("4242", r2.optJSONObject("account")!!.optString("tag"))

            // External account with Firebase displayName "ThirdUser#4242" also gets a non-colliding tag
            val (c3, r3) = store.bindOrSyncExternalAccount(
                uidRaw = "uid_three",
                emailRaw = "third@example.com",
                authDisplayNameRaw = "ThirdUser#4242"
            )
            assertEquals(200, c3)
            val acc3 = r3.optJSONObject("account")!!
            assertEquals("ThirdUser", acc3.optString("username"))
            assertTrue(acc3.optBoolean("usernameLocked"))
            assertNotEquals("4242", acc3.optString("tag"))

            // Attempting to re-claim a different username on an already-locked account must fail with 409
            val (cRename, _) = store.bindOrSyncExternalAccount(
                uidRaw = "uid_three",
                emailRaw = "third@example.com",
                requestedUsernameRaw = "RenamedUser",
                strictClaim = true
            )
            assertEquals(409, cRename)

            assertFalse(store.isUsernameAvailable("FirstOwner"))
            assertTrue(store.isUsernameAvailable("FirstOwner", excludeAccountId = "uid_one"))
            assertTrue(store.isUsernameAvailable("BrandNewHandle"))
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun conversationStoreScrubsPoisonedDuplicateUsernameFromDifferentUserId() {
        val dir = Files.createTempDirectory("conv-dedupe-test").toFile()
        try {
            val convStore = NodeConversationStore(dir)
            // Simulate old poisoned state where uid_victim had uid_owner's username written onto it
            convStore.upsertUser(
                NodeConversationStore.SenderInfo(
                    id = "uid_victim",
                    tag = "1111",
                    name = "Spamton#1111",
                    color = "#8ab4f8",
                    avatar = ""
                )
            )
            // Now uid_owner syncs their authoritative profile "Spamton#2222"
            convStore.upsertUser(
                NodeConversationStore.SenderInfo(
                    id = "uid_owner",
                    tag = "2222",
                    name = "Spamton#2222",
                    color = "#f472b6",
                    avatar = ""
                )
            )
            val users = convStore.listUsers()
            assertEquals(2, users.length())
            var ownerName = ""
            var victimName = ""
            for (i in 0 until users.length()) {
                val u = users.optJSONObject(i)!!
                if (u.optString("id") == "uid_owner") ownerName = u.optString("name")
                if (u.optString("id") == "uid_victim") victimName = u.optString("name")
            }
            assertEquals("Spamton#2222", ownerName)
            assertEquals("Client#1111", victimName)
        } finally {
            dir.deleteRecursively()
        }
    }
}
