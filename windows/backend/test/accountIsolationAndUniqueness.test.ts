import { describe, expect, it } from "vitest";
import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import { NodeAccountStore } from "../src/nodeAccountStore";
import { NodeConversationStore } from "../src/nodeConversationStore";

function makeTempDir(prefix: string): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

describe("AccountIsolationAndUniqueness", () => {
  it("switchingExternalAccountsPreservesDistinctUniqueUsernamesAndTags", () => {
    const dir = makeTempDir("acct-isolation-test-");
    try {
      const store = new NodeAccountStore(dir);

      const resA = store.bindOrSyncExternalAccount({
        uidRaw: "fb_uid_alpha_001",
        emailRaw: "alpha@example.com",
        requestedUsernameRaw: "AlphaBot",
        strictClaim: true,
      });
      expect(resA.status).toBe(200);
      const accA = resA.body.account as Record<string, unknown>;
      expect(accA.id).toBe("fb_uid_alpha_001");
      expect(accA.username).toBe("AlphaBot");
      expect(accA.usernameLocked).toBe(true);

      // Account B attempts to claim same username (case-insensitive) -> 409
      const conflict = store.bindOrSyncExternalAccount({
        uidRaw: "fb_uid_beta_002",
        emailRaw: "beta@example.com",
        requestedUsernameRaw: "alphabot",
        strictClaim: true,
      });
      expect(conflict.status).toBe(409);

      // Account B passively logs in carrying poisoned requestedUsernameRaw = "AlphaBot"
      const resB = store.bindOrSyncExternalAccount({
        uidRaw: "fb_uid_beta_002",
        emailRaw: "beta@example.com",
        requestedUsernameRaw: "AlphaBot",
        strictClaim: false,
      });
      expect(resB.status).toBe(200);
      const accB = resB.body.account as Record<string, unknown>;
      expect(accB.id).toBe("fb_uid_beta_002");
      expect(accB.username).toBe("beta");
      expect(String(accA.username).toLowerCase()).not.toBe(String(accB.username).toLowerCase());
      expect(accA.tag).not.toBe(accB.tag);

      // Switching back to Account A keeps "AlphaBot" untouched
      const resA2 = store.bindOrSyncExternalAccount({
        uidRaw: "fb_uid_alpha_001",
        emailRaw: "alpha@example.com",
        requestedUsernameRaw: "beta",
        strictClaim: false,
      });
      expect(resA2.status).toBe(200);
      expect((resA2.body.account as Record<string, unknown>).username).toBe("AlphaBot");
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it("lockedAccountCannotChangeStaticUsernameAndTagsNeverCollide", () => {
    const dir = makeTempDir("acct-tag-unique-test-");
    try {
      const store = new NodeAccountStore(dir);

      const r1 = store.register({
        rawUsername: "FirstOwner",
        password: "password123",
        email: "first@example.com",
        preferredClientId: "uid_one",
        preferredTag: "4242",
      });
      expect(r1.status).toBe(200);
      expect((r1.body.account as Record<string, unknown>).tag).toBe("4242");

      // Local registration #2 requesting the SAME tag 4242 must get a different tag
      const r2 = store.register({
        rawUsername: "SecondMember",
        password: "password123",
        email: "second@example.com",
        preferredClientId: "uid_two",
        preferredTag: "4242",
      });
      expect(r2.status).toBe(200);
      expect((r2.body.account as Record<string, unknown>).tag).not.toBe("4242");

      const r3 = store.bindOrSyncExternalAccount({
        uidRaw: "uid_three",
        emailRaw: "third@example.com",
        authDisplayNameRaw: "ThirdUser#4242",
      });
      expect(r3.status).toBe(200);
      const acc3 = r3.body.account as Record<string, unknown>;
      expect(acc3.username).toBe("ThirdUser");
      expect(acc3.usernameLocked).toBe(true);
      expect(acc3.tag).not.toBe("4242");

      const rename = store.bindOrSyncExternalAccount({
        uidRaw: "uid_three",
        emailRaw: "third@example.com",
        requestedUsernameRaw: "RenamedUser",
        strictClaim: true,
      });
      expect(rename.status).toBe(409);

      expect(store.isUsernameAvailable("FirstOwner")).toBe(false);
      expect(store.isUsernameAvailable("FirstOwner", "uid_one")).toBe(true);
      expect(store.isUsernameAvailable("BrandNewHandle")).toBe(true);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it("conversationStoreScrubsPoisonedDuplicateUsernameFromDifferentUserId", () => {
    const dir = makeTempDir("conv-dedupe-test-");
    try {
      const convStore = new NodeConversationStore(dir);
      convStore.upsertUser({
        id: "uid_victim",
        tag: "1111",
        name: "Spamton#1111",
        color: "#8ab4f8",
        avatar: "",
      });
      convStore.upsertUser({
        id: "uid_owner",
        tag: "2222",
        name: "Spamton#2222",
        color: "#f472b6",
        avatar: "",
      });
      const users = convStore.listUsers();
      expect(users).toHaveLength(2);
      const owner = users.find((u) => u.id === "uid_owner");
      const victim = users.find((u) => u.id === "uid_victim");
      expect(owner?.name).toBe("Spamton#2222");
      expect(victim?.name).toBe("Client#1111");
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
});
