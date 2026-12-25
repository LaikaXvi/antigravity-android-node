import { describe, expect, it } from "vitest";
import { WindowsShellManager, normalizeAdbInvocation } from "../src/windowsShellManager";

describe("WindowsShell (mirroring ShizukuRawShellTest)", () => {
  it("normalizeAdbInvocationStripsPrefixAndSynthesizesDaemonQueries", () => {
    const [cmd1, syn1] = normalizeAdbInvocation("adb shell dumpsys battery");
    expect(cmd1).toBe("dumpsys battery");
    expect(syn1).toBeNull();

    const [cmd2, syn2] = normalizeAdbInvocation("adb -d -s emulator-5554 shell pm list packages -3");
    expect(cmd2).toBe("pm list packages -3");
    expect(syn2).toBeNull();

    const [cmd3, syn3] = normalizeAdbInvocation("adb devices -l");
    expect(cmd3).toBeNull();
    expect(syn3).toContain("shizuku-local\tdevice");

    const [cmd4, syn4] = normalizeAdbInvocation("adb logcat");
    expect(cmd4).toBe("logcat -d -t 200");
    expect(syn4).toBeNull();

    const [cmd5, syn5] = normalizeAdbInvocation("getprop ro.build.fingerprint");
    expect(cmd5).toBe("getprop ro.build.fingerprint");
    expect(syn5).toBeNull();
  });

  it("execRawAndStatefulInteractiveSessionLifecycle", async () => {
    const mgr = new WindowsShellManager();
    const status = mgr.getStatusJson();
    expect(status.ok).toBe(true);
    expect(status.available).toBe(true);

    // 1. Stateless raw command execution with custom env + stdin
    const execRes = await mgr.execRaw({
      command: 'read line; printf "ECHO:%s:%s" "$ATM_TAG" "$line"',
      env: { ATM_TAG: "SHIZUKU_RAW" },
      stdin: "hello_adb\n",
      timeoutMs: 5_000,
    });
    expect(execRes.ok).toBe(true);
    expect(execRes.exitCode).toBe(0);
    expect(execRes.stdout).toBe("ECHO:SHIZUKU_RAW:hello_adb");

    // 2. Timeout enforcement on hung commands
    const timeoutRes = await mgr.execRaw({
      command: "sleep 5",
      timeoutMs: 300,
    });
    expect(timeoutRes.ok).toBe(false);
    expect(timeoutRes.timedOut).toBe(true);

    // 3. Stateful interactive shell session preserving shell variables
    const openRes = await mgr.openSessionJson({
      initCommand: "SESSION_VAR=persistent_ok",
    });
    expect(openRes.ok).toBe(true);
    const sid = String(openRes.sessionId);
    expect(sid.startsWith("shz_")).toBe(true);

    const writeRes = await mgr.writeSessionJson({
      sessionId: sid,
      command: "echo STATE:$SESSION_VAR",
      waitMs: 1_500,
      since: 0,
    });
    expect(writeRes.ok).toBe(true);
    let combined = String(writeRes.output ?? "");
    let cursor = Number(writeRes.nextSeq ?? 0);
    if (!combined.includes("STATE:persistent_ok")) {
      const poll2 = await mgr.pollSessionJson({
        sessionId: sid,
        since: cursor,
        waitMs: 1_500,
      });
      combined += String(poll2.output ?? "");
    }
    expect(combined).toContain("STATE:persistent_ok");

    const listRes = mgr.listSessionsJson();
    expect((listRes.sessions as unknown[]).length).toBe(1);

    const closeRes = mgr.closeSessionJson(sid);
    expect(closeRes.ok).toBe(true);
  });
});
