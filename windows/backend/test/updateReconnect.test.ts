import { describe, expect, it } from "vitest";
import { createHmac } from "crypto";
import { PairingHelper } from "../src/pairingHelper";

function expectedHmacHex(secret: string, message: string): string {
  return createHmac("sha256", secret).update(message, "utf8").digest("hex");
}

describe("updateReconnect (PairingHelper beacon & offline codes)", () => {
  it("signedBeaconPayloadIncludesCompatibleTunnelAndLanSignatures", () => {
    const token = "test-secret-token-123";
    const ts = 1_765_000_000_000;
    const raw = PairingHelper.buildSignedBeaconPayload(
      "https://alpha-bravo-charlie-delta.trycloudflare.com",
      token,
      "http://192.168.1.44:8766",
      ts,
    );
    expect(raw).not.toBeNull();
    const obj = JSON.parse(raw!);
    const expectedUrl = "https://alpha-bravo-charlie-delta.trycloudflare.com/chat";
    const expectedLan = "http://192.168.1.44:8766/chat";
    expect(obj.url).toBe(expectedUrl);
    expect(obj.ts).toBe(ts);
    expect(obj.sig).toBe(expectedHmacHex(token, `${expectedUrl}|${ts}`));
    expect(obj.lanUrl).toBe(expectedLan);
    expect(obj.lanSig).toBe(expectedHmacHex(token, `${expectedLan}|${ts}`));
  });

  it("signedBeaconPayloadOmitsLoopbackLanAndRejectsNonHttpsTunnel", () => {
    const raw = PairingHelper.buildSignedBeaconPayload(
      "https://fresh-words-here-now.trycloudflare.com/chat/",
      "tok-abc",
      "http://127.0.0.1:8766/chat",
      1_765_000_000_123,
    );
    expect(raw).not.toBeNull();
    const obj = JSON.parse(raw!);
    expect(obj.url).toBe("https://fresh-words-here-now.trycloudflare.com/chat");
    expect(obj.lanUrl).toBeUndefined();
    expect(obj.lanSig).toBeUndefined();

    expect(
      PairingHelper.buildSignedBeaconPayload("http://192.168.1.44:8766/chat", "tok-abc"),
    ).toBeNull();
  });

  it("offlinePairUrlAndCodeCarryTokenAndLanFallbackWithoutNetworkFetch", () => {
    const ep = "https://steady-robot-world-now.trycloudflare.com/chat";
    const tok = "persistent-token-xyz";
    const lan = "http://192.168.1.77:8766/chat";
    const pairUrl = PairingHelper.buildPairUrl(ep, tok, "Spamton World", lan);
    const pairCode = PairingHelper.buildPairCode(ep, tok, "Spamton World", lan);

    expect(pairUrl.startsWith("https://steady-robot-world-now.trycloudflare.com/pair#")).toBe(true);
    expect(pairCode.startsWith("atmpair://")).toBe(true);
    expect(PairingHelper.parsePairingString(pairUrl)).toEqual([ep, tok]);
    expect(PairingHelper.parsePairingString(pairCode)).toEqual([ep, tok]);

    const details = PairingHelper.parsePairingDetails(pairUrl);
    expect(details?.url).toBe(ep);
    expect(details?.token).toBe(tok);
    expect(details?.lanUrl).toBe(lan);
  });

  it("deriveTunnelBeaconTopicIsDeterministic", () => {
    const t1 = PairingHelper.deriveTunnelBeaconTopic("abc-token");
    const t2 = PairingHelper.deriveTunnelBeaconTopic("  abc-token  ");
    expect(t1).toBe(t2);
    expect(t1.startsWith("atmsync-")).toBe(true);
    expect(t1.length).toBe("atmsync-".length + 24);
  });
});
