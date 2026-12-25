/* Provides window.AndroidNode when not injected by the Electron preload (standalone/headless preview).
   In Electron, preload.ts exposes the real bridge (IPC -> backend). This mock mirrors the full IPC contract
   documented in windows/shell/IPC.md and MainActivity.kt. */
(function () {
  if (window.AndroidNode) return;

  const log = (...a) => console.debug("[mock AndroidNode]", ...a);
  const t0 = Date.now();
  let running = false;
  let targetMode = "local";
  let remoteEndpoint = "";
  let remoteToken = "";
  let skipPermissions = false;
  let cfToken = "";
  let cfHostname = "";
  const pendingAttachments = new Map();
  let toastTimer = null;

  function showToast(msg) {
    if (!msg) return;
    let el = document.getElementById("desktopToast");
    if (!el && document.body) {
      el = document.createElement("div");
      el.id = "desktopToast";
      document.body.appendChild(el);
    }
    if (!el) return;
    el.textContent = String(msg);
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 2000);
  }

  function buildPairUrl(ep, tok, label) {
    return "https://atmosphere.local/pair#ep=" + encodeURIComponent(ep) +
      "&tok=" + encodeURIComponent(tok) +
      "&label=" + encodeURIComponent(label || "Windows PC");
  }

  function buildPairCode(ep, tok, label) {
    try {
      return "atmpair://" + btoa(JSON.stringify({ ep, tok, label: label || "Windows PC" }));
    } catch (_) {
      return "ATM-MOCK";
    }
  }

  function resolveScope(scope) {
    const localEp = "http://127.0.0.1:8766";
    const localTok = "mock-token-0123456789";
    if (scope === "local") return { ep: localEp, tok: localTok, label: "Windows PC", isRemote: false };
    if (scope === "remote" && remoteEndpoint) return { ep: remoteEndpoint, tok: remoteToken, label: "Atmosphere", isRemote: true };
    if (targetMode === "remote" && remoteEndpoint) return { ep: remoteEndpoint, tok: remoteToken, label: "Atmosphere", isRemote: true };
    return { ep: localEp, tok: localTok, label: "Windows PC", isRemote: false };
  }

  const state = () => {
    const localEp = "http://127.0.0.1:8766";
    const localTok = "mock-token-0123456789";
    const isRemoteActive = targetMode === "remote" && !!remoteEndpoint;
    const localPairUrl = buildPairUrl(localEp, localTok, "Windows PC");
    const localPairCode = buildPairCode(localEp, localTok, "Windows PC");
    const remotePairUrl = remoteEndpoint ? buildPairUrl(remoteEndpoint, remoteToken, "Atmosphere") : "";
    const remotePairCode = remoteEndpoint ? buildPairCode(remoteEndpoint, remoteToken, "Atmosphere") : "";
    const activeEp = isRemoteActive ? remoteEndpoint : localEp;
    const activeTok = isRemoteActive ? remoteToken : localTok;
    return {
      port: 8766,
      token: localTok,
      running,
      status: running ? "running" : "stopped",
      targetMode,
      remoteEndpoint,
      remoteToken,
      localEndpoint: localEp,
      localPairCode,
      localPairUrl,
      localQrDataUrl: "",
      remotePairCode,
      remotePairUrl,
      remoteQrDataUrl: "",
      activeEndpoint: activeEp,
      endpoint: running ? activeEp : "",
      activeToken: activeTok,
      activeIsRemote: isRemoteActive,
      pairCode: isRemoteActive ? remotePairCode : localPairCode,
      pairUrl: isRemoteActive ? remotePairUrl : localPairUrl,
      qrDataUrl: "",
      skipPermissions,
      cfToken,
      cfHostname,
      storageGranted: true,
      batteryPct: 100,
      charging: true,
      tempC: 41,
      ramUsedMb: 8120,
      ramTotalMb: 32768,
      uptimeSec: Math.floor((Date.now() - t0) / 1000),
      platform: "win32",
      materialYou: {},
    };
  };

  const push = () => window.applyNativeState && window.applyNativeState(state());
  const con = (html, cls) => window.appendConsoleLine && window.appendConsoleLine(html, cls || "");
  const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  window.addEventListener("DOMContentLoaded", () => {
    setTimeout(push, 50);
    setInterval(push, 3000);
  });

  window.AndroidNode = {
    setSystemBars(_bgHex, _isLight) {},
    requestStateRefresh() { push(); },
    requestStorageAccess() {
      log("openWorkspace");
      showToast("Workspace: %USERPROFILE%\\Atmosphere\\workspace");
    },
    requestBatteryExempt() {},
    toggleNode() {
      running = !running;
      con(running ? "Atmosphere Windows node started (mock) on http://127.0.0.1:8766" : "Atmosphere node stopped (mock)", "line-sys");
      push();
    },
    startSignIn() {
      con("Starting Google AI Ultra auth flow (mock)…", "line-sys");
      showToast("Auth flow started (mock)");
    },
    setSkipPermissions(enabled) {
      skipPermissions = !!enabled;
      con("Auto-approve tools: " + skipPermissions, "line-sys");
      push();
    },
    saveTunnelConfig(token, hostname) {
      cfToken = String(token || "");
      cfHostname = String(hostname || "");
      con(cfToken ? "Saved persistent Cloudflare Named Tunnel (mock)" : "Switched back to Cloudflare Quick Tunnel (mock)", "line-sys");
      showToast("Tunnel config saved");
      push();
    },
    copyPairCode() {
      this.copyPairCodeScoped("active");
    },
    copyPairCodeScoped(scope) {
      const r = resolveScope(scope);
      this.copyText(buildPairCode(r.ep, r.tok, r.label), "Copied atmpair:// code");
    },
    copyPairUrlScoped(scope) {
      const r = resolveScope(scope);
      this.copyText(buildPairUrl(r.ep, r.tok, r.label), "Copied /pair# link");
    },
    copyPairing(asJson) {
      this.copyPairingScoped(!!asJson, "active");
    },
    copyPairingScoped(asJson, scope) {
      const r = resolveScope(scope);
      const text = asJson
        ? JSON.stringify({ endpointUrl: r.ep, apiKey: r.tok, adapter: "http" }, null, 2)
        : r.ep + "\nToken: " + r.tok;
      this.copyText(text, asJson ? "Copied JSON config" : "Copied " + r.ep);
    },
    copyText(text, toastMsg) {
      try {
        navigator.clipboard.writeText(String(text || ""));
      } catch (_) {}
      showToast(toastMsg || "Copied");
    },
    requestShortPair(scope, _forceRefresh) {
      const r = resolveScope(scope);
      setTimeout(() => {
        if (!window.onShortPairState) return;
        if (!r.isRemote && !running) {
          window.onShortPairState({
            ok: false,
            notRunning: true,
            scope: scope || "active",
            endpoint: r.ep,
            error: "Start Node to generate a 6-char code",
          });
        } else {
          window.onShortPairState({
            ok: true,
            scope: scope || "active",
            endpoint: r.ep,
            code: "K7QX2M",
            shortUrl: "is.gd/k7qx2m",
            provider: "is.gd",
          });
        }
      }, 100);
    },
    shareNode(scope) {
      const r = resolveScope(scope);
      this.copyText(r.label + " — " + r.ep + "\nToken: " + r.tok, "Copied shareable pairing info");
    },
    downloadQr(_scope) {
      showToast("QR download available in Electron build");
    },
    scanNodeQr() {
      showToast("Camera QR scan unavailable on desktop; paste atmpair:// code or upload PNG");
    },
    uploadNodeQr() {
      showToast("QR image upload available in Electron build");
    },
    pickChatFiles() {
      showToast("File picker available in Electron build");
    },
    consumePendingAttachment(id) {
      const v = pendingAttachments.get(id) || "";
      pendingAttachments.delete(id);
      return v;
    },
    pairFromCode(raw) {
      log("pairFromCode", raw);
      showToast("Parsed pairing code (mock)");
    },
    setTargetMode(mode) {
      targetMode = mode === "remote" ? "remote" : "local";
      showToast(targetMode === "remote" ? "Chat target: Remote Node" : "Chat target: This Device");
      push();
    },
    onConsoleInput(rawText) {
      const text = String(rawText || "").trim();
      con("&gt; " + esc(text), "line-in");
      if (!text) return;
      if (text.toLowerCase() === "/models") {
        con("  • Gemini Neon (medium) (default)");
        con("  • Atmosphere Local Engine (local-gguf)");
      } else if (text.toLowerCase() === "/reload" || text.toLowerCase() === "/reset") {
        con("Reloaded warm agy session (mock).", "line-ok");
      } else if (text.startsWith("/agy")) {
        con("(mock) agy CLI output for: " + esc(text.slice(4).trim() || "--help"), "line-sys");
      } else {
        con("(mock) ok: " + esc(text), "");
      }
    },
    onConsoleCtrlC() {
      con("^C", "line-sys");
      con("Stopped active agy process (mock).", "line-sys");
    },
    openUrl(url) {
      const u = String(url || "");
      if (u.startsWith("http://") || u.startsWith("https://")) {
        window.open(u, "_blank", "noopener,noreferrer");
      }
    },
  };
})();
