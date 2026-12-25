# Atmosphere for Windows — Electron IPC Contract

This document defines the full IPC bridge between the Electron renderer (`windows/ui/index.html`) and the Electron main process (`windows/shell/src/main.ts`), mirroring every `@JavascriptInterface` method and `evaluateJavascript` callback in `app/src/main/java/com/laikaxvi/atmosphere/MainActivity.kt`.

In Electron, `src/preload.ts` exposes `window.AndroidNode` via `contextBridge.exposeInMainWorld`. When `windows/ui/index.html` is opened standalone (without Electron), `windows/ui/bridge-shim.js` provides a compatible mock `window.AndroidNode`.

---

## Renderer → Main (`window.AndroidNode.*`)

| Method | Signature | IPC Channel | Transport | Windows Behavior |
| --- | --- | --- | --- | --- |
| `setSystemBars` | `(bgHex: string, isLight: boolean) => void` | `atmosphere:setSystemBars` | `send` | No-op on standard window chrome (or updates `titleBarOverlay` colors if enabled). |
| `requestStateRefresh` | `() => void` | `atmosphere:requestStateRefresh` | `send` | Triggers immediate push of `applyNativeState`. |
| `requestStorageAccess` | `() => void` | `atmosphere:requestStorageAccess` | `send` | Opens `%USERPROFILE%\Atmosphere\workspace` in Explorer (`shell.openPath`). |
| `requestBatteryExempt` | `() => void` | `atmosphere:requestBatteryExempt` | `send` | No-op on Windows (button hidden in `desktop.css`); `powerSaveBlocker` is managed automatically while node runs. |
| `toggleNode` | `() => void` | `atmosphere:toggleNode` | `send` | Starts/stops the node runtime and toggles `powerSaveBlocker` (`prevent-app-suspension`). |
| `startSignIn` | `() => void` | `atmosphere:startSignIn` | `send` | Triggers Google AI Ultra auth flow and opens browser via `shell.openExternal`. |
| `setSkipPermissions` | `(enabled: boolean) => void` | `atmosphere:setSkipPermissions` | `send` | Updates auto-approve tools setting, restarts warm `agy` process if active, pushes state. |
| `saveTunnelConfig` | `(token: string, hostname: string) => void` | `atmosphere:saveTunnelConfig` | `send` | Saves Cloudflare Named Tunnel config (or clears to revert to Quick Tunnel), reconnects tunnel if running. |
| `copyPairCode` | `() => void` | `atmosphere:copyPairCode` | `send` | Copies `atmpair://` code for `"active"` scope to clipboard. |
| `copyPairCodeScoped` | `(scope: "active" \| "local" \| "remote") => void` | `atmosphere:copyPairCodeScoped` | `send` | Copies `atmpair://` code for the specified scope to clipboard. |
| `copyPairUrlScoped` | `(scope: "active" \| "local" \| "remote") => void` | `atmosphere:copyPairUrlScoped` | `send` | Copies `/pair#...` link for the specified scope to clipboard. |
| `requestShortPair` | `(scope: "active" \| "local" \| "remote", forceRefresh?: boolean) => void` | `atmosphere:requestShortPair` | `send` | Generates or returns cached 6-char short pair code; responds via `onShortPairState`. |
| `shareNode` | `(scope: "active" \| "local" \| "remote") => void` | `atmosphere:shareNode` | `send` | Copies shareable pairing summary (with short pair code if cached) to clipboard. |
| `downloadQr` | `(scope: "active" \| "local" \| "remote") => void` | `atmosphere:downloadQr` | `send` | Opens save dialog or writes QR PNG to `~/Downloads/atmosphere-world-qr-<stamp>.png`. |
| `scanNodeQr` | `() => void` | `atmosphere:scanNodeQr` | `send` | Desktop fallback: logs/notifies user to paste `atmpair://` code or upload a QR image. |
| `uploadNodeQr` | `() => void` | `atmosphere:uploadNodeQr` | `send` | Opens native file dialog filtered to images (`png`, `jpg`, `webp`) to decode a QR code. |
| `pickChatFiles` | `() => void` | `atmosphere:pickChatFiles` | `send` | Opens native multi-file dialog, stages attachments, emits `onNativeAttachmentReady(id)` per file. |
| `consumePendingAttachment` | `(id: string) => string` | `atmosphere:consumePendingAttachment` | `sendSync` | Synchronous pop of staged attachment JSON string (`""` if missing), matching WebView JS bridge contract. |
| `pairFromCode` | `(raw: string) => void` | `atmosphere:pairFromCode` | `send` | Parses `atmpair://` / `/pair#` / raw endpoint+token and saves remote node pairing config. |
| `setTargetMode` | `(mode: "local" \| "remote") => void` | `atmosphere:setTargetMode` | `send` | Switches active chat target between `"local"` (This Device) and `"remote"` (Remote Node). |
| `copyPairing` | `(asJson: boolean) => void` | `atmosphere:copyPairing` | `send` | Copies pairing info (`"active"` scope) as JSON or plain text. |
| `copyPairingScoped` | `(asJson: boolean, scope: "active" \| "local" \| "remote") => void` | `atmosphere:copyPairingScoped` | `send` | Copies pairing info for specified scope as JSON or plain text. |
| `copyText` | `(text: string, toastMsg?: string) => void` | `atmosphere:copyText` | `send` | Writes `text` to OS clipboard via Electron `clipboard.writeText`. |
| `onConsoleInput` | `(rawText: string) => void` | `atmosphere:onConsoleInput` | `send` | Dispatches console input (`/models`, `/reload`, `/reset`, `/agy ...`, or turn prompt) to backend. |
| `onConsoleCtrlC` | `() => void` | `atmosphere:onConsoleCtrlC` | `send` | Sends Ctrl+C to active auth PTY or stops active `agy` process. |
| `openUrl` | `(url: string) => void` | `atmosphere:openUrl` | `send` | Opens `http://` or `https://` URLs in the default external browser (`shell.openExternal`). |

> Note: Android's `switchToNativeUi()` is intentionally omitted on Windows; `index.html` guards it with `if (window.AndroidNode?.switchToNativeUi)`.

---

## Main → Renderer (Events pushed to `window.*`)

`src/preload.ts` subscribes to these IPC channels and invokes the corresponding `window.*` callback if present (matching `MainActivity.kt`'s `evaluateJavascript` calls):

| IPC Channel | Window Callback | Payload |
| --- | --- | --- |
| `atmosphere:event:state` | `window.applyNativeState(state)` | `NativeState` JSON object |
| `atmosphere:event:console` | `window.appendConsoleLine(html, cls)` | `{ html: string; cls: string }` |
| `atmosphere:event:shortPair` | `window.onShortPairState(res)` | `ShortPairState` JSON object |
| `atmosphere:event:attachmentReady` | `window.onNativeAttachmentReady(id)` | `id: string` |

---

## Payload Schemas

### `NativeState`

```ts
export interface NativeState {
  port: number;                  // default 8766
  token: string;                 // local Bearer token
  running: boolean;
  status?: string;               // "running" | "stopped" | "starting"
  targetMode: "local" | "remote";
  localEndpoint: string;
  localPairCode: string;
  localPairUrl: string;
  localQrDataUrl: string;
  remoteEndpoint: string;
  remoteToken: string;
  remotePairCode: string;
  remotePairUrl: string;
  remoteQrDataUrl: string;
  activeEndpoint: string;
  endpoint: string;              // empty string when local node is stopped
  activeToken: string;
  activeIsRemote: boolean;
  pairCode: string;
  pairUrl: string;
  qrDataUrl: string;
  skipPermissions: boolean;
  cfToken: string;
  cfHostname: string;
  storageGranted: boolean;       // always true on Windows
  batteryPct: number;
  charging: boolean;
  tempC: number;
  ramUsedMb: number;
  ramTotalMb: number;
  uptimeSec: number;
  platform?: string;             // "win32"
  materialYou: Record<string, string>;
}
```

### `ShortPairState`

```ts
export interface ShortPairState {
  ok: boolean;
  notRunning?: boolean;
  scope: string;
  endpoint: string;
  code?: string;
  shortUrl?: string;
  provider?: string;
  error?: string;
}
```

### `PendingAttachment` (returned by `consumePendingAttachment(id)`)

Serialized JSON string containing file metadata (and base64 data/thumbnail when applicable):

```ts
export interface PendingAttachment {
  id: string;
  name: string;
  mimeType: string;
  size: number;
  dataUrl?: string;
  thumbDataUrl?: string;
  path?: string;
}
```
