import { contextBridge, ipcRenderer } from "electron";
import { ConsoleLineEvent, IPC_CHANNELS, NativeState, PairScope, ShortPairState } from "./ipc";

// Wire main -> renderer push events onto the window callbacks expected by index.html.
ipcRenderer.on(IPC_CHANNELS.eventState, (_ev, state: NativeState) => {
  const w = window as unknown as { applyNativeState?: (s: NativeState) => void };
  w.applyNativeState?.(state);
});

ipcRenderer.on(IPC_CHANNELS.eventConsole, (_ev, line: ConsoleLineEvent) => {
  const w = window as unknown as { appendConsoleLine?: (html: string, cls: string) => void };
  w.appendConsoleLine?.(line.html, line.cls);
});

ipcRenderer.on(IPC_CHANNELS.eventShortPair, (_ev, res: ShortPairState) => {
  const w = window as unknown as { onShortPairState?: (r: ShortPairState) => void };
  w.onShortPairState?.(res);
});

ipcRenderer.on(IPC_CHANNELS.eventAttachmentReady, (_ev, id: string) => {
  const w = window as unknown as { onNativeAttachmentReady?: (attachmentId: string) => void };
  w.onNativeAttachmentReady?.(id);
});

// Expose window.AndroidNode matching every method documented in windows/shell/IPC.md.
contextBridge.exposeInMainWorld("AndroidNode", {
  setSystemBars: (bgHex: string, isLight: boolean) => {
    ipcRenderer.send(IPC_CHANNELS.setSystemBars, bgHex, isLight);
  },
  requestStateRefresh: () => {
    ipcRenderer.send(IPC_CHANNELS.requestStateRefresh);
  },
  requestStorageAccess: () => {
    ipcRenderer.send(IPC_CHANNELS.requestStorageAccess);
  },
  requestBatteryExempt: () => {
    ipcRenderer.send(IPC_CHANNELS.requestBatteryExempt);
  },
  toggleNode: () => {
    ipcRenderer.send(IPC_CHANNELS.toggleNode);
  },
  startSignIn: () => {
    ipcRenderer.send(IPC_CHANNELS.startSignIn);
  },
  setSkipPermissions: (enabled: boolean) => {
    ipcRenderer.send(IPC_CHANNELS.setSkipPermissions, !!enabled);
  },
  saveTunnelConfig: (token: string, hostname: string) => {
    ipcRenderer.send(IPC_CHANNELS.saveTunnelConfig, String(token ?? ""), String(hostname ?? ""));
  },
  copyPairCode: () => {
    ipcRenderer.send(IPC_CHANNELS.copyPairCode);
  },
  copyPairCodeScoped: (scope: PairScope) => {
    ipcRenderer.send(IPC_CHANNELS.copyPairCodeScoped, String(scope ?? "active"));
  },
  copyPairUrlScoped: (scope: PairScope) => {
    ipcRenderer.send(IPC_CHANNELS.copyPairUrlScoped, String(scope ?? "active"));
  },
  requestShortPair: (scope: PairScope, forceRefresh?: boolean) => {
    ipcRenderer.send(IPC_CHANNELS.requestShortPair, String(scope ?? "active"), !!forceRefresh);
  },
  shareNode: (scope: PairScope) => {
    ipcRenderer.send(IPC_CHANNELS.shareNode, String(scope ?? "active"));
  },
  downloadQr: (scope: PairScope) => {
    ipcRenderer.send(IPC_CHANNELS.downloadQr, String(scope ?? "active"));
  },
  scanNodeQr: () => {
    ipcRenderer.send(IPC_CHANNELS.scanNodeQr);
  },
  uploadNodeQr: () => {
    ipcRenderer.send(IPC_CHANNELS.uploadNodeQr);
  },
  pickChatFiles: () => {
    ipcRenderer.send(IPC_CHANNELS.pickChatFiles);
  },
  consumePendingAttachment: (id: string): string => {
    return String(ipcRenderer.sendSync(IPC_CHANNELS.consumePendingAttachment, String(id ?? "")) ?? "");
  },
  pairFromCode: (raw: string) => {
    ipcRenderer.send(IPC_CHANNELS.pairFromCode, String(raw ?? ""));
  },
  setTargetMode: (mode: string) => {
    ipcRenderer.send(IPC_CHANNELS.setTargetMode, String(mode ?? "local"));
  },
  copyPairing: (asJson: boolean) => {
    ipcRenderer.send(IPC_CHANNELS.copyPairing, !!asJson);
  },
  copyPairingScoped: (asJson: boolean, scope: PairScope) => {
    ipcRenderer.send(IPC_CHANNELS.copyPairingScoped, !!asJson, String(scope ?? "active"));
  },
  copyText: (text: string, toastMsg?: string) => {
    ipcRenderer.send(IPC_CHANNELS.copyText, String(text ?? ""), String(toastMsg ?? ""));
  },
  onConsoleInput: (rawText: string) => {
    ipcRenderer.send(IPC_CHANNELS.onConsoleInput, String(rawText ?? ""));
  },
  onConsoleCtrlC: () => {
    ipcRenderer.send(IPC_CHANNELS.onConsoleCtrlC);
  },
  openUrl: (url: string) => {
    ipcRenderer.send(IPC_CHANNELS.openUrl, String(url ?? ""));
  },
});
