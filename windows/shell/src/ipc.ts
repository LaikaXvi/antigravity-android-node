export type PairScope = "active" | "local" | "remote" | string;
export type TargetMode = "local" | "remote";

export interface NativeState {
  port: number;
  token: string;
  running: boolean;
  status: "running" | "stopped" | "starting";
  targetMode: TargetMode;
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
  endpoint: string;
  activeToken: string;
  activeIsRemote: boolean;
  pairCode: string;
  pairUrl: string;
  qrDataUrl: string;
  skipPermissions: boolean;
  cfToken: string;
  cfHostname: string;
  storageGranted: boolean;
  batteryPct: number;
  charging: boolean;
  tempC: number;
  ramUsedMb: number;
  ramTotalMb: number;
  uptimeSec: number;
  platform: string;
  materialYou: Record<string, string>;
}

export interface ShortPairState {
  ok: boolean;
  notRunning?: boolean;
  scope: PairScope;
  endpoint: string;
  code?: string;
  shortUrl?: string;
  provider?: string;
  error?: string;
}

export interface ConsoleLineEvent {
  html: string;
  cls: string;
}

export const IPC_CHANNELS = {
  // Renderer -> Main
  setSystemBars: "atmosphere:setSystemBars",
  requestStateRefresh: "atmosphere:requestStateRefresh",
  requestStorageAccess: "atmosphere:requestStorageAccess",
  requestBatteryExempt: "atmosphere:requestBatteryExempt",
  toggleNode: "atmosphere:toggleNode",
  startSignIn: "atmosphere:startSignIn",
  setSkipPermissions: "atmosphere:setSkipPermissions",
  saveTunnelConfig: "atmosphere:saveTunnelConfig",
  copyPairCode: "atmosphere:copyPairCode",
  copyPairCodeScoped: "atmosphere:copyPairCodeScoped",
  copyPairUrlScoped: "atmosphere:copyPairUrlScoped",
  requestShortPair: "atmosphere:requestShortPair",
  shareNode: "atmosphere:shareNode",
  downloadQr: "atmosphere:downloadQr",
  scanNodeQr: "atmosphere:scanNodeQr",
  uploadNodeQr: "atmosphere:uploadNodeQr",
  pickChatFiles: "atmosphere:pickChatFiles",
  consumePendingAttachment: "atmosphere:consumePendingAttachment",
  pairFromCode: "atmosphere:pairFromCode",
  setTargetMode: "atmosphere:setTargetMode",
  copyPairing: "atmosphere:copyPairing",
  copyPairingScoped: "atmosphere:copyPairingScoped",
  copyText: "atmosphere:copyText",
  onConsoleInput: "atmosphere:onConsoleInput",
  onConsoleCtrlC: "atmosphere:onConsoleCtrlC",
  openUrl: "atmosphere:openUrl",

  // Main -> Renderer events
  eventState: "atmosphere:event:state",
  eventConsole: "atmosphere:event:console",
  eventShortPair: "atmosphere:event:shortPair",
  eventAttachmentReady: "atmosphere:event:attachmentReady",
} as const;
