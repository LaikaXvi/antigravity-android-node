import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import { randomBytes } from "crypto";
import { NodeLog } from "./nodeLog";
import { AgyConsoleHandler } from "./agyConsoleHandler";
import { NodeAccountStore } from "./nodeAccountStore";
import { NodeConversationStore } from "./nodeConversationStore";
import { AgentMemoryStore } from "./agentMemoryStore";
import { PairingHelper } from "./pairingHelper";
import { CloudflareTunnelManager } from "./cloudflareTunnelManager";
import { BrowserRelayClient } from "./browserRelayClient";
import { WindowsShellManager } from "./windowsShellManager";
import { PtyProcess } from "./ptyProcess";
import { PythonRuntimeManager } from "./pythonRuntimeManager";
import { AgyProcessManager } from "./agyProcessManager";
import { LocalGgufManager } from "./localGgufManager";
import { DeviceHardwareManager } from "./deviceHardwareManager";
import { BackgroundTaskManager } from "./backgroundTaskManager";
import { BridgeHttpServer } from "./bridgeHttpServer";
import { setWindowsShell } from "./ports/windowsShell";

export * from "./nodeLog";
export * from "./agyConsoleHandler";
export * from "./nodeAccountStore";
export * from "./nodeConversationStore";
export * from "./agentMemoryStore";
export * from "./pairingHelper";
export * from "./cloudflareTunnelManager";
export * from "./browserRelayClient";
export * from "./windowsShellManager";
export * from "./ptyProcess";
export * from "./pythonRuntimeManager";
export * from "./agyProcessManager";
export * from "./localGgufManager";
export * from "./deviceHardwareManager";
export * from "./backgroundTaskManager";
export * from "./bridgeHttpServer";
export * from "./ports/windowsShell";

export interface AtmosphereBackendOptions {
  dataDir?: string;
  workspaceDir?: string;
  port?: number;
  host?: string;
  token?: string;
  nodeName?: string;
  skipPermissions?: () => boolean;
}

export function defaultDataDir(): string {
  if (process.platform === "win32" && process.env.APPDATA) {
    return path.join(process.env.APPDATA, "Atmosphere");
  }
  return path.join(os.homedir(), ".atmosphere");
}

export function defaultWorkspaceDir(): string {
  return path.join(os.homedir(), "Atmosphere", "workspace");
}

export function loadOrCreateToken(dataDir: string): string {
  fs.mkdirSync(dataDir, { recursive: true });
  const tokFile = path.join(dataDir, "node_token.txt");
  if (fs.existsSync(tokFile)) {
    const existing = fs.readFileSync(tokFile, "utf8").trim();
    if (existing) return existing;
  }
  const generated = `atm_${randomBytes(24).toString("hex")}`;
  fs.writeFileSync(tokFile, generated, { encoding: "utf8", mode: 0o600 });
  return generated;
}

export interface AtmosphereBackend {
  readonly dataDir: string;
  readonly workspaceDir: string;
  readonly token: string;
  readonly port: number;
  readonly shell: WindowsShellManager;
  readonly agy: AgyProcessManager;
  readonly hardware: DeviceHardwareManager;
  readonly convStore: NodeConversationStore;
  readonly accountStore: NodeAccountStore;
  readonly localGguf: LocalGgufManager;
  readonly tunnel: CloudflareTunnelManager;
  readonly browserRelay: BrowserRelayClient;
  readonly server: BridgeHttpServer;
  start(): Promise<number>;
  stop(): Promise<void>;
}

export function createAtmosphereBackend(opts: AtmosphereBackendOptions = {}): AtmosphereBackend {
  const dataDir = opts.dataDir ?? defaultDataDir();
  const workspaceDir = opts.workspaceDir ?? defaultWorkspaceDir();
  const port = opts.port ?? 8766;
  const token = opts.token ?? loadOrCreateToken(dataDir);

  fs.mkdirSync(dataDir, { recursive: true });
  fs.mkdirSync(workspaceDir, { recursive: true });

  const agy = new AgyProcessManager({
    baseDir: dataDir,
    workspaceDir,
    bridgePort: port,
    getToken: () => token,
    skipPermissions: opts.skipPermissions,
  });

  // Wire global WindowsShell port for agent-logic modules.
  setWindowsShell(agy.shell);

  const convStore = new NodeConversationStore(dataDir);
  const accountStore = new NodeAccountStore(dataDir);
  const localGguf = new LocalGgufManager({ baseDir: dataDir, workspaceDir });
  const tunnel = new CloudflareTunnelManager(undefined, agy.homeDir);
  const browserRelay = new BrowserRelayClient(() => token);

  let serverRef: BridgeHttpServer | null = null;
  const hardware = new DeviceHardwareManager({
    endpoint: () => serverRef?.currentEndpoint ?? `http://127.0.0.1:${port}/chat`,
    isRunning: () => serverRef !== null,
  });

  const server = new BridgeHttpServer({
    port,
    host: opts.host ?? "0.0.0.0",
    token,
    agy,
    hardware,
    convStore,
    accountStore,
    localGguf,
    tunnel,
    browserRelay,
    nodeName: opts.nodeName,
  });
  serverRef = server;

  return {
    dataDir,
    workspaceDir,
    token,
    port,
    shell: agy.shell,
    agy,
    hardware,
    convStore,
    accountStore,
    localGguf,
    tunnel,
    browserRelay,
    server,
    start: async () => {
      const boundPort = await server.start();
      NodeLog.add(`[node] Atmosphere Windows backend ready on port ${boundPort}`);
      return boundPort;
    },
    stop: async () => {
      tunnel.stop();
      await server.stop();
    },
  };
}
