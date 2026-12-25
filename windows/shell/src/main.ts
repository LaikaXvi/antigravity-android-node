import {
  app,
  BrowserWindow,
  clipboard,
  dialog,
  ipcMain,
  Menu,
  nativeImage,
  powerSaveBlocker,
  shell,
  Tray,
} from "electron";
import fs from "fs";
import os from "os";
import path from "path";
import { IPC_CHANNELS, PairScope } from "./ipc";
import { LiveBackend } from "./liveBackend";

// Ensure single instance
const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
  process.exit(0);
}

let mainWindow: BrowserWindow | null = null;
let tray: Tray | null = null;
let backend: LiveBackend | null = null;
let powerBlockerId: number | null = null;
let isQuitting = false;

const DEFAULT_WIDTH = 1280;
const DEFAULT_HEIGHT = 720;
const MIN_WIDTH = 960;
const MIN_HEIGHT = 540;
const ASPECT_RATIO = 16 / 9;

function resolveUiIndexPath(): string {
  if (app.isPackaged) {
    return path.join(process.resourcesPath, "ui", "index.html");
  }
  return path.join(__dirname, "..", "..", "ui", "index.html");
}

function resolveWorkspaceDir(): string {
  const dir = path.join(os.homedir(), "Atmosphere", "workspace");
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

function createTrayIcon(): Electron.NativeImage {
  // Minimal 16x16 brand glyph PNG (data URL) so tray works without external asset files.
  const svg =
    `<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 32 32">` +
    `<rect width="32" height="32" rx="8" fill="#161920"/>` +
    `<polyline points="7 22 16 8 25 22" fill="none" stroke="#8ab4f8" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>` +
    `<circle cx="16" cy="21" r="2.2" fill="#8ab4f8"/>` +
    `</svg>`;
  const img = nativeImage.createFromDataURL(
    `data:image/svg+xml;base64,${Buffer.from(svg, "utf8").toString("base64")}`
  );
  return img.resize({ width: 16, height: 16 });
}

function updatePowerSaveBlocker(running: boolean): void {
  if (running) {
    if (powerBlockerId === null || !powerSaveBlocker.isStarted(powerBlockerId)) {
      powerBlockerId = powerSaveBlocker.start("prevent-app-suspension");
    }
  } else if (powerBlockerId !== null) {
    if (powerSaveBlocker.isStarted(powerBlockerId)) {
      powerSaveBlocker.stop(powerBlockerId);
    }
    powerBlockerId = null;
  }
}

function sendToRenderer(channel: string, payload?: unknown): void {
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send(channel, payload);
  }
}

function isLoginItemEnabled(): boolean {
  try {
    return app.getLoginItemSettings().openAtLogin;
  } catch {
    return false;
  }
}

function setLoginItemEnabled(openAtLogin: boolean): void {
  try {
    app.setLoginItemSettings({ openAtLogin });
  } catch {
    // Ignore on platforms/environments where login items are unsupported.
  }
}

function refreshTrayMenu(): void {
  if (!tray) return;
  const running = backend?.isRunning() ?? false;
  const menu = Menu.buildFromTemplate([
    {
      label: mainWindow?.isVisible() ? "Hide Atmosphere" : "Show Atmosphere",
      click: () => {
        if (!mainWindow) return;
        if (mainWindow.isVisible()) {
          mainWindow.hide();
        } else {
          mainWindow.show();
          mainWindow.focus();
        }
        refreshTrayMenu();
      },
    },
    {
      label: running ? "Stop Node" : "Start Node",
      click: () => {
        backend?.toggleNode();
        refreshTrayMenu();
      },
    },
    {
      label: "Open Workspace Folder",
      click: () => {
        void shell.openPath(resolveWorkspaceDir());
      },
    },
    { type: "separator" },
    {
      label: "Launch at Login",
      type: "checkbox",
      checked: isLoginItemEnabled(),
      click: (item) => {
        setLoginItemEnabled(item.checked);
      },
    },
    { type: "separator" },
    {
      label: "Quit Atmosphere",
      click: () => {
        isQuitting = true;
        app.quit();
      },
    },
  ]);
  tray.setContextMenu(menu);
  tray.setToolTip(running ? "Atmosphere — Node Running" : "Atmosphere — Idle");
}

function createTray(): void {
  if (tray) return;
  tray = new Tray(createTrayIcon());
  tray.on("click", () => {
    if (!mainWindow) return;
    if (mainWindow.isVisible()) {
      mainWindow.focus();
    } else {
      mainWindow.show();
    }
    refreshTrayMenu();
  });
  refreshTrayMenu();
}

function registerIpcHandlers(): void {
  ipcMain.on(IPC_CHANNELS.setSystemBars, (_ev, bgHex: string) => {
    if (mainWindow && !mainWindow.isDestroyed() && typeof bgHex === "string" && bgHex.startsWith("#")) {
      mainWindow.setBackgroundColor(bgHex);
    }
  });

  ipcMain.on(IPC_CHANNELS.requestStateRefresh, () => {
    backend?.emitState();
  });

  ipcMain.on(IPC_CHANNELS.requestStorageAccess, () => {
    void shell.openPath(resolveWorkspaceDir());
  });

  ipcMain.on(IPC_CHANNELS.requestBatteryExempt, () => {
    // Managed automatically via powerSaveBlocker while node is running.
  });

  ipcMain.on(IPC_CHANNELS.toggleNode, () => {
    backend?.toggleNode();
    refreshTrayMenu();
  });

  ipcMain.on(IPC_CHANNELS.startSignIn, () => {
    backend?.startSignIn();
  });

  ipcMain.on(IPC_CHANNELS.setSkipPermissions, (_ev, enabled: boolean) => {
    backend?.setSkipPermissions(enabled);
  });

  ipcMain.on(IPC_CHANNELS.saveTunnelConfig, (_ev, token: string, hostname: string) => {
    backend?.saveTunnelConfig(token, hostname);
  });

  ipcMain.on(IPC_CHANNELS.copyPairCode, () => {
    if (!backend) return;
    const info = backend.resolveNodeForScope("active");
    clipboard.writeText(backend.buildPairCode(info));
  });

  ipcMain.on(IPC_CHANNELS.copyPairCodeScoped, (_ev, scope: PairScope) => {
    if (!backend) return;
    const info = backend.resolveNodeForScope(scope);
    clipboard.writeText(backend.buildPairCode(info));
  });

  ipcMain.on(IPC_CHANNELS.copyPairUrlScoped, (_ev, scope: PairScope) => {
    if (!backend) return;
    const info = backend.resolveNodeForScope(scope);
    clipboard.writeText(backend.buildPairUrl(info));
  });

  ipcMain.on(IPC_CHANNELS.requestShortPair, (_ev, scope: PairScope, forceRefresh: boolean) => {
    backend?.requestShortPair(scope, forceRefresh);
  });

  ipcMain.on(IPC_CHANNELS.shareNode, (_ev, scope: PairScope) => {
    if (!backend) return;
    clipboard.writeText(backend.buildShareText(scope));
    sendToRenderer(IPC_CHANNELS.eventConsole, {
      html: "Copied shareable pairing info to clipboard.",
      cls: "line-sys",
    });
  });

  ipcMain.on(IPC_CHANNELS.downloadQr, async (_ev, scope: PairScope) => {
    if (!backend || !mainWindow) return;
    const info = backend.resolveNodeForScope(scope);
    const pairUrl = backend.buildPairUrl(info);
    const stamp = new Date().toISOString().replace(/[:.]/g, "-");
    const { canceled, filePath } = await dialog.showSaveDialog(mainWindow, {
      title: "Save Atmosphere Node QR Info",
      defaultPath: path.join(app.getPath("downloads"), `atmosphere-world-qr-${stamp}.txt`),
      filters: [{ name: "Text", extensions: ["txt"] }],
    });
    if (!canceled && filePath) {
      fs.writeFileSync(filePath, pairUrl, "utf8");
      sendToRenderer(IPC_CHANNELS.eventConsole, {
        html: `Saved node pairing link to ${filePath} (QR PNG generation plugs in with live backend).`,
        cls: "line-sys",
      });
    }
  });

  ipcMain.on(IPC_CHANNELS.scanNodeQr, () => {
    sendToRenderer(IPC_CHANNELS.eventConsole, {
      html: "Camera QR scanning is unavailable on desktop; paste an atmpair:// code or upload a QR image.",
      cls: "line-sys",
    });
  });

  ipcMain.on(IPC_CHANNELS.uploadNodeQr, async () => {
    if (!mainWindow) return;
    const { canceled, filePaths } = await dialog.showOpenDialog(mainWindow, {
      title: "Select Node QR Image",
      properties: ["openFile"],
      filters: [{ name: "Images", extensions: ["png", "jpg", "jpeg", "webp"] }],
    });
    if (!canceled && filePaths.length > 0) {
      sendToRenderer(IPC_CHANNELS.eventConsole, {
        html: `Selected QR image: ${path.basename(filePaths[0])} (QR decoding plugs in with live backend).`,
        cls: "line-sys",
      });
    }
  });

  ipcMain.on(IPC_CHANNELS.pickChatFiles, async () => {
    if (!mainWindow || !backend) return;
    const { canceled, filePaths } = await dialog.showOpenDialog(mainWindow, {
      title: "Attach Files",
      properties: ["openFile", "multiSelections"],
    });
    if (canceled) return;

    for (const filePath of filePaths) {
      try {
        const stat = fs.statSync(filePath);
        const name = path.basename(filePath);
        const ext = path.extname(filePath).toLowerCase();
        const isImage = [".png", ".jpg", ".jpeg", ".gif", ".webp"].includes(ext);
        const mimeType = isImage ? `image/${ext.slice(1).replace("jpg", "jpeg")}` : "application/octet-stream";
        const payload: Record<string, unknown> = {
          name,
          mimeType,
          size: stat.size,
          path: filePath,
        };
        if (isImage && stat.size <= 5 * 1024 * 1024) {
          const data = fs.readFileSync(filePath);
          payload.dataUrl = `data:${mimeType};base64,${data.toString("base64")}`;
        }
        backend.stageAttachment(payload);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        sendToRenderer(IPC_CHANNELS.eventConsole, {
          html: `Could not attach ${path.basename(filePath)}: ${msg}`,
          cls: "line-err",
        });
      }
    }
  });

  ipcMain.on(IPC_CHANNELS.consumePendingAttachment, (ev, id: string) => {
    ev.returnValue = backend?.consumePendingAttachment(id) ?? "";
  });

  ipcMain.on(IPC_CHANNELS.pairFromCode, (_ev, raw: string) => {
    backend?.pairFromCode(raw);
  });

  ipcMain.on(IPC_CHANNELS.setTargetMode, (_ev, mode: string) => {
    backend?.setTargetMode(mode);
  });

  ipcMain.on(IPC_CHANNELS.copyPairing, (_ev, asJson: boolean) => {
    if (!backend) return;
    clipboard.writeText(backend.buildPairingText(asJson, "active"));
  });

  ipcMain.on(IPC_CHANNELS.copyPairingScoped, (_ev, asJson: boolean, scope: PairScope) => {
    if (!backend) return;
    clipboard.writeText(backend.buildPairingText(asJson, scope));
  });

  ipcMain.on(IPC_CHANNELS.copyText, (_ev, text: string) => {
    clipboard.writeText(String(text ?? ""));
  });

  ipcMain.on(IPC_CHANNELS.onConsoleInput, (_ev, rawText: string) => {
    backend?.onConsoleInput(rawText);
  });

  ipcMain.on(IPC_CHANNELS.onConsoleCtrlC, () => {
    backend?.onConsoleCtrlC();
  });

  ipcMain.on(IPC_CHANNELS.openUrl, (_ev, url: string) => {
    if (typeof url === "string" && (url.startsWith("http://") || url.startsWith("https://"))) {
      void shell.openExternal(url);
    }
  });
}

function createWindow(): void {
  mainWindow = new BrowserWindow({
    width: DEFAULT_WIDTH,
    height: DEFAULT_HEIGHT,
    minWidth: MIN_WIDTH,
    minHeight: MIN_HEIGHT,
    useContentSize: true,
    resizable: true,
    backgroundColor: "#0f1115",
    title: "Atmosphere",
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  // Lock window strictly to 16:9 landscape aspect ratio.
  mainWindow.setAspectRatio(ASPECT_RATIO);

  // Open target=_blank links safely in the OS browser.
  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    if (url.startsWith("http://") || url.startsWith("https://")) {
      void shell.openExternal(url);
    }
    return { action: "deny" };
  });

  mainWindow.loadFile(resolveUiIndexPath()).catch((err) => {
    console.error("Failed to load UI:", err);
  });

  if (process.argv.includes("--dev")) {
    mainWindow.webContents.openDevTools({ mode: "detach" });
  }

  mainWindow.on("close", (event) => {
    if (!isQuitting && backend?.isRunning()) {
      event.preventDefault();
      mainWindow?.hide();
      refreshTrayMenu();
    }
  });

  mainWindow.on("closed", () => {
    mainWindow = null;
  });
}

app.on("second-instance", () => {
  if (mainWindow) {
    if (mainWindow.isMinimized()) mainWindow.restore();
    if (!mainWindow.isVisible()) mainWindow.show();
    mainWindow.focus();
  }
});

function reportFatalError(title: string, err: unknown): void {
  const detail = err instanceof Error ? err.stack || err.message : String(err);
  try {
    const dir =
      process.platform === "win32" && process.env.APPDATA
        ? path.join(process.env.APPDATA, "Atmosphere")
        : path.join(os.homedir(), ".atmosphere");
    fs.mkdirSync(dir, { recursive: true });
    fs.appendFileSync(path.join(dir, "startup.log"), `[${new Date().toISOString()}] ${title}: ${detail}\n`, "utf8");
  } catch {
    // Ignore log write failure.
  }
  try {
    dialog.showErrorBox(title, detail);
  } catch {
    console.error(title, detail);
  }
}

process.on("uncaughtException", (err) => reportFatalError("Atmosphere Error", err));
process.on("unhandledRejection", (err) => reportFatalError("Atmosphere Async Error", err));

app.whenReady().then(() => {
  try {
    backend = new LiveBackend({
      onState: (state) => sendToRenderer(IPC_CHANNELS.eventState, state),
      onConsole: (line) => sendToRenderer(IPC_CHANNELS.eventConsole, line),
      onShortPair: (res) => sendToRenderer(IPC_CHANNELS.eventShortPair, res),
      onAttachmentReady: (id) => sendToRenderer(IPC_CHANNELS.eventAttachmentReady, id),
      onRunningChanged: (running) => {
        updatePowerSaveBlocker(running);
        refreshTrayMenu();
      },
    });
  } catch (err) {
    reportFatalError("Atmosphere Backend Failed to Start", err);
  }

  registerIpcHandlers();
  createWindow();
  try {
    createTray();
  } catch (err) {
    reportFatalError("Atmosphere Tray Warning", err);
  }
  backend?.start();

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createWindow();
    } else if (mainWindow) {
      mainWindow.show();
    }
  });
});

app.on("before-quit", () => {
  isQuitting = true;
  updatePowerSaveBlocker(false);
  backend?.dispose();
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") {
    app.quit();
  }
});
