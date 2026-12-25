import * as os from "os";
import { execFile } from "child_process";

/** Runs a PowerShell script and resolves with stdout. Injectable for tests. */
export type PowerShellRunner = (script: string) => Promise<string>;

export const defaultPowerShellRunner: PowerShellRunner = (script) =>
  new Promise((resolve, reject) => {
    execFile(
      "powershell.exe",
      ["-NoProfile", "-NonInteractive", "-Command", script],
      { timeout: 8000, windowsHide: true, maxBuffer: 1024 * 1024 },
      (err, stdout) => (err ? reject(err) : resolve(String(stdout))),
    );
  });

export interface DeviceHardwareDeps {
  ps?: PowerShellRunner;
  os?: Pick<typeof os, "totalmem" | "freemem" | "uptime" | "release" | "hostname" | "platform" | "arch">;
  /** Same role as NodeForegroundService.currentEndpoint()/isRunning. */
  endpoint?: () => string;
  isRunning?: () => boolean;
  /** Custom toast implementation (Electron Notification). Falls back to PowerShell balloon. */
  notifier?: (id: number, title: string, body: string) => void;
}

export interface TelemetryJson {
  ok: true;
  model: string;
  androidVersion: string;
  sdkInt: number;
  batteryPct: number;
  charging: boolean;
  tempC: number;
  ramUsedMb: number;
  ramTotalMb: number;
  uptimeSec: number;
  ignoringBatteryOpt: boolean;
  endpoint: string;
  running: boolean;
}

let notifIdCounter = 2000;

function psQuote(s: string): string {
  return "'" + s.replace(/'/g, "''") + "'";
}

export class DeviceHardwareManager {
  private readonly ps: PowerShellRunner;
  private readonly osm: NonNullable<DeviceHardwareDeps["os"]>;
  private readonly deps: DeviceHardwareDeps;

  constructor(deps: DeviceHardwareDeps = {}) {
    this.deps = deps;
    this.ps = deps.ps ?? defaultPowerShellRunner;
    this.osm = deps.os ?? os;
  }

  private async psJson(script: string): Promise<any | null> {
    try {
      const out = (await this.ps(script)).trim();
      if (!out) return null;
      return JSON.parse(out);
    } catch {
      return null;
    }
  }

  async getTelemetry(): Promise<TelemetryJson> {
    let batteryPct = -1;
    let charging = false;
    const bat = await this.psJson(
      "$b=Get-CimInstance Win32_Battery | Select-Object -First 1 EstimatedChargeRemaining,BatteryStatus; if($b){$b|ConvertTo-Json -Compress}",
    );
    if (bat) {
      const pct = Number(bat.EstimatedChargeRemaining);
      if (Number.isFinite(pct) && pct >= 0) batteryPct = Math.min(100, Math.round(pct));
      const st = Number(bat.BatteryStatus);
      // 2 = AC, 6..9 = charging variants, 3 = fully charged
      charging = st === 2 || st === 3 || (st >= 6 && st <= 9);
    }

    let tempC = 0;
    const thermal = await this.psJson(
      "$t=Get-CimInstance -Namespace root/wmi -ClassName MSAcpi_ThermalZoneTemperature -ErrorAction SilentlyContinue | Select-Object -First 1 CurrentTemperature; if($t){$t|ConvertTo-Json -Compress}",
    );
    if (thermal && Number.isFinite(Number(thermal.CurrentTemperature))) {
      // tenths of Kelvin
      tempC = Math.round((Number(thermal.CurrentTemperature) / 10 - 273.15) * 10) / 10;
    }

    const totalMb = Math.floor(this.osm.totalmem() / (1024 * 1024));
    const availMb = Math.floor(this.osm.freemem() / (1024 * 1024));
    const usedMb = Math.max(0, totalMb - availMb);

    let model = this.osm.hostname();
    const cs = await this.psJson(
      "Get-CimInstance Win32_ComputerSystem | Select-Object Manufacturer,Model | ConvertTo-Json -Compress",
    );
    if (cs && (cs.Manufacturer || cs.Model)) model = `${cs.Manufacturer ?? ""} ${cs.Model ?? ""}`.trim();

    const rel = this.osm.release();
    const build = Number(rel.split(".")[2] ?? 0) || 0;

    return {
      ok: true,
      model,
      androidVersion: rel, // field name kept for protocol compatibility (OS version)
      sdkInt: build,
      batteryPct,
      charging,
      tempC,
      ramUsedMb: usedMb,
      ramTotalMb: totalMb,
      uptimeSec: Math.floor(this.osm.uptime()),
      ignoringBatteryOpt: true, // no Doze on Windows
      endpoint: this.deps.endpoint?.() ?? "",
      running: this.deps.isRunning?.() ?? true,
    };
  }

  async sendNotification(title: string, body: string): Promise<number> {
    const id = ++notifIdCounter;
    const t = title.trim() || "Atmosphere Agent";
    if (this.deps.notifier) {
      this.deps.notifier(id, t, body);
      return id;
    }
    const script =
      "Add-Type -AssemblyName System.Windows.Forms; Add-Type -AssemblyName System.Drawing;" +
      "$n=New-Object System.Windows.Forms.NotifyIcon; $n.Icon=[System.Drawing.SystemIcons]::Information; $n.Visible=$true;" +
      `$n.ShowBalloonTip(5000,${psQuote(t)},${psQuote(body)},[System.Windows.Forms.ToolTipIcon]::Info);` +
      "Start-Sleep -Seconds 6; $n.Dispose()";
    // fire and forget; don't block the caller for the balloon duration
    this.ps(script).catch(() => {});
    return id;
  }

  async getClipboard(): Promise<string> {
    try {
      const out = await this.ps("Get-Clipboard -Raw");
      return out.replace(/\r?\n$/, "");
    } catch {
      return "";
    }
  }

  async setClipboard(text: string): Promise<boolean> {
    try {
      await this.ps(`Set-Clipboard -Value ${psQuote(text)}`);
      return true;
    } catch {
      return false;
    }
  }
}
