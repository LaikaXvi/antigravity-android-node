import * as fs from "fs";
import * as path from "path";
import { execFileSync } from "child_process";

/**
 * Native Python runtime manager for Windows (no proot / no Bionic libpy3.so).
 * Discovers system Python 3, manages writable site-packages, and provides
 * compatibility helpers mirroring PythonRuntimeManager.kt / ProotTerminalEmulator.kt.
 */
export interface PythonStatus {
  ok: boolean;
  available: boolean;
  pythonBin: string | null;
  version: string;
  sitePackages: string;
  prootAvailable: false;
  realRootfsInstalled: true;
  nativeHost: true;
}

export class PythonRuntimeManager {
  readonly pythonHome: string;
  readonly sitePackages: string;
  readonly caCertFile: string;
  private cachedBin: string | null | undefined;

  constructor(baseDir: string) {
    this.pythonHome = path.join(baseDir, "python");
    this.sitePackages = path.join(this.pythonHome, "site-packages");
    this.caCertFile = path.join(this.pythonHome, "cacert.pem");
  }

  ensureDirs(): void {
    fs.mkdirSync(this.pythonHome, { recursive: true });
    fs.mkdirSync(this.sitePackages, { recursive: true });
  }

  findPythonBin(): string | null {
    if (this.cachedBin !== undefined) return this.cachedBin;
    const candidates =
      process.platform === "win32"
        ? ["python.exe", "python3.exe", "py.exe"]
        : ["python3", "python", "/usr/bin/python3"];
    for (const cand of candidates) {
      try {
        const out = execFileSync(cand, ["--version"], {
          encoding: "utf8",
          timeout: 3000,
          windowsHide: true,
          stdio: ["ignore", "pipe", "pipe"],
        }).trim();
        if (/python\s+3\./i.test(out)) {
          this.cachedBin = cand;
          return cand;
        }
      } catch {
        /* try next */
      }
    }
    this.cachedBin = null;
    return null;
  }

  getVersion(): string {
    const bin = this.findPythonBin();
    if (!bin) return "";
    try {
      return execFileSync(bin, ["--version"], {
        encoding: "utf8",
        timeout: 3000,
        windowsHide: true,
        stdio: ["ignore", "pipe", "pipe"],
      }).trim();
    } catch {
      return "";
    }
  }

  applyEnv(env: Record<string, string | undefined>): void {
    this.ensureDirs();
    const bin = this.findPythonBin();
    if (bin) env.PYTHON_BIN = bin;
    env.PYTHON_SITE = this.sitePackages;
    env.PIP_TARGET = this.sitePackages;
    env.PYTHONUTF8 = "1";
    if (fs.existsSync(this.caCertFile)) {
      env.SSL_CERT_FILE = this.caCertFile;
      env.REQUESTS_CA_BUNDLE = this.caCertFile;
    }
  }

  getStatusJson(): PythonStatus {
    this.ensureDirs();
    const bin = this.findPythonBin();
    return {
      ok: true,
      available: bin !== null,
      pythonBin: bin,
      version: bin ? this.getVersion() : "",
      sitePackages: this.sitePackages,
      prootAvailable: false,
      realRootfsInstalled: true,
      nativeHost: true,
    };
  }

  /**
   * Ensures `<pyHome>/lib/python3.14/site-packages` links to `<siteDir>`,
   * migrating any files from a legacy real directory before creating the link.
   * Mirrors PythonRuntimeManager.ensureStdlibSiteLink().
   */
  static ensureStdlibSiteLink(pyHome: string, siteDir: string, pyMinor = "3.14"): boolean {
    fs.mkdirSync(siteDir, { recursive: true });
    const stdlibSite = path.join(pyHome, "lib", `python${pyMinor}`, "site-packages");
    const stdlibParent = path.dirname(stdlibSite);
    fs.mkdirSync(stdlibParent, { recursive: true });

    try {
      if (fs.existsSync(stdlibSite)) {
        const st = fs.lstatSync(stdlibSite);
        if (st.isSymbolicLink()) {
          if (fs.realpathSync(stdlibSite) === fs.realpathSync(siteDir)) {
            return true;
          }
          fs.unlinkSync(stdlibSite);
        } else if (st.isDirectory()) {
          // Migrate legacy packages into unified siteDir
          for (const entry of fs.readdirSync(stdlibSite)) {
            const src = path.join(stdlibSite, entry);
            const dst = path.join(siteDir, entry);
            if (!fs.existsSync(dst)) {
              fs.renameSync(src, dst);
            }
          }
          fs.rmSync(stdlibSite, { recursive: true, force: true });
        }
      }
      const relTarget = path.relative(stdlibParent, siteDir);
      const linkType = process.platform === "win32" ? "junction" : "dir";
      fs.symlinkSync(process.platform === "win32" ? siteDir : relTarget, stdlibSite, linkType);
      return true;
    } catch {
      return false;
    }
  }
}
