import { describe, expect, it } from "vitest";
import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import { PythonRuntimeManager } from "../src/pythonRuntimeManager";

describe("PythonRuntime (mirroring ProotAndPythonAuditTest)", () => {
  it("ensureStdlibSiteLinkCreatesRelativeSymlinkAndMigratesLegacyDir", () => {
    const pyHome = fs.mkdtempSync(path.join(os.tmpdir(), "py-home-"));
    try {
      const site = path.join(pyHome, "site-packages");
      const legacySite = path.join(pyHome, "lib", "python3.14", "site-packages");
      fs.mkdirSync(site, { recursive: true });
      fs.mkdirSync(legacySite, { recursive: true });
      fs.writeFileSync(path.join(legacySite, "pkg_a.py"), "VALUE = 42\n", "utf8");
      fs.writeFileSync(path.join(site, "certifi.py"), "# certifi\n", "utf8");

      expect(PythonRuntimeManager.ensureStdlibSiteLink(pyHome, site, "3.14")).toBe(true);

      const st = fs.lstatSync(legacySite);
      expect(st.isSymbolicLink()).toBe(true);
      if (process.platform !== "win32") {
        expect(fs.readlinkSync(legacySite)).toBe("../../site-packages");
      }
      expect(fs.readFileSync(path.join(site, "pkg_a.py"), "utf8")).toBe("VALUE = 42\n");
      expect(fs.existsSync(path.join(site, "certifi.py"))).toBe(true);
      expect(fs.realpathSync(legacySite)).toBe(fs.realpathSync(site));
    } finally {
      fs.rmSync(pyHome, { recursive: true, force: true });
    }
  });

  it("reportsNativeHostStatusWithoutProot", () => {
    const baseDir = fs.mkdtempSync(path.join(os.tmpdir(), "py-mgr-"));
    try {
      const mgr = new PythonRuntimeManager(baseDir);
      const status = mgr.getStatusJson();
      expect(status.ok).toBe(true);
      expect(status.prootAvailable).toBe(false);
      expect(status.realRootfsInstalled).toBe(true);
      expect(status.nativeHost).toBe(true);
      expect(fs.existsSync(status.sitePackages)).toBe(true);
      const env: Record<string, string | undefined> = {};
      mgr.applyEnv(env);
      expect(env.PYTHON_SITE).toBe(mgr.sitePackages);
      expect(env.PIP_TARGET).toBe(mgr.sitePackages);
      expect(env.PYTHONUTF8).toBe("1");
    } finally {
      fs.rmSync(baseDir, { recursive: true, force: true });
    }
  });
});
