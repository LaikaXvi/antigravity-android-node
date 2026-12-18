package com.laikaxvi.atmosphere

import android.system.Os
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.nio.file.Files
import java.nio.file.LinkOption
import java.nio.file.Paths
import java.nio.file.StandardCopyOption
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Terminal emulator + `proot` container runtime for the Android Node.
 *
 * Instead of running host `/system/bin/sh` outside the rootfs, all shell commands,
 * package manager operations (`pacman`/`pkg`), Python scripts, and tools execute INSIDE
 * `proot` (`libproot.so` + `libproot_loader.so`) rooted at `.agents/pkg/root/`, with:
 *   - `/bin/sh`, `/bin/bash`, `/usr/bin/` (busybox applets, zstd, sqlite3, jq, python3, pip, agy, pkg, pacman)
 *   - `/etc/` (`pacman.conf`, `pacman.d/`, `ssl/certs/ca-certificates.crt`, `os-release`)
 *   - `/workspace` (and host `workspaceDir` path) bound to the persistent workspace
 *   - `AGY_BRIDGE_URL` + `AGY_BRIDGE_TOKEN` exposed inside the proot environment
 *   - VT100/ANSI screen-buffer emulation (`TerminalScreenBuffer`) handling `\r`, `\b`, CSI/OSC cleanly
 */
class ProotTerminalEmulator(
    private val agy: AgyProcessManager,
    private val extTools: ExtensibleToolManager
) {
    val rootfsDir: File get() = extTools.pkgRootDir
    val prootBin: File get() = File(agy.appContext.applicationInfo.nativeLibraryDir, "libproot.so")
    val prootLoader: File get() = File(agy.appContext.applicationInfo.nativeLibraryDir, "libproot_loader.so")
    private val bootstrapRunning = AtomicBoolean(false)
    private val bootstrapExec = Executors.newSingleThreadExecutor()

    fun isProotAvailable(): Boolean = prootBin.exists() && prootLoader.exists()

    private fun isElfBinary(f: File): Boolean {
        if (!f.exists() || !f.isFile || f.length() < 4L) return false
        return try {
            f.inputStream().use { inp ->
                val b = ByteArray(4)
                inp.read(b) == 4 && b[0] == 0x7F.toByte() && b[1] == 'E'.code.toByte() && b[2] == 'L'.code.toByte() && b[3] == 'F'.code.toByte()
            }
        } catch (_: Exception) {
            false
        }
    }

    /** True when a real Arch Linux ARM (aarch64) glibc rootfs with merged-usr linker, bash, and pacman is installed. */
    fun isRealRootfsInstalled(): Boolean {
        if (!File(rootfsDir, "usr/lib/ld-linux-aarch64.so.1").exists()) return false
        ensureMergedUsrLinkerSymlinks(rootfsDir)
        return isElfBinary(File(rootfsDir, "usr/lib/ld-linux-aarch64.so.1")) &&
            isElfBinary(File(rootfsDir, "lib/ld-linux-aarch64.so.1")) &&
            isElfBinary(File(rootfsDir, "usr/bin/pacman")) &&
            File(rootfsDir, "usr/bin/bash").exists()
    }

    private val bootstrapLock = Any()

    /** Starts background Arch Linux ARM rootfs bootstrap if not yet installed. */
    fun ensureArchRootfsAsync() {
        if (!isProotAvailable() || isRealRootfsInstalled()) return
        if (!bootstrapRunning.compareAndSet(false, true)) return
        bootstrapExec.submit {
            try {
                ensureArchRootfs()
            } finally {
                bootstrapRunning.set(false)
            }
        }
    }

    /**
     * Synchronously bootstraps and self-heals the official Arch Linux ARM `aarch64` rootfs,
     * patches `/etc/pacman.conf` for `proot` (`DisableSandbox`, `#DownloadUser`, `#CheckSpace`,
     * `SigLevel = Never`), cleans stale lockfiles, and quarantines incompatible `.agents/bin` ELFs.
     */
    fun repairContainer(forceRebootstrap: Boolean = false): org.json.JSONObject {
        if (forceRebootstrap && rootfsDir.exists()) {
            try { rootfsDir.deleteRecursively() } catch (_: Exception) {}
        }
        val ready = ensureArchRootfs()
        val patched = patchPacmanForProot(rootfsDir)
        val lockFile = File(rootfsDir, "var/lib/pacman/db.lck")
        val removedLock = if (lockFile.exists()) {
            try { lockFile.delete() } catch (_: Exception) { false }
        } else false
        val quarantined = quarantineIncompatibleAgentBins(extTools.agentBinDir)
        bootstrapRootfs()
        return org.json.JSONObject()
            .put("ok", ready)
            .put("prootAvailable", isProotAvailable())
            .put("realRootfsInstalled", isRealRootfsInstalled())
            .put("repairedPacmanConf", patched)
            .put("removedStaleLock", removedLock)
            .put("quarantinedBins", org.json.JSONArray(quarantined))
    }

    /** Downloads and extracts the official Arch Linux ARM aarch64 rootfs into [rootfsDir] for full proot use. */
    fun ensureArchRootfs(): Boolean = synchronized(bootstrapLock) {
        if (!isProotAvailable()) return false
        if (isRealRootfsInstalled()) {
            patchPacmanForProot(rootfsDir)
            bootstrapRootfs()
            return true
        }
        val nativeDir = File(agy.appContext.applicationInfo.nativeLibraryDir)
        val busybox = File(nativeDir, "libbusybox.so")
        if (!busybox.exists()) return false

        val tarFile = File(agy.tmpDir, "ArchLinuxARM-aarch64-latest.tar.gz")
        val stageDir = File(rootfsDir.parentFile, "root_stage")
        val mirrors = listOf(
            "http://os.archlinuxarm.org/os/ArchLinuxARM-aarch64-latest.tar.gz",
            "http://fl.us.mirror.archlinuxarm.org/os/ArchLinuxARM-aarch64-latest.tar.gz",
            "http://ca.us.mirror.archlinuxarm.org/os/ArchLinuxARM-aarch64-latest.tar.gz",
            "http://de3.mirror.archlinuxarm.org/os/ArchLinuxARM-aarch64-latest.tar.gz"
        )
        try {
            NodeLog.add("[proot] Bootstrapping official Arch Linux ARM (aarch64) rootfs…")
            agy.tmpDir.mkdirs()
            var downloaded = false
            for (mirrorUrl in mirrors) {
                var nextUrl = mirrorUrl
                var conn: HttpURLConnection? = null
                try {
                    var hops = 0
                    while (hops < 6) {
                        val c = (URL(nextUrl).openConnection() as HttpURLConnection).apply {
                            connectTimeout = 20_000
                            readTimeout = 90_000
                            instanceFollowRedirects = false
                            setRequestProperty("User-Agent", "Atmosphere-Android-Node/2.0")
                        }
                        val rc = c.responseCode
                        if (rc in 300..399) {
                            val loc = c.getHeaderField("Location")?.trim().orEmpty()
                            c.disconnect()
                            if (loc.isBlank()) break
                            nextUrl = URL(URL(nextUrl), loc).toString()
                            hops++
                            continue
                        }
                        conn = c
                        break
                    }
                    val finalConn = conn
                    if (finalConn != null && finalConn.responseCode in 200..299) {
                        finalConn.inputStream.use { inp ->
                            tarFile.outputStream().use { out -> inp.copyTo(out, 64 * 1024) }
                        }
                        finalConn.disconnect()
                        if (tarFile.exists() && tarFile.length() > 10_000_000L) {
                            downloaded = true
                            break
                        }
                    } else {
                        NodeLog.add("[proot] Mirror $mirrorUrl failed: HTTP ${finalConn?.responseCode ?: -1}")
                        try { finalConn?.disconnect() } catch (_: Exception) {}
                    }
                } catch (e: Exception) {
                    NodeLog.add("[proot] Mirror $mirrorUrl error: ${e.message}")
                    try { conn?.disconnect() } catch (_: Exception) {}
                }
            }
            if (!downloaded) {
                NodeLog.add("[proot] All Arch Linux ARM mirrors failed.")
                return false
            }

            if (stageDir.exists()) stageDir.deleteRecursively()
            stageDir.mkdirs()
            val extractProc = ProcessBuilder(
                busybox.absolutePath, "tar", "-xzf", tarFile.absolutePath,
                "-C", stageDir.absolutePath, "--exclude=dev/*"
            ).redirectErrorStream(true).start()
            val tarOut = extractProc.inputStream.bufferedReader().readText()
            val finishedTar = extractProc.waitFor(180, TimeUnit.SECONDS)
            if (!finishedTar || extractProc.exitValue() != 0) {
                NodeLog.add("[proot] BusyBox tar returned non-zero (finished=$finishedTar): ${tarOut.take(240)}")
            }

            if (!File(stageDir, "usr/bin/pacman").exists() || !File(stageDir, "usr/lib/ld-linux-aarch64.so.1").exists()) {
                // Fallback: extract via bundled Python 3.14 tarfile, safely skipping device nodes
                val pyBin = agy.pythonRuntime.pythonBin
                if (pyBin.exists()) {
                    NodeLog.add("[proot] Retrying Arch rootfs extraction via Python tarfile…")
                    if (stageDir.exists()) stageDir.deleteRecursively()
                    stageDir.mkdirs()
                    val pyScript = """
                        import os, sys, tarfile
                        tar_path, dst = sys.argv[1], sys.argv[2]
                        with tarfile.open(tar_path, "r:gz") as tf:
                            for m in tf.getmembers():
                                norm = os.path.normpath(m.name).lstrip("/")
                                if not norm or norm.startswith("..") or norm == "dev" or norm.startswith("dev/") or m.isdev() or m.isfifo():
                                    continue
                                target = os.path.join(dst, norm)
                                if m.isdir():
                                    os.makedirs(target, exist_ok=True)
                                elif m.issym():
                                    os.makedirs(os.path.dirname(target), exist_ok=True)
                                    try:
                                        if os.path.lexists(target): os.unlink(target)
                                        os.symlink(m.linkname, target)
                                    except Exception: pass
                                elif m.islnk():
                                    link_src = os.path.join(dst, os.path.normpath(m.linkname).lstrip("/"))
                                    os.makedirs(os.path.dirname(target), exist_ok=True)
                                    try:
                                        if os.path.lexists(target): os.unlink(target)
                                        if os.path.exists(link_src): os.link(link_src, target)
                                    except Exception:
                                        try:
                                            if os.path.exists(link_src):
                                                with open(link_src, "rb") as s, open(target, "wb") as d: d.write(s.read())
                                        except Exception: pass
                                elif m.isfile():
                                    os.makedirs(os.path.dirname(target), exist_ok=True)
                                    try:
                                        src = tf.extractfile(m)
                                        if src is not None:
                                            with src, open(target, "wb") as d:
                                                while True:
                                                    chunk = src.read(65536)
                                                    if not chunk: break
                                                    d.write(chunk)
                                            os.chmod(target, m.mode or 0o644)
                                    except Exception: pass
                    """.trimIndent()
                    val pyPb = ProcessBuilder(pyBin.absolutePath, "-c", pyScript, tarFile.absolutePath, stageDir.absolutePath)
                        .redirectErrorStream(true)
                    agy.pythonRuntime.applyEnv(pyPb.environment())
                    val pyProc = pyPb.start()
                    val pyOut = pyProc.inputStream.bufferedReader().readText()
                    val pyDone = pyProc.waitFor(240, TimeUnit.SECONDS)
                    if (!pyDone || pyProc.exitValue() != 0) {
                        NodeLog.add("[proot] Python tarfile fallback failed (done=$pyDone): ${pyOut.take(240)}")
                    }
                }
            }

            if (!File(stageDir, "usr/bin/pacman").exists() || !File(stageDir, "usr/lib/ld-linux-aarch64.so.1").exists()) {
                NodeLog.add("[proot] Extracted rootfs missing pacman or ld-linux-aarch64.so.1")
                return false
            }

            promoteStagedRootfs(stageDir, rootfsDir)
            for (shimName in listOf("pkg", "pacman", "pacman-key")) {
                val f = File(extTools.agentBinDir, shimName)
                if (f.exists()) f.delete()
            }

            patchPacmanForProot(rootfsDir)
            bootstrapRootfs()
            NodeLog.add("[proot] Arch Linux ARM rootfs ready (real bash, glibc, proot-patched pacman).")
            return true
        } catch (e: Exception) {
            NodeLog.add("[proot] Arch rootfs bootstrap error: ${e.message}")
            return false
        } finally {
            try { tarFile.delete() } catch (_: Exception) {}
            try { if (stageDir.exists()) stageDir.deleteRecursively() } catch (_: Exception) {}
        }
    }

    /**
     * Populates the `proot` rootfs (`/bin/sh`, `/bin/bash`, `/usr/bin/`, `/etc/ssl/certs`,
     * `/usr/share/man`, `/var/lib/pacman`, `/tmp`, `/home`, `/workspace`) so the container
     * holds every shell binary, tool, and bridge config internally.
     */
    fun bootstrapRootfs() {
        for (legacyName in listOf("usr/bin/pkg", "usr/bin/pacman", "usr/bin/pacman-key")) {
            val lf = File(rootfsDir, legacyName)
            if (lf.exists() && !isElfBinary(lf)) {
                try {
                    if (lf.length() < 4096L && lf.readText(Charsets.UTF_8).contains(".agents/bin/pkg")) {
                        lf.delete()
                    }
                } catch (_: Exception) {}
            }
        }
        val realRoot = isRealRootfsInstalled()
        val resolv = File(rootfsDir, "etc/resolv.conf")
        val hosts = File(rootfsDir, "etc/hosts")
        val nss = File(rootfsDir, "etc/nsswitch.conf")
        for (rel in listOf("bin", "usr/bin", "usr/local/bin", "etc/ssl/certs", "etc/pacman.d", "dev/shm", "run", "tmp", "root", "home", "workspace", "opt/agy-native", "linkerconfig")) {
            File(rootfsDir, rel).mkdirs()
        }
        val dstLdCfg = File(rootfsDir, "linkerconfig/ld.config.txt")
        if (!dstLdCfg.exists() || dstLdCfg.length() == 0L) {
            try {
                val hostLd = File("/linkerconfig/ld.config.txt")
                val sysLd = File("/system/etc/ld.config.txt")
                when {
                    hostLd.canRead() -> hostLd.copyTo(dstLdCfg, overwrite = true)
                    sysLd.canRead() -> sysLd.copyTo(dstLdCfg, overwrite = true)
                    else -> dstLdCfg.writeText(
                        "dir.default = /opt/agy-native\n" +
                            "dir.system = /system/bin\n" +
                            "dir.vendor = /vendor/bin\n" +
                            "[default]\n" +
                            "namespace.default.isolated = false\n" +
                            "namespace.default.search.paths = /opt/agy-native:/system/lib64:/vendor/lib64:/apex/com.android.runtime/lib64/bionic:/apex/com.android.art/lib64\n" +
                            "namespace.default.permitted.paths = /opt/agy-native:/data:/system:/vendor:/apex:/workspace\n" +
                            "[system]\n" +
                            "namespace.default.isolated = false\n" +
                            "namespace.default.search.paths = /system/lib64:/vendor/lib64:/apex/com.android.runtime/lib64/bionic:/apex/com.android.art/lib64:/opt/agy-native\n" +
                            "namespace.default.permitted.paths = /system:/vendor:/apex:/data:/opt/agy-native:/workspace\n",
                        Charsets.UTF_8
                    )
                }
            } catch (_: Exception) {}
        }
        // Always ensure /etc/ssl/certs/ca-certificates.crt exists (both pre-bootstrap and realRoot)
        val caDest = File(rootfsDir, "etc/ssl/certs/ca-certificates.crt")
        if ((!caDest.exists() || caDest.length() == 0L) && agy.pythonRuntime.caCertFile.exists()) {
            try {
                caDest.parentFile?.mkdirs()
                if (caDest.exists()) caDest.delete()
                agy.pythonRuntime.caCertFile.copyTo(caDest, overwrite = true)
            } catch (_: Exception) {}
        }
        if (!resolv.exists() || resolv.length() == 0L) {
            try { resolv.writeText("nameserver 8.8.8.8\nnameserver 1.1.1.1\n", Charsets.UTF_8) } catch (_: Exception) {}
        }
        if (!hosts.exists() || hosts.length() == 0L) {
            try { hosts.writeText("127.0.0.1 localhost\n::1 localhost\n", Charsets.UTF_8) } catch (_: Exception) {}
        }
        if (!nss.exists() || nss.length() == 0L) {
            try { nss.writeText("passwd: files\ngroup: files\nhosts: files dns\nnetworks: files\n", Charsets.UTF_8) } catch (_: Exception) {}
        }

        val nativeDirQuick = File(agy.appContext.applicationInfo.nativeLibraryDir)
        val nativeAbs = nativeDirQuick.absolutePath
        val localBin = File(rootfsDir, "usr/local/bin")
        val pyCaAbs = agy.pythonRuntime.caCertFile.absolutePath

        fun writeExecWrapper(dst: File, script: String) {
            try {
                if (dst.exists()) dst.delete()
                dst.writeText(script, Charsets.UTF_8)
                dst.setExecutable(true, false)
            } catch (_: Exception) {}
        }

        // Clean ABI-isolated wrappers for bundled Android Bionic binaries (never inherit Arch /usr/lib or /system/lib64 LD_LIBRARY_PATH)
        for ((cmdName, soName) in mapOf(
            "agy" to "libagy.so",
            "cloudflared" to "libcloudflared.so",
            "ffmpeg" to "libffmpeg.so",
            "ffprobe" to "libffprobe.so"
        )) {
            if (File(nativeDirQuick, soName).exists()) {
                writeExecWrapper(
                    File(localBin, cmdName),
                    "#!/bin/sh\nunset LD_LIBRARY_PATH\nexec \"$nativeAbs/$soName\" \"\$@\"\n"
                )
                // Auto-heal stale/wrong-arch (e.g. 32-bit armhf) copies sitting in /workspace/.agents/bin/
                val agentBinFile = File(extTools.agentBinDir, cmdName)
                if (cmdName in setOf("ffmpeg", "ffprobe") && isIncompatibleElfBinary(agentBinFile)) {
                    writeExecWrapper(
                        agentBinFile,
                        "#!/bin/sh\nexec /usr/local/bin/$cmdName \"\$@\"\n"
                    )
                    NodeLog.add("[proot] Replaced incompatible /workspace/.agents/bin/$cmdName with native ARM64 wrapper.")
                }
            }
        }

        // Provide a lightweight ELF/script `file` command when real Arch /usr/bin/file is not installed
        val hasArchFile = realRoot && isElfBinary(File(rootfsDir, "usr/bin/file"))
        val localFileCmd = File(localBin, "file")
        if (hasArchFile) {
            try { localFileCmd.delete() } catch (_: Exception) {}
        } else {
            writeExecWrapper(
                localFileCmd,
                buildString {
                    append("#!/bin/sh\n")
                    append("exec /usr/local/bin/python3 -c '")
                    append("import os,struct,sys\n")
                    append("M={3:\"x86\",40:\"ARM (32-bit armhf/armv7)\",62:\"x86-64\",183:\"ARM aarch64 (64-bit)\"}\n")
                    append("for p in sys.argv[1:]:\n")
                    append("  if p.startswith(\"-\"): continue\n")
                    append("  if os.path.islink(p) and not os.path.exists(p): print(f\"{p}: broken symbolic link to {os.readlink(p)}\"); continue\n")
                    append("  if not os.path.exists(p): print(f\"{p}: cannot open (No such file or directory)\"); continue\n")
                    append("  if os.path.isdir(p): print(f\"{p}: directory\"); continue\n")
                    append("  with open(p,\"rb\") as f: b=f.read(4096)\n")
                    append("  if b.startswith(b\"\\x7fELF\") and len(b)>=20:\n")
                    append("    cls=\"64-bit\" if b[4]==2 else \"32-bit\"\n")
                    append("    end=\"<\" if b[5]==1 else \">\"\n")
                    append("    mach=struct.unpack(end+\"H\",b[18:20])[0]\n")
                    append("    interp=\"\"\n")
                    append("    if b[4]==2 and len(b)>=64:\n")
                    append("      phoff=struct.unpack(end+\"Q\",b[32:40])[0]; phent,phnum=struct.unpack(end+\"HH\",b[54:58])\n")
                    append("      for i in range(phnum):\n")
                    append("        off=phoff+i*phent\n")
                    append("        if off+56<=len(b) and struct.unpack(end+\"I\",b[off:off+4])[0]==3:\n")
                    append("          ioff,isz=struct.unpack(end+\"QQ\",b[off+8:off+24])\n")
                    append("          if ioff+isz<=len(b): interp=\", interpreter \"+b[ioff:ioff+isz].split(b\"\\x00\",1)[0].decode(\"utf-8\",\"replace\")\n")
                    append("    print(f\"{p}: ELF {cls} {M.get(mach, f\\\"machine={mach}\\\")}{interp}\")\n")
                    append("  elif b.startswith(b\"#!\"):\n")
                    append("    print(f\"{p}: script ({b.splitlines()[0].decode(\\\"utf-8\\\",\\\"replace\\\")})\")\n")
                    append("  else:\n")
                    append("    print(f\"{p}: data ({os.path.getsize(p)} bytes)\")\n")
                    append("' \"\$@\"\n")
                }
            )
        }

        // Expose bundled native Android Bionic curl + curl-backed wget when real Arch binaries are not installed
        val hasArchCurl = realRoot && isElfBinary(File(rootfsDir, "usr/bin/curl"))
        val hasCurlCli = File(nativeDirQuick, "libcurl_cli.so").exists()
        val localCurl = File(localBin, "curl")
        if (hasArchCurl) {
            try { localCurl.delete() } catch (_: Exception) {}
        } else if (hasCurlCli) {
            writeExecWrapper(
                localCurl,
                buildString {
                    append("#!/bin/sh\n")
                    append("unset LD_LIBRARY_PATH\n")
                    append("if [ -f \"/etc/ssl/certs/ca-certificates.crt\" ]; then\n")
                    append("  export CURL_CA_BUNDLE=\"/etc/ssl/certs/ca-certificates.crt\"\n")
                    append("  export SSL_CERT_FILE=\"/etc/ssl/certs/ca-certificates.crt\"\n")
                    append("elif [ -f \"$pyCaAbs\" ]; then\n")
                    append("  export CURL_CA_BUNDLE=\"$pyCaAbs\"\n")
                    append("  export SSL_CERT_FILE=\"$pyCaAbs\"\n")
                    append("fi\n")
                    append("exec \"$nativeAbs/libcurl_cli.so\" \"\$@\"\n")
                }
            )
        }

        val hasArchWget = realRoot && isElfBinary(File(rootfsDir, "usr/bin/wget"))
        val localWget = File(localBin, "wget")
        if (hasArchWget) {
            try { localWget.delete() } catch (_: Exception) {}
        } else if (hasCurlCli) {
            // Translate common wget flags cleanly onto our native OpenSSL-3 Bionic curl (avoids BusyBox TLS issues)
            writeExecWrapper(
                localWget,
                buildString {
                    append("#!/bin/sh\n")
                    append("unset LD_LIBRARY_PATH\n")
                    append("if [ -f \"/etc/ssl/certs/ca-certificates.crt\" ]; then\n")
                    append("  export CURL_CA_BUNDLE=\"/etc/ssl/certs/ca-certificates.crt\"\n")
                    append("  export SSL_CERT_FILE=\"/etc/ssl/certs/ca-certificates.crt\"\n")
                    append("elif [ -f \"$pyCaAbs\" ]; then\n")
                    append("  export CURL_CA_BUNDLE=\"$pyCaAbs\"\n")
                    append("  export SSL_CERT_FILE=\"$pyCaAbs\"\n")
                    append("fi\n")
                    append("OUT=\"\"; QUIET=0; INSECURE=0; CONT=0; HEADERS=0; TIMEOUT=\"\"; UA=\"\"; URL=\"\"; PREFIX=\"\"; H_ARGS=\"\"\n")
                    append("set -- \"\$@\"\n")
                    append("CURL_CMD=\"$nativeAbs/libcurl_cli.so\"\n")
                    append("CURL_OPTS=\"-f -L\"\n")
                    append("while [ \$# -gt 0 ]; do\n")
                    append("  case \"\$1\" in\n")
                    append("    -q|--quiet|-nv|--no-verbose) QUIET=1; shift ;;\n")
                    append("    -O|--output-document) OUT=\"\$2\"; shift 2 ;;\n")
                    append("    -O*) OUT=\"\${1#-O}\"; shift ;;\n")
                    append("    --output-document=*) OUT=\"\${1#--output-document=}\"; shift ;;\n")
                    append("    -T|--timeout) TIMEOUT=\"\$2\"; shift 2 ;;\n")
                    append("    --timeout=*) TIMEOUT=\"\${1#--timeout=}\"; shift ;;\n")
                    append("    -U|--user-agent) UA=\"\$2\"; shift 2 ;;\n")
                    append("    --user-agent=*) UA=\"\${1#--user-agent=}\"; shift ;;\n")
                    append("    -P|--directory-prefix) PREFIX=\"\$2\"; shift 2 ;;\n")
                    append("    --directory-prefix=*) PREFIX=\"\${1#--directory-prefix=}\"; shift ;;\n")
                    append("    -c|--continue) CONT=1; shift ;;\n")
                    append("    -S|--server-response) HEADERS=1; shift ;;\n")
                    append("    --no-check-certificate) INSECURE=1; shift ;;\n")
                    append("    -t|--tries|--wait|-w|--limit-rate|--bind-address) shift 2 ;;\n")
                    append("    --tries=*|--wait=*|--limit-rate=*|--header=*) shift ;;\n")
                    append("    --header) shift 2 ;;\n")
                    append("    -nc|--no-clobber|-N|--timestamping|-4|-6|--spider) shift ;;\n")
                    append("    --) shift; break ;;\n")
                    append("    -*) shift ;;\n")
                    append("    *) URL=\"\$1\"; shift ;;\n")
                    append("  esac\n")
                    append("done\n")
                    append("[ -z \"\$URL\" ] && [ \$# -gt 0 ] && URL=\"\$1\"\n")
                    append("[ -z \"\$URL\" ] && { echo \"wget: missing URL\" >&2; exit 1; }\n")
                    append("set -- -f -L\n")
                    append("[ \"\$QUIET\" = \"1\" ] && set -- \"\$@\" -sS\n")
                    append("[ \"\$INSECURE\" = \"1\" ] && set -- \"\$@\" -k\n")
                    append("[ \"\$CONT\" = \"1\" ] && set -- \"\$@\" -C -\n")
                    append("[ \"\$HEADERS\" = \"1\" ] && set -- \"\$@\" -i\n")
                    append("[ -n \"\$TIMEOUT\" ] && set -- \"\$@\" --max-time \"\$TIMEOUT\" --connect-timeout \"\$TIMEOUT\"\n")
                    append("[ -n \"\$UA\" ] && set -- \"\$@\" -A \"\$UA\"\n")
                    append("if [ \"\$OUT\" = \"-\" ]; then\n")
                    append("  exec \"\$CURL_CMD\" \"\$@\" \"\$URL\"\n")
                    append("elif [ -n \"\$OUT\" ]; then\n")
                    append("  exec \"\$CURL_CMD\" \"\$@\" -o \"\$OUT\" \"\$URL\"\n")
                    append("elif [ -n \"\$PREFIX\" ]; then\n")
                    append("  mkdir -p \"\$PREFIX\" && cd \"\$PREFIX\" && exec \"\$CURL_CMD\" \"\$@\" -O \"\$URL\"\n")
                    append("else\n")
                    append("  exec \"\$CURL_CMD\" \"\$@\" -O \"\$URL\"\n")
                    append("fi\n")
                }
            )
        }

        // Always expose ABI-isolated bundled Android Python 3.14 as /usr/local/bin/agy-python3
        // so `pkg` and fallback `pip` NEVER break even if Arch's /usr/bin/python3 hits an OpenSSL ABI mismatch.
        val archPy = File(rootfsDir, "usr/bin/python3")
        val archPyLink = try { Os.readlink(archPy.absolutePath) } catch (_: Exception) { "" }
        if (archPyLink.contains("libpy3.so")) {
            try { archPy.delete() } catch (_: Exception) {}
            try { File(rootfsDir, "usr/bin/python").delete() } catch (_: Exception) {}
        }
        val localAgyPy3 = File(localBin, "agy-python3")
        val localPy3 = File(localBin, "python3")
        val localPy = File(localBin, "python")
        val localPip3 = File(localBin, "pip3")
        val localPip = File(localBin, "pip")
        val hasBundledPy = File(nativeDirQuick, "libpy3.so").exists()
        val pyHomeAbs = agy.pythonRuntime.pythonHome.absolutePath
        val pySiteAbs = agy.pythonRuntime.sitePackages.absolutePath
        val wrappers = buildPythonAndPipWrappers(nativeAbs, pyHomeAbs, pySiteAbs, pyCaAbs)
        if (hasBundledPy) {
            try {
                wrappers["agy-python3"]?.let { writeExecWrapper(localAgyPy3, it) }
                wrappers["python3"]?.let { writeExecWrapper(localPy3, it) }
                localPy.delete()
                Os.symlink("/usr/local/bin/python3", localPy.absolutePath)
                wrappers["pip"]?.let { writeExecWrapper(localPip, it) }
                localPip3.delete()
                Os.symlink("/usr/local/bin/pip", localPip3.absolutePath)
            } catch (_: Exception) {}
        }
        // Always install the unified, self-healing `pkg` CLI in /usr/local/bin/ running on isolated agy-python3
        val pkgPyFile = File(localBin, "pkg_manager.py")
        try {
            pkgPyFile.writeText(UNIFIED_PKG_PY, Charsets.UTF_8)
            pkgPyFile.setExecutable(true, false)
        } catch (_: Exception) {}
        writeExecWrapper(
            File(localBin, "pkg"),
            "#!/bin/sh\n" +
                "PY=\"/usr/local/bin/agy-python3\"\n" +
                "[ ! -x \"\$PY\" ] && PY=\"/usr/bin/python3\"\n" +
                "exec \"\$PY\" /usr/local/bin/pkg_manager.py \"\$@\"\n"
        )
        val localPacman = File(localBin, "pacman")
        if (realRoot) {
            wrappers["pacman"]?.let { writeExecWrapper(localPacman, it) }
            ensureMergedUsrLinkerSymlinks(rootfsDir)
            patchPacmanForProot(rootfsDir)
            return
        } else {
            writeExecWrapper(localPacman, "#!/bin/sh\nexec /usr/local/bin/pkg \"\$@\"\n")
        }

        val dirs = listOf(
            "bin", "usr/bin", "usr/local/bin", "usr/lib", "usr/share/man",
            "etc/ssl/certs", "etc/pacman.d/gnupg", "var/lib/pacman/sync",
            "var/lib/pacman/local", "var/cache/pacman/pkg", "tmp", "home",
            "workspace", "opt/agy-native"
        )
        for (rel in dirs) {
            File(rootfsDir, rel).mkdirs()
        }

        // Link /usr/share/man -> /workspace/.agents/man inside proot
        val manLink = File(rootfsDir, "usr/share/man")
        if (extTools.manDir.exists()) {
            try {
                if (manLink.isDirectory && manLink.list()?.isEmpty() == true) manLink.delete()
                if (!manLink.exists()) Os.symlink("/workspace/.agents/man", manLink.absolutePath)
            } catch (_: Exception) {}
        }

        // Expose native binaries inside rootfs `/usr/bin/` via `/opt/agy-native/` bind mount
        val nativeDir = File(agy.appContext.applicationInfo.nativeLibraryDir)
        val usrBin = File(rootfsDir, "usr/bin")
        val binDir = File(rootfsDir, "bin")

        fun safeSymlink(target: String, link: File, overwrite: Boolean = true) {
            try {
                if (overwrite) link.delete()
                if (!link.exists()) Os.symlink(target, link.absolutePath)
            } catch (_: Exception) {}
        }

        val hasBusybox = File(nativeDir, "libbusybox.so").exists()
        if (hasBusybox) {
            safeSymlink("/opt/agy-native/libbusybox.so", File(usrBin, "busybox"), overwrite = true)
            safeSymlink("/opt/agy-native/libbusybox.so", File(binDir, "sh"), overwrite = true)
            safeSymlink("/opt/agy-native/libbusybox.so", File(binDir, "bash"), overwrite = true)
            val applets = listOf(
                "ash", "awk", "sed", "grep", "egrep", "fgrep", "find", "xargs",
                "tar", "gzip", "gunzip", "bzip2", "bunzip2", "xz", "unxz", "unzip",
                "head", "tail", "wc", "sort", "uniq", "cut", "tr", "diff", "patch",
                "less", "more", "vi", "watch", "which", "realpath", "readlink",
                "dirname", "basename", "stat", "du", "df", "ps", "kill", "pkill",
                "tee", "env", "seq", "printf", "base64", "sha256sum", "md5sum",
                "wget", "nc", "hexdump", "od", "strings", "clear", "reset",
                "ls", "cat", "cp", "mv", "rm", "mkdir", "rmdir", "touch", "chmod", "ln", "echo"
            )
            for (app in applets) {
                safeSymlink("/opt/agy-native/libbusybox.so", File(usrBin, app), overwrite = true)
            }
        } else {
            safeSymlink("/system/bin/sh", File(binDir, "sh"), overwrite = false)
            safeSymlink("/system/bin/sh", File(binDir, "bash"), overwrite = false)
        }

        val nativeMap = mapOf(
            "agy" to "libagy.so",
            "cloudflared" to "libcloudflared.so",
            "zstd" to "libzstd_cli.so",
            "unzstd" to "libzstd_cli.so",
            "sqlite3" to "libsqlite3_cli.so",
            "jq" to "libjq_cli.so"
        )
        for ((cmdName, soName) in nativeMap) {
            if (File(nativeDir, soName).exists()) {
                writeExecWrapper(
                    File(usrBin, cmdName),
                    "#!/bin/sh\nunset LD_LIBRARY_PATH\nexec \"$nativeAbs/$soName\" \"\$@\"\n"
                )
            }
        }

        // Install pip wrapper inside pre-bootstrap rootfs `/usr/bin/`
        writeExecWrapper(File(usrBin, "pip"), "#!/bin/sh\nexec /usr/local/bin/pip \"\$@\"\n")
        safeSymlink("/usr/bin/pip", File(usrBin, "pip3"), overwrite = true)

        // Install ag-browser helper so agy CLI / shell agents can invoke browser & DOM tools
        writeExecWrapper(
            File(usrBin, "ag-browser"),
            "#!/bin/sh\n" +
                "TOOL=\"\${1:-read_page}\"\n" +
                "ARGS=\"\${2:-{}}\"\n" +
                "exec /usr/local/bin/python3 -c 'import json,os,sys,urllib.request;u=os.environ.get(\"AGY_BRIDGE_URL\",\"http://127.0.0.1:8766\")+\"/browser/tool\";t=os.environ.get(\"AGY_BRIDGE_TOKEN\",\"\");req=urllib.request.Request(u,data=json.dumps({\"name\":sys.argv[1],\"args\":json.loads(sys.argv[2])}).encode(),headers={\"Content-Type\":\"application/json\",\"Authorization\":\"Bearer \"+t});print(urllib.request.urlopen(req,timeout=20).read().decode())' \"\$TOOL\" \"\$ARGS\"\n"
        )

        // Install `rish` / `shizuku-shell` + local-Shizuku `adb` bridge inside proot so shell agents
        // can execute raw host-Android ADB commands (UID 2000 shell / UID 0 root) via Shizuku.
        val rishScript = """
            #!/usr/local/bin/python3
            import json, os, sys, urllib.error, urllib.request

            args = sys.argv[1:]
            if not args:
                if not sys.stdin.isatty():
                    cmd = sys.stdin.read()
                else:
                    cmd = "id && uname -a"
            elif args[0] == "-c" and len(args) > 1:
                cmd = " ".join(args[1:])
            else:
                cmd = " ".join(args)

            base = os.environ.get("AGY_BRIDGE_URL", "http://127.0.0.1:8766").rstrip("/")
            tok = os.environ.get("AGY_BRIDGE_TOKEN", "")
            payload = json.dumps({"command": cmd, "normalizeAdb": False, "timeoutMs": 60000}).encode("utf-8")
            req = urllib.request.Request(
                base + "/shizuku/exec",
                data=payload,
                headers={"Content-Type": "application/json", "Authorization": "Bearer " + tok},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=65) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                try:
                    res = json.loads(e.read().decode("utf-8"))
                except Exception:
                    sys.stderr.write(f"rish HTTP {e.code}: {e.reason}\n")
                    sys.exit(1)
            except Exception as e:
                sys.stderr.write(f"rish bridge error: {e}\n")
                sys.exit(1)

            if res.get("stdout"):
                sys.stdout.write(res["stdout"])
                if not res["stdout"].endswith("\n"):
                    sys.stdout.write("\n")
            if res.get("stderr"):
                sys.stderr.write(res["stderr"])
                if not res["stderr"].endswith("\n"):
                    sys.stderr.write("\n")
            if not res.get("stdout") and not res.get("stderr") and res.get("error"):
                sys.stderr.write(str(res["error"]) + "\n")
            code = res.get("exitCode", 0 if res.get("ok") else 1)
            sys.exit(0 if code is None else (code if isinstance(code, int) and code >= 0 else 1))
        """.trimIndent() + "\n"
        writeExecWrapper(File(usrBin, "rish"), rishScript)
        safeSymlink("/usr/bin/rish", File(usrBin, "shizuku-shell"), overwrite = true)

        val adbFile = File(usrBin, "adb")
        if (!isElfBinary(adbFile)) {
            val adbShim = """
                #!/usr/local/bin/python3
                import json, os, sys, urllib.error, urllib.request

                args = sys.argv[1:]
                raw = "adb " + " ".join(args) if args else "adb devices"
                base = os.environ.get("AGY_BRIDGE_URL", "http://127.0.0.1:8766").rstrip("/")
                tok = os.environ.get("AGY_BRIDGE_TOKEN", "")
                payload = json.dumps({"command": raw, "normalizeAdb": True, "timeoutMs": 60000}).encode("utf-8")
                req = urllib.request.Request(
                    base + "/shizuku/exec",
                    data=payload,
                    headers={"Content-Type": "application/json", "Authorization": "Bearer " + tok},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=65) as resp:
                        res = json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as e:
                    try:
                        res = json.loads(e.read().decode("utf-8"))
                    except Exception:
                        sys.stderr.write(f"adb (shizuku) HTTP {e.code}: {e.reason}\n")
                        sys.exit(1)
                except Exception as e:
                    sys.stderr.write(f"adb (shizuku) bridge error: {e}\n")
                    sys.exit(1)

                if res.get("stdout"):
                    sys.stdout.write(res["stdout"])
                if res.get("stderr"):
                    sys.stderr.write(res["stderr"])
                if not res.get("stdout") and not res.get("stderr") and res.get("error"):
                    sys.stderr.write(str(res["error"]) + "\n")
                code = res.get("exitCode", 0 if res.get("ok") else 1)
                sys.exit(0 if code is None else (code if isinstance(code, int) and code >= 0 else 1))
            """.trimIndent() + "\n"
            writeExecWrapper(adbFile, adbShim)
        }
    }

    /**
     * Builds the inside-proot environment map so the shell, bridge, Python, and pacman
     * all operate relative to the container rootfs without mixing Arch glibc and Android Bionic ABIs.
     */
    fun buildInProotEnv(): LinkedHashMap<String, String> {
        val env = LinkedHashMap<String, String>()
        for (legacyName in listOf("usr/bin/pkg", "usr/bin/pacman", "usr/bin/pacman-key")) {
            val lf = File(rootfsDir, legacyName)
            if (lf.exists() && !isElfBinary(lf)) {
                try {
                    if (lf.length() < 4096L && lf.readText(Charsets.UTF_8).contains(".agents/bin/pkg")) {
                        lf.delete()
                    }
                } catch (_: Exception) {}
            }
        }
        val realRoot = isRealRootfsInstalled()
        env["HOME"] = "/workspace"
        env["XDG_CONFIG_HOME"] = "/workspace/.config"
        env["XDG_DATA_HOME"] = "/workspace/.local/share"
        env["XDG_CACHE_HOME"] = "/workspace/.cache"
        env["USER"] = "root"
        env["LOGNAME"] = "root"
        env["TMPDIR"] = "/tmp"
        env["TERM"] = "xterm-256color"
        env["SHELL"] = if (File(rootfsDir, "usr/bin/bash").exists()) "/usr/bin/bash" else "/bin/sh"
        env["AGY_WORKSPACE"] = "/workspace"
        env["AGY_BIN"] = "/usr/local/bin/agy"
        env["AGY_BRIDGE_URL"] = "http://127.0.0.1:${NodeForegroundService.PORT}"
        env["AGY_BRIDGE_TOKEN"] = NodeForegroundService.getOrCreateToken(agy.appContext)
        env["PYTHONUNBUFFERED"] = "1"
        env["PAGER"] = "cat"
        env["MANPAGER"] = "cat"
        env["NO_COLOR"] = "1"
        env["CLICOLOR"] = "0"
        env["EDITOR"] = "vi"
        env["LANG"] = "C.UTF-8"
        env["LC_ALL"] = "C.UTF-8"
        env["PS1"] = "[arch@android \\W]# "
        env["PROOT_TMP_DIR"] = agy.tmpDir.absolutePath
        if (prootLoader.exists()) env["PROOT_LOADER"] = prootLoader.absolutePath

        val caFile = File(rootfsDir, "etc/ssl/certs/ca-certificates.crt")
        val caPath = if (caFile.exists() && caFile.length() > 0L) "/etc/ssl/certs/ca-certificates.crt"
        else if (agy.pythonRuntime.caCertFile.exists()) agy.pythonRuntime.caCertFile.absolutePath else ""
        if (caPath.isNotBlank()) {
            env["SSL_CERT_FILE"] = caPath
            env["REQUESTS_CA_BUNDLE"] = caPath
            env["CURL_CA_BUNDLE"] = caPath
        }

        // Never leak Android Bionic PYTHONHOME/PYTHONPATH/PIP_TARGET into the Arch glibc shell;
        // /usr/local/bin/agy-python3 sets those cleanly inside its own isolated wrapper.
        val pyScriptsBin = agy.pythonRuntime.scriptsBinDir.absolutePath
        val pySiteBin = "${agy.pythonRuntime.sitePackages.absolutePath}/bin"
        env["PYTHON_SITE"] = agy.pythonRuntime.sitePackages.absolutePath
        env["PIP_CACHE_DIR"] = agy.pythonRuntime.pipCacheDir.absolutePath
        env["PIP_BREAK_SYSTEM_PACKAGES"] = "1"
        env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
        if (!realRoot) {
            agy.pythonRuntime.applyEnv(env)
            env.remove("LD_LIBRARY_PATH")
            env.remove("PIP_TARGET")
        }
        if (realRoot) {
            env.remove("PYTHONHOME")
            env.remove("PYTHONPATH")
            env.remove("PIP_TARGET")
            env["PATH"] = "/usr/local/sbin:/usr/local/bin:/usr/bin:/usr/sbin:/sbin:/bin:/workspace/.agents/bin:$pyScriptsBin:$pySiteBin:/opt/agy-native"
            env["MANPATH"] = "/usr/share/man:/workspace/.agents/man"
            env["PYTHON_BIN"] = "/usr/local/bin/python3"
            if (caPath.isNotBlank()) {
                env["SSL_CERT_FILE"] = caPath
                env["REQUESTS_CA_BUNDLE"] = caPath
                env["CURL_CA_BUNDLE"] = caPath
                env["PIP_CERT"] = caPath
            }
            extTools.applyEnvFile(env, insideProot = true)
            env.remove("LD_LIBRARY_PATH")
            env.remove("PYTHONHOME")
            env.remove("PYTHONPATH")
            env.remove("PIP_TARGET")
            return env
        }

        env["PATH"] = listOf(
            "/usr/local/bin",
            "/usr/bin",
            "/bin",
            "/workspace/.agents/bin",
            pyScriptsBin,
            pySiteBin,
            "/opt/agy-native",
            "/system/bin",
            "/system/xbin"
        ).joinToString(":")
        env["MANPATH"] = "/usr/share/man:/workspace/.agents/man"
        env["PYTHON_BIN"] = if (isProotAvailable()) "/usr/local/bin/python3" else agy.pythonRuntime.pythonBin.absolutePath
        if (caPath.isNotBlank()) {
            env["SSL_CERT_FILE"] = caPath
            env["REQUESTS_CA_BUNDLE"] = caPath
            env["CURL_CA_BUNDLE"] = caPath
            env["PIP_CERT"] = caPath
        }
        extTools.applyEnvFile(env, insideProot = true)
        env.remove("LD_LIBRARY_PATH")
        env.remove("PIP_TARGET")
        return env
    }

    /**
     * Wraps [cmdArgs] in a full `proot` invocation (`--link2symlink`, `--sysvipc`, `-0`,
     * `-r rootfsDir`, `/dev`, `/proc`, `/sys`, `/dev/shm`, `/workspace`, `/home`, `/tmp`).
     */
    fun buildProotCommand(innerArgs: List<String>): List<String> {
        bootstrapRootfs()
        if (!isProotAvailable()) return innerArgs
        val nativeDir = agy.appContext.applicationInfo.nativeLibraryDir
        val wsAbs = agy.workspaceDir.absolutePath
        val shmDir = File(rootfsDir, "dev/shm").apply { mkdirs() }
        return buildList {
            add(prootBin.absolutePath)
            add("--link2symlink")
            add("--sysvipc")
            add("-0")
            add("-r"); add(rootfsDir.absolutePath)
            add("-b"); add("/dev")
            add("-b"); add("/proc")
            add("-b"); add("/sys")
            add("-b"); add("${shmDir.absolutePath}:/dev/shm")
            if (File("/system").exists()) { add("-b"); add("/system") }
            if (File("/vendor").exists()) { add("-b"); add("/vendor") }
            if (File("/apex").exists()) { add("-b"); add("/apex") }
            if (File("/linkerconfig/ld.config.txt").canRead()) {
                add("-b"); add("/linkerconfig/ld.config.txt:/linkerconfig/ld.config.txt")
            }
            add("-b"); add("$nativeDir:/opt/agy-native")
            add("-b"); add("$nativeDir:$nativeDir")
            add("-b"); add("$wsAbs:/workspace")
            add("-b"); add("$wsAbs:$wsAbs")
            add("-b"); add("${agy.homeDir.absolutePath}:/home")
            add("-b"); add("${agy.homeDir.absolutePath}:${agy.homeDir.absolutePath}")
            add("-b"); add("${agy.tmpDir.absolutePath}:/tmp")
            add("-b"); add("${agy.tmpDir.absolutePath}:${agy.tmpDir.absolutePath}")
            val pyHome = agy.pythonRuntime.pythonHome
            if (pyHome.exists()) {
                add("-b"); add("${pyHome.absolutePath}:${pyHome.absolutePath}")
            }
            add("-w"); add("/workspace")
            addAll(innerArgs)
        }
    }

    /**
     * Executes a shell command inside the `proot` container through the VT100 terminal emulator.
     * When the real Arch Linux ARM rootfs is installed, runs directly in `/usr/bin/bash` with zero shims.
     */
    fun execShellCommand(
        shellCmd: String,
        timeoutSec: Long,
        isCancelled: () -> Boolean
    ): Pair<Boolean, String> {
        if (isProotAvailable() && !isRealRootfsInstalled()) {
            ensureArchRootfsAsync()
        }
        val wrapped = if (isProotAvailable()) shellCmd else extTools.buildPtyShellPrefix() + shellCmd
        val shellBin = if (isProotAvailable()) {
            if (File(rootfsDir, "usr/bin/bash").exists()) "/usr/bin/bash" else "/bin/sh"
        } else {
            "/system/bin/sh"
        }
        val (ok, output) = execCommand(listOf(shellBin, "-c", wrapped), timeoutSec, isCancelled, usePty = false)
        if (!ok) {
            val diag = diagnoseShellFailure(shellCmd, output, agy.workspaceDir, rootfsDir)
            if (diag.isNotBlank()) return false to "$output\n$diag"
        }
        return ok to output
    }

    /**
     * Executes [innerArgs] inside `proot` using `PtyProcess.spawn` + [TerminalScreenBuffer] VT100 emulation
     * (falling back to `ProcessBuilder` only when `PtyProcess` is unavailable, e.g., JVM unit tests).
     */
    fun execCommand(
        innerArgs: List<String>,
        timeoutSec: Long,
        isCancelled: () -> Boolean,
        usePty: Boolean = true
    ): Pair<Boolean, String> {
        val cmdArgs = buildProotCommand(innerArgs)
        val envMap = if (isProotAvailable()) buildInProotEnv() else LinkedHashMap<String, String>(System.getenv()).also {
            extTools.applyEnvFile(it)
        }
        val envArray = envMap.entries.map { "${it.key}=${it.value}" }.toTypedArray()

        val pty = if (usePty) {
            try {
                if (cmdArgs.isNotEmpty()) {
                    PtyProcess.spawn(cmdArgs[0], cmdArgs.toTypedArray(), envArray, agy.workspaceDir.absolutePath)
                } else null
            } catch (_: UnsatisfiedLinkError) {
                null
            } catch (_: Throwable) {
                null
            }
        } else null

        if (pty != null) {
            return runViaPtyEmulator(pty, timeoutSec, isCancelled)
        }
        return runViaProcessBuilder(cmdArgs, envMap, timeoutSec, isCancelled)
    }

    private fun runViaPtyEmulator(
        pty: PtyProcess,
        timeoutSec: Long,
        isCancelled: () -> Boolean
    ): Pair<Boolean, String> {
        try { pty.outputStream.write(4); pty.outputStream.flush() } catch (_: Exception) {}

        val screen = TerminalScreenBuffer()
        val readerThread = Thread {
            try {
                pty.inputStream.bufferedReader(Charsets.UTF_8).use { r ->
                    val buf = CharArray(4096)
                    while (true) {
                        val n = r.read(buf)
                        if (n <= 0) break
                        synchronized(screen) { screen.feed(buf, n) }
                    }
                }
            } catch (_: Exception) {}
        }.apply { isDaemon = true; start() }

        val exitCodeRef = AtomicInteger(-1)
        val doneFlag = AtomicBoolean(false)
        val waiterThread = Thread {
            try { exitCodeRef.set(pty.waitFor()) } catch (_: Exception) { exitCodeRef.set(-1) } finally { doneFlag.set(true) }
        }.apply { isDaemon = true; start() }

        val deadlineMs = System.currentTimeMillis() + timeoutSec * 1000L
        while (!doneFlag.get()) {
            if (isCancelled()) {
                try { pty.destroy() } catch (_: Exception) {}
                waiterThread.join(400)
                readerThread.join(400)
                return false to "Command cancelled by user."
            }
            if (System.currentTimeMillis() >= deadlineMs) {
                try { pty.destroy() } catch (_: Exception) {}
                waiterThread.join(500)
                readerThread.join(600)
                val partial = synchronized(screen) { screen.render().take(4000) }
                return false to "Command timed out after ${timeoutSec}s.\n${partial.ifBlank { "(no output)" }}"
            }
            try { Thread.sleep(150) } catch (_: InterruptedException) { break }
        }
        readerThread.join(1000)
        try { pty.destroy() } catch (_: Exception) {}
        val output = synchronized(screen) { screen.render() }
            .replace(Regex("(?m)^proot warning: can't sanitize binding [^\\r\\n]*\\r?\\n?"), "")
            .replace(Regex("(?m)^WARNING: linker: Warning: failed to find generated linker configuration[^\\r\\n]*\\r?\\n?"), "")
            .trim()
        val code = exitCodeRef.get()
        val trimmed = if (output.length > 12_000) output.take(12_000) + "\n… [truncated]" else output
        val body = trimmed.ifBlank { "(no output)" }
        return if (code == 0) true to "Exit code 0\n$body" else false to "Command failed (exit code $code):\n$body"
    }

    private fun runViaProcessBuilder(
        cmdArgs: List<String>,
        envMap: Map<String, String>,
        timeoutSec: Long,
        isCancelled: () -> Boolean
    ): Pair<Boolean, String> {
        val pb = ProcessBuilder(cmdArgs)
        pb.directory(agy.workspaceDir)
        pb.redirectErrorStream(true)
        pb.environment().putAll(envMap)
        val proc = pb.start()
        try { proc.outputStream.close() } catch (_: Exception) {}

        val screen = TerminalScreenBuffer()
        val readerThread = Thread {
            try {
                proc.inputStream.bufferedReader(Charsets.UTF_8).use { r ->
                    val buf = CharArray(4096)
                    while (true) {
                        val n = r.read(buf)
                        if (n <= 0) break
                        synchronized(screen) { screen.feed(buf, n) }
                    }
                }
            } catch (_: Exception) {}
        }.apply { isDaemon = true; start() }

        val deadlineMs = System.currentTimeMillis() + timeoutSec * 1000L
        var finished = false
        while (!finished) {
            if (isCancelled()) {
                proc.destroyForcibly()
                readerThread.join(400)
                return false to "Command cancelled by user."
            }
            if (System.currentTimeMillis() >= deadlineMs) {
                proc.destroyForcibly()
                readerThread.join(600)
                val partial = synchronized(screen) { screen.render().take(4000) }
                return false to "Command timed out after ${timeoutSec}s.\n${partial.ifBlank { "(no output)" }}"
            }
            finished = proc.waitFor(250, TimeUnit.MILLISECONDS)
        }
        readerThread.join(1000)
        val output = synchronized(screen) { screen.render() }
            .replace(Regex("(?m)^proot warning: can't sanitize binding [^\\r\\n]*\\r?\\n?"), "")
            .replace(Regex("(?m)^WARNING: linker: Warning: failed to find generated linker configuration[^\\r\\n]*\\r?\\n?"), "")
            .trim()
        val code = proc.exitValue()
        val trimmed = if (output.length > 12_000) output.take(12_000) + "\n… [truncated]" else output
        val body = trimmed.ifBlank { "(no output)" }
        return if (code == 0) true to "Exit code 0\n$body" else false to "Command failed (exit code $code):\n$body"
    }

    /**
     * Lightweight VT100/ANSI terminal screen-buffer emulator that maintains scrollback + active
     * line cursor so `\r` overwrites, `\b` backspaces, and CSI/OSC escape codes render cleanly.
     */
    class TerminalScreenBuffer(private val maxChars: Int = 24_000) {
        private val scrollback = StringBuilder()
        private val curLine = StringBuilder()
        private var cursor = 0
        private var state = 0 // 0=normal, 1=ESC, 2=CSI, 3=OSC, 4=OSC_ESC

        fun feed(buf: CharArray, len: Int) {
            for (i in 0 until len) {
                if (scrollback.length >= maxChars) break
                val ch = buf[i]
                when (state) {
                    1 -> state = when (ch) {
                        '[' -> 2
                        ']' -> 3
                        else -> 0
                    }
                    2 -> {
                        if (ch in '@'..'~') {
                            if (ch == 'K') {
                                if (cursor < curLine.length) curLine.setLength(cursor)
                            }
                            state = 0
                        }
                    }
                    3 -> {
                        if (ch == '\u0007') state = 0
                        else if (ch == '\u001B') state = 4
                    }
                    4 -> {
                        state = if (ch == '\\') 0 else 3
                    }
                    else -> when (ch) {
                        '\u001B' -> state = 1
                        '\r' -> cursor = 0
                        '\n' -> {
                            scrollback.append(curLine).append('\n')
                            curLine.setLength(0)
                            cursor = 0
                        }
                        '\b' -> if (cursor > 0) cursor--
                        else -> {
                            if (cursor < curLine.length) {
                                curLine.setCharAt(cursor, ch)
                            } else {
                                while (curLine.length < cursor) curLine.append(' ')
                                curLine.append(ch)
                            }
                            cursor++
                        }
                    }
                }
            }
        }

        fun render(): String {
            return if (curLine.isEmpty()) scrollback.toString()
            else scrollback.toString() + curLine.toString()
        }
    }

    companion object {
        private fun readU16(b: ByteArray, off: Int, le: Boolean): Int {
            val b0 = b[off].toInt() and 0xFF
            val b1 = b[off + 1].toInt() and 0xFF
            return if (le) (b0 or (b1 shl 8)) else ((b0 shl 8) or b1)
        }

        private fun readU32(b: ByteArray, off: Int, le: Boolean): Long {
            var v = 0L
            for (i in 0 until 4) {
                val shift = if (le) i * 8 else (3 - i) * 8
                v = v or ((b[off + i].toLong() and 0xFFL) shl shift)
            }
            return v
        }

        private fun readU64(b: ByteArray, off: Int, le: Boolean): Long {
            var v = 0L
            for (i in 0 until 8) {
                val shift = if (le) i * 8 else (7 - i) * 8
                v = v or ((b[off + i].toLong() and 0xFFL) shl shift)
            }
            return v
        }

        /**
         * Returns true if [file] is a broken symlink or an ELF binary targeting an architecture
         * incompatible with this 64-bit `aarch64` (`arm64-v8a`) container (such as 32-bit `armhf` or `x86_64`).
         */
        fun isIncompatibleElfBinary(file: File): Boolean {
            return try {
                val path = file.toPath()
                if (java.nio.file.Files.isSymbolicLink(path) && !file.exists()) return true
                if (!file.exists() || !file.isFile || file.length() < 20L) return false
                val hdr = ByteArray(20)
                val n = file.inputStream().use { it.read(hdr) }
                if (n < 20) return false
                if (hdr[0] != 0x7F.toByte() || hdr[1] != 'E'.code.toByte() || hdr[2] != 'L'.code.toByte() || hdr[3] != 'F'.code.toByte()) {
                    return false
                }
                val eiClass = hdr[4].toInt() and 0xFF
                val le = (hdr[5].toInt() and 0xFF) == 1
                val eMachine = readU16(hdr, 18, le)
                eiClass != 2 || eMachine != 183 // EM_AARCH64 = 183
            } catch (_: Exception) {
                false
            }
        }

        /**
         * Inspects an existing file (or broken symlink) to explain why executing it failed in the
         * `aarch64` proot container (wrong ELF architecture, missing `PT_INTERP` dynamic linker,
         * broken symlink, or bad script shebang). Returns `null` if no defect is detected.
         */
        fun inspectExecutableFile(file: File, rootfsDir: File? = null): String? {
            return try {
                val path = file.toPath()
                if (java.nio.file.Files.isSymbolicLink(path) && !file.exists()) {
                    val target = try { java.nio.file.Files.readSymbolicLink(path).toString() } catch (_: Exception) { "?" }
                    return "broken symlink -> '$target'."
                }
                if (!file.exists() || !file.isFile) return null
                val buf = ByteArray(minOf(file.length(), 4096L).toInt().coerceAtLeast(1))
                val n = file.inputStream().use { it.read(buf) }
                if (n < 2) return null

                // Check shebang script
                if (buf[0] == '#'.code.toByte() && buf[1] == '!'.code.toByte()) {
                    val firstLine = String(buf, 0, n, Charsets.UTF_8).substringBefore('\n')
                    if (firstLine.endsWith("\r")) {
                        return "script has Windows CRLF line endings in its shebang (fix with: sed -i 's/\\r\$//' \"${file.name}\")."
                    }
                    val interp = firstLine.removePrefix("#!").trim().split(Regex("\\s+")).firstOrNull().orEmpty()
                    if (interp.startsWith("/") && rootfsDir != null) {
                        val inRoot = File(rootfsDir, interp.removePrefix("/"))
                        val onHost = if (interp.startsWith("/system/")) File(interp) else null
                        if (!inRoot.exists() && (onHost == null || !onHost.exists())) {
                            return "script shebang interpreter '$interp' does not exist in this container."
                        }
                    }
                    return null
                }

                // Check ELF header
                if (n >= 20 && buf[0] == 0x7F.toByte() && buf[1] == 'E'.code.toByte() && buf[2] == 'L'.code.toByte() && buf[3] == 'F'.code.toByte()) {
                    val eiClass = buf[4].toInt() and 0xFF
                    val le = (buf[5].toInt() and 0xFF) == 1
                    val eMachine = readU16(buf, 18, le)
                    val archLabel = when (eMachine) {
                        40 -> "32-bit ARM (armhf/armv7)"
                        183 -> "64-bit ARM (aarch64)"
                        62 -> "64-bit x86_64"
                        3 -> "32-bit x86"
                        else -> "ELF machine=$eMachine"
                    }
                    if (eiClass != 2 || eMachine != 183) {
                        return "is an $archLabel ELF binary, which CANNOT run in this 64-bit aarch64 Android container. Remove it and use a native aarch64/arm64 binary, preinstalled tools on PATH (e.g. `ffmpeg`, `ffprobe`), or `pkg -Sy --noconfirm <package>`."
                    }

                    // 64-bit aarch64 ELF: inspect PT_INTERP dynamic linker if present
                    if (n >= 64) {
                        val phoff = readU64(buf, 32, le)
                        val phentsize = readU16(buf, 54, le)
                        val phnum = readU16(buf, 56, le)
                        if (phoff > 0 && phentsize >= 56 && phnum in 1..64) {
                            for (i in 0 until phnum) {
                                val off = (phoff + i.toLong() * phentsize).toInt()
                                if (off < 0 || off + 56 > n) break
                                val pType = readU32(buf, off, le)
                                if (pType == 3L) { // PT_INTERP
                                    val pOff = readU64(buf, off + 8, le).toInt()
                                    val pSize = readU64(buf, off + 32, le).toInt()
                                    if (pOff in 0 until n && pSize in 1..256 && pOff + pSize <= n) {
                                        val rawInterp = String(buf, pOff, pSize, Charsets.UTF_8).substringBefore('\u0000').trim()
                                        if (rawInterp.startsWith("/") && rootfsDir != null) {
                                            val direct = File(rootfsDir, rawInterp.removePrefix("/"))
                                            val mergedUsr = if (rawInterp.startsWith("/lib/")) File(rootfsDir, "usr$rawInterp") else null
                                            val hostSys = if (rawInterp.startsWith("/system/")) File(rawInterp) else null
                                            val exists = direct.exists() || (mergedUsr?.exists() == true) || (hostSys?.exists() == true)
                                            if (!exists) {
                                                return "is a 64-bit aarch64 ELF binary requiring missing dynamic linker '$rawInterp' (use a native/bundled binary on PATH or wait for Arch glibc rootfs / install via `pkg`)."
                                            }
                                        }
                                    }
                                    break
                                }
                            }
                        }
                    }
                }
                null
            } catch (_: Exception) {
                null
            }
        }

        /**
         * Scans failed shell output for `: <path>: not found` / `Exec format error` / `Permission denied`
         * and returns actionable `[Binary Diagnostic]` lines when the referenced binary actually exists
         * but is incompatible with this `aarch64` container.
         */
        fun diagnoseShellFailure(
            shellCmd: String,
            output: String,
            workspaceDir: File,
            rootfsDir: File? = null
        ): String {
            val errRegex = Regex(
                "(?:sh|bash):\\s*(?:line\\s+\\d+:\\s*)?([^:\\s'\"]+):\\s*(?:not found|No such file or directory|Exec format error|Permission denied|cannot execute)",
                RegexOption.IGNORE_CASE
            )
            val matches = errRegex.findAll(output).map { it.groupValues[1].trim() }.distinct().toList()
            if (matches.isEmpty()) return ""

            // Detect leading `cd <dir>` so relative `./ffmpeg` paths resolve accurately
            val cdDir = Regex("^\\s*cd\\s+(?:\"([^\"]+)\"|'([^']+)'|([^\\s;&|]+))")
                .find(shellCmd)
                ?.let { m -> (m.groupValues[1].ifBlank { m.groupValues[2] }.ifBlank { m.groupValues[3] }).trim() }
                .orEmpty()

            fun resolveCandidate(rawPath: String): File {
                val effective = if (rawPath.startsWith("/")) {
                    rawPath
                } else if (cdDir.isNotBlank()) {
                    "${cdDir.trimEnd('/')}/${rawPath.removePrefix("./")}"
                } else {
                    "/workspace/${rawPath.removePrefix("./")}"
                }
                return when {
                    effective == "/workspace" -> workspaceDir
                    effective.startsWith("/workspace/") -> File(workspaceDir, effective.removePrefix("/workspace/"))
                    effective.startsWith(workspaceDir.absolutePath) -> File(effective)
                    rootfsDir != null && effective.startsWith("/") -> File(rootfsDir, effective.removePrefix("/"))
                    else -> File(workspaceDir, effective)
                }
            }

            val notes = mutableListOf<String>()
            for (rawPath in matches.take(3)) {
                val f = resolveCandidate(rawPath)
                val reason = inspectExecutableFile(f, rootfsDir)
                if (reason != null) {
                    notes.add("[Binary Diagnostic] `$rawPath`: $reason")
                }
            }
            return notes.joinToString("\n")
        }

        /**
         * Ensures a merged-`/usr` Arch Linux ARM rootfs always resolves guest `PT_INTERP = /lib/ld-linux-aarch64.so.1`
         * (as well as `/lib64`, `/sbin`, `/bin/sh`, and `/bin/bash`) without dereferencing symlinks.
         */
        fun ensureMergedUsrLinkerSymlinks(rootfsDir: File): Boolean {
            return try {
                val usrLibDir = File(rootfsDir, "usr/lib")
                val usrLd = File(usrLibDir, "ld-linux-aarch64.so.1")
                if (!Files.exists(usrLd.toPath(), LinkOption.NOFOLLOW_LINKS) && !usrLd.exists()) return false

                fun ensureDirSymlinkOrFallback(
                    linkName: String,
                    relTarget: String,
                    fallbackSubpath: Pair<String, String>? = null
                ) {
                    val linkFile = File(rootfsDir, linkName)
                    val linkPath = linkFile.toPath()
                    if (Files.isSymbolicLink(linkPath)) {
                        val cur = try { Files.readSymbolicLink(linkPath).toString() } catch (_: Exception) { "" }
                        if (cur == relTarget || cur == "/$relTarget") return
                        Files.deleteIfExists(linkPath)
                    } else if (Files.exists(linkPath, LinkOption.NOFOLLOW_LINKS)) {
                        if (linkFile.isDirectory && (linkFile.list()?.isEmpty() == true)) {
                            linkFile.delete()
                        } else {
                            if (fallbackSubpath != null) {
                                val subFile = File(linkFile, fallbackSubpath.first)
                                val subPath = subFile.toPath()
                                if (!Files.exists(subPath, LinkOption.NOFOLLOW_LINKS) && !subFile.exists()) {
                                    try {
                                        Files.createSymbolicLink(subPath, Paths.get(fallbackSubpath.second))
                                    } catch (_: Throwable) {
                                        try {
                                            Os.symlink(File(rootfsDir, "$relTarget/${fallbackSubpath.first}").absolutePath, subFile.absolutePath)
                                        } catch (_: Exception) {}
                                    }
                                }
                            }
                            return
                        }
                    }
                    try {
                        Files.createSymbolicLink(linkPath, Paths.get(relTarget))
                    } catch (_: Throwable) {
                        try { Os.symlink(File(rootfsDir, relTarget).absolutePath, linkFile.absolutePath) } catch (_: Exception) {}
                    }
                }

                ensureDirSymlinkOrFallback("lib", "usr/lib", "ld-linux-aarch64.so.1" to "../usr/lib/ld-linux-aarch64.so.1")
                ensureDirSymlinkOrFallback("lib64", "usr/lib", "ld-linux-aarch64.so.1" to "../usr/lib/ld-linux-aarch64.so.1")
                ensureDirSymlinkOrFallback("sbin", "usr/bin")

                val usrBash = File(rootfsDir, "usr/bin/bash")
                if (Files.exists(usrBash.toPath(), LinkOption.NOFOLLOW_LINKS) || usrBash.exists()) {
                    val binFile = File(rootfsDir, "bin")
                    val binPath = binFile.toPath()
                    if (Files.exists(binPath, LinkOption.NOFOLLOW_LINKS) && !Files.isSymbolicLink(binPath) && binFile.isDirectory) {
                        for (shName in listOf("bash", "sh")) {
                            val f = File(binFile, shName)
                            val p = f.toPath()
                            val curTarget = if (Files.isSymbolicLink(p)) {
                                try { Files.readSymbolicLink(p).toString() } catch (_: Exception) { "" }
                            } else ""
                            if ((!Files.exists(p, LinkOption.NOFOLLOW_LINKS) && !f.exists()) || curTarget.contains("system/bin") || curTarget.contains("libbusybox")) {
                                try { Files.deleteIfExists(p) } catch (_: Exception) {}
                                try {
                                    Files.createSymbolicLink(p, Paths.get("../usr/bin/bash"))
                                } catch (_: Throwable) {
                                    try { Os.symlink(usrBash.absolutePath, f.absolutePath) } catch (_: Exception) {}
                                }
                            }
                        }
                    } else {
                        ensureDirSymlinkOrFallback("bin", "usr/bin")
                    }
                }
                val libLd = File(rootfsDir, "lib/ld-linux-aarch64.so.1")
                Files.exists(libLd.toPath(), LinkOption.NOFOLLOW_LINKS) || libLd.exists()
            } catch (_: Throwable) {
                false
            }
        }

        /**
         * Promotes [stageDir] into [rootfsDir] while keeping [rootfsDir]'s own directory inode intact
         * (preserving live `/workspace`, `/home`, `/tmp`, `/dev`, `/proc`, `/sys`, `/opt`) and recreating
         * all relative or dangling symlinks via [Files] with [LinkOption.NOFOLLOW_LINKS].
         */
        fun promoteStagedRootfs(stageDir: File, rootfsDir: File) {
            val preserveMountDirs = setOf("workspace", "home", "tmp", "dev", "proc", "sys", "opt")
            fun deleteNoFollow(p: java.nio.file.Path) {
                if (Files.isSymbolicLink(p) || !Files.isDirectory(p, LinkOption.NOFOLLOW_LINKS)) {
                    Files.deleteIfExists(p)
                    return
                }
                Files.newDirectoryStream(p).use { ds ->
                    for (child in ds) deleteNoFollow(child)
                }
                Files.deleteIfExists(p)
            }
            rootfsDir.mkdirs()
            rootfsDir.listFiles()?.forEach { child ->
                if (child.name !in preserveMountDirs) {
                    try { deleteNoFollow(child.toPath()) } catch (_: Exception) {}
                }
            }
            fun mergeTree(srcDir: File, dstDir: File) {
                dstDir.mkdirs()
                val children = srcDir.listFiles() ?: return
                for (srcChild in children) {
                    val dstChild = File(dstDir, srcChild.name)
                    val srcPath = srcChild.toPath()
                    val dstPath = dstChild.toPath()
                    if (Files.isSymbolicLink(srcPath)) {
                        try { deleteNoFollow(dstPath) } catch (_: Exception) {}
                        val target = Files.readSymbolicLink(srcPath)
                        try {
                            Files.createSymbolicLink(dstPath, target)
                        } catch (_: Throwable) {
                            try { Os.symlink(target.toString(), dstChild.absolutePath) } catch (_: Exception) {}
                        }
                    } else if (Files.isDirectory(srcPath, LinkOption.NOFOLLOW_LINKS)) {
                        if (Files.isSymbolicLink(dstPath)) Files.deleteIfExists(dstPath)
                        mergeTree(srcChild, dstChild)
                    } else {
                        if (Files.isSymbolicLink(dstPath) || Files.isDirectory(dstPath, LinkOption.NOFOLLOW_LINKS)) {
                            try { deleteNoFollow(dstPath) } catch (_: Exception) {}
                        }
                        try {
                            Files.move(srcPath, dstPath, StandardCopyOption.REPLACE_EXISTING)
                        } catch (_: Exception) {
                            val exec = try { srcChild.canExecute() } catch (_: Exception) { false }
                            Files.copy(srcPath, dstPath, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.COPY_ATTRIBUTES)
                            if (exec) try { dstChild.setExecutable(true, false) } catch (_: Exception) {}
                        }
                    }
                }
            }
            mergeTree(stageDir, rootfsDir)
            ensureMergedUsrLinkerSymlinks(rootfsDir)
            try { deleteNoFollow(stageDir.toPath()) } catch (_: Exception) {}
        }

        /**
         * Builds the cohesive inside-proot POSIX wrappers (`agy-python3`, `python3`, `pip`, `pacman`)
         * eliminating Bionic/glibc ABI mixing, `PIP_TARGET` collisions, split-brain pip vs python3,
         * and uninitialized pacman sync databases or stale lockfiles.
         */
        fun buildPythonAndPipWrappers(
            nativeAbs: String,
            pyHomeAbs: String,
            pySiteAbs: String,
            pyCaAbs: String
        ): Map<String, String> {
            val agyPython3 = buildString {
                append("#!/bin/sh\n")
                append("unset PIP_TARGET\n")
                append("export PYTHONHOME=\"$pyHomeAbs\"\n")
                append("export PYTHONPATH=\"$pySiteAbs:$pyHomeAbs/lib/python3.14:$pyHomeAbs/lib/python3.14/lib-dynload\"\n")
                append("export PYTHON_SITE=\"$pySiteAbs\"\n")
                append("export PIP_CACHE_DIR=\"$pyHomeAbs/pip-cache\"\n")
                append("export PIP_DISABLE_PIP_VERSION_CHECK=1\n")
                append("if [ -f \"/etc/ssl/certs/ca-certificates.crt\" ]; then\n")
                append("  export SSL_CERT_FILE=\"/etc/ssl/certs/ca-certificates.crt\"\n")
                append("  export REQUESTS_CA_BUNDLE=\"/etc/ssl/certs/ca-certificates.crt\"\n")
                append("  export PIP_CERT=\"/etc/ssl/certs/ca-certificates.crt\"\n")
                append("elif [ -f \"$pyCaAbs\" ]; then\n")
                append("  export SSL_CERT_FILE=\"$pyCaAbs\"\n")
                append("  export REQUESTS_CA_BUNDLE=\"$pyCaAbs\"\n")
                append("  export PIP_CERT=\"$pyCaAbs\"\n")
                append("fi\n")
                append("export LD_LIBRARY_PATH=\"$nativeAbs:/opt/agy-native\"\n")
                append("exec \"$nativeAbs/libpy3.so\" \"\$@\"\n")
            }

            val smartPython3 = buildString {
                append("#!/bin/sh\n")
                append("if [ -x /usr/bin/python3 ] && [ -e /lib/ld-linux-aarch64.so.1 ]; then\n")
                append("  unset PYTHONHOME PYTHONPATH PIP_TARGET LD_LIBRARY_PATH LD_PRELOAD\n")
                append("  PY_STAMP=\$(stat -c '%Y:%s' /usr/bin/python3 /usr/lib/libssl.so* 2>/dev/null | tr '\\n' ';')\n")
                append("  CACHE_FILE=\"/var/cache/agy_arch_py_ok\"\n")
                append("  _pth_ok=0\n")
                append("  for _sp in /usr/lib/python3.*/site-packages; do\n")
                append("    [ -f \"\$_sp/zz_agy_fallback.pth\" ] && _pth_ok=1\n")
                append("  done\n")
                append("  if [ \"\$_pth_ok\" -eq 1 ] && [ -n \"\$PY_STAMP\" ] && [ -f \"\$CACHE_FILE\" ] && [ \"\$(cat \"\$CACHE_FILE\" 2>/dev/null)\" = \"\$PY_STAMP\" ]; then\n")
                append("    exec /usr/bin/python3 \"\$@\"\n")
                append("  fi\n")
                append("  if /usr/bin/python3 -c \"import ssl, pip\" >/dev/null 2>&1; then\n")
                append("    for _sp in /usr/lib/python3.*/site-packages; do\n")
                append("      [ -d \"\$_sp\" ] && printf '%s\\n' \"$pySiteAbs\" > \"\$_sp/zz_agy_fallback.pth\" 2>/dev/null || true\n")
                append("    done\n")
                append("    mkdir -p /var/cache 2>/dev/null || true\n")
                append("    [ -n \"\$PY_STAMP\" ] && printf '%s' \"\$PY_STAMP\" > \"\$CACHE_FILE\" 2>/dev/null || true\n")
                append("    exec /usr/bin/python3 \"\$@\"\n")
                append("  fi\n")
                append("  rm -f \"\$CACHE_FILE\" 2>/dev/null || true\n")
                append("fi\n")
                append("exec /usr/local/bin/agy-python3 \"\$@\"\n")
            }

            val smartPip = buildString {
                append("#!/bin/sh\n")
                append("write_pth() {\n")
                append("  for _sp in /usr/lib/python3.*/site-packages; do\n")
                append("    [ -d \"\$_sp\" ] && printf '%s\\n' \"$pySiteAbs\" > \"\$_sp/zz_agy_fallback.pth\" 2>/dev/null || true\n")
                append("  done\n")
                append("}\n")
                append("shim_agy_scripts() {\n")
                append("  for _bdir in \"$pyHomeAbs/bin\" \"$pySiteAbs/bin\"; do\n")
                append("    [ -d \"\$_bdir\" ] || continue\n")
                append("    mkdir -p /workspace/.agents/bin /usr/local/bin 2>/dev/null || true\n")
                append("    for _f in \"\$_bdir\"/*; do\n")
                append("      [ -f \"\$_f\" ] || continue\n")
                append("      _bn=\$(basename \"\$_f\")\n")
                append("      case \"\$_bn\" in\n")
                append("        pip|pip3|pip3.*|python|python3|python3.*|agy-python3|pkg|pacman|sh|bash|__pycache__) continue ;;\n")
                append("      esac\n")
                append("      printf '#!/bin/sh\\nexec /usr/local/bin/agy-python3 \"%s\" \"\$@\"\\n' \"\$_f\" > \"/workspace/.agents/bin/\$_bn\"\n")
                append("      chmod 755 \"/workspace/.agents/bin/\$_bn\" 2>/dev/null || true\n")
                append("      if [ -e \"/usr/bin/\$_bn\" ] || [ ! -e \"/usr/local/bin/\$_bn\" ] || grep -q \"agy-python3\" \"/usr/local/bin/\$_bn\" 2>/dev/null; then\n")
                append("        printf '#!/bin/sh\\nexec /usr/local/bin/agy-python3 \"%s\" \"\$@\"\\n' \"\$_f\" > \"/usr/local/bin/\$_bn\"\n")
                append("        chmod 755 \"/usr/local/bin/\$_bn\" 2>/dev/null || true\n")
                append("      fi\n")
                append("    done\n")
                append("  done\n")
                append("}\n")
                append("if [ -x /usr/bin/python3 ] && [ -e /lib/ld-linux-aarch64.so.1 ]; then\n")
                append("  unset PYTHONHOME PYTHONPATH PIP_TARGET LD_LIBRARY_PATH LD_PRELOAD\n")
                append("  if /usr/bin/python3 -c \"import ssl\" >/dev/null 2>&1; then\n")
                append("    if ! /usr/bin/python3 -c \"import pip\" >/dev/null 2>&1 && [ -x /usr/local/bin/pkg ]; then\n")
                append("      /usr/local/bin/pkg --bootstrap-arch-python >/dev/null 2>&1 || true\n")
                append("    fi\n")
                append("    if /usr/bin/python3 -c \"import ssl, pip\" >/dev/null 2>&1; then\n")
                append("      write_pth\n")
                append("      export PIP_BREAK_SYSTEM_PACKAGES=1\n")
                append("      exec /usr/bin/python3 -m pip \"\$@\"\n")
                append("    fi\n")
                append("  fi\n")
                append("fi\n")
                append("/usr/local/bin/agy-python3 -m pip \"\$@\"\n")
                append("RC=\$?\n")
                append("if [ \"\$RC\" -eq 0 ]; then\n")
                append("  shim_agy_scripts\n")
                append("  exit 0\n")
                append("fi\n")
                append("IS_INSTALL=0\n")
                append("for _a in \"\$@\"; do\n")
                append("  [ \"\$_a\" = \"install\" ] && IS_INSTALL=1 && break\n")
                append("done\n")
                append("if [ \"\$IS_INSTALL\" -eq 1 ] && [ -e /lib/ld-linux-aarch64.so.1 ] && [ -x /usr/local/bin/pkg ]; then\n")
                append("  echo \"[pip] Retrying with Arch glibc Python for native wheel / build support…\"\n")
                append("  if /usr/local/bin/pkg --bootstrap-arch-python; then\n")
                append("    unset PYTHONHOME PYTHONPATH PIP_TARGET LD_LIBRARY_PATH LD_PRELOAD\n")
                append("    if /usr/bin/python3 -c \"import ssl, pip\" >/dev/null 2>&1; then\n")
                append("      write_pth\n")
                append("      export PIP_BREAK_SYSTEM_PACKAGES=1\n")
                append("      exec /usr/bin/python3 -m pip \"\$@\"\n")
                append("    fi\n")
                append("  fi\n")
                append("fi\n")
                append("exit \$RC\n")
            }

            val pacmanWrapper = buildString {
                append("#!/bin/sh\n")
                append("unset LD_LIBRARY_PATH LD_PRELOAD PYTHONHOME PYTHONPATH PIP_TARGET\n")
                append("if [ -f /var/lib/pacman/db.lck ]; then\n")
                append("  _pac_running=0\n")
                append("  for _c in /proc/[0-9]*/comm; do\n")
                append("    read -r _cn < \"\$_c\" 2>/dev/null || continue\n")
                append("    [ \"\$_cn\" = \"pacman\" ] && _pac_running=1 && break\n")
                append("  done\n")
                append("  [ \"\$_pac_running\" -eq 0 ] && rm -f /var/lib/pacman/db.lck 2>/dev/null || true\n")
                append("fi\n")
                append("NEED_SYNC=0\n")
                append("if [ ! -f /var/lib/pacman/sync/core.db ]; then\n")
                append("  for _a in \"\$@\"; do\n")
                append("    case \"\$_a\" in\n")
                append("      -S*)\n")
                append("        case \"\$_a\" in\n")
                append("          *y*) ;;\n")
                append("          *) NEED_SYNC=1 ;;\n")
                append("        esac\n")
                append("        ;;\n")
                append("    esac\n")
                append("  done\n")
                append("fi\n")
                append("if [ \"\$NEED_SYNC\" -eq 1 ]; then\n")
                append("  /usr/bin/pacman -Sy --noconfirm >/dev/null 2>&1 || true\n")
                append("fi\n")
                append("exec /usr/bin/pacman \"\$@\"\n")
            }

            return mapOf(
                "agy-python3" to agyPython3,
                "python3" to smartPython3,
                "pip" to smartPip,
                "pacman" to pacmanWrapper
            )
        }

        /**
         * Patches `/etc/pacman.conf` and `/etc/pacman.d/mirrorlist` inside [rootfsDir] so pacman 7+
         * works reliably inside Android `proot` without Landlock sandbox crashes, `DownloadUser`
         * permission errors, `CheckSpace` false positives, or broken `gpg-agent` signature loops.
         */
        fun patchPacmanForProot(rootfsDir: File): Boolean {
            var changed = false
            val pacConf = File(rootfsDir, "etc/pacman.conf")
            if (pacConf.exists()) {
                try {
                    val orig = pacConf.readText(Charsets.UTF_8)
                    var txt = orig
                    txt = txt.replace(Regex("(?m)^\\s*CheckSpace\\b.*$"), "#CheckSpace")
                    txt = txt.replace(Regex("(?m)^\\s*DownloadUser\\s*=.*$"), "#DownloadUser = alpm")
                    txt = txt.replace(Regex("(?m)^\\s*Architecture\\s*=.*$"), "Architecture = aarch64")
                    txt = txt.replace(Regex("(?m)^\\s*SigLevel\\s*=.*$"), "SigLevel = Never")
                    txt = txt.replace(Regex("(?m)^\\s*LocalFileSigLevel\\s*=.*$"), "LocalFileSigLevel = Optional")
                    if (!Regex("(?m)^\\s*DisableSandbox\\b").containsMatchIn(txt)) {
                        txt = if (Regex("(?m)^\\[options\\]").containsMatchIn(txt)) {
                            txt.replaceFirst(Regex("(?m)^(\\[options\\].*)$"), "$1\nDisableSandbox")
                        } else {
                            "[options]\nDisableSandbox\n$txt"
                        }
                    }
                    if (!Regex("(?m)^\\s*SigLevel\\s*=").containsMatchIn(txt)) {
                        txt = txt.replaceFirst(Regex("(?m)^(\\[options\\].*)$"), "$1\nSigLevel = Never")
                    }
                    if (txt != orig) {
                        pacConf.writeText(txt, Charsets.UTF_8)
                        changed = true
                    }
                } catch (_: Exception) {}
            }

            val mirrorlist = File(rootfsDir, "etc/pacman.d/mirrorlist")
            if (mirrorlist.parentFile?.exists() == true || File(rootfsDir, "etc/pacman.conf").exists()) {
                try {
                    mirrorlist.parentFile?.mkdirs()
                    val existing = if (mirrorlist.exists()) mirrorlist.readText(Charsets.UTF_8) else ""
                    val activeServers = existing.lines().count { it.trimStart().startsWith("Server =") }
                    if (activeServers < 2) {
                        mirrorlist.writeText(
                            "# Auto-configured multi-mirror Arch Linux ARM (aarch64) list\n" +
                                "Server = http://mirror.archlinuxarm.org/\$arch/\$repo\n" +
                                "Server = http://fl.us.mirror.archlinuxarm.org/\$arch/\$repo\n" +
                                "Server = http://ca.us.mirror.archlinuxarm.org/\$arch/\$repo\n" +
                                "Server = http://de3.mirror.archlinuxarm.org/\$arch/\$repo\n",
                            Charsets.UTF_8
                        )
                        changed = true
                    }
                } catch (_: Exception) {}
            }
            return changed
        }

        /**
         * Scans [agentBinDir] (`.agents/bin/`) and moves any broken symlinks or non-`aarch64`
         * ELF binaries (e.g. stale 32-bit `armhf` or `x86_64` executables) into `.quarantine/`
         * so they never shadow valid Arch/native ARM64 binaries on `PATH`.
         */
        fun quarantineIncompatibleAgentBins(agentBinDir: File): List<String> {
            val quarantined = mutableListOf<String>()
            if (!agentBinDir.exists() || !agentBinDir.isDirectory) return quarantined
            val qDir = File(agentBinDir, ".quarantine")
            val children = agentBinDir.listFiles() ?: return quarantined
            for (f in children) {
                if (f.name.startsWith(".")) continue
                if (isIncompatibleElfBinary(f)) {
                    try {
                        qDir.mkdirs()
                        val dst = File(qDir, f.name)
                        if (dst.exists()) dst.delete()
                        if (!f.renameTo(dst)) {
                            f.delete()
                        }
                        quarantined.add(f.name)
                    } catch (_: Exception) {}
                }
            }
            return quarantined
        }

        internal val UNIFIED_PKG_PY = """
            #!/usr/bin/env python3
            import glob, io, json, lzma, os, re, shutil, ssl, struct, subprocess, sys, tarfile, urllib.request, urllib.error, zipfile

            WS = os.environ.get("AGY_WORKSPACE", "/workspace")
            AGENT_BIN = os.path.join(WS, ".agents", "bin")
            TOOLS_DIR = os.path.join(WS, ".agents", "tools")
            MAN_DIR = os.path.join(WS, ".agents", "man")
            BRIDGE_URL = os.environ.get("AGY_BRIDGE_URL", "http://127.0.0.1:8766").rstrip("/")
            BRIDGE_TOKEN = os.environ.get("AGY_BRIDGE_TOKEN", "")
            PACMAN_BIN = "/usr/bin/pacman"
            LD_AARCH64 = "/usr/lib/ld-linux-aarch64.so.1"
            LD_LIB = "/lib/ld-linux-aarch64.so.1"
            LOCK_FILE = "/var/lib/pacman/db.lck"

            def log(msg):
                print(f"[pkg] {msg}", flush=True)

            def ensure_merged_usr_linker():
                if not os.path.exists(LD_AARCH64):
                    return False
                if not os.path.lexists("/lib"):
                    try:
                        os.symlink("usr/lib", "/lib")
                    except Exception:
                        pass
                elif os.path.isdir("/lib") and not os.path.exists(LD_LIB):
                    try:
                        if os.path.lexists(LD_LIB):
                            os.unlink(LD_LIB)
                        os.symlink("../usr/lib/ld-linux-aarch64.so.1", LD_LIB)
                    except Exception:
                        pass
                return os.path.exists(LD_LIB)

            def is_real_arch_ready():
                if not (os.path.isfile(PACMAN_BIN) and os.path.exists(LD_AARCH64) and os.path.isfile("/usr/bin/bash")):
                    return False
                return ensure_merged_usr_linker()

            def trigger_bridge_bootstrap(force=False):
                if not BRIDGE_URL:
                    return False, "AGY_BRIDGE_URL not set"
                try:
                    req = urllib.request.Request(
                        f"{BRIDGE_URL}/proot/bootstrap",
                        data=json.dumps({"force": bool(force)}).encode("utf-8"),
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": f"Bearer {BRIDGE_TOKEN}",
                        },
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=240) as resp:
                        body = json.loads(resp.read().decode("utf-8", "replace"))
                        return bool(body.get("ok")), json.dumps(body)
                except Exception as e:
                    return False, str(e)

            def patch_pacman_conf():
                conf = "/etc/pacman.conf"
                if os.path.isfile(conf):
                    try:
                        txt = open(conf, "r", encoding="utf-8", errors="replace").read()
                        orig = txt
                        txt = re.sub(r"(?m)^\s*CheckSpace\b.*$", "#CheckSpace", txt)
                        txt = re.sub(r"(?m)^\s*DownloadUser\s*=.*$", "#DownloadUser = alpm", txt)
                        txt = re.sub(r"(?m)^\s*Architecture\s*=.*$", "Architecture = aarch64", txt)
                        txt = re.sub(r"(?m)^\s*SigLevel\s*=.*$", "SigLevel = Never", txt)
                        txt = re.sub(r"(?m)^\s*LocalFileSigLevel\s*=.*$", "LocalFileSigLevel = Optional", txt)
                        if not re.search(r"(?m)^\s*DisableSandbox\b", txt):
                            txt = re.sub(r"(?m)^(\[options\].*)$", r"\1\nDisableSandbox", txt, count=1)
                        if txt != orig:
                            open(conf, "w", encoding="utf-8").write(txt)
                    except Exception:
                        pass
                ml = "/etc/pacman.d/mirrorlist"
                if os.path.isdir("/etc/pacman.d"):
                    try:
                        cur = open(ml, "r", encoding="utf-8", errors="replace").read() if os.path.isfile(ml) else ""
                        if sum(1 for ln in cur.splitlines() if ln.lstrip().startswith("Server =")) < 2:
                            open(ml, "w", encoding="utf-8").write(
                                "Server = http://mirror.archlinuxarm.org/${'$'}arch/${'$'}repo\n"
                                "Server = http://fl.us.mirror.archlinuxarm.org/${'$'}arch/${'$'}repo\n"
                                "Server = http://ca.us.mirror.archlinuxarm.org/${'$'}arch/${'$'}repo\n"
                                "Server = http://de3.mirror.archlinuxarm.org/${'$'}arch/${'$'}repo\n"
                            )
                    except Exception:
                        pass
                resolv = "/etc/resolv.conf"
                if not os.path.isfile(resolv) or os.path.getsize(resolv) == 0:
                    try:
                        open(resolv, "w", encoding="utf-8").write("nameserver 8.8.8.8\nnameserver 1.1.1.1\n")
                    except Exception:
                        pass
                if os.path.exists(LOCK_FILE):
                    try:
                        os.remove(LOCK_FILE)
                    except Exception:
                        pass

            def inspect_elf(path):
                if os.path.islink(path) and not os.path.exists(path):
                    return False, f"broken symlink -> {os.readlink(path)}"
                if not os.path.isfile(path):
                    return False, "not a file"
                with open(path, "rb") as f:
                    b = f.read(64)
                if b.startswith(b"#!"):
                    return True, "script"
                if len(b) >= 20 and b.startswith(b"\x7fELF"):
                    cls = b[4]
                    end = "<" if b[5] == 1 else ">"
                    mach = struct.unpack(end + "H", b[18:20])[0]
                    names = {3: "x86 (32-bit)", 40: "ARM (32-bit armhf/armv7)", 62: "x86_64", 183: "ARM aarch64 (64-bit)"}
                    label = names.get(mach, f"machine={mach}")
                    if cls != 2 or mach != 183:
                        return False, f"incompatible ELF {('64-bit' if cls == 2 else '32-bit')} {label} (requires 64-bit aarch64)"
                    return True, f"ELF 64-bit {label}"
                return True, "file"

            def quarantine_bad_agent_bins():
                if not os.path.isdir(AGENT_BIN):
                    return []
                qdir = os.path.join(AGENT_BIN, ".quarantine")
                moved = []
                for name in sorted(os.listdir(AGENT_BIN)):
                    if name.startswith("."):
                        continue
                    p = os.path.join(AGENT_BIN, name)
                    if os.path.isdir(p) and not os.path.islink(p):
                        continue
                    ok, reason = inspect_elf(p)
                    if not ok:
                        os.makedirs(qdir, exist_ok=True)
                        dst = os.path.join(qdir, name)
                        try:
                            if os.path.lexists(dst):
                                os.unlink(dst)
                            os.replace(p, dst)
                            moved.append((name, reason))
                        except Exception:
                            try:
                                os.unlink(p)
                                moved.append((name, reason))
                            except Exception:
                                pass
                return moved

            def ensure_arch_ready(force=False):
                if not force and is_real_arch_ready():
                    patch_pacman_conf()
                    return True
                log("Bootstrapping / repairing Arch Linux ARM (aarch64) container on demand…")
                ok, info = trigger_bridge_bootstrap(force=force)
                if ok and is_real_arch_ready():
                    patch_pacman_conf()
                    log("Arch Linux ARM (aarch64) container is ready.")
                    return True
                log(f"Bootstrap warning: {info}")
                return is_real_arch_ready()

            def clean_arch_env():
                env = os.environ.copy()
                for k in ("PYTHONHOME", "PYTHONPATH", "PIP_TARGET", "LD_LIBRARY_PATH", "LD_PRELOAD"):
                    env.pop(k, None)
                return env

            def check_arch_python_ssl():
                if not os.path.isfile("/usr/bin/python3"):
                    return True, "not installed"
                p = subprocess.run(
                    ["/usr/bin/python3", "-c", "import ssl, urllib.request; print(ssl.OPENSSL_VERSION)"],
                    env=clean_arch_env(),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=15,
                )
                return p.returncode == 0, (p.stdout or "").strip()

            def write_agy_pth():
                py_site = os.environ.get("PYTHON_SITE", "").strip()
                if not py_site or not os.path.isdir(py_site):
                    return
                for sp in glob.glob("/usr/lib/python3.*/site-packages"):
                    if os.path.isdir(sp):
                        try:
                            with open(os.path.join(sp, "zz_agy_fallback.pth"), "w", encoding="utf-8") as pf:
                                pf.write(py_site + "\n")
                        except Exception:
                            pass

            def run_pacman(pac_args):
                patch_pacman_conf()
                env = clean_arch_env()
                cmd = [PACMAN_BIN] + pac_args
                p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                out = p.stdout or ""
                low = out.lower()
                if p.returncode != 0 and any(k in low for k in ("sandbox", "signature", "corrupted", "unable to lock", "failed retrieving file", "invalid or corrupted database", "exists in filesystem")):
                    log("Pacman hit a container/mirror/conflict issue; self-healing and retrying with fresh sync…")
                    patch_pacman_conf()
                    sync_dir = "/var/lib/pacman/sync"
                    if os.path.isdir(sync_dir):
                        for fn in os.listdir(sync_dir):
                            try:
                                os.remove(os.path.join(sync_dir, fn))
                            except Exception:
                                pass
                    retry_args = []
                    for a in pac_args:
                        if a == "-Sy":
                            retry_args.append("-Syyu")
                        elif a == "-Syu":
                            retry_args.append("-Syyu")
                        else:
                            retry_args.append(a)
                    if "exists in filesystem" in low and "--overwrite" not in retry_args:
                        retry_args = [retry_args[0], "--overwrite", "*"] + retry_args[1:]
                    p = subprocess.run([PACMAN_BIN] + retry_args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                    out = p.stdout or ""
                return p.returncode, out

            def heal_arch_python_ssl():
                if not is_real_arch_ready():
                    return False, "Arch rootfs not installed"
                log("Detected Arch Python/OpenSSL library mismatch; running full -Syu ABI sync (openssl + python + ca-certificates)…")
                rc, out = run_pacman(["-Syu", "--noconfirm", "--overwrite", "*", "openssl", "ca-certificates", "python"])
                if os.path.isfile("/usr/bin/update-ca-trust"):
                    try:
                        subprocess.run(["/usr/bin/update-ca-trust"], env=clean_arch_env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
                    except Exception:
                        pass
                write_agy_pth()
                try:
                    if os.path.exists("/var/cache/agy_arch_py_ok"):
                        os.remove("/var/cache/agy_arch_py_ok")
                except Exception:
                    pass
                ok, info = check_arch_python_ssl()
                if ok:
                    log(f"Arch Python SSL healed: {info}")
                else:
                    log(f"Arch Python SSL still degraded after sync: {info}")
                return ok, out

            def bootstrap_arch_python():
                if not ensure_arch_ready():
                    return 1, "Arch rootfs not available"
                log("Provisioning Arch Linux ARM Python + pip (openssl, ca-certificates, python, python-pip)…")
                rc, out = run_pacman(["-Syu", "--noconfirm", "--needed", "openssl", "ca-certificates", "python", "python-pip"])
                if os.path.isfile("/usr/bin/update-ca-trust"):
                    try:
                        subprocess.run(["/usr/bin/update-ca-trust"], env=clean_arch_env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
                    except Exception:
                        pass
                write_agy_pth()
                try:
                    if os.path.exists("/var/cache/agy_arch_py_ok"):
                        os.remove("/var/cache/agy_arch_py_ok")
                except Exception:
                    pass
                if os.path.isfile("/usr/bin/python3"):
                    p = subprocess.run(
                        ["/usr/bin/python3", "-c", "import ssl, pip; print(ssl.OPENSSL_VERSION)"],
                        env=clean_arch_env(),
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        timeout=15,
                    )
                    if p.returncode == 0:
                        log("Arch glibc Python + pip ready: " + (p.stdout or "").strip())
                        return 0, out
                return (rc if rc != 0 else 1), out

            def expose_agy_pip_scripts(prefer_local_bin=False):
                py_site = os.environ.get("PYTHON_SITE", "").strip()
                if not py_site:
                    return []
                py_home = os.path.dirname(py_site)
                bin_dirs = [os.path.join(py_home, "bin"), os.path.join(py_site, "bin")]
                os.makedirs(AGENT_BIN, exist_ok=True)
                exposed = []
                skip = {"pip", "pip3", "python", "python3", "agy-python3", "pkg", "pacman", "sh", "bash", "__pycache__"}
                for s_bin in bin_dirs:
                    if not os.path.isdir(s_bin):
                        continue
                    for fn in sorted(os.listdir(s_bin)):
                        if fn in skip or fn.startswith(("pip3.", "python3.")):
                            continue
                        fp = os.path.join(s_bin, fn)
                        if not os.path.isfile(fp):
                            continue
                        wrapper = f"#!/bin/sh\nexec /usr/local/bin/agy-python3 \"{fp}\" \"${'$'}@\"\n"
                        targets = [os.path.join(AGENT_BIN, fn)]
                        local_dst = os.path.join("/usr/local/bin", fn)
                        if prefer_local_bin or os.path.exists(os.path.join("/usr/bin", fn)) or not os.path.exists(local_dst):
                            targets.append(local_dst)
                        for dst in targets:
                            try:
                                with open(dst, "w", encoding="utf-8") as wf:
                                    wf.write(wrapper)
                                os.chmod(dst, 0o755)
                            except Exception:
                                pass
                        if fn not in exposed:
                            exposed.append(fn)
                return exposed

            def pip_fallback(pkgs, prefer_local_bin=True):
                if os.path.isfile("/usr/local/bin/pip"):
                    cmd = ["/usr/local/bin/pip", "install", "--prefer-binary", "--no-input", "--upgrade"] + pkgs
                else:
                    py = "/usr/local/bin/agy-python3" if os.path.isfile("/usr/local/bin/agy-python3") else "/usr/local/bin/python3"
                    cmd = [py, "-m", "pip", "install", "--prefer-binary", "--no-input", "--upgrade"] + pkgs
                p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                if p.returncode == 0:
                    exposed = expose_agy_pip_scripts(prefer_local_bin=prefer_local_bin)
                    if exposed:
                        log("Exposed pip CLI shims: " + ", ".join(exposed))
                return p.returncode, p.stdout or ""

            def smoke_test_installed_clis(pkgs):
                bad = []
                for pkg in pkgs:
                    bin_path = shutil.which(pkg)
                    if not bin_path:
                        continue
                    try:
                        p = subprocess.run(
                            [bin_path, "--version"],
                            env=clean_arch_env(),
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True,
                            timeout=12,
                        )
                        out = (p.stdout or "").lower()
                        if p.returncode != 0 and any(k in out for k in ("libssl", "libcrypto", "openssl", "_ssl", "importerror", "modulenotfounderror", "symbol", "version `")):
                            bad.append((pkg, (p.stdout or "").strip()[:240]))
                    except Exception:
                        pass
                return bad

            def cmd_install(pkgs):
                if not pkgs:
                    print("Usage: pkg install <package...>", file=sys.stderr)
                    return 1
                moved = quarantine_bad_agent_bins()
                for nm, rsn in moved:
                    log(f"Quarantined incompatible .agents/bin/{nm}: {rsn}")
                if not ensure_arch_ready():
                    log("Arch rootfs unavailable; trying bundled Python 3.14 pip…")
                    rc, out = pip_fallback(pkgs, prefer_local_bin=True)
                    print(out.strip())
                    return rc
                # Pre-check: if Arch Python/OpenSSL is already mismatched from an earlier partial upgrade, heal it first.
                py_ok, py_info = check_arch_python_ssl()
                if not py_ok:
                    log(f"Pre-install check caught Arch Python SSL mismatch: {py_info}")
                    heal_arch_python_ssl()
                # Always use full -Syu (NEVER partial -Sy) so core libs like openssl/glibc/python stay ABI-compatible.
                rc, out = run_pacman(["-Syu", "--noconfirm", "--needed"] + pkgs)
                if rc == 0:
                    write_agy_pth()
                    # Post-install ABI verification: verify Arch python _ssl + installed CLI binaries
                    post_ok, post_info = check_arch_python_ssl()
                    if not post_ok:
                        log(f"Post-install check caught Arch Python SSL mismatch: {post_info}")
                        heal_arch_python_ssl()
                    bad_clis = smoke_test_installed_clis(pkgs)
                    if bad_clis:
                        log("Post-install CLI check failed; healing Arch SSL/OpenSSL ABI…")
                        heal_arch_python_ssl()
                        bad_clis = smoke_test_installed_clis(pkgs)
                        if bad_clis:
                            failed_names = [b[0] for b in bad_clis]
                            log(f"Arch package still hit SSL/Python error for {', '.join(failed_names)}; installing via isolated bundled Python 3.14 pip…")
                            prc, pout = pip_fallback(failed_names, prefer_local_bin=True)
                            if prc == 0:
                                print(pout.strip())
                                return 0
                    print(out.strip())
                    found_bins = []
                    for pkg in pkgs:
                        if shutil.which(pkg):
                            found_bins.append(f"{pkg} -> {shutil.which(pkg)}")
                    if found_bins:
                        log("Ready on PATH: " + ", ".join(found_bins))
                    return 0
                if "target not found" in out.lower():
                    missing = re.findall(r"target not found:\s*([^\s]+)", out, flags=re.I) or pkgs
                    log(f"Not in Arch repos ({', '.join(missing)}); installing via unified Python pip…")
                    prc, pout = pip_fallback(missing, prefer_local_bin=True)
                    print(pout.strip())
                    return prc
                # If Arch pacman failed (e.g. mirror outage or broken lib), try pip fallback before giving up
                log("Pacman install failed; attempting unified Python pip fallback…")
                prc, pout = pip_fallback(pkgs, prefer_local_bin=True)
                if prc == 0:
                    print(pout.strip())
                    return 0
                print(out.strip(), file=sys.stderr)
                return rc

            def cmd_install_url(name, url):
                safe = re.sub(r"[^a-zA-Z0-9._-]", "_", name).strip("._-") or "tool"
                tdir = os.path.join(TOOLS_DIR, safe)
                os.makedirs(tdir, exist_ok=True)
                os.makedirs(AGENT_BIN, exist_ok=True)
                os.makedirs(MAN_DIR, exist_ok=True)
                ctx = ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE")) if os.environ.get("SSL_CERT_FILE") and os.path.isfile(os.environ.get("SSL_CERT_FILE")) else ssl.create_default_context()
                req = urllib.request.Request(url, headers={"User-Agent": "Atmosphere-pkg/2.0"})
                with urllib.request.urlopen(req, timeout=120, context=ctx) as resp:
                    raw = resp.read()
                fname = url.split("?", 1)[0].rstrip("/").split("/")[-1] or safe
                low = fname.lower()
                dest_bin = None
                if low.endswith((".tar.gz", ".tgz", ".tar.xz", ".txz", ".tar.bz2", ".tar.zst", ".zip")):
                    stage = os.path.join(tdir, "extracted")
                    if os.path.isdir(stage):
                        shutil.rmtree(stage, ignore_errors=True)
                    os.makedirs(stage, exist_ok=True)
                    if low.endswith(".zip"):
                        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                            zf.extractall(stage)
                    elif low.endswith(".tar.zst"):
                        zbin = shutil.which("zstd") or "/usr/bin/zstd"
                        p = subprocess.run([zbin, "-dc"], input=raw, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                        if p.returncode != 0:
                            print(f"zstd decompression failed: {p.stderr.decode('utf-8', 'replace')}", file=sys.stderr)
                            return 1
                        with tarfile.open(fileobj=io.BytesIO(p.stdout), mode="r:") as tf:
                            tf.extractall(stage)
                    elif low.endswith((".tar.xz", ".txz")):
                        with tarfile.open(fileobj=io.BytesIO(lzma.decompress(raw)), mode="r:") as tf:
                            tf.extractall(stage)
                    else:
                        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tf:
                            tf.extractall(stage)
                    candidates = []
                    for r, _, files in os.walk(stage):
                        for fn in files:
                            fp = os.path.join(r, fn)
                            if os.path.islink(fp):
                                continue
                            with open(fp, "rb") as fh:
                                head = fh.read(4)
                            if head == b"\x7fELF" or head.startswith(b"#!"):
                                score = 0 if fn == name or fn == safe else (1 if safe in fn.lower() else 2)
                                candidates.append((score, -os.path.getsize(fp), fp))
                    if not candidates:
                        print(f"No executable binary or script found inside archive {fname}.", file=sys.stderr)
                        return 1
                    candidates.sort()
                    dest_bin = candidates[0][2]
                else:
                    dest_bin = os.path.join(tdir, fname)
                    with open(dest_bin, "wb") as fh:
                        fh.write(raw)
                os.chmod(dest_bin, 0o755)
                ok, desc = inspect_elf(dest_bin)
                if not ok:
                    try:
                        os.remove(dest_bin)
                    except Exception:
                        pass
                    print(f"Rejected binary for '{safe}' from {url}: {desc}", file=sys.stderr)
                    return 1
                shim = os.path.join(AGENT_BIN, safe)
                with open(shim, "w", encoding="utf-8") as sf:
                    sf.write(f"#!/bin/sh\nexec \"{dest_bin}\" \"${'$'}@\"\n")
                os.chmod(shim, 0o755)
                with open(os.path.join(tdir, "tool.json"), "w", encoding="utf-8") as mf:
                    json.dump({"name": safe, "kind": "url", "entrypoint": dest_bin, "description": f"{safe} ({desc})", "installedVia": url}, mf, indent=2)
                log(f"Installed '{safe}' ({desc}) -> {shim}")
                return 0

            def cmd_doctor(repair=False):
                if repair or not is_real_arch_ready():
                    ensure_arch_ready(force=False)
                patch_pacman_conf()
                moved = quarantine_bad_agent_bins()
                py_ok, py_info = check_arch_python_ssl()
                if not py_ok and is_real_arch_ready():
                    heal_arch_python_ssl()
                    py_ok, py_info = check_arch_python_ssl()
                print(f"Arch Linux ARM rootfs: {'READY (bash + glibc + pacman)' if is_real_arch_ready() else 'NOT INSTALLED'}")
                print(f"Dynamic linker (/usr/lib & /lib aarch64): {'OK' if (os.path.exists(LD_AARCH64) and os.path.exists(LD_LIB)) else 'MISSING'}")
                print(f"Arch Python SSL: {'OK (' + py_info + ')' if py_ok else 'MISMATCH (' + py_info + ')'}")
                print(f"pacman.conf DisableSandbox: {'OK' if os.path.isfile('/etc/pacman.conf') and 'DisableSandbox' in open('/etc/pacman.conf').read() else 'MISSING'}")
                print(f"Stale pacman lock: {'REMOVED/NONE' if not os.path.exists(LOCK_FILE) else 'PRESENT'}")
                print(f"Quarantined incompatible .agents/bin entries: {len(moved)}")
                for nm, rsn in moved:
                    print(f"  - {nm}: {rsn}")
                for tool in ("bash", "pacman", "python3", "agy-python3", "pip", "curl", "ffmpeg", "ffprobe", "file"):
                    p = shutil.which(tool)
                    print(f"  tool {tool}: {p or 'missing'}")
                return 0 if (is_real_arch_ready() and py_ok) else 1

            def main(argv):
                if not argv or argv[0] in ("-h", "--help", "help"):
                    print("Unified self-healing package manager (Arch Linux ARM aarch64 + PyPI + URL):")
                    print("  pkg install <pkg...>       Install Arch aarch64 packages (auto-bootstraps & falls back to pip)")
                    print("  pkg search <query>         Search Arch Linux ARM aarch64 packages")
                    print("  pkg remove <pkg...>        Remove installed packages")
                    print("  pkg info <pkg>             Show package metadata")
                    print("  pkg list                   List installed packages")
                    print("  pkg update | upgrade       Sync repos / upgrade system")
                    print("  pkg install-url <n> <url>  Install archive/binary from URL with aarch64 ELF validation")
                    print("  pkg --bootstrap-arch-python Install Arch glibc python + python-pip for native wheels")
                    print("  pkg doctor | repair        Self-diagnose and repair proot, pacman, and .agents/bin")
                    return 0
                cmd = argv[0]
                rest = argv[1:]
                if cmd in ("--bootstrap-arch-python", "bootstrap-arch-python"):
                    rc, out = bootstrap_arch_python()
                    if out.strip():
                        print(out.strip())
                    return rc
                # Support pacman-style flags directly (`pkg -Sy --noconfirm ffmpeg`)
                if cmd.startswith("-"):
                    flags = [a for a in argv if a.startswith("-")]
                    pkgs = [a for a in argv if not a.startswith("-")]
                    joined = "".join(f.lstrip("-") for f in flags if not f.startswith("--"))
                    if "S" in joined and "s" in joined:
                        return main(["search"] + pkgs)
                    if "S" in joined and "i" in joined:
                        return main(["info"] + pkgs)
                    if "R" in joined:
                        return main(["remove"] + pkgs)
                    if "Q" in joined:
                        return main(["list"] + pkgs)
                    if "S" in joined and pkgs:
                        return cmd_install(pkgs)
                    if "S" in joined and "y" in joined:
                        return main(["update"])
                if cmd in ("install", "add", "i"):
                    return cmd_install([a for a in rest if not a.startswith("-")])
                if cmd in ("search", "s"):
                    if not ensure_arch_ready():
                        return 1
                    rc, out = run_pacman(["-Ss"] + rest)
                    print(out.strip())
                    return rc
                if cmd in ("info", "show"):
                    if not ensure_arch_ready():
                        return 1
                    rc, out = run_pacman(["-Si"] + rest)
                    print(out.strip())
                    return rc
                if cmd in ("remove", "uninstall", "rm"):
                    if not ensure_arch_ready():
                        return 1
                    rc, out = run_pacman(["-Rns", "--noconfirm"] + rest)
                    print(out.strip())
                    return rc
                if cmd in ("list", "ls"):
                    if not ensure_arch_ready():
                        return 1
                    rc, out = run_pacman(["-Q"])
                    print(out.strip())
                    return rc
                if cmd in ("update", "sync"):
                    if not ensure_arch_ready():
                        return 1
                    rc, out = run_pacman(["-Syy"])
                    print(out.strip())
                    return rc
                if cmd == "upgrade":
                    if not ensure_arch_ready():
                        return 1
                    rc, out = run_pacman(["-Syu", "--noconfirm"])
                    print(out.strip())
                    return rc
                if cmd == "install-url":
                    if len(rest) < 2:
                        print("Usage: pkg install-url <name> <url>", file=sys.stderr)
                        return 1
                    return cmd_install_url(rest[0], rest[1])
                if cmd in ("doctor", "check"):
                    return cmd_doctor(repair=False)
                if cmd in ("repair", "heal", "fix"):
                    return cmd_doctor(repair=True)
                # Default: treat unknown bare arg as package name to install
                return cmd_install(argv)

            if __name__ == "__main__":
                sys.exit(main(sys.argv[1:]))
        """.trimIndent() + "\n"
    }
}
