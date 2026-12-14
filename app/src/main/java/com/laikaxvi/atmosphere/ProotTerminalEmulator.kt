package com.laikaxvi.atmosphere

import android.system.Os
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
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

    /** True when a real Arch Linux ARM (aarch64) glibc rootfs with bash and pacman is installed. */
    fun isRealRootfsInstalled(): Boolean =
        File(rootfsDir, "usr/lib/ld-linux-aarch64.so.1").exists() &&
            isElfBinary(File(rootfsDir, "usr/bin/pacman")) &&
            File(rootfsDir, "usr/bin/bash").exists()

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

    /** Downloads and extracts the official Arch Linux ARM aarch64 rootfs into [rootfsDir] for full proot use. */
    fun ensureArchRootfs(): Boolean {
        if (!isProotAvailable()) return false
        if (isRealRootfsInstalled()) {
            bootstrapRootfs()
            return true
        }
        val nativeDir = File(agy.appContext.applicationInfo.nativeLibraryDir)
        val busybox = File(nativeDir, "libbusybox.so")
        if (!busybox.exists()) return false

        val tarFile = File(agy.tmpDir, "ArchLinuxARM-aarch64-latest.tar.gz")
        val stageDir = File(rootfsDir.parentFile, "root_stage")
        try {
            NodeLog.add("[proot] Bootstrapping official Arch Linux ARM (aarch64) rootfs…")
            agy.tmpDir.mkdirs()
            var nextUrl = "http://os.archlinuxarm.org/os/ArchLinuxARM-aarch64-latest.tar.gz"
            var conn: HttpURLConnection? = null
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
            if (finalConn == null || finalConn.responseCode !in 200..299) {
                NodeLog.add("[proot] Arch rootfs download failed: HTTP ${finalConn?.responseCode ?: -1}")
                try { finalConn?.disconnect() } catch (_: Exception) {}
                return false
            }
            finalConn.inputStream.use { inp ->
                tarFile.outputStream().use { out -> inp.copyTo(out, 64 * 1024) }
            }
            finalConn.disconnect()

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

            if (rootfsDir.exists()) rootfsDir.deleteRecursively()
            if (!stageDir.renameTo(rootfsDir)) {
                stageDir.copyRecursively(rootfsDir, overwrite = true)
                stageDir.deleteRecursively()
            }
            for (shimName in listOf("pkg", "pacman", "pacman-key")) {
                val f = File(extTools.agentBinDir, shimName)
                if (f.exists()) f.delete()
            }

            bootstrapRootfs()
            execCommand(
                listOf("/usr/bin/bash", "-c", "pacman-key --init && pacman-key --populate archlinuxarm"),
                timeoutSec = 180,
                isCancelled = { false },
                usePty = false
            )
            NodeLog.add("[proot] Arch Linux ARM rootfs ready (real bash, glibc, pacman).")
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

        // Expose bundled Python 3.14 in /usr/local/bin when real Arch /usr/bin/python3 is not installed
        val archPy = File(rootfsDir, "usr/bin/python3")
        val archPyLink = try { Os.readlink(archPy.absolutePath) } catch (_: Exception) { "" }
        if (archPyLink.contains("libpy3.so")) {
            try { archPy.delete() } catch (_: Exception) {}
            try { File(rootfsDir, "usr/bin/python").delete() } catch (_: Exception) {}
        }
        val hasRealArchPy = realRoot && isElfBinary(archPy) && !archPyLink.contains("libpy3.so")
        val localPy3 = File(localBin, "python3")
        val localPy = File(localBin, "python")
        val localPip3 = File(localBin, "pip3")
        val localPip = File(localBin, "pip")
        if (hasRealArchPy) {
            listOf(localPy3, localPy, localPip3, localPip).forEach { try { it.delete() } catch (_: Exception) {} }
        } else if (File(nativeDirQuick, "libpy3.so").exists()) {
            val pyHomeAbs = agy.pythonRuntime.pythonHome.absolutePath
            val pyLibAbs = File(agy.pythonRuntime.pythonHome, "lib/python3.14").absolutePath
            val pyDynAbs = agy.pythonRuntime.dynloadDir.absolutePath
            val pySiteAbs = agy.pythonRuntime.sitePackages.absolutePath
            val pyWrapper = buildString {
                append("#!/bin/sh\n")
                append("export PYTHONHOME=\"$pyHomeAbs\"\n")
                append("export PYTHONPATH=\"$pyLibAbs:$pyDynAbs:$pySiteAbs\"\n")
                append("export PIP_TARGET=\"$pySiteAbs\"\n")
                append("export PIP_DISABLE_PIP_VERSION_CHECK=1\n")
                append("if [ -f \"/etc/ssl/certs/ca-certificates.crt\" ]; then\n")
                append("  export SSL_CERT_FILE=\"/etc/ssl/certs/ca-certificates.crt\"\n")
                append("  export REQUESTS_CA_BUNDLE=\"/etc/ssl/certs/ca-certificates.crt\"\n")
                append("elif [ -f \"$pyCaAbs\" ]; then\n")
                append("  export SSL_CERT_FILE=\"$pyCaAbs\"\n")
                append("  export REQUESTS_CA_BUNDLE=\"$pyCaAbs\"\n")
                append("fi\n")
                append("export LD_LIBRARY_PATH=\"$nativeAbs:/opt/agy-native\"\n")
                append("exec \"$nativeAbs/libpy3.so\" \"\$@\"\n")
            }
            try {
                writeExecWrapper(localPy3, pyWrapper)
                localPy.delete()
                Os.symlink("/usr/local/bin/python3", localPy.absolutePath)
                writeExecWrapper(localPip, "#!/bin/sh\nexec /usr/local/bin/python3 -m pip \"\$@\"\n")
                localPip3.delete()
                Os.symlink("/usr/local/bin/pip", localPip3.absolutePath)
            } catch (_: Exception) {}
        }
        if (realRoot) {
            val pacConf = File(rootfsDir, "etc/pacman.conf")
            if (pacConf.exists()) {
                try {
                    val txt = pacConf.readText(Charsets.UTF_8)
                    if (Regex("^CheckSpace", RegexOption.MULTILINE).containsMatchIn(txt)) {
                        pacConf.writeText(txt.replace(Regex("^CheckSpace", RegexOption.MULTILINE), "#CheckSpace"), Charsets.UTF_8)
                    }
                } catch (_: Exception) {}
            }
            return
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
        writeExecWrapper(File(usrBin, "pip"), "#!/bin/sh\nexec /usr/local/bin/python3 -m pip \"\$@\"\n")
        safeSymlink("/usr/bin/pip", File(usrBin, "pip3"), overwrite = true)

        // Install ag-browser helper so agy CLI / shell agents can invoke browser & DOM tools
        writeExecWrapper(
            File(usrBin, "ag-browser"),
            "#!/bin/sh\n" +
                "TOOL=\"\${1:-read_page}\"\n" +
                "ARGS=\"\${2:-{}}\"\n" +
                "exec /usr/local/bin/python3 -c 'import json,os,sys,urllib.request;u=os.environ.get(\"AGY_BRIDGE_URL\",\"http://127.0.0.1:8766\")+\"/browser/tool\";t=os.environ.get(\"AGY_BRIDGE_TOKEN\",\"\");req=urllib.request.Request(u,data=json.dumps({\"name\":sys.argv[1],\"args\":json.loads(sys.argv[2])}).encode(),headers={\"Content-Type\":\"application/json\",\"Authorization\":\"Bearer \"+t});print(urllib.request.urlopen(req,timeout=20).read().decode())' \"\$TOOL\" \"\$ARGS\"\n"
        )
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

        val hasArchPy = realRoot && isElfBinary(File(rootfsDir, "usr/bin/python3"))
        if (!hasArchPy) {
            agy.pythonRuntime.applyEnv(env)
            // Keep LD_LIBRARY_PATH isolated inside /usr/local/bin/python3 wrapper so global shell
            // never leaks Bionic libs into Arch glibc binaries or /system/lib64 into Bionic binaries.
            env.remove("LD_LIBRARY_PATH")
        }
        if (realRoot) {
            env["PATH"] = "/usr/local/sbin:/usr/local/bin:/usr/bin:/usr/sbin:/sbin:/bin:/workspace/.agents/bin:/opt/agy-native"
            env["MANPATH"] = "/usr/share/man:/workspace/.agents/man"
            env["PYTHON_BIN"] = if (hasArchPy) "/usr/bin/python3" else "/usr/local/bin/python3"
            if (caPath.isNotBlank()) {
                env["SSL_CERT_FILE"] = caPath
                env["REQUESTS_CA_BUNDLE"] = caPath
                env["CURL_CA_BUNDLE"] = caPath
            }
            extTools.applyEnvFile(env, insideProot = true)
            env.remove("LD_LIBRARY_PATH")
            return env
        }

        env["PATH"] = listOf(
            "/usr/local/bin",
            "/usr/bin",
            "/bin",
            "/workspace/.agents/bin",
            "${agy.pythonRuntime.sitePackages.absolutePath}/bin",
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
        }
        extTools.applyEnvFile(env, insideProot = true)
        env.remove("LD_LIBRARY_PATH")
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
    }
}
