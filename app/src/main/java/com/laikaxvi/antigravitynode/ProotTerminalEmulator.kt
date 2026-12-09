package com.laikaxvi.antigravitynode

import android.system.Os
import java.io.File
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

    fun isProotAvailable(): Boolean = prootBin.exists() && prootLoader.exists()

    /**
     * Populates the `proot` rootfs (`/bin/sh`, `/bin/bash`, `/usr/bin/`, `/etc/ssl/certs`,
     * `/usr/share/man`, `/var/lib/pacman`, `/tmp`, `/home`, `/workspace`) so the container
     * holds every shell binary, tool, and bridge config internally.
     */
    fun bootstrapRootfs() {
        val dirs = listOf(
            "bin", "usr/bin", "usr/local/bin", "usr/lib", "usr/share/man",
            "etc/ssl/certs", "etc/pacman.d/gnupg", "var/lib/pacman/sync",
            "var/lib/pacman/local", "var/cache/pacman/pkg", "tmp", "home",
            "workspace", "opt/agy-native"
        )
        for (rel in dirs) {
            File(rootfsDir, rel).mkdirs()
        }

        // Link /etc/ssl/certs/ca-certificates.crt inside rootfs
        val caDest = File(rootfsDir, "etc/ssl/certs/ca-certificates.crt")
        if (!caDest.exists() && agy.pythonRuntime.caCertFile.exists()) {
            try {
                agy.pythonRuntime.caCertFile.copyTo(caDest, overwrite = true)
            } catch (_: Exception) {}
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
            safeSymlink("/opt/agy-native/libbusybox.so", File(usrBin, "busybox"))
            safeSymlink("/opt/agy-native/libbusybox.so", File(binDir, "sh"), overwrite = false)
            safeSymlink("/opt/agy-native/libbusybox.so", File(binDir, "bash"), overwrite = false)
            val applets = listOf(
                "ash", "awk", "sed", "grep", "egrep", "fgrep", "find", "xargs",
                "tar", "gzip", "gunzip", "bzip2", "bunzip2", "xz", "unxz", "unzip",
                "head", "tail", "wc", "sort", "uniq", "cut", "tr", "diff", "patch",
                "less", "more", "vi", "watch", "which", "realpath", "readlink",
                "dirname", "basename", "stat", "du", "df", "ps", "kill", "pkill",
                "tee", "env", "seq", "printf", "base64", "sha256sum", "md5sum",
                "wget", "nc", "hexdump", "strings", "clear", "reset",
                "ls", "cat", "cp", "mv", "rm", "mkdir", "rmdir", "touch", "chmod", "ln", "echo"
            )
            for (app in applets) {
                safeSymlink("/opt/agy-native/libbusybox.so", File(usrBin, app), overwrite = false)
            }
        } else {
            safeSymlink("/system/bin/sh", File(binDir, "sh"), overwrite = false)
            safeSymlink("/system/bin/sh", File(binDir, "bash"), overwrite = false)
        }

        val nativeMap = mapOf(
            "agy" to "libagy.so",
            "python3" to "libpy3.so",
            "python" to "libpy3.so",
            "cloudflared" to "libcloudflared.so",
            "zstd" to "libzstd_cli.so",
            "unzstd" to "libzstd_cli.so",
            "sqlite3" to "libsqlite3_cli.so",
            "jq" to "libjq_cli.so"
        )
        for ((cmdName, soName) in nativeMap) {
            if (File(nativeDir, soName).exists()) {
                safeSymlink("/opt/agy-native/$soName", File(usrBin, cmdName))
            }
        }

        // Install pip, pkg, pacman, pacman-key wrappers inside rootfs `/usr/bin/`
        val pipWrapper = File(usrBin, "pip")
        pipWrapper.writeText("#!/bin/sh\nexec /usr/bin/python3 -m pip \"\$@\"\n", Charsets.UTF_8)
        try { pipWrapper.setExecutable(true, false) } catch (_: Exception) {}
        safeSymlink("/usr/bin/pip", File(usrBin, "pip3"))

        val pkgInRoot = File(usrBin, "pkg")
        pkgInRoot.writeText("#!/bin/sh\nexec /usr/bin/python3 /workspace/.agents/bin/pkg \"\$@\"\n", Charsets.UTF_8)
        try { pkgInRoot.setExecutable(true, false) } catch (_: Exception) {}

        val pacmanInRoot = File(usrBin, "pacman")
        pacmanInRoot.writeText("#!/bin/sh\nexec /usr/bin/python3 /workspace/.agents/bin/pkg \"\$@\"\n", Charsets.UTF_8)
        try { pacmanInRoot.setExecutable(true, false) } catch (_: Exception) {}

        val pacmanKeyInRoot = File(usrBin, "pacman-key")
        pacmanKeyInRoot.writeText("#!/bin/sh\nexec /usr/bin/python3 /workspace/.agents/bin/pkg --key-tool \"\$@\"\n", Charsets.UTF_8)
        try { pacmanKeyInRoot.setExecutable(true, false) } catch (_: Exception) {}
    }

    /**
     * Builds the inside-proot environment map so the shell, bridge, Python, and pacman
     * all operate relative to the container rootfs.
     */
    fun buildInProotEnv(): LinkedHashMap<String, String> {
        val env = LinkedHashMap<String, String>()
        val nativeDir = agy.appContext.applicationInfo.nativeLibraryDir
        env["HOME"] = "/home"
        env["TMPDIR"] = "/tmp"
        env["TERM"] = "xterm-256color"
        env["SHELL"] = if (File(rootfsDir, "usr/bin/bash").exists()) "/usr/bin/bash" else "/bin/sh"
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
        env["LD_LIBRARY_PATH"] = "/usr/lib:/opt/agy-native:/system/lib64:/vendor/lib64"
        env["AGY_WORKSPACE"] = "/workspace"
        env["AGY_BIN"] = "/usr/bin/agy"
        env["PYTHON_BIN"] = "/usr/bin/python3"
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
        env["PS1"] = "[arch@android \\W]\\$ "
        env["MANPATH"] = "/usr/share/man:/workspace/.agents/man"
        env["PACMAN_CONF"] = "/etc/pacman.conf"
        env["PACMAN_DBPATH"] = "/var/lib/pacman"
        env["PACMAN_CACHEDIR"] = "/var/cache/pacman/pkg"
        env["GNUPGHOME"] = "/etc/pacman.d/gnupg"
        env["PKG_REPO"] = "http://mirror.archlinuxarm.org/aarch64"
        env["PIP_INDEX_URL"] = "https://pypi.org/simple"
        env["PROOT_TMP_DIR"] = agy.tmpDir.absolutePath
        if (prootLoader.exists()) env["PROOT_LOADER"] = prootLoader.absolutePath

        val caFile = File(rootfsDir, "etc/ssl/certs/ca-certificates.crt")
        val caPath = if (caFile.exists()) "/etc/ssl/certs/ca-certificates.crt"
        else if (agy.pythonRuntime.caCertFile.exists()) agy.pythonRuntime.caCertFile.absolutePath else ""
        if (caPath.isNotBlank()) {
            env["SSL_CERT_FILE"] = caPath
            env["REQUESTS_CA_BUNDLE"] = caPath
            env["CURL_CA_BUNDLE"] = caPath
        }
        agy.pythonRuntime.applyEnv(env)
        // Re-assert container-native paths after PythonRuntimeManager.applyEnv
        env["PYTHON_BIN"] = if (isProotAvailable()) "/usr/bin/python3" else agy.pythonRuntime.pythonBin.absolutePath
        if (caPath.isNotBlank()) env["SSL_CERT_FILE"] = caPath
        if (File(nativeDir).exists()) {
            env["LD_LIBRARY_PATH"] = "/usr/lib:$nativeDir:/system/lib64:/vendor/lib64"
        }
        extTools.applyEnvFile(env)
        return env
    }

    /**
     * Wraps [cmdArgs] in a `proot` invocation when `libproot.so` + `libproot_loader.so` exist,
     * binding `/dev`, `/proc`, `/sys`, `/opt/agy-native`, `/workspace` (and host path), `/home`, `/tmp`.
     */
    fun buildProotCommand(innerArgs: List<String>): List<String> {
        bootstrapRootfs()
        if (!isProotAvailable()) return innerArgs
        val nativeDir = agy.appContext.applicationInfo.nativeLibraryDir
        val wsAbs = agy.workspaceDir.absolutePath
        return buildList {
            add(prootBin.absolutePath)
            add("--link2symlink")
            add("-0")
            add("-r"); add(rootfsDir.absolutePath)
            add("-b"); add("/dev")
            add("-b"); add("/proc")
            add("-b"); add("/sys")
            if (File("/system").exists()) { add("-b"); add("/system") }
            if (File("/vendor").exists()) { add("-b"); add("/vendor") }
            add("-b"); add("$nativeDir:/opt/agy-native")
            add("-b"); add("$nativeDir:$nativeDir")
            add("-b"); add("$wsAbs:/workspace")
            add("-b"); add("$wsAbs:$wsAbs")
            add("-b"); add("${agy.homeDir.absolutePath}:/home")
            add("-b"); add("${agy.homeDir.absolutePath}:${agy.homeDir.absolutePath}")
            add("-b"); add("${agy.tmpDir.absolutePath}:/tmp")
            add("-b"); add("${agy.tmpDir.absolutePath}:${agy.tmpDir.absolutePath}")
            add("-w"); add("/workspace")
            addAll(innerArgs)
        }
    }

    /**
     * Executes a shell command inside the `proot` container through the VT100 terminal emulator.
     */
    fun execShellCommand(
        shellCmd: String,
        timeoutSec: Long,
        isCancelled: () -> Boolean
    ): Pair<Boolean, String> {
        val wrapped = extTools.buildPtyShellPrefix() + shellCmd
        val shellBin = if (isProotAvailable()) {
            if (File(rootfsDir, "usr/bin/bash").exists()) "/usr/bin/bash" else "/bin/sh"
        } else {
            "/system/bin/sh"
        }
        return execCommand(listOf(shellBin, "-c", wrapped), timeoutSec, isCancelled)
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
}
