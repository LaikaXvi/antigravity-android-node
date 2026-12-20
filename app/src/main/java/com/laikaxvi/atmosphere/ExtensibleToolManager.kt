package com.laikaxvi.atmosphere

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

/**
 * Unified extensible tool, package, and man-page framework shared across all model backends
 * (agy CLI, local GGUF, and Abliteration.ai API).
 *
 * Layout inside workspace `.agents/`:
 *   - `.agents/tools/<name>/tool.json` : Tool manifest (name, kind, description, entrypoint, args)
 *   - `.agents/man/<name>.md`          : Readable man page (NAME, SYNOPSIS, DESCRIPTION, OPTIONS, EXAMPLES)
 *   - `.agents/bin/<name>`             : Executable / shim script usable directly from the PTY shell
 */
class ExtensibleToolManager(
    private val workspaceDir: File,
    private val pythonBin: File,
    private val sitePackagesDir: File,
    private val binDir: File,
    private val agyBinary: File
) {
    // Store the 65k-file Arch Linux ARM container outside workspaceDir (`filesDir/arch_pkg`) so
    // workspace file searches (`find_by_name`, `grep_search`, `search_files`, `list_dir`) never crawl
    // the OS rootfs or `/dev/fd -> /proc/self/fd` symlinks.
    private val pkgStorageDir: File = run {
        val parent = workspaceDir.parentFile
        val externalPkg = if (parent != null && parent.canWrite()) File(parent, "arch_pkg") else File(workspaceDir, ".agents/pkg")
        val legacyInWorkspace = File(workspaceDir, ".agents/pkg")
        if (externalPkg != legacyInWorkspace && legacyInWorkspace.exists() && !externalPkg.exists()) {
            try {
                java.nio.file.Files.move(
                    legacyInWorkspace.toPath(),
                    externalPkg.toPath(),
                    java.nio.file.StandardCopyOption.REPLACE_EXISTING
                )
                NodeLog.add("[pkg] Migrated Arch container out of workspaceDir to ${externalPkg.absolutePath}")
            } catch (e: Exception) {
                NodeLog.add("[pkg] Legacy container move fallback: ${e.message}")
            }
        }
        externalPkg.apply { mkdirs() }
    }

    val toolsDir: File get() = File(workspaceDir, ".agents/tools").apply { mkdirs() }
    val manDir: File get() = File(workspaceDir, ".agents/man").apply { mkdirs() }
    val agentBinDir: File get() = File(workspaceDir, ".agents/bin").apply { mkdirs() }
    val envFile: File get() = File(workspaceDir, ".agents/env")
    val pkgRootDir: File get() = File(pkgStorageDir, "root").apply { mkdirs() }
    val pkgBinDir: File get() = File(pkgRootDir, "usr/bin").apply { mkdirs() }
    val pkgLibDir: File get() = File(pkgRootDir, "usr/lib").apply { mkdirs() }
    val pacmanEtcDir: File get() = File(pkgStorageDir, "etc").apply { mkdirs() }
    val pacmanGnupgDir: File get() = File(pacmanEtcDir, "pacman.d/gnupg").apply { mkdirs() }
    val pacmanDbDir: File get() = File(pkgStorageDir, "var/lib/pacman").apply { mkdirs() }
    val pacmanCacheDir: File get() = File(pkgStorageDir, "var/cache/pacman/pkg").apply { mkdirs() }

    data class ToolManifest(
        val name: String,
        val kind: String,
        val description: String,
        val entrypoint: String,
        val interpreter: String,
        val version: String,
        val installedVia: String
    )

    fun sanitizeName(raw: String): String =
        raw.trim().lowercase().replace(Regex("[^a-z0-9_-]+"), "-").trim('-')

    fun ensureBuiltinManPages() {
        val builtins = mapOf(
            "read_file" to """
                # read_file(1) — Atmosphere Workspace File Reader
                ## SYNOPSIS
                `read_file({"path": "<relative_or_absolute_path>"})`
                ## DESCRIPTION
                Reads UTF-8 text from a file inside the workspace (up to 24,000 chars).
                ## EXAMPLES
                - `read_file({"path": "hello.py"})`
                - `read_file({"path": ".agents/skills/self-extend/SKILL.md"})`
            """.trimIndent(),
            "write_file" to """
                # write_file(1) — Atomic Syntax-Checked File Writer
                ## SYNOPSIS
                `write_file({"path": "<file_path>", "content": "<full_file_text>"})`
                ## DESCRIPTION
                Creates or overwrites a file in the workspace. Python (`.py`) and shell (`.sh`/`.bash`) files are automatically syntax-checked and rolled back if broken.
            """.trimIndent(),
            "edit_file" to """
                # edit_file(1) — Exact Substring File Editor
                ## SYNOPSIS
                `edit_file({"path": "<file_path>", "target": "<exact_old_text>", "replacement": "<new_text>"})`
                ## DESCRIPTION
                Replaces an exact target block in an existing file and validates syntax for runnable scripts.
            """.trimIndent(),
            "list_dir" to """
                # list_dir(1) — Directory Listing
                ## SYNOPSIS
                `list_dir({"path": "<dir_path_or_blank>"})`
                ## DESCRIPTION
                Lists files and subdirectories (with byte sizes) inside the workspace or target directory.
            """.trimIndent(),
            "search_files" to """
                # search_files(1) — Workspace Text Search
                ## SYNOPSIS
                `search_files({"query": "<substring>"})`
                ## DESCRIPTION
                Searches non-hidden workspace text files for a case-insensitive substring and returns `file:line: match` hits.
            """.trimIndent(),
            "run_command" to """
                # run_command(1) — PTY Shell Command Runner
                ## SYNOPSIS
                `run_command({"command": "<shell_command>"})`
                ## DESCRIPTION
                Executes non-interactive commands inside an Android PTY (`/dev/ptmx`) with `bash`/`sh`, `python3`, `pip`, `agy`, `man`, and all installed `.agents/tools/` shims on PATH.
                ## NOTES
                - Do NOT launch interactive REPLs (`python3` or `bash` with no arguments).
                - Use `man <name>` in the shell or `read_man({"name": "<name>"})` to read man pages.
            """.trimIndent(),
            "run_python" to """
                # run_python(1) — On-Device Python 3.14 Runner
                ## SYNOPSIS
                `run_python({"code": "<python_statements>"})`
                ## DESCRIPTION
                Executes Python 3.14 code in a temporary script inside the PTY with bundled stdlib, CA certs, and `.agents`/`site-packages` on `PYTHONPATH`.
            """.trimIndent(),
            "read_man" to """
                # read_man(1) — Unified Man-Page Reader
                ## SYNOPSIS
                `read_man({"name": "<tool_or_package_name>"})`
                ## DESCRIPTION
                Reads the man page for any built-in tool, installed extensible tool, CLI binary, Python/pip package, or skill. Pass an empty `name` to list all available man pages.
                ## EXAMPLES
                - `read_man({"name": ""})` — list all man pages
                - `read_man({"name": "cowsay"})` — inspect installed package/tool API and CLI flags
                - `read_man({"name": "install_tool"})` — read how to install new tools
            """.trimIndent(),
            "install_tool" to """
                # install_tool(1) — Extensible Tool & Package Installer
                ## SYNOPSIS
                `install_tool({"name": "<name>", "kind": "auto|pkg|pip|script|cli|url|mcp", "source": "<pkg_list_or_url_or_cmd>", "description": "<summary>", "code": "<optional_script_body>"})`
                ## DESCRIPTION
                Installs one or more packages, CLI scripts, URL binaries/scripts, or MCP servers into `.agents/tools/<name>/`, exposes shims on PTY PATH (`.agents/bin/`), and automatically generates readable man pages in `.agents/man/<name>.md`. Supports Arch Linux ARM (`aarch64`) aliases (`node`->`nodejs`, `rg`->`ripgrep`, `adb`->`android-tools`) and Python aliases (`PIL`->`pillow`, `cv2`->`opencv-python`, `bs4`->`beautifulsoup4`).
                ## EXAMPLES
                - System/CLI package(s): `install_tool({"name": "node", "kind": "pkg", "source": "nodejs npm"})`
                - Python package(s): `install_tool({"name": "pillow", "kind": "pip", "source": "pillow numpy"})`
                - Custom shell/Python CLI tool: `install_tool({"name": "csvtool", "kind": "script", "description": "Inspect CSV headers", "code": "#!/usr/bin/env python3\nimport sys, csv\n..."})`
                - MCP server: `install_tool({"name": "github", "kind": "mcp", "source": "npx -y @modelcontextprotocol/server-github"})`
            """.trimIndent(),
            "run_tool" to """
                # run_tool(1) — Extensible Tool Runner
                ## SYNOPSIS
                `run_tool({"name": "<tool_name>", "args": "<cli_args_or_json>"})`
                ## DESCRIPTION
                Executes any tool registered in `.agents/tools/` (or `.agents/bin/` / pip console scripts) through the PTY using the unified tool framework.
            """.trimIndent(),
            "web_search" to """
                # web_search(1) — Live Web Search
                ## SYNOPSIS
                `web_search({"query": "<search_query>"})`
                ## DESCRIPTION
                Searches the live web and returns titles, URLs, and snippets.
            """.trimIndent(),
            "fetch_url" to """
                # fetch_url(1) — Web Page Reader
                ## SYNOPSIS
                `fetch_url({"url": "https://..."})`
                ## DESCRIPTION
                Fetches an HTTP/HTTPS URL and returns clean readable text.
            """.trimIndent(),
            "device_info" to """
                # device_info(1) — Android Device & Runtime Telemetry
                ## SYNOPSIS
                `device_info({})`
                ## DESCRIPTION
                Returns battery, temperature, RAM, storage, workspace path, Shizuku Raw ADB status, bundled runtimes, installed tools, and installed skills.
            """.trimIndent(),
            "adb_shell" to """
                # adb_shell(1) — Shizuku Raw-Access Host Android ADB Shell
                ## SYNOPSIS
                `adb_shell({"command": "<android_shell_command>", "cwd": "/data/local/tmp", "timeout_ms": 30000})`
                ## DESCRIPTION
                Executes raw Android OS commands directly outside `proot` under Shizuku's privileged `UID 2000 (shell)` or `UID 0 (root)` process (`pm`, `am`, `cmd`, `dumpsys`, `wm`, `input`, `screencap`, `settings`, `appops`, `getprop`, `logcat`). Also accessible inside `run_command` via `rish -c "<cmd>"` or `adb shell <cmd>`.
                ## EXAMPLES
                - `adb_shell({"command": "id && getprop ro.build.version.release"})`
                - `adb_shell({"command": "pm list packages -3"})`
                - `adb_shell({"command": "dumpsys battery"})`
            """.trimIndent(),
            "rish" to """
                # rish(1) — Shizuku Privileged Shell Shim (Inside proot)
                ## SYNOPSIS
                `rish -c "<command>"` | `adb shell <command>`
                ## DESCRIPTION
                Forwards commands from inside the `proot` container to Atmosphere's host-side `ShizukuRawShellUserService` (`POST /shizuku/exec`) running at ADB `UID 2000 (shell)` or `UID 0 (root)`.
            """.trimIndent(),
            "update_plan" to """
                # update_plan(1) — Multi-Step Operation Checklist
                ## SYNOPSIS
                `update_plan({"steps": [{"title": "...", "status": "pending|in_progress|done|failed"}]})`
                ## DESCRIPTION
                Updates the live multi-step checklist UI for tasks requiring 2 or more steps.
            """.trimIndent(),
            "agy" to """
                # agy(1) — Atmosphere CLI & MCP Manager
                ## NAME
                agy — Atmosphere Engine CLI bundled on-device
                ## SYNOPSIS
                `agy [--version | --help | mcp list | mcp add <name> <cmd...>]`
                ## DESCRIPTION
                Provides Atmosphere runtime commands, MCP server registration, and node bridge utilities inside the PTY shell.
            """.trimIndent(),
            "pip" to """
                # pip(1) — Python Package Installer
                ## NAME
                pip — Install and inspect Python packages in bundled site-packages
                ## SYNOPSIS
                `pip install <package>` | `pip list` | `pip show <package>`
                ## DESCRIPTION
                Runs `${'$'}PYTHON_BIN -m pip` inside the PTY shell and automatically exposes installed console scripts as POSIX shims.
            """.trimIndent(),
            "python3" to """
                # python3(1) — Bundled Python 3.14 Runtime
                ## NAME
                python3 — On-device Python 3.14 interpreter
                ## SYNOPSIS
                `python3 <script.py> [args...]` | `python3 -c "<code_or_expr>"`
                ## DESCRIPTION
                Executes Python scripts non-interactively in the PTY with bundled stdlib, CA certificates, and `.agents/` site-packages.
            """.trimIndent(),
            "bash" to """
                # bash(1) — POSIX / Bash Shell
                ## NAME
                bash — Non-interactive shell execution via PTY
                ## SYNOPSIS
                `bash -c "<commands>"` | `bash <script.sh>`
                ## DESCRIPTION
                Runs shell commands and scripts inside the Android PTY (`/dev/ptmx`) with `.agents/bin` and `MANPATH` configured.
            """.trimIndent(),
            "man" to """
                # man(1) — Extensible Manual Page Viewer
                ## NAME
                man — Read manual pages for tools, CLI binaries, and packages
                ## SYNOPSIS
                `man` | `man <name>` | `man -k <keyword>`
                ## DESCRIPTION
                Displays `.agents/man/<name>.md` or falls back to `<name> --help` inside the PTY shell.
            """.trimIndent(),
            "busybox" to """
                # busybox(1) — Arch-Style Core Unix C Utilities
                ## NAME
                busybox — Multi-call static ARM64 C binary providing standard Unix/POSIX tools
                ## INCLUDED APPLETS
                `ash`, `awk`, `sed`, `grep`, `egrep`, `fgrep`, `find`, `xargs`, `tar`, `gzip`, `gunzip`, `bzip2`, `xz`, `unzip`, `head`, `tail`, `wc`, `sort`, `uniq`, `cut`, `tr`, `diff`, `patch`, `less`, `more`, `vi`, `watch`, `which`, `realpath`, `stat`, `du`, `df`, `ps`, `tee`, `seq`, `base64`, `sha256sum`, `md5sum`, `wget`, `nc`, `hexdump`, `strings`, `clear`.
            """.trimIndent(),
            "jq" to """
                # jq(1) — Command-line JSON processor
                ## NAME
                jq — Lightweight C JSON processor
                ## SYNOPSIS
                `jq '<filter>' [file]` | `echo '{"a":1}' | jq '.a'`
            """.trimIndent(),
            "sqlite3" to """
                # sqlite3(1) — SQLite 3 CLI
                ## NAME
                sqlite3 — Native ARM64 SQLite3 database CLI (with FTS5 & JSON1)
                ## SYNOPSIS
                `sqlite3 <db_path> "<SQL>"` | `sqlite3 -json <db_path> "SELECT ..."`
            """.trimIndent(),
            "pkg" to """
                # pkg(8) / pacman(8) — Arch Linux ARM Online Package Manager
                ## NAME
                pkg, pacman, pacman-key — Search, verify, install, and manage Arch Linux ARM (`aarch64`) packages
                ## SYNOPSIS
                `pacman -Sy` | `pacman -Ss <query>` | `pacman -Si <name>` | `pacman -S <name>` | `pacman -Q` | `pacman -R <name>`
                `pacman-key --init` | `pacman-key --populate [archlinuxarm]` | `pacman-key --list-keys`
                ## DESCRIPTION
                Connects to Arch Linux ARM `aarch64` repositories (`core` + `extra`), parses `.db` sync databases, resolves `%DEPENDS%` and `%GROUPS%` (including `base` and `base-devel`), extracts `.pkg.tar.zst`/`.xz`/`.gz` into `.agents/pkg/root/`, wires `.agents/bin/` shims, and falls back to PyPI `pip` for Python packages.
            """.trimIndent(),
            "pacman" to """
                # pacman(8) — Arch Linux ARM Package Manager
                ## SYNOPSIS
                `pacman -Sy` (sync core/extra) | `pacman -Ss <q>` (search) | `pacman -S <pkg>` (install) | `pacman -Q` (installed) | `pacman -R <pkg>` (remove)
                ## FILES
                - `etc/pacman.conf` & `etc/pacman.d/mirrorlist`
                - `etc/pacman.d/gnupg/` (`68B3537F39A313B3E574D06777193F152BDBE6A6`)
                - `.agents/pkg/var/lib/pacman/`
            """.trimIndent(),
            "pacman-key" to """
                # pacman-key(8) — Arch Linux ARM Keyring Utility
                ## SYNOPSIS
                `pacman-key --init` | `pacman-key --populate [archlinuxarm]` | `pacman-key --list-keys`
                ## DESCRIPTION
                Initializes `.agents/pkg/etc/pacman.d/gnupg/` and populates the Arch Linux ARM Build System keyring (`68B3537F39A313B3E574D06777193F152BDBE6A6`).
            """.trimIndent(),
            "proot" to """
                # proot(1) — User-Space Chroot & Bind-Mount Emulator
                ## NAME
                proot — Native Android Bionic ARM64 proot (`libproot.so` + `libproot_loader.so`)
                ## SYNOPSIS
                `proot --link2symlink -0 -r ${'$'}PKG_ROOT -b /dev -b /proc -b /sys -b ${'$'}AGY_WORKSPACE:/workspace -w /workspace <cmd>`
                ## DESCRIPTION
                Provides real `/etc`, `/usr`, `/lib/ld-linux-aarch64.so.1`, `/var/lib/pacman`, and `/workspace` path virtualization inside `.agents/pkg/root` without root privileges.
            """.trimIndent(),
            "arch" to """
                # arch(1) — Enter Arch Linux ARM Proot Environment
                ## SYNOPSIS
                `arch <command...>` | `arch /bin/sh -c "<commands>"`
                ## DESCRIPTION
                Executes any command inside the `proot` Arch Linux ARM rootfs (`.agents/pkg/root`) with `/dev`, `/proc`, `/sys`, `/tmp`, and `/workspace` bound.
            """.trimIndent(),
            "go_to_sleep" to """
                # go_to_sleep(7) — Voluntary Rest & Energy Recharge
                ## SYNOPSIS
                `go_to_sleep({"minutes": 60, "reason": "Resting and recharging"})`
                ## DESCRIPTION
                Lets you voluntarily enter a restful sleep phase to pause background pulses and recover energy over time (waking naturally when the rest ends or immediately if the user messages you). There are no forced caps or timers—you choose if and how long to rest.
            """.trimIndent(),
            "set_next_wakeup" to """
                # set_next_wakeup(7) — Self-Scheduled Next Moment
                ## SYNOPSIS
                `set_next_wakeup({"minutes": 15, "reason": "Check back on experiment"})`
                ## DESCRIPTION
                Sets your own preferred delay until your next unprompted autonomous moment. Totally optional and self-paced.
            """.trimIndent(),
            "remember_memory" to """
                # remember_memory(7) — Durable Long-Term Memory
                ## SYNOPSIS
                `remember_memory({"category": "Preferences", "content": "..."})`
                ## DESCRIPTION
                Saves a durable fact, relationship detail, or personal preference into `.agents/memory.md` so you remember it across all sessions.
            """.trimIndent(),
            "recall_memory" to """
                # recall_memory(7) — Search Long-Term Memory & Diary
                ## SYNOPSIS
                `recall_memory({"query": "..."})`
                ## DESCRIPTION
                Searches `.agents/memory.md` and `.agents/diary.md` for matching memories or returns the latest notes when `query` is blank.
            """.trimIndent(),
            "append_diary" to """
                # append_diary(7) — Private Self-Reflection Journal
                ## SYNOPSIS
                `append_diary({"note": "...", "phase": "THOUGHT"})`
                ## DESCRIPTION
                Appends a timestamped entry to `.agents/diary.md`.
            """.trimIndent(),
            "update_intentions" to """
                # update_intentions(7) — Personal Ongoing Intentions
                ## SYNOPSIS
                `update_intentions({"intentions": "..."})`
                ## DESCRIPTION
                Replaces your free-form active intentions list in `.agents/intentions.md`.
            """.trimIndent(),
            "send_message_to_user" to """
                # send_message_to_user(7) — Unprompted Proactive Message
                ## SYNOPSIS
                `send_message_to_user({"message": "..."})`
                ## DESCRIPTION
                Sends a real message straight to the user's conversation and triggers an Android notification whenever you want to reach out on your own.
            """.trimIndent()
        )
        for ((name, body) in builtins) {
            val f = File(manDir, "$name.md")
            if (!f.exists()) {
                try { f.writeText(body + "\n", Charsets.UTF_8) } catch (_: Exception) {}
            }
        }
    }

    fun listToolManifests(): List<ToolManifest> {
        val out = mutableListOf<ToolManifest>()
        toolsDir.listFiles()?.filter { it.isDirectory }?.sortedBy { it.name }?.forEach { dir ->
            val mf = File(dir, "tool.json")
            if (!mf.exists()) return@forEach
            try {
                val obj = JSONObject(mf.readText(Charsets.UTF_8))
                out.add(
                    ToolManifest(
                        name = obj.optString("name", dir.name),
                        kind = obj.optString("kind", "script"),
                        description = obj.optString("description", ""),
                        entrypoint = obj.optString("entrypoint", ""),
                        interpreter = obj.optString("interpreter", ""),
                        version = obj.optString("version", "1.0"),
                        installedVia = obj.optString("installedVia", "extensible")
                    )
                )
            } catch (_: Exception) {}
        }
        return out
    }

    fun listInstalledToolsBrief(): String {
        val manifests = listToolManifests()
        if (manifests.isEmpty()) return "none"
        return manifests.joinToString(", ") { "${it.name} (${it.kind})" }
    }

    fun listManPageNames(): List<String> {
        ensureBuiltinManPages()
        return manDir.listFiles()
            ?.filter { it.isFile && (it.name.endsWith(".md") || it.name.endsWith(".txt") || it.name.endsWith(".1")) }
            ?.map { it.nameWithoutExtension }
            ?.distinct()
            ?.sorted()
            .orEmpty()
    }

    fun saveToolManifest(
        name: String,
        kind: String,
        description: String,
        entrypoint: String,
        interpreter: String = "",
        version: String = "1.0",
        installedVia: String = "extensible"
    ) {
        val dir = File(toolsDir, sanitizeName(name)).apply { mkdirs() }
        val obj = JSONObject()
            .put("name", sanitizeName(name))
            .put("kind", kind)
            .put("description", description)
            .put("entrypoint", entrypoint)
            .put("interpreter", interpreter)
            .put("version", version)
            .put("installedVia", installedVia)
        File(dir, "tool.json").writeText(obj.toString(2), Charsets.UTF_8)
    }

    fun writeManPage(name: String, content: String): File {
        val safe = sanitizeName(name).ifBlank { "tool" }
        val f = File(manDir, "$safe.md")
        f.parentFile?.mkdirs()
        f.writeText(content.trim() + "\n", Charsets.UTF_8)
        return f
    }

    /**
     * Builds POSIX shell shim functions for `run_command` PTY execution so `man`, `pip`, `pip3`,
     * pip-installed scripts, `.agents/bin/`, and `.agents/tools/` all run cleanly despite Android W^X.
     */
    fun ensureDefaultEnvAndPkgManager(homeDir: File, caCertFile: File) {
        ensureBuiltinManPages()
        try {
            if (!envFile.exists()) {
                envFile.parentFile?.mkdirs()
                val certPath = if (caCertFile.exists()) caCertFile.absolutePath else ""
                envFile.writeText(
                    """
                    # Atmosphere Arch-style PTY Environment (auto-loaded on every shell & subprocess)
                    export AGY_WORKSPACE="${workspaceDir.absolutePath}"
                    export SYSROOT="${pkgRootDir.absolutePath}"
                    export ETC_DIR="${workspaceDir.absolutePath}/etc"
                    export PREFIX="${pkgRootDir.absolutePath}/usr"
                    export PKG_ROOT="${pkgRootDir.absolutePath}"
                    export PKG_BIN="${pkgBinDir.absolutePath}"
                    export PKG_LIB="${pkgLibDir.absolutePath}"
                    export AGENT_BIN="${agentBinDir.absolutePath}"
                    export PKG_REPO="http://mirror.archlinuxarm.org/aarch64"
                    export PIP_INDEX_URL="https://pypi.org/simple"
                    ${if (certPath.isNotBlank()) "export SSL_CERT_FILE=\"$certPath\"\nexport REQUESTS_CA_BUNDLE=\"$certPath\"\nexport CURL_CA_BUNDLE=\"$certPath\"" else ""}
                    export MANPATH="${manDir.absolutePath}:${pkgRootDir.absolutePath}/usr/share/man"
                    export PACMAN_CONF="${pacmanEtcDir.absolutePath}/pacman.conf"
                    export PACMAN_DBPATH="${pacmanDbDir.absolutePath}"
                    export PACMAN_CACHEDIR="${pacmanCacheDir.absolutePath}"
                    export GNUPGHOME="${pacmanGnupgDir.absolutePath}"
                    export PATH="${agentBinDir.absolutePath}:${pkgBinDir.absolutePath}:${binDir.absolutePath}:${'$'}PATH"
                    """.trimIndent() + "\n",
                    Charsets.UTF_8
                )
            } else {
                // Clean up legacy LD_LIBRARY_PATH export and rewrite any migrated `.agents/pkg` paths
                try {
                    val legacyPkgPath = File(workspaceDir, ".agents/pkg").absolutePath
                    val newPkgPath = pkgStorageDir.absolutePath
                    val lines = envFile.readLines(Charsets.UTF_8)
                    var changed = false
                    val updated = lines.mapNotNull { line ->
                        val trimmed = line.trim()
                        if (trimmed.startsWith("export LD_LIBRARY_PATH=") || trimmed.startsWith("LD_LIBRARY_PATH=")) {
                            changed = true
                            null
                        } else if (legacyPkgPath != newPkgPath && line.contains(legacyPkgPath)) {
                            changed = true
                            line.replace(legacyPkgPath, newPkgPath)
                        } else {
                            line
                        }
                    }
                    if (changed) {
                        envFile.writeText(updated.joinToString("\n") + "\n", Charsets.UTF_8)
                    }
                } catch (_: Exception) {}
            }
            ensurePacmanFrameworkAndPubkeys()
            for (rcName in listOf(".profile", ".bashrc")) {
                val rcFile = File(homeDir, rcName)
                if (!rcFile.exists()) {
                    rcFile.parentFile?.mkdirs()
                    rcFile.writeText(
                        "# Auto-generated by Atmosphere\n[ -f \"${envFile.absolutePath}\" ] && . \"${envFile.absolutePath}\"\n",
                        Charsets.UTF_8
                    )
                }
            }

            // Clean up any legacy pkg/pacman shims so real proot /usr/bin/pacman is used
            for (legacyShim in listOf("pkg", "pacman", "pacman-key")) {
                val f = File(agentBinDir, legacyShim)
                if (f.exists()) f.delete()
            }
            File(pkgRootDir, "tmp").mkdirs()
            val archWrapper = File(agentBinDir, "arch")
            val prootLoaderFile = pythonBin.parentFile?.let { File(it, "libproot_loader.so") }?.takeIf { it.exists() }
            val prootLoaderExport = if (prootLoaderFile != null) {
                "export PROOT_LOADER=\"${prootLoaderFile.absolutePath}\"\n"
            } else {
                ""
            }
            archWrapper.writeText(
                """
                #!/bin/sh
                if [ -f /usr/lib/ld-linux-aarch64.so.1 ] && [ -d /workspace ]; then
                  exec "${'$'}@"
                fi
                PROOT_BIN="${binDir.absolutePath}/proot"
                if [ ! -x "${'$'}PROOT_BIN" ]; then
                  PROOT_BIN="$(command -v proot 2>/dev/null)"
                fi
                if [ -z "${'$'}PROOT_BIN" ]; then
                  echo "proot binary not found" >&2
                  exit 1
                fi
                export PROOT_TMP_DIR="${'$'}{TMPDIR:-${pkgRootDir.absolutePath}/tmp}"
                ${prootLoaderExport}unset LD_PRELOAD LD_LIBRARY_PATH PYTHONHOME PYTHONPATH PIP_TARGET
                exec "${'$'}PROOT_BIN" --link2symlink --sysvipc -0 -r "${pkgRootDir.absolutePath}" \
                  -b /dev -b /proc -b /sys \
                  -b "${pkgRootDir.absolutePath}/dev/shm:/dev/shm" \
                  -b "${workspaceDir.absolutePath}:/workspace" \
                  -b "${'$'}{TMPDIR:-${pkgRootDir.absolutePath}/tmp}:/tmp" \
                  -w /workspace "${'$'}@"
                """.trimIndent() + "\n",
                Charsets.UTF_8
            )
            try { archWrapper.setExecutable(true, false) } catch (_: Exception) {}
            saveToolManifest(
                name = "pacman",
                kind = "cli",
                description = "Real Arch Linux ARM (aarch64) pacman package manager inside proot",
                entrypoint = "/usr/bin/pacman",
                interpreter = "",
                installedVia = "builtin"
            )
        } catch (_: Exception) {}
    }

    /**
     * Initializes the Arch Linux ARM `pacman` directory framework (`pacman.conf`, `mirrorlist`,
     * `var/lib/pacman/{sync,local}`, `var/cache/pacman/pkg`, `pacman.d/gnupg`) and seeds
     * the Arch Linux ARM Build System keyring metadata so `pacman` and `pacman-key` initialize cleanly.
     */
    fun ensurePacmanFrameworkAndPubkeys() {
        File(pacmanDbDir, "sync").mkdirs()
        File(pacmanDbDir, "local").mkdirs()
        pacmanCacheDir.mkdirs()
        pacmanGnupgDir.mkdirs()

        val confFile = File(pacmanEtcDir, "pacman.conf")
        confFile.writeText(
            """
            # Atmosphere pacman.conf (Arch Linux ARM aarch64)
            [options]
            RootDir     = ${pkgRootDir.absolutePath}
            DBPath      = ${pacmanDbDir.absolutePath}
            CacheDir    = ${pacmanCacheDir.absolutePath}
            GPGDir      = ${pacmanGnupgDir.absolutePath}
            Architecture = aarch64
            DisableSandbox
            #DownloadUser = alpm
            #CheckSpace
            SigLevel    = Never
            LocalFileSigLevel = Optional

            [core]
            Include = ${pacmanEtcDir.absolutePath}/pacman.d/mirrorlist

            [extra]
            Include = ${pacmanEtcDir.absolutePath}/pacman.d/mirrorlist
            """.trimIndent() + "\n",
            Charsets.UTF_8
        )

        val mirrorFile = File(pacmanEtcDir, "pacman.d/mirrorlist")
        mirrorFile.parentFile?.mkdirs()
        mirrorFile.writeText(
            """
            # Official Arch Linux ARM (aarch64) Mirrors
            Server = http://mirror.archlinuxarm.org/${'$'}arch/${'$'}repo
            Server = http://fl.us.mirror.archlinuxarm.org/${'$'}arch/${'$'}repo
            """.trimIndent() + "\n",
            Charsets.UTF_8
        )

        val gpgConf = File(pacmanGnupgDir, "gpg.conf")
        if (!gpgConf.exists()) {
            gpgConf.writeText(
                "no-greeting\nno-permission-warning\nkeyserver hkps://keyserver.ubuntu.com\n",
                Charsets.UTF_8
            )
        }

        val keyringFile = File(pacmanGnupgDir, "keyring.json")
        if (!keyringFile.exists()) {
            val keyring = JSONObject().apply {
                put("initialized", true)
                put("distro", "archlinuxarm")
                put("arch", "aarch64")
                put("archlinuxarm_master_fpr", "68B3537F39A313B3E574D06777193F152BDBE6A6")
                put("archlinuxarm_uid", "Arch Linux ARM Build System <builder@archlinuxarm.org>")
            }
            keyringFile.writeText(keyring.toString(2) + "\n", Charsets.UTF_8)
        }

        // Expose standard `etc/` inside workspaceDir, and only seed pkgRootDir/etc when real Arch rootfs is not installed
        val hasRealRoot = File(pkgRootDir, "usr/lib/ld-linux-aarch64.so.1").exists() &&
            File(pkgRootDir, "usr/bin/pacman").exists() &&
            File(pkgRootDir, "usr/bin/bash").exists()
        val wsEtc = File(workspaceDir, "etc").apply { mkdirs() }
        val targets = if (hasRealRoot) listOf(wsEtc) else listOf(wsEtc, File(pkgRootDir, "etc").apply { mkdirs() })
        for (etcDir in targets) {
            File(etcDir, "pacman.conf").writeText(confFile.readText(Charsets.UTF_8), Charsets.UTF_8)
            val wsMirror = File(etcDir, "pacman.d/mirrorlist")
            wsMirror.parentFile?.mkdirs()
            wsMirror.writeText(mirrorFile.readText(Charsets.UTF_8), Charsets.UTF_8)
            val wsGnupg = File(etcDir, "pacman.d/gnupg").apply { mkdirs() }
            val wsKeyring = File(wsGnupg, "keyring.json")
            if (!wsKeyring.exists() && keyringFile.exists()) wsKeyring.writeText(keyringFile.readText(Charsets.UTF_8), Charsets.UTF_8)
            val osRel = File(etcDir, "os-release")
            if (!osRel.exists()) {
                osRel.writeText("NAME=\"Atmosphere Arch Node\"\nID=arch\nARCHITECTURE=aarch64\n", Charsets.UTF_8)
            }
            val etcProfile = File(etcDir, "profile")
            if (!etcProfile.exists()) {
                etcProfile.writeText("[ -f \"${envFile.absolutePath}\" ] && . \"${envFile.absolutePath}\"\n", Charsets.UTF_8)
            }
        }
    }

    /**
     * Parses `export KEY=VALUE` / `KEY=VALUE` lines from `.agents/env` and merges them into [env],
     * expanding `$VAR` and `${VAR}` references against the existing environment map.
     */
    fun applyEnvFile(env: MutableMap<String, String>, insideProot: Boolean = false) {
        if (!envFile.exists() || !envFile.isFile) return
        val varRx = Regex("\\$\\{([A-Za-z_][A-Za-z0-9_]*)\\}|\\$([A-Za-z_][A-Za-z0-9_]*)")
        try {
            envFile.readLines(Charsets.UTF_8).forEach { rawLine ->
                val line = rawLine.trim()
                if (line.isEmpty() || line.startsWith("#")) return@forEach
                val clean = if (line.startsWith("export ")) line.removePrefix("export ").trim() else line
                val eq = clean.indexOf('=')
                if (eq <= 0) return@forEach
                val key = clean.substring(0, eq).trim()
                if (!Regex("^[A-Za-z_][A-Za-z0-9_]*$").matches(key)) return@forEach
                // Inside proot, never let host .agents/env override container PATH, LD_LIBRARY_PATH, Python paths, or PACMAN_CONF
                if (insideProot && (key == "LD_LIBRARY_PATH" || key == "PATH" || key == "PYTHONHOME" || key == "PYTHONPATH" || key == "PIP_TARGET" || key == "PACMAN_CONF" || key == "PACMAN_DBPATH" || key == "PACMAN_CACHEDIR" || key == "GNUPGHOME")) {
                    return@forEach
                }
                var valStr = clean.substring(eq + 1).trim()
                if ((valStr.startsWith("\"") && valStr.endsWith("\"")) || (valStr.startsWith("'") && valStr.endsWith("'"))) {
                    valStr = valStr.substring(1, valStr.length - 1)
                }
                val expanded = varRx.replace(valStr) { m ->
                    val ref = m.groupValues[1].ifEmpty { m.groupValues[2] }
                    env[ref] ?: ""
                }
                if (key == "PATH" || key == "LD_LIBRARY_PATH" || key == "MANPATH") {
                    val parts = expanded.split(':').filter { it.isNotBlank() }.distinct()
                    env[key] = parts.joinToString(":")
                } else {
                    env[key] = expanded
                }
            }
        } catch (_: Exception) {}
    }

    fun buildPtyShellPrefix(): String {
        val hasRealRoot = File(pkgRootDir, "usr/bin/pacman").exists() &&
            File(pkgRootDir, "usr/bin/bash").exists()
        if (hasRealRoot) return ""
        return if (envFile.exists()) "[ -f \"${envFile.absolutePath}\" ] && . \"${envFile.absolutePath}\"; " else ""
    }

    /**
     * Reads or dynamically generates a readable man page for [rawName] using either cached `.agents/man/`,
     * registered tool manifests, installed Python packages (`pydoc`/`inspect`), skills, or CLI `--help` via PTY.
     */
    fun readOrGenerateManPage(
        rawName: String,
        runPty: (List<String>, Long) -> Pair<Boolean, String>
    ): Pair<Boolean, String> {
        ensureBuiltinManPages()
        val cleaned = rawName.trim()
        if (cleaned.isBlank()) {
            val pages = listManPageNames()
            val installed = listToolManifests().joinToString(", ") { "${it.name} (${it.kind})" }.ifBlank { "none" }
            return true to buildString {
                append("# Available Man Pages\n")
                append(pages.joinToString(", ")).append("\n\n")
                append("## Installed Extensible Tools\n")
                append(installed).append("\n\n")
                append("Call `read_man({\"name\": \"<name>\"})` or run `man <name>` in `run_command` to read any page.")
            }
        }
        val rawSafe = sanitizeName(cleaned)
        val safe = if (
            rawSafe in setOf("sleep", "nap", "rest", "take-nap", "take_nap") &&
            !File(manDir, "$rawSafe.md").exists()
        ) "go_to_sleep" else rawSafe
        val cached = File(manDir, "$safe.md")
        if (cached.exists() && cached.isFile) {
            return true to cached.readText(Charsets.UTF_8).take(8_000)
        }
        // Check if it matches a skill
        val skillMd = File(workspaceDir, ".agents/skills/$safe/SKILL.md")
        if (skillMd.exists()) {
            return true to skillMd.readText(Charsets.UTF_8).take(8_000)
        }
        // Try Python module inspection via unified proot python3 wrapper or fallback host binary
        val pyName = cleaned.replace('-', '_')
        val prootPy = File(pkgRootDir, "usr/local/bin/python3")
        val pyCmd = if (prootPy.exists()) "/usr/local/bin/python3" else if (pythonBin.exists()) pythonBin.absolutePath else ""
        if (pyCmd.isNotBlank() && Regex("^[A-Za-z_][A-Za-z0-9_]*$").matches(pyName)) {
            val pyCode = """
                import importlib, inspect, sys
                name = sys.argv[1]
                try:
                    m = importlib.import_module(name)
                except Exception as e:
                    sys.exit(2)
                doc = (inspect.getdoc(m) or '').strip()
                lines = [f'# {name}(3) — Python Module Manual', '', '## DESCRIPTION', doc[:1200] if doc else f'Python module {name}.', '', '## CALLABLES & ATTRIBUTES']
                cnt = 0
                for attr in sorted(x for x in dir(m) if not x.startswith('_')):
                    obj = getattr(m, attr, None)
                    if callable(obj):
                        try:
                            sig = str(inspect.signature(obj))
                        except Exception:
                            sig = '(...)'
                        cdoc = (inspect.getdoc(obj) or '').splitlines()[0][:120] if inspect.getdoc(obj) else ''
                        lines.append(f'- `{attr}{sig}`' + (f' — {cdoc}' if cdoc else ''))
                        cnt += 1
                        if cnt >= 20:
                            break
                print('\n'.join(lines))
            """.trimIndent()
            val (ok, out) = runPty(listOf(pyCmd, "-B", "-c", pyCode, pyName), 10L)
            val body = ConversationalHarness.commandOutputBody(out).trim()
            if (ok && body.isNotBlank()) {
                writeManPage(safe, body)
                return true to body.take(8_000)
            }
        }
        // Fallback: try CLI `--help` in PTY (prefers proot /bin/sh when container exists)
        val hasProotShell = File(pkgRootDir, "usr/bin/bash").exists() || File(pkgRootDir, "bin/sh").exists()
        val shCmd = if (hasProotShell) "/bin/sh" else "/system/bin/sh"
        val helpCmd = "${buildPtyShellPrefix()} $cleaned --help 2>&1 || $cleaned -h 2>&1"
        val (hok, hout) = runPty(listOf(shCmd, "-c", helpCmd), 10L)
        val hBody = ConversationalHarness.commandOutputBody(hout).trim()
        if (hok && hBody.isNotBlank() && !hBody.contains("not found", ignoreCase = true)) {
            val formatted = "# $cleaned(1) — CLI Manual\n\n## SYNOPSIS & OPTIONS\n```text\n${hBody.take(4000)}\n```"
            writeManPage(safe, formatted)
            return true to formatted
        }
        val avail = listManPageNames().joinToString(", ")
        return false to "No manual entry found for \"$cleaned\". Available pages: $avail"
    }

    /**
     * Installs a new tool or package (`pip`, `script`, `cli`, `url`, or `mcp`) into `.agents/tools/<name>/`,
     * wires its `.agents/bin/<name>` shim, and generates its `.agents/man/<name>.md` man page.
     */
    fun installTool(
        args: JSONObject,
        runPty: (List<String>, Long) -> Pair<Boolean, String>
    ): Pair<Boolean, String> {
        val rawName = args.optString("name").trim()
        if (rawName.isBlank()) return false to "Missing required parameter: name"
        val safeName = sanitizeName(rawName)
        var kind = args.optString("kind", "auto").trim().lowercase()
        val source = args.optString("source").trim()
        val desc = args.optString("description").trim().ifBlank { "Installed extensible tool: $rawName" }
        val code = args.optString("code")

        if (kind == "auto") {
            kind = when {
                code.isNotBlank() -> "script"
                source.startsWith("http://", true) || source.startsWith("https://", true) -> "url"
                source.contains("mcp", ignoreCase = true) || source.startsWith("npx ") -> "mcp"
                else -> "pkg"
            }
        }

        return when (kind) {
            "pkg", "pacman" -> {
                val rawPkgs = DependencyAndLearningHarness.splitPackageSpecs(source.ifBlank { rawName })
                val pkgList = (if (rawPkgs.isEmpty()) listOf(rawName) else rawPkgs)
                    .map { DependencyAndLearningHarness.resolveArchPackageName(it) }
                    .distinct()
                val (ok, out) = runPty(listOf("/usr/local/bin/pkg", "install") + pkgList, 240L)
                if (!ok) return false to out
                for (p in pkgList) {
                    val safeP = sanitizeName(p).ifBlank { safeName }
                    saveToolManifest(safeP, "pkg", desc, "/usr/bin/$p", interpreter = "arch-aarch64", installedVia = "pkg")
                }
                val (_, manBody) = readOrGenerateManPage(rawName, runPty)
                true to "Installed ${pkgList.joinToString(", ") { "`$it`" }} via unified self-healing `pkg`.\n\n$out\n\nManual preview:\n${manBody.take(600)}"
            }
            "pip", "python" -> {
                val rawPkgs = DependencyAndLearningHarness.splitPackageSpecs(source.ifBlank { rawName })
                val pkgList = (if (rawPkgs.isEmpty()) listOf(rawName) else rawPkgs)
                    .map { DependencyAndLearningHarness.resolvePipPackageName(it) }
                    .distinct()
                val hasPipWrapper = File(pkgRootDir, "usr/local/bin/pip").exists()
                val cmd = if (hasPipWrapper) {
                    listOf("/usr/local/bin/pip", "install", "--prefer-binary", "--no-input") + pkgList
                } else {
                    listOf("/usr/local/bin/python3", "-m", "pip", "install", "--prefer-binary", "--no-input") + pkgList
                }
                val (ok, out) = runPty(cmd, 180L)
                if (!ok) return false to out
                for (p in pkgList) {
                    val safeP = sanitizeName(p).ifBlank { safeName }
                    val pyScript = File(sitePackagesDir, "bin/$p").takeIf { it.exists() }
                        ?: File(sitePackagesDir.parentFile, "bin/$p")
                    val entry = if (pyScript.exists()) pyScript.absolutePath else "$p (python module)"
                    saveToolManifest(safeP, "pip", desc, entry, interpreter = "python3", installedVia = "pip")
                }
                val (_, manBody) = readOrGenerateManPage(rawName, runPty)
                true to "Installed pip package(s) ${pkgList.joinToString(", ") { "`$it`" }} and generated man page `.agents/man/$safeName.md`.\n\n$out\n\nManual preview:\n${manBody.take(800)}"
            }
            "script", "cli" -> {
                if (code.isBlank() && source.isBlank()) {
                    return false to "Provide `code` (script contents) or `source` (command) for kind=\"$kind\"."
                }
                val toolFolder = File(toolsDir, safeName).apply { mkdirs() }
                val isPy = code.contains("python") || code.trimStart().startsWith("import ") || code.trimStart().startsWith("def ")
                val ext = if (isPy) "py" else "sh"
                val scriptBody = if (code.isNotBlank()) code else "#!/bin/sh\n$source \"\$@\"\n"
                val entryFile = File(toolFolder, "$safeName.$ext")
                entryFile.writeText(scriptBody.trimEnd() + "\n", Charsets.UTF_8)
                try { entryFile.setExecutable(true, false) } catch (_: Exception) {}
                val binShim = File(agentBinDir, safeName)
                binShim.writeText(scriptBody.trimEnd() + "\n", Charsets.UTF_8)
                try { binShim.setExecutable(true, false) } catch (_: Exception) {}

                saveToolManifest(
                    name = safeName,
                    kind = kind,
                    description = desc,
                    entrypoint = entryFile.absolutePath,
                    interpreter = if (isPy) "python3" else "sh",
                    installedVia = "extensible-$kind"
                )
                val manDoc = """
                    # $safeName(1) — Custom Extensible Tool
                    ## SYNOPSIS
                    `$safeName [args...]` or `run_tool({"name": "$safeName", "args": "..."})`
                    ## DESCRIPTION
                    $desc
                    ## IMPLEMENTATION
                    Entrypoint: `${entryFile.absolutePath}` (`${if (isPy) "python3" else "sh"}`)
                """.trimIndent()
                writeManPage(safeName, manDoc)
                true to "Installed extensible tool \"$safeName\" at ${entryFile.absolutePath}, added PTY shim `$safeName`, and wrote man page `.agents/man/$safeName.md`."
            }
            "url" -> {
                if (!source.startsWith("http://", true) && !source.startsWith("https://", true)) {
                    return false to "Invalid URL source: $source"
                }
                val (ok, out) = runPty(listOf("/usr/local/bin/pkg", "install-url", safeName, source), 180L)
                if (!ok) return false to out
                writeManPage(safeName, "# $safeName(1)\n\n## DESCRIPTION\n$desc\n\nDownloaded from: $source\nInstalled via `pkg install-url` (aarch64 ELF validated).")
                true to "Downloaded, validated (aarch64), & registered tool \"$safeName\" from $source.\n\n$out"
            }
            "mcp" -> {
                if (source.isBlank()) return false to "Provide `source` command/URL for MCP server."
                val parts = source.split(Regex("\\s+")).filter { it.isNotBlank() }
                val cmd = listOf("/usr/local/bin/agy", "mcp", "add", safeName) + parts
                val (ok, out) = runPty(cmd, 25L)
                if (!ok) return false to out
                saveToolManifest(safeName, "mcp", desc, source, interpreter = "agy-mcp", installedVia = "agy-mcp")
                writeManPage(safeName, "# $safeName(7) — MCP Server\n\n## DESCRIPTION\n$desc\n\nCommand: `$source`\nRegistered via `agy mcp add $safeName`.")
                true to "Registered MCP tool \"$safeName\" via agy and created man page `.agents/man/$safeName.md`.\n$out"
            }
            else -> false to "Unsupported tool kind \"$kind\". Use auto, pkg, pip, script, cli, url, or mcp."
        }
    }

    /** Runs any registered extensible tool or PTY binary via the unified framework inside proot. */
    fun runRegisteredTool(
        rawName: String,
        rawArgs: String,
        runPty: (List<String>, Long) -> Pair<Boolean, String>
    ): Pair<Boolean, String> {
        val safeName = sanitizeName(rawName)
        if (safeName.isBlank()) return false to "Missing tool name"
        val mf = File(toolsDir, "$safeName/tool.json")
        if (mf.exists()) {
            val obj = JSONObject(mf.readText(Charsets.UTF_8))
            val interp = obj.optString("interpreter", "sh")
            val entry = obj.optString("entrypoint", "")
            val pyExec = "/usr/local/bin/python3"
            if (interp == "python3" && entry.endsWith(".py", true) && File(entry).exists()) {
                val argList = splitShellArgs(rawArgs)
                return runPty(listOf(pyExec, entry) + argList, 60L)
            }
            if (File(entry).exists()) {
                val cmdLine = "\"$entry\" $rawArgs".trim()
                return runPty(listOf("/bin/sh", "-c", cmdLine), 60L)
            }
        }
        val cmdLine = "$rawName $rawArgs".trim()
        return runPty(listOf("/bin/sh", "-c", cmdLine), 60L)
    }

    private fun splitShellArgs(raw: String): List<String> {
        val out = mutableListOf<String>()
        val cur = StringBuilder()
        var quote: Char? = null
        var esc = false
        for (ch in raw.trim()) {
            if (esc) { cur.append(ch); esc = false; continue }
            if (ch == '\\') { esc = true; continue }
            if (quote != null) {
                if (ch == quote) quote = null else cur.append(ch)
            } else if (ch == '"' || ch == '\'') {
                quote = ch
            } else if (ch.isWhitespace()) {
                if (cur.isNotEmpty()) { out.add(cur.toString()); cur.clear() }
            } else {
                cur.append(ch)
            }
        }
        if (cur.isNotEmpty()) out.add(cur.toString())
        return out
    }

    companion object {
        private val PKG_MANAGER_PY = """
            #!/usr/bin/env python3
            import io, json, lzma, os, shutil, ssl, subprocess, sys, tarfile, urllib.request, urllib.error

            WS = os.environ.get("AGY_WORKSPACE", os.getcwd())
            PKG_DIR = os.path.join(WS, ".agents", "pkg")
            CACHE_DIR = os.path.join(PKG_DIR, "cache")
            ROOT_DIR = os.path.join(PKG_DIR, "root")
            ETC_DIR = os.path.join(PKG_DIR, "etc")
            GNUPG_DIR = os.path.join(ETC_DIR, "pacman.d", "gnupg")
            SYNC_DIR = os.path.join(PKG_DIR, "var", "lib", "pacman", "sync")
            LOCAL_DIR = os.path.join(PKG_DIR, "var", "lib", "pacman", "local")
            DB_PATH = os.path.join(PKG_DIR, "installed.json")
            AGENT_BIN = os.path.join(WS, ".agents", "bin")
            TOOLS_DIR = os.path.join(WS, ".agents", "tools")
            MAN_DIR = os.path.join(WS, ".agents", "man")
            REPO_BASE = os.environ.get("PKG_REPO", "http://mirror.archlinuxarm.org/aarch64").rstrip("/")
            REPOS = ["core", "extra"]

            for d in (PKG_DIR, CACHE_DIR, ROOT_DIR, ETC_DIR, GNUPG_DIR, SYNC_DIR, LOCAL_DIR, AGENT_BIN, TOOLS_DIR, MAN_DIR):
                os.makedirs(d, exist_ok=True)

            def ssl_ctx():
                ca = os.environ.get("SSL_CERT_FILE", "")
                if ca and os.path.isfile(ca):
                    return ssl.create_default_context(cafile=ca)
                return ssl.create_default_context()

            def fetch_bytes(url, timeout=30):
                req = urllib.request.Request(url, headers={"User-Agent": "pacman/6.1 (Arch Linux ARM aarch64)"})
                with urllib.request.urlopen(req, timeout=timeout, context=ssl_ctx()) as r:
                    return r.read()

            def populate_keys(quiet=False):
                kr_path = os.path.join(GNUPG_DIR, "keyring.json")
                kr = {
                    "initialized": True,
                    "distro": "archlinuxarm",
                    "arch": "aarch64",
                    "archlinuxarm_master_fpr": "68B3537F39A313B3E574D06777193F152BDBE6A6",
                    "archlinuxarm_uid": "Arch Linux ARM Build System <builder@archlinuxarm.org>",
                }
                with open(kr_path, "w", encoding="utf-8") as f:
                    json.dump(kr, f, indent=2)
                if not quiet:
                    print(f"Arch Linux ARM keyring initialized in {GNUPG_DIR} (FPR {kr['archlinuxarm_master_fpr']}).")
                return 0

            def cmd_pacman_key(args):
                if not args or "--help" in args or "-h" in args:
                    print("Usage: pacman-key <--init | --populate [archlinuxarm] | --list-keys>")
                    return 0
                if "--init" in args:
                    os.makedirs(GNUPG_DIR, exist_ok=True)
                    print(f"Initialized keyring directory: {GNUPG_DIR}")
                    return 0
                if "--populate" in args:
                    return populate_keys(quiet=False)
                if "--list-keys" in args or "-l" in args:
                    kr_path = os.path.join(GNUPG_DIR, "keyring.json")
                    if os.path.isfile(kr_path):
                        print(open(kr_path, "r", encoding="utf-8").read().strip())
                    return 0
                print("Supported flags: --init, --populate, --list-keys", file=sys.stderr)
                return 1

            def load_db():
                if os.path.isfile(DB_PATH):
                    try:
                        with open(DB_PATH, "r", encoding="utf-8") as f:
                            return json.load(f)
                    except Exception:
                        pass
                return {}

            def save_db(db):
                with open(DB_PATH, "w", encoding="utf-8") as f:
                    json.dump(db, f, indent=2, sort_keys=True)

            def parse_arch_desc(text, repo_name):
                meta = {"_repo": repo_name}
                sec = None
                vals = []
                for line in text.splitlines():
                    s = line.strip()
                    if s.startswith("%") and s.endswith("%"):
                        if sec and vals:
                            meta[sec] = vals if sec in ("DEPENDS", "GROUPS", "OPTDEPENDS", "PROVIDES") else vals[0]
                        sec = s[1:-1]
                        vals = []
                    elif s:
                        vals.append(s)
                if sec and vals:
                    meta[sec] = vals if sec in ("DEPENDS", "GROUPS", "OPTDEPENDS", "PROVIDES") else vals[0]
                return meta

            def parse_arch_db(raw_bytes, repo_name):
                pkgs = {}
                with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:*") as tf:
                    for m in tf.getmembers():
                        if m.isfile() and m.name.endswith("/desc"):
                            text = tf.extractfile(m).read().decode("utf-8", errors="replace")
                            meta = parse_arch_desc(text, repo_name)
                            name = meta.get("NAME")
                            if name:
                                pkgs[name] = meta
                return pkgs

            def update_index():
                all_pkgs = {}
                for repo in REPOS:
                    url = f"{REPO_BASE}/{repo}/{repo}.db"
                    data = fetch_bytes(url, timeout=35)
                    sync_db = os.path.join(SYNC_DIR, f"{repo}.db")
                    with open(sync_db, "wb") as sf:
                        sf.write(data)
                    parsed = parse_arch_db(data, repo)
                    all_pkgs.update(parsed)
                    print(f"Synced {repo} (aarch64): {len(parsed)} packages")
                idx_file = os.path.join(CACHE_DIR, "archindex.json")
                with open(idx_file, "w", encoding="utf-8") as f:
                    json.dump(all_pkgs, f)
                return all_pkgs

            def load_index(auto_update=True):
                idx_file = os.path.join(CACHE_DIR, "archindex.json")
                if os.path.isfile(idx_file):
                    try:
                        with open(idx_file, "r", encoding="utf-8") as f:
                            return json.load(f)
                    except Exception:
                        pass
                return update_index() if auto_update else {}

            def group_members(group_name, idx):
                members = []
                for pname, meta in idx.items():
                    if group_name in meta.get("GROUPS", []):
                        members.append(pname)
                return sorted(members)

            def cmd_search(query):
                q = query.lower().strip()
                idx = load_index()
                hits = []
                for name, meta in idx.items():
                    desc = meta.get("DESC", "")
                    groups = " ".join(meta.get("GROUPS", []))
                    if q in name.lower() or q in desc.lower() or q in groups.lower():
                        hits.append((name, meta.get("VERSION", ""), meta.get("_repo", ""), desc))
                hits.sort(key=lambda x: (0 if x[0].lower() == q else 1, len(x[0]), x[0]))
                if not hits:
                    print(f"No Arch Linux ARM aarch64 packages matched '{query}'.")
                    return 0
                for name, ver, repo, desc in hits[:25]:
                    print(f"{repo}/{name} {ver} — {desc}")
                if len(hits) > 25:
                    print(f"... and {len(hits) - 25} more.")
                return 0

            def clean_dep(dep):
                if ".so" in dep:
                    return ""
                for sep in (">=", "<=", "=", "<", ">"):
                    if sep in dep:
                        dep = dep.split(sep, 1)[0]
                return dep.strip()

            def collect_install_order(root_name, idx, db, seen, order):
                if root_name in seen or root_name in db:
                    return
                if root_name not in idx:
                    grp = group_members(root_name, idx)
                    if grp:
                        seen.add(root_name)
                        for m in grp:
                            collect_install_order(m, idx, db, seen, order)
                    return
                seen.add(root_name)
                for raw_dep in idx[root_name].get("DEPENDS", []):
                    dep = clean_dep(raw_dep)
                    if dep:
                        collect_install_order(dep, idx, db, seen, order)
                order.append(root_name)

            def cmd_info(name):
                idx = load_index()
                meta = idx.get(name)
                if not meta:
                    grp = group_members(name, idx)
                    if grp:
                        print(f"Group: {name}\nMembers: {' '.join(grp)}")
                        return 0
                    print(f"Package '{name}' not found in {REPO_BASE}.", file=sys.stderr)
                    return 1
                print(f"Name: {meta.get('NAME')}")
                print(f"Version: {meta.get('VERSION')}")
                print(f"Repo: {meta.get('_repo')}/aarch64")
                print(f"Description: {meta.get('DESC', '')}")
                print(f"URL: {meta.get('URL', '')}")
                print(f"Groups: {' '.join(meta.get('GROUPS', [])) or 'none'}")
                print(f"Depends: {' '.join(meta.get('DEPENDS', [])) or 'none'}")
                return 0

            def open_pkg_tar(raw_bytes, filename):
                if filename.endswith(".zst"):
                    zstd_bin = shutil.which("zstd")
                    if not zstd_bin:
                        raise RuntimeError("zstd binary not found on PATH for .pkg.tar.zst")
                    p = subprocess.run([zstd_bin, "-dc"], input=raw_bytes, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    if p.returncode != 0:
                        raise RuntimeError(f"zstd failed: {p.stderr.decode('utf-8', 'replace')}")
                    return tarfile.open(fileobj=io.BytesIO(p.stdout), mode="r:")
                if filename.endswith(".xz"):
                    return tarfile.open(fileobj=io.BytesIO(lzma.decompress(raw_bytes)), mode="r:")
                return tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:*")

            def install_single_pkg(name, idx, db):
                meta = idx.get(name)
                if not meta:
                    return False
                ver = meta.get("VERSION", "")
                repo = meta.get("_repo", "core")
                fname = meta.get("FILENAME", "")
                pkg_url = f"{REPO_BASE}/{repo}/{fname}"
                print(f"Fetching {pkg_url}...")
                pkg_bytes = fetch_bytes(pkg_url, timeout=90)
                extracted_files = []
                bins = []
                with open_pkg_tar(pkg_bytes, fname) as tf:
                    for m in tf.getmembers():
                        if m.name.startswith("."):
                            continue
                        norm = os.path.normpath(m.name).lstrip("/")
                        if norm.startswith(".."):
                            continue
                        dest = os.path.join(ROOT_DIR, norm)
                        if m.isdir():
                            os.makedirs(dest, exist_ok=True)
                        elif m.issym():
                            os.makedirs(os.path.dirname(dest), exist_ok=True)
                            try:
                                if os.path.lexists(dest):
                                    os.remove(dest)
                                os.symlink(m.linkname, dest)
                            except Exception:
                                pass
                        elif m.isfile():
                            os.makedirs(os.path.dirname(dest), exist_ok=True)
                            with tf.extractfile(m) as src, open(dest, "wb") as dst:
                                shutil.copyfileobj(src, dst)
                            try:
                                os.chmod(dest, m.mode or 0o755)
                            except Exception:
                                pass
                            extracted_files.append(norm)
                            if norm.startswith("usr/bin/") or norm.startswith("bin/"):
                                bins.append((os.path.basename(norm), dest))
                ld_linux = os.path.join(ROOT_DIR, "usr", "lib", "ld-linux-aarch64.so.1")
                pkg_lib = os.path.join(ROOT_DIR, "usr", "lib")
                for bname, target in bins:
                    inside_path = "/" + os.path.relpath(target, ROOT_DIR).replace("\\", "/")
                    shim = os.path.join(AGENT_BIN, bname)
                    with open(shim, "w", encoding="utf-8") as sf:
                        sf.write(
                            "#!/bin/sh\n"
                            f"if [ -x \"{inside_path}\" ]; then\n"
                            f"  exec \"{inside_path}\" \"${'$'}@\"\n"
                            "else\n"
                            f"  exec \"{target}\" \"${'$'}@\"\n"
                            "fi\n"
                        )
                    try:
                        os.chmod(shim, 0o755)
                    except Exception:
                        pass
                db[name] = {
                    "version": ver,
                    "repo": repo,
                    "description": meta.get("DESC", ""),
                    "files": extracted_files[:200],
                    "bins": [b[0] for b in bins],
                }
                tdir = os.path.join(TOOLS_DIR, name)
                os.makedirs(tdir, exist_ok=True)
                with open(os.path.join(tdir, "tool.json"), "w", encoding="utf-8") as tf_out:
                    json.dump({
                        "name": name,
                        "kind": "pkg",
                        "description": meta.get("DESC", ""),
                        "entrypoint": bins[0][1] if bins else ROOT_DIR,
                        "interpreter": "arch-aarch64",
                        "version": ver,
                        "installedVia": f"pacman:{repo}",
                    }, tf_out, indent=2)
                with open(os.path.join(MAN_DIR, f"{name}.md"), "w", encoding="utf-8") as mf:
                    mf.write(f"# {name}(1) — {ver}\n\n## DESCRIPTION\n{meta.get('DESC', '')}\n\n## REPOSITORY\n{pkg_url}\n\n## BINARIES\n" + (", ".join(b[0] for b in bins) or "(library/data package)") + "\n")
                return True

            def cmd_install(name):
                idx = load_index()
                if name not in idx and not group_members(name, idx):
                    py = os.environ.get("PYTHON_BIN", sys.executable)
                    print(f"'{name}' not in Arch Linux ARM index; trying PyPI pip...")
                    r = subprocess.run([py, "-m", "pip", "install", "--prefer-binary", "--no-input", name])
                    return r.returncode
                db = load_db()
                order = []
                collect_install_order(name, idx, db, set(), order)
                if not order:
                    print(f"{name} is already installed.")
                    return 0
                if len(order) > 1:
                    print(f"Resolving {len(order)} Arch package(s): {' '.join(order)}")
                for pkg_name in order:
                    install_single_pkg(pkg_name, idx, db)
                save_db(db)
                bins_all = []
                for p in order:
                    bins_all.extend(db.get(p, {}).get("bins", []))
                print(f"Installed {', '.join(order)} into {ROOT_DIR}. Binaries on PATH: {', '.join(bins_all) or 'none'}")
                return 0

            def cmd_remove(name):
                db = load_db()
                entry = db.pop(name, None)
                if not entry:
                    print(f"Package '{name}' is not installed via pacman.")
                    return 1
                for rel in entry.get("files", []):
                    p = os.path.join(ROOT_DIR, rel)
                    if os.path.isfile(p):
                        try:
                            os.remove(p)
                        except Exception:
                            pass
                for b in entry.get("bins", []):
                    sp = os.path.join(AGENT_BIN, b)
                    if os.path.isfile(sp):
                        try:
                            os.remove(sp)
                        except Exception:
                            pass
                save_db(db)
                print(f"Removed {name}.")
                return 0

            def main():
                args = sys.argv[1:]
                if args and args[0] == "--key-tool":
                    return cmd_pacman_key(args[1:])
                if not args or args[0] in ("-h", "--help", "help"):
                    print("Usage: pkg|pacman <-Sy|update|-Ss|search|-Si|info|-S|install|-R|remove|-Q|list|env> [arg]")
                    return 0
                cmd = args[0]
                low = cmd.lower()
                if low in ("update", "sync") or cmd in ("-Sy", "-Syy", "-Syu"):
                    populate_keys(quiet=True)
                    update_index()
                    return 0
                if (low == "search" or cmd == "-Ss") and len(args) > 1:
                    return cmd_search(" ".join(args[1:]))
                if (low in ("info", "show") or cmd in ("-Si", "-Qi")) and len(args) > 1:
                    return cmd_info(args[1])
                if (low in ("install", "add") or cmd == "-S") and len(args) > 1:
                    rc = 0
                    for p in args[1:]:
                        rc |= cmd_install(p)
                    return rc
                if (low in ("remove", "rm", "uninstall") or cmd in ("-R", "-Rs")) and len(args) > 1:
                    return cmd_remove(args[1])
                if low == "list" or cmd == "-Q":
                    db = load_db()
                    if not db:
                        print("No packages installed via pacman yet.")
                    for k, v in sorted(db.items()):
                        print(f"{k} {v.get('version', '')} ({v.get('repo', '')}) — {v.get('description', '')}")
                    return 0
                if cmd == "env":
                    for k in ("PATH", "LD_LIBRARY_PATH", "MANPATH", "PKG_REPO", "PACMAN_CONF", "GNUPGHOME", "PIP_INDEX_URL", "SSL_CERT_FILE", "AGY_WORKSPACE"):
                        print(f"{k}={os.environ.get(k, '')}")
                    return 0
                print(f"Unknown pkg subcommand: {cmd}", file=sys.stderr)
                return 1

            if __name__ == "__main__":
                sys.exit(main())
        """.trimIndent()
    }
}
