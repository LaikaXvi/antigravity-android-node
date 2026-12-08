package com.laikaxvi.antigravitynode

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
    val toolsDir: File get() = File(workspaceDir, ".agents/tools").apply { mkdirs() }
    val manDir: File get() = File(workspaceDir, ".agents/man").apply { mkdirs() }
    val agentBinDir: File get() = File(workspaceDir, ".agents/bin").apply { mkdirs() }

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
                # read_file(1) — Antigravity Workspace File Reader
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
                `install_tool({"name": "<name>", "kind": "pip|script|cli|url|mcp", "source": "<pkg_or_url_or_cmd>", "description": "<summary>", "code": "<optional_script_body>"})`
                ## DESCRIPTION
                Installs a new package, CLI script, URL binary/script, or MCP server into `.agents/tools/<name>/`, exposes its shim on PTY PATH (`.agents/bin/<name>`), and automatically generates its readable man page in `.agents/man/<name>.md`.
                ## EXAMPLES
                - Python package: `install_tool({"name": "cowsay", "kind": "pip"})`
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
                Returns battery, temperature, RAM, storage, workspace path, bundled runtimes, installed tools, and installed skills.
            """.trimIndent(),
            "update_plan" to """
                # update_plan(1) — Multi-Step Operation Checklist
                ## SYNOPSIS
                `update_plan({"steps": [{"title": "...", "status": "pending|in_progress|done|failed"}]})`
                ## DESCRIPTION
                Updates the live multi-step checklist UI for tasks requiring 2 or more steps.
            """.trimIndent(),
            "agy" to """
                # agy(1) — Antigravity CLI & MCP Manager
                ## NAME
                agy — Antigravity Engine CLI bundled on-device
                ## SYNOPSIS
                `agy [--version | --help | mcp list | mcp add <name> <cmd...>]`
                ## DESCRIPTION
                Provides Antigravity runtime commands, MCP server registration, and node bridge utilities inside the PTY shell.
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
    fun buildPtyShellPrefix(): String {
        val sb = StringBuilder()
        sb.append("pip() { \"\$PYTHON_BIN\" -m pip \"\$@\"; }; ")
        sb.append("pip3() { \"\$PYTHON_BIN\" -m pip \"\$@\"; }; ")
        val manDirAbs = manDir.absolutePath
        sb.append("man() { ")
        sb.append("if [ -z \"\$1\" ]; then ls -1 \"$manDirAbs\" | sed 's/\\.md$//'; ")
        sb.append("elif [ \"\$1\" = \"-k\" ]; then grep -rnFi \"\$2\" \"$manDirAbs\" 2>/dev/null || echo \"No matches\"; ")
        sb.append("elif [ -f \"$manDirAbs/\$1.md\" ]; then cat \"$manDirAbs/\$1.md\"; ")
        sb.append("elif command -v \"\$1\" >/dev/null 2>&1; then \"\$1\" --help 2>&1 | head -n 80; ")
        sb.append("else echo \"No manual entry for \$1\" >&2; return 1; fi; ")
        sb.append("}; ")

        val pyBinDir = File(sitePackagesDir, "bin")
        pyBinDir.listFiles()
            ?.filter { it.isFile && Regex("^[A-Za-z_][A-Za-z0-9_]*$").matches(it.name) && it.name != "pip" && it.name != "pip3" }
            ?.take(30)
            ?.forEach { s ->
                sb.append("${s.name}() { \"\$PYTHON_BIN\" \"${s.absolutePath}\" \"\$@\"; }; ")
            }

        agentBinDir.listFiles()
            ?.filter { it.isFile && Regex("^[A-Za-z_][A-Za-z0-9_]*$").matches(it.name) }
            ?.take(30)
            ?.forEach { s ->
                val head = try { s.readLines(Charsets.UTF_8).firstOrNull().orEmpty() } catch (_: Exception) { "" }
                if (head.contains("python")) {
                    sb.append("${s.name}() { \"\$PYTHON_BIN\" \"${s.absolutePath}\" \"\$@\"; }; ")
                } else {
                    sb.append("${s.name}() { /system/bin/sh \"${s.absolutePath}\" \"\$@\"; }; ")
                }
            }
        return sb.toString()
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
        val safe = sanitizeName(cleaned)
        val cached = File(manDir, "$safe.md")
        if (cached.exists() && cached.isFile) {
            return true to cached.readText(Charsets.UTF_8).take(8_000)
        }
        // Check if it matches a skill
        val skillMd = File(workspaceDir, ".agents/skills/$safe/SKILL.md")
        if (skillMd.exists()) {
            return true to skillMd.readText(Charsets.UTF_8).take(8_000)
        }
        // Try Python module inspection if bundled Python exists
        val pyName = cleaned.replace('-', '_')
        if (pythonBin.exists() && Regex("^[A-Za-z_][A-Za-z0-9_]*$").matches(pyName)) {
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
            val (ok, out) = runPty(listOf(pythonBin.absolutePath, "-B", "-c", pyCode, pyName), 10L)
            val body = ConversationalHarness.commandOutputBody(out).trim()
            if (ok && body.isNotBlank()) {
                writeManPage(safe, body)
                return true to body.take(8_000)
            }
        }
        // Fallback: try CLI `--help` in PTY (works for agy, toybox/system binaries, custom scripts)
        val helpCmd = "${buildPtyShellPrefix()} $cleaned --help 2>&1 || $cleaned -h 2>&1"
        val (hok, hout) = runPty(listOf("/system/bin/sh", "-c", helpCmd), 10L)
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
                else -> "pip"
            }
        }

        return when (kind) {
            "pip", "python" -> {
                if (!pythonBin.exists()) return false to "Bundled Python binary not found."
                val pkg = source.ifBlank { rawName }
                val (ok, out) = runPty(
                    listOf(pythonBin.absolutePath, "-m", "pip", "install", "--prefer-binary", "--no-input", pkg),
                    90L
                )
                if (!ok) return false to out
                val pyScript = File(sitePackagesDir, "bin/$rawName")
                val entry = if (pyScript.exists()) pyScript.absolutePath else "$rawName (python module)"
                saveToolManifest(safeName, "pip", desc, entry, interpreter = "python3", installedVia = "pip")
                val (_, manBody) = readOrGenerateManPage(rawName, runPty)
                true to "Installed pip tool \"$rawName\" (`$pkg`), generated man page `.agents/man/$safeName.md`.\n\n$out\n\nManual preview:\n${manBody.take(800)}"
            }
            "script", "cli" -> {
                if (code.isBlank() && source.isBlank()) {
                    return false to "Provide `code` (script contents) or `source` (command) for kind=\"$kind\"."
                }
                val toolFolder = File(toolsDir, safeName).apply { mkdirs() }
                val isPy = code.contains("python") || code.trimStart().startsWith("import ") || code.trimStart().startsWith("def ")
                val ext = if (isPy) "py" else "sh"
                val scriptBody = if (code.isNotBlank()) code else "#!/system/bin/sh\n$source \"\$@\"\n"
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
                val toolFolder = File(toolsDir, safeName).apply { mkdirs() }
                val fileName = source.substringBefore('?').substringAfterLast('/').ifBlank { "$safeName.sh" }
                val dest = File(toolFolder, fileName)
                val conn = (URL(source).openConnection() as HttpURLConnection).apply {
                    requestMethod = "GET"
                    connectTimeout = 12_000
                    readTimeout = 20_000
                    instanceFollowRedirects = true
                }
                val rc = conn.responseCode
                if (rc !in 200..299) {
                    conn.disconnect()
                    return false to "HTTP $rc downloading $source"
                }
                conn.inputStream.use { inp -> dest.outputStream().use { out -> inp.copyTo(out) } }
                conn.disconnect()
                try { dest.setExecutable(true, false) } catch (_: Exception) {}
                val isPy = dest.name.endsWith(".py", true)
                val shim = File(agentBinDir, safeName)
                val shimText = if (isPy) dest.readText(Charsets.UTF_8) else "#!/system/bin/sh\n/system/bin/sh \"${dest.absolutePath}\" \"\$@\"\n"
                shim.writeText(shimText, Charsets.UTF_8)
                try { shim.setExecutable(true, false) } catch (_: Exception) {}
                saveToolManifest(safeName, "url", desc, dest.absolutePath, interpreter = if (isPy) "python3" else "sh", installedVia = source)
                writeManPage(safeName, "# $safeName(1)\n\n## DESCRIPTION\n$desc\n\nDownloaded from: $source\nEntrypoint: `${dest.absolutePath}`")
                true to "Downloaded & registered tool \"$safeName\" from $source. Man page created at `.agents/man/$safeName.md`."
            }
            "mcp" -> {
                if (source.isBlank()) return false to "Provide `source` command/URL for MCP server."
                val parts = source.split(Regex("\\s+")).filter { it.isNotBlank() }
                val cmd = listOf(agyBinary.absolutePath, "mcp", "add", safeName) + parts
                val (ok, out) = runPty(cmd, 25L)
                if (!ok) return false to out
                saveToolManifest(safeName, "mcp", desc, source, interpreter = "agy-mcp", installedVia = "agy-mcp")
                writeManPage(safeName, "# $safeName(7) — MCP Server\n\n## DESCRIPTION\n$desc\n\nCommand: `$source`\nRegistered via `agy mcp add $safeName`.")
                true to "Registered MCP tool \"$safeName\" via agy and created man page `.agents/man/$safeName.md`.\n$out"
            }
            else -> false to "Unsupported tool kind \"$kind\". Use pip, script, cli, url, or mcp."
        }
    }

    /** Runs any registered extensible tool or PTY binary via the unified framework. */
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
            if (interp == "python3" && entry.endsWith(".py", true) && File(entry).exists()) {
                val argList = splitShellArgs(rawArgs)
                return runPty(listOf(pythonBin.absolutePath, entry) + argList, 30L)
            }
            if (File(entry).exists()) {
                val cmdLine = "\"$entry\" $rawArgs".trim()
                return runPty(listOf("/system/bin/sh", "-c", "${buildPtyShellPrefix()} $cmdLine"), 30L)
            }
        }
        val cmdLine = "${buildPtyShellPrefix()} $rawName $rawArgs".trim()
        return runPty(listOf("/system/bin/sh", "-c", cmdLine), 30L)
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
}
