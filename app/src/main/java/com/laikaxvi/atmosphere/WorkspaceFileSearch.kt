package com.laikaxvi.atmosphere

import java.io.File
import java.io.FileInputStream
import java.nio.file.Files

/**
 * Fast, bounded, symlink-safe workspace directory listing and file/content search shared across
 * [AgenticToolkit] and [LocalGgufAgent].
 *
 * Guarantees:
 *  - Never follows symbolic links (prevents infinite loops or blocking reads on `/dev/fd -> /proc/self/fd`).
 *  - Never traverses container/model/package trees (`.agents/pkg`, `.agents/voice`, `models`, `node_modules`, `.git`).
 *  - Matches filenames first (so looking for a file in the workspace root finishes in < 5ms),
 *    then scans text contents while skipping binary files (by extension and NUL-byte sniffing).
 *  - Enforces strict wall-clock deadline (`timeoutMs`), file-count cap (`maxFilesScanned`), hit cap (`maxHits`),
 *    and immediate `isCancelled()` preemption.
 */
object WorkspaceFileSearch {

    private val SKIP_DIR_NAMES = setOf(
        ".git",
        ".gradle",
        "__pycache__",
        "models",
        "node_modules",
        "venv",
        ".venv",
        "site-packages",
        "dist",
        "build"
    )

    private val ALLOWED_AGENTS_SUBDIRS = setOf(
        "skills",
        "man",
        "tools",
        "rules"
    )

    private val BINARY_EXTENSIONS = setOf(
        "gguf", "onnx", "bin", "safetensors", "pt", "pth", "tflite",
        "so", "o", "a", "dex", "apk", "jar", "class",
        "zip", "tar", "gz", "tgz", "xz", "zst", "bz2", "7z",
        "png", "jpg", "jpeg", "gif", "webp", "bmp", "ico", "pdf",
        "mp3", "wav", "ogg", "flac", "m4a", "aac", "mp4", "mkv", "webm", "avi",
        "db", "sqlite", "sqlite3"
    )

    private fun isSymlinkSafe(file: File): Boolean {
        return try {
            Files.isSymbolicLink(file.toPath())
        } catch (_: Exception) {
            false
        }
    }

    private fun shouldEnterDirectory(root: File, dir: File): Boolean {
        if (dir == root) return true
        if (isSymlinkSafe(dir)) return false
        val name = dir.name
        if (name in SKIP_DIR_NAMES) return false
        val rel = try {
            dir.relativeTo(root).path.replace('\\', '/')
        } catch (_: Exception) {
            name
        }
        if (rel == ".agents") return true
        if (rel.startsWith(".agents/")) {
            val topSub = rel.removePrefix(".agents/").substringBefore('/')
            return topSub in ALLOWED_AGENTS_SUBDIRS
        }
        return !name.startsWith(".")
    }

    private fun isLikelyBinaryFile(file: File): Boolean {
        val ext = file.name.substringAfterLast('.', "").lowercase()
        if (ext in BINARY_EXTENSIONS) return true
        return try {
            FileInputStream(file).use { fis ->
                val buf = ByteArray(512)
                val n = fis.read(buf)
                if (n <= 0) return false
                for (i in 0 until n) {
                    if (buf[i] == 0.toByte()) return true
                }
                false
            }
        } catch (_: Exception) {
            true
        }
    }

    fun listWorkspaceDirectory(
        dir: File,
        recursive: Boolean,
        maxDepth: Int = 3,
        maxEntries: Int = 200,
        timeoutMs: Long = 2_500L,
        isCancelled: () -> Boolean = { false }
    ): String {
        val deadlineMs = System.currentTimeMillis() + timeoutMs.coerceIn(200L, 10_000L)
        if (!recursive) {
            val children = dir.listFiles()
                ?.sortedWith(compareBy({ !it.isDirectory }, { it.name.lowercase() }))
                ?.take(maxEntries)
                .orEmpty()
            if (children.isEmpty()) return "(empty)"
            return children.joinToString("\n") { entry ->
                val kind = when {
                    isSymlinkSafe(entry) -> "[SYMLINK]"
                    entry.isDirectory -> "[DIR]"
                    else -> "${entry.length()} B"
                }
                "${entry.name} ($kind)"
            }
        }

        val cappedDepth = maxDepth.coerceIn(1, 6)
        val lines = mutableListOf<String>()

        fun walk(cur: File, depth: Int) {
            if (lines.size >= maxEntries || depth > cappedDepth || isCancelled() || System.currentTimeMillis() >= deadlineMs) {
                return
            }
            val children = cur.listFiles()
                ?.sortedWith(compareBy({ !it.isDirectory }, { it.name.lowercase() }))
                ?: return
            for (c in children) {
                if (lines.size >= maxEntries || isCancelled() || System.currentTimeMillis() >= deadlineMs) break
                val symlink = isSymlinkSafe(c)
                if (c.isDirectory) {
                    if (symlink || !shouldEnterDirectory(dir, c)) continue
                    val rel = try { c.relativeTo(dir).path.replace('\\', '/') } catch (_: Exception) { c.name }
                    lines.add("$rel/ [DIR]")
                    walk(c, depth + 1)
                } else if (!symlink) {
                    val rel = try { c.relativeTo(dir).path.replace('\\', '/') } catch (_: Exception) { c.name }
                    lines.add("$rel (${c.length()} B)")
                }
            }
        }

        walk(dir, 1)
        return if (lines.isEmpty()) "(empty)" else lines.joinToString("\n")
    }

    fun searchWorkspace(
        workspaceRoot: File,
        rawQuery: String,
        targetDir: File = workspaceRoot,
        maxHits: Int = 40,
        maxFilesScanned: Int = 1_500,
        timeoutMs: Long = 3_500L,
        isCancelled: () -> Boolean = { false }
    ): Pair<Boolean, String> {
        val q = rawQuery.trim()
        if (q.isBlank()) return false to "Empty query"
        if (!targetDir.exists()) return false to "Path not found: ${targetDir.path}"
        if (targetDir.isFile) {
            if (isSymlinkSafe(targetDir) || isLikelyBinaryFile(targetDir)) {
                return true to "No text matches in binary/symlink file ${targetDir.name}."
            }
            val hits = mutableListOf<String>()
            val rel = try { targetDir.relativeTo(workspaceRoot).path.replace('\\', '/') } catch (_: Exception) { targetDir.name }
            try {
                targetDir.useLines(Charsets.UTF_8) { seq ->
                    var idx = 0
                    for (line in seq) {
                        idx++
                        if (line.contains(q, ignoreCase = true)) {
                            hits.add("$rel:$idx: ${line.trim().take(140)}")
                            if (hits.size >= maxHits) break
                        }
                    }
                }
            } catch (_: Exception) {}
            return true to (if (hits.isEmpty()) "No matches for \"$q\" in $rel." else hits.joinToString("\n"))
        }

        val deadlineMs = System.currentTimeMillis() + timeoutMs.coerceIn(250L, 10_000L)
        val globCleaned = q.trim('*').trim()
        val matchNeedle = globCleaned.ifBlank { q }
        val fileNameHits = mutableListOf<String>()
        val contentHits = mutableListOf<String>()
        val candidateTextFiles = ArrayList<File>(256)
        var dirsVisited = 0
        var timedOut = false

        // Breadth-first directory traversal so root and shallow workspace files are always checked FIRST!
        val queue = ArrayDeque<Pair<File, Int>>()
        queue.addLast(targetDir to 0)
        val maxDepth = 8

        while (queue.isNotEmpty()) {
            if (isCancelled() || System.currentTimeMillis() >= deadlineMs) {
                timedOut = true
                break
            }
            val (curDir, depth) = queue.removeFirst()
            dirsVisited++
            val children = curDir.listFiles()
                ?.sortedWith(compareBy({ it.isDirectory }, { it.name.lowercase() }))
                ?: continue

            for (child in children) {
                if (isCancelled() || System.currentTimeMillis() >= deadlineMs) {
                    timedOut = true
                    break
                }
                if (isSymlinkSafe(child)) continue
                val rel = try {
                    child.relativeTo(workspaceRoot).path.replace('\\', '/')
                } catch (_: Exception) {
                    child.name
                }
                if (child.isDirectory) {
                    if (child.name.contains(matchNeedle, ignoreCase = true) && fileNameHits.size < maxHits) {
                        fileNameHits.add("[dir] $rel/")
                    }
                    if (depth < maxDepth && shouldEnterDirectory(workspaceRoot, child) && dirsVisited + queue.size < 400) {
                        queue.addLast(child to (depth + 1))
                    }
                } else if (child.isFile) {
                    if ((child.name.contains(matchNeedle, ignoreCase = true) || rel.contains(matchNeedle, ignoreCase = true)) &&
                        fileNameHits.size < maxHits
                    ) {
                        fileNameHits.add("[file] $rel (${child.length()} B)")
                    }
                    if (candidateTextFiles.size < maxFilesScanned &&
                        !child.name.startsWith(".") &&
                        child.length() in 1L..(512L * 1024L)
                    ) {
                        candidateTextFiles.add(child)
                    }
                }
            }
            if (fileNameHits.size >= maxHits) break
        }

        // Scan text contents of collected files (root-level files first due to BFS!)
        var scanned = 0
        for (f in candidateTextFiles) {
            if (fileNameHits.size + contentHits.size >= maxHits || scanned >= maxFilesScanned) break
            if (isCancelled() || System.currentTimeMillis() >= deadlineMs) {
                timedOut = true
                break
            }
            if (isLikelyBinaryFile(f)) continue
            scanned++
            val rel = try { f.relativeTo(workspaceRoot).path.replace('\\', '/') } catch (_: Exception) { f.name }
            try {
                f.useLines(Charsets.UTF_8) { seq ->
                    var lineNo = 0
                    for (line in seq) {
                        lineNo++
                        if (line.contains(matchNeedle, ignoreCase = true)) {
                            contentHits.add("$rel:$lineNo: ${line.trim().take(140)}")
                            if (fileNameHits.size + contentHits.size >= maxHits) break
                        }
                    }
                }
            } catch (_: Exception) {}
        }

        val combined = buildList {
            addAll(fileNameHits)
            addAll(contentHits)
        }.take(maxHits)

        if (combined.isEmpty()) {
            val suffix = if (timedOut) " (search stopped at fast time budget after scanning $scanned files)" else ""
            return true to "No matches for \"$q\"$suffix."
        }
        return true to combined.joinToString("\n")
    }
}
