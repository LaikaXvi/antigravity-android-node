package com.laikaxvi.atmosphere

import android.database.Cursor
import android.database.MatrixCursor
import android.os.CancellationSignal
import android.os.ParcelFileDescriptor
import android.provider.DocumentsContract.Document
import android.provider.DocumentsContract.Root
import android.provider.DocumentsProvider
import android.webkit.MimeTypeMap
import java.io.File
import java.io.FileNotFoundException
import java.util.Locale

/**
 * Exposes Atmosphere's private workspace (`files/workspace`) through Android's Storage Access
 * Framework (SAF), so external file managers (Files, Solid Explorer, MiXplorer, etc.) and Android's
 * system file picker can browse, copy into, download from, rename, create folders in, and delete
 * workspace files directly.
 */
class WorkspaceDocumentsProvider : DocumentsProvider() {

    companion object {
        const val ROOT_ID = "atmosphere_workspace"
        const val ROOT_DOC_ID = "workspace:"

        private val DEFAULT_ROOT_PROJECTION = arrayOf(
            Root.COLUMN_ROOT_ID,
            Root.COLUMN_MIME_TYPES,
            Root.COLUMN_FLAGS,
            Root.COLUMN_ICON,
            Root.COLUMN_TITLE,
            Root.COLUMN_SUMMARY,
            Root.COLUMN_DOCUMENT_ID,
            Root.COLUMN_AVAILABLE_BYTES
        )

        private val DEFAULT_DOCUMENT_PROJECTION = arrayOf(
            Document.COLUMN_DOCUMENT_ID,
            Document.COLUMN_MIME_TYPE,
            Document.COLUMN_DISPLAY_NAME,
            Document.COLUMN_LAST_MODIFIED,
            Document.COLUMN_FLAGS,
            Document.COLUMN_SIZE
        )

        /** Resolves a documentId (`workspace:` or `workspace:rel/path`) safely inside [rootDir]. */
        internal fun resolveDocFile(rootDir: File, documentId: String): File {
            val root = rootDir.canonicalFile
            if (!root.exists()) root.mkdirs()
            val rel = documentId.removePrefix(ROOT_DOC_ID).trimStart('/')
            if (rel.isEmpty()) return root
            val target = File(root, rel).canonicalFile
            if (target != root && !target.path.startsWith(root.path + File.separator)) {
                throw FileNotFoundException("Invalid workspace path: $documentId")
            }
            return target
        }

        internal fun docIdFor(rootDir: File, file: File): String {
            val root = rootDir.canonicalFile
            val canon = file.canonicalFile
            if (canon == root) return ROOT_DOC_ID
            val rel = canon.relativeTo(root).path.replace(File.separatorChar, '/')
            return "$ROOT_DOC_ID$rel"
        }

        internal fun guessMimeType(file: File): String {
            if (file.isDirectory) return Document.MIME_TYPE_DIR
            val ext = file.extension.lowercase(Locale.US)
            if (ext.isNotEmpty()) {
                MimeTypeMap.getSingleton()?.getMimeTypeFromExtension(ext)?.let { return it }
                when (ext) {
                    "wav" -> return "audio/wav"
                    "mp3" -> return "audio/mpeg"
                    "m4a" -> return "audio/mp4"
                    "ogg", "oga", "opus" -> return "audio/ogg"
                    "flac" -> return "audio/flac"
                    "aac" -> return "audio/aac"
                    "mp4" -> return "video/mp4"
                    "webm" -> return "video/webm"
                    "png" -> return "image/png"
                    "jpg", "jpeg" -> return "image/jpeg"
                    "webp" -> return "image/webp"
                    "md", "kt", "py", "js", "ts", "sh", "txt", "log" -> return "text/plain"
                    "json" -> return "application/json"
                }
            }
            return "application/octet-stream"
        }
    }

    private fun workspaceRoot(): File {
        val ctx = context ?: throw FileNotFoundException("Provider context unavailable")
        return File(ctx.filesDir, "workspace").apply { mkdirs() }
    }

    override fun onCreate(): Boolean = true

    override fun queryRoots(projection: Array<out String>?): Cursor {
        val result = MatrixCursor(projection ?: DEFAULT_ROOT_PROJECTION)
        val root = workspaceRoot()
        val row = result.newRow()
        row.add(Root.COLUMN_ROOT_ID, ROOT_ID)
        row.add(Root.COLUMN_DOCUMENT_ID, ROOT_DOC_ID)
        row.add(Root.COLUMN_TITLE, "Atmosphere Workspace")
        row.add(Root.COLUMN_SUMMARY, "Agent files, uploads, voice clips & outputs")
        row.add(
            Root.COLUMN_FLAGS,
            Root.FLAG_LOCAL_ONLY or Root.FLAG_SUPPORTS_CREATE or Root.FLAG_SUPPORTS_IS_CHILD
        )
        row.add(Root.COLUMN_MIME_TYPES, "*/*")
        row.add(Root.COLUMN_AVAILABLE_BYTES, root.usableSpace)
        val iconRes = context?.applicationInfo?.icon?.takeIf { it != 0 } ?: android.R.drawable.sym_def_app_icon
        row.add(Root.COLUMN_ICON, iconRes)
        return result
    }

    override fun getDocumentType(documentId: String): String {
        val root = workspaceRoot()
        val file = resolveDocFile(root, documentId)
        if (!file.exists()) throw FileNotFoundException("Not found: $documentId")
        return guessMimeType(file)
    }

    override fun isChildDocument(parentDocumentId: String?, documentId: String?): Boolean {
        if (parentDocumentId.isNullOrBlank() || documentId.isNullOrBlank()) return false
        return try {
            val root = workspaceRoot()
            val parent = resolveDocFile(root, parentDocumentId)
            val child = resolveDocFile(root, documentId)
            child.path.startsWith(parent.path + File.separator)
        } catch (_: Exception) {
            false
        }
    }

    override fun queryDocument(documentId: String, projection: Array<out String>?): Cursor {
        val result = MatrixCursor(projection ?: DEFAULT_DOCUMENT_PROJECTION)
        val root = workspaceRoot()
        val file = resolveDocFile(root, documentId)
        if (!file.exists()) throw FileNotFoundException("Not found: $documentId")
        includeFile(result, root, file)
        return result
    }

    override fun queryChildDocuments(
        parentDocumentId: String,
        projection: Array<out String>?,
        sortOrder: String?
    ): Cursor {
        val result = MatrixCursor(projection ?: DEFAULT_DOCUMENT_PROJECTION)
        val root = workspaceRoot()
        val parent = resolveDocFile(root, parentDocumentId)
        if (!parent.exists() || !parent.isDirectory) {
            throw FileNotFoundException("Directory not found: $parentDocumentId")
        }
        val children = parent.listFiles().orEmpty()
            .sortedWith(compareBy<File>({ !it.isDirectory }, { it.name.lowercase(Locale.US) }))
        for (child in children) {
            includeFile(result, root, child)
        }
        return result
    }

    override fun openDocument(
        documentId: String,
        mode: String,
        signal: CancellationSignal?
    ): ParcelFileDescriptor {
        val root = workspaceRoot()
        val file = resolveDocFile(root, documentId)
        val isWrite = mode.contains('w')
        if (isWrite) {
            file.parentFile?.mkdirs()
            if (!file.exists()) file.createNewFile()
        } else if (!file.exists() || !file.isFile) {
            throw FileNotFoundException("File not found: $documentId")
        }
        return ParcelFileDescriptor.open(file, ParcelFileDescriptor.parseMode(mode))
    }

    override fun createDocument(
        parentDocumentId: String,
        mimeType: String,
        displayName: String
    ): String {
        val root = workspaceRoot()
        val parent = resolveDocFile(root, parentDocumentId)
        if (!parent.exists() || !parent.isDirectory) {
            throw FileNotFoundException("Parent directory not found: $parentDocumentId")
        }
        val safeName = displayName.trim().replace('/', '_').replace('\\', '_').ifBlank { "untitled" }
        var target = File(parent, safeName)
        if (target.exists()) {
            val dot = safeName.lastIndexOf('.')
            val stem = if (dot > 0 && mimeType != Document.MIME_TYPE_DIR) safeName.substring(0, dot) else safeName
            val ext = if (dot > 0 && mimeType != Document.MIME_TYPE_DIR) safeName.substring(dot) else ""
            var n = 2
            while (target.exists() && n < 1000) {
                target = File(parent, "$stem ($n)$ext")
                n++
            }
        }
        val ok = if (mimeType == Document.MIME_TYPE_DIR) {
            target.mkdirs()
        } else {
            target.createNewFile()
        }
        if (!ok && !target.exists()) {
            throw FileNotFoundException("Failed to create ${target.name}")
        }
        notifyChildChange(parentDocumentId)
        return docIdFor(root, target)
    }

    override fun renameDocument(documentId: String, displayName: String): String {
        val root = workspaceRoot()
        val src = resolveDocFile(root, documentId)
        if (src == root || !src.exists()) throw FileNotFoundException("Cannot rename: $documentId")
        val safeName = displayName.trim().replace('/', '_').replace('\\', '_')
        if (safeName.isBlank()) throw FileNotFoundException("Invalid target name")
        val dst = File(src.parentFile ?: root, safeName)
        if (!src.renameTo(dst)) throw FileNotFoundException("Rename failed: ${src.name} -> $safeName")
        val parentId = docIdFor(root, src.parentFile ?: root)
        notifyChildChange(parentId)
        return docIdFor(root, dst)
    }

    override fun deleteDocument(documentId: String) {
        val root = workspaceRoot()
        val target = resolveDocFile(root, documentId)
        if (target == root || !target.exists()) throw FileNotFoundException("Cannot delete: $documentId")
        val parentId = docIdFor(root, target.parentFile ?: root)
        val deleted = if (target.isDirectory) target.deleteRecursively() else target.delete()
        if (!deleted) throw FileNotFoundException("Failed to delete: $documentId")
        notifyChildChange(parentId)
    }

    private fun notifyChildChange(parentDocumentId: String) {
        try {
            val ctx = context ?: return
            val authority = "${ctx.packageName}.documents"
            val uri = android.provider.DocumentsContract.buildChildDocumentsUri(authority, parentDocumentId)
            ctx.contentResolver.notifyChange(uri, null, false)
        } catch (_: Exception) { }
    }

    private fun includeFile(result: MatrixCursor, root: File, file: File) {
        val isRoot = file.canonicalFile == root.canonicalFile
        var flags = 0
        if (file.isDirectory) {
            if (file.canWrite()) {
                flags = flags or Document.FLAG_DIR_SUPPORTS_CREATE
            }
        } else if (file.canWrite()) {
            flags = flags or Document.FLAG_SUPPORTS_WRITE
        }
        if (!isRoot && file.parentFile?.canWrite() == true) {
            flags = flags or Document.FLAG_SUPPORTS_DELETE or Document.FLAG_SUPPORTS_RENAME
        }
        val row = result.newRow()
        row.add(Document.COLUMN_DOCUMENT_ID, docIdFor(root, file))
        row.add(Document.COLUMN_DISPLAY_NAME, if (isRoot) "Atmosphere Workspace" else file.name)
        row.add(Document.COLUMN_SIZE, if (file.isDirectory) 0L else file.length())
        row.add(Document.COLUMN_MIME_TYPE, guessMimeType(file))
        row.add(Document.COLUMN_LAST_MODIFIED, file.lastModified())
        row.add(Document.COLUMN_FLAGS, flags)
    }
}
