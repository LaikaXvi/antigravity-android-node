package com.laikaxvi.antigravitynode

import android.content.Context
import java.io.File
import java.io.FileOutputStream
import java.util.zip.ZipInputStream

/**
 * Extracts the bundled Python 3.14 stdlib + pip + CA certs from assets/python-stdlib.zip
 * into filesDir/python on first launch (or APK version upgrade).
 * Native binaries (libpy3.so, libpython3.14.so, dynloads) stay in nativeLibraryDir.
 */
class PythonRuntimeManager(private val context: Context) {

    val pythonHome: File = File(context.filesDir, "python").apply { mkdirs() }
    val sitePackages: File = File(pythonHome, "site-packages").apply { mkdirs() }
    val dynloadDir: File = File(pythonHome, "lib/python3.14/lib-dynload")
    val caCertFile: File = File(pythonHome, "cacert.pem")
    val pythonBin: File
        get() = File(context.applicationInfo.nativeLibraryDir, "libpy3.so")

    private val markerFile: File = File(pythonHome, ".extracted_version")

    fun ensureExtracted() {
        val currentVersion = try {
            context.packageManager.getPackageInfo(context.packageName, 0).versionName ?: "1"
        } catch (_: Exception) {
            "1"
        }

        val nativeStamp = File(context.applicationInfo.nativeLibraryDir).name
        val expectedMarker = "$currentVersion:$nativeStamp"
        val needsExtract = !markerFile.exists() || markerFile.readText().trim() != expectedMarker
        if (!needsExtract) {
            syncDynloadSymlinks()
            return
        }

        try {
            val assetsList = context.assets.list("") ?: emptyArray()
            if (!assetsList.contains("python-stdlib.zip")) {
                NodeLog.add("[python] python-stdlib.zip not present in APK assets.")
                return
            }

            NodeLog.add("[python] Extracting Python 3.14 stdlib + pip…")
            context.assets.open("python-stdlib.zip").use { raw ->
                ZipInputStream(raw).use { zis ->
                    val buf = ByteArray(16384)
                    while (true) {
                        val entry = zis.nextEntry ?: break
                        val outFile = File(pythonHome, entry.name)
                        if (!outFile.canonicalPath.startsWith(pythonHome.canonicalPath)) {
                            zis.closeEntry()
                            continue
                        }
                        if (entry.isDirectory) {
                            outFile.mkdirs()
                        } else {
                            outFile.parentFile?.mkdirs()
                            FileOutputStream(outFile).use { fos ->
                                while (true) {
                                    val n = zis.read(buf)
                                    if (n <= 0) break
                                    fos.write(buf, 0, n)
                                }
                            }
                        }
                        zis.closeEntry()
                    }
                }
            }
            sitePackages.mkdirs()
            syncDynloadSymlinks()
            markerFile.writeText(expectedMarker)
            NodeLog.add("[python] Python 3.14 ready at ${pythonBin.absolutePath}")
        } catch (e: Exception) {
            NodeLog.add("[python] Extraction warning: ${e.message}")
        }
    }

    private fun syncDynloadSymlinks() {
        val nativeDir = File(context.applicationInfo.nativeLibraryDir)
        val mods = nativeDir.listFiles { _, name -> name.startsWith("libpymod_") && name.endsWith(".so") } ?: return
        if (mods.isEmpty()) return
        dynloadDir.mkdirs()
        for (mod in mods) {
            val origName = mod.name.removePrefix("libpymod_")
            val link = File(dynloadDir, origName)
            try {
                try { android.system.Os.remove(link.absolutePath) } catch (_: Exception) {}
                try { link.delete() } catch (_: Exception) {}
                android.system.Os.symlink(mod.absolutePath, link.absolutePath)
            } catch (_: Exception) {
            }
        }
    }

    fun applyEnv(env: MutableMap<String, String>) {
        val nativeDir = context.applicationInfo.nativeLibraryDir
        env["PYTHON_BIN"] = pythonBin.absolutePath
        env["PYTHONHOME"] = pythonHome.absolutePath
        env["PYTHONPATH"] = listOf(
            sitePackages.absolutePath,
            File(pythonHome, "lib/python3.14").absolutePath,
            dynloadDir.absolutePath,
            nativeDir
        ).joinToString(":")
        env["PYTHON_SITE"] = sitePackages.absolutePath
        env["PIP_TARGET"] = sitePackages.absolutePath
        env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
        val existingLd = env["LD_LIBRARY_PATH"]
            ?.split(':')
            ?.filter { it.isNotBlank() && it != "/system/lib64" && it != "/vendor/lib64" && it != "/usr/lib" }
            .orEmpty()
        env["LD_LIBRARY_PATH"] = (listOf(nativeDir) + existingLd).distinct().joinToString(":")
        if (caCertFile.exists()) {
            env["SSL_CERT_FILE"] = caCertFile.absolutePath
            env["REQUESTS_CA_BUNDLE"] = caCertFile.absolutePath
            env["CURL_CA_BUNDLE"] = caCertFile.absolutePath
        }
    }
}
