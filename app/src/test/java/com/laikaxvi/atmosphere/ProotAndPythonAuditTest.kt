package com.laikaxvi.atmosphere

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files
import java.nio.file.LinkOption
import java.nio.file.Paths

/**
 * Pure JVM tests auditing proot dynamic linker symlinks, symlink-preserving Arch rootfs promotion,
 * Bionic Python site-packages linkage, and zero-split-brain Python/pip/pacman wrapper generation.
 */
class ProotAndPythonAuditTest {

    @Test
    fun ensureMergedUsrLinkerSymlinksCreatesLibSymlinkWhenMissing() {
        val root = Files.createTempDirectory("proot-linker-1").toFile()
        val usrLib = File(root, "usr/lib").apply { mkdirs() }
        File(usrLib, "ld-linux-aarch64.so.1").writeBytes(byteArrayOf(0x7F, 'E'.code.toByte(), 'L'.code.toByte(), 'F'.code.toByte()))
        val usrBin = File(root, "usr/bin").apply { mkdirs() }
        File(usrBin, "bash").writeText("#!/bin/sh\n")

        assertTrue(ProotTerminalEmulator.ensureMergedUsrLinkerSymlinks(root))
        assertTrue(Files.isSymbolicLink(File(root, "lib").toPath()))
        assertEquals("usr/lib", Files.readSymbolicLink(File(root, "lib").toPath()).toString())
        assertTrue(Files.exists(File(root, "lib/ld-linux-aarch64.so.1").toPath()))
        assertTrue(Files.isSymbolicLink(File(root, "lib64").toPath()))
        assertTrue(Files.isSymbolicLink(File(root, "sbin").toPath()))
        assertTrue(Files.isSymbolicLink(File(root, "bin").toPath()))
    }

    @Test
    fun ensureMergedUsrLinkerSymlinksHealsRealNonEmptyLibDirectory() {
        val root = Files.createTempDirectory("proot-linker-2").toFile()
        val usrLib = File(root, "usr/lib").apply { mkdirs() }
        File(usrLib, "ld-linux-aarch64.so.1").writeBytes(byteArrayOf(0x7F, 'E'.code.toByte(), 'L'.code.toByte(), 'F'.code.toByte()))
        val libDir = File(root, "lib").apply { mkdirs() }
        File(libDir, "preexisting.so").writeText("keep")
        val usrBin = File(root, "usr/bin").apply { mkdirs() }
        File(usrBin, "bash").writeText("#!/bin/sh\n")
        val binDir = File(root, "bin").apply { mkdirs() }
        File(binDir, "custom").writeText("ok")

        assertTrue(ProotTerminalEmulator.ensureMergedUsrLinkerSymlinks(root))
        assertTrue(File(libDir, "preexisting.so").exists())
        val libLd = File(libDir, "ld-linux-aarch64.so.1").toPath()
        assertTrue(Files.isSymbolicLink(libLd))
        assertEquals("../usr/lib/ld-linux-aarch64.so.1", Files.readSymbolicLink(libLd).toString())
        assertTrue(Files.isSymbolicLink(File(binDir, "bash").toPath()))
        assertTrue(Files.isSymbolicLink(File(binDir, "sh").toPath()))
    }

    @Test
    fun promoteStagedRootfsPreservesInodeMountDirsAndDanglingSymlinks() {
        val tmp = Files.createTempDirectory("proot-promote").toFile()
        val rootfs = File(tmp, "root").apply { mkdirs() }
        val ws = File(rootfs, "workspace").apply { mkdirs() }
        val keepFile = File(ws, "keep.txt").apply { writeText("important") }
        File(rootfs, "usr/bin").mkdirs()
        File(rootfs, "usr/bin/old-shim").writeText("old")

        val stage = File(tmp, "stage").apply { mkdirs() }
        File(stage, "usr/lib").mkdirs()
        File(stage, "usr/lib/ld-linux-aarch64.so.1").writeBytes(byteArrayOf(0x7F, 'E'.code.toByte(), 'L'.code.toByte(), 'F'.code.toByte()))
        val pacmanFile = File(stage, "usr/bin").apply { mkdirs() }.let { File(it, "pacman") }
        pacmanFile.writeText("elf")
        pacmanFile.setExecutable(true, false)
        File(stage, "usr/bin/bash").writeText("bash")
        // Relative symlink like Arch's /lib -> usr/lib
        Files.createSymbolicLink(File(stage, "lib").toPath(), Paths.get("usr/lib"))
        // Dangling on host (valid inside proot): /etc/mtab -> /proc/self/mounts
        File(stage, "etc").mkdirs()
        Files.createSymbolicLink(File(stage, "etc/mtab").toPath(), Paths.get("/proc/mounts-nonexistent-host"))

        val inodeBefore = Files.getAttribute(rootfs.toPath(), "unix:ino", LinkOption.NOFOLLOW_LINKS)
        ProotTerminalEmulator.promoteStagedRootfs(stage, rootfs)
        val inodeAfter = Files.getAttribute(rootfs.toPath(), "unix:ino", LinkOption.NOFOLLOW_LINKS)

        assertEquals(inodeBefore, inodeAfter)
        assertTrue(keepFile.exists())
        assertEquals("important", keepFile.readText())
        assertFalse(File(rootfs, "usr/bin/old-shim").exists())
        assertTrue(File(rootfs, "usr/bin/pacman").canExecute())
        assertTrue(Files.isSymbolicLink(File(rootfs, "lib").toPath()))
        assertEquals("usr/lib", Files.readSymbolicLink(File(rootfs, "lib").toPath()).toString())
        assertTrue(Files.isSymbolicLink(File(rootfs, "etc/mtab").toPath()))
        assertEquals("/proc/mounts-nonexistent-host", Files.readSymbolicLink(File(rootfs, "etc/mtab").toPath()).toString())
        assertFalse(stage.exists())
    }

    @Test
    fun ensureStdlibSiteLinkCreatesRelativeSymlinkAndMigratesLegacyDir() {
        val pyHome = Files.createTempDirectory("py-home").toFile()
        val site = File(pyHome, "site-packages").apply { mkdirs() }
        val legacySite = File(pyHome, "lib/python3.14/site-packages").apply { mkdirs() }
        File(legacySite, "pkg_a.py").writeText("VALUE = 42\n")
        File(site, "certifi.py").writeText("# certifi\n")

        assertTrue(PythonRuntimeManager.ensureStdlibSiteLink(pyHome, site))
        val stdlibSitePath = File(pyHome, "lib/python3.14/site-packages").toPath()
        assertTrue(Files.isSymbolicLink(stdlibSitePath))
        assertEquals("../../site-packages", Files.readSymbolicLink(stdlibSitePath).toString())
        assertEquals("VALUE = 42\n", File(site, "pkg_a.py").readText())
        assertTrue(File(site, "certifi.py").exists())
        assertEquals(site.canonicalPath, stdlibSitePath.toFile().canonicalPath)
    }

    @Test
    fun wrappersEliminatePipTargetAndUnifyPythonPipPacmanSyntaxValid() {
        val scripts = ProotTerminalEmulator.buildPythonAndPipWrappers(
            nativeAbs = "/data/app/lib/arm64",
            pyHomeAbs = "/data/user/0/com.laikaxvi.atmosphere/files/python",
            pySiteAbs = "/data/user/0/com.laikaxvi.atmosphere/files/python/site-packages",
            pyCaAbs = "/data/user/0/com.laikaxvi.atmosphere/files/python/cacert.pem"
        )
        assertEquals(setOf("agy-python3", "python3", "pip", "pacman"), scripts.keys)

        val agyPy = scripts["agy-python3"]!!
        assertTrue(agyPy.contains("unset PIP_TARGET"))
        assertTrue(agyPy.contains("PIP_CACHE_DIR="))
        assertTrue(agyPy.contains("libpy3.so"))
        assertFalse(agyPy.contains("export PIP_TARGET="))

        val py3 = scripts["python3"]!!
        assertTrue(py3.contains("import ssl, pip"))
        assertTrue(py3.contains("zz_agy_fallback.pth"))
        assertTrue(py3.contains("exec /usr/local/bin/agy-python3"))

        val pip = scripts["pip"]!!
        assertTrue(pip.contains("import ssl, pip"))
        assertTrue(pip.contains("--bootstrap-arch-python"))
        assertTrue(pip.contains("\"\$pyHomeAbs\"") || pip.contains("/files/python/bin"))
        assertTrue(pip.contains("/files/python/site-packages/bin"))

        val pac = scripts["pacman"]!!
        assertTrue(pac.contains("/var/lib/pacman/db.lck"))
        assertTrue(pac.contains("/var/lib/pacman/sync/core.db"))
        assertTrue(pac.contains("exec /usr/bin/pacman"))

        // Verify valid POSIX shell syntax for every generated wrapper via `/bin/sh -n` if available
        if (File("/bin/sh").exists()) {
            val dir = Files.createTempDirectory("wrapper-sh-check").toFile()
            for ((name, body) in scripts) {
                val f = File(dir, name).apply { writeText(body) }
                val p = ProcessBuilder("/bin/sh", "-n", f.absolutePath).redirectErrorStream(true).start()
                val out = p.inputStream.bufferedReader().readText()
                assertEquals("sh -n failed for $name: $out", 0, p.waitFor())
            }
        }

        // Verify valid Python 3 syntax for UNIFIED_PKG_PY via py_compile if python3 is available
        if (File("/usr/bin/python3").exists()) {
            val pyFile = Files.createTempFile("pkg_manager", ".py").toFile()
            pyFile.writeText(ProotTerminalEmulator.UNIFIED_PKG_PY, Charsets.UTF_8)
            val p = ProcessBuilder("/usr/bin/python3", "-m", "py_compile", pyFile.absolutePath)
                .redirectErrorStream(true)
                .start()
            val out = p.inputStream.bufferedReader().readText()
            assertEquals("py_compile failed for UNIFIED_PKG_PY: $out", 0, p.waitFor())
        }
    }
}
