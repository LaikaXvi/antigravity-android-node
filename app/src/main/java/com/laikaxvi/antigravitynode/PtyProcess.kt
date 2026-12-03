package com.laikaxvi.antigravitynode

import android.os.ParcelFileDescriptor
import java.io.FileInputStream
import java.io.FileOutputStream

class PtyProcess private constructor(
    private val pfd: ParcelFileDescriptor,
    val pid: Int
) {
    val inputStream = FileInputStream(pfd.fileDescriptor)
    val outputStream = FileOutputStream(pfd.fileDescriptor)

    fun waitFor(): Int = nativeWaitPid(pid)

    fun destroy() {
        nativeKill(pid)
        try { pfd.close() } catch (_: Exception) {}
    }

    companion object {
        init {
            System.loadLibrary("ptyhelper")
        }

        fun spawn(cmdPath: String, args: Array<String>, envp: Array<String>, cwd: String): PtyProcess? {
            val pair = nativeSpawnPty(cmdPath, args, envp, cwd) ?: return null
            val pfd = ParcelFileDescriptor.adoptFd(pair[0])
            return PtyProcess(pfd, pair[1])
        }

        @JvmStatic
        private external fun nativeSpawnPty(
            cmdPath: String,
            args: Array<String>,
            envp: Array<String>,
            cwdPath: String
        ): IntArray?

        @JvmStatic
        private external fun nativeWaitPid(pid: Int): Int

        @JvmStatic
        private external fun nativeKill(pid: Int)
    }
}
