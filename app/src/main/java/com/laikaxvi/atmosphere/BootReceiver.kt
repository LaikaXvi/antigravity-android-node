package com.laikaxvi.atmosphere

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import androidx.core.content.ContextCompat

class BootReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        val action = intent.action ?: return
        if (shouldAutoStartService(action)) {
            try {
                NodeLog.add("[boot] Starting NodeForegroundService on $action")
                NodeForegroundService.markStartRequested()
                ContextCompat.startForegroundService(
                    context,
                    Intent(context, NodeForegroundService::class.java)
                )
            } catch (e: Exception) {
                NodeLog.add("[boot] Auto-start warning ($action): ${e.message}")
            }
        }
    }

    companion object {
        fun shouldAutoStartService(action: String?): Boolean =
            action == Intent.ACTION_BOOT_COMPLETED ||
                action == Intent.ACTION_MY_PACKAGE_REPLACED
    }
}
