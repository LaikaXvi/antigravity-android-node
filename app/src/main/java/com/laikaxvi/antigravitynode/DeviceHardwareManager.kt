package com.laikaxvi.antigravitynode

import android.app.ActivityManager
import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import androidx.core.app.NotificationCompat
import org.json.JSONObject
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

class DeviceHardwareManager(private val context: Context) {

    companion object {
        private const val AGENT_CHANNEL_ID = "antigravity_agent_alerts"
        private val notifIdCounter = AtomicInteger(2000)
    }

    private val mainHandler = Handler(Looper.getMainLooper())

    init {
        val nm = context.getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(
            NotificationChannel(
                AGENT_CHANNEL_ID,
                "Antigravity Agent Notifications",
                NotificationManager.IMPORTANCE_DEFAULT
            )
        )
    }

    fun getTelemetry(): JSONObject {
        val batIntent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val level = batIntent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = batIntent?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
        val pct = if (level >= 0 && scale > 0) (level * 100) / scale else -1
        val status = batIntent?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1
        val charging = status == BatteryManager.BATTERY_STATUS_CHARGING ||
            status == BatteryManager.BATTERY_STATUS_FULL
        val tempTenths = batIntent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0
        val tempC = tempTenths / 10.0

        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val mi = ActivityManager.MemoryInfo()
        am.getMemoryInfo(mi)
        val totalMb = mi.totalMem / (1024 * 1024)
        val availMb = mi.availMem / (1024 * 1024)
        val usedMb = (totalMb - availMb).coerceAtLeast(0)

        val pm = context.getSystemService(Context.POWER_SERVICE) as PowerManager
        val ignoringBatteryOpt = pm.isIgnoringBatteryOptimizations(context.packageName)

        return JSONObject().apply {
            put("ok", true)
            put("model", "${Build.MANUFACTURER} ${Build.MODEL}")
            put("androidVersion", Build.VERSION.RELEASE)
            put("sdkInt", Build.VERSION.SDK_INT)
            put("batteryPct", pct)
            put("charging", charging)
            put("tempC", tempC)
            put("ramUsedMb", usedMb)
            put("ramTotalMb", totalMb)
            put("uptimeSec", SystemClock.elapsedRealtime() / 1000)
            put("ignoringBatteryOpt", ignoringBatteryOpt)
            put("endpoint", NodeForegroundService.currentEndpoint())
            put("running", NodeForegroundService.isRunning)
        }
    }

    fun sendNotification(title: String, body: String): Int {
        val id = notifIdCounter.incrementAndGet()
        val notif = NotificationCompat.Builder(context, AGENT_CHANNEL_ID)
            .setContentTitle(title.ifBlank { "Antigravity Agent" })
            .setContentText(body)
            .setStyle(NotificationCompat.BigTextStyle().bigText(body))
            .setSmallIcon(android.R.drawable.ic_dialog_info)
            .setAutoCancel(true)
            .build()
        val nm = context.getSystemService(NotificationManager::class.java)
        nm.notify(id, notif)
        return id
    }

    fun getClipboard(): String {
        var result = ""
        val latch = CountDownLatch(1)
        mainHandler.post {
            try {
                val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                val clip = cm.primaryClip
                if (clip != null && clip.itemCount > 0) {
                    result = clip.getItemAt(0).coerceToText(context)?.toString() ?: ""
                }
            } catch (_: Exception) {
            } finally {
                latch.countDown()
            }
        }
        latch.await(2, TimeUnit.SECONDS)
        return result
    }

    fun setClipboard(text: String): Boolean {
        var ok = false
        val latch = CountDownLatch(1)
        mainHandler.post {
            try {
                val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                cm.setPrimaryClip(ClipData.newPlainText("Antigravity Agent", text))
                ok = true
            } catch (_: Exception) {
            } finally {
                latch.countDown()
            }
        }
        latch.await(2, TimeUnit.SECONDS)
        return ok
    }
}
