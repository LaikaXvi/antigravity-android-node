package com.laikaxvi.antigravitynode

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.net.wifi.WifiManager
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import java.net.Inet4Address
import java.net.NetworkInterface
import java.security.SecureRandom
import android.util.Base64

class NodeForegroundService : Service() {

    companion object {
        const val PORT = 8766
        const val CHANNEL_ID = "antigravity_node_channel"
        const val NOTIFICATION_ID = 1001
        const val ACTION_STOP = "com.laikaxvi.antigravitynode.STOP"
        private const val PREFS = "antigravity_node_prefs"
        private const val KEY_TOKEN = "bearer_token"
        private const val KEY_SKIP_PERMS = "skip_permissions"

        @Volatile var isRunning = false
            private set

        @Volatile var currentTunnelUrl: String? = null
            private set

        fun currentEndpoint(): String {
            val tunnel = currentTunnelUrl
            return if (!tunnel.isNullOrBlank()) "$tunnel/chat" else "http://${getLanIp()}:$PORT/chat"
        }

        fun getSkipPermissions(context: Context): Boolean {
            return context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                .getBoolean(KEY_SKIP_PERMS, true)
        }

        fun setSkipPermissions(context: Context, enabled: Boolean) {
            context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                .edit().putBoolean(KEY_SKIP_PERMS, enabled).apply()
        }

        fun getOrCreateToken(context: Context): String {
            val prefs = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            val existing = prefs.getString(KEY_TOKEN, null)
            if (!existing.isNullOrBlank()) return existing
            val bytes = ByteArray(24)
            SecureRandom().nextBytes(bytes)
            val generated = Base64.encodeToString(bytes, Base64.URL_SAFE or Base64.NO_WRAP or Base64.NO_PADDING)
            prefs.edit().putString(KEY_TOKEN, generated).apply()
            return generated
        }

        fun getLanIp(): String {
            try {
                val interfaces = NetworkInterface.getNetworkInterfaces()
                while (interfaces.hasMoreElements()) {
                    val iface = interfaces.nextElement()
                    if (!iface.isUp || iface.isLoopback) continue
                    val addrs = iface.inetAddresses
                    while (addrs.hasMoreElements()) {
                        val addr = addrs.nextElement()
                        if (addr is Inet4Address && !addr.isLoopbackAddress) {
                            return addr.hostAddress ?: "127.0.0.1"
                        }
                    }
                }
            } catch (_: Exception) {}
            return "127.0.0.1"
        }
    }

    private var wakeLock: PowerManager.WakeLock? = null
    private var wifiLock: WifiManager.WifiLock? = null
    private var server: BridgeHttpServer? = null
    private lateinit var agyManager: AgyProcessManager
    private lateinit var tunnelManager: CloudflareTunnelManager

    override fun onCreate() {
        super.onCreate()
        agyManager = AgyProcessManager(this)
        tunnelManager = CloudflareTunnelManager(this)
        createNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopSelf()
            return START_NOT_STICKY
        }

        startForeground(NOTIFICATION_ID, buildNotification())
        acquireLocks()

        if (server == null) {
            val token = getOrCreateToken(this)
            server = BridgeHttpServer(PORT, token, agyManager).also { it.start() }
            isRunning = true
            NodeLog.add("Local bridge listening on 127.0.0.1:$PORT")
            tunnelManager.start(PORT) { url ->
                currentTunnelUrl = url
                val nm = getSystemService(NotificationManager::class.java)
                nm.notify(NOTIFICATION_ID, buildNotification())
            }
        }
        return START_STICKY
    }

    override fun onDestroy() {
        isRunning = false
        currentTunnelUrl = null
        tunnelManager.stop()
        server?.stop()
        server = null
        releaseLocks()
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun acquireLocks() {
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        if (wakeLock == null) {
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "AntigravityNode::ServerLock").apply {
                acquire()
            }
        }
        val wm = applicationContext.getSystemService(Context.WIFI_SERVICE) as WifiManager
        if (wifiLock == null) {
            @Suppress("DEPRECATION")
            val mode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                WifiManager.WIFI_MODE_FULL_LOW_LATENCY
            } else {
                WifiManager.WIFI_MODE_FULL_HIGH_PERF
            }
            wifiLock = wm.createWifiLock(mode, "AntigravityNode::WifiLock").apply {
                acquire()
            }
        }
    }

    private fun releaseLocks() {
        try { wakeLock?.takeIf { it.isHeld }?.release() } catch (_: Exception) {}
        try { wifiLock?.takeIf { it.isHeld }?.release() } catch (_: Exception) {}
        wakeLock = null
        wifiLock = null
    }

    private fun createNotificationChannel() {
        val channel = NotificationChannel(
            CHANNEL_ID,
            "Antigravity Server Node",
            NotificationManager.IMPORTANCE_LOW
        )
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(channel)
    }

    private fun buildNotification(): Notification {
        val openIntent = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("Antigravity Node Running")
            .setContentText(currentEndpoint())
            .setSmallIcon(android.R.drawable.stat_notify_sync)
            .setOngoing(true)
            .setContentIntent(openIntent)
            .build()
    }
}
