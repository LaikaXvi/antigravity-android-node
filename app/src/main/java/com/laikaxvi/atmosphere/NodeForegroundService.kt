package com.laikaxvi.atmosphere

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.ConnectivityManager
import android.net.LinkProperties
import android.net.Network
import android.net.wifi.WifiManager
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.util.Base64
import androidx.core.app.NotificationCompat
import java.net.Inet4Address
import java.net.NetworkInterface
import java.security.SecureRandom

class NodeForegroundService : Service() {

    data class LiveRuntime(
        val agy: AgyProcessManager,
        val hardware: DeviceHardwareManager,
        val server: BridgeHttpServer
    )

    companion object {
        const val PORT = 8766
        const val CHANNEL_ID = "Atmosphere_node_channel"
        const val NOTIFICATION_ID = 1001
        const val ACTION_STOP = "com.laikaxvi.atmosphere.STOP"
        const val ACTION_RESTART_TUNNEL = "com.laikaxvi.atmosphere.RESTART_TUNNEL"

        private const val PREFS = "Atmosphere_node_prefs"
        private const val KEY_TOKEN = "bearer_token"
        private const val KEY_SKIP_PERMS = "skip_permissions"
        private const val KEY_CF_TOKEN = "cf_named_token"
        private const val KEY_CF_HOSTNAME = "cf_custom_hostname"
        private const val KEY_TARGET_MODE = "target_mode"
        private const val KEY_REMOTE_URL = "remote_endpoint_url"
        private const val KEY_REMOTE_TOKEN = "remote_bearer_token"
        private const val KEY_USE_NATIVE_UI = "use_native_ui"

        @Volatile var liveRuntime: LiveRuntime? = null
            private set

        @Volatile var isRunning = false
            private set

        @Volatile var currentTunnelUrl: String? = null
            private set

        @Volatile var tunnelStatus: String = "stopped"
            private set

        @Volatile var startRequestedAtMs: Long = 0L
            private set

        fun markStartRequested() {
            startRequestedAtMs = System.currentTimeMillis()
        }

        private val tunnelListeners = java.util.concurrent.CopyOnWriteArraySet<(String?, String) -> Unit>()

        fun addTunnelListener(listener: (String?, String) -> Unit) {
            tunnelListeners.add(listener)
        }

        fun removeTunnelListener(listener: (String?, String) -> Unit) {
            tunnelListeners.remove(listener)
        }

        fun isTunnelStarting(): Boolean {
            if (!currentTunnelUrl.isNullOrBlank()) return false
            if (tunnelStatus == "error") return false
            if (isRunning && tunnelStatus in setOf("starting", "refreshing", "verifying")) return true
            val sinceReq = System.currentTimeMillis() - startRequestedAtMs
            return sinceReq in 0..10_000L
        }

        private fun notifyTunnelChanged(url: String?, status: String) {
            currentTunnelUrl = url
            tunnelStatus = status
            for (l in tunnelListeners) {
                try { l(url, status) } catch (_: Exception) {}
            }
        }

        fun getUseNativeUi(context: Context): Boolean =
            context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                .getBoolean(KEY_USE_NATIVE_UI, true)

        fun setUseNativeUi(context: Context, enabled: Boolean) {
            context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                .edit().putBoolean(KEY_USE_NATIVE_UI, enabled).apply()
        }

        fun lanEndpoint(): String = "http://${getLanIp()}:$PORT/chat"

        fun reachableLanEndpoint(): String? {
            val ip = getLanIp()
            return if (ip.isNotBlank() && ip != "127.0.0.1") "http://$ip:$PORT/chat" else null
        }

        fun currentEndpoint(): String {
            val tunnel = currentTunnelUrl
            return if (!tunnel.isNullOrBlank()) "$tunnel/chat" else lanEndpoint()
        }

        /**
         * Returns (endpointUrl, bearerToken, isRemote) for the currently active chat node.
         */
        fun activeNodeInfo(context: Context): Triple<String, String, Boolean> {
            val mode = getTargetMode(context)
            val remoteEp = getRemoteEndpoint(context)
            val remoteTok = getRemoteToken(context)
            return if (mode == "remote" && remoteEp.isNotBlank()) {
                Triple(remoteEp, remoteTok, true)
            } else {
                Triple(currentEndpoint(), getOrCreateToken(context), false)
            }
        }

        fun getSkipPermissions(context: Context): Boolean =
            context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                .getBoolean(KEY_SKIP_PERMS, true)

        fun setSkipPermissions(context: Context, enabled: Boolean) {
            context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                .edit().putBoolean(KEY_SKIP_PERMS, enabled).apply()
        }

        fun getCloudflareToken(context: Context): String =
            context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                .getString(KEY_CF_TOKEN, "") ?: ""

        fun getCloudflareHostname(context: Context): String =
            context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                .getString(KEY_CF_HOSTNAME, "") ?: ""

        fun saveCloudflareConfig(context: Context, token: String, hostname: String) {
            context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                .edit()
                .putString(KEY_CF_TOKEN, token.trim())
                .putString(KEY_CF_HOSTNAME, hostname.trim())
                .apply()
        }

        fun getTargetMode(context: Context): String =
            context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                .getString(KEY_TARGET_MODE, "local") ?: "local"

        fun setTargetMode(context: Context, mode: String) {
            context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                .edit().putString(KEY_TARGET_MODE, mode).apply()
        }

        fun getRemoteEndpoint(context: Context): String =
            context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                .getString(KEY_REMOTE_URL, "") ?: ""

        fun getRemoteToken(context: Context): String =
            context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                .getString(KEY_REMOTE_TOKEN, "") ?: ""

        fun saveRemoteNode(context: Context, endpoint: String, token: String) {
            context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                .edit()
                .putString(KEY_REMOTE_URL, endpoint.trim())
                .putString(KEY_REMOTE_TOKEN, token.trim())
                .putString(KEY_TARGET_MODE, "remote")
                .apply()
        }

        fun getOrCreateToken(context: Context): String {
            val prefs = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            val existing = prefs.getString(KEY_TOKEN, null)
            if (!existing.isNullOrBlank()) return existing
            val bytes = ByteArray(24)
            SecureRandom().nextBytes(bytes)
            val generated = Base64.encodeToString(
                bytes,
                Base64.URL_SAFE or Base64.NO_WRAP or Base64.NO_PADDING
            )
            prefs.edit().putString(KEY_TOKEN, generated).apply()
            return generated
        }

        fun getLanIp(): String {
            var fallbackIp: String? = null
            try {
                val interfaces = NetworkInterface.getNetworkInterfaces()
                while (interfaces.hasMoreElements()) {
                    val iface = interfaces.nextElement()
                    if (!iface.isUp || iface.isLoopback) continue
                    val name = iface.name?.lowercase() ?: ""
                    if (name.startsWith("tun") || name.startsWith("ppp") || name.startsWith("dummy")) continue
                    val isPreferredLan =
                        name.startsWith("wlan") ||
                            name.startsWith("swlan") ||
                            name.startsWith("eth") ||
                            name.startsWith("ap") ||
                            name.startsWith("rndis") ||
                            name.startsWith("usb")
                    val addrs = iface.inetAddresses
                    while (addrs.hasMoreElements()) {
                        val addr = addrs.nextElement()
                        if (addr is Inet4Address && !addr.isLoopbackAddress) {
                            val ip = addr.hostAddress
                            if (!ip.isNullOrBlank()) {
                                if (isPreferredLan) return ip
                                if (fallbackIp == null && !name.startsWith("rmnet") && !name.startsWith("ccmni")) {
                                    fallbackIp = ip
                                }
                            }
                        }
                    }
                }
            } catch (_: Exception) {}
            return fallbackIp ?: "127.0.0.1"
        }
    }

    private var wakeLock: PowerManager.WakeLock? = null
    private var wifiLock: WifiManager.WifiLock? = null
    private var server: BridgeHttpServer? = null
    private var networkCallback: ConnectivityManager.NetworkCallback? = null
    @Volatile private var lastNetworkHandle: Long? = null
    private val beaconExecutor = java.util.concurrent.Executors.newSingleThreadScheduledExecutor()
    @Volatile private var beaconKeepaliveTask: java.util.concurrent.ScheduledFuture<*>? = null
    @Volatile private var beaconRetryTask: java.util.concurrent.ScheduledFuture<*>? = null
    @Volatile private var lastBeaconUrl: String? = null
    @Volatile private var lastBeaconSentAtMs: Long = 0L
    private lateinit var agyManager: AgyProcessManager
    private lateinit var tunnelManager: CloudflareTunnelManager
    private lateinit var hardwareManager: DeviceHardwareManager

    override fun onCreate() {
        super.onCreate()
        agyManager = AgyProcessManager(this)
        tunnelManager = CloudflareTunnelManager(this)
        hardwareManager = DeviceHardwareManager(this)
        createNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                stopSelf()
                return START_NOT_STICKY
            }
            ACTION_RESTART_TUNNEL -> {
                if (isRunning) startTunnel(refreshOnFirstStart = false)
                return START_STICKY
            }
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            startForeground(NOTIFICATION_ID, buildNotification(), ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        } else {
            startForeground(NOTIFICATION_ID, buildNotification())
        }
        acquireLocks()
        registerNetworkMonitor()

        if (server == null) {
            val token = getOrCreateToken(this)
            val bridge = BridgeHttpServer(PORT, token, agyManager, hardwareManager).also { it.start() }
            server = bridge
            liveRuntime = LiveRuntime(agyManager, hardwareManager, bridge)
            isRunning = true
            NodeLog.add("Local bridge listening on 127.0.0.1:$PORT")
            try {
                val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
                if (!pm.isIgnoringBatteryOptimizations(packageName)) {
                    NodeLog.add("[power] Tip: tap Battery Exempt in Host Node settings for unrestricted screen-off reliability.")
                }
            } catch (_: Exception) {}
            // Always refresh the Quick Tunnel once on cold start so Android's initial endpoint
            // routes reliably and never publishes an unverified cold-boot URL to paired clients.
            val hasNamed = getCloudflareToken(this).isNotBlank()
            startTunnel(refreshOnFirstStart = !hasNamed)
        } else {
            server?.ensureListening()
        }
        return START_STICKY
    }

    override fun onTimeout(startId: Int, fgsType: Int) {
        NodeLog.add("[service] OS foreground timeout notice; keeping state clean.")
        stopSelf()
    }

    private fun registerNetworkMonitor() {
        if (networkCallback != null) return
        try {
            val cm = getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
            lastNetworkHandle = try { cm.activeNetwork?.networkHandle } catch (_: Exception) { null }
            val cb = object : ConnectivityManager.NetworkCallback() {
                override fun onAvailable(network: Network) {
                    val handle = try { network.networkHandle } catch (_: Exception) { null }
                    val prev = lastNetworkHandle
                    lastNetworkHandle = handle
                    if (prev != null && prev == handle) return
                    NodeLog.add("[net] Network available; verifying bridge & tunnel…")
                    acquireLocks()
                    server?.ensureListening()
                    tunnelManager.onNetworkChanged()
                    refreshNotification()
                }

                override fun onLinkPropertiesChanged(network: Network, linkProperties: LinkProperties) {
                    // Only ensure local socket is bound; do not trigger tunnel probes on routine
                    // screen-off DHCP/IPv6 link-property updates (which can disturb active Quick Tunnels).
                    server?.ensureListening()
                    refreshNotification()
                }

                override fun onLost(network: Network) {
                    lastNetworkHandle = null
                    NodeLog.add("[net] Network connection lost; waiting for reconnect…")
                }
            }
            cm.registerDefaultNetworkCallback(cb)
            networkCallback = cb
        } catch (e: Exception) {
            NodeLog.add("[net] Network monitor warning: ${e.message}")
        }
    }

    private fun unregisterNetworkMonitor() {
        val cb = networkCallback ?: return
        networkCallback = null
        lastNetworkHandle = null
        try {
            val cm = getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
            cm.unregisterNetworkCallback(cb)
        } catch (_: Exception) {}
    }

    private fun refreshNotification() {
        try {
            val nm = getSystemService(NotificationManager::class.java)
            nm.notify(NOTIFICATION_ID, buildNotification())
        } catch (_: Exception) {}
    }

    private fun publishBeaconAsync(tunnelBaseUrl: String, logIfChanged: Boolean = true, attempt: Int = 0) {
        if (!tunnelBaseUrl.startsWith("https://")) return
        val tok = getOrCreateToken(this)
        if (tok.isBlank()) return
        beaconRetryTask?.cancel(false)
        beaconExecutor.execute {
            val lanUrl = reachableLanEndpoint()
            val ok = PairingHelper.publishTunnelBeacon(tunnelBaseUrl, tok, lanUrl)
            if (ok) {
                lastBeaconSentAtMs = System.currentTimeMillis()
                if (logIfChanged && lastBeaconUrl != tunnelBaseUrl) {
                    lastBeaconUrl = tunnelBaseUrl
                    NodeLog.add("[tunnel] Auto-reconnect beacon published for paired clients.")
                } else if (lastBeaconUrl == null) {
                    lastBeaconUrl = tunnelBaseUrl
                }
            } else if (isRunning && attempt < 4) {
                val delaysMs = longArrayOf(2500L, 6000L, 15000L, 30000L)
                val delay = delaysMs[attempt.coerceIn(0, delaysMs.lastIndex)]
                beaconRetryTask = beaconExecutor.schedule({
                    val active = currentTunnelUrl ?: tunnelBaseUrl
                    if (isRunning && active.startsWith("https://")) {
                        publishBeaconAsync(active, logIfChanged = logIfChanged, attempt = attempt + 1)
                    }
                }, delay, java.util.concurrent.TimeUnit.MILLISECONDS)
            } else if (!ok) {
                NodeLog.add("[tunnel] Beacon publish retry deferred to keepalive loop.")
            }
        }
    }

    private fun startBeaconKeepalive() {
        beaconKeepaliveTask?.cancel(false)
        beaconKeepaliveTask = beaconExecutor.scheduleWithFixedDelay({
            if (!isRunning) return@scheduleWithFixedDelay
            val url = currentTunnelUrl
            if (!url.isNullOrBlank() && tunnelStatus == "live" && url.startsWith("https://")) {
                val now = System.currentTimeMillis()
                val needsSync = lastBeaconUrl != url || (now - lastBeaconSentAtMs) >= 10 * 60_000L
                if (needsSync) {
                    val tok = getOrCreateToken(this)
                    if (tok.isNotBlank()) {
                        val ok = PairingHelper.publishTunnelBeacon(url, tok, reachableLanEndpoint())
                        if (ok) {
                            lastBeaconSentAtMs = now
                            if (lastBeaconUrl != url) {
                                lastBeaconUrl = url
                                NodeLog.add("[tunnel] Auto-reconnect beacon synced.")
                            }
                        }
                    }
                }
            }
        }, 1, 1, java.util.concurrent.TimeUnit.MINUTES)
    }

    private fun startTunnel(refreshOnFirstStart: Boolean = false) {
        val cfToken = getCloudflareToken(this)
        val cfHost = getCloudflareHostname(this)
        notifyTunnelChanged(null, if (refreshOnFirstStart) "refreshing" else "starting")
        refreshNotification()
        startBeaconKeepalive()
        tunnelManager.start(
            PORT,
            cfToken,
            cfHost,
            refreshOnFirstStart = refreshOnFirstStart
        ) { url, status ->
            notifyTunnelChanged(url, status)
            refreshNotification()
            if (status == "live" && !url.isNullOrBlank() && url.startsWith("https://")) {
                publishBeaconAsync(url, logIfChanged = true)
            }
        }
    }

    override fun onDestroy() {
        isRunning = false
        liveRuntime = null
        beaconKeepaliveTask?.cancel(false)
        beaconKeepaliveTask = null
        beaconRetryTask?.cancel(false)
        beaconRetryTask = null
        lastBeaconUrl = null
        lastBeaconSentAtMs = 0L
        notifyTunnelChanged(null, "stopped")
        unregisterNetworkMonitor()
        tunnelManager.stop()
        server?.stop()
        server = null
        releaseLocks()
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun acquireLocks() {
        try {
            val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
            if (wakeLock == null) {
                wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "atmosphere::ServerLock")
            }
            if (wakeLock?.isHeld == false) {
                wakeLock?.acquire()
            }
        } catch (_: Exception) {}

        try {
            val wm = applicationContext.getSystemService(Context.WIFI_SERVICE) as WifiManager
            if (wifiLock == null) {
                // WIFI_MODE_FULL_LOW_LATENCY is automatically disabled by Android when the screen
                // turns off; WIFI_MODE_FULL_HIGH_PERF keeps Wi-Fi awake while the screen is off.
                @Suppress("DEPRECATION")
                wifiLock = wm.createWifiLock(WifiManager.WIFI_MODE_FULL_HIGH_PERF, "atmosphere::WifiLock")
            }
            if (wifiLock?.isHeld == false) {
                wifiLock?.acquire()
            }
        } catch (_: Exception) {}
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
            "Atmosphere Server Node",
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
            .setContentTitle("Atmosphere Running")
            .setContentText(currentEndpoint())
            .setSmallIcon(android.R.drawable.stat_notify_sync)
            .setOngoing(true)
            .setContentIntent(openIntent)
            .build()
    }
}
