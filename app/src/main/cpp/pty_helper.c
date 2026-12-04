#include <errno.h>
#include <fcntl.h>
#include <jni.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>

static char **to_c_array(JNIEnv *env, jobjectArray arr) {
    if (arr == NULL) return NULL;
    jsize len = (*env)->GetArrayLength(env, arr);
    char **out = (char **)calloc((size_t)len + 1, sizeof(char *));
    for (jsize i = 0; i < len; i++) {
        jstring s = (jstring)(*env)->GetObjectArrayElement(env, arr, i);
        const char *utf = (*env)->GetStringUTFChars(env, s, NULL);
        out[i] = strdup(utf ? utf : "");
        (*env)->ReleaseStringUTFChars(env, s, utf);
        (*env)->DeleteLocalRef(env, s);
    }
    return out;
}

static void free_c_array(char **arr) {
    if (!arr) return;
    for (size_t i = 0; arr[i] != NULL; i++) free(arr[i]);
    free(arr);
}

JNIEXPORT jintArray JNICALL
Java_com_laikaxvi_antigravitynode_PtyProcess_nativeSpawnPty(
    JNIEnv *env,
    jclass clazz,
    jstring cmdPath,
    jobjectArray args,
    jobjectArray envp,
    jstring cwdPath
) {
    (void)clazz;
    int master_fd = open("/dev/ptmx", O_RDWR | O_CLOEXEC);
    if (master_fd < 0) return NULL;

    if (grantpt(master_fd) != 0 || unlockpt(master_fd) != 0) {
        close(master_fd);
        return NULL;
    }

    char slave_name[128];
    if (ptsname_r(master_fd, slave_name, sizeof(slave_name)) != 0) {
        close(master_fd);
        return NULL;
    }

    struct winsize ws;
    memset(&ws, 0, sizeof(ws));
    ws.ws_row = 30;
    ws.ws_col = 4096;
    ioctl(master_fd, TIOCSWINSZ, &ws);

    const char *c_cmd = (*env)->GetStringUTFChars(env, cmdPath, NULL);
    const char *c_cwd = (*env)->GetStringUTFChars(env, cwdPath, NULL);
    char **c_argv = to_c_array(env, args);
    char **c_envp = to_c_array(env, envp);

    pid_t pid = fork();
    if (pid < 0) {
        close(master_fd);
        (*env)->ReleaseStringUTFChars(env, cmdPath, c_cmd);
        (*env)->ReleaseStringUTFChars(env, cwdPath, c_cwd);
        free_c_array(c_argv);
        free_c_array(c_envp);
        return NULL;
    }

    if (pid == 0) {
        setsid();
        int slave_fd = open(slave_name, O_RDWR);
        if (slave_fd < 0) _exit(126);
        ioctl(slave_fd, TIOCSCTTY, 0);
        dup2(slave_fd, STDIN_FILENO);
        dup2(slave_fd, STDOUT_FILENO);
        dup2(slave_fd, STDERR_FILENO);
        if (slave_fd > 2) close(slave_fd);
        if (c_cwd && c_cwd[0] != '\0') chdir(c_cwd);
        execve(c_cmd, c_argv, c_envp);
        _exit(127);
    }

    (*env)->ReleaseStringUTFChars(env, cmdPath, c_cmd);
    (*env)->ReleaseStringUTFChars(env, cwdPath, c_cwd);
    free_c_array(c_argv);
    free_c_array(c_envp);

    jint pair[2] = { master_fd, (jint)pid };
    jintArray result = (*env)->NewIntArray(env, 2);
    (*env)->SetIntArrayRegion(env, result, 0, 2, pair);
    return result;
}

JNIEXPORT jint JNICALL
Java_com_laikaxvi_antigravitynode_PtyProcess_nativeWaitPid(JNIEnv *env, jclass clazz, jint pid) {
    (void)env;
    (void)clazz;
    int status = 0;
    if (waitpid((pid_t)pid, &status, 0) < 0) return -1;
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    return -1;
}

JNIEXPORT void JNICALL
Java_com_laikaxvi_antigravitynode_PtyProcess_nativeKill(JNIEnv *env, jclass clazz, jint pid) {
    (void)env;
    (void)clazz;
    if (pid > 0) kill((pid_t)pid, SIGKILL);
}
