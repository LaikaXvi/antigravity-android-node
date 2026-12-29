#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>

extern char **environ;

static volatile sig_atomic_t g_child_pid = -1;

static void forward_signal(int sig) {
    if (g_child_pid > 0) {
        kill((pid_t)g_child_pid, sig);
    }
}

/**
 * Standalone native Linux x64 PTY runner (replaces Android JNI pty_helper.c when
 * running outside the JVM, e.g. on Arch Linux).
 *
 * Usage: atmosphere-pty <command> [args...]
 */
int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <command> [args...]\n", argv[0]);
        return 2;
    }

    int master_fd = open("/dev/ptmx", O_RDWR | O_CLOEXEC);
    if (master_fd < 0) {
        perror("atmosphere-pty: open(/dev/ptmx)");
        return 126;
    }
    if (grantpt(master_fd) != 0 || unlockpt(master_fd) != 0) {
        perror("atmosphere-pty: grantpt/unlockpt");
        close(master_fd);
        return 126;
    }

    char slave_name[128];
    if (ptsname_r(master_fd, slave_name, sizeof(slave_name)) != 0) {
        perror("atmosphere-pty: ptsname_r");
        close(master_fd);
        return 126;
    }

    struct winsize ws;
    memset(&ws, 0, sizeof(ws));
    if (ioctl(STDIN_FILENO, TIOCGWINSZ, &ws) != 0 || ws.ws_row == 0 || ws.ws_col == 0) {
        ws.ws_row = 30;
        ws.ws_col = 120;
    }
    ioctl(master_fd, TIOCSWINSZ, &ws);

    pid_t pid = fork();
    if (pid < 0) {
        perror("atmosphere-pty: fork");
        close(master_fd);
        return 126;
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
        execvp(argv[1], &argv[1]);
        perror("atmosphere-pty: execvp");
        _exit(127);
    }

    g_child_pid = pid;
    signal(SIGINT, forward_signal);
    signal(SIGTERM, forward_signal);
    signal(SIGHUP, forward_signal);

    struct pollfd fds[2];
    fds[0].fd = master_fd;
    fds[0].events = POLLIN;
    fds[1].fd = STDIN_FILENO;
    fds[1].events = POLLIN;

    char buf[4096];
    int stdin_open = 1;
    for (;;) {
        int nfds = stdin_open ? 2 : 1;
        int rc = poll(fds, nfds, 100);
        if (rc < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (fds[0].revents & (POLLIN | POLLHUP | POLLERR)) {
            ssize_t n = read(master_fd, buf, sizeof(buf));
            if (n <= 0) break;
            ssize_t written = 0;
            while (written < n) {
                ssize_t w = write(STDOUT_FILENO, buf + written, (size_t)(n - written));
                if (w <= 0) break;
                written += w;
            }
        }
        if (stdin_open && (fds[1].revents & POLLIN)) {
            ssize_t n = read(STDIN_FILENO, buf, sizeof(buf));
            if (n <= 0) {
                stdin_open = 0;
            } else {
                ssize_t written = 0;
                while (written < n) {
                    ssize_t w = write(master_fd, buf + written, (size_t)(n - written));
                    if (w <= 0) break;
                    written += w;
                }
            }
        } else if (stdin_open && (fds[1].revents & (POLLHUP | POLLERR))) {
            stdin_open = 0;
        }
    }

    close(master_fd);
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) return 1;
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
    return 1;
}
