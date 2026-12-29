#define _GNU_SOURCE
#include <dlfcn.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef int (*py_bytes_main_fn)(int argc, char **argv);

static void resolve_exe_dir(const char *argv0, char *out_dir, size_t out_sz) {
    out_dir[0] = '\0';
    char exe_path[PATH_MAX];
    ssize_t len = readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
    if (len > 0) {
        exe_path[len] = '\0';
        char *slash = strrchr(exe_path, '/');
        if (slash) {
            *slash = '\0';
            snprintf(out_dir, out_sz, "%s", exe_path);
            return;
        }
    }
    if (argv0) {
        const char *slash = strrchr(argv0, '/');
        if (slash && (size_t)(slash - argv0) < out_sz) {
            size_t n = (size_t)(slash - argv0);
            memcpy(out_dir, argv0, n);
            out_dir[n] = '\0';
        }
    }
}

static void *open_libpython(const char *exe_dir) {
    const char *py_libs[] = {
        "libpython3.14.so",
        "libpython3.13.so",
        "libpython3.12.so",
        "libpython3.11.so",
        "libpython3.so",
        NULL
    };
    if (exe_dir && exe_dir[0] != '\0') {
        const char *preloads[] = {
            "libcrypto_python.so",
            "libssl_python.so",
            "libsqlite3_python.so",
            NULL
        };
        char lib_path[PATH_MAX];
        for (int i = 0; preloads[i] != NULL; ++i) {
            if (snprintf(lib_path, sizeof(lib_path), "%s/%s", exe_dir, preloads[i]) < (int)sizeof(lib_path)) {
                (void)dlopen(lib_path, RTLD_NOW | RTLD_GLOBAL);
            }
        }
        for (int i = 0; py_libs[i] != NULL; ++i) {
            if (snprintf(lib_path, sizeof(lib_path), "%s/%s", exe_dir, py_libs[i]) < (int)sizeof(lib_path)) {
                void *handle = dlopen(lib_path, RTLD_NOW | RTLD_GLOBAL);
                if (handle) return handle;
            }
        }
    }
    for (int i = 0; py_libs[i] != NULL; ++i) {
        void *handle = dlopen(py_libs[i], RTLD_NOW | RTLD_GLOBAL);
        if (handle) return handle;
    }
    return NULL;
}

static void ensure_default_python_env(void) {
    const char *cur_home = getenv("PYTHONHOME");
    if (!cur_home || cur_home[0] == '\0') {
        const char *home = getenv("HOME");
        char user_py[PATH_MAX];
        if (home && home[0] != '\0') {
            snprintf(user_py, sizeof(user_py), "%s/.local/share/atmosphere/python", home);
        } else {
            user_py[0] = '\0';
        }
        const char *candidates[] = {
            "/opt/atmosphere/python",
            "/usr/lib/atmosphere/python",
            user_py[0] ? user_py : NULL,
            NULL
        };
        const char *versions[] = { "3.14", "3.13", "3.12", NULL };
        char check_path[PATH_MAX];
        for (int i = 0; candidates[i] != NULL; ++i) {
            for (int v = 0; versions[v] != NULL; ++v) {
                if (snprintf(check_path, sizeof(check_path), "%s/lib/python%s/os.py", candidates[i], versions[v]) < (int)sizeof(check_path) &&
                    access(check_path, R_OK) == 0) {
                    setenv("PYTHONHOME", candidates[i], 0);
                    cur_home = candidates[i];
                    break;
                }
            }
            if (cur_home && cur_home[0] != '\0') break;
        }
    }

    const char *ca_candidates[] = {
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/pki/tls/certs/ca-bundle.crt",
        NULL
    };
    if (cur_home && cur_home[0] != '\0') {
        char ca_path[PATH_MAX];
        if (snprintf(ca_path, sizeof(ca_path), "%s/cacert.pem", cur_home) < (int)sizeof(ca_path) &&
            access(ca_path, R_OK) == 0) {
            setenv("SSL_CERT_FILE", ca_path, 0);
            setenv("REQUESTS_CA_BUNDLE", ca_path, 0);
            return;
        }
    }
    for (int i = 0; ca_candidates[i] != NULL; ++i) {
        if (access(ca_candidates[i], R_OK) == 0) {
            setenv("SSL_CERT_FILE", ca_candidates[i], 0);
            setenv("REQUESTS_CA_BUNDLE", ca_candidates[i], 0);
            return;
        }
    }
}

int main(int argc, char **argv) {
    char exe_dir[PATH_MAX];
    resolve_exe_dir(argc > 0 ? argv[0] : NULL, exe_dir, sizeof(exe_dir));
    ensure_default_python_env();
    void *handle = open_libpython(exe_dir);
    if (!handle) {
        fprintf(stderr, "atmosphere-py3: failed to load libpython3.x.so: %s\n", dlerror());
        return 127;
    }
    py_bytes_main_fn py_main = (py_bytes_main_fn)dlsym(handle, "Py_BytesMain");
    if (!py_main) {
        fprintf(stderr, "atmosphere-py3: Py_BytesMain not found: %s\n", dlerror());
        return 127;
    }
    return py_main(argc, argv);
}
