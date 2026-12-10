#include <dlfcn.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef int (*py_bytes_main_fn)(int argc, char **argv);

static void *open_libpython(void) {
    void *handle = dlopen("libpython3.14.so", RTLD_NOW | RTLD_GLOBAL);
    if (handle) return handle;

    char exe_path[PATH_MAX];
    ssize_t len = readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
    if (len > 0) {
        exe_path[len] = '\0';
        char *slash = strrchr(exe_path, '/');
        if (slash) {
            *slash = '\0';
            char lib_path[PATH_MAX];
            if (snprintf(lib_path, sizeof(lib_path), "%s/libpython3.14.so", exe_path) < (int)sizeof(lib_path)) {
                handle = dlopen(lib_path, RTLD_NOW | RTLD_GLOBAL);
                if (handle) return handle;
            }
        }
    }
    return NULL;
}

int main(int argc, char **argv) {
    void *handle = open_libpython();
    if (!handle) {
        fprintf(stderr, "libpy3: failed to load libpython3.14.so: %s\n", dlerror());
        return 127;
    }
    py_bytes_main_fn py_main = (py_bytes_main_fn)dlsym(handle, "Py_BytesMain");
    if (!py_main) {
        fprintf(stderr, "libpy3: Py_BytesMain not found: %s\n", dlerror());
        return 127;
    }
    return py_main(argc, argv);
}
