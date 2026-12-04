#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

typedef int (*py_bytes_main_fn)(int argc, char **argv);

int main(int argc, char **argv) {
    void *handle = dlopen("libpython3.14.so", RTLD_NOW | RTLD_GLOBAL);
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
