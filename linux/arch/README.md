# Atmosphere Node — Arch Linux (x86_64)

Native Linux x86_64 rebuild of the Android native binaries from `antigravity-android-node`, packaged for Arch Linux (`pacman`).

## Included Binaries
- `/usr/bin/atmosphere-engine` — Portable x86_64 C++20 inference engine with runtime `CPUID` AVX2/FMA/F16C dispatch, dynamic `libOpenCL.so` GPU offloading, Qwen4-RAM-Spec drafting, hard `max_cold` budget, batch-amortized verify, tokenizer indentation fixes, and ternary kernels (`TQ1_0`, `TQ2_0`, `TQ9_128`, `TQ27_128`, `TQ81_128`, `PTQ1_0`).
- `/usr/bin/atmosphere-py3` — Native PIE Python launcher adapted from `app/src/main/cpp/py_launcher.c`.
- `/usr/bin/atmosphere-pty` — Standalone POSIX PTY runner (no JVM required).
- `/usr/lib/atmosphere/libptyhelper.so` — Native Linux x64 JNI PTY shared library rebuilt from `app/src/main/cpp/pty_helper.c`.
- `/usr/lib/systemd/user/atmosphere-engine.service` — Systemd user unit.
- `/etc/profile.d/atmosphere.sh` — Default environment variables.

## Install on Arch Linux
```bash
sudo pacman -U atmosphere-node-0.3.0-1-x86_64.pkg.tar.xz
```

Or rebuild from source on Arch with:
```bash
cd linux/arch
makepkg -si
```
