#include "gguf.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace agy {

namespace {

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

using PrefetchVirtualMemoryFn = BOOL (WINAPI *)(HANDLE, ULONG_PTR, PVOID, ULONG);

struct WinMemRangeEntry {
    PVOID VirtualAddress;
    SIZE_T NumberOfBytes;
};

PrefetchVirtualMemoryFn get_prefetch_fn() {
    static PrefetchVirtualMemoryFn fn = []() -> PrefetchVirtualMemoryFn {
        HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
        if (!k32) return nullptr;
        return reinterpret_cast<PrefetchVirtualMemoryFn>(
            reinterpret_cast<void*>(GetProcAddress(k32, "PrefetchVirtualMemory")));
    }();
    return fn;
}
#endif

constexpr uint32_t GGUF_MAGIC = 0x46554747u; // "GGUF"

enum GgufMetaType : uint32_t {
    MT_UINT8   = 0,
    MT_INT8    = 1,
    MT_UINT16  = 2,
    MT_INT16   = 3,
    MT_UINT32  = 4,
    MT_INT32   = 5,
    MT_FLOAT32 = 6,
    MT_BOOL    = 7,
    MT_STRING  = 8,
    MT_ARRAY   = 9,
    MT_UINT64  = 10,
    MT_INT64   = 11,
    MT_FLOAT64 = 12,
};

struct Cursor {
    const uint8_t* base = nullptr;
    size_t size = 0;
    size_t pos = 0;

    bool has(size_t n) const { return pos + n <= size; }

    template <typename T>
    bool read(T& out) {
        if (!has(sizeof(T))) return false;
        std::memcpy(&out, base + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }

    bool read_str(std::string& out) {
        uint64_t len = 0;
        if (!read(len)) return false;
        if (len > size - pos) return false;
        out.assign(reinterpret_cast<const char*>(base + pos), static_cast<size_t>(len));
        pos += static_cast<size_t>(len);
        return true;
    }

    bool skip(size_t n) {
        if (!has(n)) return false;
        pos += n;
        return true;
    }
};

bool skip_meta_value(Cursor& c, uint32_t type) {
    switch (type) {
        case MT_UINT8: case MT_INT8: case MT_BOOL: return c.skip(1);
        case MT_UINT16: case MT_INT16: return c.skip(2);
        case MT_UINT32: case MT_INT32: case MT_FLOAT32: return c.skip(4);
        case MT_UINT64: case MT_INT64: case MT_FLOAT64: return c.skip(8);
        case MT_STRING: {
            uint64_t len = 0;
            return c.read(len) && c.skip(static_cast<size_t>(len));
        }
        case MT_ARRAY: {
            uint32_t elem_type = 0;
            uint64_t count = 0;
            if (!c.read(elem_type) || !c.read(count)) return false;
            for (uint64_t i = 0; i < count; ++i) {
                if (!skip_meta_value(c, elem_type)) return false;
            }
            return true;
        }
        default:
            return false;
    }
}

bool read_meta_value(Cursor& c, uint32_t type, const std::string& key, MetaValue& mv, bool& keep) {
    keep = true;
    switch (type) {
        case MT_UINT8:  { uint8_t v;  if (!c.read(v)) return false; mv.kind = MetaValue::Kind::UINT; mv.uval = v; mv.ival = v; return true; }
        case MT_INT8:   { int8_t v;   if (!c.read(v)) return false; mv.kind = MetaValue::Kind::INT;  mv.ival = v; mv.uval = static_cast<uint64_t>(v); return true; }
        case MT_UINT16: { uint16_t v; if (!c.read(v)) return false; mv.kind = MetaValue::Kind::UINT; mv.uval = v; mv.ival = v; return true; }
        case MT_INT16:  { int16_t v;  if (!c.read(v)) return false; mv.kind = MetaValue::Kind::INT;  mv.ival = v; mv.uval = static_cast<uint64_t>(v); return true; }
        case MT_UINT32: { uint32_t v; if (!c.read(v)) return false; mv.kind = MetaValue::Kind::UINT; mv.uval = v; mv.ival = v; return true; }
        case MT_INT32:  { int32_t v;  if (!c.read(v)) return false; mv.kind = MetaValue::Kind::INT;  mv.ival = v; mv.uval = static_cast<uint64_t>(v); return true; }
        case MT_UINT64: { uint64_t v; if (!c.read(v)) return false; mv.kind = MetaValue::Kind::UINT; mv.uval = v; mv.ival = static_cast<int64_t>(v); return true; }
        case MT_INT64:  { int64_t v;  if (!c.read(v)) return false; mv.kind = MetaValue::Kind::INT;  mv.ival = v; mv.uval = static_cast<uint64_t>(v); return true; }
        case MT_FLOAT32:{ float v;    if (!c.read(v)) return false; mv.kind = MetaValue::Kind::FLOAT; mv.fval = v; return true; }
        case MT_FLOAT64:{ double v;   if (!c.read(v)) return false; mv.kind = MetaValue::Kind::FLOAT; mv.fval = v; return true; }
        case MT_BOOL:   { uint8_t v;  if (!c.read(v)) return false; mv.kind = MetaValue::Kind::BOOL; mv.bval = (v != 0); return true; }
        case MT_STRING: { mv.kind = MetaValue::Kind::STRING; return c.read_str(mv.sval); }
        case MT_ARRAY: {
            uint32_t elem_type = 0;
            uint64_t count = 0;
            if (!c.read(elem_type) || !c.read(count)) return false;
            // Only materialize arrays needed for tokenizer / model config to keep RAM tiny
            bool want = (key == "tokenizer.ggml.tokens" ||
                         key == "tokenizer.ggml.merges" ||
                         key == "tokenizer.ggml.scores" ||
                         key == "tokenizer.ggml.token_type" ||
                         key.find("attention.head_count") != std::string::npos ||
                         key.find("feed_forward_length") != std::string::npos ||
                         key.find(".ple.") != std::string::npos ||
                         key.find("rope.dimension_sections") != std::string::npos ||
                         key.find("attention.compress_ratios") != std::string::npos);
            if (!want) {
                keep = false;
                for (uint64_t i = 0; i < count; ++i) {
                    if (!skip_meta_value(c, elem_type)) return false;
                }
                return true;
            }
            if (elem_type == MT_STRING) {
                mv.kind = MetaValue::Kind::STRING_ARRAY;
                mv.sarr.resize(static_cast<size_t>(count));
                for (uint64_t i = 0; i < count; ++i) {
                    if (!c.read_str(mv.sarr[i])) return false;
                }
                return true;
            }
            if (elem_type == MT_FLOAT32) {
                mv.kind = MetaValue::Kind::FLOAT_ARRAY;
                mv.farr.resize(static_cast<size_t>(count));
                for (uint64_t i = 0; i < count; ++i) {
                    if (!c.read(mv.farr[i])) return false;
                }
                return true;
            }
            if (elem_type == MT_INT32 || elem_type == MT_UINT32) {
                mv.kind = MetaValue::Kind::INT_ARRAY;
                mv.iarr.resize(static_cast<size_t>(count));
                for (uint64_t i = 0; i < count; ++i) {
                    int32_t v = 0;
                    if (!c.read(v)) return false;
                    mv.iarr[i] = v;
                }
                return true;
            }
            if (elem_type == MT_INT64 || elem_type == MT_UINT64) {
                mv.kind = MetaValue::Kind::UINT64_ARRAY;
                mv.uarr.resize(static_cast<size_t>(count));
                for (uint64_t i = 0; i < count; ++i) {
                    uint64_t v = 0;
                    if (!c.read(v)) return false;
                    mv.uarr[i] = v;
                }
                return true;
            }
            keep = false;
            for (uint64_t i = 0; i < count; ++i) {
                if (!skip_meta_value(c, elem_type)) return false;
            }
            return true;
        }
        default:
            return false;
    }
}

} // namespace

GgufFile::~GgufFile() { close(); }

size_t GgufFile::block_size(GgmlType t) {
    switch (t) {
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16: return 1;
        case GgmlType::Q4_0:
        case GgmlType::Q4_1:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::Q8_0:
        case GgmlType::Q8_1: return 32;
        case GgmlType::Q2_K:
        case GgmlType::Q3_K:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::Q8_K:
        case GgmlType::IQ4_XS: return 256;
        case GgmlType::TQ1_0:
        case GgmlType::TQ2_0: return 256;
        case GgmlType::TQ9_128:
        case GgmlType::TQ27_128:
        case GgmlType::TQ81_128:
        case GgmlType::PTQ1_0: return 128;
        case GgmlType::IQ4_NL: return 32;
        default: return 1;
    }
}

size_t GgufFile::type_size(GgmlType t) {
    switch (t) {
        case GgmlType::F32:  return 4;
        case GgmlType::F16:  return 2;
        case GgmlType::BF16: return 2;
        case GgmlType::Q4_0: return 18;  // fp16 scale (2) + 16 bytes (32 x 4-bit)
        case GgmlType::Q4_1: return 20;  // fp16 scale + fp16 min + 16 bytes
        case GgmlType::Q5_0: return 22;
        case GgmlType::Q5_1: return 24;
        case GgmlType::Q8_0: return 34;  // fp16 scale (2) + 32 x int8
        case GgmlType::Q8_1: return 36;
        case GgmlType::Q2_K: return 84;  // scales[16] + qs[64] + fp16 d + fp16 dmin
        case GgmlType::Q3_K: return 110; // hmask[32] + qs[64] + scales[12] + fp16 d
        case GgmlType::Q4_K: return 144;
        case GgmlType::Q5_K: return 176;
        case GgmlType::Q6_K: return 210;
        case GgmlType::Q8_K: return 292;
        case GgmlType::IQ4_NL: return 18;
        case GgmlType::IQ4_XS: return 136;
        case GgmlType::TQ1_0: return 54;   // qs[48] + qh[4] + fp16 scale
        case GgmlType::TQ2_0: return 66;   // qs[64] (2bpw) + fp16 scale
        case GgmlType::TQ9_128: return 54;   // fp16 d (2B) + 26 x uint16 lo (52B)
        case GgmlType::TQ27_128: return 80;  // fp16 d (2B) + 26 x uint16 lo + 26 x uint8 hi
        case GgmlType::TQ81_128: return 106; // fp16 d (2B) + 26 x uint16 lo + 26 x uint16 hi
        case GgmlType::PTQ1_0: return 28;  // qs[24] + qh[2] + fp16 scale
        default: return 0;
    }
}

bool GgufFile::open(const std::string& path, std::string& err) {
    close();
#ifdef _WIN32
    const std::wstring wpath = utf8_to_wide(path);
    HANDLE hf = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (hf == INVALID_HANDLE_VALUE) {
        err = "Failed to open GGUF file: " + path;
        return false;
    }
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(hf, &li) || li.QuadPart < 32) {
        CloseHandle(hf);
        err = "Invalid GGUF file size";
        return false;
    }
    file_handle_ = hf;
    file_size_ = static_cast<size_t>(li.QuadPart);
    HANDLE hm = CreateFileMappingW(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hm) {
        err = "CreateFileMappingW failed for GGUF file";
        close();
        return false;
    }
    mapping_handle_ = hm;
    void* ptr = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (!ptr) {
        err = "MapViewOfFile failed for GGUF file";
        close();
        return false;
    }
    mmap_base_ = static_cast<uint8_t*>(ptr);
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        err = "Failed to open GGUF file: " + path;
        return false;
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0 || st.st_size < 32) {
        err = "Invalid GGUF file size";
        close();
        return false;
    }
    file_size_ = static_cast<size_t>(st.st_size);
    void* ptr = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (ptr == MAP_FAILED) {
        err = "mmap failed for GGUF file";
        close();
        return false;
    }
    mmap_base_ = static_cast<uint8_t*>(ptr);
    // Stream sequentially during load/OpenCL upload, then release GPU duplicates & switch to MADV_RANDOM
    ::madvise(mmap_base_, file_size_, MADV_SEQUENTIAL);
#endif

    Cursor c{mmap_base_, file_size_, 0};
    uint32_t magic = 0;
    if (!c.read(magic) || magic != GGUF_MAGIC) {
        err = "Not a valid GGUF file (bad magic)";
        close();
        return false;
    }
    if (!c.read(version_) || (version_ < 2 || version_ > 3)) {
        err = "Unsupported GGUF version: " + std::to_string(version_);
        close();
        return false;
    }
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!c.read(n_tensors) || !c.read(n_kv)) {
        err = "Truncated GGUF header";
        close();
        return false;
    }

    meta_.reserve(static_cast<size_t>(n_kv));
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!c.read_str(key) || !c.read(vtype)) {
            err = "Failed reading GGUF metadata key #" + std::to_string(i);
            close();
            return false;
        }
        MetaValue mv;
        bool keep = true;
        if (!read_meta_value(c, vtype, key, mv, keep)) {
            err = "Failed reading GGUF metadata value for: " + key;
            close();
            return false;
        }
        if (keep) meta_.emplace(std::move(key), std::move(mv));
    }

    uint64_t alignment = get_uint("general.alignment", 32);
    if (alignment == 0) alignment = 32;

    std::vector<TensorView> list;
    list.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorView tv;
        if (!c.read_str(tv.name) || !c.read(tv.n_dims) || tv.n_dims > 4) {
            err = "Failed reading tensor info #" + std::to_string(i);
            close();
            return false;
        }
        for (uint32_t d = 0; d < tv.n_dims; ++d) {
            if (!c.read(tv.dims[d])) {
                err = "Truncated tensor dims for " + tv.name;
                close();
                return false;
            }
        }
        uint32_t tcode = 0;
        if (!c.read(tcode) || !c.read(tv.offset)) {
            err = "Truncated tensor type/offset for " + tv.name;
            close();
            return false;
        }
        tv.type = static_cast<GgmlType>(tcode);
        const size_t bs = block_size(tv.type);
        const size_t ts = type_size(tv.type);
        tv.nbytes = (tv.numel() / bs) * ts;
        list.push_back(std::move(tv));
    }

    data_offset_ = ((c.pos + alignment - 1) / alignment) * alignment;
    tensors_.reserve(list.size());
    for (auto& tv : list) {
        size_t abs_off = data_offset_ + static_cast<size_t>(tv.offset);
        if (abs_off > file_size_) {
            err = "Tensor out of file bounds: " + tv.name;
            close();
            return false;
        }
        tv.data = mmap_base_ + abs_off;
        tensors_.emplace(tv.name, std::move(tv));
    }
    return true;
}

void GgufFile::close() {
    tensors_.clear();
    meta_.clear();
#ifdef _WIN32
    if (mmap_base_) {
        UnmapViewOfFile(mmap_base_);
        mmap_base_ = nullptr;
    }
    if (mapping_handle_) {
        CloseHandle(static_cast<HANDLE>(mapping_handle_));
        mapping_handle_ = nullptr;
    }
    if (file_handle_) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#else
    if (mmap_base_) {
        ::munmap(mmap_base_, file_size_);
        mmap_base_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    file_size_ = 0;
}

bool GgufFile::has_meta(const std::string& key) const {
    return meta_.find(key) != meta_.end();
}

std::string GgufFile::get_str(const std::string& key, const std::string& def) const {
    auto it = meta_.find(key);
    return (it != meta_.end() && it->second.kind == MetaValue::Kind::STRING) ? it->second.sval : def;
}

int64_t GgufFile::get_int(const std::string& key, int64_t def) const {
    auto it = meta_.find(key);
    if (it == meta_.end()) return def;
    if (it->second.kind == MetaValue::Kind::INT || it->second.kind == MetaValue::Kind::UINT) return it->second.ival;
    return def;
}

uint64_t GgufFile::get_uint(const std::string& key, uint64_t def) const {
    auto it = meta_.find(key);
    if (it == meta_.end()) return def;
    if (it->second.kind == MetaValue::Kind::UINT || it->second.kind == MetaValue::Kind::INT) return it->second.uval;
    return def;
}

double GgufFile::get_float(const std::string& key, double def) const {
    auto it = meta_.find(key);
    if (it == meta_.end()) return def;
    if (it->second.kind == MetaValue::Kind::FLOAT) return it->second.fval;
    if (it->second.kind == MetaValue::Kind::INT) return static_cast<double>(it->second.ival);
    if (it->second.kind == MetaValue::Kind::UINT) return static_cast<double>(it->second.uval);
    return def;
}

bool GgufFile::get_bool(const std::string& key, bool def) const {
    auto it = meta_.find(key);
    return (it != meta_.end() && it->second.kind == MetaValue::Kind::BOOL) ? it->second.bval : def;
}

const std::vector<std::string>* GgufFile::get_str_array(const std::string& key) const {
    auto it = meta_.find(key);
    return (it != meta_.end() && it->second.kind == MetaValue::Kind::STRING_ARRAY) ? &it->second.sarr : nullptr;
}

const std::vector<float>* GgufFile::get_float_array(const std::string& key) const {
    auto it = meta_.find(key);
    return (it != meta_.end() && it->second.kind == MetaValue::Kind::FLOAT_ARRAY) ? &it->second.farr : nullptr;
}

const std::vector<int32_t>* GgufFile::get_int_array(const std::string& key) const {
    auto it = meta_.find(key);
    return (it != meta_.end() && it->second.kind == MetaValue::Kind::INT_ARRAY) ? &it->second.iarr : nullptr;
}

const std::vector<uint64_t>* GgufFile::get_uint64_array(const std::string& key) const {
    auto it = meta_.find(key);
    return (it != meta_.end() && it->second.kind == MetaValue::Kind::UINT64_ARRAY) ? &it->second.uarr : nullptr;
}

const TensorView* GgufFile::find_tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    return it != tensors_.end() ? &it->second : nullptr;
}

const TensorView* GgufFile::require_tensor(const std::string& name, std::string& err) const {
    auto* tv = find_tensor(name);
    if (!tv) err = "Missing required GGUF tensor: " + name;
    return tv;
}

void GgufFile::release_pages(const TensorView* tv) {
    if (!mmap_base_ || !tv || !tv->data || tv->nbytes < 4096) return;
#ifdef _WIN32
    // On Windows read-only file mappings, the standby list manager automatically
    // reclaims unreferenced clean mapped pages under memory pressure.
    (void)tv;
#else
    const uintptr_t page = 4096u;
    const uintptr_t p0 = (reinterpret_cast<uintptr_t>(tv->data) + (page - 1u)) & ~(page - 1u);
    const uintptr_t p1 = (reinterpret_cast<uintptr_t>(tv->data) + tv->nbytes) & ~(page - 1u);
    if (p1 > p0) {
        ::madvise(reinterpret_cast<void*>(p0), static_cast<size_t>(p1 - p0), MADV_DONTNEED);
    }
#endif
}

void GgufFile::set_normal_access(bool prefer_resident) {
    if (!mmap_base_ || file_size_ == 0) return;
#ifdef _WIN32
    // Prefetch mapping opportunistically when the caller expects it to fit in RAM.
    if (prefer_resident) {
        warmup_range(0, file_size_);
    }
#else
    // Decode re-reads every weight on every token, and prefill re-reads
    // them once per chunk. Which madvise wins depends on whether the file
    // can stay resident in page cache:
    //  - Fits in RAM (prefer_resident): MADV_NORMAL. Pages faulted in once
    //    stay cached across tokens/passes and decode runs at DRAM speed.
    //    MADV_SEQUENTIAL here is catastrophic: its drop-behind eviction
    //    discards each tensor's pages right after use, so EVERY token
    //    re-faults the full weights from UFS flash (observed Gemma-3 4B:
    //    0.6 tok/s ~= 2.4 GB/token at flash speed, vs DRAM-resident decode).
    //  - File >> RAM (streaming): MADV_SEQUENTIAL. The file cannot stay
    //    resident either way; aggressive readahead hides flash latency
    //    and drop-behind keeps cache space for upcoming tensors (the
    //    original observation behind this function: sequential prefill
    //    streaming far ahead of fault-at-a-time NORMAL access).
    ::madvise(mmap_base_, file_size_, prefer_resident ? MADV_NORMAL : MADV_SEQUENTIAL);
#endif
}

void GgufFile::set_random_access() {
    if (!mmap_base_ || file_size_ == 0) return;
#ifdef _WIN32
    // File was opened with FILE_FLAG_RANDOM_ACCESS; explicit PrefetchVirtualMemory
    // handles active expert warmup.
#else
    // Sparse MoE models larger than RAM touch ~8 scattered experts out of 256 per layer.
    // MADV_SEQUENTIAL wastes 2-3x flash bandwidth readaheading cold neighboring experts
    // and drop-behind evicts hot shared weights. MADV_RANDOM disables speculative readahead
    // while letting explicit MADV_WILLNEED prefetch only the selected active experts.
    ::madvise(mmap_base_, file_size_, MADV_RANDOM);
#endif
}

void GgufFile::warmup_range(size_t offset, size_t length) const {
    if (!mmap_base_ || offset >= file_size_ || length == 0) return;
    const size_t end = std::min(file_size_, offset + length);
    const uintptr_t page = 4096u;
    const uintptr_t p0 = reinterpret_cast<uintptr_t>(mmap_base_ + offset) & ~(page - 1u);
    const uintptr_t p1 = (reinterpret_cast<uintptr_t>(mmap_base_ + end) + (page - 1u)) & ~(page - 1u);
    if (p1 <= p0) return;
#ifdef _WIN32
    PrefetchVirtualMemoryFn fn = get_prefetch_fn();
    if (fn) {
        WinMemRangeEntry entry{};
        entry.VirtualAddress = reinterpret_cast<PVOID>(p0);
        entry.NumberOfBytes = static_cast<SIZE_T>(p1 - p0);
        fn(GetCurrentProcess(), 1, &entry, 0);
    }
#else
    ::madvise(reinterpret_cast<void*>(p0), static_cast<size_t>(p1 - p0), MADV_WILLNEED);
#endif
}

void GgufFile::warmup_data_range(uint64_t data_rel_offset, size_t length) const {
    warmup_range(data_offset_ + static_cast<size_t>(data_rel_offset), length);
}

void GgufFile::warmup_tensor(const TensorView* tv) const {
    if (!mmap_base_ || !tv || !tv->data || tv->data < mmap_base_ || tv->nbytes == 0) return;
    warmup_range(static_cast<size_t>(tv->data - mmap_base_), tv->nbytes);
}

bool GgufFile::is_range_resident(uint64_t data_rel_offset, size_t length) const {
    if (!mmap_base_ || length == 0) return false;
    const size_t file_off = data_offset_ + static_cast<size_t>(data_rel_offset);
    if (file_off >= file_size_) return false;
    const size_t end = std::min(file_size_, file_off + length);
    const uintptr_t page = 4096u;
    const uintptr_t p0 = reinterpret_cast<uintptr_t>(mmap_base_ + file_off) & ~(page - 1u);
    const uintptr_t p1 = (reinterpret_cast<uintptr_t>(mmap_base_ + end) + (page - 1u)) & ~(page - 1u);
    if (p1 <= p0) return false;
    const size_t n_pages = (p1 - p0) / page;
#ifdef _WIN32
    PSAPI_WORKING_SET_EX_INFORMATION info_stk[512];
    std::vector<PSAPI_WORKING_SET_EX_INFORMATION> info_heap;
    PSAPI_WORKING_SET_EX_INFORMATION* info = info_stk;
    if (n_pages > (sizeof(info_stk) / sizeof(info_stk[0]))) {
        info_heap.resize(n_pages);
        info = info_heap.data();
    }
    for (size_t i = 0; i < n_pages; ++i) {
        info[i].VirtualAddress = reinterpret_cast<PVOID>(p0 + i * page);
    }
    if (!QueryWorkingSetEx(GetCurrentProcess(), info,
                           static_cast<DWORD>(n_pages * sizeof(PSAPI_WORKING_SET_EX_INFORMATION)))) {
        return false;
    }
    size_t resident = 0;
    for (size_t i = 0; i < n_pages; ++i) {
        if (info[i].VirtualAttributes.Valid) ++resident;
    }
    return (resident * 4 >= n_pages * 3);
#else
    // Stack buffer handles up to 2 MB slices (512 pages) with zero heap allocation
    unsigned char vec_stk[512];
    std::vector<unsigned char> vec_heap;
    unsigned char* vec = vec_stk;
    if (n_pages > sizeof(vec_stk)) {
        vec_heap.resize(n_pages);
        vec = vec_heap.data();
    }
    if (::mincore(reinterpret_cast<void*>(p0), p1 - p0, vec) != 0) return false;
    size_t resident = 0;
    for (size_t i = 0; i < n_pages; ++i) {
        if (vec[i] & 1u) ++resident;
    }
    // Consider resident if >= 75% of pages are already hot in kernel page cache
    return (resident * 4 >= n_pages * 3);
#endif
}

bool GgufFile::pread_tensor_slice(uint64_t data_rel_offset, void* dst, size_t nbytes) const {
    if (!dst) return false;
    if (nbytes == 0) return true;
    const size_t file_off = data_offset_ + static_cast<size_t>(data_rel_offset);
    if (file_off > file_size_ || nbytes > file_size_ - file_off) return false;
#ifdef _WIN32
    if (!file_handle_) return false;
    HANDLE hf = static_cast<HANDLE>(file_handle_);
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        const uint64_t off = static_cast<uint64_t>(file_off + done);
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(off & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>((off >> 32) & 0xFFFFFFFFULL);
        const DWORD want = static_cast<DWORD>(std::min<size_t>(nbytes - done, 0x40000000u));
        DWORD got = 0;
        if (!ReadFile(hf, out + done, want, &got, &ov)) {
            return false;
        }
        if (got == 0) return false;
        done += static_cast<size_t>(got);
    }
    return true;
#else
    if (fd_ < 0) return false;
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        const ssize_t r = ::pread(fd_, out + done, nbytes - done, static_cast<off_t>(file_off + done));
        if (r > 0) {
            done += static_cast<size_t>(r);
        } else if (r == 0) {
            return false;
        } else {
            if (errno == EINTR) continue;
            return false;
        }
    }
    return true;
#endif
}

bool GgufFile::copy_tensor_slice(uint64_t data_rel_offset, void* dst, size_t nbytes) const {
    if (!dst) return false;
    if (nbytes == 0) return true;
    const size_t file_off = data_offset_ + static_cast<size_t>(data_rel_offset);
    if (file_off > file_size_ || nbytes > file_size_ - file_off) return false;
    if (mmap_base_) {
        std::memcpy(dst, mmap_base_ + file_off, nbytes);
        return true;
    }
    return pread_tensor_slice(data_rel_offset, dst, nbytes);
}

void GgufFile::evict_data_range(uint64_t /*data_rel_offset*/, size_t /*length*/) const {
    // Deliberately a no-op: on Android FUSE (/storage/emulated/0), posix_fadvise(DONTNEED)
    // bounces through the userspace FUSE daemon and causes page-cache invalidation storms
    // that evict hot dense weights and lm_head (seen: lm_head 27ms -> 2222ms).
}

} // namespace agy
