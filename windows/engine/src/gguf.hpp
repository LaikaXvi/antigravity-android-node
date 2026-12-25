#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace agy {

enum class GgmlType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    BF16    = 30,
    TQ1_0    = 34,   // ternary 1.6875 bpw (BitNet/Bonsai-style)
    TQ2_0    = 35,   // ternary 2.0625 bpw
    TQ9_128  = 44,   // Ternii TR: 9-level (2 trits/wt), fp16 scale per 128
    TQ27_128 = 45,   // Ternii TR: 27-level (3 trits/wt), fp16 scale per 128
    TQ81_128 = 46,   // Ternii TR: 81-level (4 trits/wt), fp16 scale per 128
    PTQ1_0   = 143,  // ternary, group-128 scales (1.75 bpw)
};

struct TensorView {
    std::string name;
    GgmlType type = GgmlType::F32;
    uint32_t n_dims = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    uint64_t offset = 0;       // offset from start of data section
    const uint8_t* data = nullptr; // direct zero-copy mmap pointer
    size_t nbytes = 0;

    uint64_t ne(int i) const { return (i >= 0 && i < 4) ? dims[i] : 1; }
    uint64_t numel() const { return dims[0] * dims[1] * dims[2] * dims[3]; }
};

struct MetaValue {
    enum class Kind { UINT, INT, FLOAT, BOOL, STRING, STRING_ARRAY, FLOAT_ARRAY, INT_ARRAY, UINT64_ARRAY };
    Kind kind = Kind::INT;
    uint64_t uval = 0;
    int64_t ival = 0;
    double fval = 0.0;
    bool bval = false;
    std::string sval;
    std::vector<std::string> sarr;
    std::vector<float> farr;
    std::vector<int32_t> iarr;
    std::vector<uint64_t> uarr;
};

class GgufFile {
public:
    GgufFile() = default;
    ~GgufFile();

    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    bool open(const std::string& path, std::string& err);
    void close();

    bool has_meta(const std::string& key) const;
    std::string get_str(const std::string& key, const std::string& def = "") const;
    int64_t get_int(const std::string& key, int64_t def = 0) const;
    uint64_t get_uint(const std::string& key, uint64_t def = 0) const;
    double get_float(const std::string& key, double def = 0.0) const;
    bool get_bool(const std::string& key, bool def = false) const;
    const std::vector<std::string>* get_str_array(const std::string& key) const;
    const std::vector<float>* get_float_array(const std::string& key) const;
    const std::vector<int32_t>* get_int_array(const std::string& key) const;
    const std::vector<uint64_t>* get_uint64_array(const std::string& key) const;

    const TensorView* find_tensor(const std::string& name) const;
    const TensorView* require_tensor(const std::string& name, std::string& err) const;
    const std::unordered_map<std::string, TensorView>& tensors() const { return tensors_; }

    size_t file_size() const { return file_size_; }
    size_t data_offset() const { return data_offset_; }
    uint32_t version() const { return version_; }

    void release_pages(const TensorView* tv);
    // Switch the weight mapping from load-time streaming to its generation
    // pattern: resident (MADV_NORMAL, pages stay cached between tokens)
    // when the caller decides the file fits available RAM, otherwise
    // streaming (MADV_SEQUENTIAL readahead + drop-behind).
    void set_normal_access(bool prefer_resident);
    void set_random_access();
    void warmup_range(size_t offset, size_t length) const;
    void warmup_data_range(uint64_t data_rel_offset, size_t length) const;
    void warmup_tensor(const TensorView* tv) const;
    bool is_range_resident(uint64_t data_rel_offset, size_t length) const;
    bool pread_tensor_slice(uint64_t data_rel_offset, void* dst, size_t nbytes) const;
    bool copy_tensor_slice(uint64_t data_rel_offset, void* dst, size_t nbytes) const;
    void evict_data_range(uint64_t data_rel_offset, size_t length) const;

    static size_t block_size(GgmlType t);
    static size_t type_size(GgmlType t);

private:
#ifdef _WIN32
    void* file_handle_ = nullptr;     // HANDLE (INVALID_HANDLE_VALUE stored as nullptr)
    void* mapping_handle_ = nullptr;  // HANDLE
#else
    int fd_ = -1;
#endif
    uint8_t* mmap_base_ = nullptr;
    size_t file_size_ = 0;
    uint32_t version_ = 0;
    size_t data_offset_ = 0;

    std::unordered_map<std::string, MetaValue> meta_;
    std::unordered_map<std::string, TensorView> tensors_;
};

} // namespace agy
