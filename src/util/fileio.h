// ======================================================================
// Dolus 3.0 — src/util/fileio.h
// ======================================================================
// 책임: 리틀엔디언 고정 크기 바이너리 입출력과 원자적 저장.
//
// 포함할 내용:
//   - class BinWriter / BinReader (u8~u64, i16, f32, 배열)
//   - bool atomic_save(path, bytes) : tmp 작성 → fsync → 기존 파일 .prev 로 rename → tmp rename
//   - bool file_exists, make_dirs, file_size, truncate_file
//   - uint32_t crc32(data)
//
// 사용처: eval/nnue.h, train/dataformat.h, train/checkpoint.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::util, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace dolus::util {


// ---- CRC-32 (IEEE 802.3, 다항식 0xEDB88320) -----------------------------
inline uint32_t crc32_update(uint32_t crc, const void* data, size_t n) {
    static const auto table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[i] = c;
        }
        return t;
    }();
    const auto* p = static_cast<const unsigned char*>(data);
    crc = ~crc;
    for (size_t i = 0; i < n; ++i) crc = table[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
    return ~crc;
}
inline uint32_t crc32(const void* data, size_t n) { return crc32_update(0, data, n); }
inline uint32_t crc32(const std::vector<uint8_t>& v) { return crc32(v.data(), v.size()); }

// ---- 리틀엔디언 바이트 버퍼 쓰기 -----------------------------------------
// 호스트 엔디언과 무관하게 항상 LE 로 기록한다.
class BinWriter {
public:
    void u8(uint8_t v) { buf_.push_back(v); }
    void u16(uint16_t v) { put(v, 2); }
    void u32(uint32_t v) { put(v, 4); }
    void u64(uint64_t v) { put(v, 8); }
    void i16(int16_t v) { u16(uint16_t(v)); }
    void i32(int32_t v) { u32(uint32_t(v)); }
    void f32(float v) {
        uint32_t u;
        std::memcpy(&u, &v, 4);
        u32(u);
    }
    void bytes(const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        buf_.insert(buf_.end(), b, b + n);
    }
    void i16_array(const int16_t* a, size_t n) {
        for (size_t i = 0; i < n; ++i) i16(a[i]);
    }
    void f32_array(const float* a, size_t n) {
        for (size_t i = 0; i < n; ++i) f32(a[i]);
    }
    const std::vector<uint8_t>& data() const { return buf_; }
    std::vector<uint8_t>& data() { return buf_; }
    size_t size() const { return buf_.size(); }

private:
    void put(uint64_t v, int n) {
        for (int i = 0; i < n; ++i) buf_.push_back(uint8_t(v >> (8 * i)));
    }
    std::vector<uint8_t> buf_;
};

// ---- 리틀엔디언 바이트 버퍼 읽기 -----------------------------------------
// 범위를 넘어 읽으면 ok() 가 false 가 되고 이후 값은 0 이다.
class BinReader {
public:
    BinReader(const uint8_t* p, size_t n) : p_(p), n_(n) {}
    explicit BinReader(const std::vector<uint8_t>& v) : p_(v.data()), n_(v.size()) {}

    uint8_t u8() { return uint8_t(get(1)); }
    uint16_t u16() { return uint16_t(get(2)); }
    uint32_t u32() { return uint32_t(get(4)); }
    uint64_t u64() { return get(8); }
    int16_t i16() { return int16_t(u16()); }
    int32_t i32() { return int32_t(u32()); }
    float f32() {
        const uint32_t u = u32();
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }
    bool bytes(void* out, size_t n) {
        if (!need(n)) {
            std::memset(out, 0, n);
            return false;
        }
        std::memcpy(out, p_ + pos_, n);
        pos_ += n;
        return true;
    }
    void i16_array(int16_t* a, size_t n) {
        for (size_t i = 0; i < n; ++i) a[i] = i16();
    }
    void f32_array(float* a, size_t n) {
        for (size_t i = 0; i < n; ++i) a[i] = f32();
    }
    bool ok() const { return ok_; }
    size_t pos() const { return pos_; }
    size_t remaining() const { return n_ - pos_; }

private:
    bool need(size_t k) {
        if (!ok_ || n_ - pos_ < k) {
            ok_ = false;
            return false;
        }
        return true;
    }
    uint64_t get(int k) {
        if (!need(size_t(k))) return 0;
        uint64_t v = 0;
        for (int i = 0; i < k; ++i) v |= uint64_t(p_[pos_ + i]) << (8 * i);
        pos_ += size_t(k);
        return v;
    }
    const uint8_t* p_;
    size_t n_;
    size_t pos_ = 0;
    bool ok_ = true;
};

// ---- 파일 유틸 -------------------------------------------------------------
inline bool file_exists(const std::string& path) {
    struct stat st;
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

inline int64_t file_size(const std::string& path) {
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) return -1;
    return int64_t(st.st_size);
}

// mkdir -p
inline bool make_dirs(const std::string& path) {
    if (path.empty()) return true;
    std::string cur;
    for (size_t i = 0; i <= path.size(); ++i) {
        if (i == path.size() || path[i] == '/') {
            if (!cur.empty() && cur != ".") {
                struct stat st;
                if (::stat(cur.c_str(), &st) != 0) {
                    if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) return false;
                } else if (!S_ISDIR(st.st_mode)) {
                    return false;
                }
            }
        }
        if (i < path.size()) cur.push_back(path[i]);
    }
    return true;
}

inline std::string parent_dir(const std::string& path) {
    const size_t k = path.find_last_of('/');
    return k == std::string::npos ? std::string() : path.substr(0, k);
}

inline bool truncate_file(const std::string& path, int64_t size) {
    return ::truncate(path.c_str(), off_t(size)) == 0;
}

inline bool copy_file(const std::string& from, const std::string& to);

inline bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    out.clear();
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    uint8_t buf[1 << 15];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) out.insert(out.end(), buf, buf + n);
    const bool ok = !std::ferror(f);
    std::fclose(f);
    return ok;
}

inline bool copy_file(const std::string& from, const std::string& to) {
    std::vector<uint8_t> b;
    if (!read_file(from, b)) return false;
    FILE* f = std::fopen(to.c_str(), "wb");
    if (!f) return false;
    const bool ok = b.empty() || std::fwrite(b.data(), 1, b.size(), f) == b.size();
    return (std::fclose(f) == 0) && ok;
}

// 디렉터리 안의 하위 디렉터리 이름 (정렬)
inline std::vector<std::string> list_dirs(const std::string& path) {
    std::vector<std::string> out;
    DIR* d = ::opendir(path.c_str());
    if (!d) return out;
    while (dirent* e = ::readdir(d)) {
        const std::string n = e->d_name;
        if (n == "." || n == "..") continue;
        struct stat st;
        if (::stat((path + "/" + n).c_str(), &st) == 0 && S_ISDIR(st.st_mode)) out.push_back(n);
    }
    ::closedir(d);
    std::sort(out.begin(), out.end());
    return out;
}

// 원자적 저장: path.tmp 작성 → fsync → 기존 파일을 path.prev 로 → tmp 를 path 로.
// 어느 시점에 중단돼도 path 또는 path.prev 중 하나는 온전한 파일로 남는다.
// prevPath 가 비면 path + ".prev"
inline bool atomic_save(const std::string& path, const std::vector<uint8_t>& bytes, bool keepPrev = true,
                        const std::string& prevPath = "") {
    const std::string dir = parent_dir(path);
    if (!dir.empty() && !make_dirs(dir)) return false;
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    bool ok = bytes.empty() || std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    ok = ok && std::fflush(f) == 0;
    ok = ok && ::fsync(::fileno(f)) == 0;
    ok = (std::fclose(f) == 0) && ok;
    if (!ok) {
        std::remove(tmp.c_str());
        return false;
    }
    if (keepPrev && file_exists(path)) {
        const std::string prev = prevPath.empty() ? path + ".prev" : prevPath;
        if (std::rename(path.c_str(), prev.c_str()) != 0) {
            std::remove(tmp.c_str());
            return false;
        }
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) return false;
    return true;
}

}  // namespace dolus::util
