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

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace dolus::util {

// TODO: 구현 (docs/DESIGN.md §10 로드맵 참조)

}  // namespace dolus::util
