// ======================================================================
// Dolus 3.0 — src/util/input.h
// ======================================================================
// 책임: 비동기 stdin 줄 읽기 쓰레드. 분석·학습 같은 장시간 작업 중에도 stop/status 입력을 받는다.
//
// 포함할 내용:
//   - class AsyncInput { start(), stop(), bool poll(std::string& line), bool wait_line(std::string&) }
//   - 전역 인스턴스 1개 (std::cin은 이 쓰레드만 읽는다)
//   - bool stdin_is_terminal() (GUI 연결이면 false → 배너·프롬프트 생략)
//
// 사용처: cli/play_session.h, cli/train_cli.h, cli/uci.h, train/train_loop.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::util, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <atomic>
#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif
#include <cstdio>
#include <condition_variable>
#include <deque>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>

namespace dolus::util {

// 표준 입력을 별도 쓰레드에서 줄 단위로 읽어 큐에 쌓는다.
// 탐색·학습처럼 오래 걸리는 작업 중에도 "stop" 같은 입력을 받을 수 있게 한다.
// start() 이후에는 std::cin 을 이 클래스만 읽어야 한다.
// 쓰레드를 만들 수 없는 환경에서는 동기 읽기로 대체된다(이때 poll 은 항상 false).
// 표준 입력이 터미널인가 (GUI·파이프 연결이면 false)
inline bool stdin_is_terminal() {
#if defined(_WIN32)
    return _isatty(_fileno(stdin)) != 0;
#else
    return isatty(fileno(stdin)) != 0;
#endif
}

class AsyncInput {
public:
    static AsyncInput& instance() {
        // 의도적으로 해제하지 않는다: 종료 시 읽기 쓰레드가 해제된 객체에 접근하는 것을 막기 위함
        static AsyncInput* inst = new AsyncInput();
        return *inst;
    }

    void start() {
        std::lock_guard<std::mutex> lk(m_);
        if (started_) return;
        started_ = true;
        try {
            std::thread([this] { reader(); }).detach();
            threaded_ = true;
        } catch (...) {
            threaded_ = false;
        }
    }

    bool threaded() const { return threaded_; }

    // 한 줄을 기다린다. 입력이 끝났고 큐가 비었으면 false
    bool wait_line(std::string& out) {
        if (!threaded_) {
            if (!std::getline(std::cin, out)) return false;
            return true;
        }
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [this] { return !q_.empty() || eof_; });
        if (q_.empty()) return false;
        out = q_.front();
        q_.pop_front();
        return true;
    }

    // 대기 중인 입력에 "stop" 이 있으면 그 줄을 소비하고 true.
    // 다른 명령은 큐에 남겨 두어 탐색이 끝난 뒤 차례대로 실행되게 한다.
    bool poll_stop() {
        if (!threaded_) return false;
        std::lock_guard<std::mutex> lk(m_);
        for (auto it = q_.begin(); it != q_.end(); ++it)
            if (trim(*it) == "stop") {
                q_.erase(it);
                return true;
            }
        return false;
    }

    // 대기 중인 첫 줄을 꺼낸다 (없으면 false, 기다리지 않음)
    bool try_pop(std::string& out) {
        if (!threaded_) return false;
        std::lock_guard<std::mutex> lk(m_);
        if (q_.empty()) return false;
        out = q_.front();
        q_.pop_front();
        return true;
    }

    bool eof() const { return eof_; }

private:
    AsyncInput() = default;

    void reader() {
        std::string line;
        while (std::getline(std::cin, line)) {
            {
                std::lock_guard<std::mutex> lk(m_);
                q_.push_back(line);
            }
            cv_.notify_all();
        }
        eof_ = true;
        cv_.notify_all();
    }

    static std::string trim(const std::string& s) {
        const size_t b = s.find_first_not_of(" \t\r\n");
        if (b == std::string::npos) return "";
        const size_t e = s.find_last_not_of(" \t\r\n");
        return s.substr(b, e - b + 1);
    }

    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::string> q_;
    std::atomic<bool> eof_{false};
    bool started_ = false;
    bool threaded_ = false;
};

}  // namespace dolus::util
