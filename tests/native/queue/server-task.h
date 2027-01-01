#pragma once
// Test-only task payloads. Use both the queue interface and implementation
// from the prepared engine, without loading a model, network or GPU.
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#define GGML_ASSERT(condition) do { if (!(condition)) std::abort(); } while (false)

inline int64_t ggml_time_us() {
    using namespace std::chrono;
    return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}
inline int64_t ggml_time_ms() { return ggml_time_us() / 1000; }

struct common_chat_session {};
struct task_result_state {
    explicit task_result_state(common_chat_session = {}) {}
};
enum server_task_type { SERVER_TASK_TYPE_COMPLETION, SERVER_TASK_TYPE_CANCEL, SERVER_TASK_TYPE_METRICS };

struct server_task {
    explicit server_task(server_task_type kind = SERVER_TASK_TYPE_COMPLETION) : type(kind) {}
    server_task_type type;
    int id = -1, id_slot = -1, id_target = -1;
    size_t index = 0;
    std::vector<server_task> child_tasks;
    bool is_parent() const { return !child_tasks.empty(); }

    static std::unordered_set<int> get_list_id(const std::vector<server_task> & tasks) {
        std::unordered_set<int> ids;
        for (const auto & t : tasks) {
            ids.insert(t.id);
            for (const auto & child : t.child_tasks) ids.insert(child.id);
        }
        return ids;
    }
};

constexpr int ERROR_TYPE_UNAVAILABLE = 503;
struct server_task_result {
    int id = -1;
    size_t index = 0;
    int value = 0, err_type = 0;
    std::string err_msg;
    bool is_error() const { return err_type != 0; }
    bool is_stop() const { return true; }
    void update(task_result_state &) {}
    server_task_result * clone() const { return new server_task_result(*this); }
};
using server_task_result_error = server_task_result;
using server_task_result_ptr = std::unique_ptr<server_task_result>;

inline server_task_result_ptr reply(int id, int value, size_t index = 0) {
    auto r = std::make_unique<server_task_result>();
    r->id = id;
    r->value = value;
    r->index = index;
    return r;
}

inline server_task job(int id) {
    server_task task;
    task.id = id;
    return task;
}
