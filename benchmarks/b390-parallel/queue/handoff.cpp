// CPU-only result delivery study. No token generation or HTTP.
#include "server-queue.h"
#include <chrono>
#include <cstdio>
#include <ctime>
#include <future>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

using namespace std::chrono_literals;
using steady = std::chrono::steady_clock;

static double cpu_ms() {
#ifdef _WIN32
    FILETIME created, exited, kernel, user;
    GGML_ASSERT(GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user));
    auto value = [](FILETIME t) {
        return (uint64_t(t.dwHighDateTime) << 32) + t.dwLowDateTime;
    };
    return (value(kernel) + value(user)) / 10000.;
#else
    return 1000. * std::clock() / CLOCKS_PER_SEC;
#endif
}

struct clock_pair {
    steady::time_point start = steady::now();
    double cpu = cpu_ms();

    void report(const char * name, int readers, int replies) const {
        const double ms = std::chrono::duration<double, std::milli>(steady::now() - start).count();
        std::printf("%s %d %d %.3f %.3f\n", name, readers, replies, ms, cpu_ms() - cpu);
    }
};

// One outstanding reply belongs to someone who is not reading yet.
static void held() {
    server_response q;
    q.add_waiting_task_ids({1, 2});
    q.send(reply(1, 40));
    std::promise<void> ready;
    auto thread = std::async(std::launch::async, [&] {
        ready.set_value();
        auto a = q.recv(2);
        GGML_ASSERT(a && a->id == 2 && a->value == 42);
    });
    ready.get_future().get();
    clock_pair timer;
    std::this_thread::sleep_for(400ms);
    q.send(reply(2, 42));
    thread.get();
    auto peer = q.recv(1);
    GGML_ASSERT(peer && peer->value == 40);
    timer.report("held", 2, 2);
}

// Use one producer and one timed reader per request. The producer sends a
// single reply or a batch, then blocks until every recipient acknowledges it.
static void transfer(int readers, int stride, bool burst, int messages, bool measure) {
    server_response q;
    std::mutex mu;
    std::condition_variable ack;
    int delivered = 0, ready = 0;
    std::vector<std::thread> threads;
    for (int i = 0; i < readers; ++i) {
        const int id = i*stride + 1;
        q.add_waiting_task_id(id);
        threads.emplace_back([&, id, i] {
            {
                std::lock_guard<std::mutex> guard(mu);
                ++ready;
                ack.notify_one();
            }
            const std::unordered_set<int> ids{id};
            for (int j = i; j < messages; j += readers) {
                auto event = q.recv_with_timeout(ids, 30);
                GGML_ASSERT(event && event->id == id && event->value == j);
                std::lock_guard<std::mutex> guard(mu);
                ++delivered;
                ack.notify_one();
            }
        });
    }
    std::unique_lock<std::mutex> lock(mu);
    ack.wait(lock, [&] { return ready == readers; });
    clock_pair timer;
    for (int k = 0; k < messages; ++k) {
        q.send(reply(k % readers * stride + 1, k));
        if (!burst || (k+1) % readers == 0) {
            ack.wait(lock, [&] { return delivered == k+1; });
        }
    }
    GGML_ASSERT(delivered == messages);
    if (measure) timer.report(burst ? "burst" : stride == 1 ? "round" : "same", readers, messages);
    lock.unlock();
    for (auto & thread : threads) thread.join();
}

int main() {
    transfer(4, 1, false, 128, false);
    held();
    for (int n : {1, 4, 16}) {
        transfer(n, 1, false, 4096, true);
        if (n > 1) transfer(n, 1, true, 4096, true);
    }
    // Keep the same low bits. IDs sharing a wakeup path must stay isolated.
    transfer(16, 16, false, 4096, true);
}
