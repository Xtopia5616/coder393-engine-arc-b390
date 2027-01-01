#include "server-queue.h"
#include <array>
#include <atomic>
#include <cstdio>
#include <future>
#include <utility>

using namespace std::chrono_literals;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::abort(); } } while (0)

static void ready() {
    server_response r;
    r.add_waiting_task_ids({2, 3, 19});
    r.send(reply(19, 1));
    r.send(reply(3, 2));
    r.send(reply(3, 3));
    CHECK(!r.recv_with_timeout({2}, 0));
    CHECK(r.recv_with_timeout({2, 3}, 0ms)->value == 2);
    CHECK(r.recv(3)->value == 3);
    CHECK(r.recv(19)->value == 1);
    r.send(reply(19, 4));
    r.send(reply(2, 5));
    r.broadcast(reply(-1, 6));
    r.remove_waiting_task_ids({3, 19});
    r.send(reply(3, 7));
    r.add_waiting_task_ids({3, 19});
    CHECK(!r.recv_with_timeout({3, 19}, 0ms));
    CHECK(r.recv(2)->value == 5);
    CHECK(r.recv(2)->value == 6);
    r.send(reply(3, 8));
    r.remove_waiting_task_id(3);
    CHECK(!r.recv_with_timeout({3}, 0ms));
}

static void grouped() {
    server_queue q;
    server_response r;
    server_response_reader reader(q, r, 1);
    std::vector<server_task> tasks;
    for (int id : {2, 10, 18}) tasks.push_back(job(id));
    reader.post_tasks(std::move(tasks));
    auto send = std::async(std::launch::async, [&] {
        r.send(reply(10, 60, 1));
        r.send(reply(18, 70, 2));
        r.send(reply(2, 50, 0));
    });
    auto batch = reader.wait_for_all([] { return false; });
    send.get();
    CHECK(!batch.error && !batch.is_terminated && batch.results.size() == 3);
    CHECK(batch.results[0]->value == 50 && batch.results[1]->value == 60 && batch.results[2]->value == 70);
    CHECK(!reader.has_next());
}

// Exercise shared wakeup paths, including IDs with the same low bits.
// Keep an unrelated result pending while the other streams make progress.
static void concurrent() {
    server_response r;
    constexpr int rounds = 256;
    constexpr std::array<int, 8> ids = {2, 3, 19, 35, 6, 22, 23, 40};
    std::atomic<int> started{0};
    std::vector<std::future<void>> threads;
    r.add_waiting_task_ids({0, 100, 101});
    r.send(reply(0, -1));
    for (auto id : ids) {
        r.add_waiting_task_id(id);
        threads.push_back(std::async(std::launch::async, [&, id] {
            ++started;
            for (int k = 0; k < rounds; ++k) {
                auto data = k % 2 ? r.recv_with_timeout({id}, 5s) : r.recv(id);
                CHECK(data && data->id == id && data->value == k);
            }
            r.remove_waiting_task_id(id);
        }));
    }
    threads.push_back(std::async(std::launch::async, [&] {
        ++started;
        for (int k = 0; k < rounds; ++k) {
            auto data = r.recv({100, 101});
            CHECK(data->id == 100 + k % 2 && data->value == k);
        }
    }));
    while (started != int(threads.size())) std::this_thread::yield();
    for (int k = 0; k < rounds; ++k) {
        r.send(reply(100 + k % 2, k));
        for (auto id : ids) r.send(reply(id, k));
    }
    for (auto & f : threads) f.get();
    CHECK(r.recv(0)->value == -1);
    r.remove_waiting_task_ids({0, 100, 101});
}

static void shutdown() {
    server_response r;
    r.add_waiting_task_ids({11, 12, 13, 14, 15});
    r.send(reply(14, 88));
    auto first = std::async(std::launch::async, [&] { return r.recv(11); });
    auto group = std::async(std::launch::async, [&] { return r.recv({12, 13}); });
    auto timed = std::async(std::launch::async, [&] { return r.recv_with_timeout({15}, 60); });
    r.terminate();
    CHECK(r.recv(14)->value == 88);
    CHECK(r.recv_with_timeout({14}, 0ms)->is_error());
    for (auto * f : {&first, &group, &timed}) {
        auto data = f->get();
        CHECK(data && data->err_type == ERROR_TYPE_UNAVAILABLE);
    }
}

static void timeout() {
    server_queue q;
    server_response r;
    r.add_waiting_task_id(2);
    r.send(reply(2, 17));
    {
        server_response_reader reader(q, r, 1);
        CHECK(reader.polling_interval == 1s);
        reader.polling_interval = 5ms;
        reader.post_task(job(10));
        int polls = 0;
        const auto before = std::chrono::steady_clock::now();
        CHECK(!reader.next([&] {return ++polls == 2;}));
        CHECK(polls == 2 && std::chrono::steady_clock::now() - before >= 5ms);
    }
    CHECK(r.recv(2)->value == 17);
    int cancels = 0;
    q.on_new_task([&](server_task && task, bool yielding) {
        CHECK(!yielding && task.type == SERVER_TASK_TYPE_CANCEL && task.id_target == 10);
        ++cancels;
        return true;
    });
    q.on_update_slots([&] {q.terminate();});
    q.start_loop();
    CHECK(cancels == 1);
}

static server_task cancel_task(int id, int target) {
    auto t = job(id);
    t.type = SERVER_TASK_TYPE_CANCEL;
    t.id_target = target;
    return t;
}

static void deferred() {
    server_queue q;
    for (int i = 1; i <= 4; ++i) {
        auto task = job(i);
        task.id_slot = i;
        q.defer(std::move(task));
    }
    q.post(job(5));
    q.post(cancel_task(6, 1), true);
    CHECK(q.queue_tasks_deferred_size() == 3);
    q.pop_deferred_tasks(3);
    q.post(cancel_task(7, 5), true);
    std::vector<int> seen;
    q.on_new_task([&](server_task && t, bool yielding) {
        CHECK(!yielding);
        seen.push_back(t.id);
        return true;
    });
    q.on_update_slots([&] {q.terminate();});
    q.start_loop();
    CHECK((seen == std::vector<int>{7, 3, 2, 4, 6}));
}

static void cancel() {
    server_queue q;
    server_response r;
    r.add_waiting_task_id(17);
    {
        server_response_reader reader(q, r, 1);
        std::vector<server_task> tasks;
        for (int id : {6, 7}) tasks.push_back(job(id));
        reader.post_tasks(std::move(tasks));
        auto error = reply(6, 1);
        error->err_type = 500;
        r.send(std::move(error));
        r.send(reply(17, 88));
        r.send(reply(7, 42));
        CHECK(reader.next([] {return false;})->is_error());
        CHECK(!reader.has_next());
        reader.stop();
    }
    r.send(reply(7, 43));
    CHECK(!r.recv_with_timeout({6, 7}, 0));
    CHECK(r.recv(17)->value == 88);
    std::unordered_set<int> targets;
    q.on_new_task([&](server_task && t, bool yielding) {
        CHECK(!yielding && t.type == SERVER_TASK_TYPE_CANCEL);
        CHECK(targets.insert(t.id_target).second);
        return true;
    });
    q.on_update_slots([&] {q.terminate();});
    q.start_loop();
    CHECK((targets == std::unordered_set<int>{6, 7}));
}

static void while_yielding() {
    server_queue q;
    std::promise<void> declined;
    const auto main = std::this_thread::get_id();
    std::vector<int> seen;
    q.on_new_task([&](server_task && t, bool yielding) {
        if (yielding) {
            CHECK(std::this_thread::get_id() != main);
            if (t.id == 2) declined.set_value();
            return false;
        }
        seen.push_back(t.id);
        return true;
    });
    int steps = 0;
    q.on_update_slots([&] {
        if (++steps == 1) {
            q.yield_to_queue([&] {
                q.post(job(1));
                q.post(job(2));
                declined.get_future().get();  // 1 is already in the declined list.
                q.post(cancel_task(3, 1), true);
            });
        } else {
            q.terminate();
        }
    });
    q.start_loop();
    CHECK(steps == 2 && seen.size() == 2 && seen.front() == 2 && seen.back() == 3);
}

static void broadcast() {
    server_response r;
    r.add_waiting_task_ids({1, 18, 35, 12, 13});
    constexpr int rounds = 48;
    std::atomic<int> ready{0};
    std::vector<std::future<void>> readers;
    for (int id : {1, 18, 35}) {
        readers.push_back(std::async(std::launch::async, [&, id] {
            for (int k = 0; k < rounds; ++k) {
                ++ready;
                auto data = r.recv(id);
                CHECK(data && data->id == id && data->value == k);
            }
        }));
    }
    readers.push_back(std::async(std::launch::async, [&] {
        for (int k = 0; k < rounds; ++k) {
            ++ready;
            auto a = r.recv({12, 13});
            auto b = r.recv({12, 13});
            CHECK(a->value == k && b->value == k && a->id != b->id);
        }
    }));
    for (int k = 0; k < rounds; ++k) {
        while (ready < (k+1)*4) std::this_thread::yield();
        r.broadcast(reply(-1, k));
    }
    for (auto & task : readers) task.get();
    CHECK(!r.recv_with_timeout({1, 18, 35, 12, 13}, 0ms));
}

// Cancellations of an entire reader must not remove another reader's
// responses. Producers are allowed to discover a cancellation late.
static void late_send() {
    server_response r;
    constexpr int batches = 128;
    r.add_waiting_task_id(4);
    for (int i = 0; i < batches; ++i) {
        r.add_waiting_task_ids({1, 18});
        r.send(reply(4, i));
        std::promise<void> assigned;
        auto late = std::async(std::launch::async, [&] {
            r.send(reply(1, 51));
            assigned.set_value();
            r.send(reply(18, 52));
        });
        assigned.get_future().get();
        r.remove_waiting_task_ids({1, 18});
        late.get();
        CHECK(!r.recv_with_timeout({1, 18}, 0ms));
    }
    for (int i = 0; i < batches; ++i) {
        auto next = r.recv(4);
        CHECK(next->value == i && next->id == 4);
    }
}

static void admission() {
    for (int mode : {0, 1, 2}) {
        server_queue q;
        const auto main = std::this_thread::get_id();
        std::vector<int> seen;
        int flushes = 0, updates = 0;
        q.post(job(1));
        q.on_new_task([&](server_task && task, bool yielding) {
            CHECK(!yielding && std::this_thread::get_id() == main);
            seen.push_back(task.id);
            return true;
        });
        q.on_flush_idle([&] {
            CHECK(std::this_thread::get_id() == main);
            ++flushes;
            if (flushes == 1) {
                CHECK((seen == std::vector<int>{1}));
                // Simulate a client arriving before the copy finishes.
                std::thread client([&] {
                    q.post(job(2));
                    q.post(job(3));
                    q.post(cancel_task(4, 2), true);
                    if (mode == 2) q.terminate();
                });
                client.join();  // no queue lock across the callback
            }
            return mode != 0;
        });
        q.on_update_slots([&] {
            CHECK(++updates <= 2 && flushes == updates);
            if (mode == 0 && updates == 1) {
                CHECK((seen == std::vector<int>{1}));
                return;
            }
            CHECK((seen == std::vector<int>{1, 4, 3}));
            q.terminate();
        });
        q.start_loop();
        CHECK(updates == (mode == 0 ? 2 : mode == 1 ? 1 : 0));
        CHECK(flushes == (mode == 0 ? 2 : 1));
    }
}

static void arrivals() {
    // Use an already posted task to test the wakeup predicate without
    // guessing how long a thread takes to run on the host scheduler.
    for (int mode : {0, 1, 2}) {
        server_queue q;
        std::vector<int> seen;
        int queries = 0, updates = 0;
        q.post(job(1));
        q.on_new_task([&](server_task && task, bool yielding) {
            CHECK(!yielding);
            seen.push_back(task.id);
            return true;
        });
        q.on_arrival_window([&] {
            if (++queries == 1) {
                if (mode == 0) return 1000; // timeout and run the first task
                if (mode == 1) q.post(job(2));
                if (mode == 2) q.terminate();
                return 1000000;
            }
            return 0;
        });
        q.on_update_slots([&] {
            ++updates;
            CHECK(seen == (mode == 1 ? std::vector<int>{1, 2} : std::vector<int>{1}));
            q.terminate();
        });
        q.start_loop();
        CHECK(queries == (mode == 1 ? 2 : 1));
        CHECK(updates == (mode == 2 ? 0 : 1));
    }
}

int main(int argc, char ** argv) {
    CHECK(argc == 2);
    const std::string name = argv[1];
    if      (name == "ready")      ready();
    else if (name == "grouped")    grouped();
    else if (name == "concurrent") concurrent();
    else if (name == "shutdown")   shutdown();
    else if (name == "timeout")    timeout();
    else if (name == "deferred")   deferred();
    else if (name == "cancel")     cancel();
    else if (name == "yield")      while_yielding();
    else if (name == "broadcast")  broadcast();
    else if (name == "late_send")  late_send();
    else if (name == "admission")  admission();
    else if (name == "arrivals")   arrivals();
    else return 2;
}
