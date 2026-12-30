// Disk-persisted VkPipelineCache (opt-in via CODER_VK_CACHE=1, path via CODER_VK_CACHE_PATH).
// Flushes immediately after any slow compile (>15 ms) so even terminated processes keep the cache!
#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace v33_pcache {
struct entry_t {
    vk::PipelineCache cache = nullptr;
    std::mutex mtx;
    std::string path;
    bool enabled = false;
    bool dirty = false;
};

static std::string cache_path() {
    if (const char *p = getenv("CODER_VK_CACHE_PATH")) return p;
    return "vk_pipeline_cache.bin";
}

static bool enabled() {
    static bool e = []() {
        const char *v = getenv("CODER_VK_CACHE");
        return v && atoi(v) > 0;
    }();
    return e;
}

static entry_t & get(vk_device &dev) {
    static std::mutex g_mtx;
    static std::unordered_map<vk_device_struct*, std::unique_ptr<entry_t>> g_map;
    std::lock_guard<std::mutex> gl(g_mtx);
    auto it = g_map.find(dev.get());
    if (it != g_map.end()) return *it->second;
    auto up = std::make_unique<entry_t>();
    up->enabled = enabled();
    if (up->enabled) {
        up->path = cache_path();
        std::vector<uint8_t> init_data;
        {
            std::ifstream f(up->path, std::ios::binary | std::ios::ate);
            if (f) {
                std::streamsize sz = f.tellg();
                if (sz > 0 && sz < (256ll << 20)) {
                    f.seekg(0);
                    init_data.resize((size_t)sz);
                    f.read((char*)init_data.data(), sz);
                }
            }
        }
        vk::PipelineCacheCreateInfo ci({}, init_data.size(), init_data.empty() ? nullptr : init_data.data());
        try {
            up->cache = dev->device.createPipelineCache(ci);
            GGML_LOG_INFO("B390 V3.3 VkPipelineCache loaded %zu bytes from %s\n", init_data.size(), up->path.c_str());
        } catch (...) {
            up->cache = dev->device.createPipelineCache(vk::PipelineCacheCreateInfo{});
        }
    }
    entry_t &ref = *up;
    g_map.emplace(dev.get(), std::move(up));
    return ref;
}

static void save(vk_device &dev, entry_t &e) {
    if (!e.enabled || !e.cache) return;
    try {
        std::vector<uint8_t> blob = dev->device.getPipelineCacheData(e.cache);
        if (!blob.empty()) {
            std::string tmp = e.path + ".tmp";
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (f) {
                f.write((const char*)blob.data(), (std::streamsize)blob.size());
                f.close();
                std::remove(e.path.c_str());
                std::rename(tmp.c_str(), e.path.c_str());
                e.dirty = false;
            }
        }
    } catch (...) {}
}

static vk::Pipeline create_pipe(vk_device &dev, const vk::ComputePipelineCreateInfo &ci) {
    entry_t &e = get(dev);
    if (!e.enabled || !e.cache) {
        return dev->device.createComputePipeline(VK_NULL_HANDLE, ci).value;
    }
    auto t0 = std::chrono::steady_clock::now();
    vk::Pipeline p = dev->device.createComputePipeline(e.cache, ci).value;
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    if (ms >= 15) {
        std::lock_guard<std::mutex> lk(e.mtx);
        save(dev, e);
    }
    return p;
}

static void flush_if_enabled(vk_device_struct *dev_raw) {
    (void)dev_raw; // Saved on every slow compile; safe across process exit/terminate.
}
} // namespace v33_pcache
