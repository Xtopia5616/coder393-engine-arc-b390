// Dispatch the same SPIR-V as ggml-vulkan on a small, synthetic Q4_0 cache.
// No model, server, shader reimplementation on the device or inference logs.
#include "v46_spv.h"
#include <vulkan/vulkan.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace {
constexpr uint32_t nq = 257, kv = 512, heads = 2, capacity = 768, tile = 128;
constexpr uint32_t blocks = 4, stride = blocks * 9, width = 128;
constexpr auto storage = vk::BufferUsageFlagBits::eStorageBuffer;
constexpr auto compute = vk::ShaderStageFlagBits::eCompute;

struct fixture {
    uint16_t k[capacity][heads][blocks][9];
    uint16_t v[capacity][heads][blocks][9];
    uint16_t mask[nq][kv];
    uint8_t ko[heads][kv][width];
    uint8_t vo[heads][kv/tile][width][tile];
    float scales[heads][kv/tile][8];
    int32_t map[kv];
};

// Exact powers of two in half precision. Tile 0 is positive, tile 1 contains
// larger negative than positive scales, tile 2 has just one negative row and
// tile 3 has no live rows. A negative scale reverses the signed nibble.
int factor(bool value, int h, int col, int block) {
    const int base = 1 << (int(value) + h + (block & 1));
    if (col >= 256) return -base;
    if (col >= 128 && col % 2 == 0) return -2*base;
    return base;
}

int nibble(bool value, int col, int block, int channel) {
    return ((col + 3*block + 5*channel + int(value)) % 16) - 8;
}

void prepare(fixture & f) {
    std::memset(&f, 0, sizeof(f));
    // Fill every inactive row with data that would dominate the live scales.
    std::memset(f.k, 0x50, sizeof(f.k));
    std::memset(f.v, 0x50, sizeof(f.v));
    for (auto & row : f.mask) std::fill_n(row, kv, uint16_t(0xfc00)); // -inf
    std::fill_n(f.map, kv, -1);
    for (int col = 0; col <= 256; ++col) {
        const int src = f.map[col] = 600 - 2*col; // scattered, reverse physical order
        f.mask[col ? nq-1 : 0][col] = 0;
        for (int h = 0; h < int(heads); ++h) {
            for (int b = 0; b < int(blocks); ++b) {
                for (bool value : {false, true}) {
                    auto * q = value ? f.v[src][h][b] : f.k[src][h][b];
                    const int d = factor(value, h, col, b);
                    q[0] = uint16_t((d < 0 ? 0x8000 : 0) | ((15 + std::ilogb(std::abs(d))) << 10));
                    for (int j = 0; j < 8; ++j) {
                        const auto code = [&](int c) { return nibble(value, col, b, c) + 8; };
                        q[j+1] = uint16_t(code(2*j) | (code(2*j+1) << 8) |
                                           (code(16+2*j) << 4) | (code(17+2*j) << 12));
                    }
                }
            }
        }
    }
    f.map[257] = 86; // allocated but invisible
    f.map[258] = capacity; // invalid even with a visible mask entry
    f.mask[0][258] = f.mask[nq-1][259] = 0;
    std::memset(f.ko, 0xa5, sizeof(f.ko));
    std::memset(f.vo, 0xa5, sizeof(f.vo));
}

void verify(const fixture & f) {
    unsigned wrong_scales = 0, wrong_bytes = 0;
    for (int h = 0; h < int(heads); ++h) {
        for (int t = 0; t < int(kv/tile); ++t) {
            const int start = t*tile;
            int maxima[5] = {};
            for (int i = start; i < start+int(tile) && i <= 256; ++i) {
                for (int b = 0; b < int(blocks); ++b) {
                    maxima[0] = std::max(maxima[0], std::abs(factor(false, h, i, b)));
                    maxima[b+1] = std::max(maxima[b+1], std::abs(factor(true, h, i, b)));
                }
            }
            for (int j = 0; j < 5; ++j) {
                const float actual = f.scales[h][t][j ? j+3 : 0];
                if (!(std::abs(actual - maxima[j]/15.0f) < 1e-6f)) ++wrong_scales;
            }
            for (int i = start; i < start+int(tile); ++i) {
                for (int c = 0; c < int(width); ++c) {
                    const int b = c/32;
                    const auto expected = [&](bool value) -> uint8_t {
                        if (i > 256) return 0;
                        const int raw = nibble(value, i, b, c%32) * factor(value, h, i, b);
                        return uint8_t(int(std::nearbyint(raw*15.0f / maxima[value ? b+1 : 0])));
                    };
                    wrong_bytes += f.ko[h][i][c] != expected(false);
                    wrong_bytes += f.vo[h][t][c][i-start] != expected(true);
                }
            }
        }
    }
    std::printf("scale mismatches %u/40, packed byte mismatches %u/%zu\n",
                wrong_scales, wrong_bytes, sizeof(f.ko) + sizeof(f.vo));
    if (wrong_scales || wrong_bytes) throw std::runtime_error("Q4_0 row packing differs from CPU reference");
}

void dispatch(vk::PhysicalDevice gpu, fixture & f) {
    auto families = gpu.getQueueFamilyProperties();
    uint32_t family = 0;
    while (family < families.size() && !(families[family].queueFlags & vk::QueueFlagBits::eCompute)) ++family;
    if (family == families.size()) throw std::runtime_error("No compute queue");
    float priority = 1;
    vk::DeviceQueueCreateInfo queue_info({}, family, 1, &priority);
    vk::PhysicalDeviceFeatures features;
    features.shaderInt16 = true;
    vk::PhysicalDeviceVulkan13Features v13;
    v13.maintenance4 = true;
    vk::PhysicalDevice16BitStorageFeatures s16;
    s16.storageBuffer16BitAccess = true;
    s16.pNext = &v13;
    vk::DeviceCreateInfo device_info({}, 1, &queue_info);
    device_info.pNext = &s16;
    device_info.pEnabledFeatures = &features;
    auto device = gpu.createDeviceUnique(device_info);
    const auto queue = device->getQueue(family, 0);

    vk::UniqueDeviceMemory memory;
    auto buffer = device->createBufferUnique({{}, sizeof(f), storage});
    const auto req = device->getBufferMemoryRequirements(*buffer);
    const auto props = gpu.getMemoryProperties();
    auto flags = vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((req.memoryTypeBits & (1u<<i)) && (props.memoryTypes[i].propertyFlags & flags) == flags) {
            memory = device->allocateMemoryUnique({req.size, i});
            break;
        }
    }
    if (!memory) throw std::runtime_error("No coherent memory");
    device->bindBufferMemory(*buffer, *memory, 0);
    std::memcpy(device->mapMemory(*memory, 0, sizeof(f)), &f, sizeof(f));
    device->unmapMemory(*memory);

    constexpr auto type = vk::DescriptorType::eStorageBuffer;
#define FIELD(member) vk::DescriptorBufferInfo(*buffer, offsetof(fixture, member), sizeof(f.member))
    const vk::DescriptorBufferInfo bindings[] = {
        FIELD(k), FIELD(v), FIELD(mask), FIELD(ko), FIELD(vo), FIELD(scales), FIELD(map)
    };
#undef FIELD
    constexpr uint32_t count = sizeof(bindings)/sizeof(bindings[0]);
    std::array<vk::DescriptorSetLayoutBinding, count> descriptions{};
    for (uint32_t i = 0; i < count; ++i) descriptions[i] = vk::DescriptorSetLayoutBinding(i, type, 1, compute);
    auto layout = device->createDescriptorSetLayoutUnique({{}, count, descriptions.data()});
    vk::DescriptorPoolSize pool_size(type, count);
    auto pool = device->createDescriptorPoolUnique({{}, 1, 1, &pool_size});
    const auto set = device->allocateDescriptorSets({*pool, 1, &*layout})[0];
    for (uint32_t i = 0; i < count; ++i) {
        vk::WriteDescriptorSet write(set, i, 0, 1, type, nullptr, &bindings[i]);
        device->updateDescriptorSets(1, &write, 0, nullptr);
    }

    // The last four words are float scale (unused), has_mask, physical extent and padding.
    const uint32_t pc[] = {nq, kv, 32, heads, 16, 0, 0, kv,
                           heads*stride, stride, heads*stride, stride, 0, 3, capacity, 0};
    vk::PushConstantRange range(compute, 0, sizeof(pc));
    auto pl = device->createPipelineLayoutUnique({{}, 1, &*layout, 1, &range});
    auto module = device->createShaderModuleUnique({{}, sizeof(spv_b390_kv_i8_rows), spv_b390_kv_i8_rows});
    vk::PipelineShaderStageCreateInfo stage({}, compute, *module, "main");
    auto pipeline = device->createComputePipelineUnique({}, {{}, stage, *pl}).value;
    auto commands = device->createCommandPoolUnique({{}, family});
    auto cb = device->allocateCommandBuffers({*commands, vk::CommandBufferLevel::ePrimary, 1})[0];
    cb.begin(vk::CommandBufferBeginInfo{});
    cb.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
    cb.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *pl, 0, 1, &set, 0, nullptr);
    cb.pushConstants(*pl, compute, 0, sizeof(pc), pc);
    cb.dispatch(kv/tile, heads, 1);
    vk::MemoryBarrier done(vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eHostRead);
    cb.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eHost,
                       {}, 1, &done, 0, nullptr, 0, nullptr);
    cb.end();
    vk::SubmitInfo submit;
    submit.setCommandBuffers(cb);
    queue.submit(submit);
    queue.waitIdle();
    std::memcpy(&f, device->mapMemory(*memory, 0, sizeof(f)), sizeof(f));
    device->unmapMemory(*memory);
}
} // namespace

int main() try {
    vk::ApplicationInfo app("test_pack_rows", 1, nullptr, 0, VK_API_VERSION_1_3);
    auto instance = vk::createInstanceUnique({{}, &app});
    for (auto gpu : instance->enumeratePhysicalDevices()) {
        const auto props = gpu.getProperties();
        if (props.vendorID != 0x8086 || !std::strstr(props.deviceName.data(), "B390")) continue;
        std::puts(props.deviceName.data());
        auto data = std::make_unique<fixture>();
        prepare(*data);
        dispatch(gpu, *data);
        verify(*data);
        return 0;
    }
    throw std::runtime_error("This test requires an Intel Arc B390");
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
