#pragma once

// Minimal Vulkan harness for one actual B390 compute pipeline. All bindings
// share a coherent allocation. Upload the entire fixture, wait for the shader,
// then copy it back so tests can check outputs and sentinels on the CPU.
#include <vulkan/vulkan.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <vector>

namespace b390_test {
constexpr auto compute = vk::ShaderStageFlagBits::eCompute;
struct field {
    vk::DeviceSize offset;
    vk::DeviceSize bytes;
};

class kernel {
    vk::UniqueDevice device;
    vk::Queue queue;
    vk::UniqueDeviceMemory memory;
    vk::UniqueBuffer buffer;
    vk::UniqueDescriptorSetLayout layout;
    vk::UniqueDescriptorPool pool;
    vk::DescriptorSet set;
    vk::UniquePipelineLayout pl;
    vk::UniquePipeline pipeline;
    vk::UniqueCommandPool commands;
    const size_t bytes;

public:
    template<size_t N>
    kernel(vk::PhysicalDevice gpu, size_t size, std::initializer_list<field> fields,
           const uint32_t (&shader)[N], bool matrix = false) : bytes(size) {
        const auto families = gpu.getQueueFamilyProperties();
        uint32_t family = 0;
        while (family < families.size() && !(families[family].queueFlags & vk::QueueFlagBits::eCompute)) ++family;
        if (family == families.size()) throw std::runtime_error("No compute queue");
        float priority = 1;
        vk::DeviceQueueCreateInfo queue_info({}, family, 1, &priority);
        vk::PhysicalDeviceFeatures features;
        features.shaderInt16 = true;
        vk::PhysicalDevice16BitStorageFeatures s16;
        s16.storageBuffer16BitAccess = true;
        vk::PhysicalDeviceVulkan13Features v13;
        v13.maintenance4 = true;
        s16.pNext = &v13;
        vk::DeviceCreateInfo device_info({}, 1, &queue_info);
        device_info.pNext = &s16;
        device_info.pEnabledFeatures = &features;

        const char * extension = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
        vk::PhysicalDeviceVulkan12Features v12;
        vk::PhysicalDeviceCooperativeMatrixFeaturesKHR coop;
        if (matrix) {
            device_info.enabledExtensionCount = 1;
            device_info.ppEnabledExtensionNames = &extension;
            v13.subgroupSizeControl = true;
            v13.computeFullSubgroups = true;
            v13.pNext = &v12;
            v12.shaderFloat16 = true;
            v12.shaderInt8 = true;
            v12.storageBuffer8BitAccess = true;
            v12.vulkanMemoryModel = true;
            v12.pNext = &coop;
            coop.cooperativeMatrix = true;
        }
        device = gpu.createDeviceUnique(device_info);
        queue = device->getQueue(family, 0);
        buffer = device->createBufferUnique({{}, bytes, vk::BufferUsageFlagBits::eStorageBuffer});
        const auto req = device->getBufferMemoryRequirements(*buffer);
        const auto props = gpu.getMemoryProperties();
        const auto flags = vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
        for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) && (props.memoryTypes[i].propertyFlags & flags) == flags) {
                memory = device->allocateMemoryUnique({req.size, i});
                break;
            }
        }
        if (!memory) throw std::runtime_error("No coherent memory");
        device->bindBufferMemory(*buffer, *memory, 0);

        constexpr auto type = vk::DescriptorType::eStorageBuffer;
        const uint32_t count = static_cast<uint32_t>(fields.size());
        std::vector<vk::DescriptorSetLayoutBinding> descriptions(count);
        for (uint32_t i = 0; i < count; ++i) descriptions[i] = vk::DescriptorSetLayoutBinding(i, type, 1, compute);
        layout = device->createDescriptorSetLayoutUnique({{}, count, descriptions.data()});
        vk::DescriptorPoolSize pool_size(type, count);
        pool = device->createDescriptorPoolUnique({{}, 1, 1, &pool_size});
        set = device->allocateDescriptorSets({*pool, 1, &*layout})[0];
        const auto alignment = gpu.getProperties().limits.minStorageBufferOffsetAlignment;
        uint32_t binding = 0;
        for (field f : fields) {
            if (f.offset >= bytes || !f.bytes || f.bytes > bytes - f.offset ||
                    f.offset % alignment) {
                throw std::runtime_error("Invalid fixture binding");
            }
            vk::DescriptorBufferInfo view(*buffer, f.offset, f.bytes);
            vk::WriteDescriptorSet write(set, binding++, 0, 1, type, nullptr, &view);
            device->updateDescriptorSets(1, &write, 0, nullptr);
        }

        vk::PushConstantRange range(compute, 0, 16 * sizeof(uint32_t));
        pl = device->createPipelineLayoutUnique({{}, 1, &*layout, 1, &range});
        auto module = device->createShaderModuleUnique({{}, sizeof(shader), shader});
        vk::PipelineShaderStageCreateInfo stage({}, compute, *module, "main");
        vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo required(16);
        if (matrix) stage.pNext = &required;
        pipeline = device->createComputePipelineUnique({}, {{}, stage, *pl}).value;
        commands = device->createCommandPoolUnique({{}, family});
    }

    template<class Fixture>
    void run(Fixture & f, const uint32_t (&pc)[16], uint32_t x, uint32_t y, uint32_t z) {
        if (bytes != sizeof(f)) throw std::runtime_error("Changed fixture size");
        std::memcpy(device->mapMemory(*memory, 0, bytes), &f, bytes);
        device->unmapMemory(*memory);
        auto cb = device->allocateCommandBuffersUnique({*commands, vk::CommandBufferLevel::ePrimary, 1});
        auto & cmd = *cb[0];
        cmd.begin(vk::CommandBufferBeginInfo{});
        cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
        cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *pl, 0, 1, &set, 0, nullptr);
        cmd.pushConstants(*pl, compute, 0, sizeof(pc), pc);
        cmd.dispatch(x, y, z);
        vk::MemoryBarrier done(vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eHostRead);
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eHost,
                            {}, 1, &done, 0, nullptr, 0, nullptr);
        cmd.end();
        vk::SubmitInfo submit;
        submit.setCommandBuffers(cmd);
        queue.submit(submit);
        queue.waitIdle();
        std::memcpy(&f, device->mapMemory(*memory, 0, bytes), bytes);
        device->unmapMemory(*memory);
    }
};

template<class Test>
int on_device(const char * name, Test test) try {
    vk::ApplicationInfo app(name, 1, nullptr, 0, VK_API_VERSION_1_3);
    auto instance = vk::createInstanceUnique({{}, &app});
    for (auto gpu : instance->enumeratePhysicalDevices()) {
        const auto props = gpu.getProperties();
        if (props.vendorID != 0x8086 || !std::strstr(props.deviceName.data(), "B390")) continue;
        std::puts(props.deviceName.data());
        test(gpu);
        return 0;
    }
    throw std::runtime_error("This test requires an Intel Arc B390");
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
} // namespace b390_test
