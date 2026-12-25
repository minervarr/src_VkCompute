// SPDX-License-Identifier: AGPL-3.0-only
// Context: Vulkan loader opened with dlopen, instance, device enumeration into Capabilities.
#include "vkc/context.hh"

#include "internal.hh"

namespace vkc {

Status ContextCore::load_instance_fns() {
    auto gi = [&](const char* n) { return f.gipa(instance, n); };
#define VKC_LOAD(field, name) f.field = reinterpret_cast<PFN_##name>(gi(#name))
    VKC_LOAD(destroy_instance, vkDestroyInstance);
    VKC_LOAD(enum_devices, vkEnumeratePhysicalDevices);
    VKC_LOAD(props2, vkGetPhysicalDeviceProperties2);
    VKC_LOAD(feats2, vkGetPhysicalDeviceFeatures2);
    VKC_LOAD(mem_props, vkGetPhysicalDeviceMemoryProperties);
    VKC_LOAD(mem_props2, vkGetPhysicalDeviceMemoryProperties2);
    VKC_LOAD(queue_props, vkGetPhysicalDeviceQueueFamilyProperties);
    VKC_LOAD(dev_exts, vkEnumerateDeviceExtensionProperties);
    VKC_LOAD(create_device, vkCreateDevice);
    VKC_LOAD(get_device_proc, vkGetDeviceProcAddr);
#undef VKC_LOAD
    if (!f.enum_devices || !f.props2 || !f.feats2 || !f.mem_props || !f.mem_props2 || !f.queue_props || !f.dev_exts ||
        !f.create_device || !f.get_device_proc)
        return Status{Code::Unavailable, "loader lacks required Vulkan 1.1 entry points"};
    return Status{};
}

Context::Context() : impl_(std::make_shared<ContextCore>()) {}
Context::~Context() = default;

Result<std::unique_ptr<Context>> Context::create() {
    std::unique_ptr<Context> ctx(new Context());
    ContextCore& im = *ctx->impl_;
    im.lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!im.lib) return Status{Code::Unavailable, "cannot open libvulkan.so.1: no Vulkan loader installed"};
    im.f.gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(im.lib, "vkGetInstanceProcAddr"));
    if (!im.f.gipa) return Status{Code::Unavailable, "libvulkan.so.1 has no vkGetInstanceProcAddr"};
    auto g0 = [&](const char* n) { return im.f.gipa(VK_NULL_HANDLE, n); };
    im.f.create_instance = reinterpret_cast<PFN_vkCreateInstance>(g0("vkCreateInstance"));
    im.f.instance_version = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(g0("vkEnumerateInstanceVersion"));
    if (!im.f.create_instance) return Status{Code::Unavailable, "loader lacks vkCreateInstance"};
    std::uint32_t iv = VK_API_VERSION_1_0;
    if (im.f.instance_version) im.f.instance_version(&iv);
    if (iv < VK_API_VERSION_1_1) return Status{Code::Unavailable, "Vulkan instance version is below 1.1"};
    VkApplicationInfo app = sty<VkApplicationInfo>(VK_STRUCTURE_TYPE_APPLICATION_INFO);
    app.pApplicationName = "vk_compute"; app.pEngineName = "vk_compute";
    app.apiVersion = std::min<std::uint32_t>(iv, VK_API_VERSION_1_3);
    VkInstanceCreateInfo ci = sty<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
    ci.pApplicationInfo = &app;
    VkResult r = im.f.create_instance(&ci, nullptr, &im.instance);
    if (r != VK_SUCCESS) return Status{Code::Unavailable, "vkCreateInstance failed (VkResult " + std::to_string(static_cast<int>(r)) + ")"};
    if (Status st = im.load_instance_fns(); !st.ok()) return st;
    std::uint32_t n = 0;
    im.f.enum_devices(im.instance, &n, nullptr);
    if (n == 0) return Status{Code::Unavailable, "Vulkan is present but reports no physical device"};
    im.pds.resize(n);
    im.f.enum_devices(im.instance, &n, im.pds.data());
    for (std::uint32_t i = 0; i < n; ++i) im.fill(im.pds[i], i);
    return ctx;
}

std::vector<Capabilities> Context::enumerate() const { return impl_->caps; }

}  // namespace vkc
