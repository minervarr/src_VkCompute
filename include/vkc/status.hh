// SPDX-License-Identifier: AGPL-3.0-only
// Error model. No exceptions cross the public API: every fallible call returns Status or Result<T>.
#pragma once
#include <string>
#include <utility>
#include <variant>

namespace vkc {

enum class Code {
    Ok = 0,
    Unavailable,      // no Vulkan loader, no device, or a required feature is missing
    Unsupported,      // the device cannot do what was asked (see Advisory list for why)
    InvalidArgument,
    OutOfMemory,
    DeviceLost,       // the GPU reset or vanished: rebuild the Context
    Timeout,
    ShaderError,
    Internal,
};

struct Status {
    Code code = Code::Ok;
    std::string message;  // developer-facing, English
    bool ok() const noexcept { return code == Code::Ok; }
    explicit operator bool() const noexcept { return ok(); }
};

template <class T>
class Result {
public:
    Result(T value) : v_(std::move(value)) {}
    Result(Status err) : v_(std::move(err)) {}
    bool ok() const noexcept { return std::holds_alternative<T>(v_); }
    explicit operator bool() const noexcept { return ok(); }
    T& value() { return std::get<T>(v_); }
    const T& value() const { return std::get<T>(v_); }
    // The error, or an Ok status when the result holds a value (never throws).
    Status status() const { return ok() ? Status{} : std::get<Status>(v_); }
private:
    std::variant<T, Status> v_;
};

}  // namespace vkc
