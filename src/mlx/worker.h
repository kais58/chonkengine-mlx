#pragma once

#include <nlohmann/json.hpp>

#include <atomic>
#include <sys/types.h>

namespace chonkengine::mlx {

// One private, full-duplex socket per engine. Only the active generation uses
// it. The Python side owns all Metal objects on one thread for its lifetime.
class Worker {
public:
    Worker();
    ~Worker();
    Worker(const Worker&) = delete;
    Worker& operator=(const Worker&) = delete;

    nlohmann::json call(const nlohmann::json& request);
    bool failed() const noexcept;

private:
    int socket_ = -1;
    pid_t pid_ = -1;
    std::atomic<bool> failed_{false};
};

}  // namespace chonkengine::mlx
