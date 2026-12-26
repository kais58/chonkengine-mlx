#include "worker.h"

#include "chonkengine/types.h"

#include <arpa/inet.h>
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <crt_externs.h>
#include <poll.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <system_error>
#include <thread>
#include <unistd.h>

namespace chonkengine::mlx {
namespace {

void check(int err) {
    if (err) throw std::system_error(err, std::generic_category(), "MLX worker");
}

void transfer(int fd, void* data, std::size_t size, bool sending) {
    auto* ptr = static_cast<char*>(data);
    while (size) {
        const auto n = sending ? send(fd, ptr, size, 0) : recv(fd, ptr, size, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw std::runtime_error("MLX worker disconnected");
        ptr += n;
        size -= n;
    }
}

}  // namespace

Worker::Worker() {
    int ends[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, ends) != 0) check(errno);
    posix_spawn_file_actions_t actions{};
    posix_spawnattr_t attrs{};
    try {
        int one = 1;
        if (setsockopt(ends[0], SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one))) check(errno);
        check(posix_spawn_file_actions_init(&actions));
        check(posix_spawnattr_init(&attrs));
        // Do not leak the HTTP listener, client sockets or other open files.
        check(posix_spawnattr_setflags(&attrs, POSIX_SPAWN_CLOEXEC_DEFAULT));
        check(posix_spawn_file_actions_adddup2(&actions, ends[1], STDIN_FILENO));
        check(posix_spawn_file_actions_adddup2(&actions, STDERR_FILENO, STDOUT_FILENO));
        check(posix_spawn_file_actions_addinherit_np(&actions, STDERR_FILENO));
        const char* args[] = {CHONK_MLX_PYTHON, "-I", "-u", CHONK_MLX_WORKER, nullptr};
        check(posix_spawn(&pid_, args[0], &actions, &attrs, const_cast<char**>(args), *_NSGetEnviron()));
    } catch (...) {
        if (actions) posix_spawn_file_actions_destroy(&actions);
        if (attrs) posix_spawnattr_destroy(&attrs);
        close(ends[0]);
        close(ends[1]);
        throw;
    }
    posix_spawn_file_actions_destroy(&actions);
    posix_spawnattr_destroy(&attrs);
    socket_ = ends[0];
    close(ends[1]);
}

Worker::~Worker() {
    close(socket_);
    // EOF normally shuts the worker down. Bound teardown even if Metal hangs.
    for (int i = 0; i < 100; ++i) {
        const auto ret = waitpid(pid_, nullptr, WNOHANG);
        if (ret == pid_ || (ret < 0 && errno == ECHILD)) return;
        if (i == 50) kill(pid_, SIGTERM);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    kill(pid_, SIGKILL);
    while (waitpid(pid_, nullptr, 0) < 0 && errno == EINTR) {}
}

bool Worker::failed() const noexcept {
    pollfd fd{socket_, POLLIN, 0};
    return failed_.load() || (poll(&fd, 1, 0) > 0 && (fd.revents & (POLLHUP | POLLERR)));
}

nlohmann::json Worker::call(const nlohmann::json& request) {
    auto data = nlohmann::json::to_msgpack(request);
    if (data.size() > (256u << 20))
        throw RequestError(RequestErrorKind::InvalidRequest, "MLX input exceeds 256 MiB");
    try {
        auto length = htonl(static_cast<uint32_t>(data.size()));
        transfer(socket_, &length, sizeof(length), true);
        transfer(socket_, data.data(), data.size(), true);
        transfer(socket_, &length, sizeof(length), false);
        if (ntohl(length) > (1u << 20)) throw std::runtime_error("Invalid MLX response size");
        data.resize(ntohl(length));
        transfer(socket_, data.data(), data.size(), false);
        auto reply = nlohmann::json::from_msgpack(data);
        if (reply.is_object() && reply.contains("error"))
            throw std::runtime_error(reply.at("error").get<std::string>());
        return reply;
    } catch (const std::exception& e) {
        failed_.store(true);
        throw RequestError(RequestErrorKind::Unavailable, std::string("MLX: ") + e.what());
    }
}

}  // namespace chonkengine::mlx
