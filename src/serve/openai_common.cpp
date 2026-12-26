// Modified for chonkengine from cinference:src/serve/openai_common.cpp @ 383e5db. See NOTICE.
// chonkengine changes: prompt-cache policy and Responses identifiers removed.
#include "serve/openai_common.h"
#include "serve/request_validation.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>
#include <string_view>
#include <utility>

namespace chonkengine::serve {

namespace {

std::string chat_identifier(std::string_view prefix) {
    static thread_local std::mt19937_64 random{std::random_device{}()};
    std::uniform_int_distribution<std::uint64_t> distribution;
    std::array<char, 32> buffer{};
    std::snprintf(buffer.data(), buffer.size(), "%016llx",
                  static_cast<unsigned long long>(distribution(random)));
    return std::string(prefix) + buffer.data();
}

std::string responses_identifier(std::string_view prefix) {
    static thread_local std::mt19937_64 random{std::random_device{}()};
    std::uniform_int_distribution<std::uint64_t> distribution;
    std::array<char, 48> buffer{};
    std::snprintf(buffer.data(), buffer.size(), "%016llx%016llx",
                  static_cast<unsigned long long>(distribution(random)),
                  static_cast<unsigned long long>(distribution(random)));
    return std::string(prefix) + "_" + buffer.data();
}

} // namespace

using Json = nlohmann::json;

static Json model_entry(const std::string& id, std::int64_t created, std::uint32_t max_model_len,
                        const std::string& canonical_id) {
    Json entry = {{"id", id}, {"object", "model"}, {"created", created},
                  {"owned_by", "chonkengine"}, {"max_model_len", max_model_len}};
    if (id != canonical_id) entry["parent"] = canonical_id;
    return entry;
}

std::string make_models_list(const std::string& model_id, std::int64_t created,
                             std::uint32_t max_model_len, const std::vector<std::string>& aliases) {
    auto data = Json::array({model_entry(model_id, created, max_model_len, model_id)});
    for (const auto& alias : aliases)
        data.push_back(model_entry(alias, created, max_model_len, model_id));
    return Json{{"object", "list"}, {"data", std::move(data)}}.dump();
}

std::string make_model_object(const std::string& model_id, std::int64_t created,
                              std::uint32_t max_model_len, const std::string& canonical_id) {
    return model_entry(model_id, created, max_model_len, canonical_id).dump();
}

std::string make_error_body(const ApiError& error) {
    Json rendered     = {{"message", error.message}, {"type", error.type}};
    rendered["param"] = error.param.empty() ? Json(nullptr) : Json(error.param);
    rendered["code"]  = error.code.empty() ? Json(nullptr) : Json(error.code);
    return Json{{"error", std::move(rendered)}}.dump();
}

std::int64_t unix_time_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

void validate_openai_model(std::string_view requested, std::string_view available,
                           const std::vector<std::string>& aliases) {
    if (requested == available || std::find(aliases.begin(), aliases.end(), requested) != aliases.end())
        return;
    ApiError error;
    error.status  = 404;
    error.type    = "invalid_request_error";
    error.param   = "model";
    error.code    = "model_not_found";
    error.message = "model '" + std::string(requested) + "' not found";
    throw ApiException(std::move(error));
}

std::string new_openai_chat_completion_id() { return chat_identifier("chatcmpl-"); }

std::string new_openai_chat_tool_call_id() { return chat_identifier("call_"); }

std::string new_openai_request_id() { return responses_identifier("req"); }

} // namespace chonkengine::serve
