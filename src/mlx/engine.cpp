// Single-stream Apple Silicon implementation of the public Engine interface.
// Prompt encoding, grammar constraints, tool parsing and stream publication
// stay in the same C++ frontend as the CUDA build.
#include "chonkengine/engine.h"
#include "core/model_dims.h"
#include "engine/constrained_round.h"
#include "text/frontend.h"
#include "text/structured_output.h"
#include "worker.h"

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <random>
#include <utility>

namespace chonkengine {
namespace {
using Clock = std::chrono::steady_clock;
using Json = nlohmann::json;

double seconds(Clock::duration d) { return std::chrono::duration<double>(d).count(); }
std::uint64_t nanos(Clock::duration d) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(d).count();
}

template <class T>
Json bytes(const std::vector<T>& data) {
    const auto* start = reinterpret_cast<const std::uint8_t*>(data.data());
    return Json::binary(std::vector<std::uint8_t>(start, start + data.size() * sizeof(T)));
}

Json start_request(const text::PreparedText& prompt, const ResolvedSamplingParameters& s) {
    auto images = Json::array();
    for (const auto& entry : prompt.images) {
        const auto& image = entry.image;
        images.push_back({{"h", image.grid_h}, {"w", image.grid_w},
                          {"data", bytes(image.patches_bf16)}});
    }
    return {{"op", "start"}, {"prompt", prompt.token_ids}, {"images", std::move(images)},
            {"sampling", {{"temperature", s.temperature}, {"top_p", s.top_p}, {"top_k", s.top_k},
                          {"min_p", s.min_p}, {"seed", s.seed}, {"repetition", s.repetition_penalty},
                          {"presence", s.presence_penalty}, {"frequency", s.frequency_penalty}}}};
}
}  // namespace

class PreparedPrompt::Impl {
public:
    explicit Impl(text::PreparedText value)
        : text(std::move(value)), summary{text.starts_in_reasoning,
               static_cast<std::uint32_t>(text.token_ids.size()), text.image_tokens} {}
    text::PreparedText text;
    PromptSummary summary;
};

PreparedPrompt::PreparedPrompt() noexcept = default;
PreparedPrompt::~PreparedPrompt() = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;
PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
PreparedPrompt::operator bool() const noexcept { return bool(impl_); }
const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary empty;
    return impl_ ? impl_->summary : empty;
}
const PromptPreparationStats& PreparedPrompt::preparation_stats() const noexcept {
    static const PromptPreparationStats empty;
    return impl_ ? impl_->text.stats : empty;
}

class Engine::Impl {
public:
    explicit Impl(EngineOptions opts) : options(std::move(opts)),
        frontend(text::Frontend::load(options.model_dir, {options.max_context})) {
        const auto start = Clock::now();
        if (options.tp_size != 1 || options.device != 0 || options.prefill_chunk == 0 ||
            options.speculative.backend == SpeculativeBackend::Lookup ||
            options.speculative.max_mtp_drafts > 1 || !options.mtp_overlay.empty())
            throw StartupError("MLX requires one local device and supports only stock depth-1 MTP");
        options.max_running_requests = 1;
        const bool mtp = options.speculative.backend == SpeculativeBackend::Mtp;
        options.speculative.backend = mtp ? SpeculativeBackend::Mtp : SpeculativeBackend::None;
        options.speculative.max_mtp_drafts = mtp ? 1 : 0;
        options.kv_cache = KvCacheStorage::BF16;
        options.use_cuda_graph = false;
        const auto info = worker.call({{"op", "load"}, {"path", options.model_dir.string()},
                                       {"vision", options.enable_vision}, {"mtp", mtp}});
        memory.device_total_bytes = info.at("total");
        memory.dense_weight_bytes = info.at("dense");
        memory.expert_weight_bytes = info.at("experts");
        memory.vision_weight_bytes = info.at("vision");
        memory.snapshot_slots = 1;
        memory.max_context = options.max_context;
        memory.kv_cache = options.kv_cache;
        stats.max_kv_tokens = options.max_context;
        load = {"mistral_large5", "Mistral 5 Nano (MLX)", options.model_dir,
                seconds(Clock::now() - start), memory.dense_weight_bytes +
                memory.expert_weight_bytes + memory.vision_weight_bytes};
    }

    EngineOptions options;
    text::Frontend frontend;
    mlx::Worker worker;
    LoadSummary load;
    MemorySummary memory;
    std::atomic<bool> stopping{false};
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<const void*> fifo;
    RuntimeStats stats;

    void check(const CancellationView& cancel) const {
        if (cancel.requested())
            throw RequestError(RequestErrorKind::Cancelled, "client disconnected");
        if (stopping || worker.failed())
            throw RequestError(RequestErrorKind::Unavailable, "MLX engine is unavailable");
    }
};

class GenerationHandle::Impl {
public:
    std::shared_ptr<Engine::Impl> owner;
    text::PreparedText prompt;
    PromptSummary summary;
    text::OutputSession session;
    text::StructuredOutputMatcher matcher;
    ResolvedSamplingParameters sampling;
    OutputConsumerMode mode;
    GenerationObservationOptions observation;
    Clock::time_point deadline;
    std::uint32_t limit;
    bool active = false;
    bool allow_mtp = false;

    // A dropped request releases its slot even if the HTTP connection closes
    // before the server calls wait(). No worker I/O is done under the queue lock.
    ~Impl() {
        if (!owner) return;
        std::lock_guard lock(owner->mutex);
        std::erase(owner->fifo, this);
        if (active) {
            owner->stats.active_request = false;
            owner->stats.running_requests = 0;
            owner->stats.used_kv_tokens = 0;
        }
        owner->ready.notify_all();
    }

    void acquire(const CancellationView& cancel) {
        std::unique_lock lock(owner->mutex);
        for (;;) {
            owner->check(cancel);
            if (deadline != Clock::time_point{} && Clock::now() >= deadline)
                throw RequestError(RequestErrorKind::QueueTimeout, "MLX queue timeout");
            if (owner->fifo.front() == this) break;
            owner->ready.wait_for(lock, std::chrono::milliseconds(25));
        }
        active = true;
        owner->stats.active_request = true;
        owner->stats.running_requests = 1;
    }

    GenerationResult run(OutputSink* sink, const CancellationView& cancel) {
        acquire(cancel);
        auto& worker = owner->worker;
        GenerationResult result;
        result.prompt = summary;
        const auto start = Clock::now();
        auto start_message = start_request(prompt, sampling);
        start_message["mtp"] = allow_mtp;
        start_message["limit"] = limit;
        start_message["reuse"] = prompt.allow_prefix_reuse;
        start_message["chunk"] = owner->options.prefill_chunk;
        result.reused_prompt_tokens = worker.call(start_message).get<std::uint32_t>();
        struct End {
            mlx::Worker& worker;
            bool closed = false;
            Json finish() {
                closed = true;
                return worker.call({{"op", "end"}});
            }
            ~End() {
                if (!closed && !worker.failed()) {
                    try { worker.call({{"op", "end"}}); } catch (...) { /* worker records failure */ }
                }
            }
        } end{worker};
        const auto total = summary.prompt_tokens;
        const auto chunk = owner->options.prefill_chunk;
        const auto reused = result.reused_prompt_tokens;
        if (sink) sink->start({summary, reused});
        std::uint32_t offset = reused;
        // Keep the final prompt token for the first sample. Intermediate
        // chunks update the hybrid cache without materializing all logits.
        while (offset < total - 1) {
            owner->check(cancel);
            const auto count = std::min(chunk, total - 1 - offset);
            worker.call({{"op", "prefill"}, {"count", count}});
            offset += count;
            if (sink && observation.prompt_progress)
                sink->progress({total, reused, offset, nanos(Clock::now() - start)});
        }
        auto first = Clock::now();
        const auto reason = total + limit >= owner->options.max_context
                                ? FinishReason::ContextCapacity : FinishReason::OutputLimit;
        std::size_t cursor = 0;
        for (std::uint32_t n = 0; n < limit; ++n) {
            owner->check(cancel);
            auto constraints = engine::constrain_round({session, matcher, cursor}, {}, 0, sampling, false);
            Json req = {{"op", "step"}};
            if (!constraints.masks.empty() && !constraints.masks.front().empty())
                req["mask"] = bytes(constraints.masks.front());
            const TokenId id = worker.call(req).get<TokenId>();
            if (id < 0 || id >= dims::kVocab)
                throw RequestError(RequestErrorKind::Unavailable, "MLX returned invalid token ID");
            if (n == 0) {
                first = Clock::now();
                if (sink && observation.prompt_progress)
                    sink->progress({total, reused, total, nanos(first - start)});
            }
            text::PublishedOutput published;
            const auto decision = engine::publish_round(session, cursor, {&id, 1}, limit - n,
                                                         reason, published);
            if (decision.accepted_tokens) {
                result.generated_token_ids.push_back(id);
                if (matcher.valid()) matcher.advance_token(id);
            }
            if (sink && observation.live_timings)
                sink->timing({n + 1, nanos(first - start), nanos(Clock::now() - first)});
            for (auto& delta : published) {
                (delta.channel == OutputChannel::Reasoning ? result.reasoning : result.content) += delta.text;
                if (sink) sink->publish(std::move(delta));
            }
            {
                std::lock_guard lock(owner->mutex);
                owner->stats.used_kv_tokens = total + n;
            }
            if (decision.finished()) {
                result.finish_reason = decision.finish_reason;
                break;
            }
        }
        if (result.finish_reason == FinishReason::None) result.finish_reason = reason;
        const auto counters = end.finish();
        auto& spec = result.speculative;
        spec.plain_steps = counters.at("plain");
        if (const auto rounds = counters.at("rounds").get<std::uint64_t>()) {
            spec.backend = SpeculativeBackend::Mtp;
            spec.mtp_rounds = spec.rounds = rounds;
            spec.mtp_drafted = spec.drafted_tokens = rounds;
            spec.mtp_accepted = spec.accepted_tokens = counters.at("accepted");
            spec.accepted_per_position = {spec.accepted_tokens};
        }
        result.reasoning_tokens = session.reasoning_tokens();
        result.thinking = session.thinking_stats();
        result.matched_stop_string = session.matched_stop_string();
        result.tool_call_parse = session.tool_call_parse_diagnostics();
        result.tool_calls = session.take_tool_calls();
        auto& times = result.timings;
        times.prepare_seconds = prompt.stats.seconds;
        times.prefill_seconds = times.prompt_wall_seconds = seconds(first - start);
        times.first_token_seconds = times.prepare_seconds + times.prefill_seconds;
        times.decode_seconds = times.generation_wall_seconds = seconds(Clock::now() - first);
        times.total_seconds = times.first_token_seconds + times.decode_seconds;
        {
            std::lock_guard lock(owner->mutex);
            auto& stats = owner->stats;
            stats.requests++;
            stats.total_prompt_tokens += total;
            stats.computed_prefill_tokens += total - reused;
            stats.reused_prompt_tokens += reused;
            stats.snapshot_restores += reused > 0;
            stats.cache_hit_rate = static_cast<double>(stats.reused_prompt_tokens) / stats.total_prompt_tokens;
            stats.prefill_chunks_total += (total - reused - 1 + chunk - 1) / chunk + 1;
            stats.committed_decode_tokens += result.generated_token_ids.size();
            stats.decode_steps += spec.plain_steps + spec.rounds;
            stats.mtp_rounds += spec.mtp_rounds;
            stats.mtp_drafted_tokens += spec.mtp_drafted;
            stats.mtp_accepted_tokens += spec.mtp_accepted;
            if (stats.mtp_rounds)
                stats.accepted_tokens_per_round_mtp =
                    static_cast<double>(stats.mtp_accepted_tokens) / stats.mtp_rounds;
            const auto cause = spec.rounds ? PlainCause::Width : PlainCause::Off;
            stats.plain_rounds[static_cast<std::size_t>(cause)] += spec.plain_steps;
            stats.prefill_seconds += times.prefill_seconds;
            stats.decode_seconds += times.decode_seconds;
        }
        return result;
    }
};

GenerationHandle::GenerationHandle() noexcept = default;
GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
GenerationHandle::~GenerationHandle() = default;
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;
GenerationHandle::operator bool() const noexcept { return bool(impl_); }
const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters empty;
    return impl_ ? impl_->sampling : empty;
}
GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (!impl_) throw std::logic_error("empty generation handle");
    if ((impl_->mode == OutputConsumerMode::Streaming) != (sink != nullptr))
        throw std::invalid_argument("sink must be provided exactly for streaming requests");
    auto state = std::move(impl_);
    try {
        return state->run(sink, cancellation);
    } catch (const RequestError& e) {
        if (e.kind() == RequestErrorKind::Cancelled) {
            std::lock_guard lock(state->owner->mutex);
            ++state->owner->stats.cancelled_requests;
        }
        throw;
    }
}

Engine::Engine(EngineOptions options) : impl_(std::make_shared<Impl>(std::move(options))) {}
Engine::~Engine() { if (impl_) request_stop(); }
Engine::Engine(Engine&&) noexcept = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    auto prompt = impl_->frontend.prepare(std::move(input), control);
    if (prompt.has_vision() && !options().enable_vision)
        throw RequestError(RequestErrorKind::InvalidRequest, "image inputs require --vision");
    return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(std::move(prompt)));
}
PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> ids, bool reuse) const {
    return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(
        impl_->frontend.prepare_tokens(std::move(ids), reuse)));
}
std::vector<TokenId> Engine::tokenize_text(std::string_view text) const {
    return impl_->frontend.tokenize_text(text);
}
std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    return impl_->frontend.count_tokens(std::move(input), control);
}
ModelSamplingDefaults Engine::sampling_defaults() const { return impl_->frontend.sampling_defaults(); }

GenerationHandle Engine::submit(PreparedPrompt pp, RequestOptions opts, OutputConsumerMode mode,
                                GenerationObservationOptions observation, Clock::time_point deadline) {
    impl_->check({});
    if (!pp) throw RequestError(RequestErrorKind::InvalidRequest, "empty prepared prompt");
    text::validate_output_constraints(opts.output.require_tool_call, opts.execution.response_format);
    const auto count = pp.summary().prompt_tokens;
    const auto cap = options().max_context;
    if (!count || count >= cap)
        throw RequestError(RequestErrorKind::ContextLengthExceeded, "no context left for output");
    auto state = std::make_unique<GenerationHandle::Impl>();
    state->summary = pp.summary();
    state->prompt = std::move(pp.impl_->text);
    state->prompt.allow_prefix_reuse &= opts.execution.allow_prefix_reuse;
    state->mode = mode;
    state->observation = observation;
    state->deadline = deadline;
    const auto& exec = opts.execution;
    const auto requested = exec.requested_output_tokens;
    state->limit = requested ? std::min(requested, cap - count) : cap - count;
    state->sampling = impl_->frontend.resolve_sampling(exec.sampling, state->summary.starts_in_reasoning,
                                                        options().seed.value_or(std::random_device{}()));
    const auto& s = state->sampling;
    state->allow_mtp = impl_->options.speculative.backend == SpeculativeBackend::Mtp &&
        state->limit >= 3 && !state->prompt.has_vision() && s.temperature == 0.0F &&
        s.presence_penalty == 0.0F && s.frequency_penalty == 0.0F && s.repetition_penalty == 1.0F &&
        !exec.response_format.is_constrained() && !exec.thinking.budget.has_value() &&
        !opts.output.require_tool_call && opts.output.forced_tool_name.empty() &&
        opts.output.allowed_tool_names.empty() && !opts.output.disallow_tool_calls;
    state->session = impl_->frontend.make_output_session(state->prompt, opts.stop, opts.output,
                                                        exec.thinking);
    state->session.validate_generation_capacity(state->limit);
    state->matcher = impl_->frontend.make_structured_matcher(exec.response_format,
                                                              state->summary.starts_in_reasoning, opts.output);
    {
        std::lock_guard lock(impl_->mutex);
        impl_->check({});
        if (impl_->fifo.size() >= 1ull + options().max_pending_requests)
            throw RequestError(RequestErrorKind::Overloaded, "MLX queue full");
        impl_->fifo.push_back(state.get());
        state->owner = impl_;
    }
    return GenerationHandle(std::move(state));
}

GenerationResult Engine::generate(PreparedPrompt p, RequestOptions opts, OutputSink* sink,
                                  const CancellationView& cancellation) {
    auto mode = sink ? OutputConsumerMode::Streaming : OutputConsumerMode::Aggregate;
    return submit(std::move(p), std::move(opts), mode).wait(sink, cancellation);
}
const EngineOptions& Engine::options() const { return impl_->options; }
LoadSummary Engine::load_summary() const { return impl_->load; }
MemorySummary Engine::memory_summary() const { return impl_->memory; }
RuntimeStats Engine::runtime_stats() const {
    std::lock_guard lock(impl_->mutex);
    auto stats = impl_->stats;
    stats.max_active_context_tokens = stats.used_kv_tokens;
    stats.waiting_requests = static_cast<std::uint32_t>(impl_->fifo.size()) - stats.running_requests;
    return stats;
}
bool Engine::is_available() const { return !impl_->stopping && !has_failed(); }
bool Engine::has_failed() const { return impl_->worker.failed(); }
void Engine::request_stop() {
    impl_->stopping = true;
    impl_->ready.notify_all();
}
void Engine::reset_memory_peaks() noexcept {}
void Engine::note_prepare_begin() const noexcept {}
void Engine::note_prepare_end() const noexcept {}

}  // namespace chonkengine
