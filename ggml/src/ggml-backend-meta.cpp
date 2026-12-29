#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <deque>
#include <vector>

struct ggml_backend_meta_device;
struct ggml_backend_meta_buffer_type;
struct ggml_backend_meta_buffer;
struct ggml_backend_meta;

const char * ggml_backend_meta_split_axis_name(enum ggml_backend_meta_split_axis split_axis) {
    switch (split_axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
            return "0";
        case GGML_BACKEND_SPLIT_AXIS_1:
            return "1";
        case GGML_BACKEND_SPLIT_AXIS_2:
            return "2";
        case GGML_BACKEND_SPLIT_AXIS_3:
            return "3";
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            return "MIRRORED";
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL:
            return "PARTIAL";
        case GGML_BACKEND_SPLIT_AXIS_NONE:
            return "NONE";
        case GGML_BACKEND_SPLIT_AXIS_UNKNOWN:
            return "UNKNOWN";
        default:
            GGML_ABORT("fatal error");
    }
}

//
// meta backend device
//

struct ggml_backend_meta_device_context {
    std::vector<ggml_backend_dev_t>     simple_devs;
    ggml_backend_meta_get_split_state_t get_split_state;
    void *                              get_split_state_ud;

    std::string name;
    std::string description;

    ggml_backend_meta_device_context(
            std::vector<ggml_backend_dev_t> simple_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud) :
            simple_devs(std::move(simple_devs)), get_split_state(get_split_state), get_split_state_ud(get_split_state_ud) {
        name        = std::string("Meta(");
        description = std::string("Meta(");
        for (size_t i = 0; i < simple_devs.size(); i++) {
            if (i > 0) {
                name        += ",";
                description += ",";
            }
            name        += ggml_backend_dev_name       (simple_devs[i]);
            description += ggml_backend_dev_description(simple_devs[i]);
        }
        name        += ")";
        description += ")";
    }

    bool operator<(const ggml_backend_meta_device_context & other) const {
        return std::tie(simple_devs, get_split_state, get_split_state_ud)
            < std::tie(other.simple_devs, other.get_split_state, other.get_split_state_ud);
    }
};

static bool ggml_backend_dev_is_meta(ggml_backend_dev_t dev);

static const char * ggml_backend_meta_device_get_name(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->name.c_str();
}

static const char * ggml_backend_meta_device_get_description(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->description.c_str();
}

static void ggml_backend_meta_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    *free  = 0;
    *total = 0;
    for (ggml_backend_dev_t dev : meta_dev_ctx->simple_devs) {
        size_t tmp_free, tmp_total;
        ggml_backend_dev_memory(dev, &tmp_free, &tmp_total);
        *free  += tmp_free;
        *total += tmp_total;
    }
}

static enum ggml_backend_dev_type ggml_backend_meta_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_META;

    GGML_UNUSED(dev);
}

static void ggml_backend_meta_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    // TODO replace placeholders
    props->name        = ggml_backend_meta_device_get_name(dev);
    props->description = ggml_backend_meta_device_get_description(dev);
    props->type        = ggml_backend_meta_device_get_type(dev);
    props->device_id   = 0;

    ggml_backend_meta_device_get_memory(dev, &props->memory_free, &props->memory_total);

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false, // Not implemented.
        /* .buffer_from_host_ptr  = */ false, // Not implemented.
        /* .events                = */ false, // Not implemented.
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ !meta_dev_ctx->simple_devs.empty(),
    };
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_dev_props tmp_props;
        ggml_backend_dev_get_props(simple_dev, &tmp_props);
        props->caps.async                 = props->caps.async                 && tmp_props.caps.async;
        props->caps.host_buffer           = props->caps.host_buffer           && tmp_props.caps.host_buffer;
        props->caps.buffer_from_host_ptr  = props->caps.buffer_from_host_ptr  && tmp_props.caps.buffer_from_host_ptr;
        props->caps.events                = props->caps.events                && tmp_props.caps.events;
        props->caps.mmap_support          = props->caps.mmap_support          && tmp_props.caps.mmap_support;
        props->caps.fast_async_host_input = props->caps.fast_async_host_input && tmp_props.caps.fast_async_host_input;
    }
}

static ggml_backend_t ggml_backend_meta_device_init_backend(ggml_backend_dev_t dev, const char * params);

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_buffer_type(ggml_backend_dev_t dev);

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_host_buffer_type(ggml_backend_dev_t dev);

static bool ggml_backend_meta_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {

    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return std::all_of(meta_dev_ctx->simple_devs.begin(), meta_dev_ctx->simple_devs.end(),
        [op](ggml_backend_dev_t simple_dev) { return ggml_backend_dev_supports_op(simple_dev, op); });
}

static bool ggml_backend_meta_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    ggml_backend_dev_t dev_buft = ggml_backend_buft_get_device(buft);
    if (!ggml_backend_dev_is_meta(dev_buft)) {
        return false;
    }
    const ggml_backend_meta_device_context * meta_dev_ctx      = (const ggml_backend_meta_device_context *) dev->context;
    const ggml_backend_meta_device_context * meta_buft_dev_ctx = (const ggml_backend_meta_device_context *) dev_buft->context;
    if (meta_dev_ctx->simple_devs.size() != meta_buft_dev_ctx->simple_devs.size()) {
        return false;
    }
    for (size_t i = 0; i < meta_dev_ctx->simple_devs.size(); i++) {
        if (meta_dev_ctx->simple_devs[i] != meta_buft_dev_ctx->simple_devs[i]) {
            return false;
        }
    }
    return true;
}

static const ggml_backend_device_i ggml_backend_meta_device_iface = {
    /* .get_name             = */ ggml_backend_meta_device_get_name,
    /* .get_description      = */ ggml_backend_meta_device_get_description,
    /* .get_memory           = */ ggml_backend_meta_device_get_memory,
    /* .get_type             = */ ggml_backend_meta_device_get_type,
    /* .get_props            = */ ggml_backend_meta_device_get_props,
    /* .init_backend         = */ ggml_backend_meta_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_meta_device_get_buffer_type,
    /* .get_host_buffer_type = */ ggml_backend_meta_device_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ ggml_backend_meta_device_supports_op,
    /* .supports_buft        = */ ggml_backend_meta_device_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ [](ggml_backend_dev_t dev) -> ggml_backend_event_t {
        const auto * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
        auto * sub_events = new std::vector<ggml_backend_event_t>();
        sub_events->reserve(meta_dev_ctx->simple_devs.size());
        for (ggml_backend_dev_t sub_dev : meta_dev_ctx->simple_devs) {
            ggml_backend_event_t ev = ggml_backend_event_new(sub_dev);
            if (!ev) {
                for (ggml_backend_event_t prev : *sub_events) {
                    ggml_backend_event_free(prev);
                }
                delete sub_events;
                return nullptr;
            }
            sub_events->push_back(ev);
        }
        return new ggml_backend_event { dev, sub_events };
    },
    /* .event_free           = */ [](ggml_backend_dev_t /*dev*/, ggml_backend_event_t event) {
        if (!event) return;
        auto * sub_events = (std::vector<ggml_backend_event_t> *) event->context;
        for (ggml_backend_event_t ev : *sub_events) {
            ggml_backend_event_free(ev);
        }
        delete sub_events;
        delete event;
    },
    /* .event_synchronize    = */ [](ggml_backend_dev_t /*dev*/, ggml_backend_event_t event) {
        auto * sub_events = (std::vector<ggml_backend_event_t> *) event->context;
        for (ggml_backend_event_t ev : *sub_events) {
            ggml_backend_event_synchronize(ev);
        }
    },
};

static bool ggml_backend_dev_is_meta(ggml_backend_dev_t dev) {
    return dev != nullptr && dev->iface.get_name == ggml_backend_meta_device_iface.get_name;
}

static size_t ggml_backend_meta_dev_n_devs(ggml_backend_dev_t meta_dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(meta_dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) meta_dev->context;
    return meta_dev_ctx->simple_devs.size();
}

static ggml_backend_dev_t ggml_backend_meta_dev_simple_dev(ggml_backend_dev_t meta_dev, size_t index) {
    GGML_ASSERT(ggml_backend_dev_is_meta(meta_dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) meta_dev->context;
    GGML_ASSERT(index < meta_dev_ctx->simple_devs.size());
    return meta_dev_ctx->simple_devs[index];
}

ggml_backend_dev_t ggml_backend_meta_device(
        ggml_backend_dev_t * devs, size_t n_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud) {
    GGML_ASSERT(n_devs <= GGML_BACKEND_META_MAX_DEVICES);
    // TODO: this is not thread-safe - needs to be fixed
    static std::vector<std::unique_ptr<ggml_backend_meta_device_context>>         ctxs;
    static std::map<ggml_backend_meta_device_context, struct ggml_backend_device> meta_devs;

    std::vector<ggml_backend_dev_t> simple_devs;
    simple_devs.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        simple_devs.push_back(devs[i]);
    }
    ggml_backend_meta_device_context ctx(simple_devs, get_split_state, get_split_state_ud);

    {
        auto it = meta_devs.find(ctx);
        if (it != meta_devs.end()) {
            return &it->second;
        }
    }
    ctxs.push_back(std::make_unique<ggml_backend_meta_device_context>(ctx));

    struct ggml_backend_device meta_dev = {
        /*iface  =*/ ggml_backend_meta_device_iface,
        /*reg    =*/ nullptr,
        /*ctx    =*/ ctxs.back().get(),
    };

    auto result = meta_devs.emplace(*ctxs.back(), meta_dev);
    return &result.first->second;
}

//
// meta backend buffer type
//

struct ggml_backend_meta_buffer_type_context {
    std::vector<ggml_backend_buffer_type_t> simple_bufts;

    std::string name;

    ggml_backend_meta_buffer_type_context(std::vector<ggml_backend_buffer_type_t> simple_bufts) : simple_bufts(std::move(simple_bufts)) {
        name = "Meta(";
        for (size_t i = 0; i < simple_bufts.size(); i++) {
            if (i > 0) {
                name += ",";
            }
            name += ggml_backend_buft_name(simple_bufts[i]);
        }
        name += ")";
    }

    bool operator<(const ggml_backend_meta_buffer_type_context & other) const {
        return simple_bufts < other.simple_bufts;
    }
};

static size_t ggml_backend_meta_buft_n_bufts(ggml_backend_buffer_type_t meta_buft) {
    GGML_ASSERT(ggml_backend_buft_is_meta(meta_buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) meta_buft->context;
    return meta_buft_ctx->simple_bufts.size();
}

static const char * ggml_backend_meta_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_backend_buft_is_meta(buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) buft->context;
    return meta_buft_ctx->name.c_str();
}

static ggml_backend_buffer_type_t ggml_backend_meta_buft_simple_buft(ggml_backend_buffer_type_t meta_buft, size_t index) {
    GGML_ASSERT(ggml_backend_buft_is_meta(meta_buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) meta_buft->context;
    GGML_ASSERT(index < meta_buft_ctx->simple_bufts.size());
    return meta_buft_ctx->simple_bufts[index];
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size);

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors);

static size_t ggml_backend_meta_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_alignment = 1;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_meta_buft_simple_buft(buft, i));
        max_alignment = std::max(max_alignment, alignment);
        GGML_ASSERT(max_alignment % alignment == 0);
    }
    return max_alignment;
}

static size_t ggml_backend_meta_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_size = SIZE_MAX;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        max_size = std::min(max_size, ggml_backend_buft_get_max_size(ggml_backend_meta_buft_simple_buft(buft, i)));
    }
    return max_size;
}

static size_t ggml_backend_meta_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_alloc_size = 0;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        const size_t alloc_size = ggml_backend_buft_get_alloc_size(ggml_backend_meta_buft_simple_buft(buft, i), tensor);
        max_alloc_size = std::max(max_alloc_size, alloc_size);
    }
    return max_alloc_size;
}

static bool ggml_backend_meta_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    for (size_t i = 0; i < n_simple_bufts; i++) {
        if (!ggml_backend_buft_is_host(ggml_backend_meta_buft_simple_buft(buft, i))) {
            return false;
        }
    }
    return true;
}

static const struct ggml_backend_buffer_type_i ggml_backend_meta_buffer_type_iface = {
    /* .get_name            = */ ggml_backend_meta_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_meta_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ ggml_backend_meta_buffer_type_alloc_buffer_n,
    /* .get_alignment       = */ ggml_backend_meta_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_meta_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_meta_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ ggml_backend_meta_buffer_type_is_host,
};

bool ggml_backend_buft_is_meta(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.get_name == ggml_backend_meta_buffer_type_iface.get_name;
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_buffer_type(ggml_backend_dev_t dev) {
    static std::map<ggml_backend_dev_t, struct ggml_backend_buffer_type> meta_bufts;
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    {
        auto it = meta_bufts.find(dev);
        if (it != meta_bufts.end()) {
            return &it->second;
        }
    }

    const size_t n_devs = ggml_backend_meta_dev_n_devs(dev);
    std::vector<ggml_backend_buffer_type_t> simple_bufts;
    simple_bufts.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        simple_bufts.push_back(ggml_backend_dev_buffer_type(ggml_backend_meta_dev_simple_dev(dev, i)));
    }
    ggml_backend_meta_buffer_type_context * buft_ctx = new ggml_backend_meta_buffer_type_context(simple_bufts);

    struct ggml_backend_buffer_type meta_buft = {
        /*iface  =*/ ggml_backend_meta_buffer_type_iface,
        /*device =*/ dev,
        /*ctx    =*/ buft_ctx,
    };
    auto result = meta_bufts.emplace(dev, meta_buft);
    return &result.first->second;
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    ggml_backend_buffer_type_t host_buft = nullptr;
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_buffer_type_t simple_host_buft = ggml_backend_dev_host_buffer_type(simple_dev);
        if (simple_host_buft == nullptr) {
            return nullptr;
        }
        if (host_buft == nullptr) {
            host_buft = simple_host_buft;
        } else if (host_buft != simple_host_buft) {
            // if different simple devices have different host buffer types,
            // we cannot provide a single host buffer type for the meta device
            return nullptr;
        }
    }
    return host_buft;
}

//
// meta backend buffer
//

// Container to hold the tensor slices per simple ggml backend buffer.
struct ggml_meta_ptr_hash {
    size_t operator()(const ggml_tensor * p) const noexcept {
        const uintptr_t x = (uintptr_t) p;
        return (size_t) ((x >> 6) ^ (x >> 17) ^ (x >> 29));
    }
};

static std::mutex & ggml_backend_meta_live_ids_mutex() {
    static std::mutex m;
    return m;
}

static std::set<uint64_t> & ggml_backend_meta_live_ids() {
    static std::set<uint64_t> s;
    return s;
}

static uint64_t ggml_backend_meta_register_id() {
    static std::atomic<uint64_t> next_id { 1 };
    const uint64_t id = next_id.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(ggml_backend_meta_live_ids_mutex());
    ggml_backend_meta_live_ids().insert(id);
    return id;
}

static void ggml_backend_meta_unregister_id(uint64_t id) {
    if (id == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(ggml_backend_meta_live_ids_mutex());
    ggml_backend_meta_live_ids().erase(id);
}

static bool ggml_backend_meta_id_is_live(uint64_t id) {
    if (id == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(ggml_backend_meta_live_ids_mutex());
    return ggml_backend_meta_live_ids().count(id) != 0;
}

static std::unordered_set<uint64_t> & ggml_backend_meta_live_uids() {
    static std::unordered_set<uint64_t> uids;
    return uids;
}

static void ggml_backend_meta_register_uid(uint64_t uid) {
    if (uid == 0) return;
    std::lock_guard<std::mutex> lock(ggml_backend_meta_live_ids_mutex());
    ggml_backend_meta_live_uids().insert(uid);
}

static void ggml_backend_meta_unregister_uid(uint64_t uid) {
    if (uid == 0) return;
    std::lock_guard<std::mutex> lock(ggml_backend_meta_live_ids_mutex());
    ggml_backend_meta_live_uids().erase(uid);
}

static bool ggml_backend_meta_uid_is_live(uint64_t uid) {
    if (uid == 0) return false;
    std::lock_guard<std::mutex> lock(ggml_backend_meta_live_ids_mutex());
    return ggml_backend_meta_live_uids().count(uid) != 0;
}

struct ggml_backend_meta_simple_tensor_container {
    std::vector<ggml_context_ptr> ctxs;
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>, ggml_meta_ptr_hash> simple_tensors;
    uint64_t              owner_backend_id = 0;
    std::vector<uint64_t> owner_uids;

    bool has_live_owner_uid() const {
        for (uint64_t u : owner_uids) {
            if (ggml_backend_meta_uid_is_live(u)) {
                return true;
            }
        }
        return false;
    }

    bool is_live_slot() const {
        if (!ggml_backend_meta_id_is_live(owner_backend_id)) {
            return false;
        }
        return owner_uids.empty() || has_live_owner_uid();
    }

    ggml_backend_meta_simple_tensor_container(const ggml_init_params & params, const int n_simple) {
        ctxs.reserve(n_simple);
        for (int i = 0; i < n_simple; i++) {
            ctxs.emplace_back(ggml_init(params));
        }
    }
    ggml_backend_meta_simple_tensor_container() {}
    ggml_backend_meta_simple_tensor_container(const ggml_backend_meta_simple_tensor_container &) = delete;
    ggml_backend_meta_simple_tensor_container & operator=(const ggml_backend_meta_simple_tensor_container &) = delete;
    ggml_backend_meta_simple_tensor_container(ggml_backend_meta_simple_tensor_container &&) noexcept = default;
    ggml_backend_meta_simple_tensor_container & operator=(ggml_backend_meta_simple_tensor_container &&) noexcept = default;
};

struct ggml_backend_meta_buffer_context {
    // Most tensors are stored statically in their own buffer (stc_static).
    // Externally created views (e.g. KV cache views) share the source buffer and live in stc_compute.
    // A shared buffer (e.g. target + draft MTP sharing KV cache) can have multiple meta backends
    // holding reusable cached subgraphs simultaneously, so each active backend owns its own slot
    // and rotation only reclaims unowned slots (growing stc_compute when needed).
    ggml_backend_meta_simple_tensor_container stc_static;
    std::vector<ggml_backend_meta_simple_tensor_container> stc_compute;
    ggml_init_params stc_compute_params = {};
    int stc_compute_index      = 0;
    int stc_compute_index_next = 0;
    bool stc_compute_dirty     = false;
    std::vector<ggml_backend_buffer_ptr> bufs;

    // FIXME
    // The size of the split state cache is unbounded and can theoretically grow infinitely large.
    // However, it is also expensive to build and clearing it on every rebuild in ggml_backend_meta_graph_compute is too expensive.
    static constexpr size_t nbtc = GGML_TENSOR_SIZE - sizeof(ggml_tensor::padding);
    struct split_state_cache_entry {
        ggml_backend_meta_split_state first;
        char second[nbtc];
    };
    std::unordered_map<const ggml_tensor *, split_state_cache_entry, ggml_meta_ptr_hash> split_state_cache;

    int debug;

    ggml_backend_meta_buffer_context(
            ggml_backend_meta_simple_tensor_container & stc_static,
            ggml_backend_meta_simple_tensor_container & stc_compute_0,
            ggml_backend_meta_simple_tensor_container & stc_compute_1,
            const ggml_init_params & stc_compute_params,
            const std::vector<ggml_backend_buffer_t> & bufs)
            : stc_static(std::move(stc_static)), stc_compute_params(stc_compute_params) {
        this->stc_compute.reserve(2);
        this->stc_compute.emplace_back(std::move(stc_compute_0));
        this->stc_compute.emplace_back(std::move(stc_compute_1));
        this->bufs.reserve(bufs.size());
        for (ggml_backend_buffer_t buf : bufs) {
            this->bufs.emplace_back(buf);
        }
        const char * GGML_META_DEBUG = getenv("GGML_META_DEBUG");
        debug = GGML_META_DEBUG ? atoi(GGML_META_DEBUG) : 0;
    }

    ggml_backend_meta_simple_tensor_container & get_simple_tensor_container(const ggml_tensor * tensor) {
        if (stc_static.simple_tensors.find(tensor) != stc_static.simple_tensors.end()) {
            return stc_static;
        }
        if (stc_compute[stc_compute_index].simple_tensors.find(tensor) != stc_compute[stc_compute_index].simple_tensors.end()) {
            return stc_compute[stc_compute_index];
        }
        for (size_t i = 0; i < stc_compute.size(); ++i) {
            if ((int) i != stc_compute_index &&
                    stc_compute[i].is_live_slot() &&
                    stc_compute[i].simple_tensors.find(tensor) != stc_compute[i].simple_tensors.end()) {
                return stc_compute[i];
            }
        }
        return stc_compute[stc_compute_index];
    }
};

static void ggml_backend_meta_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    delete buf_ctx;
}

static size_t ggml_backend_meta_buffer_n_bufs(ggml_backend_buffer_t meta_buf) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(meta_buf));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) meta_buf->context;
    return buf_ctx->bufs.size();
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_simple_buffer(ggml_backend_buffer_t meta_buf, size_t index) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(meta_buf));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) meta_buf->context;
    GGML_ASSERT(index < buf_ctx->bufs.size());
    return buf_ctx->bufs[index].get();
}

static struct ggml_tensor * ggml_backend_meta_buffer_simple_tensor(const struct ggml_tensor * tensor, size_t index) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    GGML_ASSERT(index < buf_ctx->bufs.size());

    ggml_backend_meta_simple_tensor_container & stc = buf_ctx->get_simple_tensor_container(tensor);
    auto it = stc.simple_tensors.find(tensor);
    if (it == stc.simple_tensors.end()) {
        return nullptr;
    }
    return it->second[index];
}

// bytes spanned by all dims except skip_dim
static size_t ggml_backend_meta_inner_extent(const struct ggml_tensor * tensor, int skip_dim) {
    size_t extent = 0;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (i != skip_dim && tensor->ne[i] > 1) {
            extent += (size_t) (tensor->ne[i] - 1) * tensor->nb[i];
        }
    }
    return extent;
}

// the view dim that holds the split axis of src, or -1
// all other dims of src and view must stay inside one slab of that axis
static int ggml_backend_meta_view_slab_dim(const struct ggml_tensor * view, const struct ggml_tensor * src, int axis) {
    const size_t slab = src->nb[axis];
    if (ggml_backend_meta_inner_extent(src, axis) >= slab) {
        return -1;
    }
    for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
        if (view->ne[dim] == src->ne[axis] && view->nb[dim] == slab) {
            return ggml_backend_meta_inner_extent(view, dim) < slab ? dim : -1;
        }
    }
    return -1;
}

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(const struct ggml_tensor * tensor, bool assume_sync);

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(
        ggml_backend_meta_simple_tensor_container & stc, const struct ggml_tensor * tensor, bool assume_sync) {
    // FIXME Currently this function preserves/erases the information in n_segments and nr in an inconsistent way.
    // Since the operations in question are developed specifically for llama.cpp this currently does not manifest as a bug there.
    // However, in a broader ggml context with arbitrary ggml graphs this can lead to unexpected results.
    ggml_backend_buffer_t tensor_buf = (tensor->buffer == nullptr && tensor->view_src != nullptr) ? tensor->view_src->buffer : tensor->buffer;
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor_buf);
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor_buf->context;

    auto split_states_equal = [&](const ggml_backend_meta_split_state & a, const ggml_backend_meta_split_state & b) -> bool {
        if (a.axis != b.axis) {
            return false;
        }
        if (a.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
            for (size_t j = 0; j < n_bufs; j++) {
                if ((a.ne[j] == 0) != (b.ne[j] == 0)) {
                    return false;
                }
            }
            return true;
        }
        for (size_t j = 0; j < n_bufs; j++) {
            int64_t sum_a = 0;
            for (size_t s = 0; s < a.n_segments; s++) {
                sum_a += a.ne[s*n_bufs + j] * a.nr[s];
            }
            int64_t sum_b = 0;
            for (size_t s = 0; s < b.n_segments; s++) {
                sum_b += b.ne[s*n_bufs + j] * b.nr[s];
            }
            if (sum_a != sum_b) {
                return false;
            }
        }
        return true;
    };

    auto handle_generic = [&](const std::vector<ggml_backend_meta_split_state> & src_ss, bool scalar_only) -> ggml_backend_meta_split_state {
        ggml_backend_meta_split_state ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            // The first valid source sets the split state from the UNKNOWN default:
            if (ret.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
                ret = src_ss[i];
                continue;
            }
            // If after the first source there is an inconsistency, restore the UNKNOWN default and terminate the loop:
            if (!split_states_equal(src_ss[i], ret)) {
                ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
                break;
            }
        }
        if (scalar_only && ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
            ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        GGML_ASSERT(ret.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
        return ret;
    };

    // Some ops process data on a per-row bases:
    auto handle_per_row = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0);
        return src_ss[0];
    };

    // Some ops broadcast the src1 data across src0:
    auto handle_bin_bcast = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS &&
                tensor->src[1]->ne[src_ss[0].axis] == 1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        if (src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[0].axis == src_ss[1].axis ||
           (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL)))) {
            return src_ss[0]; // GGML_OP_ADD_ID
        }
        GGML_ASSERT(tensor->src[2] == nullptr || src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_concat = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        const ggml_backend_meta_split_axis concat_axis = ggml_backend_meta_split_axis(ggml_get_op_params_i32(tensor, 0));
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis >= 0 && src_ss[1].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[1].axis);
            return src_ss[1];
        }
        if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[0].axis);
            return src_ss[0];
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis != concat_axis) {
            return src_ss[0];
        }
        if (src_ss[0].axis == concat_axis && src_ss[1].axis == concat_axis) {
            // Allow concatenating two tensors split along concat_axis with identical per-device ratios.
            return {concat_axis, {0}, {1}, 1};
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_mul_mat = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            ggml_backend_meta_split_state ret = src_ss[0];
            ret.axis = GGML_BACKEND_SPLIT_AXIS_0;
            ret.nr[0] = (src_ss[0].n_segments == 1) ? src_ss[0].nr[0] : 1;
            ret.n_segments = 1;
            return ret;
        }
        if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[1];
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            return {GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            return src_ss[0];
        }
        // batched matmul with the batches split across devices and a replicated activation
        if (src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 && src_ss[0].axis < GGML_MAX_DIMS &&
                src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        GGML_ABORT("unsupported mul_mat split states: node=%s src0=%s axis=%d src1=%s axis=%d",
            tensor->name, tensor->src[0]->name, (int) src_ss[0].axis, tensor->src[1]->name, (int) src_ss[1].axis);
        //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    };

    auto handle_reshape = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                int64_t base_ne_in = 1;
                for (int dim = 0; dim <= src_ss[0].axis; dim++) {
                    base_ne_in *= tensor->src[0]->ne[dim];
                }
                if (src_ss[0].n_segments == 1) {
                    base_ne_in /= src_ss[0].nr[0];
                    if (src_ss[0].axis == ggml_n_dims(tensor->src[0]) - 1 && src_ss[0].nr[0] == 1) {
                        return {ggml_backend_meta_split_axis(ggml_n_dims(tensor) - 1), {0}, {1}, 1};
                    }
                    if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && tensor->ne[0] == tensor->src[0]->ne[0] &&
                            tensor->ne[1] == 1 && src_ss[0].nr[0] == 1) {
                        bool complete_rows = true;
                        for (size_t j = 0; j < n_bufs; j++) {
                            const int64_t ne = src_ss[0].ne[j];
                            complete_rows = complete_rows && (ne == 0 || ne == tensor->src[0]->ne[0]);
                        }
                        if (complete_rows) {
                            // Move a complete dim-0 split to the following singleton dimension.
                            return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
                        }
                    }
                }
                // Reshape outputs use one segment; split-state propagation merges source segments.
                int64_t base_ne_out = 1;
                for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                    base_ne_out *= tensor->ne[dim];
                    if (base_ne_out % base_ne_in == 0) {
                        return {ggml_backend_meta_split_axis(dim), {0}, {uint32_t(base_ne_out/base_ne_in)}, 1};
                    }
                    if (base_ne_out > base_ne_in) {
                        GGML_ASSERT(src_ss[0].n_segments == 1);
                        GGML_ASSERT(src_ss[0].nr[0]      == 1);
                        return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                    }
                }
                GGML_ABORT("shape mismatch for %s", ggml_op_name(tensor->op));
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_cpy = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            return handle_reshape(src_ss);
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_view = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        const int axis = src_ss[0].axis;
        {
            // Keep the split axis when strides match; reshape is ambiguous across singleton dimensions.
            bool all_strides_the_same = true;
            for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                if (tensor->ne[dim] == 1 && tensor->src[0]->ne[dim] == 1) {
                    continue;
                }
                if (tensor->nb[dim] != tensor->src[0]->nb[dim]) {
                    all_strides_the_same = false;
                    break;
                }
            }
            if (all_strides_the_same) {
                if (axis >= 0 && axis < GGML_MAX_DIMS && tensor->ne[axis] < tensor->src[0]->ne[axis]) {
                    const int64_t off_el = (int64_t) (tensor->view_offs / tensor->src[0]->nb[axis]);
                    int64_t seg_pos = 0;
                    for (size_t seg = 0; seg < src_ss[0].n_segments; ++seg) {
                        int64_t seg_w = 0;
                        for (size_t j = 0; j < n_bufs; ++j) {
                            seg_w += src_ss[0].ne[seg*n_bufs + j];
                        }
                        const int64_t seg_span = seg_w * src_ss[0].nr[seg];
                        if (seg_w > 0 && off_el >= seg_pos && off_el + tensor->ne[axis] <= seg_pos + seg_span &&
                                (off_el - seg_pos) % seg_w == 0 && tensor->ne[axis] % seg_w == 0) {
                            return {src_ss[0].axis, {0}, {uint32_t(tensor->ne[axis] / seg_w)}, 1};
                        }
                        seg_pos += seg_span;
                    }
                    return {src_ss[0].axis, {0}, {1}, 1};
                }
                return src_ss[0];
            }
        }
        if (axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[0].n_segments > 1 &&
                tensor->nb[0] == tensor->src[0]->nb[0] &&
                tensor->nb[1] == (size_t) tensor->ne[0] * tensor->nb[0] &&
                tensor->nb[2] == (size_t) tensor->ne[1] * tensor->nb[1] &&
                tensor->ne[3] == tensor->src[0]->ne[1] * tensor->src[0]->ne[2] &&
                tensor->nb[3] == tensor->src[0]->nb[1]) {
            const int64_t off_el = (int64_t) (tensor->view_offs / tensor->src[0]->nb[0]);
            const int64_t slice_w = tensor->ne[0] * tensor->ne[1];
            int64_t seg_pos = 0;
            for (size_t seg = 0; seg < src_ss[0].n_segments; ++seg) {
                int64_t seg_w = 0;
                for (size_t j = 0; j < n_bufs; ++j) {
                    seg_w += src_ss[0].ne[seg*n_bufs + j];
                }
                const int64_t seg_span = seg_w * src_ss[0].nr[seg];
                if (seg_w > 0 && slice_w == seg_w && off_el >= seg_pos &&
                        off_el + slice_w * tensor->ne[2] <= seg_pos + seg_span &&
                        (off_el - seg_pos) % seg_w == 0) {
                    return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
                }
                seg_pos += seg_span;
            }
        }
        if (ggml_is_contiguous(tensor) && ggml_is_contiguous(tensor->src[0])) {
            return handle_reshape(src_ss);
        }
        if (!ggml_is_permuted(tensor) && !ggml_is_permuted(tensor->src[0]) && axis >= 0 && axis < GGML_MAX_DIMS-1) {
            for (int dim = 0; dim < GGML_MAX_DIMS-1; dim++) {
                if (tensor->nb[dim+1] == tensor->src[0]->nb[axis+1]) {
                    return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                }
            }
            GGML_ABORT("fatal error");
        }
        // permuted view: split the view dim that spans the src split axis, other dims must be inside one element of it or outside the span
        if (ggml_is_permuted(tensor) && !ggml_is_permuted(tensor->src[0]) && axis >= 0 && axis < GGML_MAX_DIMS-1) {
            const size_t nb_axis = tensor->src[0]->nb[axis];
            const size_t nb_next = tensor->src[0]->nb[axis+1];
            for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                const bool spans_axis = tensor->nb[dim]*tensor->ne[dim] == nb_next ||
                        (src_ss[0].n_segments == 1 && src_ss[0].nr[0] > 1 &&
                         tensor->nb[dim]*tensor->ne[dim]*src_ss[0].nr[0] == nb_next);
                if (tensor->ne[dim] == 1 || tensor->nb[dim] < nb_axis || !spans_axis) {
                    continue;
                }
                bool others_ok = true;
                for (int i = 0; i < GGML_MAX_DIMS; i++) {
                    if (i == dim || tensor->ne[i] == 1) {
                        continue;
                    }
                    others_ok = others_ok && (tensor->nb[i]*tensor->ne[i] <= tensor->nb[dim] || tensor->nb[i] % nb_next == 0);
                }
                if (others_ok) {
                    return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                }
            }
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
            return src_ss[0];
        }
        // a view that only regroups dims inside one slab of the split axis keeps the split,
        // the per-device strides are only rescaled above nb[axis] (e.g. the KV streams of a permuted q)
        if (axis >= 0 && axis < GGML_MAX_DIMS && tensor->view_offs == tensor->src[0]->view_offs) {
            const int dim = ggml_backend_meta_view_slab_dim(tensor, tensor->src[0], axis);
            if (dim >= 0) {
                ggml_backend_meta_split_state ret = src_ss[0];
                ret.axis = ggml_backend_meta_split_axis(dim);
                return ret;
            }
        }
        GGML_ABORT("view of permuted tensor not implemented");
        //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    };

    auto handle_permute = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                GGML_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {ggml_backend_meta_split_axis(tensor->op_params[src_ss[0].axis]), {0}, {src_ss[0].nr[0]}, 1};
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_transpose = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1: {
                GGML_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {ggml_backend_meta_split_axis(int(src_ss[0].axis) ^ 1), {0}, {src_ss[0].nr[0]}, 1};
            }
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3:
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_get_rows = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[0].n_segments == 1 && src_ss[0].nr[0] == 1 &&
                src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_set_rows = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        GGML_ASSERT(split_states_equal(src_ss[0], src_ss[2]));
        return src_ss[0];
    };

    auto handle_rope = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return src_ss[0];
    };

    auto handle_pad = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(tensor->op_params[2*src_ss[0].axis + 0] == 0);
            GGML_ASSERT(tensor->op_params[2*src_ss[0].axis + 1] == 0);
        }
        return src_ss[0];
    };

    auto handle_flash_attn_ext = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(tensor->src[3] == nullptr || src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        // every device reads its K/V heads through the full row lists
        GGML_ASSERT(tensor->src[5] == nullptr || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

        GGML_ASSERT(tensor->src[7] == nullptr || src_ss[7].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(tensor->src[6] == nullptr || src_ss[6].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }

        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2);
        const bool kv_split = src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_2;
        const bool kv_mirrored = src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED;
        GGML_ASSERT(kv_split || kv_mirrored);
        GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_0);
        GGML_ASSERT(tensor->src[6] == nullptr || src_ss[6].axis == GGML_BACKEND_SPLIT_AXIS_1 ||
                src_ss[6].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
    };

    auto handle_lightning_indexer = [&](
            const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        for (size_t i = 0; i < 4; i++) {
            GGML_ASSERT(src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
    };

    auto handle_ssm_conv = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(tensor->src[2] == nullptr || src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        if (src_ss[0].axis == src_ss[1].axis) {
            if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 || src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1) {
                ggml_backend_meta_split_state ret = src_ss[1];
                ret.axis = (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0) ? GGML_BACKEND_SPLIT_AXIS_1 : GGML_BACKEND_SPLIT_AXIS_0;
                return ret;
            }
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_gated_delta_net = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        // replay (src 6..9): the pending k, v and gates/betas are split by heads like k, v and g, n_rep is per seq
        const bool replay = tensor->src[6] != nullptr;
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            for (int i = 6; replay && i < 10; i++) {
                GGML_ASSERT(src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            return src_ss[0];
        }
        if (replay) {
            GGML_ASSERT(src_ss[6].axis == GGML_BACKEND_SPLIT_AXIS_1);
            GGML_ASSERT(src_ss[7].axis == GGML_BACKEND_SPLIT_AXIS_1);
            GGML_ASSERT(src_ss[8].axis == GGML_BACKEND_SPLIT_AXIS_1);
            GGML_ASSERT(src_ss[9].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_1);
        // state shape is [S_v, S_v, H_v, n_seqs] (s0 only); the heads dim is its own axis 2,
        // so a head-aligned split on the input cache lands on axis 2 here.
        GGML_ASSERT(src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_2 || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_1 || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_0);
        return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
    };

    auto calculate_split_state = [&]() -> ggml_backend_meta_split_state {
        if (ggml_nelements(tensor) == 0) {
            return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        if (ggml_backend_buffer_get_usage(tensor->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE && tensor->view_src == nullptr) {
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer));
            const ggml_backend_meta_device_context * dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
            ggml_backend_meta_split_state ret = dev_ctx->get_split_state(tensor, dev_ctx->get_split_state_ud);
            if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
                const int64_t granularity = ret.axis == GGML_BACKEND_SPLIT_AXIS_0 ? ggml_blck_size(tensor->type) : 1;
                int64_t ne_sum = 0;
                int64_t ne_dev[GGML_BACKEND_META_MAX_DEVICES] = {0};
                for (size_t s = 0; s < ret.n_segments; s++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        GGML_ASSERT(ret.ne[s*n_bufs + j] % granularity == 0);
                        const int64_t ne_sj = ret.ne[s*n_bufs + j] * ret.nr[s];
                        ne_sum += ne_sj;
                        ne_dev[j] += ne_sj;
                    }
                }
                GGML_ASSERT(ne_sum == tensor->ne[ret.axis]);
                // override split state with NONE if all data is on the same device:
                if (n_bufs > 1) {
                    size_t n_active_devs = 0;
                    size_t j_single = 0;
                    for (size_t j = 0; j < n_bufs; j++) {
                        if (ne_dev[j] > 0) {
                            n_active_devs++;
                            j_single = j;
                        }
                    }
                    if (n_active_devs == 1) {
                        ret.axis = GGML_BACKEND_SPLIT_AXIS_NONE;
                        memset(ret.ne, 0, sizeof(ret.ne));
                        ret.ne[j_single] = 1;
                        ret.nr[0] = 1;
                        ret.n_segments = 1;
                    }
                }
            } else if (ret.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || ret.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL || ret.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                GGML_ASSERT(ret.n_segments == 1);
                GGML_ASSERT(ret.nr[0] == 1);
            }
            return ret;
        }

        std::vector<ggml_backend_meta_split_state> src_ss(GGML_MAX_SRC, {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1});
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            src_ss[i] = ggml_backend_meta_get_split_state(stc, tensor->src[i], /*assume_sync =*/ true);
            if (src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN && i == 0 && tensor->op == GGML_OP_PAD && ggml_nelements(tensor->src[0]) == 0) {
                // Non-empty PAD of a 0-row tensor (e.g. build_sampling padding 0-output t_logits [V, 0] -> [V, 1]):
                // infer the non-zero AXIS_0 split from the upstream output projection weight without touching other 0-ne tensors.
                std::function<ggml_backend_meta_split_state(const ggml_tensor *)> infer_zero_src =
                    [&](const ggml_tensor * t) -> ggml_backend_meta_split_state {
                        if (t == nullptr) {
                            return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
                        }
                        if (ggml_nelements(t) > 0) {
                            return ggml_backend_meta_get_split_state(stc, t, /*assume_sync =*/ true);
                        }
                        if (t->op == GGML_OP_MUL_MAT && t->src[0] != nullptr && ggml_nelements(t->src[0]) > 0) {
                            const auto ws = ggml_backend_meta_get_split_state(stc, t->src[0], /*assume_sync =*/ true);
                            if (ws.axis == GGML_BACKEND_SPLIT_AXIS_1) {
                                ggml_backend_meta_split_state ret = ws;
                                ret.axis = GGML_BACKEND_SPLIT_AXIS_0;
                                if (ws.n_segments > 1) {
                                    // Preserve segment 0 per-device width for unpadded-vocab slice downstream
                                    for (size_t j = 0; j < n_bufs; ++j) {
                                        ret.ne[j] = 0;
                                        for (size_t seg = 0; seg < ws.n_segments; ++seg) {
                                            ret.ne[j] += ws.ne[seg * n_bufs + j] * ws.nr[seg];
                                        }
                                    }
                                }
                                ret.nr[0] = 1;
                                ret.n_segments = 1;
                                return ret;
                            }
                            if (ws.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                                return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
                            }
                        }
                        if (t->src[0] != nullptr && t->src[0] != t) {
                            auto ss = infer_zero_src(t->src[0]);
                            if (ss.axis == GGML_BACKEND_SPLIT_AXIS_0 && t->ne[0] > 0 && t->src[0]->ne[0] > 0 && t->ne[0] != t->src[0]->ne[0]) {
                                int64_t sum = 0;
                                for (size_t j = 0; j < n_bufs; ++j) {
                                    ss.ne[j] = (ss.ne[j] * t->ne[0]) / t->src[0]->ne[0];
                                    sum += ss.ne[j];
                                }
                                if (sum != t->ne[0] && n_bufs > 0) {
                                    ss.ne[0] += (t->ne[0] - sum);
                                }
                            }
                            return ss;
                        }
                        return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
                    };
                src_ss[0] = infer_zero_src(tensor->src[0]);
            }
            GGML_ASSERT(src_ss[i].axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
        }

        bool has_none_axis = false;
        bool all_axes_none_or_mirrored = true;
        ggml_backend_meta_split_state single_dev_ss = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            if (src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                if (!has_none_axis) {
                    single_dev_ss = src_ss[i];
                    has_none_axis = true;
                } else if (!split_states_equal(src_ss[i], single_dev_ss)) {
                    all_axes_none_or_mirrored = false;
                    break;
                }
            } else if (src_ss[i].axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                all_axes_none_or_mirrored = false;
                break;
            }
        }
        if (has_none_axis) {
            // if at least one NONE, then all other sources must be NONE with same dev or MIRRORED:
            GGML_ASSERT(all_axes_none_or_mirrored);
            if (tensor->op == GGML_OP_MUL_MAT || tensor->op == GGML_OP_MUL_MAT_ID) {
                // the synchronization pattern is to sync and restore MIRRORED after 2 matrix multiplications,
                //   therefore if src1 is already NONE, then we should transition back to PARTIAL/MIRRORED
                if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_NONE && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                    return {GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
                }
            } else if (tensor->op == GGML_OP_CPY) {
                GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_NONE);
            } else if (tensor->op == GGML_OP_SET_ROWS) {
                GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_NONE);
            } else if (tensor->op == GGML_OP_SET || tensor->op == GGML_OP_ACC) {
                GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_NONE);
            }
            return single_dev_ss;
        }

        ggml_backend_meta_split_state split_state;
        switch (tensor->op) {
            case GGML_OP_NONE: {
                if (tensor->src[0] != nullptr) {
                    split_state = src_ss[0];
                } else if (tensor->view_src != nullptr) {
                    // full-tensor view created with ggml_view_tensor, transparent for the split state
                    split_state = ggml_backend_meta_get_split_state(stc, tensor->view_src, /*assume_sync =*/ false);
                } else {
                    split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
                }
            } break;
            case GGML_OP_DUP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ADD:
            case GGML_OP_ADD_ID: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_ACC: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUB:
            case GGML_OP_MUL:
            case GGML_OP_DIV: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_SQR:
            case GGML_OP_SQRT:
            case GGML_OP_LOG:
            case GGML_OP_SIN:
            case GGML_OP_COS: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SUM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUM_ROWS:
            case GGML_OP_CUMSUM:
            case GGML_OP_MEAN:
            case GGML_OP_COUNT_EQUAL: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_ARGMAX: {
                if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[0].n_segments == 1 && src_ss[0].nr[0] == 1) {
                    split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
                } else {
                    split_state = handle_per_row(src_ss);
                }
            } break;
            case GGML_OP_REPEAT:
            case GGML_OP_REPEAT_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CONCAT: {
                split_state = handle_concat(src_ss);
            } break;
            case GGML_OP_SILU_BACK:
            case GGML_OP_SIGMOID_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:
            case GGML_OP_RMS_NORM_BACK:
            case GGML_OP_GROUP_NORM:
            case GGML_OP_L2_NORM: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_MUL_MAT:
            case GGML_OP_MUL_MAT_ID: {
                split_state = handle_mul_mat(src_ss);
            } break;
            case GGML_OP_OUT_PROD: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SET: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_CPY: {
                split_state = handle_cpy(src_ss);
            } break;
            case GGML_OP_CONT:
            case GGML_OP_RESHAPE: {
                split_state = handle_reshape(src_ss);
            } break;
            case GGML_OP_VIEW: {
                split_state = handle_view(src_ss);
            } break;
            case GGML_OP_PERMUTE: {
                split_state = handle_permute(src_ss);
            } break;
            case GGML_OP_TRANSPOSE: {
                split_state = handle_transpose(src_ss);
            } break;
            case GGML_OP_GET_ROWS: {
                split_state = handle_get_rows(src_ss);
            } break;
            case GGML_OP_GET_ROWS_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SET_ROWS: {
                split_state = handle_set_rows(src_ss);
            } break;
            case GGML_OP_DIAG: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SOFT_MAX:
            case GGML_OP_SOFT_MAX_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_ROPE: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_ROPE_BACK: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_CLAMP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CONV_TRANSPOSE_1D:
            case GGML_OP_IM2COL:
            case GGML_OP_IM2COL_BACK:
            case GGML_OP_IM2COL_3D:
            case GGML_OP_CONV_2D:
            case GGML_OP_CONV_3D:
            case GGML_OP_CONV_2D_DW:
            case GGML_OP_CONV_TRANSPOSE_2D:
            case GGML_OP_POOL_1D:
            case GGML_OP_POOL_2D:
            case GGML_OP_POOL_2D_BACK:
            case GGML_OP_UPSCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_PAD: {
                split_state = handle_pad(src_ss);
            } break;
            case GGML_OP_PAD_REFLECT_1D:
            case GGML_OP_ROLL: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ARANGE: {
                // no sources, every device computes the full range
                split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
            } break;
            case GGML_OP_TIMESTEP_EMBEDDING: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ARGSORT: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_TOP_K: {
                if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[0].n_segments == 1 && src_ss[0].nr[0] == 1) {
                    split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
                } else {
                    split_state = handle_per_row(src_ss);
                }
            } break;
            case GGML_OP_LEAKY_RELU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_FILL: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_FLASH_ATTN_EXT: {
                split_state = handle_flash_attn_ext(src_ss);
            } break;
            case GGML_OP_FLASH_ATTN_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SSM_CONV: {
                split_state = handle_ssm_conv(src_ss);
            } break;
            case GGML_OP_SSM_SCAN:
            case GGML_OP_WIN_PART:
            case GGML_OP_WIN_UNPART:
            case GGML_OP_GET_REL_POS:
            case GGML_OP_ADD_REL_POS:
            case GGML_OP_RWKV_WKV6:
            case GGML_OP_GATED_LINEAR_ATTN:
            case GGML_OP_RWKV_WKV7:
            case GGML_OP_SOLVE_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_GATED_DELTA_NET: {
                split_state = handle_gated_delta_net(src_ss);
            } break;
            case GGML_OP_LIGHTNING_INDEXER: {
                split_state = handle_lightning_indexer(src_ss);
            } break;
            case GGML_OP_DSV4_HC_COMB:
            case GGML_OP_DSV4_HC_PRE:
            case GGML_OP_DSV4_HC_POST:
            case GGML_OP_TOP_K_MASK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_UNARY: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_MAP_CUSTOM1:
            case GGML_OP_MAP_CUSTOM2:
            case GGML_OP_MAP_CUSTOM3:
            case GGML_OP_CUSTOM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_CROSS_ENTROPY_LOSS:
            case GGML_OP_CROSS_ENTROPY_LOSS_BACK: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_OPT_STEP_ADAMW:
            case GGML_OP_OPT_STEP_SGD:
            case GGML_OP_GLU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            default: {
                GGML_ABORT("ggml op not implemented: %s", ggml_op_name(tensor->op));
                split_state = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            } break;
        }
        if (split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS && split_state.n_segments == 1) {
            if (tensor->ne[split_state.axis] == 0) {
                return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
            bool first_src_split_by_axis = true;
            const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor_buf);

            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || src_ss[i].axis < 0 || src_ss[i].axis >= GGML_MAX_DIMS) {
                    continue;
                }
                if (first_src_split_by_axis) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        // Take over ratio from src:
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[s*n_bufs + j] = 0;
                        }
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[j] += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        split_state.ne[j] *= tensor->ne[split_state.axis];
                        if (split_state.ne[j] != 0 || tensor->src[i]->ne[src_ss[i].axis] != 0) {
                            const int64_t div = tensor->src[i]->ne[src_ss[i].axis] * split_state.nr[0];
                            GGML_ASSERT(split_state.ne[j] % div == 0);
                            split_state.ne[j] /= div;
                        }
                    }
                } else {
                        for (size_t j = 0; j < n_bufs; j++) {
                        // Assert that ratio is consistent:
                        int64_t sum = 0;
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            sum += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        GGML_ASSERT(split_state.ne[j]*split_state.nr[0] * tensor->src[i]->ne[src_ss[i].axis]
                                                                 == sum * tensor->ne[split_state.axis]);
                    }
                }
                first_src_split_by_axis = false;
            }
            GGML_ASSERT(!first_src_split_by_axis);
        }
        return split_state;
    };

    auto it = buf_ctx->split_state_cache.find(tensor);
    if (it != buf_ctx->split_state_cache.end() && memcmp(it->second.second, (const char *) tensor, sizeof(it->second.second)) != 0) {
        buf_ctx->split_state_cache.erase(it);
        it = buf_ctx->split_state_cache.end();
    }

    ggml_backend_meta_split_state ret;
    if (it == buf_ctx->split_state_cache.end()) {
        const ggml_backend_meta_split_state computed = calculate_split_state();
        auto & entry = buf_ctx->split_state_cache[tensor];
        entry.first = computed;
        memcpy(entry.second, tensor, sizeof(entry.second));
        ret = computed;
        if (buf_ctx->debug > 0) {
            std::string srcs_info;
            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                    continue;
                }
                if (!srcs_info.empty()) {
                    srcs_info += ", ";
                }
                const ggml_backend_meta_split_state split_state =
                        ggml_backend_meta_get_split_state(tensor->src[i], true);
                GGML_ASSERT(split_state.n_segments == 1);
                const char * axis_name = ggml_backend_meta_split_axis_name(split_state.axis);
                std::string ne_info;
                for (size_t j = 0; j < n_bufs; j++) {
                    if (!ne_info.empty()) {
                        ne_info += ", ";
                    }
                    ne_info += std::to_string(split_state.ne[j]) + "x" + std::to_string(split_state.nr[0]);
                }
                srcs_info += std::string(tensor->src[i]->name) + "[" + ggml_op_name(tensor->src[i]->op) + ", " + axis_name + ", {" + ne_info + "}]";
            }
            std::string ne_info;
            for (size_t j = 0; j < n_bufs; j++) {
                if (!ne_info.empty()) {
                    ne_info += ", ";
                }
                ne_info += std::to_string(ret.ne[j]) + "x" + std::to_string(ret.nr[0]);
            }
            GGML_LOG_DEBUG("SPLIT_STATE: {%s} -> %s[%s, %s, {%s}]\n", srcs_info.c_str(), tensor->name, ggml_op_name(tensor->op),
                ggml_backend_meta_split_axis_name(ret.axis), ne_info.c_str());
        }
    } else {
        ret = it->second.first;
    }
    if (assume_sync && ret.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
        ret.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    }
#ifndef NDEBUG
    if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
        int64_t ne_ret = 0;
        for (size_t s = 0; s < ret.n_segments; s++) {
            for (size_t j = 0; j < n_bufs; j++) {
                ne_ret += ret.ne[s*n_bufs + j] * ret.nr[s];
            }
        }
        assert(ne_ret == tensor->ne[int(ret.axis)]);
    }
#endif // NDEBUG
    return ret;
}

static bool ggml_backend_meta_is_host_view(const struct ggml_tensor * tensor) {
    return ggml_is_view(tensor) && ggml_backend_buffer_is_host(tensor->view_src->buffer);
}

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(const struct ggml_tensor * tensor, bool assume_sync) {
    // [TAG_META_HOST_VIEWS]
    // TODO: technically, this check should not be needed if the backend scheduler correctly prevents assigning
    //       such host-buffer views to the meta backend. figure out how to update the scheduler logic to achieve that
    //       ref: https://github.com/ggml-org/llama.cpp/pull/30217
    ggml_backend_buffer_t tensor_buf = (tensor->buffer == nullptr && tensor->view_src != nullptr) ? tensor->view_src->buffer : tensor->buffer;
    if (!ggml_backend_buffer_is_meta(tensor_buf)) {
        GGML_ASSERT(ggml_backend_meta_is_host_view(tensor));

        // the view is not allocated in the meta buffer, it is not split across the sub-devices
        return { GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1 };
    }

    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor_buf->context;
    return ggml_backend_meta_get_split_state(buf_ctx->get_simple_tensor_container(tensor), tensor, assume_sync);
}

static void * ggml_backend_meta_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer);
    return (void *) 0x1000000000000000; // FIXME
}

static enum ggml_status ggml_backend_meta_buffer_init_tensor_impl(ggml_backend_meta_simple_tensor_container & stc, ggml_tensor * tensor) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    const size_t n_simple_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(stc, tensor, /*assume_sync =*/ true);
    GGML_ASSERT(ggml_nelements(tensor) == 0 || split_state.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
    GGML_ASSERT(split_state.n_segments <= 16);

    int split_dim = split_state.axis;

    std::vector<ggml_tensor *> simple_tensors;
    simple_tensors.reserve(n_simple_bufs);
    for (size_t j = 0; j < n_simple_bufs; j++) {
        ggml_context          * simple_ctx = stc.ctxs[j].get();
        ggml_backend_buffer_t   simple_buf = buf_ctx->bufs[j].get();

        int64_t ne[GGML_MAX_DIMS];
        size_t  nb[GGML_MAX_DIMS];
        for (size_t k = 0; k < GGML_MAX_DIMS; k++) {
            ne[k] = tensor->ne[k];
            nb[k] = tensor->nb[k];
        }

        if (split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
            // TODO: the following assert fails for llama-parallel even though the results are correct:
            // GGML_ASSERT(ggml_is_contiguously_allocated(tensor));
            ne[split_dim] = 0;
            for (size_t s = 0; s < split_state.n_segments; s++) {
                ne[split_dim] += split_state.ne[s*n_simple_bufs + j] * split_state.nr[s];
            }
            for (int i = 0; i < GGML_MAX_DIMS; i++) {
                if (tensor->nb[i] > tensor->nb[split_dim]) {
                    nb[i] = tensor->nb[i] * ne[split_dim]/tensor->ne[split_dim];
                }
            }
        } else if (split_dim == GGML_BACKEND_SPLIT_AXIS_NONE && split_state.ne[j] == 0) {
            for (int i = 0; i < GGML_MAX_DIMS; i++) {
                ne[i] = 0;
                nb[i] = 0;
            }
        }

        ggml_tensor * t_ij = ggml_new_tensor(simple_ctx, tensor->type, GGML_MAX_DIMS, ne);
        t_ij->op = tensor->op;
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            t_ij->nb[i] = nb[i];
        }
        t_ij->flags = tensor->flags;
        memcpy(t_ij->op_params, tensor->op_params, sizeof(tensor->op_params));
        ggml_set_name(t_ij, tensor->name);
        t_ij->buffer = simple_buf;
        t_ij->view_src = tensor->view_src;
        t_ij->view_offs = tensor->view_offs;
        if (t_ij->view_src != nullptr && ggml_backend_buffer_is_meta(t_ij->view_src->buffer)) {
            t_ij->view_src = ggml_backend_meta_buffer_simple_tensor(tensor->view_src, j);
            if (t_ij->view_offs > 0 && split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
                GGML_ASSERT(tensor->ne[split_dim] != 0);
                const int split_dim_view_src = ggml_backend_meta_get_split_state(tensor->view_src, /*assume_sync =*/ true).axis;
                GGML_ASSERT(split_dim_view_src >= 0 && split_dim_view_src < GGML_MAX_DIMS);

                // The offset can be internal to the data split, in those cases the view offset should not be scaled.
                // If however, the offset is larger than the data split then it needs to be scaled proportionally.
                bool split_internal_offset = (t_ij->view_offs <= tensor->view_src->nb[split_dim_view_src]) || (t_ij->view_offs < tensor->nb[split_dim]);
                for (int i = 0; i < GGML_MAX_DIMS; i++) {
                    const size_t dim_size = tensor->ne[i] * tensor->nb[i];
                    if (tensor->view_offs <= dim_size && dim_size < tensor->nb[split_dim]) {
                        split_internal_offset = true;
                        break;
                    }
                }
                if (!split_internal_offset) {
                    t_ij->view_offs = t_ij->view_offs * ne[split_dim]/tensor->ne[split_dim];
                }
            }
        }
        // TODO: revisit once the graph allocator has been refactored, see https://github.com/ggml-org/llama.cpp/pull/25051#issuecomment-4842873396
        ggml_backend_buffer_t init_buf = simple_buf;
        if (t_ij->view_src != nullptr) {
            t_ij->data = (char *) t_ij->view_src->data + t_ij->view_offs;
            // views inherit the source slice's concrete sub-buffer (issue 22197)
            if (tensor->view_src != nullptr && ggml_backend_buffer_is_meta(tensor->view_src->buffer)
                    && t_ij->view_src->buffer != nullptr) {
                t_ij->buffer = t_ij->view_src->buffer;
                init_buf     = t_ij->view_src->buffer;
            }
        } else if (simple_buf != nullptr) {
            if (ggml_backend_buffer_is_multi_buffer(simple_buf)) {
                GGML_ABORT("multi buffers are not supported by the meta backend");
            }
            t_ij->data = (char *) ggml_backend_buffer_get_base(simple_buf)
                + size_t(tensor->data) - size_t(ggml_backend_buffer_get_base(tensor->buffer));
        }

        if (init_buf) {
            // the backend that owns the buffer will set .extra
            ggml_backend_buffer_init_tensor(init_buf, t_ij);
        } else {
            t_ij->extra = tensor->extra;
        }

        for (int i = 0; i < GGML_MAX_SRC; i++) {
            t_ij->src[i] = tensor->src[i];
            if (tensor->src[i] == tensor) {
                t_ij->src[i] = t_ij;
            } else if (t_ij->src[i] != nullptr && ggml_backend_buffer_is_meta(t_ij->src[i]->buffer)) {
                t_ij->src[i] = ggml_backend_meta_buffer_simple_tensor(tensor->src[i], j);
            }
        }

        simple_tensors.push_back(t_ij);
    }

    if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
        for (size_t j = 0; j < n_simple_bufs; j++) {
            if (split_state.ne[j] == 0) {
                simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            }
        }
    }

    // If one of the sources has a zero-sized slice, disable the computation:
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i] == nullptr || !ggml_backend_buffer_is_meta(tensor->src[i]->buffer)) {
            continue;
        }

        const ggml_backend_meta_split_state split_state_src = ggml_backend_meta_get_split_state(tensor->src[i], /*assume_sync =*/ true);
        if (split_state_src.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
            for (size_t j = 0; j < n_simple_bufs; j++) {
                if (split_state_src.ne[j] == 0) {
                    simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                }
            }
            continue;
        }
        if (split_state_src.axis < 0 || split_state_src.axis >= GGML_MAX_DIMS) {
            continue;
        }
        for (size_t j = 0; j < n_simple_bufs; j++) {
            int64_t ne_sum = 0;
            for (size_t s = 0; s < split_state_src.n_segments; s++) {
                ne_sum += split_state_src.ne[s*n_simple_bufs + j] * split_state_src.nr[s];
            }
            if (ne_sum == 0) {
                simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            }
        }
    }

    stc.simple_tensors[tensor] = simple_tensors;

    return GGML_STATUS_SUCCESS;
}

static enum ggml_status ggml_backend_meta_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    if (buf_ctx->stc_static.simple_tensors.find(tensor) != buf_ctx->stc_static.simple_tensors.end()) {
        return ggml_backend_meta_buffer_init_tensor_impl(buf_ctx->stc_static, tensor);
    }
    buf_ctx->stc_compute_index = buf_ctx->stc_compute_index_next;
    buf_ctx->stc_compute_dirty = true;
    return ggml_backend_meta_buffer_init_tensor_impl(buf_ctx->stc_compute[buf_ctx->stc_compute_index], tensor);
}

static void ggml_backend_meta_buffer_memset_tensor(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state =
            ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        for (int64_t row = 0; row < row_count; row++) {
                            ggml_backend_tensor_memset(simple_tensor, value,
                                    simple_offsets[j] + (row_start + row)*simple_tensor->nb[1], nbytes);
                        }
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            return;
        }

        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    for (int64_t row = 0; row < row_count; row++) {
                        ggml_backend_tensor_memset(simple_tensor, value,
                                simple_offsets[j] + (row_start + row)*simple_tensor->nb[2], nbytes);
                    }
                    simple_offsets[j] += nbytes;
                }
            }
        }
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        / chunk_size_full;
            const int64_t i_stop  = (offset + size) / chunk_size_full;
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size == 0) {
                    continue;
                }
                for (int64_t i = i_start; i < i_stop; i++) {
                    ggml_backend_tensor_memset(simple_tensor, value, i*chunk_size, chunk_size);
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            GGML_ASSERT(value == 0);
            [[fallthrough]];
        }
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                ggml_backend_tensor_memset(simple_tensor, value, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_bufs; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_memset(simple_tensor, value, offset, size);
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

namespace {

// Lightweight persistent helper pool for parallel multi-device host<->device transfers in Meta buffers.
// Runs index 0 on the caller thread and indices 1..n-1 on persistent worker threads (zero spawn overhead).
struct meta_xfer_pool {
    struct worker {
        std::mutex              mtx;
        std::condition_variable cv;
        std::function<void()>   fn;
        bool                    busy = false;
        bool                    stop = false;
        std::thread             thr;

        worker() : thr([this]() {
            std::unique_lock<std::mutex> lk(mtx);
            while (true) {
                cv.wait(lk, [this]() { return busy || stop; });
                if (stop) {
                    return;
                }
                auto f = std::move(fn);
                lk.unlock();
                f();
                lk.lock();
                busy = false;
                cv.notify_one();
            }
        }) {}

        ~worker() {
            {
                std::lock_guard<std::mutex> lk(mtx);
                stop = true;
            }
            cv.notify_one();
            if (thr.joinable()) {
                thr.join();
            }
        }

        void submit(std::function<void()> f) {
            {
                std::lock_guard<std::mutex> lk(mtx);
                fn   = std::move(f);
                busy = true;
            }
            cv.notify_one();
        }

        void wait() {
            std::unique_lock<std::mutex> lk(mtx);
            cv.wait(lk, [this]() { return !busy; });
        }
    };

    std::mutex                           pool_mtx;
    std::vector<std::unique_ptr<worker>> workers;

    static meta_xfer_pool & instance() {
        static meta_xfer_pool p;
        return p;
    }

    template <typename Fn>
    void parallel_for(size_t n, Fn && fn) {
        if (n <= 1) {
            if (n == 1) {
                fn(0);
            }
            return;
        }
        std::unique_lock<std::mutex> plk(pool_mtx, std::try_to_lock);
        if (!plk.owns_lock()) {
            for (size_t j = 0; j < n; ++j) {
                fn(j);
            }
            return;
        }
        while (workers.size() < n - 1) {
            workers.push_back(std::make_unique<worker>());
        }
        for (size_t j = 1; j < n; ++j) {
            workers[j - 1]->submit([&, j]() { fn(j); });
        }
        fn(0);
        for (size_t j = 1; j < n; ++j) {
            workers[j - 1]->wait();
        }
    }
};

} // namespace

static void ggml_backend_meta_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        size_t offset_data = 0;
        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                if (row_count == 1 && split_state.nr[s] > 1) {
                    size_t seg_stride_data = 0;
                    for (size_t j = 0; j < n_bufs; j++) {
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        seg_stride_data += split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                    }
                    size_t off_in_seg = 0;
                    size_t seg_off_j[GGML_BACKEND_META_MAX_DEVICES];
                    size_t seg_nbytes_j[GGML_BACKEND_META_MAX_DEVICES];
                    size_t simple_off_j[GGML_BACKEND_META_MAX_DEVICES];
                    for (size_t j = 0; j < n_bufs; j++) {
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        seg_off_j[j]    = off_in_seg;
                        seg_nbytes_j[j] = nbytes;
                        simple_off_j[j] = simple_offsets[j];
                        if (nbytes > 0) {
                            simple_offsets[j] += split_state.nr[s] * nbytes;
                        }
                        off_in_seg += nbytes;
                    }
                    auto do_seg_set = [&](size_t j) {
                        const size_t nbytes = seg_nbytes_j[j];
                        if (nbytes == 0) {
                            return;
                        }
                        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_data + seg_off_j[j],
                            simple_off_j[j] + row_start * simple_tensor->nb[1], nbytes,
                            split_state.nr[s], nbytes, seg_stride_data);
                    };
                    if (n_bufs >= 2 && split_state.nr[s] * seg_stride_data >= 256 * 1024) {
                        meta_xfer_pool::instance().parallel_for(n_bufs, do_seg_set);
                    } else {
                        for (size_t j = 0; j < n_bufs; j++) {
                            do_seg_set(j);
                        }
                    }
                    offset_data += split_state.nr[s] * seg_stride_data;
                    continue;
                }
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_data,
                            simple_offsets[j] + row_start * simple_tensor->nb[1], nbytes,
                            row_count, simple_tensor->nb[1], tensor->nb[1]);
                        offset_data       += nbytes;
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            GGML_ASSERT(offset_data*row_count == size);
            return;
        }
        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_data,
                        simple_offsets[j] + row_start * simple_tensor->nb[2], nbytes,
                        row_count, simple_tensor->nb[2], tensor->nb[2]);
                    offset_data       += nbytes;
                    simple_offsets[j] += nbytes;
                }
            }
        }
        GGML_ASSERT(offset_data*row_count == size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            size_t offsets_j[GGML_BACKEND_META_MAX_DEVICES];
            size_t sizes_j[GGML_BACKEND_META_MAX_DEVICES];
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                offsets_j[j] = offset_j;
                sizes_j[j]   = chunk_size_j;
                offset_j    += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
            auto do_set = [&](size_t j) {
                const size_t chunk_size_j = sizes_j[j];
                if (chunk_size_j == 0) {
                    return;
                }
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t simple_offset = i_start * chunk_size_j;
                ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offsets_j[j], simple_offset, chunk_size_j, i_stop - i_start, chunk_size_j, chunk_size_full);
            };
            if (n_bufs >= 2 && size >= 256 * 1024) {
                meta_xfer_pool::instance().parallel_for(n_bufs, do_set);
            } else {
                for (size_t j = 0; j < n_bufs; j++) {
                    do_set(j);
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            auto do_set = [&](size_t j) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                ggml_backend_tensor_set(simple_tensor, data, offset, size);
            };
            if (n_bufs >= 2 && size >= 256 * 1024) {
                meta_xfer_pool::instance().parallel_for(n_bufs, do_set);
            } else {
                for (size_t j = 0; j < n_bufs; j++) {
                    do_set(j);
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_bufs; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_set(simple_tensor, data, offset, size);
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            GGML_ASSERT(tensor->type == GGML_TYPE_F32);
            GGML_ASSERT(offset % sizeof(float) == 0);
            GGML_ASSERT(size   % sizeof(float) == 0);
            const size_t n_values = size / sizeof(float);
            size_t n_contributors = 0;
            for (size_t j = 0; j < n_bufs; j++) {
                n_contributors += split_state.ne[j] != 0;
            }
            const bool has_contributor_mask = n_contributors != 0;
            if (!has_contributor_mask) {
                n_contributors = n_bufs;
            }
            std::vector<float> tmp(n_values);
            for (size_t i = 0; i < n_values; i++) {
                tmp[i] = ((const float *) data)[i] / n_contributors;
            }
            std::vector<float> zero;
            if (has_contributor_mask) {
                zero.resize(n_values, 0.0f);
            }
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const float * partial = has_contributor_mask && split_state.ne[j] == 0 ? zero.data() : tmp.data();
                ggml_backend_tensor_set(simple_tensor, partial, offset, size);
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        size_t offset_data = 0;
        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                if (row_count == 1 && split_state.nr[s] > 1) {
                    size_t seg_stride_data = 0;
                    for (size_t j = 0; j < n_bufs; j++) {
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        seg_stride_data += split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                    }
                    size_t off_in_seg = 0;
                    size_t seg_off_j[GGML_BACKEND_META_MAX_DEVICES];
                    size_t seg_nbytes_j[GGML_BACKEND_META_MAX_DEVICES];
                    size_t simple_off_j[GGML_BACKEND_META_MAX_DEVICES];
                    for (size_t j = 0; j < n_bufs; j++) {
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        seg_off_j[j]    = off_in_seg;
                        seg_nbytes_j[j] = nbytes;
                        simple_off_j[j] = simple_offsets[j];
                        if (nbytes > 0) {
                            simple_offsets[j] += split_state.nr[s] * nbytes;
                        }
                        off_in_seg += nbytes;
                    }
                    auto do_seg_get = [&](size_t j) {
                        const size_t nbytes = seg_nbytes_j[j];
                        if (nbytes == 0) {
                            return;
                        }
                        const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_data + seg_off_j[j],
                            simple_off_j[j] + row_start * simple_tensor->nb[1], nbytes,
                            split_state.nr[s], nbytes, seg_stride_data);
                    };
                    if (n_bufs >= 2 && split_state.nr[s] * seg_stride_data >= 256 * 1024) {
                        meta_xfer_pool::instance().parallel_for(n_bufs, do_seg_get);
                    } else {
                        for (size_t j = 0; j < n_bufs; j++) {
                            do_seg_get(j);
                        }
                    }
                    offset_data += split_state.nr[s] * seg_stride_data;
                    continue;
                }
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_data,
                            simple_offsets[j] + row_start * simple_tensor->nb[1], nbytes,
                            row_count, simple_tensor->nb[1], tensor->nb[1]);
                        offset_data       += nbytes;
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            GGML_ASSERT(offset_data*row_count == size);
            return;
        }
        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_data,
                        simple_offsets[j] + row_start * simple_tensor->nb[2], nbytes,
                        row_count, simple_tensor->nb[2], tensor->nb[2]);
                    offset_data       += nbytes;
                    simple_offsets[j] += nbytes;
                }
            }
        }
        GGML_ASSERT(offset_data*row_count == size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            // A 1-row AXIS_0 view can carry a larger outer stride nb[1] from its parent; use its actual row size.
            const bool single_row_ax0 = (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) &&
                    tensor->ne[1] == 1 && tensor->ne[2] == 1 && tensor->ne[3] == 1;
            const size_t chunk_size_full = single_row_ax0
                    ? ggml_row_size(tensor->type, tensor->ne[0])
                    : tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            size_t offsets_j[GGML_BACKEND_META_MAX_DEVICES];
            size_t sizes_j[GGML_BACKEND_META_MAX_DEVICES];
            for (size_t j = 0; j < n_bufs; j++) {
                const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = single_row_ax0
                        ? ggml_row_size(simple_tensor->type, simple_tensor->ne[0])
                        : simple_tensor->nb[split_state.axis + 1];
                offsets_j[j] = offset_j;
                sizes_j[j]   = chunk_size_j;
                offset_j    += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
            auto do_get = [&](size_t j) {
                const size_t chunk_size_j = sizes_j[j];
                if (chunk_size_j == 0) {
                    return;
                }
                const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t simple_offset = i_start * chunk_size_j;
                ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offsets_j[j], simple_offset, chunk_size_j, i_stop - i_start, chunk_size_j, chunk_size_full);
            };
            if (n_bufs >= 2 && size >= 256 * 1024) {
                meta_xfer_pool::instance().parallel_for(n_bufs, do_get);
            } else {
                for (size_t j = 0; j < n_bufs; j++) {
                    do_get(j);
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            // TODO other simple backend may be better
            const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, 0);
            ggml_backend_tensor_get(simple_tensor, data, offset, size);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_bufs; j++) {
                if (split_state.ne[j] != 0) {
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_get(simple_tensor, data, offset, size);
                    break;
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    const size_t n_buffers = ggml_backend_meta_buffer_n_bufs(buffer);
    for (size_t i = 0; i < n_buffers; i++) {
        ggml_backend_buffer_clear(ggml_backend_meta_buffer_simple_buffer(buffer, i), value);
    }
}

static void ggml_backend_meta_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    for (size_t i = 0; i < buf_ctx->bufs.size(); i++) {
        ggml_backend_buffer_reset(ggml_backend_meta_buffer_simple_buffer(buffer, i));
    }
}

static const ggml_backend_buffer_i ggml_backend_meta_buffer_iface = {
    /* .free_buffer     = */ ggml_backend_meta_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_meta_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_meta_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_meta_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_meta_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_meta_buffer_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ ggml_backend_meta_buffer_clear,
    /* .reset           = */ ggml_backend_meta_buffer_reset,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

bool ggml_backend_buffer_is_meta(ggml_backend_buffer_t buf) {
    return buf != nullptr && buf->iface.free_buffer == ggml_backend_meta_buffer_iface.free_buffer;
}

void ggml_backend_meta_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    for (size_t i = 0; i < buf_ctx->bufs.size(); i++) {
        if (buf_ctx->bufs[i]) {
            ggml_backend_buffer_set_usage(buf_ctx->bufs[i].get(), usage);
        }
    }
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    const ggml_init_params params = {
        /*.mem_size   =*/ 1024*1024*ggml_tensor_overhead(), // FIXME
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_backend_meta_simple_tensor_container stc_static;
    ggml_backend_meta_simple_tensor_container stc_compute_0(params, n_simple_bufts);
    ggml_backend_meta_simple_tensor_container stc_compute_1(params, n_simple_bufts);

    size_t max_size = 0;
    std::vector<ggml_backend_buffer_t> bufs;
    bufs.reserve(n_simple_bufts);
    for (size_t i = 0; i < n_simple_bufts; i++) {
        bufs.push_back(ggml_backend_buft_alloc_buffer(ggml_backend_meta_buft_simple_buft(buft, i), size));
        GGML_ASSERT(bufs.back() != nullptr);
        max_size = std::max(max_size, ggml_backend_buffer_get_size(bufs.back()));
    }
    ggml_backend_meta_buffer_context * buf_ctx = new ggml_backend_meta_buffer_context(stc_static, stc_compute_0, stc_compute_1, params, bufs);

    return ggml_backend_buffer_init(buft, ggml_backend_meta_buffer_iface, buf_ctx, max_size);
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    constexpr size_t compute_headroom = 16; // Maximum number of views per statically allocated tensor that can be created between evals.
    constexpr size_t compute_headroom_min = 256; // A buffer with few tensors can still get many views, e.g. a KV cache shared by many layers.
    const ggml_init_params params_static = {
        /*.mem_size   =*/ n_tensors * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    const ggml_init_params params_compute = {
        /*.mem_size   =*/ std::max(compute_headroom * n_tensors, compute_headroom_min) * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_backend_meta_simple_tensor_container stc_static   (params_static,  n_simple_bufts);
    ggml_backend_meta_simple_tensor_container stc_compute_0(params_compute, n_simple_bufts);
    ggml_backend_meta_simple_tensor_container stc_compute_1(params_compute, n_simple_bufts);

    std::vector<ggml_backend_buffer_t> bufs(n_simple_bufts, nullptr);
    ggml_backend_meta_buffer_context * meta_buf_ctx = new ggml_backend_meta_buffer_context(stc_static, stc_compute_0, stc_compute_1, params_compute, bufs);

    ggml_backend_buffer_t meta_buf = ggml_backend_buffer_init(buft, ggml_backend_meta_buffer_iface, meta_buf_ctx, 0);
    for (int i = 0; i < n_tensors; i++) {
        ggml_tensor * t = tensors[i];
        t->buffer = meta_buf;
        ggml_backend_meta_buffer_init_tensor_impl(meta_buf_ctx->stc_static, t);
        t->data = (void *) 0x2000000000000000; // FIXME
    }
    for (size_t i = 0; i < n_simple_bufts; i++) {
        ggml_context * ctx = meta_buf_ctx->stc_static.ctxs[i].get();
        ggml_backend_buffer_type_t simple_buft = ggml_backend_meta_buft_simple_buft(buft, i);

        // If a ggml_context only has zero-sized tensors, ggml_backend_alloc_ctx_tensors_from_buft returns NULL.
        // For those edge cases, allocate a dummy buffer instead.
        bool any_nonzero_slice = false;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_nelements(t) != 0) {
                any_nonzero_slice = true;
                break;
            }
        }
        if (any_nonzero_slice) {
            meta_buf_ctx->bufs[i].reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, simple_buft));
        } else {
            meta_buf_ctx->bufs[i].reset(ggml_backend_buft_alloc_buffer(simple_buft, 0));
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                t->buffer = meta_buf_ctx->bufs[i].get();
            }
        }
        GGML_ASSERT(meta_buf_ctx->bufs[i]);
        meta_buf->size = std::max(meta_buf->size, ggml_backend_buffer_get_size(meta_buf_ctx->bufs[i].get()));
    }
    return meta_buf;
}

//
// meta backend
//

static ggml_guid_t ggml_backend_meta_guid() {
    static ggml_guid guid = {0xf1, 0x0e, 0x34, 0xcf, 0x9c, 0x6f, 0x43, 0xcb, 0x96, 0x92, 0xbe, 0x8e, 0xbb, 0x71, 0x3f, 0xda};
    return &guid;
}

struct ggml_backend_meta_context {
    struct cgraph_config {
        ggml_cgraph * cgraph_main = nullptr;
        int           offset      = 0; // Node offset vs. original graph

        std::vector<ggml_cgraph *> cgraphs_aux;
    };
    struct backend_config {
        ggml_backend_t backend;

        std::vector<cgraph_config>           cgraphs;
        std::vector<ggml_tensor *>           nodes;
        std::vector<ggml_backend_buffer_ptr> bufs;

        backend_config(ggml_backend_t backend, const size_t n_reduce_steps) : backend(backend) {
            bufs.resize(n_reduce_steps);
        }
    };
    std::string                 name;
    std::vector<backend_config> backend_configs;
    ggml_context_ptr            ctx;
    std::vector<ggml_cgraph *>  cgraphs_aux;
    std::vector<ggml_tensor *>  nodes_aux;
    size_t                      n_reduce_steps;
    int                         max_nnodes     = 0;
    size_t                      max_sub_nnodes = 0;
    size_t                      max_tmp_size   = 0;
    size_t                      max_subgraphs  = 0;
    size_t                      n_subgraphs   = 0;
    uint64_t                    uid           = 0;

    enum meta_sync_kind {
        META_SYNC_NONE = 0,
        META_SYNC_ALLREDUCE,
        META_SYNC_SELECT_AXIS0,   // batched ARGMAX / TOP_K on AXIS_0
        META_SYNC_GET_ROWS_AXIS1, // GET_ROWS on AXIS_1 with MIRRORED indices (excluded from GPU cgraph)
    };
    struct fused_ar_desc {
        int                  mode;
        float                post_eps;
        float                pre_eps;
        struct ggml_tensor * ar_in[2];
        struct ggml_tensor * post_w[2];
        struct ggml_tensor * residual[2];
        struct ggml_tensor * res_out[2];
        struct ggml_tensor * pre_w[2];
        struct ggml_tensor * norm_out[2];
    };
    struct fused_ar_plan {
        int           mode       = 0;
        int           skip_nodes = 0;
        float         post_eps   = 0.0f;
        float         pre_eps    = 0.0f;
        ggml_tensor * post_w[2]   = { nullptr, nullptr };
        ggml_tensor * residual[2] = { nullptr, nullptr };
        ggml_tensor * res_out[2]  = { nullptr, nullptr };
        ggml_tensor * pre_w[2]    = { nullptr, nullptr };
        ggml_tensor * norm_out[2] = { nullptr, nullptr };
    };
    struct subgraph_sync {
        meta_sync_kind   kind         = META_SYNC_NONE;
        bool             exclude_last = false;
        std::vector<int> node_idxs; // indices in cgraph->nodes for SELECT_AXIS0 / GET_ROWS_AXIS1
        fused_ar_plan    fused_ar;
    };
    std::vector<subgraph_sync> subgraph_syncs;

    struct meta_graph_plan {
        uint64_t                                 uid            = 0;
        ggml_context_ptr                         ctx;
        std::vector<ggml_cgraph *>               cgraphs_aux;
        std::vector<ggml_tensor *>               nodes_aux;
        int                                      max_nnodes     = 0;
        size_t                                   max_sub_nnodes = 0;
        size_t                                   max_subgraphs  = 0;
        size_t                                   n_subgraphs    = 0;
        std::vector<subgraph_sync>               subgraph_syncs;
        std::vector<std::vector<cgraph_config>>  bc_cgraphs;
        std::vector<std::vector<ggml_tensor *>>  bc_nodes;
    };
    std::vector<std::unique_ptr<meta_graph_plan>> plan_cache;
    int                                           plan_cache_max = 8;

    void swap_active_with_plan(meta_graph_plan & p) {
        std::swap(uid,            p.uid);
        std::swap(ctx,            p.ctx);
        std::swap(cgraphs_aux,    p.cgraphs_aux);
        std::swap(nodes_aux,      p.nodes_aux);
        std::swap(max_nnodes,     p.max_nnodes);
        std::swap(max_sub_nnodes, p.max_sub_nnodes);
        std::swap(max_subgraphs,  p.max_subgraphs);
        std::swap(n_subgraphs,    p.n_subgraphs);
        std::swap(subgraph_syncs, p.subgraph_syncs);
        if (p.bc_cgraphs.size() != backend_configs.size()) {
            p.bc_cgraphs.resize(backend_configs.size());
            p.bc_nodes.resize(backend_configs.size());
        }
        for (size_t j = 0; j < backend_configs.size(); ++j) {
            std::swap(backend_configs[j].cgraphs, p.bc_cgraphs[j]);
            std::swap(backend_configs[j].nodes,   p.bc_nodes[j]);
        }
    }

    struct topk_cache_entry {
        const void *        src0_data = nullptr;
        const ggml_tensor * idx_node  = nullptr;
        std::vector<float>  vals;
    };
    std::deque<topk_cache_entry>       topk_cache;
    std::deque<std::vector<int32_t>>   select_idx_bufs;
    std::deque<std::vector<char>>      select_fb_bufs;

    ggml_context_ptr           select_aux_ctx;
    std::vector<ggml_cgraph *> select_cgraphs_aux;
    size_t                     select_aux_cap = 0;

    void *                               comm_ctx             = nullptr;
    ggml_backend_comm_allreduce_tensor_t comm_allreduce       = nullptr;
    typedef bool (*ggml_backend_comm_allreduce_fused_t)(void * comm_ctx, const void * desc);
    ggml_backend_comm_allreduce_fused_t  comm_allreduce_fused = nullptr;

    struct submit_worker {
        ggml_backend_t            backend       = nullptr;
        ggml_cgraph *             pending_graph = nullptr;
        ggml_status               status        = GGML_STATUS_SUCCESS;
        std::atomic<uint64_t>     job_seq{0};
        std::atomic<uint64_t>     done_seq{0};
        std::atomic<bool>         sleeping{false};
        std::atomic<bool>         stop{false};
        std::mutex                mtx;
        std::condition_variable   cv;
        std::thread               thr;

        void start(ggml_backend_t b) {
            backend = b;
            thr = std::thread([this]() {
                uint64_t seen = 0;
                while (true) {
                    uint64_t next = job_seq.load(std::memory_order_acquire);
                    if (next == seen) {
                        for (int spin = 0; spin < 4000 && next == seen && !stop.load(std::memory_order_relaxed); ++spin) {
#if defined(__x86_64__) || defined(_M_X64)
                            __builtin_ia32_pause();
#endif
                            next = job_seq.load(std::memory_order_acquire);
                        }
                    }
                    if (next == seen) {
                        if (stop.load(std::memory_order_acquire)) {
                            break;
                        }
                        std::unique_lock<std::mutex> lk(mtx);
                        sleeping.store(true, std::memory_order_seq_cst);
                        cv.wait(lk, [&]() {
                            return job_seq.load(std::memory_order_seq_cst) != seen ||
                                   stop.load(std::memory_order_seq_cst);
                        });
                        sleeping.store(false, std::memory_order_release);
                        next = job_seq.load(std::memory_order_acquire);
                        if (next == seen && stop.load(std::memory_order_acquire)) {
                            break;
                        }
                    }
                    status = ggml_backend_graph_compute_async(backend, pending_graph);
                    seen = next;
                    done_seq.store(seen, std::memory_order_release);
                }
            });
        }

        void dispatch(ggml_cgraph * g) {
            pending_graph = g;
            const uint64_t next = job_seq.load(std::memory_order_relaxed) + 1;
            job_seq.store(next, std::memory_order_seq_cst);
            if (sleeping.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(mtx);
                cv.notify_one();
            }
        }

        ggml_status wait() {
            const uint64_t target = job_seq.load(std::memory_order_relaxed);
            while (done_seq.load(std::memory_order_acquire) != target) {
#if defined(__x86_64__) || defined(_M_X64)
                __builtin_ia32_pause();
#endif
            }
            return status;
        }

        void shutdown() {
            if (!thr.joinable()) {
                return;
            }
            {
                std::lock_guard<std::mutex> lk(mtx);
                stop.store(true, std::memory_order_release);
                cv.notify_one();
            }
            thr.join();
        }
    };
    std::vector<std::unique_ptr<submit_worker>> submit_workers;
    bool parallel_submit = false;
    uint64_t backend_id = 0;

    ggml_backend_meta_context(ggml_backend_dev_t meta_dev, const char * params) {
        backend_id = ggml_backend_meta_register_id();
        const size_t n_devs = ggml_backend_meta_dev_n_devs(meta_dev);
        n_reduce_steps = std::ceil(std::log2(n_devs));
        name = "Meta(";
        std::vector<ggml_backend_t> simple_backends;
        backend_configs.reserve(n_devs);
        simple_backends.reserve(n_devs);
        for (size_t i = 0; i < n_devs; i++) {
            ggml_backend_dev_t simple_dev = ggml_backend_meta_dev_simple_dev(meta_dev, i);
            if (i > 0) {
                name += ",";
            }
            name += ggml_backend_dev_name(simple_dev);
            simple_backends.push_back(ggml_backend_dev_init(simple_dev, params));
            backend_configs.emplace_back(simple_backends.back(), n_reduce_steps);
        }
        name += ")";

        if (n_devs > 1) {
            ggml_backend_comm_init_t comm_init = (ggml_backend_comm_init_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_init");
            if (comm_init != nullptr) {
                comm_ctx = comm_init(simple_backends.data(), simple_backends.size());
            }
        }
        if (comm_ctx != nullptr) {
            comm_allreduce = (ggml_backend_comm_allreduce_tensor_t)
                ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(
                    ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_allreduce_tensor");
            GGML_ASSERT(comm_allreduce != nullptr);
            comm_allreduce_fused = (ggml_backend_comm_allreduce_fused_t)
                ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(
                    ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_allreduce_fused");
        }

        const char * mpc_env = getenv("GGML_META_PLAN_CACHE");
        plan_cache_max = mpc_env ? atoi(mpc_env) : 64;
        const char * par_env = getenv("GGML_META_PARALLEL_SUBMIT");
        parallel_submit = (n_devs > 1) && (par_env == nullptr || atoi(par_env) != 0);
        if (parallel_submit) {
            submit_workers.reserve(n_devs - 1);
            for (size_t i = 1; i < n_devs; i++) {
                auto w = std::make_unique<submit_worker>();
                w->start(backend_configs[i].backend);
                submit_workers.push_back(std::move(w));
            }
        }
    }

    ~ggml_backend_meta_context() {
        ggml_backend_meta_unregister_uid(uid);
        for (auto & p : plan_cache) {
            if (p) ggml_backend_meta_unregister_uid(p->uid);
        }
        plan_cache.clear();
        ggml_backend_meta_unregister_id(backend_id);
        for (auto & w : submit_workers) {
            w->shutdown();
        }
        submit_workers.clear();
        if (comm_ctx != nullptr) {
            ggml_backend_comm_free_t comm_free = (ggml_backend_comm_free_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_configs[0].backend)), "ggml_backend_comm_free");
            GGML_ASSERT(comm_free != nullptr);
            comm_free(comm_ctx);
        }
        for (auto & bc : backend_configs) {
            ggml_backend_free(bc.backend);
        }
    }
};

static const char * ggml_backend_meta_get_name(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) backend->context;
    return backend_ctx->name.c_str();
}

static void ggml_backend_meta_free(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;
    delete backend_ctx;
    delete backend;
}

static void ggml_backend_meta_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(ggml_is_contiguous(tensor));

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(split_state.n_segments == 1);
    GGML_ASSERT(split_state.nr[0]      == 1);

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_backends; j++){
                ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                ggml_backend_tensor_set_2d_async(simple_backend, simple_tensor, (const char *) data + offset_j, offset, chunk_size_j,
                    i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_backends; j++) {
                ggml_backend_tensor_set_async(
                    ggml_backend_meta_simple_backend(backend, j), ggml_backend_meta_buffer_simple_tensor(tensor, j), data, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_backends; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_backend_tensor_set_async(
                        ggml_backend_meta_simple_backend(backend, j), ggml_backend_meta_buffer_simple_tensor(tensor, j), data, offset, size);
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {

    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(ggml_is_contiguous(tensor));

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(split_state.n_segments == 1);
    GGML_ASSERT(split_state.nr[0]      == 1);

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_backends; j++){
                ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                ggml_backend_tensor_get_2d_async(simple_backend, simple_tensor, (char *) data + offset_j, offset, chunk_size_j,
                    i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            // TODO other simple backend may be better
            ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, 0);
            const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, 0);
            ggml_backend_tensor_get_async(simple_backend, simple_tensor, data, offset, size);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_backends; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_get_async(simple_backend, simple_tensor, data, offset, size);
                    break;
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static bool ggml_backend_meta_cpy_tensor_async(
        ggml_backend_t backend_src, ggml_backend_t backend_dst,
        const ggml_tensor * src, ggml_tensor * dst) {
    if (!ggml_backend_is_meta(backend_dst) || ggml_backend_is_meta(backend_src)) {
        return false;
    }
    if (src == nullptr || dst == nullptr || src->view_src != nullptr || dst->view_src != nullptr) {
        return false;
    }
    if (dst->buffer == nullptr || !ggml_backend_buffer_is_meta(dst->buffer)) {
        return false;
    }
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(dst, /*assume_sync =*/ false);
    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        return false;
    }
    if (split_state.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED && split_state.axis != GGML_BACKEND_SPLIT_AXIS_NONE) {
        return false;
    }

    const size_t n_backends = ggml_backend_meta_n_backends(backend_dst);
    const size_t src_bytes  = ggml_nbytes(src);
    for (size_t j = 0; j < n_backends; j++) {
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_NONE && split_state.ne[j] == 0) {
            continue;
        }
        ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend_dst, j);
        ggml_tensor *  simple_dst     = ggml_backend_meta_buffer_simple_tensor(dst, j);
        if (simple_backend == nullptr || simple_backend->iface.cpy_tensor_async == nullptr ||
            simple_dst == nullptr || !ggml_is_contiguous(simple_dst) || ggml_nbytes(simple_dst) != src_bytes) {
            return false;
        }
    }

    // Copy cross-device children first while queues are already synchronized, then same-device children async.
    for (int pass = 0; pass < 2; pass++) {
        for (size_t j = 0; j < n_backends; j++) {
            if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_NONE && split_state.ne[j] == 0) {
                continue;
            }
            ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend_dst, j);
            const bool same_dev = (simple_backend->device == backend_src->device);
            if ((pass == 0 && same_dev) || (pass == 1 && !same_dev)) {
                continue;
            }
            ggml_tensor * simple_dst = ggml_backend_meta_buffer_simple_tensor(dst, j);
            if (!simple_backend->iface.cpy_tensor_async(backend_src, simple_backend, src, simple_dst)) {
                return false;
            }
        }
    }
    return true;
}

static void ggml_backend_meta_synchronize(ggml_backend_t backend) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    for (size_t i = 0; i < n_backends; i++) {
        ggml_backend_synchronize(ggml_backend_meta_simple_backend(backend, i));
    }
    auto * backend_ctx = (ggml_backend_meta_context *) backend->context;
    if (!backend_ctx->topk_cache.empty()) {
        backend_ctx->topk_cache.clear();
    }
    if (!backend_ctx->select_idx_bufs.empty()) {
        backend_ctx->select_idx_bufs.clear();
    }
    if (!backend_ctx->select_fb_bufs.empty()) {
        backend_ctx->select_fb_bufs.clear();
    }
}

void ggml_backend_meta_plan_evict(ggml_backend_t backend, uint64_t uid) {
    if (!backend || !ggml_backend_is_meta(backend)) {
        return;
    }
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;
    if (uid == 0) {
        ggml_backend_meta_unregister_uid(backend_ctx->uid);
        backend_ctx->uid = 0;
        for (auto & p : backend_ctx->plan_cache) {
            if (p) {
                ggml_backend_meta_unregister_uid(p->uid);
            }
        }
        backend_ctx->plan_cache.clear();
        return;
    }
    if (backend_ctx->uid == uid) {
        ggml_backend_meta_unregister_uid(uid);
        backend_ctx->uid = 0;
    }
    for (size_t pi = 0; pi < backend_ctx->plan_cache.size(); ) {
        if (backend_ctx->plan_cache[pi] && backend_ctx->plan_cache[pi]->uid == uid) {
            ggml_backend_meta_unregister_uid(uid);
            backend_ctx->plan_cache.erase(backend_ctx->plan_cache.begin() + pi);
        } else {
            ++pi;
        }
    }
}

static enum ggml_status ggml_backend_meta_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(cgraph->grads == nullptr);
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;

    // Check multi-shape plan cache before rebuilding subgraphs
    if (cgraph->uid != 0 && cgraph->uid != backend_ctx->uid && backend_ctx->plan_cache_max > 0) {
        bool hit = false;
        for (size_t pi = 0; pi < backend_ctx->plan_cache.size(); ++pi) {
            if (backend_ctx->plan_cache[pi]->uid == cgraph->uid) {
                auto found = std::move(backend_ctx->plan_cache[pi]);
                backend_ctx->plan_cache.erase(backend_ctx->plan_cache.begin() + pi);
                const bool had_active = backend_ctx->uid != 0;
                backend_ctx->swap_active_with_plan(*found);
                if (had_active) {
                    backend_ctx->plan_cache.push_back(std::move(found));
                }
                hit = true;
                break;
            }
        }
        if (!hit && backend_ctx->uid != 0) {
            std::unique_ptr<ggml_backend_meta_context::meta_graph_plan> slot;
            if ((int) backend_ctx->plan_cache.size() >= backend_ctx->plan_cache_max) {
                slot = std::move(backend_ctx->plan_cache.front());
                backend_ctx->plan_cache.erase(backend_ctx->plan_cache.begin());
                ggml_backend_meta_unregister_uid(slot->uid);
                slot->uid = 0;
            } else {
                slot = std::make_unique<ggml_backend_meta_context::meta_graph_plan>();
            }
            backend_ctx->swap_active_with_plan(*slot);
            backend_ctx->plan_cache.push_back(std::move(slot));
        }
    }

    // If the previous cgraph had a defined UID it can be used to skip rebuilding the subgraphs per simple backend.
    const bool needs_rebuild = (cgraph->uid == 0) || (cgraph->uid != backend_ctx->uid);

    if (cgraph->n_nodes > backend_ctx->max_nnodes) {
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            bcj.nodes.resize(cgraph->n_nodes);
            bcj.cgraphs.resize(cgraph->n_nodes);
        }
        backend_ctx->max_nnodes = cgraph->n_nodes;
        assert(needs_rebuild);
    }

    if (needs_rebuild) {
        std::vector<ggml_backend_buffer_t> used_buffers;
        used_buffers.reserve(8);
        auto add_used_buf = [&](ggml_backend_buffer_t b) {
            if (!ggml_backend_buffer_is_meta(b)) {
                return;
            }
            for (ggml_backend_buffer_t existing : used_buffers) {
                if (existing == b) {
                    return;
                }
            }
            used_buffers.push_back(b);
        };
        for (int i = 0; i < cgraph->n_leafs; i++) {
            add_used_buf(cgraph->leafs[i]->buffer);
        }
        for (int i = 0; i < cgraph->n_nodes; i++) {
            const ggml_tensor * node = cgraph->nodes[i];
            add_used_buf(node->buffer);
            // The sources also need to be considered: the scheduler can allocate views of them that are not nodes of this graph,
            //     e.g. the alloc_dep nodes for the weights, which would otherwise never be freed.
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                const ggml_tensor * src = node->src[j];
                if (src != nullptr) {
                    add_used_buf(src->buffer);
                }
            }
        }
        for (ggml_backend_buffer_t buf : used_buffers) {
            ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buf->context;
            const size_t cur_idx = (size_t) buf_ctx->stc_compute_index;
            if (!buf_ctx->stc_compute_dirty) {
                if (cgraph->uid != 0 && cur_idx < buf_ctx->stc_compute.size() &&
                        buf_ctx->stc_compute[cur_idx].owner_backend_id == backend_ctx->backend_id) {
                    auto & uids = buf_ctx->stc_compute[cur_idx].owner_uids;
                    if (std::find(uids.begin(), uids.end(), cgraph->uid) == uids.end()) {
                        uids.push_back(cgraph->uid);
                    }
                }
                continue;
            }
            for (size_t s = 0; s < buf_ctx->stc_compute.size(); ++s) {
                if (s != cur_idx && buf_ctx->stc_compute[s].owner_backend_id == backend_ctx->backend_id) {
                    if (buf_ctx->stc_compute[s].owner_uids.empty() || !buf_ctx->stc_compute[s].has_live_owner_uid()) {
                        buf_ctx->stc_compute[s].owner_backend_id = 0;
                        buf_ctx->stc_compute[s].owner_uids.clear();
                        for (const auto & kv : buf_ctx->stc_compute[s].simple_tensors) {
                            buf_ctx->split_state_cache.erase(kv.first);
                        }
                        for (ggml_context_ptr & ctx : buf_ctx->stc_compute[s].ctxs) {
                            ggml_reset(ctx.get());
                        }
                        buf_ctx->stc_compute[s].simple_tensors.clear();
                    }
                }
            }
            buf_ctx->stc_compute[cur_idx].owner_backend_id = backend_ctx->backend_id;
            buf_ctx->stc_compute[cur_idx].owner_uids.clear();
            if (cgraph->uid != 0) {
                buf_ctx->stc_compute[cur_idx].owner_uids.push_back(cgraph->uid);
            }
            buf_ctx->stc_compute_dirty = false;

            int next_idx = -1;
            for (size_t s = 0; s < buf_ctx->stc_compute.size(); ++s) {
                if (s == cur_idx) {
                    continue;
                }
                if (!buf_ctx->stc_compute[s].is_live_slot()) {
                    buf_ctx->stc_compute[s].owner_backend_id = 0;
                    buf_ctx->stc_compute[s].owner_uids.clear();
                    next_idx = (int) s;
                    break;
                }
            }
            if (next_idx < 0) {
                next_idx = (int) buf_ctx->stc_compute.size();
                buf_ctx->stc_compute.emplace_back(buf_ctx->stc_compute_params, (int) buf_ctx->bufs.size());
            }
            buf_ctx->stc_compute_index_next = next_idx;
            ggml_backend_meta_simple_tensor_container & stc = buf_ctx->stc_compute[next_idx];
            for (const auto & kv : stc.simple_tensors) {
                buf_ctx->split_state_cache.erase(kv.first);
            }
            for (ggml_context_ptr & ctx : stc.ctxs) {
                ggml_reset(ctx.get());
            }
            stc.simple_tensors.clear();
        }
        size_t n_subgraphs  = 0;
        size_t max_tmp_size = 0;

        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (!ggml_backend_buffer_is_meta(node->buffer)) {
                    // [TAG_META_HOST_VIEWS]
                    GGML_ASSERT(ggml_backend_meta_is_host_view(node));

                    // keep the node as is, mapping it to a simple tensor is not possible
                    bcj.nodes[i] = node;
                    continue;
                }
                bcj.nodes[i] = ggml_backend_meta_buffer_simple_tensor(node, j);
                GGML_ASSERT(bcj.nodes[i]);
            }
        }

        {
            // For MoE models it may make sense to delay the AllReduce in order to reduce I/O:
            auto get_i_delayed_branch = [&](const int i) -> int {
                int id = i; // i_delayed
                int idr = i; // i_delayed return, last safe return value

                ggml_tensor * node = cgraph->nodes[id];
                int32_t n_used = ggml_node_get_use_count(cgraph, id);

                // Skip MIRRORED nodes that don't consume node
                auto skip_unrelated = [&]() {
                    while (id + 1 < cgraph->n_nodes) {
                        ggml_tensor * next = cgraph->nodes[id+1];
                        if (ggml_backend_meta_get_split_state(next, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                            break;
                        }
                        bool safe = true;
                        for (int s = 0; s < GGML_MAX_SRC; s++) {
                            if (next->src[s] == nullptr) {
                                continue;
                            }
                            if (next->src[s] == node) {
                                safe = false;
                                break;
                            }
                            if (ggml_backend_meta_get_split_state(next->src[s], false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                                safe = false;
                                break;
                            }
                        }
                        if (!safe) {
                            break;
                        }
                        id++;
                    }
                };

                // Chain of MULs with MIRRORED src[1], returns false at the end of the graph
                auto absorb_muls = [&]() -> bool {
                    while (true) {
                        skip_unrelated();
                        if (id + 1 >= cgraph->n_nodes) {
                            return false;
                        }
                        ggml_tensor * next = cgraph->nodes[id+1];
                        if (next->op == GGML_OP_MUL && next->src[0] == node &&
                                ggml_backend_meta_get_split_state(next->src[1], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                            node = next;
                            id++;
                            idr = id;
                            n_used = ggml_node_get_use_count(cgraph, id);
                        } else {
                            return true;
                        }
                    }
                };

                // MULs before the PARTIAL bias (e.g. a per-expert weight scale): sum_j(s*p_j + b/n) == s*sum_j(p_j) + b
                if (!absorb_muls()) {
                    return idr;
                }
                {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op == GGML_OP_ADD_ID && next->src[0] == node &&
                            ggml_backend_meta_get_split_state(next->src[1], false).axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL &&
                            ggml_backend_meta_get_split_state(next->src[2], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        node = next;
                        id++;
                        idr = id;
                        n_used = ggml_node_get_use_count(cgraph, id);
                    }
                }
                if (!absorb_muls()) {
                    return idr;
                }

                if (n_used != node->ne[1] || id + 2*n_used-1 >= cgraph->n_nodes) {
                    return idr;
                }
                for (int32_t k = 0; k < n_used; k++) {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_VIEW || next->view_src != node || next->view_offs != k*node->nb[1] ||
                            next->ne[0] != node->ne[0] || next->ne[1] != node->ne[2] || next->nb[1] != node->nb[2] ||
                            ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id - (n_used-1)] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] ||
                            (n_used > 2 && ggml_node_get_use_count(cgraph, id+1) != 1)) {
                        return idr;
                    }
                    id++;
                }
                for (int32_t k = 0; k < n_used - 2; k++) {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] ||
                            (k + 1 < n_used - 2 && ggml_node_get_use_count(cgraph, id+1) != 1)) {
                        return idr;
                    }
                    id++;
                }
                idr = id;
                return idr;
            };

            // AllReduce(a) + AllReduce(b) == AllReduce(a + b) for independent partial branches.
            auto get_i_delayed = [&](const int i) -> int {
                const int i_delayed = get_i_delayed_branch(i);
                ggml_tensor * node = cgraph->nodes[i_delayed];

                if (ggml_node_get_use_count(cgraph, i_delayed) != 1) {
                    return i_delayed;
                }

                for (int id = i_delayed + 1; id < cgraph->n_nodes; id++) {
                    ggml_tensor * next = cgraph->nodes[id];
                    if (next->view_src == node) {
                        return i_delayed;
                    }
                    for (int s = 0; s < GGML_MAX_SRC; s++) {
                        if (next->src[s] == node) {
                            return i_delayed;
                        }
                    }

                    if (next->view_src != nullptr && next->view_src->op == GGML_OP_NONE && ggml_backend_buffer_is_host(next->view_src->buffer)) {
                        continue;
                    }
                    if (ggml_backend_meta_get_split_state(next, false).axis != GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                        continue;
                    }

                    const int i_other = id;
                    const int i_other_delayed = get_i_delayed_branch(i_other);
                    ggml_tensor * other = cgraph->nodes[i_other_delayed];
                    if (ggml_node_get_use_count(cgraph, i_other_delayed) != 1 || i_other_delayed + 1 >= cgraph->n_nodes) {
                        return i_delayed;
                    }

                    ggml_tensor * sum = cgraph->nodes[i_other_delayed + 1];
                    if (sum->op != GGML_OP_ADD ||
                            !ggml_are_same_shape(node, other) || node->type != other->type || sum->type != node->type ||
                            !((sum->src[0] == node && sum->src[1] == other) ||
                              (sum->src[0] == other && sum->src[1] == node)) ||
                            ggml_backend_meta_get_split_state(sum, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        return i_delayed;
                    }

                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        const bool compute       = bcj.nodes[i]->flags       & GGML_TENSOR_FLAG_COMPUTE;
                        const bool compute_other = bcj.nodes[i_other]->flags & GGML_TENSOR_FLAG_COMPUTE;
                        if (compute != compute_other) {
                            return i_delayed;
                        }
                    }
                    return i_other_delayed + 1;
                }
                return i_delayed;
            };

            auto get_node_sync_kind = [&](ggml_tensor * node, const ggml_backend_meta_split_state & ss) -> ggml_backend_meta_context::meta_sync_kind {
                if (ss.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                    return ggml_backend_meta_context::META_SYNC_ALLREDUCE;
                }
                if (n_backends > 1 && (node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                        (node->op == GGML_OP_ARGMAX || node->op == GGML_OP_TOP_K) &&
                        node->src[0] != nullptr && ggml_backend_buffer_is_meta(node->src[0]->buffer)) {
                    const auto s0 = ggml_backend_meta_get_split_state(node->src[0], /*assume_sync =*/ true);
                    if (s0.axis == GGML_BACKEND_SPLIT_AXIS_0 && s0.n_segments == 1 && s0.nr[0] == 1) {
                        return ggml_backend_meta_context::META_SYNC_SELECT_AXIS0;
                    }
                }
                if (n_backends > 1 && (node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                        node->op == GGML_OP_GET_ROWS &&
                        node->src[0] != nullptr && node->src[1] != nullptr &&
                        ggml_backend_buffer_is_meta(node->src[0]->buffer) &&
                        ggml_backend_buffer_is_meta(node->src[1]->buffer)) {
                    const auto s0 = ggml_backend_meta_get_split_state(node->src[0], /*assume_sync =*/ true);
                    const auto s1 = ggml_backend_meta_get_split_state(node->src[1], /*assume_sync =*/ true);
                    if (s0.axis == GGML_BACKEND_SPLIT_AXIS_1 && s0.n_segments == 1 && s0.nr[0] == 1 &&
                            s1.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        return ggml_backend_meta_context::META_SYNC_GET_ROWS_AXIS1;
                    }
                }
                return ggml_backend_meta_context::META_SYNC_NONE;
            };

            backend_ctx->subgraph_syncs.clear();
            int i_start = 0;
            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (node->view_src != nullptr && node->view_src->op == GGML_OP_NONE && ggml_backend_buffer_is_host(node->view_src->buffer)) {
                    if (i + 1 == cgraph->n_nodes) {
                        for (size_t j = 0; j < n_backends; j++) {
                            backend_ctx->backend_configs[j].cgraphs[n_subgraphs].offset = i_start;
                        }
                        backend_ctx->subgraph_syncs.push_back({});
                        n_subgraphs++;
                        i_start = i + 1;
                    }
                    continue;
                }
                const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(node, /*assume_sync =*/ false);
                const auto skind = get_node_sync_kind(node, split_state);
                if (skind == ggml_backend_meta_context::META_SYNC_ALLREDUCE) {
                    max_tmp_size = std::max(max_tmp_size, ggml_nbytes(node));
                }
                const bool new_subgraph = i + 1 == cgraph->n_nodes || skind != ggml_backend_meta_context::META_SYNC_NONE;
                if (!new_subgraph) {
                    continue;
                }

                ggml_backend_meta_context::subgraph_sync sync_info;
                sync_info.kind = skind;

                if (skind == ggml_backend_meta_context::META_SYNC_ALLREDUCE) {
                    const int i_delayed = get_i_delayed(i);
                    if (i_delayed > i) {
                        for (size_t j = 0; j < n_backends; j++) {
                            auto & bcj = backend_ctx->backend_configs[j];
                            if ((bcj.nodes[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                                for (int ii = i + 1; ii <= i_delayed; ii++) {
                                    bcj.nodes[ii]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                                }
                            }
                        }
                    }
                    i = i_delayed;
                } else if (skind == ggml_backend_meta_context::META_SYNC_SELECT_AXIS0) {
                    // Batch consecutive independent ARGMAX/TOP_K nodes on AXIS_0 into one sync.
                    sync_info.node_idxs.push_back(i);
                    size_t batch_tmp_bytes = ((size_t) ggml_nelements(node) * sizeof(float) + 255u) & ~size_t(255u);
                    while (i + 1 < cgraph->n_nodes) {
                        ggml_tensor * nxt = cgraph->nodes[i + 1];
                        if (nxt->view_src != nullptr && nxt->view_src->op == GGML_OP_NONE && ggml_backend_buffer_is_host(nxt->view_src->buffer)) {
                            break;
                        }
                        bool depends_on_pending = false;
                        for (int s_idx = 0; s_idx < GGML_MAX_SRC; ++s_idx) {
                            if (nxt->src[s_idx] == nullptr) {
                                continue;
                            }
                            for (int pidx : sync_info.node_idxs) {
                                if (nxt->src[s_idx] == cgraph->nodes[pidx]) {
                                    depends_on_pending = true;
                                    break;
                                }
                            }
                            if (depends_on_pending) {
                                break;
                            }
                        }
                        if (depends_on_pending) {
                            break;
                        }
                        const auto nxt_ss = ggml_backend_meta_get_split_state(nxt, /*assume_sync =*/ false);
                        const auto nxt_sk = get_node_sync_kind(nxt, nxt_ss);
                        if (nxt_sk == ggml_backend_meta_context::META_SYNC_SELECT_AXIS0) {
                            i++;
                            sync_info.node_idxs.push_back(i);
                            batch_tmp_bytes += ((size_t) ggml_nelements(nxt) * sizeof(float) + 255u) & ~size_t(255u);
                        } else if (nxt_sk == ggml_backend_meta_context::META_SYNC_NONE &&
                                   (nxt->op == GGML_OP_VIEW || nxt->op == GGML_OP_RESHAPE || nxt->op == GGML_OP_NONE)) {
                            i++;
                        } else {
                            break;
                        }
                    }
                    max_tmp_size = std::max(max_tmp_size, batch_tmp_bytes);
                } else if (skind == ggml_backend_meta_context::META_SYNC_GET_ROWS_AXIS1) {
                    sync_info.exclude_last = true;
                    sync_info.node_idxs.push_back(i);
                }

                for (size_t j = 0; j < n_backends; j++) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    bcj.cgraphs[n_subgraphs].offset = i_start;
                }
                backend_ctx->subgraph_syncs.push_back(std::move(sync_info));
                n_subgraphs++;
                i_start = i + 1;
            }
            if (i_start < cgraph->n_nodes) {
                for (size_t j = 0; j < n_backends; j++) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    bcj.cgraphs[n_subgraphs].offset = i_start;
                }
                n_subgraphs++;
                i_start = cgraph->n_nodes;
            }
            GGML_ASSERT(i_start == cgraph->n_nodes);
        }

        if (backend_ctx->uid != 0 && backend_ctx->uid != cgraph->uid) {
            ggml_backend_meta_unregister_uid(backend_ctx->uid);
        }
        backend_ctx->uid         = cgraph->uid;
        ggml_backend_meta_register_uid(cgraph->uid);
        backend_ctx->n_subgraphs = n_subgraphs;

        if (max_tmp_size > backend_ctx->max_tmp_size) {
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                for (size_t i = 0; i < backend_ctx->n_reduce_steps; i++) {
                    bcj.bufs[i].reset(ggml_backend_alloc_buffer(bcj.backend, max_tmp_size));
                }
            }
            backend_ctx->max_tmp_size = max_tmp_size;
        }

        size_t cur_max_sub_nnodes = 1;
        for (size_t i_graph = 0; i_graph < n_subgraphs; i_graph++) {
            const size_t i_node_start = backend_ctx->backend_configs[0].cgraphs[i_graph].offset;
            const size_t i_node_stop  = i_graph + 1 < n_subgraphs ? backend_ctx->backend_configs[0].cgraphs[i_graph + 1].offset : (size_t) cgraph->n_nodes;
            cur_max_sub_nnodes = std::max(cur_max_sub_nnodes, i_node_stop - i_node_start);
        }

        if (cur_max_sub_nnodes > backend_ctx->max_sub_nnodes || n_subgraphs > backend_ctx->max_subgraphs) {
            backend_ctx->max_subgraphs  = std::max(backend_ctx->max_subgraphs, n_subgraphs);
            const size_t padded_sub     = std::min<size_t>((size_t) backend_ctx->max_nnodes,
                                                           std::max<size_t>(256, cur_max_sub_nnodes + cur_max_sub_nnodes / 4));
            backend_ctx->max_sub_nnodes = std::max(backend_ctx->max_sub_nnodes, padded_sub);
            const size_t n_nodes_per_device = 3 * backend_ctx->n_reduce_steps; // tmp + ADD (+zeroing) graph per step and device
            const size_t n_cgraphs_per_device = 2 * backend_ctx->n_reduce_steps; // ADD ( + zeroing) graph per step and device
            const size_t mem_per_device_graphs_main = backend_ctx->max_subgraphs*ggml_graph_overhead_custom(backend_ctx->max_sub_nnodes, cgraph->grads);
            const size_t mem_per_device_graphs_aux = n_cgraphs_per_device*backend_ctx->max_subgraphs*ggml_graph_overhead_custom(1, cgraph->grads);
            const size_t mem_per_device_nodes_aux = n_nodes_per_device*backend_ctx->max_subgraphs*ggml_tensor_overhead();
            const ggml_init_params params = {
                /*.mem_size   =*/ n_backends * (mem_per_device_graphs_main + mem_per_device_graphs_aux + mem_per_device_nodes_aux),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            backend_ctx->ctx.reset(ggml_init(params));
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                for (size_t i = 0; i < backend_ctx->max_subgraphs; i++) {
                    bcj.cgraphs[i].cgraph_main = ggml_new_graph_custom(backend_ctx->ctx.get(), backend_ctx->max_sub_nnodes, /*grads =*/ false);
                }
            }
            backend_ctx->cgraphs_aux.resize(n_backends*n_cgraphs_per_device*backend_ctx->max_subgraphs);
            for (size_t k = 0; k < backend_ctx->cgraphs_aux.size(); k++) {
                backend_ctx->cgraphs_aux[k] = ggml_new_graph_custom(backend_ctx->ctx.get(), 1, cgraph->grads);
            }
            backend_ctx->nodes_aux.resize(n_backends*n_nodes_per_device*backend_ctx->max_subgraphs);
            for (size_t k = 0; k < backend_ctx->nodes_aux.size(); k++) {
                backend_ctx->nodes_aux[k] = ggml_new_tensor_1d(backend_ctx->ctx.get(), GGML_TYPE_F32, 1);
            }
        }

        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            for (size_t i_graph = 0; i_graph < n_subgraphs; i_graph++) {
                ggml_cgraph * cgraph_ij = bcj.cgraphs[i_graph].cgraph_main;
                const size_t i_node_start = bcj.cgraphs[i_graph].offset;
                size_t i_node_stop = i_graph + 1 < n_subgraphs ? bcj.cgraphs[i_graph + 1].offset : cgraph->n_nodes;
                if (backend_ctx->subgraph_syncs[i_graph].exclude_last) {
                    GGML_ASSERT(i_node_stop > i_node_start);
                    i_node_stop -= 1;
                }
                cgraph_ij->n_nodes = i_node_stop - i_node_start;
                ggml_hash_set_reset(&cgraph_ij->visited_hash_set);
                for (size_t i_node = i_node_start; i_node < i_node_stop; i_node++) {
                    ggml_tensor * node_ij = bcj.nodes[i_node];
                    cgraph_ij->nodes[i_node - i_node_start] = node_ij;
                    const size_t hash_pos_orig = ggml_hash_find(&cgraph->visited_hash_set, cgraph->nodes[i_node]);
                    const size_t hash_pos_ij = ggml_hash_insert(&cgraph_ij->visited_hash_set, node_ij);
                    cgraph_ij->use_counts[hash_pos_ij] = cgraph->use_counts[hash_pos_orig];
                }
                cgraph_ij->uid = ggml_graph_next_uid();
            }
        }

        // Precompute fused P2P AllReduce + Post-Norm [+ Res + Pre-Norm] plans for N=2 subgraphs.
        if (n_backends == 2 && backend_ctx->comm_allreduce_fused != nullptr) {
            auto rng_overlap = [](const ggml_tensor * a, const ggml_tensor * b) -> bool {
                if (!a || !b || !a->data || !b->data) return false;
                const char * ab = (const char *) a->data;
                const char * bb = (const char *) b->data;
                return ab < bb + ggml_nbytes(b) && bb < ab + ggml_nbytes(a);
            };
            auto is_f32_contig = [](const ggml_tensor * t) -> bool {
                return t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->data != nullptr;
            };
            auto node_uc = [](const ggml_cgraph * cg, int idx) -> int {
                const size_t hp = ggml_hash_find(&cg->visited_hash_set, cg->nodes[idx]);
                return hp != GGML_HASHSET_FULL ? cg->use_counts[hp] : 999;
            };

            auto & bc0 = backend_ctx->backend_configs[0];
            auto & bc1 = backend_ctx->backend_configs[1];
            int _far_m1 = 0, _far_m2 = 0, _far_tot = 0;
            for (size_t i_g = 0; i_g + 1 < n_subgraphs; ++i_g) {
                auto & si = backend_ctx->subgraph_syncs[i_g];
                si.fused_ar = {};
                if (si.kind != ggml_backend_meta_context::META_SYNC_ALLREDUCE) {
                    continue;
                }
                _far_tot++;
                ggml_cgraph * cg0 = bc0.cgraphs[i_g].cgraph_main;
                ggml_cgraph * cg1 = bc1.cgraphs[i_g].cgraph_main;
                ggml_cgraph * nx0 = bc0.cgraphs[i_g + 1].cgraph_main;
                ggml_cgraph * nx1 = bc1.cgraphs[i_g + 1].cgraph_main;
                if (cg0->n_nodes < 1 || cg1->n_nodes < 1 || nx0->n_nodes < 2 || nx0->n_nodes != nx1->n_nodes) {
                    continue;
                }
                ggml_tensor * ar0 = cg0->nodes[cg0->n_nodes - 1];
                ggml_tensor * ar1 = cg1->nodes[cg1->n_nodes - 1];
                if (!is_f32_contig(ar0) || !is_f32_contig(ar1)) {
                    continue;
                }
                const int64_t ncols = ar0->ne[0];
                const int64_t nelem = ggml_nelements(ar0);
                if (ncols <= 0 || (ncols % 128) != 0 || ncols > 8192 || nelem <= 0 ||
                    ar1->ne[0] != ncols || ggml_nelements(ar1) != nelem) {
                    continue;
                }
                if ((ar0->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (ar1->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                    (ar0->flags & GGML_TENSOR_FLAG_OUTPUT) != 0  || (ar1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                    node_uc(cg0, cg0->n_nodes - 1) != 1 || node_uc(cg1, cg1->n_nodes - 1) != 1) {
                    continue;
                }

                int k0 = 0;
                ggml_tensor * ref0 = ar0;
                ggml_tensor * ref1 = ar1;
                if (nx0->nodes[0]->op == GGML_OP_RESHAPE && nx1->nodes[0]->op == GGML_OP_RESHAPE &&
                    nx0->nodes[0]->src[0] == ar0 && nx1->nodes[0]->src[0] == ar1 &&
                    nx0->nodes[0]->ne[0] == ncols && nx1->nodes[0]->ne[0] == ncols &&
                    (nx0->nodes[0]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    (nx1->nodes[0]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    node_uc(nx0, 0) == 1 && node_uc(nx1, 0) == 1) {
                    ref0 = nx0->nodes[0];
                    ref1 = nx1->nodes[0];
                    k0   = 1;
                }
                if (k0 + 2 > nx0->n_nodes) {
                    continue;
                }

                ggml_tensor * r0 = nx0->nodes[k0];
                ggml_tensor * r1 = nx1->nodes[k0];
                if (r0->op != GGML_OP_RMS_NORM || r1->op != GGML_OP_RMS_NORM ||
                    r0->src[0] != ref0 || r1->src[0] != ref1 ||
                    !is_f32_contig(r0) || !is_f32_contig(r1) ||
                    r0->ne[0] != ncols || r1->ne[0] != ncols ||
                    ggml_nelements(r0) != nelem || ggml_nelements(r1) != nelem ||
                    (r0->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (r1->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                    (r0->flags & GGML_TENSOR_FLAG_OUTPUT) != 0  || (r1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                    node_uc(nx0, k0) != 1 || node_uc(nx1, k0) != 1) {
                    continue;
                }
                float post_eps0 = 0.0f, post_eps1 = 0.0f;
                memcpy(&post_eps0, r0->op_params, sizeof(float));
                memcpy(&post_eps1, r1->op_params, sizeof(float));
                if (post_eps0 != post_eps1) {
                    continue;
                }

                ggml_tensor * m0 = nx0->nodes[k0 + 1];
                ggml_tensor * m1 = nx1->nodes[k0 + 1];
                if (m0->op != GGML_OP_MUL || m1->op != GGML_OP_MUL ||
                    !is_f32_contig(m0) || !is_f32_contig(m1) ||
                    m0->ne[0] != ncols || m1->ne[0] != ncols ||
                    ggml_nelements(m0) != nelem || ggml_nelements(m1) != nelem ||
                    (m0->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (m1->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }
                ggml_tensor * pw0 = (m0->src[0] == r0) ? m0->src[1] : (m0->src[1] == r0 ? m0->src[0] : nullptr);
                ggml_tensor * pw1 = (m1->src[0] == r1) ? m1->src[1] : (m1->src[1] == r1 ? m1->src[0] : nullptr);
                if (!is_f32_contig(pw0) || !is_f32_contig(pw1) ||
                    pw0->ne[0] != ncols || ggml_nelements(pw0) != ncols ||
                    pw1->ne[0] != ncols || ggml_nelements(pw1) != ncols ||
                    pw0 == ref0 || pw1 == ref1) {
                    continue;
                }

                bool matched_m1 = false;
                if (k0 + 5 <= nx0->n_nodes &&
                    (m0->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && (m1->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    node_uc(nx0, k0 + 1) == 1 && node_uc(nx1, k0 + 1) == 1) {
                    ggml_tensor * a0 = nx0->nodes[k0 + 2];
                    ggml_tensor * a1 = nx1->nodes[k0 + 2];
                    ggml_tensor * r2_0 = nx0->nodes[k0 + 3];
                    ggml_tensor * r2_1 = nx1->nodes[k0 + 3];
                    ggml_tensor * m2_0 = nx0->nodes[k0 + 4];
                    ggml_tensor * m2_1 = nx1->nodes[k0 + 4];
                    if (a0->op == GGML_OP_ADD && a1->op == GGML_OP_ADD &&
                        r2_0->op == GGML_OP_RMS_NORM && r2_1->op == GGML_OP_RMS_NORM &&
                        m2_0->op == GGML_OP_MUL && m2_1->op == GGML_OP_MUL &&
                        is_f32_contig(a0) && is_f32_contig(a1) &&
                        is_f32_contig(r2_0) && is_f32_contig(r2_1) &&
                        is_f32_contig(m2_0) && is_f32_contig(m2_1) &&
                        a0->ne[0] == ncols && ggml_nelements(a0) == nelem &&
                        a1->ne[0] == ncols && ggml_nelements(a1) == nelem &&
                        r2_0->ne[0] == ncols && ggml_nelements(r2_0) == nelem &&
                        r2_1->ne[0] == ncols && ggml_nelements(r2_1) == nelem &&
                        m2_0->ne[0] == ncols && ggml_nelements(m2_0) == nelem &&
                        m2_1->ne[0] == ncols && ggml_nelements(m2_1) == nelem &&
                        (a0->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && (a1->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                        (r2_0->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && (r2_1->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                        (m2_0->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && (m2_1->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                        (r2_0->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && (r2_1->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        node_uc(nx0, k0 + 3) == 1 && node_uc(nx1, k0 + 3) == 1 &&
                        r2_0->src[0] == a0 && r2_1->src[0] == a1) {
                        ggml_tensor * ri0 = (a0->src[0] == m0) ? a0->src[1] : (a0->src[1] == m0 ? a0->src[0] : nullptr);
                        ggml_tensor * ri1 = (a1->src[0] == m1) ? a1->src[1] : (a1->src[1] == m1 ? a1->src[0] : nullptr);
                        ggml_tensor * nw0 = (m2_0->src[0] == r2_0) ? m2_0->src[1] : (m2_0->src[1] == r2_0 ? m2_0->src[0] : nullptr);
                        ggml_tensor * nw1 = (m2_1->src[0] == r2_1) ? m2_1->src[1] : (m2_1->src[1] == r2_1 ? m2_1->src[0] : nullptr);
                        float pre_eps0 = 0.0f, pre_eps1 = 0.0f;
                        memcpy(&pre_eps0, r2_0->op_params, sizeof(float));
                        memcpy(&pre_eps1, r2_1->op_params, sizeof(float));
                        if (is_f32_contig(ri0) && is_f32_contig(ri1) &&
                            ri0->ne[0] == ncols && ggml_nelements(ri0) == nelem &&
                            ri1->ne[0] == ncols && ggml_nelements(ri1) == nelem &&
                            is_f32_contig(nw0) && is_f32_contig(nw1) &&
                            nw0->ne[0] == ncols && ggml_nelements(nw0) == ncols &&
                            nw1->ne[0] == ncols && ggml_nelements(nw1) == ncols &&
                            pre_eps0 == pre_eps1 &&
                            (a0->data == ar0->data || !rng_overlap(a0, ar0)) &&
                            (a0->data == ri0->data || !rng_overlap(a0, ri0)) &&
                            (a1->data == ar1->data || !rng_overlap(a1, ar1)) &&
                            (a1->data == ri1->data || !rng_overlap(a1, ri1)) &&
                            (m2_0->data == ar0->data || !rng_overlap(m2_0, ar0)) &&
                            (m2_0->data == ri0->data || !rng_overlap(m2_0, ri0)) &&
                            (m2_1->data == ar1->data || !rng_overlap(m2_1, ar1)) &&
                            (m2_1->data == ri1->data || !rng_overlap(m2_1, ri1)) &&
                            !rng_overlap(a0, pw0) && !rng_overlap(a0, nw0) &&
                            !rng_overlap(a1, pw1) && !rng_overlap(a1, nw1) &&
                            !rng_overlap(m2_0, a0) && !rng_overlap(m2_0, pw0) && !rng_overlap(m2_0, nw0) &&
                            !rng_overlap(m2_1, a1) && !rng_overlap(m2_1, pw1) && !rng_overlap(m2_1, nw1)) {
                            si.fused_ar.mode        = 1;
                            si.fused_ar.skip_nodes  = k0 + 5;
                            si.fused_ar.post_eps    = post_eps0;
                            si.fused_ar.pre_eps     = pre_eps0;
                            si.fused_ar.post_w[0]   = pw0;   si.fused_ar.post_w[1]   = pw1;
                            si.fused_ar.residual[0] = ri0;   si.fused_ar.residual[1] = ri1;
                            si.fused_ar.res_out[0]  = a0;    si.fused_ar.res_out[1]  = a1;
                            si.fused_ar.pre_w[0]    = nw0;   si.fused_ar.pre_w[1]    = nw1;
                            si.fused_ar.norm_out[0] = m2_0;  si.fused_ar.norm_out[1] = m2_1;
                            matched_m1 = true; _far_m1++;
                        }
                    }
                }

                if (!matched_m1 &&
                    (m0->data == ar0->data || !rng_overlap(m0, ar0)) &&
                    (m1->data == ar1->data || !rng_overlap(m1, ar1)) &&
                    !rng_overlap(m0, pw0) && !rng_overlap(m1, pw1)) {
                    si.fused_ar.mode        = 2;
                    si.fused_ar.skip_nodes  = k0 + 2;
                    si.fused_ar.post_eps    = post_eps0;
                    si.fused_ar.post_w[0]   = pw0; si.fused_ar.post_w[1]   = pw1;
                    si.fused_ar.norm_out[0] = m0;  si.fused_ar.norm_out[1] = m1; _far_m2++;
                }
            }
            static const int far_dbg = getenv("GGML_SYCL_FUSED_AR_DEBUG") ? atoi(getenv("GGML_SYCL_FUSED_AR_DEBUG")) : 0;
            if (far_dbg && _far_tot > 0) {
                fprintf(stderr, "[META_FAR] total_ar=%d mode1=%d mode2=%d\n", _far_tot, _far_m1, _far_m2);
            }
        }
    }

    size_t iga = 0; // i graph aux
    size_t ina = 0; // i node aux

    auto get_node_aux = [&](ggml_tensor * t) -> ggml_tensor * {
        ggml_tensor * ret = backend_ctx->nodes_aux[ina++];
        memset(ret, 0, sizeof(ggml_tensor));
        ret->op   = GGML_OP_NONE;
        ret->type = t->type;
        for (size_t k = 0; k < GGML_MAX_DIMS; k++) {
            ret->ne[k] = t->ne[k];
            ret->nb[k] = t->nb[k];
        }
        return ret;
    };
    auto set_tmp_data = [&](ggml_tensor * tensor, const size_t j, const size_t i_buf) {
        auto & bcj = backend_ctx->backend_configs[j];
        ggml_backend_buffer_ptr & buf_ptr = bcj.bufs[i_buf];
        if (!buf_ptr || ggml_backend_buffer_get_size(buf_ptr.get()) < backend_ctx->max_tmp_size) {
            buf_ptr.reset(ggml_backend_alloc_buffer(bcj.backend, backend_ctx->max_tmp_size));
        }
        tensor->buffer = buf_ptr.get();
        tensor->data   = ggml_backend_buffer_get_base(buf_ptr.get());
    };
    // FIXME usage_counts
    auto get_cgraph_aux = [&]() -> ggml_cgraph * {
        ggml_cgraph * ret = backend_ctx->cgraphs_aux[iga++];
        return ret;
    };

    // Preferentially use backend-specific allreduce_tensor_async (e.g. NCCL for CUDA), use a generic fallback if unavailable:
    auto allreduce_fallback = [&](size_t i) -> ggml_status {
        std::vector<ggml_cgraph *> step_cgraphs(n_backends, nullptr);

        // Zero out nodes that were disabled due to having a zero-sized slice:
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            ggml_tensor * node = bcj.cgraphs[i].cgraph_main->nodes[bcj.cgraphs[i].cgraph_main->n_nodes - 1];
            if (node->flags & GGML_TENSOR_FLAG_COMPUTE) {
                continue;
            }
            if (ggml_nelements(node) > 0) {
                ggml_tensor * node_zero = get_node_aux(node);
                node_zero->op = GGML_OP_FILL;
                node_zero->src[0] = node; // only used for the shape, the data is not read
                ggml_set_op_params_f32(node_zero, 0, 0.0f);
                node_zero->data = node->data;
                node_zero->buffer = node->buffer;
                node_zero->flags |= GGML_TENSOR_FLAG_COMPUTE;

                step_cgraphs[j] = get_cgraph_aux();
                step_cgraphs[j]->nodes[0] = node_zero;
                step_cgraphs[j]->n_nodes = 1;
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
        }
        std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

        auto push_data = [&](const size_t j_src, const size_t j_dst, const size_t i_buf) {
            assert(step_cgraphs[j_dst] == nullptr);
            auto & bcj_src = backend_ctx->backend_configs[j_src];
            auto & bcj_dst = backend_ctx->backend_configs[j_dst];

            ggml_tensor * node_src = bcj_src.cgraphs[i].cgraph_main->nodes[bcj_src.cgraphs[i].cgraph_main->n_nodes - 1];
            ggml_tensor * node_dst = bcj_dst.cgraphs[i].cgraph_main->nodes[bcj_dst.cgraphs[i].cgraph_main->n_nodes - 1];
            GGML_ASSERT(ggml_is_contiguous(node_src));
            GGML_ASSERT(ggml_is_contiguous(node_dst));

            ggml_tensor * node_tmp = get_node_aux(node_dst);
            set_tmp_data(node_tmp, j_dst, i_buf);

            ggml_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, node_src, node_tmp);

            ggml_tensor * node_red = get_node_aux(node_dst);
            node_red->view_src = node_dst->view_src == nullptr ? node_dst : node_dst->view_src;
            node_red->view_offs = node_dst->view_offs;
            node_red->op = GGML_OP_ADD;
            node_red->src[0] = node_dst;
            node_red->src[1] = node_tmp;
            node_red->flags |= GGML_TENSOR_FLAG_COMPUTE;
            ggml_backend_view_init(node_red);

            ggml_cgraph * cgraph_aux = get_cgraph_aux();
            cgraph_aux->nodes[0] = node_red;
            cgraph_aux->n_nodes = 1;
            step_cgraphs[j_dst] = cgraph_aux;
        };

        size_t offset_j = n_backends/2;
        while ((offset_j & (offset_j - 1)) != 0) {
            offset_j--;
        }
        const size_t offset_j_max = offset_j;
        size_t i_buf = 0;

        // If n_backends is not a power of 2, fold in the excess prior to butterfly reduction:
        for (size_t j_src = 2*offset_j_max; j_src < n_backends; j_src++) {
            const size_t j_dst = j_src - 2*offset_j_max;
            push_data(j_src, j_dst, i_buf);
            const ggml_status status = ggml_backend_graph_compute_async(backend_ctx->backend_configs[j_dst].backend, step_cgraphs[j_dst]);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
            i_buf = 1;
        }

        // Butterfly reduction:
        for (; offset_j >= 1; offset_j /= 2) {
            std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                const size_t j_other = j ^ offset_j;
                if (j_other >= n_backends) {
                    continue;
                }
                push_data(j, j_other, i_buf);
            }

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                if (step_cgraphs[j] == nullptr) {
                    continue;
                }
                auto & bcj = backend_ctx->backend_configs[j];
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
            i_buf++;
        }
        assert(i_buf == backend_ctx->n_reduce_steps);

        // If n_backends is not a power of 2, copy back the reduced tensors to the excess:
        for (size_t j = 2*offset_j_max; j < n_backends; j++) {
            auto & bcj_src = backend_ctx->backend_configs[j - 2*offset_j_max];
            auto & bcj_dst = backend_ctx->backend_configs[j];

            ggml_tensor * node_src = bcj_src.cgraphs[i].cgraph_main->nodes[bcj_src.cgraphs[i].cgraph_main->n_nodes - 1];
            ggml_tensor * node_dst = bcj_dst.cgraphs[i].cgraph_main->nodes[bcj_dst.cgraphs[i].cgraph_main->n_nodes - 1];
            ggml_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, node_src, node_dst);
        }

        return GGML_STATUS_SUCCESS;
    };


    if (!backend_ctx->topk_cache.empty() || !backend_ctx->select_idx_bufs.empty() || !backend_ctx->select_fb_bufs.empty()) {
        for (size_t j = 0; j < n_backends; j++) {
            ggml_backend_synchronize(backend_ctx->backend_configs[j].backend);
        }
        backend_ctx->topk_cache.clear();
        backend_ctx->select_idx_bufs.clear();
        backend_ctx->select_fb_bufs.clear();
    }

    int next_fused_skip = 0;
    for (size_t i = 0; i < backend_ctx->n_subgraphs; i++) {
        const int cur_skip = next_fused_skip;
        next_fused_skip = 0;
        const bool has_nodes = backend_ctx->backend_configs[0].cgraphs[i].cgraph_main->n_nodes > 0;
        if (has_nodes) {
            int32_t saved_flags[2][8] = {};
            if (cur_skip > 0 && n_backends == 2) {
                GGML_ASSERT(cur_skip <= 8);
                for (size_t j = 0; j < 2; ++j) {
                    ggml_cgraph * cg = backend_ctx->backend_configs[j].cgraphs[i].cgraph_main;
                    for (int k = 0; k < cur_skip; ++k) {
                        saved_flags[j][k] = cg->nodes[k]->flags;
                        cg->nodes[k]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                    }
                }
            }
            ggml_status sub_status = GGML_STATUS_SUCCESS;
            if (backend_ctx->parallel_submit && n_backends > 1) {
                for (size_t j = 1; j < n_backends; j++) {
                    backend_ctx->submit_workers[j - 1]->dispatch(backend_ctx->backend_configs[j].cgraphs[i].cgraph_main);
                }
                sub_status = ggml_backend_graph_compute_async(
                    backend_ctx->backend_configs[0].backend, backend_ctx->backend_configs[0].cgraphs[i].cgraph_main);
                for (size_t j = 1; j < n_backends; j++) {
                    const ggml_status sj = backend_ctx->submit_workers[j - 1]->wait();
                    if (sub_status == GGML_STATUS_SUCCESS && sj != GGML_STATUS_SUCCESS) {
                        sub_status = sj;
                    }
                }
            } else {
                for (size_t j = 0; j < n_backends; j++) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, bcj.cgraphs[i].cgraph_main);
                    if (status != GGML_STATUS_SUCCESS) {
                        sub_status = status;
                        break;
                    }
                }
            }
            if (cur_skip > 0 && n_backends == 2) {
                for (size_t j = 0; j < 2; ++j) {
                    ggml_cgraph * cg = backend_ctx->backend_configs[j].cgraphs[i].cgraph_main;
                    for (int k = 0; k < cur_skip; ++k) {
                        cg->nodes[k]->flags = saved_flags[j][k];
                    }
                }
            }
            if (sub_status != GGML_STATUS_SUCCESS) {
                return sub_status;
            }
        }

        const auto & sync_info = backend_ctx->subgraph_syncs[i];
        if (n_backends > 1 && sync_info.kind == ggml_backend_meta_context::META_SYNC_ALLREDUCE) {
            bool backend_allreduce_success = false;
            if (backend_ctx->comm_ctx) {
                if (n_backends == 2 && backend_ctx->comm_allreduce_fused != nullptr && sync_info.fused_ar.mode != 0) {
                    const auto & fa = sync_info.fused_ar;
                    ggml_cgraph * cg0 = backend_ctx->backend_configs[0].cgraphs[i].cgraph_main;
                    ggml_cgraph * cg1 = backend_ctx->backend_configs[1].cgraphs[i].cgraph_main;
                    ggml_backend_meta_context::fused_ar_desc desc = {};
                    desc.mode        = fa.mode;
                    desc.post_eps    = fa.post_eps;
                    desc.pre_eps     = fa.pre_eps;
                    desc.ar_in[0]    = cg0->nodes[cg0->n_nodes - 1];
                    desc.ar_in[1]    = cg1->nodes[cg1->n_nodes - 1];
                    desc.post_w[0]   = fa.post_w[0];   desc.post_w[1]   = fa.post_w[1];
                    desc.residual[0] = fa.residual[0]; desc.residual[1] = fa.residual[1];
                    desc.res_out[0]  = fa.res_out[0];  desc.res_out[1]  = fa.res_out[1];
                    desc.pre_w[0]    = fa.pre_w[0];    desc.pre_w[1]    = fa.pre_w[1];
                    desc.norm_out[0] = fa.norm_out[0]; desc.norm_out[1] = fa.norm_out[1];
                    if (backend_ctx->comm_allreduce_fused(backend_ctx->comm_ctx, &desc)) {
                        backend_allreduce_success = true;
                        next_fused_skip = fa.skip_nodes;
                    }
                }
                if (!backend_allreduce_success) {
                    std::vector<ggml_tensor *> nodes;
                    nodes.reserve(n_backends);
                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        ggml_cgraph * cgraph_ij = bcj.cgraphs[i].cgraph_main;
                        nodes.push_back(cgraph_ij->nodes[cgraph_ij->n_nodes-1]);
                    }
                    backend_allreduce_success = backend_ctx->comm_allreduce(backend_ctx->comm_ctx, nodes.data());
                }
            }

            if (!backend_allreduce_success) {
                const ggml_status status = allreduce_fallback(i);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
        } else if (n_backends > 1 && sync_info.kind == ggml_backend_meta_context::META_SYNC_SELECT_AXIS0) {
            std::vector<int> active_idxs;
            active_idxs.reserve(sync_info.node_idxs.size());
            for (int nidx : sync_info.node_idxs) {
                if ((cgraph->nodes[nidx]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0) {
                    active_idxs.push_back(nidx);
                }
            }
            const size_t n_sel = active_idxs.size();
            if (n_sel == 0) {
                continue;
            }
            // Compute total aux nodes (1 batched 3D GET_ROWS per node)
            const size_t total_rows_ops = n_sel;
            size_t total_val_bytes = 0;
            for (int nidx : active_idxs) {
                ggml_tensor * mnode = cgraph->nodes[nidx];
                total_val_bytes += ((size_t) ggml_nelements(mnode) * sizeof(float) + 255u) & ~size_t(255u);
            }
            const size_t need_tmp = std::max<size_t>(total_val_bytes, 256);
            if (need_tmp > backend_ctx->max_tmp_size) {
                backend_ctx->max_tmp_size = need_tmp;
            }
            for (size_t j = 0; j < n_backends; j++) {
                auto & buf0 = backend_ctx->backend_configs[j].bufs[0];
                if (!buf0 || ggml_backend_buffer_get_size(buf0.get()) < backend_ctx->max_tmp_size) {
                    buf0.reset(ggml_backend_alloc_buffer(backend_ctx->backend_configs[j].backend, backend_ctx->max_tmp_size));
                }
            }
            if (total_rows_ops > backend_ctx->select_aux_cap) {
                backend_ctx->select_aux_cap = std::max<size_t>(total_rows_ops, 16);
                const size_t cap = backend_ctx->select_aux_cap;
                const size_t mem = n_backends * (ggml_graph_overhead_custom(cap, false) + 3 * cap * ggml_tensor_overhead() + 4096);
                backend_ctx->select_aux_ctx.reset(ggml_init({ mem, nullptr, true }));
                backend_ctx->select_cgraphs_aux.resize(n_backends);
                for (size_t j = 0; j < n_backends; j++) {
                    backend_ctx->select_cgraphs_aux[j] = ggml_new_graph_custom(backend_ctx->select_aux_ctx.get(), cap, false);
                }
            }
            ggml_reset(backend_ctx->select_aux_ctx.get());
            for (size_t j = 0; j < n_backends; j++) {
                backend_ctx->select_cgraphs_aux[j] = ggml_new_graph_custom(backend_ctx->select_aux_ctx.get(), backend_ctx->select_aux_cap, false);
            }

            // Build one aux GET_ROWS graph per backend to gather local values for all batched ARGMAX/TOP_K nodes.
            std::vector<size_t> node_val_offs(n_sel, 0);
            std::vector<std::vector<int32_t>> local_idxs(n_backends * n_sel);
            std::vector<std::vector<float>>   local_vals(n_backends);
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                ggml_cgraph * cg_aux = backend_ctx->select_cgraphs_aux[j];
                cg_aux->n_nodes = 0;
                ggml_backend_buffer_t tmp_buf = bcj.bufs[0].get();
                char * tmp_base = (char *) ggml_backend_buffer_get_base(tmp_buf);
                size_t cur_off = 0;
                for (size_t m = 0; m < n_sel; m++) {
                    if (j == 0) {
                        node_val_offs[m] = cur_off;
                    }
                    const int nidx = active_idxs[m];
                    ggml_tensor * node_j = bcj.nodes[nidx];
                    ggml_tensor * src0_j = node_j->src[0];
                    const int64_t V_j   = src0_j->ne[0];
                    const int64_t k     = (node_j->op == GGML_OP_ARGMAX) ? 1 : node_j->ne[0];
                    const int64_t nrows = (node_j->op == GGML_OP_ARGMAX) ? ggml_nelements(node_j) : ggml_nrows(node_j);
                    GGML_ASSERT(src0_j->type == GGML_TYPE_F32 && ggml_is_contiguous(src0_j));
                    GGML_ASSERT(ggml_is_contiguous(node_j));
                    ggml_tensor * s3d = ggml_new_tensor_3d(backend_ctx->select_aux_ctx.get(), GGML_TYPE_F32, 1, V_j, nrows);
                    s3d->buffer = src0_j->buffer;
                    s3d->data   = src0_j->data;
                    ggml_tensor * idx_2d = ggml_new_tensor_2d(backend_ctx->select_aux_ctx.get(), GGML_TYPE_I32, k, nrows);
                    idx_2d->buffer = node_j->buffer;
                    idx_2d->data   = node_j->data;
                    ggml_tensor * gr = ggml_new_tensor_3d(backend_ctx->select_aux_ctx.get(), GGML_TYPE_F32, 1, k, nrows);
                    gr->op     = GGML_OP_GET_ROWS;
                    gr->src[0] = s3d;
                    gr->src[1] = idx_2d;
                    gr->buffer = tmp_buf;
                    gr->data   = tmp_base + cur_off;
                    gr->flags |= GGML_TENSOR_FLAG_COMPUTE;
                    cg_aux->nodes[cg_aux->n_nodes++] = gr;
                    cur_off += ((size_t) (k * nrows) * sizeof(float) + 255u) & ~size_t(255u);
                }
                const ggml_status st = ggml_backend_graph_compute_async(bcj.backend, cg_aux);
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
                local_vals[j].resize(total_val_bytes / sizeof(float));
                ggml_tensor * tmp_view = ggml_new_tensor_1d(backend_ctx->select_aux_ctx.get(), GGML_TYPE_F32, (int64_t) (total_val_bytes / sizeof(float)));
                tmp_view->buffer = tmp_buf;
                tmp_view->data   = tmp_base;
                ggml_backend_tensor_get_async(bcj.backend, tmp_view, local_vals[j].data(), 0, total_val_bytes);
                for (size_t m = 0; m < n_sel; m++) {
                    ggml_tensor * node_j = bcj.nodes[active_idxs[m]];
                    local_idxs[j * n_sel + m].resize((size_t) ggml_nelements(node_j));
                    ggml_backend_tensor_get_async(bcj.backend, node_j, local_idxs[j * n_sel + m].data(), 0, ggml_nbytes(node_j));
                }
            }
            for (size_t j = 0; j < n_backends; j++) {
                ggml_backend_synchronize(backend_ctx->backend_configs[j].backend);
            }

            // Merge per-backend top-k / argmax on host and broadcast global MIRRORED results back.
            std::vector<std::pair<float, int32_t>> cand;
            for (size_t m = 0; m < n_sel; m++) {
                const int nidx = active_idxs[m];
                ggml_tensor * mnode = cgraph->nodes[nidx];
                const int64_t k     = (mnode->op == GGML_OP_ARGMAX) ? 1 : mnode->ne[0];
                const int64_t nrows = (mnode->op == GGML_OP_ARGMAX) ? ggml_nelements(mnode) : ggml_nrows(mnode);
                const size_t  voff  = node_val_offs[m] / sizeof(float);

                std::vector<int32_t> dev_off(n_backends, 0);
                for (size_t j = 1; j < n_backends; j++) {
                    dev_off[j] = dev_off[j - 1] + (int32_t) backend_ctx->backend_configs[j - 1].nodes[nidx]->src[0]->ne[0];
                }

                std::vector<int32_t> global_idxs((size_t) (k * nrows));
                std::vector<float>   global_vals((size_t) (k * nrows));

                for (int64_t r = 0; r < nrows; r++) {
                    if (k == 1) {
                        float   best_v = -INFINITY;
                        int32_t best_i = 0;
                        bool    first  = true;
                        for (size_t j = 0; j < n_backends; j++) {
                            const int32_t lidx = local_idxs[j * n_sel + m][(size_t) r];
                            const float   lval = local_vals[j][voff + (size_t) r];
                            const int32_t gidx = dev_off[j] + lidx;
                            if (first || lval > best_v || (lval == best_v && gidx < best_i)) {
                                best_v = lval;
                                best_i = gidx;
                                first  = false;
                            }
                        }
                        global_idxs[(size_t) r] = best_i;
                        global_vals[(size_t) r] = best_v;
                    } else {
                        cand.clear();
                        cand.reserve(n_backends * (size_t) k);
                        for (size_t j = 0; j < n_backends; j++) {
                            const int32_t * idxs = local_idxs[j * n_sel + m].data() + (size_t) (r * k);
                            const float   * vals = local_vals[j].data() + voff + (size_t) (r * k);
                            for (int64_t t = 0; t < k; t++) {
                                cand.emplace_back(vals[t], dev_off[j] + idxs[t]);
                            }
                        }
                        auto cmp = [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
                            if (a.first != b.first) {
                                return a.first > b.first;
                            }
                            return a.second < b.second;
                        };
                        std::partial_sort(cand.begin(), cand.begin() + k, cand.end(), cmp);
                        for (int64_t t = 0; t < k; t++) {
                            global_vals[(size_t) (r * k + t)] = cand[(size_t) t].first;
                            global_idxs[(size_t) (r * k + t)] = cand[(size_t) t].second;
                        }
                    }
                }

                backend_ctx->select_idx_bufs.push_back(std::move(global_idxs));
                const auto & idx_ref = backend_ctx->select_idx_bufs.back();
                for (size_t j = 0; j < n_backends; j++) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    ggml_backend_tensor_set_async(bcj.backend, bcj.nodes[nidx], idx_ref.data(), 0, idx_ref.size() * sizeof(int32_t));
                }
                backend_ctx->topk_cache.push_back({ mnode->src[0]->data, mnode, std::move(global_vals) });
            }
        } else if (n_backends > 1 && sync_info.kind == ggml_backend_meta_context::META_SYNC_GET_ROWS_AXIS1) {
            const int nidx = sync_info.node_idxs[0];
            ggml_tensor * mnode = cgraph->nodes[nidx];
            if ((mnode->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                continue;
            }
            bool hit = false;
            for (const auto & entry : backend_ctx->topk_cache) {
                const bool idx_match = entry.idx_node == mnode->src[1] ||
                    (mnode->src[1]->view_src == entry.idx_node && mnode->src[1]->view_offs == 0);
                if (entry.src0_data == mnode->src[0]->data && idx_match &&
                        entry.vals.size() * sizeof(float) == ggml_nbytes(mnode)) {
                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        ggml_backend_tensor_set_async(bcj.backend, bcj.nodes[nidx], entry.vals.data(), 0, ggml_nbytes(bcj.nodes[nidx]));
                    }
                    hit = true;
                    break;
                }
            }
            if (!hit) {
                // General fallback for GET_ROWS(AXIS_1, MIRRORED)
                const size_t n_idx = (size_t) ggml_nelements(mnode->src[1]);
                std::vector<int32_t> idxs(n_idx);
                ggml_backend_tensor_get_async(backend_ctx->backend_configs[0].backend,
                    backend_ctx->backend_configs[0].nodes[nidx]->src[1], idxs.data(), 0, n_idx * sizeof(int32_t));
                for (size_t j = 0; j < n_backends; j++) {
                    ggml_backend_synchronize(backend_ctx->backend_configs[j].backend);
                }
                const size_t row_bytes = mnode->nb[1];
                std::vector<char> out_buf(ggml_nbytes(mnode));
                std::vector<int32_t> dev_off(n_backends + 1, 0);
                for (size_t j = 0; j < n_backends; j++) {
                    dev_off[j + 1] = dev_off[j] + (int32_t) backend_ctx->backend_configs[j].nodes[nidx]->src[0]->ne[1];
                }
                for (size_t r = 0; r < n_idx; r++) {
                    const int32_t gi = idxs[r];
                    size_t owner = 0;
                    while (owner + 1 < n_backends && gi >= dev_off[owner + 1]) {
                        owner++;
                    }
                    const int32_t li = gi - dev_off[owner];
                    ggml_tensor * src0_j = backend_ctx->backend_configs[owner].nodes[nidx]->src[0];
                    ggml_backend_tensor_get_async(backend_ctx->backend_configs[owner].backend,
                        src0_j, out_buf.data() + r * row_bytes, (size_t) li * src0_j->nb[1], row_bytes);
                }
                for (size_t j = 0; j < n_backends; j++) {
                    ggml_backend_synchronize(backend_ctx->backend_configs[j].backend);
                }
                backend_ctx->select_fb_bufs.push_back(std::move(out_buf));
                const auto & fb_ref = backend_ctx->select_fb_bufs.back();
                for (size_t j = 0; j < n_backends; j++) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    ggml_backend_tensor_set_async(bcj.backend, bcj.nodes[nidx], fb_ref.data(), 0, fb_ref.size());
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_meta_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph,
                                             ggml_backend_graph_optimize_params * params) {
    auto * backend_ctx = (ggml_backend_meta_context *) backend->context;
    if (backend_ctx->backend_configs.empty()) {
        return;
    }
    ggml_backend_t b0 = backend_ctx->backend_configs[0].backend;
    if (b0 == nullptr || b0->iface.graph_optimize == nullptr) {
        return;
    }
    for (size_t j = 1; j < backend_ctx->backend_configs.size(); ++j) {
        if (backend_ctx->backend_configs[j].backend->iface.graph_optimize != b0->iface.graph_optimize) {
            return;
        }
    }
    // Static buffers (weights, KV cache) outlive every graph and must not receive
    // synthetic dep view nodes (which would otherwise allocate into their small stc_compute).
    struct meta_opt_ctx {
        ggml_backend_graph_optimize_params * orig;
    } mctx { params };
    ggml_backend_graph_optimize_params wrapped = {
        /* .add_alloc_dep = */ [](void * ud, ggml_tensor * tensor, ggml_tensor * until) {
            if (tensor == nullptr || tensor->buffer != nullptr) {
                return;
            }
            auto * orig = ((meta_opt_ctx *) ud)->orig;
            orig->add_alloc_dep(orig->user_data, tensor, until);
        },
        /* .add_scratch   = */ params->add_scratch,
        /* .user_data     = */ &mctx,
    };
    b0->iface.graph_optimize(b0, cgraph, &wrapped);
}

static const ggml_backend_i ggml_backend_meta_i = {
    /* .get_name                = */ ggml_backend_meta_get_name,
    /* .free                    = */ ggml_backend_meta_free,
    /* .set_tensor_async        = */ ggml_backend_meta_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_meta_get_tensor_async,
    /* .set_tensor_2d_async     = */ nullptr,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ ggml_backend_meta_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_meta_synchronize,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ ggml_backend_meta_graph_compute,
    /* .event_record            = */ [](ggml_backend_t backend, ggml_backend_event_t event) {
        auto * meta_ctx = (ggml_backend_meta_context *) backend->context;
        auto * sub_events = (std::vector<ggml_backend_event_t> *) event->context;
        GGML_ASSERT(sub_events->size() == meta_ctx->backend_configs.size());
        for (size_t i = 0; i < sub_events->size(); ++i) {
            ggml_backend_event_record((*sub_events)[i], meta_ctx->backend_configs[i].backend);
        }
    },
    /* .event_wait              = */ [](ggml_backend_t backend, ggml_backend_event_t event) {
        auto * meta_ctx = (ggml_backend_meta_context *) backend->context;
        auto * sub_events = (std::vector<ggml_backend_event_t> *) event->context;
        GGML_ASSERT(sub_events->size() == meta_ctx->backend_configs.size());
        for (size_t i = 0; i < sub_events->size(); ++i) {
            ggml_backend_event_wait(meta_ctx->backend_configs[i].backend, (*sub_events)[i]);
        }
    },
    /* .graph_optimize          = */ ggml_backend_meta_graph_optimize,
};

bool ggml_backend_meta_can_set_tensor_async(ggml_backend_t meta_backend, const struct ggml_tensor * tensor);
bool ggml_backend_meta_can_set_tensor_async(ggml_backend_t meta_backend, const struct ggml_tensor * tensor) {
    if (!ggml_backend_is_meta(meta_backend) || tensor == nullptr || tensor->view_src != nullptr) {
        return false;
    }
    if (tensor->buffer == nullptr || !ggml_backend_buffer_is_meta(tensor->buffer) || !ggml_is_contiguous(tensor)) {
        return false;
    }
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        return false;
    }
    if (split_state.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED && split_state.axis != GGML_BACKEND_SPLIT_AXIS_NONE) {
        return false;
    }
    const size_t n_backends = ggml_backend_meta_n_backends(meta_backend);
    for (size_t j = 0; j < n_backends; j++) {
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_NONE && split_state.ne[j] == 0) {
            continue;
        }
        ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(meta_backend, j);
        ggml_tensor *  simple_tensor  = ggml_backend_meta_buffer_simple_tensor(tensor, j);
        if (simple_backend == nullptr || simple_backend->iface.set_tensor_async == nullptr || simple_tensor == nullptr) {
            return false;
        }
    }
    return true;
}

bool ggml_backend_is_meta(ggml_backend_t backend) {
    return backend != nullptr && backend->iface.get_name == ggml_backend_meta_i.get_name;
}

static ggml_backend_t ggml_backend_meta_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_meta_context * backend_ctx = new ggml_backend_meta_context(dev, params);

    ggml_backend_t backend = new struct ggml_backend;
    backend->guid    = ggml_backend_meta_guid();
    backend->iface   = ggml_backend_meta_i;
    backend->device  = dev;
    backend->context = backend_ctx;
    return backend;
}

size_t ggml_backend_meta_n_backends(ggml_backend_t meta_backend) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs.size();
}

ggml_backend_t ggml_backend_meta_simple_backend(ggml_backend_t meta_backend, size_t index) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs[index].backend;
}

const struct ggml_tensor * ggml_backend_meta_get_mirrored_simple_tensor(
        ggml_backend_t meta_backend, const struct ggml_tensor * tensor,
        ggml_backend_t target_backend, ggml_backend_t * out_simple_backend) {
    if (out_simple_backend != nullptr) {
        *out_simple_backend = nullptr;
    }
    if (!ggml_backend_is_meta(meta_backend) || tensor == nullptr || target_backend == nullptr) {
        return nullptr;
    }
    if (tensor->view_src != nullptr || tensor->buffer == nullptr || !ggml_backend_buffer_is_meta(tensor->buffer)) {
        return nullptr;
    }
    if (!ggml_is_contiguous(tensor)) {
        return nullptr;
    }
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        return nullptr;
    }
    if (split_state.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED && split_state.axis != GGML_BACKEND_SPLIT_AXIS_NONE) {
        return nullptr;
    }
    const size_t n_backends = ggml_backend_meta_n_backends(meta_backend);
    for (size_t j = 0; j < n_backends; j++) {
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_NONE && split_state.ne[j] == 0) {
            continue;
        }
        ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(meta_backend, j);
        if (simple_backend != nullptr && simple_backend->device == target_backend->device) {
            const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
            if (simple_tensor != nullptr && ggml_is_contiguous(simple_tensor) &&
                ggml_nbytes(simple_tensor) == ggml_nbytes(tensor)) {
                if (out_simple_backend != nullptr) {
                    *out_simple_backend = simple_backend;
                }
                return simple_tensor;
            }
        }
    }
    return nullptr;
}
