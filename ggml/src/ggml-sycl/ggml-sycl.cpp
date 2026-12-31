//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#include <algorithm>
#include <array>
#include <assert.h>
#include <atomic>
#include <thread>
#include <cctype>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <float.h>
#include <limits>
#include <optional>
#include <stdint.h>
#include <stdio.h>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <cmath>
#include <cstring>
#include <iostream>
#include <fstream>
#include <stdio.h>
#include <stdlib.h>
#include <regex>

#include <sycl/sycl.hpp>
#include <sycl/backend.hpp>
#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
#include <level_zero/ze_api.h>
#include <level_zero/zes_api.h>
#endif
#if defined(GGML_SYCL_GRAPH) && SYCL_EXT_ONEAPI_ASYNC_MEMORY_ALLOC
#    include <sycl/ext/oneapi/experimental/async_alloc/async_alloc.hpp>
#endif
#if SYCL_EXT_ONEAPI_VIRTUAL_MEM
#    include <sycl/ext/oneapi/virtual_mem/physical_mem.hpp>
#    include <sycl/ext/oneapi/virtual_mem/virtual_mem.hpp>
#    define GGML_SYCL_SUPPORT_VMM
#endif
// beginning in oneDNN 3.12.3, "Enabled matmul and inner product primitives compatibility with SYCL Graph native recording mode on Intel GPUs."
#if GGML_SYCL_DNNL
#    include "dnnl_version.h"
#    if (DNNL_VERSION_MAJOR > 3 || (DNNL_VERSION_MAJOR == 3 && (DNNL_VERSION_MINOR > 12 || (DNNL_VERSION_MINOR == 12 && DNNL_VERSION_PATCH >= 3))))
#        define GGML_SYCL_GRAPH_DNNL_SUPPORTED
#    endif
#endif
#include <sycl/half_type.hpp>

#include "ggml.h"
#include "ggml-sycl.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-sycl/add-id.hpp"
#include "ggml-sycl/backend.hpp"
#include "ggml-sycl/common.hpp"
#include "ggml-sycl/element_wise.hpp"
#include "ggml-sycl/fwht.hpp"
#include "ggml-sycl/fused-gemm.hpp"
#include "ggml-sycl/gemm.hpp"
#include "ggml-sycl/getrows.hpp"
#include "ggml-sycl/mem.hpp"
#include "ggml-sycl/norm.hpp"
#include "ggml-sycl/presets.hpp"
#include "ggml-sycl/quantize.hpp"
#include "ggml-sycl/repeat_back.hpp"
#include "ggml-sycl/set_rows.hpp"
#include "ggml-sycl/set.hpp"
#include "ggml-sycl/dsv4-hc.hpp"
#include "ggml-sycl/lightning-indexer.hpp"
#include "ggml-sycl/fattn-sparse.hpp"
#include "ggml-sycl/top-k-mask.hpp"
#include "ggml-sycl/conv2d.hpp"
#include "ggml-sycl/conv2d-dw.hpp"
#include "ggml-sycl/conv2d-transpose.hpp"
#include "ggml-sycl/ssm_conv.hpp"
#include "ggml-sycl/sycl_hw.hpp"
#include "ggml-sycl/ssm_scan.hpp"
#include "ggml-sycl/fill.hpp"
#include "ggml-sycl/cumsum.hpp"
#include "ggml-sycl/diag.hpp"
#include "ggml-sycl/opt-step.hpp"
#include "ggml-sycl/solve_tri.hpp"
#include "ggml-sycl/gated_delta_net.hpp"
#include "ggml-sycl/pool.hpp"
#include "ggml-sycl/xmx-compat.hpp"
#include "ggml-sycl/cross_entropy_loss.hpp"
#include "ggml-sycl/fattn-few.hpp"
#include "ggml-sycl/block-select.hpp"
#include "ggml-sycl/heads.hpp"
#include "ggml-sycl/hyper-connection.hpp"
#include "ggml-sycl/delta-net.hpp"
#include "ggml-sycl/dflash.hpp"
#include "ggml-sycl/moe-tiles.hpp"
#include "ggml-sycl/dense.hpp" 

#define MEM_SIZE_2M	0x00200000
#define MEM_SIZE_1G	0x40000000

static bool g_sycl_loaded = false;
int g_ggml_sycl_debug = 0;
int g_ggml_sycl_dev_debug = 0;
int g_ggml_sycl_fa_tile_debug = 0;
int g_ggml_sycl_enable_optimize = 1;
int g_ggml_sycl_enable_graph = 0;
static thread_local bool g_ggml_sycl_recording_graph = false;
static std::atomic<int>  g_ggml_sycl_active_comm_count{0};
int g_ggml_sycl_enable_dnn = 1;
int g_ggml_sycl_fa_onednn = 1;
int g_ggml_sycl_fa_onednn_max_kv = 0;
int g_ggml_sycl_enable_mkl_fa = 1;
int g_ggml_sycl_fa_dpas = 1;
int g_ggml_sycl_fa_few = 1;
int g_ggml_sycl_moe_tiles = 1;
int g_ggml_sycl_moe_tiles_q8 = 1;
int g_ggml_sycl_dense_fp32 = 1;
int g_ggml_sycl_k8_block_select = 1;
int g_ggml_sycl_k8_heads = 1;
int g_ggml_sycl_k8_hc = 1;
int g_ggml_sycl_k8_delta_net = 1;
int g_ggml_sycl_dflash_fuse = 1;
std::atomic<uint64_t> g_ggml_sycl_layout_changes{ 0 };
int g_ggml_sycl_lightning_indexer = 1;
int g_ggml_sycl_lightning_indexer_xmx_types = GGML_SYCL_LIGHTNING_INDEXER_XMX_TYPES_DEFAULT;
int g_ggml_sycl_lightning_indexer_xmx_shapes = GGML_SYCL_XMX_GATHER_SHAPES_DEFAULT;
int g_ggml_sycl_memtrace = 0;
int g_ggml_sycl_memtrace_step = 64;
int g_ggml_sycl_enable_vmm = 1;
int g_ggml_sycl_enable_fusion = 1;
int g_ggml_sycl_fuse_conv_window = 1;
int g_ggml_sycl_enable_esimd = 1;
int g_ggml_sycl_mmid_esimd = 1;
int g_ggml_sycl_mmvq_wide = 1;
int g_ggml_sycl_enable_xmx_esimd = 1;
int g_ggml_sycl_xmx_max_cols = GGML_SYCL_XMX_MAX_COLS_DEFAULT;
int g_ggml_sycl_xmx_glu_max_cols = GGML_SYCL_XMX_GLU_MAX_COLS;
int g_ggml_sycl_prioritize_dmmv = 0;
int g_ggml_sycl_xmx_gather_types = GGML_SYCL_XMX_GATHER_TYPES_DEFAULT;
int g_ggml_sycl_xmx_gather_shapes = GGML_SYCL_XMX_GATHER_SHAPES_DEFAULT;
int g_ggml_sycl_xmx_emulated_hw = 0;
int g_ggml_sycl_mmid_sched = GGML_SYCL_MMID_SCHED_DEVICE;
int g_ggml_sycl_dynamic_precision = GGML_SYCL_DYNAMIC_PRECISION_DEFAULT;
int g_ggml_sycl_dynamic_required_precision = GGML_SYCL_DYNAMIC_PRECISION_F32;
int g_ggml_sycl_gdn_chunked = 1;
static const char * ggml_sycl_dynamic_precision_names[] = { "F16", "BF16", "TF32", "F32" };

// value of a GGML_SYCL_DYNAMIC_PRECISION-style variable; def if unset or invalid
static int ggml_sycl_get_env_precision(const char * name, int def) {
    const char * env = getenv(name);
    if (!env) {
        return def;
    }
    std::string mode(env);
    for (char & c : mode) {
        c = (char) std::toupper((unsigned char) c);
    }
    for (int i = GGML_SYCL_DYNAMIC_PRECISION_F16; i <= GGML_SYCL_DYNAMIC_PRECISION_F32; i++) {
        if (mode == ggml_sycl_dynamic_precision_names[i]) {
            return i;
        }
    }
    GGML_LOG_WARN("%s: unknown %s=%s, using %s\n", __func__, name, env, ggml_sycl_dynamic_precision_names[def]);
    return def;
}
int g_ggml_sycl_use_async_mem_op = 0;
int g_ggml_sycl_use_async_mem_op_requested = 1;
int g_ggml_sycl_use_level_zero_api = 0;
int g_ggml_sycl_enable_flash_attention = 1;
int g_ggml_sycl_dev2dev_memcpy = DEV2DEV_MEMCPY_SYCL;
int g_ggml_sycl_usm_system = 0;
int g_ggml_sycl_vram_check = 1;
int g_ggml_sycl_enable_host_pinned_mem = 1;
int g_ggml_sycl_host_pinned_mem_2g = 0;
int g_ggml_sycl_upload_staging_slots = 4;
int g_ggml_sycl_async_staging = 1;
int g_ggml_sycl_moe_cache_reorder = 1;
int g_ggml_sycl_get_mem_api = MEMORY_API_TYPE_LEVEL_ZERO;
int g_ggml_sycl_enable_sparse_fa = 0;
int g_ggml_sycl_debug_sparse_fa = 0;
int g_ggml_sycl_sparse_fa_margin = 256;
int g_ggml_sycl_graph_eviction_timeout = 10;
int g_ggml_sycl_graph_warmup = 8;

#if GGML_SYCL_DNNL
// ask oneDNN which matmul it picks for a small f16 problem
static bool ggml_sycl_dnnl_detect_optimized_gemm(int device) {
    using dt = dnnl::memory::data_type;

    try {
        const dnnl::memory::dims dims    = { 1, 64, 64 };
        const dnnl::memory::dims strides = { 64 * 64, 64, 1 };

        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);

        const auto & q   = dpct::dev_mgr::instance().get_device(device).default_queue();
        const auto   eng = dnnl::sycl_interop::make_engine(q.get_device(), q.get_context());
        const auto   pd  = dnnl::matmul::primitive_desc(eng,
                                                        dnnl::memory::desc(dims, dt::f16, strides),
                                                        dnnl::memory::desc(dims, dt::f16, strides),
                                                        dnnl::memory::desc(dims, dt::f32, strides), attr);

        const std::string impl = pd.impl_info_str();
        if (impl.find("ref") == std::string::npos) {
            return true;
        }

        GGML_LOG_WARN("%s: oneDNN has no optimized matmul for device %d (picks %s), using SYCL kernels\n",
                      __func__, device, impl.c_str());
    } catch (const std::exception & e) {
        GGML_LOG_WARN("%s: oneDNN matmul probe failed on device %d (%s), using SYCL kernels\n",
                      __func__, device, e.what());
    }

    return false;
}
#endif

static ggml_sycl_device_info ggml_sycl_init() {
    GGML_SYCL_DEBUG("[SYCL] call ggml_sycl_init\n");
    ggml_sycl_device_info info = {};

    // Do not hard crash when there exists no SYCL devices.
    // We want to allow the user to use non-SYCL tools when SYCL is compiled (such as llama-quantize)
    try {
        info.device_count = dpct::dev_mgr::instance().device_count();
    } catch (sycl::exception const &exc) {
        GGML_LOG_INFO("%s: no SYCL device available: %s\n", __func__, exc.what());
        info.device_count = 0;
    }
    if (info.device_count == 0) {
        GGML_LOG_ERROR("%s: failed to initialize: %s\n", GGML_SYCL_NAME, __func__);
        return info;
    }

    GGML_ASSERT(info.device_count <= GGML_SYCL_MAX_DEVICES);

    int64_t total_vram = 0;
/* This is a bit misleading;  reserved for later */
// #if defined(GGML_SYCL_SUPPORT_XMX) && !defined(GGML_SYCL_FORCE_MMQ)
//     GGML_LOG_INFO("%s: GGML_SYCL_SUPPORT_XMX: yes\n", __func__);
// #else
//     GGML_LOG_INFO("%s: GGML_SYCL_SUPPORT_XMX: no\n", __func__);
// #endif
    for (int i = 0; i < info.device_count; ++i) {
        dpct::device_info prop;
        auto & device = dpct::dev_mgr::instance().get_device(i);

        SYCL_CHECK(CHECK_TRY_ERROR(dpct::get_device_info(
            prop, device)));

#if !defined(GGML_SYCL_SUPPORT_VMM)
        info.devices[i].vmm = 0;
#else
        info.devices[i].vmm = device.has(sycl::aspect::ext_oneapi_virtual_mem);
        if (info.devices[i].vmm) {
            // NB: SYCL's get_mem_granularity always returns the _minimum_ granularity,
            // but the L0 API requires a larger page size for allocs above 2 MiB and
            // rejects non-multiples with UR_RESULT_ERROR_INVALID_VALUE [sic].
            // Here we clamp it to 2 MiB for simplicity, but other devices may require
            // calling zeVirtualMemQueryPageSize or yet unexposed public API.
            const size_t physical_page = 2ull << 20; // 2 MiB
            info.devices[i].vmm_granularity = std::max<size_t>(
                sycl::ext::oneapi::experimental::get_mem_granularity(
                    device, sycl::context(device)),
                physical_page);
        }
#endif

        info.default_tensor_split[i] = total_vram;
        total_vram += prop.get_global_mem_size();

        info.devices[i].cc =
            100 * prop.get_major_version() + 10 * prop.get_minor_version();
        int xve_per_core = 16;
        try {
            if (device.is_gpu()) {
                const int eu_per_ss = (int) device.get_info<sycl::ext::intel::info::device::gpu_eu_count_per_subslice>();
                if (eu_per_ss > 0) {
                    xve_per_core = eu_per_ss;
                }
            }
        } catch (...) {
            xve_per_core = 16;
        }
        info.devices[i].nsm = std::max(1, (int) prop.get_max_compute_units() / xve_per_core);
        info.devices[i].opt_feature.reorder = device.ext_oneapi_architecture_is(syclex::arch_category::intel_gpu);
#if GGML_SYCL_DNNL
        info.devices[i].opt_feature.onednn_optimized_gemm = ggml_sycl_dnnl_detect_optimized_gemm(i);
#endif
        info.devices[i].smpbo = prop.get_local_mem_size();
        info.devices[i].warp_size = WARP_SIZE;
        info.devices[i].usm_system_support = device.has(sycl::aspect::usm_system_allocations);

#ifdef GGML_SYCL_GRAPH
        info.devices[i].graph_support        = device.has(sycl::aspect::ext_oneapi_limited_graph);
        info.devices[i].graph_update_support = device.has(sycl::aspect::ext_oneapi_graph);
#endif

        info.max_work_group_sizes[i] = prop.get_max_work_group_size();
        info.devices[i].max_wg_per_cu = info.max_work_group_sizes[i] / prop.get_max_compute_units();
        info.devices[i].hw_info = get_device_hw_info(&device);

        // Only check GPU devices; CPU devices use OpenCL and would otherwise
        // disable Level Zero for the GPUs on systems without ONEAPI_DEVICE_SELECTOR set.
        if (device.is_gpu() && device.default_queue().get_backend() != sycl::backend::ext_oneapi_level_zero) {
            GGML_LOG_WARN("SYCL GPU device %d does not use Level Zero backend, disabling Level Zero memory API\n", i);
            info.ext_oneapi_level_zero = false;
        }

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
        if (info.ext_oneapi_level_zero && device.is_gpu() && device.default_queue().get_backend() == sycl::backend::ext_oneapi_level_zero) {
            ze_device_handle_t ze_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(device.default_queue().get_device());
            ze_device_properties_t props = {};
            props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            ze_result_t r = zeDeviceGetProperties(ze_dev, &props);
            if (r == ZE_RESULT_SUCCESS) {
                info.devices[i].l0_device_type_valid = true;
                info.devices[i].l0_discrete_gpu = !(props.flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED);
            }
        }
#endif
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
    //update g_ggml_sycl_use_level_zero_api according to the device support
    g_ggml_sycl_use_level_zero_api =
        info.ext_oneapi_level_zero && g_ggml_sycl_use_level_zero_api;
#endif

    return info;
}

ggml_sycl_device_info & ggml_sycl_info() {
    static ggml_sycl_device_info info = ggml_sycl_init();
    return info;
}

static void print_device_detail(int id, sycl::device &device, std::string device_type) {

    dpct::device_info prop;
    SYCL_CHECK(CHECK_TRY_ERROR(
        dpct::get_device_info(prop, device)));

    std::string version;
    version += std::to_string(prop.get_major_version());
    version += ".";
    version += std::to_string(prop.get_minor_version());

    device_type = std::regex_replace(device_type, std::regex("ext_oneapi_"), "");
    std::string name = std::string(prop.get_name());
    name = std::regex_replace(name, std::regex("\\(R\\)"), "");
    name = std::regex_replace(name, std::regex("\\(TM\\)"), "");

    auto global_mem_size = prop.get_global_mem_size()/1000000;
    GGML_LOG_INFO("|%2d|%19s|%39s|%7s|%7d|%8d|%5d|%6luM|%21s|\n", id, device_type.c_str(),
            name.c_str(), version.c_str(), prop.get_max_compute_units(),
            prop.get_max_work_group_size(), prop.get_max_sub_group_size(),
            global_mem_size, device.get_info<sycl::info::device::driver_version>().c_str());
}

static void print_device_opt_feature(int device_count) {
    GGML_LOG_INFO("SYCL Optimization Feature:\n");
    GGML_LOG_INFO(
        "|ID|        Device Type|Reorder|\n");
    GGML_LOG_INFO(
        "|--|-------------------|-------|\n");
    std::map<std::string, size_t> DeviceNums;
    for (int id = 0; id < device_count; ++id) {
      sycl::device device = dpct::dev_mgr::instance().get_device(id);
      std::string backend_type = get_device_backend_and_type(device);
      int type_id = DeviceNums[backend_type]++;
      std::stringstream device_type;
      device_type << "[" << backend_type << ":" << std::to_string(type_id)
                  << "]";
      std::string device_type_s = device_type.str();
      device_type_s = std::regex_replace(device_type_s, std::regex("ext_oneapi_"), "");
      GGML_LOG_INFO("|%2d|%19s|%7s|\n", id, device_type_s.c_str(),
        ggml_sycl_info().devices[id].opt_feature.reorder ? "Y": "N");
    }

}
void ggml_backend_sycl_print_sycl_devices() {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_print_sycl_devices\n");
    int device_count = dpct::dev_mgr::instance().device_count();
    std::map<std::string, size_t> DeviceNums;
    GGML_LOG_INFO("Found %d SYCL devices:\n", device_count);

    GGML_LOG_INFO(
        "|  |                   |                                       |      "
        " |Max    |        |Max  |Global |                     |\n");
    GGML_LOG_INFO(
        "|  |                   |                                       |      "
        " |compute|Max work|sub  |mem    |                     |\n");
    GGML_LOG_INFO(
        "|ID|        Device Type|                                   "
        "Name|Version|units  |group   |group|size   |       Driver version|\n");
    GGML_LOG_INFO(
        "|--|-------------------|---------------------------------------|------"
        "-|-------|--------|-----|-------|---------------------|\n");

    for (int id = 0; id < device_count; ++id) {
      sycl::device device = dpct::dev_mgr::instance().get_device(id);
      std::string backend_type = get_device_backend_and_type(device);
      int type_id = DeviceNums[backend_type]++;
      std::stringstream device_type;
      device_type << "[" << backend_type << ":" << std::to_string(type_id)
                  << "]";
      print_device_detail(id, device, device_type.str());
    }

    print_device_opt_feature(device_count);
}

static const char* dev2dev_int2str(int dev2dev) {
    if (dev2dev == DEV2DEV_MEMCPY_SYCL) {
        return "SYCL API";
    } else if (dev2dev == DEV2DEV_MEMCPY_L0) {
        return "Level Zero API";
    } else if (dev2dev == DEV2DEV_MEMCPY_FORWARD) {
        return "Host Forward";
    } else {
        return "Unknown";
    }
}

/*
* There are several entry APIs to be called as first function in SYCL backend in different cases.
* It's the first internal function to be called by them in SYCL backend.
* This function is used to do initialize work for the SYCL backend and set the global variables.
*/
#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
static ze_result_t init_zes() {
    ze_result_t res = zesInit(0);
    if (res != ZE_RESULT_SUCCESS) {
        GGML_SYCL_DEBUG("Warning: [%s] zesInit failed with code %d. Sysman free-memory query be unavailable.\n",
                            __func__, (int) res);
    }
    return res;
}

static ze_result_t get_zes_init_res() {
    static ze_result_t zes_init_res = init_zes();
    GGML_SYCL_DEBUG("[SYCL] call %s: zesInit result: %d\n", __func__, (int) zes_init_res);
    return zes_init_res;
}
#endif

static void initialize_sycl_begining() {
#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
    //must be called in initialization stage, before any other Level Zero API calls
    GGML_SYCL_DEBUG("[SYCL] call %s\n", __func__);
    get_zes_init_res();
#endif
}

static void ggml_check_sycl() try {
    GGML_SYCL_DEBUG("[SYCL] ggml_check_sycl()\n");
    static bool initialized = false;

    if (!initialized) {
        initialize_sycl_begining();

        g_ggml_sycl_debug = ggml_sycl_get_env("GGML_SYCL_DEBUG", 0);
        g_ggml_sycl_dev_debug = ggml_sycl_get_env("GGML_SYCL_DEV_DEBUG", 0);
        g_ggml_sycl_fa_tile_debug = ggml_sycl_get_env("GGML_SYCL_FA_TILE_DEBUG", 0);
        g_ggml_sycl_enable_optimize = ggml_sycl_get_env("GGML_SYCL_ENABLE_OPT", 1);
        g_ggml_sycl_enable_graph = ggml_sycl_get_env("GGML_SYCL_ENABLE_GRAPH", 0);
        g_ggml_sycl_enable_dnn = ggml_sycl_get_env("GGML_SYCL_ENABLE_DNN", 1);
        g_ggml_sycl_fa_onednn = ggml_sycl_get_env("GGML_SYCL_FA_ONEDNN", 1);
        g_ggml_sycl_fa_onednn_max_kv = ggml_sycl_get_env("GGML_SYCL_FA_ONEDNN_MAX_KV", 0);
        g_ggml_sycl_enable_mkl_fa = ggml_sycl_get_env("GGML_SYCL_ENABLE_MKL_FA", 1);
        g_ggml_sycl_fa_dpas = ggml_sycl_get_env("GGML_SYCL_FA_DPAS", 1);
        g_ggml_sycl_lightning_indexer = ggml_sycl_get_env("GGML_SYCL_LIGHTNING_INDEXER", 1);
        g_ggml_sycl_lightning_indexer_xmx_types = ggml_sycl_get_env("GGML_SYCL_LIGHTNING_INDEXER_XMX_TYPES", GGML_SYCL_LIGHTNING_INDEXER_XMX_TYPES_DEFAULT);
        g_ggml_sycl_lightning_indexer_xmx_shapes = ggml_sycl_get_env("GGML_SYCL_LIGHTNING_INDEXER_XMX_SHAPES", GGML_SYCL_XMX_GATHER_SHAPES_DEFAULT);
        g_ggml_sycl_memtrace = ggml_sycl_get_env("GGML_SYCL_MEMTRACE", 0);
        g_ggml_sycl_memtrace_step = ggml_sycl_get_env("GGML_SYCL_MEMTRACE_STEP", 64);
        g_ggml_sycl_enable_vmm = ggml_sycl_get_env("GGML_SYCL_ENABLE_VMM", 1);
        g_ggml_sycl_enable_fusion = ggml_sycl_get_env("GGML_SYCL_ENABLE_FUSION", 1);
        g_ggml_sycl_fa_few = ggml_sycl_get_env("GGML_SYCL_FA_FEW", 1);
        g_ggml_sycl_moe_tiles = ggml_sycl_get_env("GGML_SYCL_MOE_TILES", 1);
        g_ggml_sycl_moe_tiles_q8 = ggml_sycl_get_env("GGML_SYCL_MOE_TILES_Q8", 1);
        g_ggml_sycl_dense_fp32 = ggml_sycl_get_env("GGML_SYCL_DENSE_FP32", 1);
        g_ggml_sycl_k8_block_select = ggml_sycl_get_env("GGML_SYCL_K8_BLOCK_SELECT", 1);
        g_ggml_sycl_k8_heads = ggml_sycl_get_env("GGML_SYCL_K8_HEADS", 1);
        g_ggml_sycl_k8_hc = ggml_sycl_get_env("GGML_SYCL_K8_HC", 1);
        g_ggml_sycl_k8_delta_net = ggml_sycl_get_env("GGML_SYCL_K8_DELTA_NET", 1);
        g_ggml_sycl_dflash_fuse  = ggml_sycl_get_env("GGML_SYCL_DFLASH_FUSE", 1);
        g_ggml_sycl_fuse_conv_window = ggml_sycl_get_env("GGML_SYCL_FUSE_CONV_WINDOW", 1);
        g_ggml_sycl_enable_esimd = ggml_sycl_get_env("GGML_SYCL_ENABLE_ESIMD", 1);
        g_ggml_sycl_mmid_esimd = ggml_sycl_get_env("GGML_SYCL_MMID_ESIMD", 1);
        g_ggml_sycl_mmvq_wide = ggml_sycl_get_env("GGML_SYCL_MMVQ_WIDE", 1);
        g_ggml_sycl_enable_xmx_esimd = ggml_sycl_get_env("GGML_SYCL_ENABLE_XMX_ESIMD", 1);
        g_ggml_sycl_xmx_max_cols = std::max(0, ggml_sycl_get_env("GGML_SYCL_XMX_MAX_COLS", GGML_SYCL_XMX_MAX_COLS_DEFAULT));
        g_ggml_sycl_xmx_glu_max_cols =
            std::clamp(ggml_sycl_get_env("GGML_SYCL_XMX_GLU_MAX_COLS", GGML_SYCL_XMX_GLU_MAX_COLS), 0, GGML_SYCL_XMX_GLU_MAX_COLS);
        g_ggml_sycl_prioritize_dmmv = ggml_sycl_get_env("GGML_SYCL_PRIORITIZE_DMMV", 0);
        g_ggml_sycl_graph_eviction_timeout = ggml_sycl_get_env("GGML_SYCL_GRAPH_EVICTION_TIMEOUT", 10);
        g_ggml_sycl_graph_warmup = std::max(1, ggml_sycl_get_env("GGML_SYCL_GRAPH_WARMUP", 8));
        g_ggml_sycl_xmx_gather_types = ggml_sycl_get_env("GGML_SYCL_XMX_GATHER_TYPES", GGML_SYCL_XMX_GATHER_TYPES_DEFAULT);
        g_ggml_sycl_mmid_sched = ggml_sycl_get_env("GGML_SYCL_MMID_SCHED", GGML_SYCL_MMID_SCHED_DEVICE) & 3;
        g_ggml_sycl_xmx_gather_shapes = ggml_sycl_get_env("GGML_SYCL_XMX_GATHER_SHAPES", GGML_SYCL_XMX_GATHER_SHAPES_DEFAULT);
        g_ggml_sycl_xmx_emulated_hw = ggml_sycl_get_env("GGML_SYCL_XMX_EMULATED_HW", 0);
        if (g_ggml_sycl_xmx_emulated_hw != 0 && !ggml_sycl_xmx::emulated) {
            // the emulated architectures' instructions would run on this device's XMX and compute garbage
            GGML_LOG_WARN("GGML_SYCL_XMX_EMULATED_HW=%d is ignored: it needs a build with GGML_SYCL_XMX_EMULATION\n",
                          g_ggml_sycl_xmx_emulated_hw);
            g_ggml_sycl_xmx_emulated_hw = 0;
        }
        g_ggml_sycl_dynamic_precision =
            ggml_sycl_get_env_precision("GGML_SYCL_DYNAMIC_PRECISION", GGML_SYCL_DYNAMIC_PRECISION_DEFAULT);
        g_ggml_sycl_dynamic_required_precision =
            ggml_sycl_get_env_precision("GGML_SYCL_DYNAMIC_REQUIRED_PRECISION", GGML_SYCL_DYNAMIC_PRECISION_F32);
        g_ggml_sycl_gdn_chunked = ggml_sycl_get_env("GGML_SYCL_GDN_CHUNKED", 1);
        {
            // per-device choices that depend on the variables above
            ggml_sycl_device_info & info = ggml_sycl_info();
            for (int i = 0; i < info.device_count; ++i) {
                sycl_device_info & dev = info.devices[i];
                dev.gdn_xmx_combo      = ggml_sycl_gdn_xmx_combo(dpct::dev_mgr::instance().get_device(i));
                // the fused GEMM core uses the Xe2 DPAS shape
                dev.gdn_fused_core     = g_ggml_sycl_enable_esimd && ggml_sycl_xmx_supports_arch(dev.hw_info.arch);
            }
        }

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
        g_ggml_sycl_use_level_zero_api = ggml_sycl_get_env("GGML_SYCL_USE_LEVEL_ZERO_API", 1);
#else
        g_ggml_sycl_use_level_zero_api = 0;
#endif
        g_ggml_sycl_dev2dev_memcpy = ggml_sycl_get_env("GGML_SYCL_DEV2DEV_MEMCPY", DEV2DEV_MEMCPY_SYCL);
        g_ggml_sycl_get_mem_api = ggml_sycl_get_env("GGML_SYCL_GET_MEM_API", MEMORY_API_TYPE_LEVEL_ZERO);
        if (g_ggml_sycl_use_level_zero_api == 0) {
            g_ggml_sycl_dev2dev_memcpy = DEV2DEV_MEMCPY_SYCL;
            g_ggml_sycl_get_mem_api = MEMORY_API_TYPE_SYCL;
        }

#ifdef SYCL_FLASH_ATTN
        g_ggml_sycl_enable_flash_attention = ggml_sycl_get_env("GGML_SYCL_ENABLE_FLASH_ATTN", 1);
#else
        g_ggml_sycl_enable_flash_attention = 0;
#endif

        g_ggml_sycl_usm_system = ggml_sycl_get_env("GGML_SYCL_USM_SYSTEM", 0);
        // GGML_SYCL_BMG_VRAM_CHECK is the former name
        g_ggml_sycl_vram_check =
            ggml_sycl_get_env("GGML_SYCL_VRAM_CHECK", ggml_sycl_get_env("GGML_SYCL_BMG_VRAM_CHECK", 1));
        g_ggml_sycl_enable_host_pinned_mem =
            ggml_sycl_get_env("GGML_SYCL_ENABLE_HOST_PINNED_MEM", 1);

        g_ggml_sycl_host_pinned_mem_2g =
            ggml_sycl_get_env("GGML_SYCL_HOST_PINNED_MEM_2G", 0) & g_ggml_sycl_enable_host_pinned_mem;
        g_ggml_sycl_upload_staging_slots = std::max(0, ggml_sycl_get_env("GGML_SYCL_UPLOAD_STAGING_SLOTS", 4));
        g_ggml_sycl_async_staging = ggml_sycl_get_env("GGML_SYCL_ASYNC_STAGING", 1);
        g_ggml_sycl_moe_cache_reorder = ggml_sycl_get_env("GGML_SYCL_MOE_CACHE_REORDER", 1);

        g_ggml_sycl_enable_sparse_fa = ggml_sycl_get_env("GGML_SYCL_SPARSE_FA", 0);
        g_ggml_sycl_debug_sparse_fa = ggml_sycl_get_env("GGML_SYCL_SPARSE_FA_DEBUG", 0);
        g_ggml_sycl_sparse_fa_margin = ggml_sycl_get_env("GGML_SYCL_SPARSE_FA_MARGIN", 256);

        GGML_SYCL_DEBUG("[SYCL] call ggml_check_sycl\n");

        GGML_LOG_INFO("Build with Macros:\n");
#if defined(GGML_SYCL_DNNL)
        GGML_LOG_INFO("  GGML_SYCL_DNNL: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_DNNL: no\n");
#endif

#if defined(GGML_SYCL_F16)
        GGML_LOG_INFO("  GGML_SYCL_F16: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_F16: no\n");
#endif

#if defined(GGML_SYCL_XMX_EMULATION)
        GGML_LOG_INFO("  GGML_SYCL_XMX_EMULATION: yes (dpas and joint_matrix in software, slow)\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_XMX_EMULATION: no\n");
#endif

#if defined(GGML_SYCL_FORCE_MMQ)
        GGML_LOG_INFO("  GGML_SYCL_FORCE_MMQ: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_FORCE_MMQ: no\n");
#endif

#if defined(GGML_SYCL_SUPPORT_XMX)
        GGML_LOG_INFO("  GGML_SYCL_SUPPORT_XMX: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_SUPPORT_XMX: no\n");
#endif

#if defined(GGML_SYCL_GRAPH)
        GGML_LOG_INFO("  GGML_SYCL_GRAPH: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_GRAPH: no\n");
#endif

#if defined(GGML_SYCL_SUPPORT_LEVEL_ZERO_API)
        GGML_LOG_INFO("  GGML_SYCL_SUPPORT_LEVEL_ZERO_API: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_SUPPORT_LEVEL_ZERO_API: no\n");
#endif
#if defined(GGML_SYCL_SUPPORT_VMM)
        GGML_LOG_INFO("  GGML_SYCL_SUPPORT_VMM: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_SUPPORT_VMM: no\n");
#endif

        //Print the running environment variables for SYCL backend
        GGML_LOG_INFO("Running with Environment Variables:\n");
        GGML_LOG_INFO("  GGML_SYCL_DEBUG: %d\n", g_ggml_sycl_debug);
        GGML_LOG_INFO("  GGML_SYCL_DEV_DEBUG: %d\n", g_ggml_sycl_dev_debug);
        GGML_LOG_INFO("  GGML_SYCL_FA_TILE_DEBUG: %d\n", g_ggml_sycl_fa_tile_debug);

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
        GGML_LOG_INFO("  GGML_SYCL_DEV2DEV_MEMCPY: %d (%s)\n", g_ggml_sycl_dev2dev_memcpy, dev2dev_int2str(g_ggml_sycl_dev2dev_memcpy));
        GGML_LOG_INFO("  GGML_SYCL_GET_MEM_API: %d (%s)\n", g_ggml_sycl_get_mem_api, mem_api_int2str(g_ggml_sycl_get_mem_api));
#else
        GGML_LOG_INFO("  GGML_SYCL_DEV2DEV_MEMCPY: %d (%s), enable to SYCL API since missing GGML_SYCL_SUPPORT_LEVEL_ZERO_API\n",
                      g_ggml_sycl_dev2dev_memcpy, dev2dev_int2str(g_ggml_sycl_dev2dev_memcpy));
        GGML_LOG_INFO("  GGML_SYCL_GET_MEM_API: %d (%s), enable to SYCL API since missing GGML_SYCL_SUPPORT_LEVEL_ZERO_API\n",
                      g_ggml_sycl_get_mem_api, mem_api_int2str(g_ggml_sycl_get_mem_api));
#endif

#if defined(GGML_SYCL_DNNL)
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_DNN: %d\n", g_ggml_sycl_enable_dnn);
        GGML_LOG_INFO("  GGML_SYCL_FA_ONEDNN: %d\n", g_ggml_sycl_fa_onednn);
#else
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_DNN: DNN disabled by compile flag\n");
        GGML_LOG_INFO("  GGML_SYCL_FA_ONEDNN: %d\n", g_ggml_sycl_fa_onednn);
#endif
        GGML_LOG_INFO("  GGML_SYCL_FA_ONEDNN_MAX_KV: %d\n", g_ggml_sycl_fa_onednn_max_kv);
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_MKL_FA: %d\n", g_ggml_sycl_enable_mkl_fa);
        GGML_LOG_INFO("  GGML_SYCL_FA_DPAS: %d\n", g_ggml_sycl_fa_dpas);
        GGML_LOG_INFO("  GGML_SYCL_LIGHTNING_INDEXER: %d\n", g_ggml_sycl_lightning_indexer);
        GGML_LOG_INFO("  GGML_SYCL_LIGHTNING_INDEXER_XMX_TYPES: %d\n", g_ggml_sycl_lightning_indexer_xmx_types);
        GGML_LOG_INFO("  GGML_SYCL_LIGHTNING_INDEXER_XMX_SHAPES: %d\n", g_ggml_sycl_lightning_indexer_xmx_shapes);
        GGML_LOG_INFO("  GGML_SYCL_MEMTRACE: %d\n", g_ggml_sycl_memtrace);
        GGML_LOG_INFO("  GGML_SYCL_MEMTRACE_STEP: %d\n", g_ggml_sycl_memtrace_step);
#ifdef SYCL_FLASH_ATTN
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_FLASH_ATTN: %d\n", g_ggml_sycl_enable_flash_attention);
#else
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_FLASH_ATTN: %d disabled by compile flag\n",
            g_ggml_sycl_enable_flash_attention);
#endif

#ifdef GGML_SYCL_GRAPH
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_GRAPH: %d\n", g_ggml_sycl_enable_graph);
        GGML_LOG_INFO("  GGML_SYCL_GRAPH_EVICTION_TIMEOUT: %d\n", g_ggml_sycl_graph_eviction_timeout);
        GGML_LOG_INFO("  GGML_SYCL_GRAPH_WARMUP: %d\n", g_ggml_sycl_graph_warmup);
#else
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_GRAPH: graph disabled by compile flag\n");
#endif

        GGML_LOG_INFO("  GGML_SYCL_ENABLE_OPT: %d\n", g_ggml_sycl_enable_optimize);
        GGML_LOG_INFO("  GGML_SYCL_XMX_GATHER_TYPES: %d\n", g_ggml_sycl_xmx_gather_types);
        GGML_LOG_INFO("  GGML_SYCL_MMID_SCHED: %d\n", g_ggml_sycl_mmid_sched);
        GGML_LOG_INFO("  GGML_SYCL_MMID_ESIMD: %d\n", g_ggml_sycl_mmid_esimd);
        GGML_LOG_INFO("  GGML_SYCL_XMX_GATHER_SHAPES: %d\n", g_ggml_sycl_xmx_gather_shapes);
        GGML_LOG_INFO("  GGML_SYCL_XMX_EMULATED_HW: %d\n", g_ggml_sycl_xmx_emulated_hw);
        GGML_LOG_INFO("  GGML_SYCL_DYNAMIC_PRECISION: %s\n",
                      ggml_sycl_dynamic_precision_names[g_ggml_sycl_dynamic_precision]);
        GGML_LOG_INFO("  GGML_SYCL_DYNAMIC_REQUIRED_PRECISION: %s\n",
                      ggml_sycl_dynamic_precision_names[g_ggml_sycl_dynamic_required_precision]);
        GGML_LOG_INFO("  GGML_SYCL_GDN_CHUNKED: %d\n", g_ggml_sycl_gdn_chunked);

#if defined(GGML_SYCL_SUPPORT_VMM)
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_VMM: %d\n", g_ggml_sycl_enable_vmm);
#else
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_VMM: virtual memory extension is not available\n");
#endif

        GGML_LOG_INFO("  GGML_SYCL_ENABLE_FUSION: %d\n", g_ggml_sycl_enable_fusion);
        GGML_LOG_INFO("  GGML_SYCL_FUSE_CONV_WINDOW: %d\n", g_ggml_sycl_fuse_conv_window);
        GGML_LOG_INFO("  GGML_SYCL_UPLOAD_STAGING_SLOTS: %d\n", g_ggml_sycl_upload_staging_slots);
        GGML_LOG_INFO("  GGML_SYCL_ASYNC_STAGING: %d\n", g_ggml_sycl_async_staging);
        GGML_LOG_INFO("  GGML_SYCL_MOE_CACHE_REORDER: %d\n", g_ggml_sycl_moe_cache_reorder);

#if defined(__INTEL_LLVM_COMPILER)
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_ESIMD: %d\n", g_ggml_sycl_enable_esimd);
#else
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_ESIMD: %d disabled by compile flag\n", g_ggml_sycl_enable_esimd);
#endif

        GGML_LOG_INFO("  GGML_SYCL_MMVQ_WIDE: %d\n", g_ggml_sycl_mmvq_wide);

        GGML_LOG_INFO("  GGML_SYCL_ENABLE_XMX_ESIMD: %d\n", g_ggml_sycl_enable_xmx_esimd);
        GGML_LOG_INFO("  GGML_SYCL_XMX_MAX_COLS: %d\n", g_ggml_sycl_xmx_max_cols);
        GGML_LOG_INFO("  GGML_SYCL_XMX_GLU_MAX_COLS: %d\n", g_ggml_sycl_xmx_glu_max_cols);

        GGML_LOG_INFO("  GGML_SYCL_PRIORITIZE_DMMV: %d\n", g_ggml_sycl_prioritize_dmmv);

        g_ggml_sycl_use_async_mem_op_requested = ggml_sycl_get_env("GGML_SYCL_USE_ASYNC_MEM_OP", 1);
        GGML_LOG_INFO("  GGML_SYCL_USE_ASYNC_MEM_OP: %d\n", g_ggml_sycl_use_async_mem_op_requested);

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
        GGML_LOG_INFO("  GGML_SYCL_USE_LEVEL_ZERO_API: %d\n", g_ggml_sycl_use_level_zero_api);
#else
        GGML_LOG_INFO("  GGML_SYCL_USE_LEVEL_ZERO_API: Disable Level Zero API usage by compile flag\n");
#endif

        GGML_LOG_INFO("  GGML_SYCL_USM_SYSTEM: %d\n", g_ggml_sycl_usm_system);
        GGML_LOG_INFO("  GGML_SYCL_VRAM_CHECK: %d\n", g_ggml_sycl_vram_check);
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_HOST_PINNED_MEM: %d\n", g_ggml_sycl_enable_host_pinned_mem);
        GGML_LOG_INFO("  GGML_SYCL_HOST_PINNED_MEM_2G: %d\n", g_ggml_sycl_host_pinned_mem_2g);

        GGML_LOG_INFO("  GGML_SYCL_SPARSE_FA: %d\n", g_ggml_sycl_enable_sparse_fa);
        GGML_LOG_INFO("  GGML_SYCL_SPARSE_FA_DEBUG: %d\n", g_ggml_sycl_debug_sparse_fa);
        GGML_LOG_INFO("  GGML_SYCL_SPARSE_FA_MARGIN: %d\n", g_ggml_sycl_sparse_fa_margin);

/* NOT REMOVE, keep it for next optimize for XMX.
#if defined(GGML_SYCL_SUPPORT_XMX) && !defined(GGML_SYCL_FORCE_MMQ)
        fprintf(stderr, "%s: GGML_SYCL_SUPPORT_XMX: yes\n", __func__);
#else
        fprintf(stderr, "%s: GGML_SYCL_SUPPORT_XMX: no\n", __func__);
#endif
*/
#ifdef GGML_SYCL_GRAPH
        if (g_ggml_sycl_enable_graph) {
            for (unsigned int i = 0; i < dpct::dev_mgr::instance().device_count(); ++i) {
                if (!dpct::dev_mgr::instance().get_device(i).has(sycl::aspect::ext_oneapi_limited_graph)) {
                    GGML_LOG_WARN("SYCL device %u does not support SYCL graphs\n", i);
                }
            }
        }

        // Async USM allocation/free is also useful outside the graph path: it avoids the host waits in the reorder
        // staging path while preserving queue ordering semantics. Graph support still depends on the extension being
        // available, but it no longer needs to control the non-graph fast path.
#if SYCL_EXT_ONEAPI_ASYNC_MEMORY_ALLOC
        g_ggml_sycl_use_async_mem_op = g_ggml_sycl_use_async_mem_op_requested || g_ggml_sycl_enable_graph;
        if (g_ggml_sycl_use_async_mem_op) {
            for (unsigned int i = 0; i < dpct::dev_mgr::instance().device_count(); ++i) {
                if (!dpct::dev_mgr::instance().get_device(i).has(sycl::aspect::ext_oneapi_async_memory_alloc)) {
                    g_ggml_sycl_use_async_mem_op = 0;
                    break;
                }
            }
        }
#endif
#endif
        if (CHECK_TRY_ERROR(g_all_sycl_device_count =
                            dpct::dev_mgr::instance().device_count()) != 0) {
            initialized = true;
            g_sycl_loaded = false;
            return;
        }
        GGML_ASSERT(g_all_sycl_device_count <= GGML_SYCL_MAX_DEVICES);

        initialized = true;
        g_sycl_loaded = true;
        ggml_backend_sycl_print_sycl_devices();
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

/*
device_index: device index from 0 to n (continue numbers).
    It is used for device select/set in SYCL backend internal data structure.
*/
inline void check_allow_gpu_index(const int device_index) {
  if (device_index >= ggml_sycl_info().device_count) {
    char error_buf[256];
    snprintf(
        error_buf,
        sizeof(error_buf),
        "%s error: device_index:%d is out of range: [0-%d]",
        __func__,
        device_index,
        ggml_sycl_info().device_count - 1);
    GGML_LOG_ERROR("%s\n", error_buf);
    assert(false);
  }
}

GGML_API void ggml_backend_sycl_get_gpu_list(int *id_list, int max_len) try {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_get_gpu_list\n");
    for(int i=0;i<max_len;i++) id_list[i] = -1;

    for (int i=0;i< ggml_sycl_info().device_count;i++){
        if (i>=max_len) break;
        id_list[i] = i;
    }
    return;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

inline void free_aligned_mem_host(void * memblock) {
#ifdef _WIN32
    _aligned_free(memblock);
#else
    free(memblock);
#endif
}

// sycl buffer

struct ggml_backend_sycl_buffer_context {
    // pinned staging for uploads; the host fills one slot while the previous one transfers
    static constexpr size_t staging_slot_size = 8*1024*1024;

    struct host_staging {
        void * data = nullptr;
        std::vector<sycl::event> events;
        std::vector<bool> submitted;
        int next = 0;
    };

    int device;
    void * dev_ptr = nullptr;
    queue_ptr stream;
    std::string name;
    optimize_feature opt_feature;
    std::vector<ggml_tensor_extra_gpu *> tensor_extras;
    host_staging staging;
    // pinned block for get_tensor, one slot per download worker
    char * download_staging = nullptr;
    // reusable device staging buffer (2 * 1 MiB) for strided 2D pack/scatter
    char * dev_staging_2d = nullptr;
    size_t dev_staging_2d_bytes = 0;
    bool is_usm_system;

    ggml_backend_sycl_buffer_context(int device, void * dev_ptr, queue_ptr stream, bool is_usm_system) :
        device(device), dev_ptr(dev_ptr), stream(stream), is_usm_system(is_usm_system) {
            check_allow_gpu_index(device);
            name = (GGML_SYCL_NAME + std::to_string(device));
            opt_feature = ggml_sycl_info().devices[device].opt_feature;
        }

    // waits for every queued upload, then releases the pinned block
    void drop_host_staging() {
        for (size_t i = 0; i < staging.submitted.size(); ++i) {
            if (staging.submitted[i]) {
                staging.events[i].wait_and_throw();
                staging.submitted[i] = false;
            }
        }
        if (staging.data != nullptr) {
            sycl::free(staging.data, *stream);
            staging.data = nullptr;
        }
    }

    ~ggml_backend_sycl_buffer_context() {
        drop_host_staging();
        if (download_staging != nullptr) {
            sycl::free(download_staging, *stream);
            download_staging = nullptr;
        }
        if (dev_staging_2d != nullptr) {
            sycl::free(dev_staging_2d, *stream);
            dev_staging_2d = nullptr;
            dev_staging_2d_bytes = 0;
        }
        if (dev_ptr != nullptr) {
            ggml_sycl_set_device(device);
            if (is_usm_system)
                free_aligned_mem_host(dev_ptr);
            else
                SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_free_device(dev_ptr, *stream)));
        }

        //release extra used by tensors
        for (ggml_tensor_extra_gpu * extra : tensor_extras) {
            release_extra_gpu(extra);
        }

    }
};

static const char * ggml_backend_sycl_buffer_type_get_name(ggml_backend_buffer_type_t buft);

static bool ggml_backend_buffer_is_sycl(ggml_backend_buffer_t buffer) {
    return buffer->buft->iface.get_name == ggml_backend_sycl_buffer_type_get_name;
}

static void
ggml_backend_sycl_buffer_free_buffer(ggml_backend_buffer_t buffer) try {
    ggml_backend_sycl_buffer_context * ctx = ( ggml_backend_sycl_buffer_context *)buffer->context;
    ggml_sycl_set_device(ctx->device);

    delete ctx;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void * ggml_backend_sycl_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_sycl_buffer_context * ctx = ( ggml_backend_sycl_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status
ggml_backend_sycl_buffer_init_tensor(ggml_backend_buffer_t buffer,
                                     ggml_tensor *tensor) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor, "\n").c_str());
    ggml_backend_sycl_buffer_context * ctx = (ggml_backend_sycl_buffer_context *)buffer->context;

    auto moe_cache_bank_can_reorder = [](const ggml_tensor * t) -> bool {
        if (!g_ggml_sycl_enable_optimize || !g_ggml_sycl_moe_cache_reorder || t->view_src != nullptr || t->ne[2] <= 1 ||
            strncmp(t->name, "moe_cache.", 10) != 0) {
            return false;
        }
        switch (t->type) {
            case GGML_TYPE_Q8_0:
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ3_XXS:
            case GGML_TYPE_IQ3_S:
            case GGML_TYPE_IQ2_XXS:
            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ2_S:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_MXFP4:
                break;
            default:
                return false;
        }
        if (!ggml_sycl_mul_mat_vec_q_id_reorder_supports_type(t->type)) {
            return false;
        }
        if ((t->type == GGML_TYPE_MXFP4 || t->type == GGML_TYPE_IQ4_XS) &&
            (t->nb[2] % 16 != 0 || (uintptr_t) t->data % 16 != 0)) {
            return false;
        }
        if (t->type == GGML_TYPE_Q2_K && (t->nb[2] % 4 != 0 || (uintptr_t) t->data % 4 != 0)) {
            return false;
        }
        if (t->type == GGML_TYPE_IQ3_XXS && (t->nb[2] % 8 != 0 || (uintptr_t) t->data % 8 != 0)) {
            return false;
        }
        if (t->type == GGML_TYPE_IQ3_S && (t->nb[2] % 2 != 0 || (uintptr_t) t->data % 2 != 0)) {
            return false;
        }
        if (t->type == GGML_TYPE_Q3_K && ((t->nb[2] / sizeof(block_q3_K)) % 16 != 0 || (uintptr_t) t->data % 16 != 0)) {
            return false;
        }
        if (t->type == GGML_TYPE_IQ2_XXS && (t->nb[2] % 4 != 0 || (uintptr_t) t->data % 4 != 0)) {
            return false;
        }
        if (t->nb[2] != ggml_row_size(t->type, t->ne[0]) * (size_t) t->ne[1]) {
            return false;
        }
        return true;
    };

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        // Propagate moe_cache bank reorder flag to its view_3d slice so all kernels see reordered layout.
        if (g_ggml_sycl_moe_cache_reorder && tensor->view_src->extra != nullptr &&
            tensor->data == tensor->view_src->data && tensor->nb[2] == tensor->view_src->nb[2] &&
            strncmp(tensor->view_src->name, "moe_cache.", 10) == 0) {
            tensor->extra = tensor->view_src->extra;
        }
        return GGML_STATUS_SUCCESS;
    }

    // a compute buffer copy of a host weight (e.g. -ncmoe experts offloaded for prompt processing) is
    // refilled in the normal layout before every run, so reordering it is wasted work
    if (g_ggml_sycl_enable_optimize && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // set reorder extra buffer based on supported type
        switch (tensor->type) {
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q5_0:
            case GGML_TYPE_Q8_0:
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ3_XXS:
            case GGML_TYPE_IQ3_S:
            case GGML_TYPE_IQ4_NL:
            case GGML_TYPE_IQ2_XXS:
            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ2_S:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_MXFP4:
            case GGML_TYPE_NVFP4:{
                ggml_tensor_extra_gpu * extra = new ggml_tensor_extra_gpu{};
                if (ctx->opt_feature.reorder && moe_cache_bank_can_reorder(tensor)) {
                    // Cache bank is zero-initialized before use (all-zeros is valid in reordered layout)
                    // and every uploaded expert slice is reordered on-the-fly in set_tensor_async.
                    extra->optimized_feature.reorder = true;
                }
                tensor->extra                 = extra;
                ctx->tensor_extras.push_back(extra);
                break;
            }
            default:
                break;
        }
    }

    if (ggml_is_quantized(tensor->type)) {
        // initialize padding to 0 to avoid possible NaN values
        size_t original_size = ggml_nbytes(tensor);
        size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size && tensor->view_src == nullptr) {
            SYCL_CHECK(CHECK_TRY_ERROR(ctx->stream->memset(
                (char *)tensor->data + original_size, 0,
                padded_size - original_size).wait()));
        }
    }
    return GGML_STATUS_SUCCESS;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// allocates the pinned upload staging on first use; returns false if staging is disabled or the allocation failed
static bool ggml_sycl_buffer_init_staging(ggml_backend_sycl_buffer_context * ctx) {
    const int n_slots = g_ggml_sycl_upload_staging_slots;
    if (n_slots > 0 && ctx->staging.data == nullptr) {
        ctx->staging.data = sycl::malloc_host(n_slots * ctx->staging_slot_size, *ctx->stream);
        if (ctx->staging.data != nullptr) {
            ctx->staging.events.resize(n_slots);
            ctx->staging.submitted.assign(n_slots, false);
        }
    }
    return ctx->staging.data != nullptr;
}

static void ggml_sycl_moe_cache_reorder_slots_sync(const ggml_tensor * tensor, size_t offset, size_t size, dpct::queue_ptr stream);
static int  ggml_sycl_moe_cache_cpy_reordered(const ggml_tensor * src, ggml_tensor * dst, dpct::queue_ptr stream);
static void ggml_sycl_restore_layout(const ggml_tensor * tensor);
static void ggml_sycl_forget_layout(const ggml_tensor * tensor, size_t size);

static void ggml_backend_sycl_buffer_set_tensor(ggml_backend_buffer_t buffer,
                                                ggml_tensor *tensor,
                                                const void *data, size_t offset,
                                                size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu\n", size, offset);
    ggml_backend_sycl_buffer_context * ctx = ( ggml_backend_sycl_buffer_context *)buffer->context;
    ggml_sycl_set_device(ctx->device);
    ggml_sycl_forget_layout(tensor, size);

    // Direct DMA fast path when source is already SYCL USM pinned host memory (e.g., checkpoint restore)
    if (size >= 4096 && ctx->stream != nullptr &&
        sycl::get_pointer_type(data, ctx->stream->get_context()) == sycl::usm::alloc::host) {
        queue_ptr stream = ctx->stream;
        SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy((char *) tensor->data + offset, data, size).wait()));
        ggml_sycl_moe_cache_reorder_slots_sync(tensor, offset, size, stream);
        return;
    }

    // copy through pinned memory so the device never reads mmap()ed pages directly
    // chunks pipeline on the in-order compute queue, so no drain per tensor is needed
    if (ggml_sycl_buffer_init_staging(ctx)) {
        queue_ptr    stream    = ctx->stream;
        char *       dst       = (char *) tensor->data + offset;
        const char * src       = (const char *) data;
        size_t       remaining = size;
        while (remaining > 0) {
            const size_t chunk = std::min(remaining, ctx->staging_slot_size);
            const int    slot  = ctx->staging.next;
            ctx->staging.next = (ctx->staging.next + 1) % (int) ctx->staging.submitted.size();
            if (ctx->staging.submitted[slot]) {
                ctx->staging.events[slot].wait_and_throw();
            }
            void * stage = (char *) ctx->staging.data + slot * ctx->staging_slot_size;
            memcpy(stage, src, chunk);
            ctx->staging.events[slot] = stream->memcpy(dst, stage, chunk);
            ctx->staging.submitted[slot] = true;
            src       += chunk;
            dst       += chunk;
            remaining -= chunk;
        }
        ggml_sycl_moe_cache_reorder_slots_sync(tensor, offset, size, stream);
        return;
    }

    auto stream = &(dpct::dev_mgr::instance().get_device(ctx->device).default_queue());
    SYCL_CHECK(CHECK_TRY_ERROR(dpct::dev_mgr::instance().get_device(ctx->device).queues_wait_and_throw()));
#ifndef _WIN32
    // Note: Use host buffer to save the data from mmap(), then copy to device. It's workaround for mmap() issue on PVC GPU.
    // This function will be called during load model from disk. Use memory buffer replace dynamic won't save more time and brings potential memory leak risk here.
    char * host_buf = (char *) malloc(size);
    memcpy(host_buf, data, size);
    SYCL_CHECK(CHECK_TRY_ERROR((*stream).memcpy((char *) tensor->data + offset, host_buf, size).wait()));
    free(host_buf);
#else
    SYCL_CHECK(CHECK_TRY_ERROR((*stream).memcpy((char *) tensor->data + offset, data, size).wait()));
#endif
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static char * ggml_sycl_ensure_dev_staging_2d(ggml_backend_sycl_buffer_context * ctx, size_t bytes) {
    if (ctx->dev_staging_2d != nullptr && ctx->dev_staging_2d_bytes >= bytes) {
        return ctx->dev_staging_2d;
    }
    if (ctx->dev_staging_2d != nullptr) {
        ctx->stream->wait_and_throw();
        sycl::free(ctx->dev_staging_2d, *ctx->stream);
        ctx->dev_staging_2d = nullptr;
        ctx->dev_staging_2d_bytes = 0;
    }
    ctx->dev_staging_2d = (char *) sycl::malloc_device(bytes, *ctx->stream);
    if (ctx->dev_staging_2d != nullptr) {
        ctx->dev_staging_2d_bytes = bytes;
    }
    return ctx->dev_staging_2d;
}

static void ggml_sycl_pack_2d_device(sycl::queue & q, char * dst_packed, const char * src_strided,
                                     size_t n_rows, size_t row_bytes, size_t stride_src) {
    const bool aligned4 = ((uintptr_t) src_strided % 4 == 0) && ((uintptr_t) dst_packed % 4 == 0) &&
                          (row_bytes % 4 == 0) && (stride_src % 4 == 0);
    if (aligned4) {
        const size_t row_u32    = row_bytes / 4;
        const size_t stride_u32 = stride_src / 4;
        const size_t total      = n_rows * row_u32;
        const size_t wg         = 256;
        const size_t n_global   = ((total + wg - 1) / wg) * wg;
        const uint32_t * s32    = (const uint32_t *) src_strided;
        uint32_t * d32          = (uint32_t *) dst_packed;
        q.parallel_for(sycl::nd_range<1>(n_global, wg), [=](sycl::nd_item<1> item) {
            const size_t idx = item.get_global_id(0);
            if (idx < total) {
                const size_t r = idx / row_u32;
                const size_t c = idx - r * row_u32;
                d32[idx] = s32[r * stride_u32 + c];
            }
        });
    } else {
        const size_t total    = n_rows * row_bytes;
        const size_t wg       = 256;
        const size_t n_global = ((total + wg - 1) / wg) * wg;
        q.parallel_for(sycl::nd_range<1>(n_global, wg), [=](sycl::nd_item<1> item) {
            const size_t idx = item.get_global_id(0);
            if (idx < total) {
                const size_t r = idx / row_bytes;
                const size_t c = idx - r * row_bytes;
                dst_packed[idx] = src_strided[r * stride_src + c];
            }
        });
    }
}

static void ggml_sycl_scatter_2d_device(sycl::queue & q, char * dst_strided, const char * src_packed,
                                        size_t n_rows, size_t row_bytes, size_t stride_dst) {
    const bool aligned4 = ((uintptr_t) dst_strided % 4 == 0) && ((uintptr_t) src_packed % 4 == 0) &&
                          (row_bytes % 4 == 0) && (stride_dst % 4 == 0);
    if (aligned4) {
        const size_t row_u32    = row_bytes / 4;
        const size_t stride_u32 = stride_dst / 4;
        const size_t total      = n_rows * row_u32;
        const size_t wg         = 256;
        const size_t n_global   = ((total + wg - 1) / wg) * wg;
        uint32_t * d32          = (uint32_t *) dst_strided;
        const uint32_t * s32    = (const uint32_t *) src_packed;
        q.parallel_for(sycl::nd_range<1>(n_global, wg), [=](sycl::nd_item<1> item) {
            const size_t idx = item.get_global_id(0);
            if (idx < total) {
                const size_t r = idx / row_u32;
                const size_t c = idx - r * row_u32;
                d32[r * stride_u32 + c] = s32[idx];
            }
        });
    } else {
        const size_t total    = n_rows * row_bytes;
        const size_t wg       = 256;
        const size_t n_global = ((total + wg - 1) / wg) * wg;
        q.parallel_for(sycl::nd_range<1>(n_global, wg), [=](sycl::nd_item<1> item) {
            const size_t idx = item.get_global_id(0);
            if (idx < total) {
                const size_t r = idx / row_bytes;
                const size_t c = idx - r * row_bytes;
                dst_strided[r * stride_dst + c] = src_packed[idx];
            }
        });
    }
}

// Copy n_copies rows in one call. -sm tensor uploads split weights this way; the generic fallback does one set_tensor per row.
static void ggml_backend_sycl_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, ggml_tensor * tensor,
                                                   const void * data, size_t offset, size_t size,
                                                   size_t n_copies, size_t stride_tensor,
                                                   size_t stride_data) try {
    if (n_copies == 0 || size == 0) {
        return;
    }
    ggml_backend_sycl_buffer_context * ctx = (ggml_backend_sycl_buffer_context *) buffer->context;
    const char * src = (const char *) data;
    ggml_sycl_set_device(ctx->device);

    // Direct DMA fast path for contiguous device rows when source is already USM host pinned memory
    if (stride_tensor == size && ctx->stream != nullptr && n_copies * size >= 4096 &&
        (stride_data == size || size >= 32 * 1024) &&
        sycl::get_pointer_type(data, ctx->stream->get_context()) == sycl::usm::alloc::host) {
        sycl::queue & q = *ctx->stream;
        char * dst = (char *) tensor->data + offset;
        if (stride_data == size) {
            SYCL_CHECK(CHECK_TRY_ERROR(q.memcpy(dst, src, n_copies * size).wait()));
        } else {
            for (size_t i = 0; i < n_copies; ++i) {
                q.memcpy(dst + i * size, src + i * stride_data, size);
            }
            SYCL_CHECK(CHECK_TRY_ERROR(q.wait()));
        }
        return;
    }

    if (stride_tensor != size && n_copies > 1 && size <= ctx->staging_slot_size && n_copies * size >= 4096 &&
        ggml_sycl_buffer_init_staging(ctx)) {
        char * dev_stage = ggml_sycl_ensure_dev_staging_2d(ctx, ctx->staging_slot_size);
        if (dev_stage != nullptr) {
            queue_ptr    stream        = ctx->stream;
            char *       dst           = (char *) tensor->data + offset;
            const size_t rows_per_slot = ctx->staging_slot_size / size;
            for (size_t i0 = 0; i0 < n_copies; i0 += rows_per_slot) {
                const size_t n    = std::min(rows_per_slot, n_copies - i0);
                const int    slot = ctx->staging.next;
                ctx->staging.next = (ctx->staging.next + 1) % (int) ctx->staging.submitted.size();
                if (ctx->staging.submitted[slot]) {
                    ctx->staging.events[slot].wait_and_throw();
                }
                char * stage = (char *) ctx->staging.data + slot * ctx->staging_slot_size;
                if (stride_data == size) {
                    memcpy(stage, src + i0 * stride_data, n * size);
                } else {
                    for (size_t i = 0; i < n; ++i) {
                        memcpy(stage + i * size, src + (i0 + i) * stride_data, size);
                    }
                }
                ctx->staging.events[slot] = stream->memcpy(dev_stage, stage, n * size);
                ctx->staging.submitted[slot] = true;
                ggml_sycl_scatter_2d_device(*stream, dst + i0 * stride_tensor, dev_stage, n, size, stride_tensor);
            }
            return;
        }
    }

    if (stride_tensor != size || size > ctx->staging_slot_size || !ggml_sycl_buffer_init_staging(ctx)) {
        // dst rows not contiguous, row larger than a staging slot, or no staging: same as the generic fallback
        for (size_t i = 0; i < n_copies; ++i) {
            ggml_backend_sycl_buffer_set_tensor(buffer, tensor, src + i * stride_data, offset + i * stride_tensor, size);
        }
        return;
    }

    // dst rows are contiguous: pack as many rows as fit into a staging slot and copy each slot with one memcpy
    // a slot is only waited on when it is reused, so packing the next slot overlaps with the previous copies
    queue_ptr    stream        = ctx->stream;
    char *       dst           = (char *) tensor->data + offset;
    const size_t rows_per_slot = ctx->staging_slot_size / size;
    for (size_t i0 = 0; i0 < n_copies; i0 += rows_per_slot) {
        const size_t n    = std::min(rows_per_slot, n_copies - i0);
        const int    slot = ctx->staging.next;
        ctx->staging.next = (ctx->staging.next + 1) % (int) ctx->staging.submitted.size();
        if (ctx->staging.submitted[slot]) {
            ctx->staging.events[slot].wait_and_throw();
        }
        char * stage = (char *) ctx->staging.data + slot * ctx->staging_slot_size;
        for (size_t i = 0; i < n; ++i) {
            memcpy(stage + i * size, src + (i0 + i) * stride_data, size);
        }
        ctx->staging.events[slot]    = stream->memcpy(dst + i0 * size, stage, n * size);
        ctx->staging.submitted[slot] = true;
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// Reads go through a pinned block, as a copy into pageable memory is slow, and the caller often hands over fresh
// memory, where the first write to each 4 KiB page takes a page fault. Each worker owns one slot and loops over the
// chunks: queue the device copy, touch the destination pages while it is in flight, wait, copy out. So the faults
// overlap the transfer and run on several threads. Returns false when the pinned block is not available.
static bool ggml_sycl_buffer_download_staged(ggml_backend_sycl_buffer_context * ctx, char * dst, const char * src,
                                             size_t size) {
    constexpr size_t min_size = 4*1024;
    constexpr size_t chunk    = 1*1024*1024;
    constexpr size_t n_max    = 4;
    constexpr size_t page     = 4096;
    if (size < min_size) {
        return false;
    }
    sycl::queue & q = *ctx->stream;
    if (ctx->download_staging == nullptr) {
        ctx->download_staging = (char *) sycl::malloc_host(n_max * chunk, q);
        if (ctx->download_staging == nullptr) {
            return false;
        }
    }
    if (size <= n_max * chunk) {
        // Fast single-shot pinned D2H without std::thread spawn overhead (up to 4 MiB)
        char * stage = ctx->download_staging;
        sycl::event ev = q.memcpy(stage, src, size);
        if (size >= 64*1024) {
            for (size_t j = 0; j < size; j += page) {
                ((volatile char *) dst)[j] = 0;
            }
        }
        ev.wait_and_throw();
        memcpy(dst, stage, size);
        return true;
    }
    const size_t n_chnk = (size + chunk - 1) / chunk;
    const size_t n_work = (size >= 4*chunk) ? std::min(n_max, n_chnk) : 1;

    std::atomic<size_t> next{ 0 };
    auto work = [&](size_t w) {
        char * stage = ctx->download_staging + w * chunk;
        for (size_t i = next++; i < n_chnk; i = next++) {
            const size_t off = i * chunk;
            const size_t n   = std::min(chunk, size - off);
            sycl::event  ev  = q.memcpy(stage, src + off, n);
            for (size_t j = 0; j < n; j += page) {
                ((volatile char *) dst)[off + j] = 0;
            }
            ev.wait_and_throw();
            memcpy(dst + off, stage, n);
        }
    };
    std::vector<std::thread> workers;
    for (size_t w = 1; w < n_work; ++w) {
        workers.emplace_back(work, w);
    }
    work(0);
    for (auto & t : workers) {
        t.join();
    }
    return true;
}

static void ggml_backend_sycl_buffer_get_tensor(ggml_backend_buffer_t buffer,
                                                const ggml_tensor *tensor,
                                                void *data, size_t offset,
                                                size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu\n", size, offset);
    ggml_backend_sycl_buffer_context * ctx = ( ggml_backend_sycl_buffer_context *)buffer->context;

    ggml_sycl_set_device(ctx->device);
    ggml_sycl_restore_layout(tensor);
    sycl::queue & stream = ctx->stream ? *ctx->stream : dpct::dev_mgr::instance().get_device(ctx->device).default_queue();

    // Direct DMA fast path when destination is already SYCL USM pinned host memory (e.g., common_ckpt_host / buf_output)
    if (size >= 4096 && sycl::get_pointer_type(data, stream.get_context()) == sycl::usm::alloc::host) {
        SYCL_CHECK(CHECK_TRY_ERROR(
            stream.memcpy(data, (const char *) tensor->data + offset, size).wait()));
        return;
    }

    if (!ggml_sycl_buffer_download_staged(ctx, (char *) data, (const char *) tensor->data + offset, size)) {
        SYCL_CHECK(CHECK_TRY_ERROR(
            stream.memcpy(data, (const char *)tensor->data + offset, size)
                .wait()));
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// Copy n_copies rows in one call. -sm tensor downloads split KV/state tensors this way; the generic fallback does one synchronous get_tensor per row.
static void ggml_backend_sycl_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const ggml_tensor * tensor,
                                                   void * data, size_t offset, size_t size,
                                                   size_t n_copies, size_t stride_tensor,
                                                   size_t stride_data) try {
    if (n_copies == 0 || size == 0) {
        return;
    }
    ggml_backend_sycl_buffer_context * ctx = (ggml_backend_sycl_buffer_context *) buffer->context;
    char * dst = (char *) data;
    ggml_sycl_set_device(ctx->device);

    constexpr size_t chunk = 1*1024*1024;
    constexpr size_t n_max = 4;
    sycl::queue & q = *ctx->stream;

    const bool strided_2d = (stride_tensor != size);
    const bool dst_is_usm_host = (n_copies * size >= 4096) &&
        (sycl::get_pointer_type(data, q.get_context()) == sycl::usm::alloc::host);
    if (!strided_2d && dst_is_usm_host && (stride_data == size || size >= 32 * 1024)) {
        const char * src = (const char *) tensor->data + offset;
        if (stride_data == size) {
            SYCL_CHECK(CHECK_TRY_ERROR(q.memcpy(dst, src, n_copies * size).wait()));
        } else {
            for (size_t i = 0; i < n_copies; ++i) {
                q.memcpy(dst + i * stride_data, src + i * size, size);
            }
            SYCL_CHECK(CHECK_TRY_ERROR(q.wait()));
        }
        return;
    }
    if (size > chunk || (strided_2d && (n_copies <= 1 || n_copies * size < 4096))) {
        for (size_t i = 0; i < n_copies; ++i) {
            ggml_backend_sycl_buffer_get_tensor(buffer, tensor, dst + i * stride_data, offset + i * stride_tensor, size);
        }
        return;
    }

    if (ctx->download_staging == nullptr) {
        ctx->download_staging = (char *) sycl::malloc_host(n_max * chunk, q);
    }
    char * dev_stage = strided_2d ? ggml_sycl_ensure_dev_staging_2d(ctx, 2 * chunk) : nullptr;
    if (ctx->download_staging == nullptr || (strided_2d && dev_stage == nullptr)) {
        for (size_t i = 0; i < n_copies; ++i) {
            ggml_backend_sycl_buffer_get_tensor(buffer, tensor, dst + i * stride_data, offset + i * stride_tensor, size);
        }
        return;
    }

    // Double-buffer pinned downloads (packing strided device rows first when stride_tensor != size)
    const char * src           = (const char *) tensor->data + offset;
    const size_t rows_per_slot = chunk / size;
    size_t       cur_i0        = 0;
    size_t       cur_n         = std::min(rows_per_slot, n_copies);
    int          cur_s         = 0;
    sycl::event  cur_ev;
    if (strided_2d) {
        ggml_sycl_pack_2d_device(q, dev_stage + cur_s * chunk, src + cur_i0 * stride_tensor, cur_n, size, stride_tensor);
        cur_ev = q.memcpy(ctx->download_staging + cur_s * chunk, dev_stage + cur_s * chunk, cur_n * size);
    } else {
        cur_ev = q.memcpy(ctx->download_staging + cur_s * chunk, src + cur_i0 * size, cur_n * size);
    }

    while (cur_i0 < n_copies) {
        const size_t next_i0  = cur_i0 + cur_n;
        const bool   has_next = next_i0 < n_copies;
        const size_t next_n   = has_next ? std::min(rows_per_slot, n_copies - next_i0) : 0;
        const int    next_s   = cur_s ^ 1;
        sycl::event  next_ev;
        if (has_next) {
            if (strided_2d) {
                ggml_sycl_pack_2d_device(q, dev_stage + next_s * chunk, src + next_i0 * stride_tensor, next_n, size, stride_tensor);
                next_ev = q.memcpy(ctx->download_staging + next_s * chunk, dev_stage + next_s * chunk, next_n * size);
            } else {
                next_ev = q.memcpy(ctx->download_staging + next_s * chunk, src + next_i0 * size, next_n * size);
            }
        }
        // Pre-fault destination pages inside our own row slice [0..size) while DMA is in flight
        if (!dst_is_usm_host && cur_n * size >= 64 * 1024) {
            constexpr size_t page = 4096;
            if (stride_data == size) {
                for (size_t off = 0; off < cur_n * size; off += page) {
                    ((volatile char *) dst)[cur_i0 * stride_data + off] = 0;
                }
            } else {
                const size_t step = std::max<size_t>(1, page / stride_data);
                for (size_t i = 0; i < cur_n; i += step) {
                    ((volatile char *) dst)[(cur_i0 + i) * stride_data] = 0;
                }
            }
        }
        cur_ev.wait_and_throw();
        const char * stage = ctx->download_staging + cur_s * chunk;
        if (stride_data == size) {
            memcpy(dst + cur_i0 * stride_data, stage, cur_n * size);
        } else {
            for (size_t i = 0; i < cur_n; ++i) {
                memcpy(dst + (cur_i0 + i) * stride_data, stage + i * size, size);
            }
        }
        cur_i0 = next_i0;
        cur_n  = next_n;
        cur_s  = next_s;
        cur_ev = next_ev;
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
static bool ggml_sycl_is_l0_discrete_gpu(int device) {
    return ggml_sycl_info().devices[device].l0_discrete_gpu;
}
#endif

static void memcpy_host_forward(sycl::queue &q_dst, sycl::queue &q_src, void *ptr_dst,
                         const void *ptr_src, size_t size) {
    char *host_buf = (char *)malloc(size);
    if (host_buf == nullptr) {
        GGML_LOG_ERROR("%s: can't allocate %zu Bytes of memory for host staging\n", __func__, size);
        GGML_ABORT("fatal error");
    }
    q_src.memcpy(host_buf, (const char *)ptr_src, size).wait();
    q_dst.memcpy((char *)ptr_dst, host_buf, size).wait();
    free(host_buf);
}

static void dev2dev_memcpy(int device_dst, sycl::queue &q_dst, int device_src, sycl::queue &q_src, void *ptr_dst,
                    const void *ptr_src, size_t size) {

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
    if (g_ggml_sycl_dev2dev_memcpy == DEV2DEV_MEMCPY_L0) {
        // Use Level Zero direct copy for dGPU-to-dGPU transfers.
        const bool l0_copy_supported =
            ggml_sycl_is_l0_discrete_gpu(device_dst) && ggml_sycl_is_l0_discrete_gpu(device_src);
        if (g_ggml_sycl_use_level_zero_api && l0_copy_supported) {
            auto ze_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q_dst.get_context());
            auto ze_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q_dst.get_device());
            ze_command_queue_desc_t cq_desc = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, nullptr, 0, 0,
                                            0, ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS, ZE_COMMAND_QUEUE_PRIORITY_NORMAL};
            ze_command_list_handle_t cl;
            ze_result_t r = zeCommandListCreateImmediate(ze_ctx, ze_dev, &cq_desc, &cl);
            if (r == ZE_RESULT_SUCCESS) {
                GGML_SYCL_DEBUG("[SYCL] dev2dev memcpy by L0\n");
                r = zeCommandListAppendMemoryCopy(cl, ptr_dst, ptr_src, size, nullptr, 0, nullptr);
                zeCommandListDestroy(cl);
                if (r == ZE_RESULT_SUCCESS) {
                    return;
                }
            }
        }
    }
#endif

    if (g_ggml_sycl_dev2dev_memcpy == DEV2DEV_MEMCPY_SYCL) {
        if (q_dst.get_device().ext_oneapi_can_access_peer(q_src.get_device(),
                                                          sycl::ext::oneapi::peer_access::access_supported)) {
            GGML_SYCL_DEBUG("[SYCL] dev2dev memcpy by SYCL\n");
            q_dst.get_device().ext_oneapi_enable_peer_access(q_src.get_device());
            SYCL_CHECK(CHECK_TRY_ERROR(q_dst.memcpy(ptr_dst, ptr_src, size).wait()));
            return;
        }
    }

    // Host-staged copy
    if(g_ggml_sycl_dev2dev_memcpy == DEV2DEV_MEMCPY_FORWARD) {
        GGML_SYCL_DEBUG("[SYCL] dev2dev memcpy by host forward for setting GGML_SYCL_DEV2DEV_MEMCPY=2\n");
    } else {
        GGML_SYCL_DEBUG("[SYCL] dev2dev memcpy by host forward for SYCL/L0 fallback\n");
    }
    memcpy_host_forward(q_dst, q_src, ptr_dst, ptr_src, size);
}

static bool
ggml_backend_sycl_buffer_cpy_tensor(ggml_backend_buffer_t buffer,
                                    const ggml_tensor *src,
                                    ggml_tensor *dst) try {
    bool is_cpy_supported = ggml_backend_buffer_is_sycl(src->buffer);
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": dst", dst).c_str());
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(" src", src).c_str());
    GGML_SYCL_DEBUG(" is_cpy_supported=%d\n", is_cpy_supported);
    if (is_cpy_supported) {
        ggml_backend_sycl_buffer_context * src_ctx = (ggml_backend_sycl_buffer_context *)src->buffer->context;
        ggml_backend_sycl_buffer_context * dst_ctx = (ggml_backend_sycl_buffer_context *)dst->buffer->context;

        ggml_sycl_set_device(src_ctx->device);
        /*
        DPCT1009:198: SYCL uses exceptions to report errors and does not use the
        error codes. The original code was commented out and a warning string
        was inserted. You need to rewrite this code.
        */
        SYCL_CHECK(CHECK_TRY_ERROR(
            dpct::dev_mgr::instance().get_device(src_ctx->device).queues_wait_and_throw()));
        ggml_sycl_set_device(dst_ctx->device);
        /*
        DPCT1009:199: SYCL uses exceptions to report errors and does not use the
        error codes. The original code was commented out and a warning string
        was inserted. You need to rewrite this code.
        */
        SYCL_CHECK(CHECK_TRY_ERROR(
            dpct::dev_mgr::instance().get_device(dst_ctx->device).queues_wait_and_throw()));
        /*
        DPCT1009:200: SYCL uses exceptions to report errors and does not use the
        error codes. The original code was commented out and a warning string
        was inserted. You need to rewrite this code.
        */

        queue_ptr stream_dst = dst_ctx->stream;
        queue_ptr stream_src = src_ctx->stream;
        size_t size = ggml_nbytes(src);

        if (dst_ctx->device == src_ctx->device) {
            const int rc = ggml_sycl_moe_cache_cpy_reordered(src, dst, stream_dst);
            if (rc == 1) {
                SYCL_CHECK(CHECK_TRY_ERROR(stream_dst->wait()));
                return true;
            }
            if (rc < 0) {
                return false;
            }
            // dev2dev_memcpy is for two devices, its Level Zero path can hang on a copy within one device
            SYCL_CHECK(CHECK_TRY_ERROR(stream_dst->memcpy(dst->data, src->data, size).wait()));
            return true;
        }

        //todo. it's dirty solutino to walkaroud known issue:device2device cross GPUs.
        dev2dev_memcpy(dst_ctx->device, *stream_dst, src_ctx->device, *stream_src, dst->data, src->data, size);

//todo, it's known issue：error in device2device cross GPUs. reused when the issue is fixed. DON"T remove
#if 0
        SYCL_CHECK(CHECK_TRY_ERROR((*stream).memcpy(
            (char *)dst->data, (const char *)src->data, size).wait()));

        /*
        DPCT1009:201: SYCL uses exceptions to report errors and does not use the
        error codes. The original code was commented out and a warning string
        was inserted. You need to rewrite this code.
        */
        SYCL_CHECK(CHECK_TRY_ERROR(
            dpct::dev_mgr::instance().get_device(dst_ctx->device).queues_wait_and_throw()));
#endif
        return true;
    }
    return false;
    GGML_UNUSED(buffer);
} catch (const sycl::exception & exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
}

static void ggml_backend_sycl_buffer_clear(ggml_backend_buffer_t buffer,
                                           uint8_t value) try {
    GGML_SYCL_DEBUG("[SYCL] call %s: size=%zu\n", __func__, buffer->size);
    ggml_backend_sycl_buffer_context * ctx = (ggml_backend_sycl_buffer_context *) buffer->context;

    ggml_sycl_set_device(ctx->device);
    queue_ptr stream = ctx->stream;
    SYCL_CHECK(
        CHECK_TRY_ERROR(dpct::get_current_device().queues_wait_and_throw()));

    constexpr size_t MAX_CHUNK = 2ULL << 30;  // 2 GiB
    for (size_t off = 0; off < buffer->size; off += MAX_CHUNK) {
        size_t chunk = std::min(buffer->size - off, MAX_CHUNK);
        SYCL_CHECK(CHECK_TRY_ERROR(
            (*stream)
                .memset(static_cast<char*>(ctx->dev_ptr) + off, value, chunk)
                .wait()
        ));
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_backend_sycl_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value,
                                                   size_t offset, size_t size) {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu value=%u\n", size, offset, value);
    ggml_backend_sycl_buffer_context * ctx = (ggml_backend_sycl_buffer_context *) buffer->context;
    SYCL_CHECK(ggml_sycl_set_device(ctx->device));
    auto stream = &(dpct::dev_mgr::instance().get_device(ctx->device).default_queue());
    if (size == 0) {
        return;  // Nothing to do
    }
    if (tensor->data == nullptr) {
        GGML_ABORT("Error: Tensor data pointer is null.\n");
    }
    void * target_ptr = static_cast<char *>(tensor->data) + offset;
    SYCL_CHECK(CHECK_TRY_ERROR((*stream).memset(target_ptr, value, size)));
    SYCL_CHECK(CHECK_TRY_ERROR((*stream).wait()));
}

static const ggml_backend_buffer_i ggml_backend_sycl_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_sycl_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_sycl_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_sycl_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_sycl_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_sycl_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_sycl_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_sycl_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_sycl_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_sycl_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_sycl_buffer_clear,
    // no reset: only compute buffers are reset and they hold no tensor extras.
    // a reset hook also stops graph reuse in shared compute buffers
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

// sycl buffer type
struct ggml_backend_sycl_buffer_type_context {
    int device;
    std::string name;

    // each buffer type has its own stream
    queue_ptr stream = nullptr;
};

static const char * ggml_backend_sycl_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_sycl_buffer_type_context * ctx = (ggml_backend_sycl_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool check_usm_system(int device, size_t size) {
    bool use_usm_system = g_ggml_sycl_usm_system && size >= ((size_t)4 * MEM_SIZE_1G);

    if (use_usm_system && !ggml_sycl_info().devices[device].usm_system_support) {
        GGML_LOG_INFO("Device does not support USM system allocations\n");
        use_usm_system = false;
    }

    return use_usm_system;
}

inline void * aligned_malloc_host(size_t alignment, size_t size) {
#ifdef _WIN32
    return _aligned_malloc(size, alignment);
#else
    return aligned_alloc(alignment, size);
#endif
}

static ggml_backend_buffer_t
ggml_backend_sycl_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft,
                                           size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s: size=%zu\n", __func__, size);
    ggml_check_sycl();

    ggml_backend_sycl_buffer_type_context * buft_ctx = (ggml_backend_sycl_buffer_type_context *)buft->context;
    ggml_sycl_set_device(buft_ctx->device);
    const queue_ptr stream = buft_ctx->stream;
    size = std::max(size, (size_t)1); // syclMalloc returns null for size 0
    /*
    Alignment below ensures best performance. While in theory it could lead to
    wasting memory, this is acceptable because in practice only few buffers are
    allocated and even less exceed the minimum size accepted here for USM system
    allocations.
     */
    size_t alignment = MEM_SIZE_2M;
    size_t aligned_size = ((size + alignment - 1) / alignment) * alignment;
    bool use_usm_system = check_usm_system(buft_ctx->device, aligned_size);

    void * dev_ptr;
    if (use_usm_system) {
        GGML_SYCL_DEBUG("[SYCL] allocating %zu Bytes with USM system\n", size);
        dev_ptr = (void *)aligned_malloc_host(alignment, aligned_size);
        if (!dev_ptr) {
            GGML_LOG_ERROR("%s: can't allocate %zu Bytes of memory on host\n", __func__, size);
            return nullptr;
        }
    } else {
        SYCL_CHECK(CHECK_TRY_ERROR(dev_ptr = (void *)ggml_sycl_malloc_device(size, *stream, GGML_SYCL_MEM_BUFFER)));
        if (!dev_ptr) {
          GGML_LOG_ERROR("%s: can't allocate %zu Bytes of memory on device\n", __func__, size);
          return nullptr;
        }
    }
    ggml_backend_sycl_buffer_context * ctx = new  ggml_backend_sycl_buffer_context(buft_ctx->device, dev_ptr, buft_ctx->stream, use_usm_system);
    return ggml_backend_buffer_init(buft, ggml_backend_sycl_buffer_interface, ctx, size);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static size_t ggml_backend_sycl_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return SYCL_BUFFER_ALIGNMENT;
    GGML_UNUSED(buft);
}

static bool is_bmg_g31_arch(int device) {
    return ggml_sycl_info().devices[device].hw_info.arch == gpu_arch::intel_gpu_bmg_g31;
}

static size_t ggml_backend_sycl_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    ggml_backend_sycl_buffer_type_context * ctx = (ggml_backend_sycl_buffer_type_context *)buft->context;
    int device = ctx->device;
    // use the buft device, the current device may differ on multi-GPU systems
    size_t max_alloc_size = dpct::get_device(device).get_max_mem_alloc_size();
    if (g_ggml_sycl_host_pinned_mem_2g) {
        return std::min(max_alloc_size, (size_t) 2LL*1024*1024*1024);
    } else {
        if(is_bmg_g31_arch(device)) {
            //Todo, it's workaround for BMG-G31, which has a known issue with large allocations.
            //The max alloc size is reduced to 60% of the reported max alloc size.
            //remove it after https://github.com/intel/compute-runtime/issues/998 is fixed.
            max_alloc_size = max_alloc_size*0.6;
        }
        return max_alloc_size;

    }
    GGML_UNUSED(buft);
}

static size_t ggml_backend_sycl_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    // Reserve the additional scratch so it's visible to the graph allocator
    const int dev = buft && buft->context
        ? ((ggml_backend_sycl_buffer_type_context *) buft->context)->device
        : -1;
    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_sycl_flash_attn_ext_get_alloc_size(dev, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;

    GGML_UNUSED(buft);
}

static const ggml_backend_buffer_type_i ggml_backend_sycl_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_sycl_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_sycl_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_sycl_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_sycl_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_sycl_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_sycl_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);


    auto dev_count = ggml_backend_sycl_get_device_count();

    if (device>=dev_count or device<0) {
        GGML_LOG_ERROR("ggml_backend_sycl_buffer_type error: device_index:%d is out of range [0, %d], miss to call ggml_backend_sycl_set_single_device()\n",
            device, dev_count-1);
        GGML_ASSERT(device<dev_count);
    }
    static struct ggml_backend_buffer_type ggml_backend_sycl_buffer_types[GGML_SYCL_MAX_DEVICES];

    static bool ggml_backend_sycl_buffer_type_initialized = false;

    if (!ggml_backend_sycl_buffer_type_initialized) {
        for (int i = 0; i < dev_count; i++) {
            auto & device_i = dpct::dev_mgr::instance().get_device(i);
            queue_ptr stream = &(device_i.default_queue());
            ggml_backend_sycl_buffer_types[i] = {
                /* .iface    = */ ggml_backend_sycl_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_sycl_reg(), i),
                /* .context  = */ new ggml_backend_sycl_buffer_type_context{i, GGML_SYCL_NAME + std::to_string(i), stream},
            };
        }
        ggml_backend_sycl_buffer_type_initialized = true;
    }
    return &ggml_backend_sycl_buffer_types[device];
}

static ggml_backend_buffer_type_t ggml_backend_sycl_buffer_type(ggml_backend_sycl_context * ctx) {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_buffer_type\n");

    int device = ctx->device;
    if (device>=ggml_sycl_info().device_count or device<0) {
        GGML_LOG_ERROR("ggml_backend_sycl_buffer_type error: device_index:%d is out of range [0, %d], miss to call ggml_backend_sycl_set_single_device()\n",
            device, ggml_sycl_info().device_count-1);
        GGML_ASSERT(device<ggml_sycl_info().device_count);
    }
    static struct ggml_backend_buffer_type ggml_backend_sycl_buffer_types[GGML_SYCL_MAX_DEVICES];

    static bool ggml_backend_sycl_buffer_type_initialized = false;

    if (!ggml_backend_sycl_buffer_type_initialized) {
        for (int i = 0; i < ggml_sycl_info().device_count; i++) {
            ggml_backend_sycl_buffer_types[i] = {
                /* .iface    = */ ggml_backend_sycl_buffer_type_interface,
                /* .device   = */ nullptr,
                /* .context  = */ new ggml_backend_sycl_buffer_type_context{i, GGML_SYCL_NAME + std::to_string(i), ctx->stream(i, 0)},
            };
        }
        ggml_backend_sycl_buffer_type_initialized = true;
    }
    return &ggml_backend_sycl_buffer_types[device];
}

// sycl split buffer

static int64_t get_row_rounding(ggml_type type, const std::array<float, GGML_SYCL_MAX_DEVICES> & tensor_split) {
    int64_t min_compute_capability = INT_MAX;
    int64_t max_compute_capability = INT_MIN;
    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        if (tensor_split[i] < (i + 1 < ggml_sycl_info().device_count ? tensor_split[i + 1] : 1.0f)) {
            if (min_compute_capability > ggml_sycl_info().devices[i].cc) {
                min_compute_capability = ggml_sycl_info().devices[i].cc;
            }
            if (max_compute_capability < ggml_sycl_info().devices[i].cc) {
                max_compute_capability = ggml_sycl_info().devices[i].cc;
            }
        }
    }

    switch(type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
            return max_compute_capability >= VER_GEN9 ? 128 : 64;
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            return 64;
        case GGML_TYPE_F16:
        case GGML_TYPE_F32:
            return 1;
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
            return max_compute_capability >= VER_GEN9 ? 128 : 64;
        case GGML_TYPE_IQ3_S:
            return max_compute_capability >= VER_GEN9 ? 128 : 64;
        case GGML_TYPE_Q6_K:
            return 64;
        default:
            GGML_ABORT("fatal error");
    }
}

static void get_row_split(int64_t * row_low, int64_t * row_high, const ggml_tensor * tensor, const std::array<float, GGML_SYCL_MAX_DEVICES> & tensor_split, int id) {
    const int64_t nrows = ggml_nrows(tensor);
    const int64_t rounding = get_row_rounding(tensor->type, tensor_split);

    *row_low = id == 0 ? 0 : nrows*tensor_split[id];
    *row_low -= *row_low % rounding;
    if (id == ggml_sycl_info().device_count - 1) {
        *row_high = nrows;
    } else {
        *row_high = nrows*tensor_split[id + 1];
        *row_high -= *row_high % rounding;
    }
}

static size_t ggml_nbytes_split(const struct ggml_tensor * tensor, int nrows_split) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return nrows_split*ggml_row_size(tensor->type, tensor->ne[0]);
}

struct ggml_backend_sycl_split_buffer_type_context {
    std::array<float, GGML_SYCL_MAX_DEVICES> tensor_split;
};

struct ggml_backend_sycl_split_buffer_context {
    ~ggml_backend_sycl_split_buffer_context() try {
        for (ggml_tensor_extra_gpu * extra : tensor_extras) {
            release_extra_gpu(extra, streams);
        }
    }
    catch (sycl::exception const &exc) {
      std::cerr << exc.what() << "Exception caught at file:" << __FILE__
                << ", line:" << __LINE__ << std::endl;
      std::exit(1);
    }

    std::vector<ggml_tensor_extra_gpu *> tensor_extras;
    std::vector<queue_ptr> streams;
};

static void ggml_backend_sycl_split_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_sycl_split_buffer_context * ctx = (ggml_backend_sycl_split_buffer_context *)buffer->context;
    delete ctx;
}

static void * ggml_backend_sycl_split_buffer_get_base(ggml_backend_buffer_t buffer) {
    // the pointers are stored in the tensor extras, this is just a dummy address and never dereferenced
    return (void *)0x1000;

    GGML_UNUSED(buffer);
}

static enum ggml_status
ggml_backend_sycl_split_buffer_init_tensor(ggml_backend_buffer_t buffer,
                                           ggml_tensor *tensor) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor, "\n").c_str());
    GGML_ASSERT(tensor->view_src == nullptr); // views of split tensors are not supported

    ggml_backend_sycl_split_buffer_context * ctx = (ggml_backend_sycl_split_buffer_context *)buffer->context;
    ggml_backend_sycl_split_buffer_type_context * buft_ctx = (ggml_backend_sycl_split_buffer_type_context *)buffer->buft->context;

    const int64_t ne0 = tensor->ne[0];

    ggml_tensor_extra_gpu * extra = new ggml_tensor_extra_gpu{};

    ctx->tensor_extras.push_back(extra);
    // consumers index the queues by device id, so size the vector once with one queue per device
    if (ctx->streams.empty()) {
        for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
            ctx->streams.push_back(&(dpct::get_device(i).default_queue()));
        }
    }

    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, buft_ctx->tensor_split, i);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        size_t size = ggml_nbytes_split(tensor, nrows_split);
        const size_t original_size = size;

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }

        ggml_sycl_set_device(i);
        const queue_ptr stream = ctx->streams[i];
        char * buf;
        SYCL_CHECK(CHECK_TRY_ERROR(buf = (char *)ggml_sycl_malloc_device(size, *stream, GGML_SYCL_MEM_BUFFER)));
        if (!buf) {
            char err_buf[1024];
            snprintf(err_buf, 1023, "%s: can't allocate %zu Bytes of memory on device\n", __func__, size);
            throw std::runtime_error(err_buf);
        }
        // set padding to 0 to avoid possible NaN values
        if (size > original_size) {
            /*
            DPCT1009:209: SYCL uses exceptions to report errors and does not use
            the error codes. The original code was commented out and a warning
            string was inserted. You need to rewrite this code.
            */
            SYCL_CHECK(CHECK_TRY_ERROR(
                (*stream)
                    .memset(buf + original_size, 0, size - original_size)
                    .wait()));
        }

        extra->data_device[i] = buf;

        for (int64_t is = 0; is < GGML_SYCL_MAX_STREAMS; ++is) {
            /*
            DPCT1009:210: SYCL uses exceptions to report errors and does not use
            the error codes. The original code was commented out and a warning
            string was inserted. You need to rewrite this code.
            */
            SYCL_CHECK(
                CHECK_TRY_ERROR(extra->events[i][is] = new sycl::event()));
        }
    }
    tensor->extra = extra;
    return GGML_STATUS_SUCCESS;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void
ggml_backend_sycl_split_buffer_set_tensor(ggml_backend_buffer_t buffer,
                                          ggml_tensor *tensor, const void *data,
                                          size_t offset, size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu\n", size, offset);
    // split tensors must always be set in their entirety at once
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(size == ggml_nbytes(tensor));

    ggml_backend_sycl_split_buffer_context * ctx = (ggml_backend_sycl_split_buffer_context *)buffer->context;
    ggml_backend_sycl_split_buffer_type_context * buft_ctx = (ggml_backend_sycl_split_buffer_type_context *)buffer->buft->context;

    const int64_t ne0 = tensor->ne[0];
    const size_t nb1 = tensor->nb[1];
    ggml_tensor_extra_gpu * extra = (ggml_tensor_extra_gpu *)tensor->extra;

    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, buft_ctx->tensor_split, i);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        const size_t offset_split = row_low*nb1;
        size_t size = ggml_nbytes_split(tensor, nrows_split);
        const size_t original_size = size;

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }

        const char * buf_host = (const char *)data + offset_split;
        /*
        DPCT1009:211: SYCL uses exceptions to report errors and does not use the
        error codes. The original code was commented out and a warning string
        was inserted. You need to rewrite this code.
        */
        ggml_sycl_set_device(i);
        const queue_ptr stream = ctx->streams[i];
        SYCL_CHECK(CHECK_TRY_ERROR(
            (*stream)
                .memcpy(extra->data_device[i], buf_host, original_size)
                .wait()));
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void
ggml_backend_sycl_split_buffer_get_tensor(ggml_backend_buffer_t buffer,
                                          const ggml_tensor *tensor, void *data,
                                          size_t offset, size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu\n", size, offset);
    // split tensors must always be set in their entirety at once
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(size == ggml_nbytes(tensor));

    ggml_backend_sycl_split_buffer_context * ctx = (ggml_backend_sycl_split_buffer_context *)buffer->context;
    ggml_backend_sycl_split_buffer_type_context * buft_ctx = (ggml_backend_sycl_split_buffer_type_context *)buffer->buft->context;

    const int64_t ne0 = tensor->ne[0];
    const size_t nb1 = tensor->nb[1];
    ggml_tensor_extra_gpu * extra = (ggml_tensor_extra_gpu *)tensor->extra;

    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, buft_ctx->tensor_split, i);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        const size_t offset_split = row_low*nb1;
        size_t size = ggml_nbytes_split(tensor, nrows_split);
        const size_t original_size = size;

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }

        char * buf_host = (char *)data + offset_split;
        /*
        DPCT1009:212: SYCL uses exceptions to report errors and does not use the
        error codes. The original code was commented out and a warning string
        was inserted. You need to rewrite this code.
        */
        ggml_sycl_set_device(i);
        const queue_ptr stream = ctx->streams[i];
        SYCL_CHECK(CHECK_TRY_ERROR(
            (*stream)
                .memcpy(buf_host, extra->data_device[i], original_size)
                .wait()));
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_backend_sycl_split_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_UNUSED(buffer);
    GGML_UNUSED(value);
}

static struct ggml_backend_buffer_i ggml_backend_sycl_split_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_sycl_split_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_sycl_split_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_sycl_split_buffer_init_tensor,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ ggml_backend_sycl_split_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_sycl_split_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_sycl_split_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

// sycl split buffer type

static const char * ggml_backend_sycl_split_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return GGML_SYCL_NAME "_Split";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buffer_is_sycl_split(ggml_backend_buffer_t buffer) {
   return buffer->buft->iface.get_name == ggml_backend_sycl_split_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_sycl_split_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    // since we don't know the exact split after rounding, we cannot allocate the device buffers at this point
    // instead, we allocate them for each tensor separately in init_tensor
    // however, the size still represents the maximum cumulative size of all the device buffers after the tensors are allocated,
    // as returned by get_alloc_size. this limit is enforced during tensor allocation by ggml-alloc, so it must be correct.
    ggml_backend_sycl_split_buffer_context * ctx = new ggml_backend_sycl_split_buffer_context();

    return ggml_backend_buffer_init(buft, ggml_backend_sycl_split_buffer_interface, ctx, size);
}

static size_t ggml_backend_sycl_split_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return SYCL_BUFFER_ALIGNMENT;
    GGML_UNUSED(buft);
}

static size_t ggml_backend_sycl_split_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_sycl_split_buffer_type_context * ctx = (ggml_backend_sycl_split_buffer_type_context *)buft->context;

    size_t total_size = 0;

    const int64_t ne0 = tensor->ne[0];

    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, ctx->tensor_split, i);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        total_size += ggml_nbytes_split(tensor, nrows_split);

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            total_size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return total_size;
}

static bool ggml_backend_sycl_split_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return false;

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_i ggml_backend_sycl_split_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_sycl_split_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_sycl_split_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_sycl_split_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size      = */ ggml_backend_sycl_split_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ ggml_backend_sycl_split_buffer_type_is_host,
};

ggml_backend_buffer_type_t ggml_backend_sycl_split_buffer_type(int main_device, const float * tensor_split) {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_split_buffer_type\n");

    GGML_UNUSED(main_device);

    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    ggml_check_sycl();
    // FIXME: this is not thread safe
    static std::map<std::array<float, GGML_SYCL_MAX_DEVICES>, struct ggml_backend_buffer_type> buft_map;

    std::array<float, GGML_SYCL_MAX_DEVICES> tensor_split_arr = {};

    bool all_zero = tensor_split == nullptr || std::all_of(tensor_split, tensor_split + GGML_SYCL_MAX_DEVICES, [](float x) { return x == 0.0f; });
    if (all_zero) {
        tensor_split_arr = ggml_sycl_info().default_tensor_split;
    } else {
        float split_sum = 0.0f;
        for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
            tensor_split_arr[i] = split_sum;
            split_sum += tensor_split[i];
        }
        for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
            tensor_split_arr[i] /= split_sum;
        }
    }

    auto it = buft_map.find(tensor_split_arr);
    if (it != buft_map.end()) {
        return &it->second;
    }

    struct ggml_backend_buffer_type buft {
        /* .iface   = */ ggml_backend_sycl_split_buffer_type_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_sycl_reg(), 0),
        /* .context = */ new ggml_backend_sycl_split_buffer_type_context{tensor_split_arr},
    };

    auto result = buft_map.emplace(tensor_split_arr, buft);
    return &result.first->second;
}

// host buffer type

struct ggml_backend_sycl_device_context {
    int device;
    std::string name;
    std::string description;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_sycl_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_SYCL_NAME "_Host";

    GGML_UNUSED(buft);
}

static int ggml_backend_sycl_host_buffer_type_device(ggml_backend_buffer_type_t buft) {
    return static_cast<const ggml_backend_sycl_device_context *>(buft->device->context)->device;
}

//host pinned memory
static void * ggml_backend_sycl_host_malloc(int device, size_t size) {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_host_malloc of size %.2f MiB on device %d\n", size / 1024.0 / 1024.0, device);
    void * ptr = nullptr;
    try {
        ggml_check_sycl();
        // USM host memory is page-locked and device-accessible by construction
        auto & q = dpct::dev_mgr::instance().get_device(device).default_queue();
        ptr = sycl::malloc_host(size, q, sycl::property_list{});
    } catch (...) {
        ptr = nullptr;
    }
    if (ptr == nullptr) {
        GGML_LOG_WARN("%s: failed to allocate %.2f MiB of pinned memory\n", __func__,
                size / 1024.0 / 1024.0);
    }

    return ptr;
}

static void ggml_backend_sycl_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    if (buffer->context == nullptr) {
        return;
    }
    if (g_ggml_sycl_enable_host_pinned_mem) {
        const int device = ggml_backend_sycl_host_buffer_type_device(buffer->buft);
        auto & q = dpct::dev_mgr::instance().get_device(device).default_queue();
        SYCL_CHECK(CHECK_TRY_ERROR(sycl::free(buffer->context, q)));
    } else {
        free_aligned_mem_host((void *) buffer->context);
    }
}

static ggml_backend_buffer_t ggml_backend_sycl_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = g_ggml_sycl_enable_host_pinned_mem ?
                     ggml_backend_sycl_host_malloc(ggml_backend_sycl_host_buffer_type_device(buft), size) :
                     aligned_malloc_host(TENSOR_ALIGNMENT, size);
    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    // FIXME: this is a hack to avoid having to implement a new buffer type
    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_sycl_host_buffer_free_buffer;

    return buffer;
}

static size_t ggml_backend_sycl_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {

    if (g_ggml_sycl_enable_host_pinned_mem) {
        const int device = ggml_backend_sycl_host_buffer_type_device(buft);
        size_t max_alloc_size = dpct::dev_mgr::instance().get_device(device).get_max_mem_alloc_size();
        if (g_ggml_sycl_host_pinned_mem_2g) {
            return std::min(max_alloc_size, (size_t) 2LL*1024*1024*1024);
        } else {
            return max_alloc_size;
        }
    } else {
        return SIZE_MAX;
    }
}

static ggml_backend_buffer_type_t ggml_backend_sycl_host_buffer_type_for_device(int device) {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_host_buffer_type_for_device on device %d\n", device);

    // the vector is never resized after this, so the returned pointers stay valid
    static std::vector<ggml_backend_buffer_type> buffer_types_host = [] {
        std::vector<ggml_backend_buffer_type> bufts(ggml_backend_sycl_get_device_count());
        for (size_t i = 0; i < bufts.size(); i++) {
            bufts[i] = {
                /* .iface    = */ {
                    /* .get_name            = */ ggml_backend_sycl_host_buffer_type_name,
                    /* .alloc_buffer        = */ ggml_backend_sycl_host_buffer_type_alloc_buffer,
                    /* .alloc_buffer_n      = */ NULL,
                    /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
                    /* .get_max_size        = */ ggml_backend_sycl_host_buffer_type_get_max_size,
                    /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
                    /* .get_alloc_size_n    = */ NULL,
                    /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
                },
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_sycl_reg(), i),
                /* .context  = */ nullptr,
            };
        }
        return bufts;
    }();

    GGML_ASSERT(device >= 0 && device < (int) buffer_types_host.size());

    // Share one canonical host buffer type across all Level Zero devices on the same backend
    // so multi-GPU Meta() devices recognize a common pinned host buffer type (e.g., for buf_output).
    if (dpct::dev_mgr::instance().get_device(device).get_backend() == sycl::backend::ext_oneapi_level_zero) {
        static const int first_l0_dev = [] {
            const int n = ggml_backend_sycl_get_device_count();
            for (int i = 0; i < n; ++i) {
                if (dpct::dev_mgr::instance().get_device(i).get_backend() == sycl::backend::ext_oneapi_level_zero) {
                    return i;
                }
            }
            return 0;
        }();
        return &buffer_types_host[first_l0_dev];
    }

    return &buffer_types_host[device];
}

// TODO: this function is unused and is a temporary hack to avoid breaking changes
ggml_backend_buffer_type_t ggml_backend_sycl_host_buffer_type() {
    return ggml_backend_sycl_host_buffer_type_for_device(0);
}

// buffer pool for sycl (legacy)
struct ggml_sycl_pool_leg : public ggml_sycl_pool {
    static const int MAX_SYCL_BUFFERS = 256;

    int device;
    queue_ptr qptr;
    struct ggml_sycl_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_sycl_buffer buffer_pool[MAX_SYCL_BUFFERS] = {};
    size_t pool_size = 0;

    explicit ggml_sycl_pool_leg(queue_ptr qptr_, int device_) : device(device_), qptr(qptr_) {}

    ~ggml_sycl_pool_leg() {
#ifdef DEBUG_SYCL_POOL
        int    n_cached    = 0;
        size_t bytes_cached = 0;
        for (int i = 0; i < MAX_SYCL_BUFFERS; ++i) {
            if (buffer_pool[i].ptr != nullptr) {
                ++n_cached;
                bytes_cached += buffer_pool[i].size;
            }
        }
        GGML_LOG_INFO("%s: %d buffers, cached = %.2f MiB\n", __func__,
                      n_cached, bytes_cached / 1024.0 / 1024.0);
        const auto slots = format_slots_in_alloc_order();
        if (!slots.empty()) {
            GGML_LOG_INFO("%s: slots MiB: %s\n", __func__, slots.c_str());
        }
#endif

        for (int i = 0; i < MAX_SYCL_BUFFERS; ++i) {
            ggml_sycl_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_free_device(b.ptr, *qptr)));
                pool_size -= b.size;
            }
        }
        GGML_ASSERT(pool_size == 0);
    }

#ifdef DEBUG_SYCL_POOL
    std::string format_slots_in_alloc_order() const {
        std::string line;
        char buf[32];
        bool first = true;
        for (int i = 0; i < MAX_SYCL_BUFFERS; ++i) {
            if (buffer_pool[i].ptr == nullptr) {
                continue;
            }
            if (!first) {
                line += '/';
            }
            first = false;
            snprintf(buf, sizeof(buf), "%.2f", buffer_pool[i].size / 1024.0 / 1024.0);
            line += buf;
        }
        return line;
    }
#endif

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_sycl_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_SYCL_BUFFERS; ++i) {
            ggml_sycl_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_sycl_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_sycl_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);

        SYCL_CHECK(CHECK_TRY_ERROR(ptr = (void *)ggml_sycl_malloc_device(look_ahead_size, *qptr, GGML_SYCL_MEM_POOL_LEG)));
        if (!ptr) {
            GGML_LOG_ERROR("%s: can't allocate %zu Bytes of memory on device/GPU\n", __func__, look_ahead_size);
            return nullptr;
        }

        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;

#ifdef DEBUG_SYCL_MALLOC
        GGML_LOG_DEBUG("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, id, nnz,
                (uint32_t)(max_size/1024/1024), (uint32_t)(g_sycl_pool_size[id]/1024/1024), (uint32_t)(size/1024/1024));
#endif

        // GGML_SYCL_DEBUG("ggml_sycl_pool_malloc_leg look_ahead_size=%zu, return %p\n", look_ahead_size, ptr);
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_SYCL_BUFFERS; ++i) {
            ggml_sycl_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_WARN("WARNING: sycl buffer pool full, increase MAX_sycl_BUFFERS\n");
        SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_free_device(ptr, *qptr)));
        pool_size -= size;
    }
};

// pool with virtual memory management
#if defined(GGML_SYCL_SUPPORT_VMM)
struct ggml_sycl_pool_vmm : public ggml_sycl_pool {
    static const size_t SYCL_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int           device;
    sycl::context ctx;
    sycl::device  dev;

    uintptr_t pool_addr = 0;
    size_t    pool_used = 0;
    size_t    pool_size = 0;
    size_t    granularity;

    // physical_mem owns the commits (unlike cuMemMap)
    struct mapping {
        sycl::ext::oneapi::experimental::physical_mem phys;
        void * map_ptr;
    };
    std::vector<mapping> mappings;

    explicit ggml_sycl_pool_vmm(queue_ptr qptr_, int device_) :
        device(device_),
        ctx(qptr_->get_context()),
        dev(qptr_->get_device()),
        granularity(ggml_sycl_info().devices[device_].vmm_granularity) {
    }

    ~ggml_sycl_pool_vmm() {
        if (pool_addr == 0) {
            return;
        }

        // Per spec, unmap must (a) match the exact (ptr, size) of an earlier
        // physical_mem::map() call and (b) precede destruction of the
        // physical_mem objects (their dtors won't unmap).
        for (auto & m : mappings) {
            SYCL_CHECK(CHECK_TRY_ERROR(sycl::ext::oneapi::experimental::unmap(
                m.map_ptr, m.phys.size(), ctx)));
        }
        SYCL_CHECK(CHECK_TRY_ERROR(sycl::ext::oneapi::experimental::free_virtual_mem(
            pool_addr, SYCL_POOL_VMM_MAX_SIZE, ctx)));
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        size = GGML_PAD(size, SYCL_BUFFER_ALIGNMENT);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = GGML_PAD(size - avail, granularity);

            GGML_ASSERT(pool_size + reserve_size <= SYCL_POOL_VMM_MAX_SIZE);

            if (ggml_sycl_memtrace_enabled()) {
                GGML_LOG_INFO(GGML_SYCL_MEMTRACE_TAG " pool_vmm[%d] committing %5zu MiB (pool %5zu -> %5zu MiB)\n",
                              device, reserve_size / (1024 * 1024), pool_size / (1024 * 1024),
                              (pool_size + reserve_size) / (1024 * 1024));
                ggml_sycl_memtrace_report("before pool_vmm commit");
            }

            // allocate more physical memory
            std::optional<sycl::ext::oneapi::experimental::physical_mem> phys;
            SYCL_CHECK(CHECK_TRY_ERROR(phys.emplace(dev, ctx, reserve_size)));

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                SYCL_CHECK(CHECK_TRY_ERROR(
                    pool_addr = sycl::ext::oneapi::experimental::reserve_virtual_mem(
                        SYCL_POOL_VMM_MAX_SIZE, ctx)));
            }

            // map at the end of the pool
            void * map_ptr = nullptr;
            SYCL_CHECK(CHECK_TRY_ERROR(
                map_ptr = phys->map(pool_addr + pool_size, reserve_size,
                                    sycl::ext::oneapi::experimental::address_access_mode::read_write)));

            // stash these so we could unmap this exact range in dtor
            mappings.push_back({
                std::move(*phys),
                map_ptr,
            });

            // add to the pool
            pool_size += reserve_size;
            ggml_sycl_memtrace_add(GGML_SYCL_MEM_POOL_VMM, map_ptr, reserve_size);

#ifdef DEBUG_SYCL_MALLOC
            GGML_LOG_INFO("sycl pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
                          device, (unsigned long long) (pool_size/1024/1024),
                          (unsigned long long) (reserve_size/1024/1024));
#endif
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = reinterpret_cast<void *>(pool_addr + pool_used);
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_SYCL_MALLOC
        GGML_LOG_INFO("sycl pool[%d]: allocated %llu bytes at %p\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_SYCL_MALLOC
        GGML_LOG_INFO("sycl pool[%d]: freed %llu bytes at %p\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == reinterpret_cast<void *>(pool_addr + pool_used));
    }
};
#endif // defined(GGML_SYCL_SUPPORT_VMM)

struct ggml_sycl_pool_host : public ggml_sycl_pool {
    queue_ptr qptr;
    int       device;

    struct ggml_sycl_buffer {
        void * ptr  = nullptr;
        size_t size = 0;
    };

    // Set arbitrarly to 64
    static constexpr int          MAX_POOL_SIZE{ 64 };
    std::vector<ggml_sycl_buffer> buffer_pool = std::vector<ggml_sycl_buffer>(MAX_POOL_SIZE);
    size_t                        pool_size   = 0;
    int                           counter     = 0;

    explicit ggml_sycl_pool_host(queue_ptr qptr_, int device_) : qptr(qptr_), device(device_) {}

    ~ggml_sycl_pool_host() {
        for (int i = 0; i < MAX_POOL_SIZE; ++i) {
            ggml_sycl_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                SYCL_CHECK(CHECK_TRY_ERROR(sycl::free(b.ptr, *qptr)));
                b.ptr = nullptr;
                pool_size -= b.size;
                b.size = 0;
            }
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        if (counter == MAX_POOL_SIZE) {
            // the pool wrapped around, no slot is reserved for this allocation
            void * ptr = nullptr;
            SYCL_CHECK(CHECK_TRY_ERROR(ptr = (void *) sycl::malloc_host(size, *qptr)));
            if (!ptr) {
                GGML_LOG_ERROR("%s: can't allocate %zu Bytes of memory on host\n", __func__, size);
                return nullptr;
            }
            pool_size    += size;
            *actual_size = size;
            counter      = 0;
            return ptr;
        }
        ggml_sycl_buffer & b = buffer_pool[counter];
        ++counter;

        if (b.ptr != nullptr) {
            if (b.size >= size) {
                // hand out the cached buffer, free() puts it back into the pool
                void * ptr = b.ptr;
                *actual_size = b.size;
                b.ptr = nullptr;
                b.size = 0;
                return ptr;
            }
            // the cached buffer is too small, replace it
            SYCL_CHECK(CHECK_TRY_ERROR(sycl::free(b.ptr, *qptr)));
            pool_size -= b.size;
            b.ptr = nullptr;
            b.size = 0;
        }

        void * ptr;
        SYCL_CHECK(CHECK_TRY_ERROR(ptr = (void *) sycl::malloc_host(size, *qptr)));
        if (!ptr) {
            GGML_LOG_ERROR("%s: can't allocate %zu Bytes of memory on host\n", __func__, size);
            return nullptr;
        }
        pool_size    += size;
        *actual_size = size;
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        // if the pool is not completed add the pointer to it in place of the first nullptr found.
        // Otherwise free the buffer, all slots are cached.
        for (int i = 0; i < MAX_POOL_SIZE; ++i) {
            ggml_sycl_buffer & b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr  = ptr;
                b.size = size;
                return;
            }
        }
        SYCL_CHECK(CHECK_TRY_ERROR(sycl::free(ptr, *qptr)));
        pool_size -= size;
    }
};

std::unique_ptr<ggml_sycl_pool> ggml_backend_sycl_context::new_pool_for_host(queue_ptr qptr, int device) {
    // return pool for the host to speed up memory management
    return std::unique_ptr<ggml_sycl_pool>(new ggml_sycl_pool_host(qptr, device));
}

std::unique_ptr<ggml_sycl_pool> ggml_backend_sycl_context::new_pool_for_device(queue_ptr qptr, int device) {
#if defined(GGML_SYCL_SUPPORT_VMM)
    if (g_ggml_sycl_enable_vmm && ggml_sycl_info().devices[device].vmm) {
        return std::unique_ptr<ggml_sycl_pool>(new ggml_sycl_pool_vmm(qptr, device));
    }
#endif // defined(GGML_SYCL_SUPPORT_VMM)
    return std::unique_ptr<ggml_sycl_pool>(new ggml_sycl_pool_leg(qptr, device));
}

/// kernels
typedef void (*ggml_sycl_op_mul_mat_t)(
    ggml_backend_sycl_context & ctx,
    const ggml_tensor *src0, const ggml_tensor *src1, ggml_tensor *dst,
    const char *src0_dd_i, const float *src1_ddf_i, const char *src1_ddq_i,
    float *dst_dd_i, const int64_t row_low, const int64_t row_high,
    const int64_t src1_ncols, const int64_t src1_padded_row_size,
    const queue_ptr &stream);



static void mul_mat_p021_f16_f32(
    const void * __restrict__ vx, const float * __restrict__ y, float * __restrict__ dst,
    const int ncols_x, const int nrows_x, const int nchannels_x, const int nchannels_y,
    const sycl::nd_item<3> &item_ct1) {

    const sycl::half *x = (const sycl::half *)vx;

    const int row_x = item_ct1.get_local_range(1) * item_ct1.get_group(1) +
                      item_ct1.get_local_id(1);
    const int channel = item_ct1.get_local_range(0) * item_ct1.get_group(0) +
                        item_ct1.get_local_id(0);
    const int channel_x = channel / (nchannels_y / nchannels_x);

    const int nrows_y = ncols_x;
    const int nrows_dst = nrows_x;
    const int row_dst = row_x;

    float tmp = 0.0f;

    for (int col_x0 = 0; col_x0 < ncols_x;
         col_x0 += item_ct1.get_local_range(2)) {
        const int col_x = col_x0 + item_ct1.get_local_id(2);

        if (col_x >= ncols_x) {
            break;
        }

        // x is transposed and permuted
        const int ix = row_x*nchannels_x*ncols_x + channel_x*ncols_x + col_x;
        const float xi =
            sycl::vec<sycl::half, 1>(x[ix])
                .convert<float, sycl::rounding_mode::automatic>()[0];

        const int row_y = col_x;


        // y is not transposed but permuted
        const int iy = channel*nrows_y + row_y;

        tmp += xi * y[iy];
    }

    // dst is not transposed and not permuted
    const int idst = channel*nrows_dst + row_dst;

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[idst] = tmp;
    }
}

#ifdef GGML_SYCL_HAS_BF16
static void mul_mat_vec_nc_bf16_f32( // nc == non-contiguous
    const void * __restrict__ vx, const float * __restrict__ y, float * __restrict__ dst, const int ncols_x,
    const int nrows_x, const int stride0_x, const int stride1_x, const int stride2_x, const int stride3_x,
    const int channel_stride_y, const int channel_x_divisor, const sycl::nd_item<3> &item_ct1) {

    const sycl::ext::oneapi::bfloat16 *x = (const sycl::ext::oneapi::bfloat16 *)vx;

    const int row_x = item_ct1.get_local_range(1) * item_ct1.get_group(1) + item_ct1.get_local_id(1);
    const int channel = item_ct1.get_local_range(0) * item_ct1.get_group(0) + item_ct1.get_local_id(0);
    const int channel_x = channel / channel_x_divisor;

    const int nrows_dst = nrows_x;
    const int row_dst = row_x;
    const int idst = channel*nrows_dst + row_dst;

    float tmp = 0.0f;

    for (int col_x0 = 0; col_x0 < ncols_x; col_x0 += item_ct1.get_local_range(2)) {
        const int col_x = col_x0 + item_ct1.get_local_id(2);
        if (col_x >= ncols_x) {
            break;
        }

        const int ix = channel_x*stride2_x + row_x*stride1_x + col_x*stride0_x;
        const int iy = channel*channel_stride_y + col_x;
        tmp += (float) x[ix] * y[iy];
    }

#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[idst] = tmp;
    }
}
#endif

static void mul_mat_vec_nc_f16_f32( // nc == non-contiguous
    const void * __restrict__ vx, const float * __restrict__ y, float * __restrict__ dst, const int ncols_x, const int nrows_x,
    const int stride0_x, const int stride1_x, const int stride2_x, const int stride3_x,
    const int channel_stride_y, const int channel_x_divisor,
    const sycl::nd_item<3> &item_ct1) {

    const sycl::half *x = (const sycl::half *)vx;

    const int row_x = item_ct1.get_local_range(1) * item_ct1.get_group(1) +
                      item_ct1.get_local_id(1);
    const int channel = item_ct1.get_local_range(0) * item_ct1.get_group(0) +
                        item_ct1.get_local_id(0);
    const int channel_x = channel / channel_x_divisor;

    const int nrows_dst = nrows_x;
    const int row_dst   = row_x;

    const int idst = channel*nrows_dst + row_dst;

    float tmp = 0.0f;

    for (int col_x0 = 0; col_x0 < ncols_x;
         col_x0 += item_ct1.get_local_range(2)) {
        const int col_x = col_x0 + item_ct1.get_local_id(2);

        if (col_x >= ncols_x) {
            break;
        }

        const int row_y = col_x;

        const int ix = channel_x*stride2_x + row_x*stride1_x + col_x*stride0_x;
        const int iy = channel * channel_stride_y + row_y;

        const float xi =
            sycl::vec<sycl::half, 1>(x[ix])
                .convert<float, sycl::rounding_mode::automatic>()[0];

        tmp += xi * y[iy];
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[idst] = tmp;
    }
}

static void k_sum_rows_f32(const float * x, float * dst, const int ncols,
                           const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(1);
    const int col = item_ct1.get_local_id(2);

    float sum = 0.0f;
    for (int i = col; i < ncols; i += item_ct1.get_local_range(2)) {
        sum += x[row * ncols + i];
    }

    sum = warp_reduce_sum(sum, item_ct1);

    if (col == 0) {
        dst[row] = sum;
    }
}


template<typename T>
static inline void ggml_sycl_swap(T & a, T & b) {
    T tmp = a;
    a = b;
    b = tmp;
}

template <ggml_sort_order order>
__dpct_inline__ static void
k_argsort_f32_i32(const float *x, int *dst, const int ncols, int ncols_pad,
                  const int tasks_per_thread, const sycl::nd_item<3> &item_ct1,
                  uint8_t *dpct_local) {
    // bitonic sort
    int col_index =  item_ct1.get_local_id(2);
    int row = item_ct1.get_group(1);

    for (int i = 0; i < tasks_per_thread; i++) {
        int col = col_index * tasks_per_thread + i;
        if (col >= ncols_pad) {
            return;
        }
    }

    const float * x_row = x + row * ncols;
    auto dst_row = (int *)dpct_local;

    // initialize indices
    for (int i=0;i<tasks_per_thread;i++){
        int col = col_index*tasks_per_thread+i;
        dst_row[col] = col;
    }

    item_ct1.barrier(sycl::access::fence_space::local_space);

    for (int k = 2; k <= ncols_pad; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            for (int i = 0; i < tasks_per_thread; i++) {
                int col = col_index * tasks_per_thread + i;
                int ixj = col ^ j;
                if (ixj > col) {
                    if ((col & k) == 0) {
                        if (dst_row[col] >= ncols ||
                            (dst_row[ixj] < ncols &&
                             (order == GGML_SORT_ORDER_ASC
                                  ? x_row[dst_row[col]] > x_row[dst_row[ixj]]
                                  : x_row[dst_row[col]] <
                                        x_row[dst_row[ixj]]))) {
                            ggml_sycl_swap(dst_row[col], dst_row[ixj]);
                        }
                    } else {
                        if (dst_row[ixj] >= ncols ||
                            (dst_row[col] < ncols &&
                             (order == GGML_SORT_ORDER_ASC
                                  ? x_row[dst_row[col]] < x_row[dst_row[ixj]]
                                  : x_row[dst_row[col]] >
                                        x_row[dst_row[ixj]]))) {
                            ggml_sycl_swap(dst_row[col], dst_row[ixj]);
                        }
                    }
                }
                item_ct1.barrier(sycl::access::fence_space::local_space);
            }
        }
    }

    // copy the result to dst without the padding
    for (int i = 0; i < tasks_per_thread; i++) {
        int col = col_index * tasks_per_thread + i;
        if (col < ncols) {
            dst[row * ncols + col] = dst_row[col];
        }
    }
}

static void scale_f32(const float * x, float * dst, const float scale, const float bias, const int k,
                      const sycl::nd_item<3> &item_ct1) {
    const int i = item_ct1.get_local_range(2) * item_ct1.get_group(2) +
                  item_ct1.get_local_id(2);

    if (i >= k) {
        return;
    }

    dst[i] = scale * x[i] + bias;
}


static void ggml_mul_mat_p021_f16_f32_sycl(const void *vx, const float *y,
                                           float *dst, const int ncols_x,
                                           const int nrows_x,
                                           const int nchannels_x,
                                           const int nchannels_y,
                                           queue_ptr stream) {

    const sycl::range<3> block_nums(nchannels_y, nrows_x, 1);
    const sycl::range<3> block_dims(1, 1, WARP_SIZE);
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_p021_f16_f32(vx, y, dst, ncols_x, nrows_x, nchannels_x,
                                     nchannels_y, item_ct1);
            });
    }
}

#ifdef GGML_SYCL_HAS_BF16
static void ggml_mul_mat_vec_nc_bf16_f32_sycl(
    const void *vx, const float *y, float *dst, const int ncols_x,
    const int nrows_x, const int stride0_x, const int stride1_x, const int stride2_x, const int stride3_x,
    const int nchannels_x, const int nchannels_y, const int channel_stride_y, queue_ptr stream) {

    const sycl::range<3> block_nums(nchannels_y, nrows_x, 1);
    const sycl::range<3> block_dims(1, 1, WARP_SIZE);
    stream->parallel_for(
        sycl::nd_range<3>(block_nums * block_dims, block_dims),
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            mul_mat_vec_nc_bf16_f32(vx, y, dst, ncols_x, nrows_x,
                                    stride0_x, stride1_x, stride2_x, stride3_x,
                                    channel_stride_y, nchannels_y / nchannels_x, item_ct1);
        });
}
#endif

static void ggml_mul_mat_vec_nc_f16_f32_sycl(
    const void *vx, const float *y, float *dst, const int ncols_x,
    const int nrows_x, const int stride0_x, const int stride1_x, const int stride2_x, const int stride3_x,
    const int nchannels_x, const int nchannels_y, const int channel_stride_y, queue_ptr stream) {

    const sycl::range<3> block_nums(nchannels_y, nrows_x, 1);
    const sycl::range<3> block_dims(1, 1, WARP_SIZE);
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_vec_nc_f16_f32(vx, y, dst, ncols_x, nrows_x,
                                       stride0_x, stride1_x, stride2_x, stride3_x,
                                       channel_stride_y, nchannels_y / nchannels_x, item_ct1);
            });
    }
}



static void scale_f32_sycl(const float *x, float *dst, const float scale, const float bias,
                           const int k, queue_ptr stream) {
    const int num_blocks = (k + SYCL_SCALE_BLOCK_SIZE - 1) / SYCL_SCALE_BLOCK_SIZE;
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) *
                              sycl::range<3>(1, 1, SYCL_SCALE_BLOCK_SIZE),
                          sycl::range<3>(1, 1, SYCL_SCALE_BLOCK_SIZE)),
        [=](sycl::nd_item<3> item_ct1) {
            scale_f32(x, dst, scale, bias, k, item_ct1);
        });
}


static void sum_rows_f32_sycl(const float *x, float *dst, const int ncols,
                              const int nrows, queue_ptr stream) {
    const sycl::range<3> block_dims(1, 1, WARP_SIZE);
    const sycl::range<3> block_nums(1, nrows, 1);
    stream->parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> item_ct1)
                             [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 k_sum_rows_f32(x, dst, ncols, item_ct1);
                             });
}

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static void init_argsort_indices_padded(
        int * idx,
        const int nrows,
        const int ncols_pad,
        const sycl::nd_item<1> & item_ct1) {
    const size_t gid = item_ct1.get_local_range(0) * item_ct1.get_group(0) + item_ct1.get_local_id(0);
    const size_t total = (size_t) nrows * (size_t) ncols_pad;

    if (gid >= total) {
        return;
    }

    idx[gid] = (int) (gid % (size_t) ncols_pad);
}

template <ggml_sort_order order>
static void argsort_f32_i32_global_pass(const float *            x,
                                        int *                    idx,
                                        const int                ncols,
                                        const int                nrows,
                                        const int                ncols_pad,
                                        const int                j,
                                        const int                k,
                                        const sycl::nd_item<1> & item_ct1) {
    const size_t gid   = item_ct1.get_local_range(0) * item_ct1.get_group(0) + item_ct1.get_local_id(0);
    const size_t total = (size_t) nrows * (size_t) ncols_pad;

    if (gid >= total) {
        return;
    }

    const int row = (int) (gid / (size_t) ncols_pad);
    const int col = (int) (gid % (size_t) ncols_pad);
    const int ixj = col ^ j;

    if (ixj <= col || ixj >= ncols_pad) {
        return;
    }

    const size_t base  = (size_t) row * (size_t) ncols_pad;
    const size_t pos_a = base + (size_t) col;
    const size_t pos_b = base + (size_t) ixj;

    const int a = idx[pos_a];
    const int b = idx[pos_b];

    bool do_swap = false;

    if ((col & k) == 0) {
        if (a >= ncols ||
            (b < ncols &&
             (order == GGML_SORT_ORDER_ASC ?
                  x[(size_t) row * (size_t) ncols + (size_t) a] > x[(size_t) row * (size_t) ncols + (size_t) b] :
                  x[(size_t) row * (size_t) ncols + (size_t) a] < x[(size_t) row * (size_t) ncols + (size_t) b]))) {
            do_swap = true;
        }
    } else {
        if (b >= ncols ||
            (a < ncols &&
             (order == GGML_SORT_ORDER_ASC ?
                  x[(size_t) row * (size_t) ncols + (size_t) a] < x[(size_t) row * (size_t) ncols + (size_t) b] :
                  x[(size_t) row * (size_t) ncols + (size_t) a] > x[(size_t) row * (size_t) ncols + (size_t) b]))) {
            do_swap = true;
        }
    }

    if (do_swap) {
        idx[pos_a] = b;
        idx[pos_b] = a;
    }
}

static void copy_argsort_indices_unpadded(const int *              idx_padded,
                                          int *                    dst,
                                          const int                nrows,
                                          const int                ncols,
                                          const int                ncols_pad,
                                          const sycl::nd_item<1> & item_ct1) {
    const size_t gid   = item_ct1.get_local_range(0) * item_ct1.get_group(0) + item_ct1.get_local_id(0);
    const size_t total = (size_t) nrows * (size_t) ncols;

    if (gid >= total) {
        return;
    }

    const int row = (int) (gid / (size_t) ncols);
    const int col = (int) (gid % (size_t) ncols);

    dst[(size_t) row * (size_t) ncols + (size_t) col] = idx_padded[(size_t) row * (size_t) ncols_pad + (size_t) col];
}

static void argsort_f32_i32_sycl(const float *x, int *dst, const int ncols,
                                 const int nrows, ggml_sort_order order,
                                 queue_ptr stream, int device, ggml_sycl_pool & pool) {
    // bitonic sort requires ncols to be power of 2
    const int ncols_pad = next_power_of_2(ncols);
    const size_t shared_mem = (size_t) ncols_pad * sizeof(int);
    const size_t smpbo = ggml_sycl_info().devices[device].smpbo;

    if (shared_mem > smpbo) {
        ggml_sycl_pool_alloc<int> idx_padded_alloc(pool, (size_t) nrows * (size_t) ncols_pad);
        int *                     idx_padded = idx_padded_alloc.get();

        constexpr size_t block_size     = 256;
        const size_t     total_padded   = (size_t) nrows * (size_t) ncols_pad;
        const size_t     nblocks_padded = (total_padded + block_size - 1) / block_size;

        stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(nblocks_padded * block_size), sycl::range<1>(block_size)),
            [=](sycl::nd_item<1> item_ct1) { init_argsort_indices_padded(idx_padded, nrows, ncols_pad, item_ct1); });

        for (int k = 2; k <= ncols_pad; k *= 2) {
            for (int j = k / 2; j > 0; j /= 2) {
                if (order == GGML_SORT_ORDER_ASC) {
                    stream->parallel_for(
                        sycl::nd_range<1>(sycl::range<1>(nblocks_padded * block_size), sycl::range<1>(block_size)),
                        [=](sycl::nd_item<1> item_ct1) {
                            argsort_f32_i32_global_pass<GGML_SORT_ORDER_ASC>(x, idx_padded, ncols, nrows, ncols_pad, j,
                                                                             k, item_ct1);
                        });
                } else if (order == GGML_SORT_ORDER_DESC) {
                    stream->parallel_for(
                        sycl::nd_range<1>(sycl::range<1>(nblocks_padded * block_size), sycl::range<1>(block_size)),
                        [=](sycl::nd_item<1> item_ct1) {
                            argsort_f32_i32_global_pass<GGML_SORT_ORDER_DESC>(x, idx_padded, ncols, nrows, ncols_pad, j,
                                                                              k, item_ct1);
                        });
                } else {
                    GGML_ABORT("invalid sort order");
                }
            }
        }

        const size_t total   = (size_t) nrows * (size_t) ncols;
        const size_t nblocks = (total + block_size - 1) / block_size;
        stream->parallel_for(sycl::nd_range<1>(sycl::range<1>(nblocks * block_size), sycl::range<1>(block_size)),
                             [=](sycl::nd_item<1> item_ct1) {
                                 copy_argsort_indices_unpadded(idx_padded, dst, nrows, ncols, ncols_pad, item_ct1);
                             });

        return;
    }

    int nth = 1;
    int max_block_size = ggml_sycl_info().max_work_group_sizes[device];
    while (nth < ncols_pad && nth < max_block_size)
        nth *= 2;
    if (nth > max_block_size)
        nth = max_block_size;

    const int tasks_per_thread = ncols_pad / nth;

    const sycl::range<3> block_dims(1, 1, nth);
    const sycl::range<3> block_nums(1, nrows, 1);

    if (order == GGML_SORT_ORDER_ASC) {
        stream->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range<1>(shared_mem), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1) {
                    k_argsort_f32_i32<GGML_SORT_ORDER_ASC>(
                        x, dst, ncols, ncols_pad, tasks_per_thread, item_ct1,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
    } else if (order == GGML_SORT_ORDER_DESC) {
        stream->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range<1>(shared_mem), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1) {
                    k_argsort_f32_i32<GGML_SORT_ORDER_DESC>(
                        x, dst, ncols, ncols_pad, tasks_per_thread, item_ct1,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
    } else {
        GGML_ABORT("fatal error");
    }
}

// Scan and block merge, shared by every launch shape below so a partitioned row uses the
// same insertion order as an unpartitioned one.
//
// src_map  != nullptr: report src_map[col] instead of col, so a merge pass can carry the
//                      original column index through.
// out_vals != nullptr: also emit the k winning values, for a later merge pass.
// swap01:              emit in the output order the single-pass path uses.
static void top_k_scan_merge_f32(
    const float *   src_vals,
    const int32_t * src_map,
    const int       begin,
    const int       end,
    const int       k,
    const int       block_size,
    float *         shared_vals,
    int *           shared_idx,
    float *         out_vals,
    int32_t *       out_idx,
    const bool      swap01,
    const sycl::nd_item<1> & item_ct1
) {
    const int tid = item_ct1.get_local_id(0);

    // The running top-k lives in SLM (shared local memory) rather than a private array:
    // an array indexed by a runtime position cannot be register-allocated, so a private
    // one lands in scratch, i.e. device memory, and insertion is this kernel's dominant
    // cost.
    //
    // Lane-strided (lv[i * block_size]) rather than lane-blocked (lv[i]) so a given i is
    // contiguous across lanes; a k-strided layout would put every lane of a shift step in
    // the same SLM bank.
    float * lv = shared_vals + tid;
    int * li = shared_idx + tid;

    for (int i = 0; i < k; i++) {
        lv[i * block_size] = -FLT_MAX;
        li[i * block_size] = -1;
    }

    // The k-th best, cached in a register. The reject test is taken for the large
    // majority of elements scanned, and in that case touches no memory.
    float kth = -FLT_MAX;

    for (int col = begin + tid; col < end; col += block_size) {
        float val = src_vals[col];

        if (val > kth) {
            int pos = k - 1;
            while (pos > 0 && val > lv[(pos - 1) * block_size]) {
                pos--;
            }

            for (int i = k - 1; i > pos; i--) {
                lv[i * block_size] = lv[(i - 1) * block_size];
                li[i * block_size] = li[(i - 1) * block_size];
            }
            lv[pos * block_size] = val;
            li[pos * block_size] = src_map ? src_map[col] : col;

            kth = lv[(k - 1) * block_size];
        }
    }

    item_ct1.barrier(sycl::access::fence_space::local_space);

    if (tid != 0) {
        return;
    }

    // Same treatment for the merge accumulator, past the per-lane region.
    float * fv = shared_vals + (size_t) k * block_size;
    int * fi = shared_idx + (size_t) k * block_size;

    for (int i = 0; i < k; i++) {
        fv[i] = -FLT_MAX;
        fi[i] = -1;
    }

    float fkth = -FLT_MAX;

    // Candidates are visited in the same (t, i) order as before, so tie-breaking is
    // unchanged.
    for (int t = 0; t < block_size; t++) {
        for (int i = 0; i < k; i++) {
            float val = shared_vals[i * block_size + t];

            if (val <= fkth) {
                // Lane t's list is sorted descending, so once one of its entries loses
                // to the k-th best, every later entry loses too. fkth only rises, so
                // that stays true for the rest of the merge. This turns the merge from
                // block_size*k steps into roughly block_size plus the candidates
                // accepted.
                break;
            }

            int idx = shared_idx[i * block_size + t];

            int pos = k - 1;
            while (pos > 0 && val > fv[pos - 1]) {
                pos--;
            }

            for (int j = k - 1; j > pos; j--) {
                fv[j] = fv[j - 1];
                fi[j] = fi[j - 1];
            }
            fv[pos] = val;
            fi[pos] = idx;

            fkth = fv[k - 1];
        }
    }

    if (out_vals) {
        for (int i = 0; i < k; i++) {
            out_vals[i] = fv[i];
        }
    }

    for (int i = 0; i < k; i++) {
        out_idx[i] = fi[i];
    }

    if (swap01 && k > 1) {
        int32_t temp = out_idx[0];
        out_idx[0] = out_idx[1];
        out_idx[1] = temp;
    }
}

static void top_k_f32_sycl(
    ggml_backend_sycl_context & ctx,
    const float * src,
    int32_t * dst_indices,
    const int64_t ncols,
    const int64_t nrows,
    const int k,
    dpct::queue_ptr main_stream
) {
    // A row is scanned by exactly one work-group, so a vocabulary-sized row leaves the
    // rest of the device idle. What the scan is short of is memory requests in flight,
    // not bandwidth or per-request latency, so lanes in flight is the lever: split the
    // row across independent work-groups, have each emit its partition's top-k, and
    // merge those nsplit*k candidates in a second launch.
    //
    // split_block trades parallelism against SLM residency. Its cost is
    // (split_block + 1) * k * 8 bytes of SLM per group, so at the k <= 32 ceiling 128
    // lanes need about 33 KB, which leaves a single resident group per Xe-core. Revisit
    // if the supported k ever grows.
    constexpr int split_block = 128;
    constexpr int max_splits  = 128;
    constexpr int min_cols    = 8192;

    int nsplit = 1;
    if (ncols >= min_cols) {
        // A partition is then always >= split_block = 128 columns, hence always more than
        // the k <= 32 ceiling, so no pass is ever padded with -FLT_MAX sentinels.
        const int64_t want = ncols / split_block;
        nsplit = (int) (want > max_splits ? max_splits : want);
    }

    if (nsplit > 1) {
        const int nchunk = (int) ((ncols + nsplit - 1) / nsplit);
        const size_t ncand = (size_t) nrows * nsplit * k;

        ggml_sycl_pool_alloc<float>   part_vals(ctx.pool(), ncand);
        ggml_sycl_pool_alloc<int32_t> part_idx(ctx.pool(), ncand);

        float *   pv = part_vals.get();
        int32_t * pi = part_idx.get();

        const sycl::range<1> block_dims(split_block);

        main_stream->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<float, 1> shared_vals(sycl::range<1>((split_block + 1) * k), cgh);
            sycl::local_accessor<int, 1> shared_idx(sycl::range<1>((split_block + 1) * k), cgh);

            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(nrows * nsplit) * block_dims, block_dims),
                [=](sycl::nd_item<1> item_ct1) {
                    const int grp = item_ct1.get_group(0);
                    const int row = grp / nsplit;
                    const int part = grp % nsplit;

                    const int begin = part * nchunk;
                    int end = begin + nchunk;
                    if (end > (int) ncols) {
                        end = (int) ncols;
                    }

                    top_k_scan_merge_f32(
                        src + (int64_t) row * ncols, nullptr, begin, end, k, split_block,
                        shared_vals.get_multi_ptr<sycl::access::decorated::no>().get(),
                        shared_idx.get_multi_ptr<sycl::access::decorated::no>().get(),
                        pv + (size_t) grp * k, pi + (size_t) grp * k, false, item_ct1);
                });
        });

        main_stream->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<float, 1> shared_vals(sycl::range<1>((split_block + 1) * k), cgh);
            sycl::local_accessor<int, 1> shared_idx(sycl::range<1>((split_block + 1) * k), cgh);

            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(nrows) * block_dims, block_dims),
                [=](sycl::nd_item<1> item_ct1) {
                    const int row = item_ct1.get_group(0);
                    const size_t off = (size_t) row * nsplit * k;

                    top_k_scan_merge_f32(
                        pv + off, pi + off, 0, nsplit * k, k, split_block,
                        shared_vals.get_multi_ptr<sycl::access::decorated::no>().get(),
                        shared_idx.get_multi_ptr<sycl::access::decorated::no>().get(),
                        nullptr, dst_indices + (int64_t) row * k, true, item_ct1);
                });
        });

        return;
    }

    // Short rows: one work-item per column and k work-group argmax rounds.
    // Ties take the lower column.
    const int wg = std::max(WARP_SIZE, next_power_of_2((int) ncols));
    if (wg <= ggml_sycl_info().max_work_group_sizes[ctx.device]) {
        main_stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(nrows * wg), sycl::range<1>(wg)),
            [=](sycl::nd_item<1> item_ct1) {
                const int64_t row = item_ct1.get_group(0);
                const int     tid = item_ct1.get_local_id(0);
                const auto    grp = item_ct1.get_group();

                // NaN is never preferred, and every round still has a winner since k <= ncols
                const float x     = tid < ncols ? src[row * ncols + tid] : -INFINITY;
                const float val   = sycl::isnan(x) ? -INFINITY : x;
                bool        taken = tid >= ncols;
                for (int i = 0; i < k; i++) {
                    const float cand   = taken ? -INFINITY : val;
                    const float best   = sycl::reduce_over_group(grp, cand, sycl::maximum<float>());
                    const int   winner = sycl::reduce_over_group(grp, !taken && cand == best ? tid : INT_MAX,
                                                                 sycl::minimum<int>());
                    if (tid == winner) {
                        dst_indices[row * k + i] = tid;
                        taken = true;
                    }
                }
            });
        return;
    }

    const int block_size = 128;

    const sycl::range<1> block_dims(block_size);
    const sycl::range<1> grid_dims(nrows);

    main_stream->submit([&](sycl::handler &cgh) {
        sycl::local_accessor<float, 1> shared_vals(sycl::range<1>((block_size + 1) * k), cgh);
        sycl::local_accessor<int, 1> shared_idx(sycl::range<1>((block_size + 1) * k), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(grid_dims * block_dims, block_dims),
            [=](sycl::nd_item<1> item_ct1) {
                const int row = item_ct1.get_group(0);

                if (row >= nrows) return;

                top_k_scan_merge_f32(
                    src + (int64_t) row * ncols, nullptr, 0, (int) ncols, k, block_size,
                    shared_vals.get_multi_ptr<sycl::access::decorated::no>().get(),
                    shared_idx.get_multi_ptr<sycl::access::decorated::no>().get(),
                    nullptr, dst_indices + (int64_t) row * k, true, item_ct1);
            });
    });
}

static void argmax_f32_i32_sycl(ggml_backend_sycl_context & ctx, const float * x, int * dst,
                                const int ncols, const int nrows, const int64_t s00, const int64_t s01,
                                queue_ptr stream) {
    constexpr int WG = SYCL_ARGMAX_BLOCK_SIZE; // 256
    if (ncols >= 4096 && s00 == 1 && s01 == ncols) {
        const int nsplit = std::min<int>(128, (ncols + WG - 1) / WG);
        ggml_sycl_pool_alloc<float>   part_vals(ctx.pool(), (size_t) nrows * (size_t) nsplit);
        ggml_sycl_pool_alloc<int32_t> part_idxs(ctx.pool(), (size_t) nrows * (size_t) nsplit);
        float *   pv = part_vals.get();
        int32_t * pi = part_idxs.get();

        // Pass 1: split each row across nsplit coalesced workgroups
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1>   sval(sycl::range<1>(WG), cgh);
            sycl::local_accessor<int32_t, 1> sidx(sycl::range<1>(WG), cgh);
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>((size_t) nrows * (size_t) nsplit, WG),
                                  sycl::range<2>(1, WG)),
                [=](sycl::nd_item<2> it) {
                    const int g   = (int) it.get_group(0);
                    const int row = g / nsplit;
                    const int sp  = g % nsplit;
                    const int tid = (int) it.get_local_id(1);
                    const float * row_x = x + (size_t) row * (size_t) ncols;

                    float   max_val = -INFINITY;
                    int32_t max_idx = -1;
                    const int stride_col = nsplit * WG;
                    for (int col = sp * WG + tid; col < ncols; col += stride_col) {
                        const float val = row_x[col];
                        if (val > max_val || (max_idx < 0 && val == max_val)) {
                            max_val = val;
                            max_idx = col;
                        }
                    }
                    sval[tid] = max_val;
                    sidx[tid] = max_idx;
                    sycl::group_barrier(it.get_group());

                    for (int st = WG / 2; st > 0; st >>= 1) {
                        if (tid < st) {
                            const float   v1 = sval[tid];
                            const int32_t i1 = sidx[tid];
                            const float   v2 = sval[tid + st];
                            const int32_t i2 = sidx[tid + st];
                            if (i2 >= 0 && (i1 < 0 || v2 > v1 || (v2 == v1 && i2 < i1))) {
                                sval[tid] = v2;
                                sidx[tid] = i2;
                            }
                        }
                        sycl::group_barrier(it.get_group());
                    }
                    if (tid == 0) {
                        pv[(size_t) row * (size_t) nsplit + sp] = sval[0];
                        pi[(size_t) row * (size_t) nsplit + sp] = sidx[0];
                    }
                });
        });

        // Pass 2: 1 WG per row reduces the nsplit (<= 128) partials
        constexpr int RWG = 128;
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1>   sval(sycl::range<1>(RWG), cgh);
            sycl::local_accessor<int32_t, 1> sidx(sycl::range<1>(RWG), cgh);
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>((size_t) nrows, RWG),
                                  sycl::range<2>(1, RWG)),
                [=](sycl::nd_item<2> it) {
                    const int row = (int) it.get_group(0);
                    const int tid = (int) it.get_local_id(1);
                    if (tid < nsplit) {
                        sval[tid] = pv[(size_t) row * (size_t) nsplit + tid];
                        sidx[tid] = pi[(size_t) row * (size_t) nsplit + tid];
                    } else {
                        sval[tid] = -INFINITY;
                        sidx[tid] = -1;
                    }
                    sycl::group_barrier(it.get_group());

                    for (int st = RWG / 2; st > 0; st >>= 1) {
                        if (tid < st) {
                            const float   v1 = sval[tid];
                            const int32_t i1 = sidx[tid];
                            const float   v2 = sval[tid + st];
                            const int32_t i2 = sidx[tid + st];
                            if (i2 >= 0 && (i1 < 0 || v2 > v1 || (v2 == v1 && i2 < i1))) {
                                sval[tid] = v2;
                                sidx[tid] = i2;
                            }
                        }
                        sycl::group_barrier(it.get_group());
                    }
                    if (tid == 0) {
                        dst[row] = sidx[0] >= 0 ? sidx[0] : 0;
                    }
                });
        });
        return;
    }

    const sycl::range<3> block_dims(1, 1, SYCL_ARGMAX_BLOCK_SIZE);
    const sycl::range<3> block_nums(1, nrows, 1);

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> shared_data(sycl::range<1>(WG), cgh);
        sycl::local_accessor<int, 1>   shared_indices(sycl::range<1>(WG), cgh);

        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                const int tid = item_ct1.get_local_id(2);
                const int row = item_ct1.get_global_id(1);

                float max_val = -INFINITY;
                int   max_idx = -1;

                const int64_t col_step = (int64_t) WG * s00;
                const float * src = x + (int64_t) row * s01 + (int64_t) tid * s00;
                for (int col = tid; col < ncols; col += WG, src += col_step) {
                    const float val = *src;
                    if (val > max_val || (max_idx < 0 && val == max_val)) {
                        max_val = val;
                        max_idx = col;
                    }
                }

                shared_data[tid]    = max_val;
                shared_indices[tid] = max_idx;
                sycl::group_barrier(item_ct1.get_group());

                for (int stride = WG / 2; stride > 0; stride >>= 1) {
                    if (tid < stride) {
                        const float val1 = shared_data[tid];
                        const int   idx1 = shared_indices[tid];
                        const float val2 = shared_data[tid + stride];
                        const int   idx2 = shared_indices[tid + stride];
                        if (idx2 >= 0 && (idx1 < 0 || val2 > val1 || (val2 == val1 && idx2 < idx1))) {
                            shared_data[tid]    = val2;
                            shared_indices[tid] = idx2;
                        }
                    }
                    sycl::group_barrier(item_ct1.get_group());
                }

                if (tid == 0) {
                    dst[row] = shared_indices[0] >= 0 ? shared_indices[0] : 0;
                }
            });
    });
}

static dpct::err0 ggml_sycl_cpy_tensor_2d(void *dst,
                                          const struct ggml_tensor *src,
                                          int64_t i3, int64_t i2,
                                          int64_t i1_low, int64_t i1_high,
                                          queue_ptr stream) try {

    dpct::memcpy_direction kind;
    char * src_ptr;
    if (ggml_backend_buffer_is_host(src->buffer)) {
        kind = dpct::host_to_device;
        //GGML_SYCL_DEBUG("%s: Host buffer type src tensor\n", __func__);
        src_ptr = (char *) src->data;
        // GGML_SYCL_DEBUG("ggml_sycl_cpy_tensor_2d  GGML_BACKEND_TYPE_CPU src_ptr %p\n", src_ptr);
    } else if (ggml_backend_buffer_is_sycl(src->buffer)) {
        // If buffer is a SYCL buffer
        //GGML_SYCL_DEBUG("%s: SYCL buffer type src tensor\n", __func__);
        kind    = dpct::device_to_device;
        src_ptr = (char *) src->data;
    } else if (ggml_backend_buffer_is_sycl_split(src->buffer)) {
        /*
        If buffer is a SYCL split buffer
        */
        //GGML_SYCL_DEBUG("%s: Split buffer type src tensor\n", __func__);
        GGML_ASSERT(i1_low == 0 && i1_high == src->ne[1]);
        kind = dpct::device_to_device;
        ggml_tensor_extra_gpu * extra = (ggml_tensor_extra_gpu *) src->extra;
        int id;
        SYCL_CHECK(CHECK_TRY_ERROR(
            id = get_current_device_id()));
        // GGML_SYCL_DEBUG("current device index %d\n", id);
        src_ptr = (char *) extra->data_device[id];
    } else {
        // GGML_SYCL_DEBUG("GGML_ABORT("fatal error")\n");
        GGML_ABORT("fatal error");
    }
    char * dst_ptr = (char *) dst;

    GGML_TENSOR_LOCALS_1(int64_t, ne, src, ne);
    GGML_TENSOR_LOCALS(int64_t, nb, src, nb);
    const enum ggml_type type = src->type;
    const int64_t ts = ggml_type_size(type);
    const int64_t bs = ggml_blck_size(type);
    int64_t i1_diff = i1_high - i1_low;

    const char * x = src_ptr + i1_low*nb1 + i2*nb2 + i3*nb3;
    if (nb0 == ts && nb1 == ts*ne0/bs) {
        // GGML_SYCL_DEBUG("stream->memcpy: dst_ptr=%p, x=%p, size=%lu\n", dst_ptr, x, i1_diff * nb1);
        // return CHECK_TRY_ERROR(stream->memcpy(dst_ptr, x, i1_diff * nb1));
        return CHECK_TRY_ERROR(dpct::async_dpct_memcpy(dst_ptr, x, i1_diff * nb1,
                                    kind, *stream));

    } else if (nb0 == ts) {
        return CHECK_TRY_ERROR(
            dpct::async_dpct_memcpy(dst_ptr, ts * ne0 / bs, x, nb1,
                                    ts * ne0 / bs, i1_diff, kind, *stream));
    } else {
        for (int64_t i1 = 0; i1 < i1_diff; i1++) {
            const void * rx = (const void *) ((const char *) x + i1*nb1);
            void * rd = (void *) (dst_ptr + i1*ts*ne0/bs);
            // pretend the row is a matrix with cols=1
            dpct::err0 r = CHECK_TRY_ERROR(dpct::async_dpct_memcpy(
                rd, ts / bs, rx, nb0, ts / bs, ne0, kind, *stream));
            /*
            DPCT1001:85: The statement could not be removed.
            */
            /*
            DPCT1000:86: Error handling if-stmt was detected but could not be
            rewritten.
            */
            if (r != 0) return r;
        }
        return 0;
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

#if GGML_SYCL_DNNL
// F32 GEMMs below this size (row_diff * src1_ncols * ne10) call oneMKL directly instead of oneDNN
static constexpr int64_t SYCL_F32_DNNL_MIN_GEMM_FLOPS = 256 * 256 * 256;
#endif

inline void ggml_sycl_op_mul_mat_sycl(
    ggml_backend_sycl_context & ctx,
    const ggml_tensor *src0, const ggml_tensor *src1, ggml_tensor *dst,
    const char *src0_dd_i, const float *src1_ddf_i, const char *src1_ddq_i,
    float *dst_dd_i, const int64_t row_low, const int64_t row_high,
    const int64_t src1_ncols, const int64_t src1_padded_row_size,
    const queue_ptr &stream) try {

    GGML_ASSERT(src0_dd_i  != nullptr);
    GGML_ASSERT(src1_ddf_i != nullptr);
    GGML_ASSERT(dst_dd_i   != nullptr);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne00 == ne10);

    const int64_t row_diff = row_high - row_low;

    int id;
    SYCL_CHECK(
        CHECK_TRY_ERROR(id = get_current_device_id()));

    const int64_t ne0 = dst->ne[0]; // used by MKL only
    // the main device has a larger memory buffer to hold the results from all GPUs
    // ldc == nrows of the matrix that cuBLAS writes into
    int ldc = id == ctx.device ? ne0 : row_diff; // used by MKL only

#ifdef GGML_SYCL_F16
    bool use_fp16 = true;  // TODO(Yu) SYCL capability check
#else
    bool use_fp16 = false;
#endif

#ifdef GGML_SYCL_HAS_BF16
    // Direct Xe2 ESIMD XMX path for small-batch BF16 MUL_MAT (reads F32 src1 directly, no to_bf16 or oneDNN overhead)
    static const int bf16_esimd_max_n = ggml_sycl_get_env("GGML_SYCL_BF16_ESIMD_MAX_N", 16);
    if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && row_diff == src0->ne[1] &&
        src1_ncols <= bf16_esimd_max_n && ggml_sycl_xmx_enabled(id)) {
        if (ggml_sycl_mul_mat_bf16_esimd(src0_dd_i, (const float *) src1_ddf_i, dst_dd_i,
                                         (int) ne00, (int) row_diff, (int) src1_ncols, ldc, stream)) {
            return;
        }
    }
#endif
#if GGML_SYCL_DNNL && defined(GGML_SYCL_HAS_BF16)
    // oneDNN's jit gemm for m=1, k=1 assumes 4-byte aligned operands (libdnnl 3.13).
    // At an odd element offset the output shifts by one column. A batch slice stride
    // can put src0_dd_i there. Those shapes take the f32 route below instead.
    const bool dnnl_m1k1_unaligned = row_diff == 1 && ne10 == 1 && ((uintptr_t) src0_dd_i % 4 != 0);

    // Fast path for bf16 src0
    if (src0->type == GGML_TYPE_BF16 && g_ggml_sycl_enable_dnn &&
        ggml_sycl_dnnl_has_optimized_gemm(ggml_sycl_get_device()) && ggml_is_contiguous(src0) &&
        row_diff == src0->ne[1] && !dnnl_m1k1_unaligned) {
        using bf16_t = sycl::ext::oneapi::bfloat16;
        ggml_sycl_pool_alloc<bf16_t> src1_as_bf16(ctx.pool(), src1_ncols*ne10);
        if (src1->type != GGML_TYPE_BF16) {
            const to_bf16_sycl_t to_bf16_sycl = ggml_get_to_bf16_sycl(src1->type, dst);
            GGML_ASSERT(to_bf16_sycl != nullptr);
            to_bf16_sycl(src1_ddf_i, src1_as_bf16.get(), src1_ncols*ne10, stream);
        } else {
            stream->memcpy(src1_as_bf16.get(), src1_ddf_i, src1_ncols*ne10*sizeof(bf16_t));
        }
        DnnlGemmWrapper::row_gemm(ctx, row_diff, src1_ncols, ne10,
                                  src0_dd_i, DnnlGemmWrapper::to_dt<bf16_t>(),
                                  src1_as_bf16.get(), DnnlGemmWrapper::to_dt<bf16_t>(),
                                  dst_dd_i, DnnlGemmWrapper::to_dt<float>(), stream);
        GGML_UNUSED(dst);
        GGML_UNUSED(src1_ddq_i);
        GGML_UNUSED(src1_padded_row_size);
        return;
    }
#endif

    // dequantize inside the GEMM instead of writing the f16 weights out and reading them back; src1
    // goes in its own type, so there is no separate conversion pass. The A stage
    // decodes the weight bytes in place, so an installed persistent reorder must be
    // visible to it: pass the flag through; types without an SoA A-stage decline
    // inside and this falls through to the reorder-aware conversion route below.
    bool src0_reordered = false;
    if (const auto * src0_extra = static_cast<const ggml_tensor_extra_gpu *>(src0->extra)) {
        src0_reordered = src0_extra->optimized_feature.reorder;
    }
    if (ggml_is_quantized(src0->type) && ggml_is_contiguous(src0) && row_diff == src0->ne[1] &&
        ggml_sycl_fused_dequant_gemm(src0->type, src0_reordered, src0_dd_i, src1_ddf_i, src1->type, ggml_sycl_src1_prec(dst), dst_dd_i,
                                     row_diff, src1_ncols, ne10, ldc, ctx.pool(), stream)) {
        return;
    }

    // the f16 route converts src1 to f16 [TAG_GGML_PREC]
    use_fp16 = use_fp16 && ggml_sycl_src1_f16_ok(dst);
    if ((src0->type == GGML_TYPE_F16 || ggml_is_quantized(src0->type)) && use_fp16 && ggml_is_contiguous(src0) &&
        row_diff == src0->ne[1] && ggml_prec_get_acc(dst) == GGML_PREC_UNDEFINED) {
        ggml_sycl_pool_alloc<sycl::half> src1_as_f16(ctx.pool());
        if (src1->type != GGML_TYPE_F16) {
            scope_op_debug_print scope_dbg_print(__func__, "/to_fp16_sycl", dst, /*num_src=*/2,
                                                 " : converting src1 to fp16");
            const to_fp16_sycl_t to_fp16_sycl = ggml_get_to_fp16_sycl(src1->type, dst);
            GGML_ASSERT(to_fp16_sycl != nullptr);
            size_t ne = src1_ncols*ne10;
            src1_as_f16.alloc(ne);
            to_fp16_sycl(src1_ddf_i, src1_as_f16.get(), ne, stream);
        }
        const sycl::half *src1_ptr = src1->type == GGML_TYPE_F16
                ? (const sycl::half *)src1_ddf_i
                : src1_as_f16.get();

        ggml_sycl_pool_alloc<sycl::half> src0_as_f16(ctx.pool());
        if (src0->type != GGML_TYPE_F16) {
            scope_op_debug_print scope_dbg_print(__func__, "/to_fp16_sycl", dst, /*num_src=*/2,
                                                 " : converting src0 to fp16");
            const to_fp16_sycl_t to_fp16_sycl = ggml_get_to_fp16_sycl(src0->type, dst);
            GGML_ASSERT(to_fp16_sycl != nullptr);
            size_t ne = row_diff*ne00;
            src0_as_f16.alloc(ne);
            to_fp16_sycl(src0_dd_i, src0_as_f16.get(), ne, stream);
        }
        const sycl::half *src0_ptr = src0->type == GGML_TYPE_F16
                                         ? (const sycl::half *)src0_dd_i
                                         : src0_as_f16.get();

#if GGML_SYCL_DNNL
        if (g_ggml_sycl_enable_dnn && ggml_sycl_dnnl_has_optimized_gemm(ggml_sycl_get_device())) {
                DnnlGemmWrapper::row_gemm(ctx,row_diff, src1_ncols , ne10, src0_ptr,
                                     DnnlGemmWrapper::to_dt<sycl::half>(), src1_ptr, DnnlGemmWrapper::to_dt<sycl::half>(),
                                      dst_dd_i, DnnlGemmWrapper::to_dt<float>(), stream);
        }
        else
#endif
        {
            const float alpha = 1.0f;
            const float beta  = 0.0f;
            SYCL_CHECK(CHECK_TRY_ERROR(dpct::gemm(
                *stream, oneapi::mkl::transpose::trans,
                oneapi::mkl::transpose::nontrans, row_diff, src1_ncols, ne10,
                &alpha, src0_ptr, dpct::library_data_t::real_half, ne00,
                src1_ptr, dpct::library_data_t::real_half, ne10, &beta,
                dst_dd_i, dpct::library_data_t::real_float, ldc,
                dpct::library_data_t::real_float)));
        }
    } else {
        ggml_sycl_pool_alloc<float> src0_ddq_as_f32(ctx.pool());
        ggml_sycl_pool_alloc<float> src1_ddq_as_f32(ctx.pool());
        if (src0->type != GGML_TYPE_F32) {
            scope_op_debug_print scope_dbg_print(__func__, "/to_fp32_sycl", dst, /*num_src=*/2,
                                                 " : converting src0 to fp32");
            const to_fp32_sycl_t to_fp32_sycl = ggml_get_to_fp32_sycl(src0->type, dst);
            GGML_ASSERT(to_fp32_sycl != nullptr);
            src0_ddq_as_f32.alloc(row_diff*ne00);
            to_fp32_sycl(src0_dd_i, src0_ddq_as_f32.get(), row_diff*ne00, stream);
        }
        if (src1->type != GGML_TYPE_F32) {
            scope_op_debug_print scope_dbg_print(__func__, "/to_fp32_sycl", dst, /*num_src=*/2,
                                                 " : converting src1 to fp32");
            const to_fp32_sycl_t to_fp32_sycl = ggml_get_to_fp32_sycl(src1->type, dst);
            GGML_ASSERT(to_fp32_sycl != nullptr);
            src1_ddq_as_f32.alloc(src1_ncols*ne10);
            to_fp32_sycl(src1_ddf_i, src1_ddq_as_f32.get(), src1_ncols*ne10, stream);
        }
        const float * src0_ddf_i = src0->type == GGML_TYPE_F32 ? (const float *) src0_dd_i : src0_ddq_as_f32.get();
        const float * src1_ddf1_i = src1->type == GGML_TYPE_F32 ? (const float *) src1_ddf_i : src1_ddq_as_f32.get();

        if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
            src1_ncols <= 16 &&
            ggml_sycl_mul_mat_f32_small(src0_ddf_i, src1_ddf1_i, dst_dd_i,
                                        (int) ne00, (int) row_diff, (int) src1_ncols, ldc, stream)) {
            return;
        }

        {
#if GGML_SYCL_DNNL
            const int64_t gemm_flops = (int64_t)row_diff * src1_ncols * ne10;
            const bool use_mkl_direct = gemm_flops < SYCL_F32_DNNL_MIN_GEMM_FLOPS;
            if (g_ggml_sycl_enable_dnn && !use_mkl_direct && ggml_sycl_dnnl_has_optimized_gemm(ggml_sycl_get_device())) {
                DnnlGemmWrapper::row_gemm(ctx, row_diff, src1_ncols, ne10, src0_ddf_i,
                                          DnnlGemmWrapper::to_dt<float>(), src1_ddf1_i, DnnlGemmWrapper::to_dt<float>(),
                                          dst_dd_i, DnnlGemmWrapper::to_dt<float>(), stream);
            }
            else
#endif
            {
                const float alpha = 1.0f;
                const float beta  = 0.0f;
                SYCL_CHECK(CHECK_TRY_ERROR(oneapi::mkl::blas::column_major::gemm(
                    *stream, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans, row_diff,
                    src1_ncols, ne10, dpct::get_value(&alpha, *stream), src0_ddf_i, ne00, src1_ddf1_i, ne10,
                    dpct::get_value(&beta, *stream), dst_dd_i, ldc)));
            }
        }
    }
    GGML_UNUSED(dst);
    GGML_UNUSED(src1_ddq_i);
    GGML_UNUSED(src1_padded_row_size);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

inline void ggml_sycl_op_sum(ggml_backend_sycl_context & ctx, ggml_tensor *dst) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    const int64_t ne = ggml_nelements(dst->src[0]);
    // the kernel indexes in 32-bit
    GGML_ASSERT(ne <= INT32_MAX);

    sum_rows_f32_sycl(src0_dd, dst_dd, ne, 1, main_stream);
}

inline void ggml_sycl_op_sum_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    const int64_t ncols = dst->src[0]->ne[0];
    const int64_t nrows = ggml_nrows(dst->src[0]);
    // the kernel indexes in 32-bit
    GGML_ASSERT(ncols * nrows <= INT32_MAX);

    sum_rows_f32_sycl(src0_dd, dst_dd, ncols, nrows, main_stream);
}

inline void ggml_sycl_op_mean(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    const int64_t ncols = dst->src[0]->ne[0];
    const int64_t nrows = ggml_nrows(dst->src[0]);
    // the kernel indexes in 32-bit
    GGML_ASSERT(ncols * nrows <= INT32_MAX);

    sum_rows_f32_sycl(src0_dd, dst_dd, ncols, nrows, main_stream);

    main_stream->parallel_for(
        sycl::range<1>(nrows),
        [=](sycl::id<1> row) {
            dst_dd[row] /= ncols;
        }
    );
}


inline void ggml_sycl_op_argsort(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    int32_t *       dst_dd  = static_cast<int32_t *>(dst->data);


    const int64_t ncols = dst->src[0]->ne[0];
    const int64_t nrows = ggml_nrows(dst->src[0]);

    enum ggml_sort_order order = (enum ggml_sort_order) dst->op_params[0];

    argsort_f32_i32_sycl(src0_dd, (int *)dst_dd, ncols, nrows, order,
                         main_stream, ctx.device, ctx.pool());
}

static void ggml_sycl_op_top_k(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0);
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const float * src0_dd = static_cast<const float *>(src0->data);
    int32_t * dst_dd = static_cast<int32_t *>(dst->data);

    const int k = dst->ne[0];
    const int64_t ncols = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    GGML_ASSERT(k > 0);
    GGML_ASSERT(k <= ncols);

    if (k <= SYCL_TOP_K_SCAN_MERGE_MAX_K) {
        top_k_f32_sycl(ctx, src0_dd, dst_dd, ncols, nrows, k, main_stream);
    } else {
        ggml_sycl_top_k_radix(ctx, src0_dd, dst_dd, ncols, nrows, k, main_stream);
    }
}

inline void ggml_sycl_op_argmax(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    int32_t *       dst_dd  = static_cast<int32_t *>(dst->data);

    const int64_t ncols = dst->src[0]->ne[0];
    const int64_t nrows = ggml_nrows(dst->src[0]);
    const int64_t s00   = dst->src[0]->nb[0] / sizeof(float);
    const int64_t s01   = dst->src[0]->nb[1] / sizeof(float);
    // the kernel counts columns and rows in 32-bit
    GGML_ASSERT(ncols <= INT32_MAX - SYCL_ARGMAX_BLOCK_SIZE && nrows <= INT32_MAX);

    argmax_f32_i32_sycl(ctx, src0_dd, dst_dd, ncols, nrows, s00, s01, main_stream);
}

static void tri_f32_sycl(
    const float * src,
    float * dst,
    const int64_t ne0,
    const int64_t ne1,
    const int64_t ne2,
    const int64_t ne3,
    const ggml_tri_type ttype,
    dpct::queue_ptr main_stream
) {
    const size_t total = (size_t) ne0 * (size_t) ne1 * (size_t) ne2 * (size_t) ne3;

    main_stream->parallel_for(sycl::range<1>(total), [=](sycl::id<1> tid) {
        const int64_t idx = (int64_t) tid[0];

        const int64_t i0 = idx % ne0;
        const int64_t t1 = idx / ne0;
        const int64_t i1 = t1 % ne1;

        bool keep = false;
        switch (ttype) {
            case GGML_TRI_TYPE_LOWER:      keep = (i0 <  i1); break;
            case GGML_TRI_TYPE_LOWER_DIAG: keep = (i0 <= i1); break;
            case GGML_TRI_TYPE_UPPER:      keep = (i0 >  i1); break;
            case GGML_TRI_TYPE_UPPER_DIAG: keep = (i0 >= i1); break;
            default: keep = false; break;
        }

        dst[idx] = keep ? src[idx] : 0.0f;
    });
}

static void ggml_sycl_op_tri(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(src0);

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const float * src0_dd = static_cast<const float *>(src0->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    const ggml_tri_type ttype = (ggml_tri_type) ggml_get_op_params_i32(dst, 0);

    const int64_t ne0 = src0->ne[0];
    const int64_t ne1 = src0->ne[1];
    const int64_t ne2 = src0->ne[2];
    const int64_t ne3 = src0->ne[3];

    tri_f32_sycl(src0_dd, dst_dd, ne0, ne1, ne2, ne3, ttype, main_stream);
}

static void scale_f32_strided_sycl(const float * x, float * dst, const float scale, const float bias,
                                   const int64_t ne0, const int64_t ne1, const int64_t ne2,
                                   const int64_t nelements,
                                   const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
                                   dpct::queue_ptr stream) {
    constexpr int64_t BLOCK = 256;
    const int64_t n_blocks = (nelements + BLOCK - 1) / BLOCK;
    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(n_blocks * BLOCK), sycl::range<1>(BLOCK)),
        [=](sycl::nd_item<1> it) {
            const int64_t i = it.get_global_id(0);
            if (i >= nelements) {
                return;
            }
            const int64_t i3 = i / (ne2 * ne1 * ne0);
            const int64_t r3 = i - i3 * ne2 * ne1 * ne0;
            const int64_t i2 = r3 / (ne1 * ne0);
            const int64_t r2 = r3 - i2 * ne1 * ne0;
            const int64_t i1 = r2 / ne0;
            const int64_t i0 = r2 - i1 * ne0;
            const float v = *(const float *) ((const char *) x + i0 * nb00 + i1 * nb01 + i2 * nb02 + i3 * nb03);
            dst[i] = v * scale + bias;
        });
}

inline void ggml_sycl_op_scale(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    float scale;
    float bias;
    memcpy(&scale, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&bias,  (float *) dst->op_params + 1, sizeof(float));

    if (ggml_is_contiguous(dst->src[0]) && ggml_is_contiguous(dst) && ggml_nelements(dst->src[0]) <= INT32_MAX) {
        scale_f32_sycl(src0_dd, dst_dd, scale, bias, ggml_nelements(dst->src[0]), main_stream);
    } else {
        const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
        const int64_t total = ne0 * ne1 * ne2 * ne3;
        if (total > 0) {
            const char * src0_c = static_cast<const char *>(dst->src[0]->data);
            char *       dst_c  = static_cast<char *>(dst->data);
            const size_t s_nb0 = dst->src[0]->nb[0], s_nb1 = dst->src[0]->nb[1], s_nb2 = dst->src[0]->nb[2], s_nb3 = dst->src[0]->nb[3];
            const size_t d_nb0 = dst->nb[0], d_nb1 = dst->nb[1], d_nb2 = dst->nb[2], d_nb3 = dst->nb[3];
            constexpr int64_t block_size = 256;
            const int64_t n_blocks = (total + block_size - 1) / block_size;
            main_stream->parallel_for(
                sycl::nd_range<1>(sycl::range<1>(n_blocks * block_size), sycl::range<1>(block_size)),
                [=](sycl::nd_item<1> item) {
                    const int64_t i = (int64_t) item.get_global_id(0);
                    if (i >= total) {
                        return;
                    }
                    const int64_t i0 = i % ne0;
                    const int64_t i1 = (i / ne0) % ne1;
                    const int64_t i2 = (i / (ne0 * ne1)) % ne2;
                    const int64_t i3 = i / (ne0 * ne1 * ne2);
                    const float x = *(const float *) (src0_c + i0 * s_nb0 + i1 * s_nb1 + i2 * s_nb2 + i3 * s_nb3);
                    *(float *) (dst_c + i0 * d_nb0 + i1 * d_nb1 + i2 * d_nb2 + i3 * d_nb3) = x * scale + bias;
                });
        }
    }
    /*
    DPCT1010:87: SYCL uses exceptions to report errors and does not use the
    error codes. The call was replaced with 0. You need to rewrite this code.
    */
    SYCL_CHECK(0);
}

static void ggml_sycl_set_peer_access(const int n_tokens, [[maybe_unused]] int main_device) {
    static bool peer_access_enabled = false;

    const bool enable_peer_access = n_tokens <= GGML_SYCL_PEER_MAX_BATCH_SIZE;

    if (peer_access_enabled == enable_peer_access) {
        return;
    }

#ifdef NDEBUG
    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        SYCL_CHECK(ggml_sycl_set_device(i));
    }

    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        SYCL_CHECK(ggml_sycl_set_device(i));

        for (int id_other = 0; id_other < ggml_sycl_info().device_count; ++id_other) {
            if (i == id_other) {
                continue;
            }
            if (i != main_device && id_other != main_device) {
                continue;
            }

            // int can_access_peer;
            // SYCL_CHECK(syclDeviceCanAccessPeer(&can_access_peer, id, id_other));
            // if (can_access_peer) {
            //     if (enable_peer_access) {
            //         SYCL_CHECK(syclDeviceEnablePeerAccess(id_other, 0));
            //     } else {
            //         SYCL_CHECK(syclDeviceDisablePeerAccess(id_other));
            //     }
            // }
        }
    }
#endif // NDEBUG

    peer_access_enabled = enable_peer_access;
}

template <template <int> typename quantize_f>
static char * ggml_sycl_get_or_quantize_q8_1(
        ggml_backend_sycl_context &  ctx,
        const float *                src1_ddf,
        size_t                       src1_nbytes,
        int64_t                      ne10,
        int64_t                      nrows1,
        int64_t                      padded_col_size,
        ggml_sycl_pool_alloc<char> & fallback_alloc,
        queue_ptr                    stream,
        const ggml_tensor *          dbg_dst) {
    const size_t q8_bytes = (size_t) nrows1 * (size_t) padded_col_size * sizeof(block_q8_1) / QK8_1;
    static const int enable_q8_cache = ggml_sycl_get_env("GGML_SYCL_Q8_1_CACHE", 1);
    constexpr size_t max_cache_bytes = 16ULL * 1024ULL * 1024ULL;
    constexpr int slot_idx = std::is_same_v<quantize_f<1>, quantize_and_reorder_q8_1_soa<1>> ? 1 : 0;

    if (enable_q8_cache && !g_ggml_sycl_recording_graph && q8_bytes > 0 && q8_bytes <= max_cache_bytes &&
        stream == ctx.stream()) {
        auto & slot = ctx.q8_1_cache.slots[slot_idx];
        if (slot.valid && slot.src1_ptr == src1_ddf && slot.ne10 == ne10 &&
            slot.nrows1 == nrows1 && slot.padded_col_size == padded_col_size) {
            return (char *) slot.dev_buf;
        }
        void * cbuf = slot.ensure_buf(q8_bytes, stream);
        if (cbuf != nullptr) {
            scope_op_debug_print scope_dbg_print("ggml_sycl_op_mul_mat", "/quantize_row_q8_1_sycl", dbg_dst,
                                                 /*num_src=*/2, " : converting src1 to Q8_1");
            quantize_row_q8_1_sycl<quantize_f>(src1_ddf, (char *) cbuf, (int) ne10, (int) nrows1,
                                               (int) padded_col_size, stream);
            slot.src1_ptr        = src1_ddf;
            slot.src1_bytes      = src1_nbytes;
            slot.ne10            = ne10;
            slot.nrows1          = nrows1;
            slot.padded_col_size = padded_col_size;
            slot.valid           = true;
            return (char *) slot.dev_buf;
        }
    }

    char * ptr = fallback_alloc.alloc(ctx.pool(), q8_bytes);
    scope_op_debug_print scope_dbg_print("ggml_sycl_op_mul_mat", "/quantize_row_q8_1_sycl", dbg_dst,
                                         /*num_src=*/2, " : converting src1 to Q8_1");
    quantize_row_q8_1_sycl<quantize_f>(src1_ddf, ptr, (int) ne10, (int) nrows1, (int) padded_col_size, stream);
    return ptr;
}

template <template <int> typename quantize_f>
static void ggml_sycl_op_mul_mat(ggml_backend_sycl_context & ctx, const ggml_tensor *src0,
                                 const ggml_tensor *src1, ggml_tensor *dst,
                                 ggml_sycl_op_mul_mat_t op) try {

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne);

    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne);
    const int64_t nrows1 = ggml_nrows(src1);

    GGML_ASSERT(ne03 == ne13);

    const int64_t ne0 = dst->ne[0];
    const int64_t ne1 = dst->ne[1];

    const int nb2 = dst->nb[2];
    const int nb3 = dst->nb[3];

    GGML_ASSERT(!ggml_backend_buffer_is_sycl_split(dst->buffer));
    GGML_ASSERT(!ggml_backend_buffer_is_sycl_split(src1->buffer));

    GGML_ASSERT(ne12 >= ne02 && ne12 % ne02 == 0);

    const int64_t i02_divisor = ne12 / ne02;

    const size_t src0_ts = ggml_type_size(src0->type);
    const size_t src0_bs = ggml_blck_size(src0->type);
    const size_t q8_1_ts = sizeof(block_q8_1);
    const size_t q8_1_bs = QK8_1;

    ggml_tensor_extra_gpu * src0_extra = (ggml_tensor_extra_gpu *) src0->extra;

    const bool src0_is_contiguous = ggml_is_contiguous(src0);
    const bool src1_is_contiguous = ggml_is_contiguous(src1);

    int64_t src1_padded_col_size = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const bool split = ggml_backend_buffer_is_sycl_split(src0->buffer);
    GGML_ASSERT(!(split && ne02 > 1));
    GGML_ASSERT(!(split && ne03 > 1));
    GGML_ASSERT(!(split && ne02 < ne12));

    std::array<float, GGML_SYCL_MAX_DEVICES> tensor_split;
    if (split) {
        // TODO: check that src0->buffer->buft is a split buffer type, replace GGML_BACKEND_TYPE_GPU_SPLIT check
        // GGML_ASSERT(src0->buffer != nullptr && src0->buffer->buft == ...);
        ggml_backend_sycl_split_buffer_type_context * buft_ctx = (ggml_backend_sycl_split_buffer_type_context *) src0->buffer->buft->context;
        tensor_split = buft_ctx->tensor_split;
    }

    struct dev_data {
        ggml_sycl_pool_alloc<char> src0_dd_alloc;
        ggml_sycl_pool_alloc<float> src1_ddf_alloc;
        ggml_sycl_pool_alloc<char> src1_ddq_alloc;
        ggml_sycl_pool_alloc<float> dst_dd_alloc;

        char *src0_dd = nullptr;
        float *src1_ddf = nullptr; // float
        char *src1_ddq = nullptr;  // q8_1
        float *dst_dd = nullptr;

        int64_t row_low;
        int64_t row_high;
    };

    dev_data dev[GGML_SYCL_MAX_DEVICES];

    int used_devices = 0;
    queue_ptr main_stream = ctx.stream();

    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        // by default, use all rows
        dev[i].row_low  = 0;
        dev[i].row_high = ne01;

        // for multi GPU, get the row boundaries from tensor split
        // and round to mul_mat_q tile sizes
        if (split) {
            const int64_t rounding = get_row_rounding(src0->type, tensor_split);

            if (i != 0) {
                dev[i].row_low  = ne01*tensor_split[i];
                if (dev[i].row_low < ne01) {
                    dev[i].row_low -= dev[i].row_low % rounding;
                }
            }

            if (i != ggml_sycl_info().device_count - 1) {
                dev[i].row_high  = ne01*tensor_split[i + 1];
                if (dev[i].row_high < ne01) {
                    dev[i].row_high -= dev[i].row_high % rounding;
                }
            }
        }
    }

    constexpr bool quantize_enabled = !std::is_same_v<quantize_f<QK8_1 / WARP_SIZE>,
                                                      no_quantize_q8_1<QK8_1 / WARP_SIZE>>;
    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        if ((!split && i != ctx.device) || dev[i].row_low == dev[i].row_high) {
            continue;
        }

        used_devices++;

        const bool src1_on_device = i == ctx.device;
        const bool  dst_on_device = i == ctx.device;

        ggml_sycl_set_device(i);
        queue_ptr stream = ctx.stream(i, 0);

        if (src0_is_contiguous) {
            // a split tensor keeps its rows in the per-device slices of the tensor extra
            dev[i].src0_dd = split ? (char *) src0_extra->data_device[i] : (char *) src0->data;
        } else {
            dev[i].src0_dd = dev[i].src0_dd_alloc.alloc(ctx.pool(i), ggml_nbytes(src0));
        }

        if (src1_on_device && src1_is_contiguous) {
            dev[i].src1_ddf = (float *) src1->data;
        } else {
            dev[i].src1_ddf = dev[i].src1_ddf_alloc.alloc(ctx.pool(i), ggml_nelements(src1));
        }

        if constexpr(quantize_enabled) {
            if (!split && src1_on_device && src1_is_contiguous) {
                try {
                    dev[i].src1_ddq = ggml_sycl_get_or_quantize_q8_1<quantize_f>(
                        ctx, dev[i].src1_ddf, ggml_nbytes(src1), ne10, nrows1, src1_padded_col_size,
                        dev[i].src1_ddq_alloc, stream, dst);
                } catch (sycl::exception const &exc) {
                    std::cerr << "Quantize_row_q8_1_sycl error" << exc.what() << "Exception caught at file:" << __FILE__
                              << ", line:" << __LINE__ << std::endl;
                    std::exit(1);
                }
            } else {
                dev[i].src1_ddq = dev[i].src1_ddq_alloc.alloc(ctx.pool(i), nrows1*src1_padded_col_size*q8_1_ts/q8_1_bs);
                if (src1_on_device && src1_is_contiguous) {
                    scope_op_debug_print scope_dbg_print(__func__, "/quantize_row_q8_1_sycl", dst,
                                                         /*num_src=*/2, " : converting src1 to Q8_1");
                    try {
                        quantize_row_q8_1_sycl<quantize_f>(dev[i].src1_ddf, dev[i].src1_ddq, ne10, nrows1, src1_padded_col_size, stream);
                    } catch (sycl::exception const &exc) {
                        std::cerr << "Quantize_row_q8_1_sycl error" << exc.what() << "Exception caught at file:" << __FILE__
                                  << ", line:" << __LINE__ << std::endl;
                        std::exit(1);
                    }
                }
            }
        }

        if (dst_on_device) {
            dev[i].dst_dd = (float *) dst->data;
        } else {
            const size_t size_dst_ddf = split ? (dev[i].row_high - dev[i].row_low)*ne1 : ggml_nelements(dst);
            dev[i].dst_dd = dev[i].dst_dd_alloc.alloc(ctx.pool(i), size_dst_ddf);
        }
    }

    // if multiple devices are used they need to wait for the main device
    // here an event is recorded that signals that the main device has finished calculating the input data
    if (split && used_devices > 1) {
        ggml_sycl_set_device(ctx.device);
        SYCL_CHECK(CHECK_TRY_ERROR(
            *src0_extra->events[ctx.device][0] =
                ctx.stream()->ext_oneapi_submit_barrier()));
    }

    const int64_t src1_col_stride = split && used_devices > 1 ? MUL_MAT_SRC1_COL_STRIDE : ne11;
    for (int64_t src1_col_0 = 0; src1_col_0 < ne11; src1_col_0 += src1_col_stride) {
        const int64_t is = split ? (src1_col_0/src1_col_stride) % GGML_SYCL_MAX_STREAMS : 0;
        const int64_t src1_ncols = src1_col_0 + src1_col_stride > ne11 ? ne11 - src1_col_0 : src1_col_stride;
        for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
            if ((!split && i != ctx.device) || dev[i].row_low == dev[i].row_high) {
                continue;
            }

            const bool src1_on_device = i == ctx.device;
            const bool  dst_on_device = i == ctx.device;
            const int64_t row_diff = dev[i].row_high - dev[i].row_low;

            ggml_sycl_set_device(i);
            queue_ptr stream = ctx.stream(i, is);

            // wait for main GPU data if necessary
            if (split && (i != ctx.device || is != 0)) {
                SYCL_CHECK(CHECK_TRY_ERROR(stream->ext_oneapi_submit_barrier(
                    {*src0_extra->events[ctx.device][0]})));
            }

            for (int64_t i0 = 0; i0 < ne13*ne12; ++i0) {
                const int64_t i03 = i0 / ne12;
                const int64_t i02 = i0 % ne12;

                const size_t src1_ddq_i_offset = (i0*ne11 + src1_col_0) * src1_padded_col_size*q8_1_ts/q8_1_bs;

                // for split tensors the data begins at i0 == i0_offset_low
                char  *  src0_dd_i =  dev[i].src0_dd + (i0/i02_divisor) * (ne01*ne00*src0_ts)/src0_bs;
                float * src1_ddf_i = (float *) ((char *) dev[i].src1_ddf +
                    (i0*ne11 + src1_col_0) * ne10 * ggml_type_size(src1->type));
                char  * src1_ddq_i = dev[i].src1_ddq +  src1_ddq_i_offset;
                float *   dst_dd_i =   dev[i].dst_dd + (i0*ne1  + src1_col_0) * (dst_on_device ? ne0 : row_diff);

                // the main device memory buffer can be on VRAM scratch, with space for all partial results
                // in that case an offset on dst_ddf_i is needed
                if (i == ctx.device) {
                    dst_dd_i += dev[i].row_low; // offset is 0 if no tensor split
                }

                // copy src0, src1 to device if necessary
                if (src1_is_contiguous) {
                    if (i != ctx.device) {
                        if constexpr (quantize_enabled) {
                            char * src1_ddq_i_source = dev[ctx.device].src1_ddq + src1_ddq_i_offset;
                            SYCL_CHECK(
                                CHECK_TRY_ERROR(stream
                                                    ->memcpy(src1_ddq_i, src1_ddq_i_source,
                                                             src1_ncols * src1_padded_col_size * q8_1_ts / q8_1_bs)
                                                    .wait()));
                        } else {
                            // src1 is not split, on the main device it lives at dev[ctx.device].src1_ddf
                            const char * src1_ddf_i_source = (const char *) dev[ctx.device].src1_ddf +
                                (i0 * ne11 + src1_col_0) * ne10 * ggml_type_size(src1->type);

                            SYCL_CHECK(
                                CHECK_TRY_ERROR(dev2dev_memcpy(i, *stream, ctx.device, *main_stream, src1_ddf_i, src1_ddf_i_source,
                                                               src1_ncols * ne10 * ggml_type_size(src1->type))));
                        }
                    }
                } else {
                    if (src1_on_device) {
                        SYCL_CHECK(ggml_sycl_cpy_tensor_2d(src1_ddf_i, src1, i03, i02, src1_col_0,
                                                           src1_col_0 + src1_ncols, stream));
                    } else {
                        GGML_ABORT("src1 is non-contiguous and not on device");
                    }

                    if constexpr (quantize_enabled) {
                        scope_op_debug_print scope_dbg_print(__func__, "/quantize_row_q8_1_sycl", dst,
                                                             /*num_src=*/2, " : converting src1 to Q8_1");
                        try {
                            quantize_row_q8_1_sycl<quantize_f>(src1_ddf_i, src1_ddq_i, ne10, src1_ncols,
                                                               src1_padded_col_size, stream);
                        } catch (const sycl::exception & exc) {
                            std::cerr << "Quantize_row_q8_1_sycl error" << exc.what()
                                      << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
                            std::exit(1);
                        }
                    }
                }

                if (src1_col_0 == 0 && !src0_is_contiguous && i02 % i02_divisor == 0) {
                    SYCL_CHECK(ggml_sycl_cpy_tensor_2d(src0_dd_i, src0, i03, i02/i02_divisor, dev[i].row_low, dev[i].row_high, stream));
                }
                if (src1->type == GGML_TYPE_F16) {
                    src1_padded_col_size = (i0 * ne11 + src1_col_0) * ne10;
                }
                // do the computation
                SYCL_CHECK(CHECK_TRY_ERROR(op(ctx, src0, src1, dst, src0_dd_i, src1_ddf_i, src1_ddq_i, dst_dd_i,
                    dev[i].row_low, dev[i].row_high, src1_ncols, src1_padded_col_size, stream)));

                // copy dst to host or other device if necessary
                if (!dst_on_device) {
                    void * dst_off_device = dst->data;
                    if (split) {
                        // src0 = weight matrix is saved as a transposed matrix for better memory layout.
                        // dst is NOT transposed.
                        // The outputs of matrix matrix multiplications can therefore NOT simply be concatenated for >1 GPU.
                        // Instead they need to be copied to the correct slice in ne0 = dst row index.
                        // If dst is a vector with ne0 == 1 then you don't have to do this but it still produces correct results.
                        float * dhf_dst_i = (float *) ((char *) dst_off_device + i02*nb2 + i03*nb3);
                        GGML_ASSERT(dst->nb[1] == ne0*sizeof(float));
                        dhf_dst_i += src1_col_0*ne0 + dev[i].row_low;

                        SYCL_CHECK(CHECK_TRY_ERROR(dpct::async_dpct_memcpy(
                            dhf_dst_i, ne0 * sizeof(float), dst_dd_i,
                            row_diff * sizeof(float), row_diff * sizeof(float),
                            src1_ncols, dpct::device_to_device, *stream)));
                    } else {
                        float * dhf_dst_i = (float *) ((char *) dst_off_device + i02*nb2 + i03*nb3);
                        GGML_ASSERT(dst->nb[1] == ne0*sizeof(float));
                        dhf_dst_i += src1_col_0*ne0;
                        SYCL_CHECK(CHECK_TRY_ERROR(
                            stream->memcpy(dhf_dst_i, dst_dd_i,
                                           src1_ncols * ne0 * sizeof(float)).wait()));
                    }
                }

                // add event for the main device to wait on until other device is done
                if (split && (i != ctx.device || is != 0)) {
                    SYCL_CHECK(CHECK_TRY_ERROR(
                        *src0_extra->events[i][is] =
                            stream->ext_oneapi_submit_barrier()));
                }
            }
        }
    }

    // main device waits for all other devices to be finished
    if (split && ggml_sycl_info().device_count > 1) {
        int64_t is_max = (ne11 + MUL_MAT_SRC1_COL_STRIDE - 1) / MUL_MAT_SRC1_COL_STRIDE;
        is_max = is_max <= GGML_SYCL_MAX_STREAMS ? is_max : GGML_SYCL_MAX_STREAMS;

        ggml_sycl_set_device(ctx.device);
        for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
            if (dev[i].row_low == dev[i].row_high) {
                continue;
            }
            for (int64_t is = 0; is < is_max; ++is) {
                SYCL_CHECK(CHECK_TRY_ERROR(
                    ctx.stream()->ext_oneapi_submit_barrier(
                        {*src0_extra->events[i][is]})));
            }
        }
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_sycl_repeat_back(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_repeat_back(ctx, dst);
}

static void ggml_sycl_get_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    ggml_sycl_op_get_rows(ctx, dst);
}

static void ggml_sycl_get_rows_back(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    ggml_sycl_op_get_rows_back(ctx, dst);
}

static void ggml_sycl_norm(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_norm(ctx, dst);
}

static void ggml_sycl_rms_norm(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_rms_norm(ctx, dst);
}

static void ggml_sycl_rms_norm_back(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    ggml_sycl_op_rms_norm_back(ctx, dst);
}

static void ggml_sycl_l2_norm(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_l2_norm(ctx, dst);
}

static void ggml_sycl_group_norm(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_group_norm(ctx, dst);
}

static void ggml_sycl_mul_mat_vec_p021(ggml_backend_sycl_context & ctx, const ggml_tensor *src0,
                                       const ggml_tensor *src1,
                                       ggml_tensor *dst) try {
    GGML_ASSERT(ggml_is_permuted(src0) && ggml_is_permuted(src1));
    GGML_ASSERT(!ggml_backend_buffer_is_sycl_split(src0->buffer));
    GGML_ASSERT(src0->nb[0] <= src0->nb[1] && src0->nb[2] <= src0->nb[3]); // 0213 permutation
    GGML_ASSERT(src1->nb[0] <= src1->nb[1] && src1->nb[2] <= src1->nb[3]); // 0213 permutation
    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];

    const int64_t ne12 = src1->ne[2];

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    queue_ptr main_stream = ctx.stream();

    void  * src0_ddq = src0->data;
    float * src1_ddf = (float *) src1->data;
    float * dst_ddf  = (float *) dst->data;

    ggml_mul_mat_p021_f16_f32_sycl(src0_ddq, src1_ddf, dst_ddf, ne00, ne01, ne02, ne12, main_stream);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_sycl_mul_mat_vec_nc(ggml_backend_sycl_context & ctx, const ggml_tensor *src0,
                                     const ggml_tensor *src1,
                                     ggml_tensor *dst) try {
    GGML_ASSERT(!ggml_is_transposed(src0));
    GGML_ASSERT(!ggml_is_transposed(src1));
    GGML_ASSERT(!ggml_backend_buffer_is_sycl_split(src0->buffer));
    GGML_ASSERT(src0->type == GGML_TYPE_F16
#ifdef GGML_SYCL_HAS_BF16
                || src0->type == GGML_TYPE_BF16
#endif
    );
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->ne[1] == 1);
    GGML_ASSERT(src1->ne[3] == 1);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];

    const int64_t ne12 = src1->ne[2];
    const int64_t nb12 = src1->nb[2];

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    queue_ptr main_stream = ctx.stream();

    const void * src0_ddq = src0->data;
    float * src1_ddf = (float *) src1->data;
    float * dst_ddf  = (float *) dst->data;

#ifdef GGML_SYCL_HAS_BF16
    if (src0->type == GGML_TYPE_BF16) {
        const int64_t stride0_x = src0->nb[0] / sizeof(sycl::ext::oneapi::bfloat16);
        const int64_t stride1_x = src0->nb[1] / sizeof(sycl::ext::oneapi::bfloat16);
        const int64_t stride2_x = src0->nb[2] / sizeof(sycl::ext::oneapi::bfloat16);
        const int64_t stride3_x = src0->nb[3] / sizeof(sycl::ext::oneapi::bfloat16);
        const int64_t channel_stride_y = nb12 / sizeof(float);
        ggml_mul_mat_vec_nc_bf16_f32_sycl(src0_ddq, src1_ddf, dst_ddf, ne00, ne01,
                                           stride0_x, stride1_x, stride2_x, stride3_x,
                                           ne02, ne12, channel_stride_y, main_stream);
        return;
    }
#endif

    const int64_t stride0_x = src0->nb[0] / sizeof(sycl::half);
    const int64_t stride1_x = src0->nb[1] / sizeof(sycl::half);
    const int64_t stride2_x = src0->nb[2] / sizeof(sycl::half);
    const int64_t stride3_x = src0->nb[3] / sizeof(sycl::half);

    const int64_t channel_stride_y = nb12 / sizeof(float);

    ggml_mul_mat_vec_nc_f16_f32_sycl(src0_ddq, src1_ddf, dst_ddf, ne00, ne01,
                                     stride0_x, stride1_x, stride2_x, stride3_x,
                                     ne02, ne12, channel_stride_y, main_stream);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void k_compute_batched_ptrs(const void * src0_data, const void * src1_data, void * dst,
                                   const void ** ptrs_src, void ** ptrs_dst, int64_t ne12, int64_t ne13, int64_t ne23,
                                   size_t nb02, size_t nb03, size_t nb12, size_t nb13, size_t nbd2, size_t nbd3,
                                   int64_t r2, int64_t r3, const sycl::nd_item<3> & item_ct1) {
    const int64_t i13 = item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    const int64_t i12 = item_ct1.get_group(1) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    const uint8_t * src0_bytes = static_cast<const uint8_t *>(src0_data);
    const uint8_t * src1_bytes = static_cast<const uint8_t *>(src1_data);
    uint8_t *       dst_bytes  = static_cast<uint8_t *>(dst);

    ptrs_src[0 * ne23 + i12 + i13 * ne12] = src0_bytes + i02 * nb02 + i03 * nb03;
    ptrs_src[1 * ne23 + i12 + i13 * ne12] = src1_bytes + i12 * nb12 + i13 * nb13;
    ptrs_dst[0 * ne23 + i12 + i13 * ne12] = dst_bytes + i12 * nbd2 + i13 * nbd3;
}

template <typename scalar_t = sycl::half>
static void ggml_sycl_mul_mat_batched_sycl(ggml_backend_sycl_context & ctx, const ggml_tensor * src0,
                                           const ggml_tensor * src1, ggml_tensor * dst) try {
    constexpr bool is_f16 = std::is_same_v<scalar_t, sycl::half>;
    constexpr ggml_type input_type = is_f16 ? GGML_TYPE_F16 : GGML_TYPE_BF16;
    constexpr dpct::library_data_t mkl_input_type = is_f16 ? dpct::library_data_t::real_half :
                                                             dpct::library_data_t::real_bfloat16;
    GGML_ASSERT(!ggml_is_transposed(src0));
    GGML_ASSERT(!ggml_is_transposed(src1));
    GGML_ASSERT(!ggml_backend_buffer_is_sycl_split(src0->buffer));
    GGML_ASSERT(src0->type == input_type);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    // TODO: see https://github.com/ggml-org/llama.cpp/pull/13155
    // Batched mul_mat requires a rewrite to support both oneDNN and non-contiguous dst
    GGML_ASSERT(ggml_is_contiguous(dst));

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    queue_ptr queue = ctx.stream();

    if constexpr (is_f16) {
        dpct::has_capability_or_fail(queue->get_device(), { sycl::aspect::fp16 });
    }

    const scalar_t * src0_data = static_cast<const scalar_t *>(src0->data);
    float *          dst_ddf   = static_cast<float *>(dst->data);

    const scalar_t * src1_data = static_cast<const scalar_t *>(src1->data);
#if GGML_SYCL_DNNL
    const size_t     type_size_src0 = ggml_type_size(src0->type);
#endif
    const size_t     type_size_src1 = ggml_type_size(src1->type);

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    // SRC1 strides
    int64_t                        s11 = nb11 / type_size_src1;
    int64_t                        s12 = nb12 / type_size_src1;
    int64_t                        s13 = nb13 / type_size_src1;
    ggml_sycl_pool_alloc<scalar_t> src1_alloc(ctx.pool());

    if (src1->type != input_type) {
        scope_op_debug_print scope_dbg_print(__func__, is_f16 ? "/to_fp16_sycl" : "/to_bf16_sycl", dst, /*num_src=*/2,
                                             is_f16 ? " : converting src1 to fp16" : " : converting src1 to bf16");

#if GGML_SYCL_DNNL
        // iterate tensor dims and find the slowest moving dim and stride
        int last_dim=0;
        int last_str=0;
        size_t largest_str=0;
        for(int i = 0; i< 4; i++){
            // last stride is always the largest
            if(src1->nb[i] == largest_str){
                if(src1->ne[last_dim] == 1){
                    last_str = i;
                    last_dim = i;
                }
            }
            if(src1->nb[i] > largest_str){
                largest_str = src1->nb[i];
                last_str = i;
                last_dim = i;
            }
        }
        // oneDNN handles strided data and does not need overhead of ggml_get_to_fp16_nc_sycl
        const int64_t ne_src1 = std::max<int64_t>(ggml_nbytes(src1), src1->nb[last_str] * src1->ne[last_dim]) / type_size_src1;
        src1_alloc.alloc(ne_src1);
        if constexpr (is_f16) {
            const to_fp16_sycl_t to_fp16_sycl = ggml_get_to_fp16_sycl(src1->type, dst);
            GGML_ASSERT(to_fp16_sycl != nullptr);
            to_fp16_sycl(src1_data, src1_alloc.get(), ne_src1, queue);
        }
#ifdef GGML_SYCL_HAS_BF16
        else {
            const to_bf16_sycl_t to_bf16_sycl = ggml_get_to_bf16_sycl(src1->type, dst);
            GGML_ASSERT(to_bf16_sycl != nullptr);
            to_bf16_sycl(src1_data, src1_alloc.get(), ne_src1, queue);
        }
#endif
        // same element layout as src1, so s11, s12, s13 still apply (also for oneMKL when oneDNN is disabled at runtime)
        src1_data = src1_alloc.get();
# else
        if constexpr (is_f16) {
            const int64_t ne_src1 = ggml_nelements(src1);
            src1_alloc.alloc(ne_src1);
            const to_fp16_nc_sycl_t to_fp16_nc_sycl = ggml_get_to_fp16_nc_sycl(src1->type);
            GGML_ASSERT(to_fp16_nc_sycl != nullptr);
            to_fp16_nc_sycl(src1_data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, queue);

            src1_data = src1_alloc.get();
            s11       = ne10;
            s12       = ne11 * s11;
            s13       = ne12 * s12;

            is_src1_cont_2 = true;
        }
#ifdef GGML_SYCL_HAS_BF16
        else {
            const int64_t ne_src1 = ggml_nbytes(src1) / type_size_src1;
            src1_alloc.alloc(ne_src1);
            const to_bf16_sycl_t to_bf16_sycl = ggml_get_to_bf16_sycl(src1->type, dst);
            GGML_ASSERT(to_bf16_sycl != nullptr);
            to_bf16_sycl(src1_data, src1_alloc.get(), ne_src1, queue);
            src1_data = src1_alloc.get();
        }
#endif
#endif
    }

    dpct::library_data_t mkl_compute_type = dpct::library_data_t::real_float;
    dpct::library_data_t mkl_data_type    = dpct::library_data_t::real_float;

    // dst strides
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    const float alpha_f32 = 1.0f;
    const float beta_f32  = 0.0f;

    const void * alpha = &alpha_f32;
    const void * beta  = &beta_f32;

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);
    GGML_ASSERT(ne01 == static_cast<int64_t>(nb1/nb0));
    GGML_ASSERT(ne10 == ne00);

    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

#if GGML_SYCL_DNNL
    if (g_ggml_sycl_enable_dnn && ggml_sycl_dnnl_has_optimized_gemm(ggml_sycl_get_device())) {
            int64_t str_a0 = nb00 / type_size_src0;
            int64_t str_a1 = nb01 / type_size_src0;
            int64_t str_a2 = nb02 / type_size_src0;

            int64_t str_b0 = nb10 / type_size_src1;
            int64_t str_b1 = nb11 / type_size_src1;
            int64_t str_b2 = nb12 / type_size_src1;

            auto launch_gemm_for_batches =
                [&ctx, queue](const scalar_t * src0, const scalar_t * src1, float * dst, int64_t a0, int64_t a1,
                              int64_t batcha, int64_t /*b0*/, int64_t b1, int64_t batchb, int64_t sa0, int64_t sa1,
                              int64_t sa2, int64_t sb0, int64_t sb1, int64_t sb2, int64_t /*sd2*/) {
                    DnnlGemmWrapper::gemm(ctx, a1, b1, a0, src0, DnnlGemmWrapper::to_dt<scalar_t>(), sa0, sa1, sa2,
                                          src1, DnnlGemmWrapper::to_dt<scalar_t>(), sb0, sb1, sb2, dst,
                                          DnnlGemmWrapper::to_dt<float>(), queue, batcha, batchb);
                };

            const bool cont_batches_dim2_a = nb02 * ne02 == nb03;
            const bool cont_batches_dim2_b = nb12 * ne12 == nb13;
            const bool cont_batches_dim3_a = ne02 == 1 && nb02 * ne01 == nb03;
            const bool cont_batches_dim3_b = ne12 == 1 && nb12 * ne11 == nb13;
            if (cont_batches_dim2_a && cont_batches_dim2_b) {
                // A batch is considered contiguous if the dimension 2 is not strided
                int64_t batches0 = ne02 * ne03;
                int64_t batches1 = ne12 * ne13;
                launch_gemm_for_batches(src0_data, src1_data, dst_ddf, ne00, ne01, batches0,
                        ne10, ne11, batches1, str_a0, str_a1, str_a2, str_b0, str_b1,
                        str_b2, nb2 / sizeof(float));
            } else if (cont_batches_dim3_a && cont_batches_dim3_b) {
                // This case is similar to the one above with the difference that only the batch in dimension 3 is used and the dimension 2 is of size 1.
                int64_t batches0 = ne02 * ne03;
                int64_t batches1 = ne12 * ne13;
                int64_t str_a3 = nb03 / type_size_src0;
                int64_t str_b3 = nb13 / type_size_src1;
                launch_gemm_for_batches(src0_data, src1_data, dst_ddf, ne00, ne01, batches0,
                        ne10, ne11, batches1, str_a0, str_a1, str_a3, str_b0, str_b1,
                        str_b3, nb2 / sizeof(float));
            } else {
                for (int64_t b_a = 0; b_a < ne03; b_a++) {
                    const scalar_t * src0_shifted
                            = src0_data + (nb03 * b_a / type_size_src0);
                    const scalar_t * src1_shifted
                            = src1_data + (nb13 * b_a / type_size_src1);
                    float *dst_shifted = dst_ddf + (nb3 * b_a / sizeof(float));
                    int64_t batches0 = ne02;
                    int64_t batches1 = ne12;
                    launch_gemm_for_batches(src0_shifted, src1_shifted, dst_shifted,
                            ne00, ne01, batches0, ne10, ne11, batches1, str_a0, str_a1,
                            str_a2, str_b0, str_b1, str_b2, nb2 / sizeof(float));
                }
            }

    }
    else
#endif
    {
        if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
            // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
            const int64_t sma = ne02 == 1 ? nb03/nb00 : nb02/nb00;
            const int64_t smb = ne12 == 1 ? s13       : s12;

            // there is no broadcast and src0, src1 are contiguous across dims 2, 3
            SYCL_CHECK(CHECK_TRY_ERROR(dpct::gemm_batch(*queue, oneapi::mkl::transpose::trans,
                                                        oneapi::mkl::transpose::nontrans, ne01, ne11, ne10, alpha,
                                                        src0_data, mkl_input_type, nb01 / nb00, sma,
                                                        src1_data, mkl_input_type, s11, smb, beta, dst_ddf,
                                                        mkl_data_type, ne0, ne1 * ne0, ne12 * ne13, mkl_compute_type)));
        } else {
            const int ne23 = ne12 * ne13;

            ggml_sycl_pool_alloc<const void *>         ptrs_src(ctx.pool(), 2 * ne23);
            ggml_sycl_pool_alloc<void *>               ptrs_dst(ctx.pool(), 1 * ne23);
            ggml_sycl_pool_alloc<matrix_info_t<float>> matrix_info(ctx.host_pool(), 1);

            sycl::range<3> block_dims(1, ne12, ne13);
            queue->submit([&](sycl::handler & cgh) {
                const void ** ptrs_src_get = ptrs_src.get();
                void **       ptrs_dst_get = ptrs_dst.get();
                size_t        nb12_scaled  = s12 * sizeof(scalar_t);
                size_t        nb13_scaled  = s13 * sizeof(scalar_t);
                cgh.parallel_for(sycl::nd_range<3>(block_dims, block_dims), [=](sycl::nd_item<3> item_ct1) {
                    k_compute_batched_ptrs(src0_data, src1_data, dst_ddf, ptrs_src_get, ptrs_dst_get, ne12, ne13, ne23, nb02,
                                           nb03, nb12_scaled, nb13_scaled, nbd2, nbd3, r2, r3, item_ct1);
                });
            });

            SYCL_CHECK(CHECK_TRY_ERROR(dpct::gemm_batch(
                *queue, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans, ne01, ne11, ne10, alpha,
                (const void **) (ptrs_src.get() + 0 * ne23), mkl_input_type, nb01 / nb00,
                (const void **) (ptrs_src.get() + 1 * ne23), mkl_input_type, s11, beta,
                (void **) (ptrs_dst.get() + 0 * ne23), mkl_data_type, ne0, ne23, mkl_compute_type, matrix_info.get())));
        }
    }
} catch (const sycl::exception & exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
}

static bool can_use_mul_mat_batched_f32(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (ggml_backend_buffer_is_sycl_split(src0->buffer) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (src1->ne[2] * src1->ne[3] <= 1) {
        return false;
    }
    if (src0->nb[0] != sizeof(float) || src1->nb[0] != sizeof(float)) {
        return false;
    }
    if (src0->nb[1] % sizeof(float) != 0 || src1->nb[1] % sizeof(float) != 0 ||
        src0->nb[2] % sizeof(float) != 0 || src0->nb[3] % sizeof(float) != 0 ||
        src1->nb[2] % sizeof(float) != 0 || src1->nb[3] % sizeof(float) != 0) {
        return false;
    }
    if (src0->nb[1] < (size_t) src0->ne[0] * sizeof(float) ||
        src1->nb[1] < (size_t) src1->ne[0] * sizeof(float)) {
        return false;
    }
    if (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src1->ne[1] <= 0) {
        return false;
    }
    return true;
}

static void ggml_sycl_mul_mat_batched_f32(ggml_backend_sycl_context & ctx, const ggml_tensor * src0,
                                          const ggml_tensor * src1, ggml_tensor * dst) try {
    GGML_TENSOR_BINARY_OP_LOCALS
    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);
    GGML_ASSERT(ne10 == ne00);
    GGML_ASSERT(ne0 == ne01 && ne1 == ne11);

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    queue_ptr queue = ctx.stream();

    const float * src0_f = static_cast<const float *>(src0->data);
    const float * src1_f = static_cast<const float *>(src1->data);
    float *       dst_f  = static_cast<float *>(dst->data);

    const float alpha = 1.0f;
    const float beta  = 0.0f;

    const int64_t lda  = nb01 / sizeof(float);
    const int64_t ldb  = nb11 / sizeof(float);
    const int64_t ldc  = ne0;
    const int64_t r2   = ne12 / ne02;
    const int64_t r3   = ne13 / ne03;
    const int64_t ne23 = ne12 * ne13;

    // Fast direct SYCL kernel for tiny batched F32 GEMM (avoids ~180 us oneMKL gemm_batch overhead, e.g. DFlash2 selector).
    if (ne00 <= 512 && (ne00 % 4) == 0 && ne01 <= 256 && ne11 <= 128 && ne23 >= 1 && ne23 <= 256 && (ne23 * ne11 * ne01) <= 65536 &&
        ((uintptr_t) src0_f % 16) == 0 && ((uintptr_t) src1_f % 16) == 0 &&
        (lda % 4) == 0 && (ldb % 4) == 0 &&
        (nb02 % 16) == 0 && (nb03 % 16) == 0 && (nb12 % 16) == 0 && (nb13 % 16) == 0) {
        const int64_t k4     = ne00 / 4;
        const int64_t lda4   = lda / 4;
        const int64_t ldb4   = ldb / 4;
        const int64_t s02_4  = nb02 / 16;
        const int64_t s03_4  = nb03 / 16;
        const int64_t s12_4  = nb12 / 16;
        const int64_t s13_4  = nb13 / 16;
        const int64_t total_out = ne23 * ne11 * ne01;
        const sycl::float4 * a4 = (const sycl::float4 *) src0_f;
        const sycl::float4 * b4 = (const sycl::float4 *) src1_f;
        queue->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>((size_t) total_out * WARP_SIZE), sycl::range<1>(WARP_SIZE)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    const int64_t gid  = (int64_t) it.get_group(0);
                    const int     lane = (int) it.get_local_id(0);
                    const int64_t i0   = gid % ne01;
                    const int64_t tmp  = gid / ne01;
                    const int64_t i1   = tmp % ne11;
                    const int64_t ib   = tmp / ne11;
                    const int64_t i12  = ib % ne12;
                    const int64_t i13  = ib / ne12;
                    const int64_t i02  = i12 / r2;
                    const int64_t i03  = i13 / r3;
                    const sycl::float4 * pa = a4 + i03 * s03_4 + i02 * s02_4 + i0 * lda4;
                    const sycl::float4 * pb = b4 + i13 * s13_4 + i12 * s12_4 + i1 * ldb4;
                    float sum = 0.0f;
                    for (int64_t k = lane; k < k4; k += WARP_SIZE) {
                        sum += sycl::dot(pa[k], pb[k]);
                    }
                    sum = sycl::reduce_over_group(it.get_sub_group(), sum, sycl::plus<float>());
                    if (lane == 0) {
                        dst_f[ib * (ne1 * ne0) + i1 * ne0 + i0] = sum;
                    }
                });
        });
        return;
    }

    // Broadcast of a single src0 matrix over contiguous src1 batches collapses into one 2D SGEMM.
    const bool b_flat_2d = nb11 == (size_t) ne10 * sizeof(float) &&
                           nb12 == (size_t) ne11 * nb11 &&
                           (ne13 == 1 || nb13 == (size_t) ne12 * nb12);
    if (ne02 == 1 && ne03 == 1 && b_flat_2d && ne11 * ne23 <= INT32_MAX) {
        SYCL_CHECK(CHECK_TRY_ERROR(dpct::gemm(
            *queue, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
            (int) ne01, (int) (ne11 * ne23), (int) ne10, &alpha,
            src0_f, dpct::library_data_t::real_float, (int) lda,
            src1_f, dpct::library_data_t::real_float, (int) ldb, &beta,
            dst_f, dpct::library_data_t::real_float, (int) ldc,
            dpct::library_data_t::real_float)));
        return;
    }

    const bool a_strided_ok = (ne02 == 1 && ne03 == 1) || ne03 == 1 || ne02 == 1 || nb03 == (size_t) ne02 * nb02;
    const bool b_strided_ok = ne13 == 1 || ne12 == 1 || nb13 == (size_t) ne12 * nb12;
    if (a_strided_ok && b_strided_ok && ((r2 == 1 && r3 == 1) || (ne02 == 1 && ne03 == 1))) {
        const long long sma = (ne02 == 1 && ne03 == 1) ? 0LL : (long long) ((ne02 == 1 ? nb03 : nb02) / sizeof(float));
        const long long smb = (long long) ((ne12 == 1 ? nb13 : nb12) / sizeof(float));
        const long long smc = (long long) (ne1 * ne0);
        SYCL_CHECK(CHECK_TRY_ERROR(dpct::gemm_batch(
            *queue, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
            (int) ne01, (int) ne11, (int) ne10, &alpha,
            src0_f, dpct::library_data_t::real_float, (int) lda, sma,
            src1_f, dpct::library_data_t::real_float, (int) ldb, smb, &beta,
            dst_f, dpct::library_data_t::real_float, (int) ldc, smc,
            (int) ne23, dpct::library_data_t::real_float)));
        return;
    }

    // General broadcast / strided dim-3 fallback: fill pointer arrays on device and run one pointer-array gemm_batch.
    ggml_sycl_pool_alloc<const void *>         ptrs_src(ctx.pool(), 2 * ne23);
    ggml_sycl_pool_alloc<void *>               ptrs_dst(ctx.pool(), ne23);
    ggml_sycl_pool_alloc<matrix_info_t<float>> matrix_info(ctx.host_pool(), 1);

    const void ** ptrs_a = ptrs_src.get();
    const void ** ptrs_b = ptrs_src.get() + ne23;
    void **       ptrs_c = ptrs_dst.get();
    const size_t  s_nb02 = nb02, s_nb03 = nb03, s_nb12 = nb12, s_nb13 = nb13, s_nb2 = nb2, s_nb3 = nb3;
    queue->parallel_for(sycl::range<1>((size_t) ne23), [=](sycl::id<1> id) {
        const int64_t idx = (int64_t) id[0];
        const int64_t i13 = idx / ne12;
        const int64_t i12 = idx - i13 * ne12;
        const int64_t i03 = i13 / r3;
        const int64_t i02 = i12 / r2;
        ptrs_a[idx] = (const char *) src0_f + i02 * s_nb02 + i03 * s_nb03;
        ptrs_b[idx] = (const char *) src1_f + i12 * s_nb12 + i13 * s_nb13;
        ptrs_c[idx] = (char *) dst_f + i12 * s_nb2 + i13 * s_nb3;
    });

    SYCL_CHECK(CHECK_TRY_ERROR(dpct::gemm_batch(
        *queue, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
        (int) ne01, (int) ne11, (int) ne10, &alpha,
        ptrs_a, dpct::library_data_t::real_float, (int) lda,
        ptrs_b, dpct::library_data_t::real_float, (int) ldb, &beta,
        ptrs_c, dpct::library_data_t::real_float, (int) ldc,
        (int) ne23, dpct::library_data_t::real_float, matrix_info.get())));
} catch (const sycl::exception & exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
}

enum class mul_mat_algo {
    DMMV         = 0,
    MMVQ         = 1,
    MUL_MAT_SYCL = 2,
};

inline bool ggml_sycl_supports_mmq(enum ggml_type type) {
    // TODO: accuracy issues in MMQ
    GGML_UNUSED(type);
    return false;
}

inline bool ggml_sycl_supports_reorder_mul_mat_sycl(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
            return true;
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return !g_ggml_sycl_prioritize_dmmv;
        default:
            return false;
    }
}

inline bool ggml_sycl_supports_reorder_dmmv(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return true;
        default:
            return false;
    }
}

inline bool ggml_sycl_supports_reorder_mmvq(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

static bool ggml_sycl_supports_reorder_esimd(enum ggml_type type) {
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    switch (type) {
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
#else
    GGML_UNUSED(type);
    return false;
#endif
}

static bool ggml_sycl_supports_dmmv(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            return true;
        default:
            return false;
    }
}

// Helper functions to unify device memory allocation for both async and sync paths
static inline void * sycl_ext_malloc_device(dpct::queue_ptr stream, size_t size) {
    bool use_async = g_ggml_sycl_use_async_mem_op;
#if defined(GGML_SYCL_GRAPH) && SYCL_EXT_ONEAPI_ASYNC_MEMORY_ALLOC
    if (use_async) {
        // async_malloc throws on out-of-memory; return nullptr like the sync path so callers can fall back.
        void * ptr = nullptr;
        try {
            ptr = syclex::async_malloc(*stream, sycl::usm::alloc::device, size);
        } catch (const sycl::exception & e) {
            GGML_LOG_WARN("%s: async_malloc of %zu bytes failed: %s\n", __func__, size, e.what());
            ggml_sycl_memtrace_fail(GGML_SYCL_MEM_ASYNC, size);
            return nullptr;
        }
        ggml_sycl_memtrace_add(GGML_SYCL_MEM_ASYNC, ptr, size);
        return ptr;
    }
#else
    // If async allocation extension is not available, use_async should always be false.
    GGML_ASSERT(!use_async);
#endif
    return ggml_sycl_malloc_device(size, *stream);
}

static inline void sycl_ext_free(dpct::queue_ptr stream, void * ptr) {
    bool use_async = g_ggml_sycl_use_async_mem_op;
#if defined(GGML_SYCL_GRAPH) && SYCL_EXT_ONEAPI_ASYNC_MEMORY_ALLOC
    if (use_async) {
        ggml_sycl_memtrace_del(ptr);
        syclex::async_free(*stream, ptr);
        return;
    }
#else
    // If async allocation extension is not available, use_async should always be false.
    GGML_ASSERT(!use_async);
#endif
    ggml_sycl_free_device(ptr, *stream);
}

// RAII wrapper for temporary reorder buffers with optional host memory fallback.
// When device allocation fails and GGML_SYCL_HOST_MEM_FALLBACK is enabled,
// falls back to host memory so the reorder kernel can still run (over PCIe).
// Device access to host memory requires Linux kernel 6.8+ (Ubuntu 26.04+).
struct sycl_reorder_temp_buffer {
    void *          ptr  = nullptr;
    dpct::queue_ptr stream;

    sycl_reorder_temp_buffer(dpct::queue_ptr stream, size_t size) : stream(stream) {
        ptr = sycl_ext_malloc_device(stream, size);
#ifdef GGML_SYCL_HOST_MEM_FALLBACK
        if (!ptr) {
            ptr = sycl::malloc_host(size, *stream);
            if (ptr) {
                host_fallback = true;
                GGML_LOG_WARN("%s: device alloc of %zu bytes failed, using host memory fallback\n", __func__, size);
            }
        }
#endif
    }

    ~sycl_reorder_temp_buffer() {
        if (!ptr) {
            return;
        }
        if (host_fallback) {
            sycl::free(ptr, *stream);
        } else {
            sycl_ext_free(stream, ptr);
        }
    }

    explicit operator bool() const { return ptr != nullptr; }

    sycl_reorder_temp_buffer(const sycl_reorder_temp_buffer &)            = delete;
    sycl_reorder_temp_buffer & operator=(const sycl_reorder_temp_buffer &) = delete;

private:
    bool host_fallback = false;
};

// Reorder a 2D tensor of quantized blocks in place into [head of every block][tail of every block] without a
// full-size temporary copy. The head is the contiguous `head_bytes` at `head_offset` inside each block. Heads only
// move towards the front, so they are packed in chunks that never overwrite unread blocks. The tail overlaps
// blocks that are not packed yet, so `write_tail(x, ib, tail, nblocks)` first writes every block's remaining fields
// (in their final layout, relative to the start of the tail) into a side buffer that is copied to the end afterwards.
template <typename block_t, typename tail_fn_t>
static bool reorder_qw_planar(const char * name, uint8_t * data_device, size_t size, size_t head_offset,
                              size_t head_bytes, tail_fn_t write_tail, dpct::queue_ptr stream) {
    GGML_ASSERT(size % sizeof(block_t) == 0);
    GGML_ASSERT(head_offset + head_bytes <= sizeof(block_t));

    const int64_t nblocks    = size / sizeof(block_t);
    const size_t  tail_bytes = (sizeof(block_t) - head_bytes) * nblocks;

    sycl_reorder_temp_buffer tail_tmp(stream, tail_bytes);
    if (!tail_tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", name, tail_bytes);
        return false;
    }
    uint8_t * tail_buf = static_cast<uint8_t *>(tail_tmp.ptr);

    const size_t  max_chunk_bytes = 32u << 20;
    const int64_t chunk_blocks    = std::max<int64_t>(1, std::min<int64_t>(nblocks, max_chunk_bytes / sizeof(block_t)));
    sycl_reorder_temp_buffer tmp(stream, chunk_blocks * sizeof(block_t));
    if (!tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", name,
                      (size_t) chunk_blocks * sizeof(block_t));
        return false;
    }
    uint8_t * tmp_buf = static_cast<uint8_t *>(tmp.ptr);

    sycl::event event = stream->parallel_for(nblocks, [=](auto i) {
        const int64_t ib = i;
        write_tail(((const block_t *) data_device)[ib], ib, tail_buf, nblocks);
    });
    if (!g_ggml_sycl_use_async_mem_op) {
        event.wait_and_throw();
    }

    for (int64_t b0 = 0; b0 < nblocks; b0 += chunk_blocks) {
        const int64_t n_chunk = std::min(chunk_blocks, nblocks - b0);

        SYCL_CHECK(CHECK_TRY_ERROR(event = stream->memcpy(tmp_buf, data_device + b0 * sizeof(block_t),
                                                          n_chunk * sizeof(block_t))));
        if (!g_ggml_sycl_use_async_mem_op) {
            event.wait();
        }

        uint8_t * head_ptr = data_device + b0 * head_bytes;
        event = stream->parallel_for(n_chunk, [=](auto i) {
            const int64_t   ib  = i;
            const uint8_t * src = tmp_buf + ib * sizeof(block_t) + head_offset;
            for (size_t j = 0; j < head_bytes; ++j) {
                head_ptr[ib * head_bytes + j] = src[j];
            }
        });
        if (!g_ggml_sycl_use_async_mem_op) {
            event.wait_and_throw();
        }
    }

    SYCL_CHECK(CHECK_TRY_ERROR(event = stream->memcpy(data_device + head_bytes * nblocks, tail_buf, tail_bytes)));
    if (!g_ggml_sycl_use_async_mem_op) {
        event.wait();
    }
    return true;
}

static bool reorder_qw_q4_0(uint8_t * data_device, const int ncols, const int nrows, size_t size, size_t offset,
                            dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT((size_t) ncols * nrows / 2 == size / sizeof(block_q4_0) * (QK4_0 / 2));
    return reorder_qw_planar<block_q4_0>(__func__, data_device, size, offsetof(block_q4_0, qs), QK4_0 / 2,
        [](const block_q4_0 & x, int64_t ib, uint8_t * tail, int64_t) {
            ((sycl::half *) tail)[ib] = x.d;
        }, stream);
}

static bool reorder_qw_q8_0(uint8_t * data_device, const int ncols, const int nrows, size_t size, size_t offset,
                            dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT((size_t) ncols * nrows == size / sizeof(block_q8_0) * QK8_0);
    return reorder_qw_planar<block_q8_0>(__func__, data_device, size, offsetof(block_q8_0, qs), QK8_0,
        [](const block_q8_0 & x, int64_t ib, uint8_t * tail, int64_t) {
            ((sycl::half *) tail)[ib] = x.d;
        }, stream);
}

static bool reorder_qw_q4_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    return reorder_qw_planar<block_q4_K>(__func__, data_device, size, offsetof(block_q4_K, qs), QK_K / 2,
        [](const block_q4_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * scales = tail;
            for (int j = 0; j < K_SCALE_SIZE; ++j) {
                scales[ib * K_SCALE_SIZE + j] = x.scales[j];
            }
            ((sycl::half2 *) (scales + K_SCALE_SIZE * nblocks))[ib] = x.dm;
        }, stream);
}

// Reorder each Q8_0 expert slice into a self-contained [qs][d] SoA layout, a few experts at a time.
static bool reorder_qw_q8_0_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    GGML_ASSERT(expert_bytes % sizeof(block_q8_0) == 0);
    const int     blocks_per_expert = (int) (expert_bytes / sizeof(block_q8_0));
    const size_t  max_chunk_bytes   = 32u << 20;
    const int64_t chunk_experts     = std::max<int64_t>(1, std::min<int64_t>(n_expert, (int64_t) (max_chunk_bytes / expert_bytes)));

    sycl_reorder_temp_buffer tmp(stream, (size_t) chunk_experts * expert_bytes);
    if (!tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", __func__,
                      (size_t) chunk_experts * expert_bytes);
        return false;
    }
    uint8_t * tmp_buf = static_cast<uint8_t *>(tmp.ptr);

    for (int64_t e0 = 0; e0 < n_expert; e0 += chunk_experts) {
        const int64_t n_chunk = std::min(chunk_experts, n_expert - e0);
        uint8_t *     chunk   = data_device + (size_t) e0 * expert_bytes;

        sycl::event copy_event;
        SYCL_CHECK(CHECK_TRY_ERROR(copy_event = stream->memcpy(tmp_buf, chunk, (size_t) n_chunk * expert_bytes)));
        if (!g_ggml_sycl_use_async_mem_op) {
            copy_event.wait();
        }

        const int total_blocks = blocks_per_expert * (int) n_chunk;
        auto reorder_event = stream->parallel_for(total_blocks, [=](auto gb_) {
            const int          gb   = gb_;
            const int          e    = gb / blocks_per_expert;
            const int          ib   = gb % blocks_per_expert;
            const block_q8_0 * x    = (const block_q8_0 *) (tmp_buf + (size_t) e * expert_bytes);
            uint8_t *          base = chunk + (size_t) e * expert_bytes;

            auto * qs_ptr = base;
            auto * d_ptr  = (sycl::half *) (qs_ptr + (size_t) blocks_per_expert * QK8_0);

            for (int j = 0; j < QK8_0; ++j) {
                *((int8_t *) qs_ptr + ib * QK8_0 + j) = x[ib].qs[j];
            }
            d_ptr[ib] = x[ib].d;
        });
        if (!g_ggml_sycl_use_async_mem_op) {
            reorder_event.wait_and_throw();
        }
    }
    return true;
}

// Reorder each expert slice into a self-contained SoA layout.
// Like the MXFP4 version below, this goes a few experts at a time through a small temporary:
// a whole-tensor temporary (GBs for large MoE models) can exceed the VRAM left on a nearly full card.
static bool reorder_qw_q4_k_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    GGML_ASSERT(expert_bytes % sizeof(block_q4_K) == 0);
    const int     blocks_per_expert = (int) (expert_bytes / sizeof(block_q4_K));
    const size_t  max_chunk_bytes   = 32u << 20;
    const int64_t chunk_experts     = std::max<int64_t>(1, std::min<int64_t>(n_expert, (int64_t) (max_chunk_bytes / expert_bytes)));

    sycl_reorder_temp_buffer tmp(stream, (size_t) chunk_experts * expert_bytes);
    if (!tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", __func__,
                      (size_t) chunk_experts * expert_bytes);
        return false;
    }
    uint8_t * tmp_buf = static_cast<uint8_t *>(tmp.ptr);

    // the queue is in-order: each chunk's copy into tmp_buf waits for the previous chunk's kernel
    for (int64_t e0 = 0; e0 < n_expert; e0 += chunk_experts) {
        const int64_t n_chunk = std::min(chunk_experts, n_expert - e0);
        uint8_t *     chunk   = data_device + (size_t) e0 * expert_bytes;

        sycl::event copy_event;
        SYCL_CHECK(CHECK_TRY_ERROR(copy_event = stream->memcpy(tmp_buf, chunk, (size_t) n_chunk * expert_bytes)));
        if (!g_ggml_sycl_use_async_mem_op) {
            copy_event.wait();
        }

        const int total_blocks = blocks_per_expert * (int) n_chunk;
        auto reorder_event = stream->parallel_for(total_blocks, [=](auto gb_) {
            const int          gb   = gb_;
            const int          e    = gb / blocks_per_expert;
            const int          ib   = gb % blocks_per_expert;
            const block_q4_K * x    = (const block_q4_K *) (tmp_buf + (size_t) e * expert_bytes);
            uint8_t *          base = chunk + (size_t) e * expert_bytes;

            auto * qs_ptr     = base;
            auto * scales_ptr = qs_ptr + QK_K / 2 * blocks_per_expert;
            auto * dm_ptr     = (sycl::half2 *) (scales_ptr + K_SCALE_SIZE * blocks_per_expert);

            for (int j = 0; j < QK_K / 2; ++j) {
                qs_ptr[ib * (QK_K / 2) + j] = x[ib].qs[j];
            }
            for (int j = 0; j < K_SCALE_SIZE; ++j) {
                scales_ptr[ib * K_SCALE_SIZE + j] = x[ib].scales[j];
            }
            dm_ptr[ib] = x[ib].dm;
        });
        if (!g_ggml_sycl_use_async_mem_op) {
            reorder_event.wait_and_throw();
        }
    }
    return true;
}

// Reorder each Q5_K expert slice into [qs][qh][scales][dm], a few experts at a time (see Q4_K above).
static bool reorder_qw_q5_k_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    GGML_ASSERT(expert_bytes % sizeof(block_q5_K) == 0);
    const int     blocks_per_expert = (int) (expert_bytes / sizeof(block_q5_K));
    const size_t  max_chunk_bytes   = 32u << 20;
    const int64_t chunk_experts     = std::max<int64_t>(1, std::min<int64_t>(n_expert, (int64_t) (max_chunk_bytes / expert_bytes)));

    sycl_reorder_temp_buffer tmp(stream, (size_t) chunk_experts * expert_bytes);
    if (!tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", __func__,
                      (size_t) chunk_experts * expert_bytes);
        return false;
    }
    uint8_t * tmp_buf = static_cast<uint8_t *>(tmp.ptr);

    for (int64_t e0 = 0; e0 < n_expert; e0 += chunk_experts) {
        const int64_t n_chunk = std::min(chunk_experts, n_expert - e0);
        uint8_t *     chunk   = data_device + (size_t) e0 * expert_bytes;

        sycl::event copy_event;
        SYCL_CHECK(CHECK_TRY_ERROR(copy_event = stream->memcpy(tmp_buf, chunk, (size_t) n_chunk * expert_bytes)));
        if (!g_ggml_sycl_use_async_mem_op) {
            copy_event.wait();
        }

        const int total_blocks = blocks_per_expert * (int) n_chunk;
        auto reorder_event = stream->parallel_for(total_blocks, [=](auto gb_) {
            const int          gb   = gb_;
            const int          e    = gb / blocks_per_expert;
            const int          ib   = gb % blocks_per_expert;
            const block_q5_K * x    = (const block_q5_K *) (tmp_buf + (size_t) e * expert_bytes);
            uint8_t *          base = chunk + (size_t) e * expert_bytes;

            auto * qs_ptr     = base;
            auto * qh_ptr     = qs_ptr + (QK_K / 2) * blocks_per_expert;
            auto * scales_ptr = qh_ptr + (QK_K / 8) * blocks_per_expert;
            auto * dm_ptr     = (sycl::half2 *) (scales_ptr + K_SCALE_SIZE * blocks_per_expert);

            for (int j = 0; j < QK_K / 2; ++j) {
                qs_ptr[ib * (QK_K / 2) + j] = x[ib].qs[j];
            }
            for (int j = 0; j < QK_K / 8; ++j) {
                qh_ptr[ib * (QK_K / 8) + j] = x[ib].qh[j];
            }
            for (int j = 0; j < K_SCALE_SIZE; ++j) {
                scales_ptr[ib * K_SCALE_SIZE + j] = x[ib].scales[j];
            }
            dm_ptr[ib] = x[ib].dm;
        });
        if (!g_ggml_sycl_use_async_mem_op) {
            reorder_event.wait_and_throw();
        }
    }
    return true;
}

// Reorder each Q6_K expert slice into [ql][qh][scales][d], a few experts at a time (see Q4_K above).
static bool reorder_qw_q6_k_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    GGML_ASSERT(expert_bytes % sizeof(block_q6_K) == 0);
    const int     blocks_per_expert = (int) (expert_bytes / sizeof(block_q6_K));
    const size_t  max_chunk_bytes   = 32u << 20;
    const int64_t chunk_experts     = std::max<int64_t>(1, std::min<int64_t>(n_expert, (int64_t) (max_chunk_bytes / expert_bytes)));

    sycl_reorder_temp_buffer tmp(stream, (size_t) chunk_experts * expert_bytes);
    if (!tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", __func__,
                      (size_t) chunk_experts * expert_bytes);
        return false;
    }
    uint8_t * tmp_buf = static_cast<uint8_t *>(tmp.ptr);

    for (int64_t e0 = 0; e0 < n_expert; e0 += chunk_experts) {
        const int64_t n_chunk = std::min(chunk_experts, n_expert - e0);
        uint8_t *     chunk   = data_device + (size_t) e0 * expert_bytes;

        sycl::event copy_event;
        SYCL_CHECK(CHECK_TRY_ERROR(copy_event = stream->memcpy(tmp_buf, chunk, (size_t) n_chunk * expert_bytes)));
        if (!g_ggml_sycl_use_async_mem_op) {
            copy_event.wait();
        }

        const int total_blocks = blocks_per_expert * (int) n_chunk;
        auto reorder_event = stream->parallel_for(total_blocks, [=](auto gb_) {
            const int          gb   = gb_;
            const int          e    = gb / blocks_per_expert;
            const int          ib   = gb % blocks_per_expert;
            const block_q6_K * x    = (const block_q6_K *) (tmp_buf + (size_t) e * expert_bytes);
            uint8_t *          base = chunk + (size_t) e * expert_bytes;

            auto * ql_ptr     = base;
            auto * qh_ptr     = ql_ptr + (QK_K / 2) * blocks_per_expert;
            auto * scales_ptr = qh_ptr + (QK_K / 4) * blocks_per_expert;
            auto * d_ptr      = (sycl::half *) (scales_ptr + (QK_K / 16) * blocks_per_expert);

            for (int j = 0; j < QK_K / 2; ++j) {
                ql_ptr[ib * (QK_K / 2) + j] = x[ib].ql[j];
            }
            for (int j = 0; j < QK_K / 4; ++j) {
                qh_ptr[ib * (QK_K / 4) + j] = x[ib].qh[j];
            }
            for (int j = 0; j < QK_K / 16; ++j) {
                scales_ptr[ib * (QK_K / 16) + j] = x[ib].scales[j];
            }
            d_ptr[ib] = x[ib].d;
        });
        if (!g_ggml_sycl_use_async_mem_op) {
            reorder_event.wait_and_throw();
        }
    }
    return true;
}

// Reorder each MXFP4 expert slice into [qs][e]: 16-byte nibble blocks, then one E8M0 byte per block.
// Experts are self-contained, so the tensor is reordered a few experts at a time through a small
// temporary: a whole-tensor temporary (hundreds of MB) can exceed the VRAM left on a nearly full card,
// and on Windows the driver then pages device memory out to host RAM instead of failing.
static bool reorder_qw_mxfp4_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    GGML_ASSERT(expert_bytes % sizeof(block_mxfp4) == 0);
    const int     blocks_per_expert = (int) (expert_bytes / sizeof(block_mxfp4));
    const size_t  max_chunk_bytes   = 32u << 20;
    const int64_t chunk_experts     = std::max<int64_t>(1, std::min<int64_t>(n_expert, (int64_t) (max_chunk_bytes / expert_bytes)));

    sycl_reorder_temp_buffer tmp(stream, (size_t) chunk_experts * expert_bytes);
    if (!tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", __func__,
                      (size_t) chunk_experts * expert_bytes);
        return false;
    }
    uint8_t * tmp_buf = static_cast<uint8_t *>(tmp.ptr);

    // the queue is in-order: each chunk's copy into tmp_buf waits for the previous chunk's kernel
    for (int64_t e0 = 0; e0 < n_expert; e0 += chunk_experts) {
        const int64_t n_chunk = std::min(chunk_experts, n_expert - e0);
        uint8_t *     chunk   = data_device + (size_t) e0 * expert_bytes;

        sycl::event copy_event;
        SYCL_CHECK(CHECK_TRY_ERROR(copy_event = stream->memcpy(tmp_buf, chunk, (size_t) n_chunk * expert_bytes)));
        if (!g_ggml_sycl_use_async_mem_op) {
            copy_event.wait();
        }

        const int total_blocks = blocks_per_expert * (int) n_chunk;
        auto reorder_event = stream->parallel_for(total_blocks, [=](auto gb_) {
            const int           gb   = gb_;
            const int           e    = gb / blocks_per_expert;
            const int           ib   = gb % blocks_per_expert;
            const block_mxfp4 * x    = (const block_mxfp4 *) (tmp_buf + (size_t) e * expert_bytes);
            uint8_t *           base = chunk + (size_t) e * expert_bytes;

            uint8_t * qs_ptr = base;
            uint8_t * e_ptr  = qs_ptr + (QK_MXFP4 / 2) * (size_t) blocks_per_expert;

            for (int j = 0; j < QK_MXFP4 / 2; ++j) {
                qs_ptr[(size_t) ib * (QK_MXFP4 / 2) + j] = x[ib].qs[j];
            }
            e_ptr[ib] = x[ib].e;
        });
        if (!g_ggml_sycl_use_async_mem_op) {
            reorder_event.wait_and_throw();
        }
    }
    return true;
}

static bool reorder_qw_q2_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    return reorder_qw_planar<block_q2_K>(__func__, data_device, size, offsetof(block_q2_K, qs), QK_K / 4,
        [](const block_q2_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * scales = tail;
            for (int j = 0; j < QK_K / 16; ++j) {
                scales[ib * (QK_K / 16) + j] = x.scales[j];
            }
            ((sycl::half2 *) (scales + (QK_K / 16) * nblocks))[ib] = x.dm;
        }, stream);
}

static bool reorder_qw_q3_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    return reorder_qw_planar<block_q3_K>(__func__, data_device, size, offsetof(block_q3_K, qs), QK_K / 4,
        [](const block_q3_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * hmask  = tail;
            uint8_t * scales = hmask + (QK_K / 8) * nblocks;
            for (int j = 0; j < QK_K / 8; ++j) {
                hmask[ib * (QK_K / 8) + j] = x.hmask[j];
            }
            for (int j = 0; j < 12; ++j) {
                scales[ib * 12 + j] = x.scales[j];
            }
            ((sycl::half *) (scales + 12 * nblocks))[ib] = x.d;
        }, stream);
}


static bool reorder_qw_q5_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    return reorder_qw_planar<block_q5_K>(__func__, data_device, size, offsetof(block_q5_K, qs), QK_K / 2,
        [](const block_q5_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * qh     = tail;
            uint8_t * scales = qh + (QK_K / 8) * nblocks;
            for (int j = 0; j < QK_K / 8; ++j) {
                qh[ib * (QK_K / 8) + j] = x.qh[j];
            }
            for (int j = 0; j < K_SCALE_SIZE; ++j) {
                scales[ib * K_SCALE_SIZE + j] = x.scales[j];
            }
            ((sycl::half2 *) (scales + K_SCALE_SIZE * nblocks))[ib] = x.dm;
        }, stream);
}

static bool reorder_qw_q6_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    return reorder_qw_planar<block_q6_K>(__func__, data_device, size, offsetof(block_q6_K, ql), QK_K / 2,
        [](const block_q6_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * qh     = tail;
            uint8_t * scales = qh + (QK_K / 4) * nblocks;
            for (int j = 0; j < QK_K / 4; ++j) {
                qh[ib * (QK_K / 4) + j] = x.qh[j];
            }
            for (int j = 0; j < QK_K / 16; ++j) {
                scales[ib * (QK_K / 16) + j] = x.scales[j];
            }
            ((sycl::half *) (scales + (QK_K / 16) * nblocks))[ib] = x.d;
        }, stream);
}

static bool reorder_qw_iq3_s(uint8_t * data_device, size_t size, dpct::queue_ptr stream) {
    return reorder_qw_planar<block_iq3_s>(__func__, data_device, size, offsetof(block_iq3_s, qs), QK_K / 4,
        [](const block_iq3_s & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * qh       = tail;
            uint8_t * signs    = qh + (QK_K / 32) * nblocks;
            uint8_t * metadata = signs + (QK_K / 8) * nblocks + ib * (sizeof(ggml_half) + IQ3S_N_SCALE);
            for (int j = 0; j < QK_K / 32; ++j) {
                qh[ib * (QK_K / 32) + j] = x.qh[j];
            }
            for (int j = 0; j < QK_K / 8; ++j) {
                signs[ib * (QK_K / 8) + j] = x.signs[j];
            }
            *reinterpret_cast<ggml_half *>(metadata) = x.d;
            for (int j = 0; j < IQ3S_N_SCALE; ++j) {
                metadata[sizeof(ggml_half) + j] = x.scales[j];
            }
        }, stream);
}

static bool reorder_qw_iq3_xxs(uint8_t * data_device, size_t size, dpct::queue_ptr stream) {
    return reorder_qw_planar<block_iq3_xxs>(__func__, data_device, size, offsetof(block_iq3_xxs, qs), 3 * QK_K / 8,
        [](const block_iq3_xxs & x, int64_t ib, uint8_t * tail, int64_t) {
            reinterpret_cast<ggml_half *>(tail)[ib] = x.d;
        }, stream);
}

// IQ4_NL / IQ4_XS: the qs go to the front, everything before them (d, plus the IQ4_XS scales) is the block's
// record in the tail
template <typename block_t>
static bool reorder_qw_iq4(uint8_t * data_device, size_t size, dpct::queue_ptr stream) {
    constexpr size_t record_size = offsetof(block_t, qs);
    return reorder_qw_planar<block_t>(__func__, data_device, size, record_size, sizeof(block_t) - record_size,
        [](const block_t & x, int64_t ib, uint8_t * tail, int64_t) {
            const uint8_t * record = reinterpret_cast<const uint8_t *>(&x);
            for (size_t j = 0; j < record_size; ++j) {
                tail[ib * record_size + j] = record[j];
            }
        }, stream);
}

template <typename block_t, typename WriteTail>
static bool reorder_qw_planar_moe(const char * name, uint8_t * data_device, size_t expert_bytes, int64_t n_expert,
                                  size_t head_offset, size_t head_bytes, WriteTail write_tail, dpct::queue_ptr stream) {
    GGML_ASSERT(expert_bytes % sizeof(block_t) == 0);
    GGML_ASSERT(head_offset + head_bytes <= sizeof(block_t));
    const int64_t blocks_per_expert = (int64_t) (expert_bytes / sizeof(block_t));
    const size_t  max_chunk_bytes   = 32u << 20;
    const int64_t chunk_experts     = std::max<int64_t>(1, std::min<int64_t>(n_expert, (int64_t) (max_chunk_bytes / expert_bytes)));

    sycl_reorder_temp_buffer tmp(stream, (size_t) chunk_experts * expert_bytes);
    if (!tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", name,
                      (size_t) chunk_experts * expert_bytes);
        return false;
    }
    uint8_t * tmp_buf = static_cast<uint8_t *>(tmp.ptr);

    for (int64_t e0 = 0; e0 < n_expert; e0 += chunk_experts) {
        const int64_t n_chunk = std::min(chunk_experts, n_expert - e0);
        uint8_t *     chunk   = data_device + (size_t) e0 * expert_bytes;

        sycl::event copy_event;
        SYCL_CHECK(CHECK_TRY_ERROR(copy_event = stream->memcpy(tmp_buf, chunk, (size_t) n_chunk * expert_bytes)));
        if (!g_ggml_sycl_use_async_mem_op) {
            copy_event.wait();
        }

        const int64_t total_blocks = blocks_per_expert * n_chunk;
        auto reorder_event = stream->parallel_for((size_t) total_blocks, [=](auto gb_) {
            const int64_t   gb   = (int64_t) gb_;
            const int64_t   e    = gb / blocks_per_expert;
            const int64_t   ib   = gb % blocks_per_expert;
            const block_t * x    = (const block_t *) (tmp_buf + (size_t) e * expert_bytes);
            uint8_t *       base = chunk + (size_t) e * expert_bytes;
            const uint8_t * src  = (const uint8_t *) (x + ib) + head_offset;
            for (size_t j = 0; j < head_bytes; ++j) {
                base[(size_t) ib * head_bytes + j] = src[j];
            }
            write_tail(x[ib], ib, base + (size_t) blocks_per_expert * head_bytes, blocks_per_expert);
        });
        if (!g_ggml_sycl_use_async_mem_op) {
            reorder_event.wait_and_throw();
        }
    }
    return true;
}

// Reorder a slice into the streams of its layout table (ggml_sycl_layout): the first field, which has a stream of
// its own, is the planar head, the other fields the tail.
template <typename block_t> static bool reorder_qw_layout(uint8_t * data_device, size_t size, dpct::queue_ptr stream) {
    using L = ggml_sycl_layout<block_t>;
    static_assert(L::N > 1 && !L::seg[1].join, "the first field has a stream of its own");
    return reorder_qw_planar<block_t>(
        __func__, data_device, size, L::seg[0].aos, L::seg[0].size,
        [](const block_t & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            const uint8_t * b = reinterpret_cast<const uint8_t *>(&x);
            for (int f = 1; f < L::N; ++f) {
                uint8_t * dst = tail + ggml_sycl_layout_at<L>(f, ib, nblocks) - nblocks * L::seg[0].size;
                for (int j = 0; j < L::seg[f].size; ++j) {
                    dst[j] = b[L::seg[f].aos + j];
                }
            }
        },
        stream);
}

// Reorder each expert slice on its own with the type's dense reorder: its layout is the one the dense
// kernels, the MoE mat-vec and the grouped GEMM (ggml_sycl_layout) read.
template <typename F>
static bool reorder_qw_each_expert(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, F && reorder) {
    for (int64_t e = 0; e < n_expert; ++e) {
        if (!reorder(data_device + e * expert_bytes, expert_bytes)) {
            // experts before e are reordered and cannot be read as plain blocks
            if (e > 0) {
                GGML_ABORT("%s: reorder failed after %lld of %lld experts", __func__, (long long) e, (long long) n_expert);
            }
            return false;
        }
    }
    return true;
}

static bool reorder_qw_nvfp4_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    return reorder_qw_planar_moe<block_nvfp4>(__func__, data_device, expert_bytes, n_expert,
        offsetof(block_nvfp4, qs), QK_NVFP4 / 2,
        [](const block_nvfp4 & x, int64_t ib, uint8_t * tail, int64_t) {
            uint8_t * d = tail + (size_t) ib * (QK_NVFP4 / QK_NVFP4_SUB);
            for (int j = 0; j < QK_NVFP4 / QK_NVFP4_SUB; ++j) {
                d[j] = x.d[j];
            }
        }, stream);
}

static bool reorder_qw_q5_0_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    return reorder_qw_planar_moe<block_q5_0>(__func__, data_device, expert_bytes, n_expert,
        offsetof(block_q5_0, qs), QK5_0 / 2,
        [](const block_q5_0 & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * qh = tail + (size_t) ib * sizeof(uint32_t);
            for (int j = 0; j < 4; ++j) {
                qh[j] = x.qh[j];
            }
            reinterpret_cast<ggml_half *>(tail + (size_t) nblocks * sizeof(uint32_t))[ib] = x.d;
        }, stream);
}

static bool reorder_qw_q2_k_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    return reorder_qw_planar_moe<block_q2_K>(__func__, data_device, expert_bytes, n_expert,
        offsetof(block_q2_K, qs), QK_K / 4,
        [](const block_q2_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * scales = tail;
            for (int j = 0; j < QK_K / 16; ++j) {
                scales[ib * (QK_K / 16) + j] = x.scales[j];
            }
            ((sycl::half2 *) (scales + (QK_K / 16) * nblocks))[ib] = x.dm;
        }, stream);
}

static bool reorder_qw_iq3_xxs_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    return reorder_qw_planar_moe<block_iq3_xxs>(__func__, data_device, expert_bytes, n_expert,
        offsetof(block_iq3_xxs, qs), 3 * QK_K / 8,
        [](const block_iq3_xxs & x, int64_t ib, uint8_t * tail, int64_t) {
            reinterpret_cast<ggml_half *>(tail)[ib] = x.d;
        }, stream);
}

static bool reorder_qw_iq3_s_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    return reorder_qw_planar_moe<block_iq3_s>(__func__, data_device, expert_bytes, n_expert,
        offsetof(block_iq3_s, qs), QK_K / 4,
        [](const block_iq3_s & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * qh       = tail;
            uint8_t * signs    = qh + (QK_K / 32) * nblocks;
            uint8_t * metadata = signs + (QK_K / 8) * nblocks + ib * (sizeof(ggml_half) + IQ3S_N_SCALE);
            for (int j = 0; j < QK_K / 32; ++j) {
                qh[ib * (QK_K / 32) + j] = x.qh[j];
            }
            for (int j = 0; j < QK_K / 8; ++j) {
                signs[ib * (QK_K / 8) + j] = x.signs[j];
            }
            *reinterpret_cast<ggml_half *>(metadata) = x.d;
            for (int j = 0; j < IQ3S_N_SCALE; ++j) {
                metadata[sizeof(ggml_half) + j] = x.scales[j];
            }
        }, stream);
}

template <typename block_t>
static bool reorder_qw_iq4_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    constexpr size_t record_size = offsetof(block_t, qs);
    return reorder_qw_planar_moe<block_t>(__func__, data_device, expert_bytes, n_expert,
        record_size, sizeof(block_t) - record_size,
        [](const block_t & x, int64_t ib, uint8_t * tail, int64_t) {
            const uint8_t * record = reinterpret_cast<const uint8_t *>(&x);
            for (size_t j = 0; j < record_size; ++j) {
                tail[ib * record_size + j] = record[j];
            }
        }, stream);
}

template <typename block_t, typename WriteTail>
static void reorder_qw_planar_moe_oop(const uint8_t * src_dev, uint8_t * dst_dev, size_t expert_bytes, int64_t n_expert,
                                      size_t head_offset, size_t head_bytes, WriteTail write_tail, dpct::queue_ptr stream) {
    GGML_ASSERT(expert_bytes % sizeof(block_t) == 0);
    const int64_t blocks_per_expert = (int64_t) (expert_bytes / sizeof(block_t));
    const int64_t total_blocks = blocks_per_expert * n_expert;
    stream->parallel_for((size_t) total_blocks, [=](auto gb_) {
        const int64_t   gb   = (int64_t) gb_;
        const int64_t   e    = gb / blocks_per_expert;
        const int64_t   ib   = gb % blocks_per_expert;
        const block_t * x    = (const block_t *) (src_dev + (size_t) e * expert_bytes);
        uint8_t *       base = dst_dev + (size_t) e * expert_bytes;
        const uint8_t * src  = (const uint8_t *) (x + ib) + head_offset;
        for (size_t j = 0; j < head_bytes; ++j) {
            base[(size_t) ib * head_bytes + j] = src[j];
        }
        write_tail(x[ib], ib, base + (size_t) blocks_per_expert * head_bytes, blocks_per_expert);
    });
}

template <typename block_t>
static void reorder_qw_layout_moe_oop(const uint8_t * src_dev, uint8_t * dst_dev, size_t expert_bytes, int64_t n_expert,
                                      dpct::queue_ptr stream) {
    using L = ggml_sycl_layout<block_t>;
    static_assert(L::N > 1 && !L::seg[1].join, "the first field has a stream of its own");
    reorder_qw_planar_moe_oop<block_t>(src_dev, dst_dev, expert_bytes, n_expert, L::seg[0].aos, L::seg[0].size,
        [](const block_t & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            const uint8_t * b = reinterpret_cast<const uint8_t *>(&x);
            for (int f = 1; f < L::N; ++f) {
                uint8_t * dst = tail + ggml_sycl_layout_at<L>(f, ib, nblocks) - nblocks * L::seg[0].size;
                for (int j = 0; j < L::seg[f].size; ++j) {
                    dst[j] = b[L::seg[f].aos + j];
                }
            }
        }, stream);
}

static bool reorder_qw_moe_slice_oop(ggml_type type, const uint8_t * src_dev, uint8_t * dst_dev,
                                     size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    switch (type) {
        case GGML_TYPE_IQ2_XXS:
            reorder_qw_layout_moe_oop<block_iq2_xxs>(src_dev, dst_dev, expert_bytes, n_expert, stream);
            return true;
        case GGML_TYPE_IQ2_XS:
            reorder_qw_layout_moe_oop<block_iq2_xs>(src_dev, dst_dev, expert_bytes, n_expert, stream);
            return true;
        case GGML_TYPE_IQ2_S:
            reorder_qw_layout_moe_oop<block_iq2_s>(src_dev, dst_dev, expert_bytes, n_expert, stream);
            return true;
        case GGML_TYPE_IQ3_XXS:
            reorder_qw_planar_moe_oop<block_iq3_xxs>(src_dev, dst_dev, expert_bytes, n_expert,
                offsetof(block_iq3_xxs, qs), 3 * QK_K / 8,
                [](const block_iq3_xxs & x, int64_t ib, uint8_t * tail, int64_t) {
                    reinterpret_cast<ggml_half *>(tail)[ib] = x.d;
                }, stream);
            return true;
        case GGML_TYPE_IQ3_S:
            reorder_qw_planar_moe_oop<block_iq3_s>(src_dev, dst_dev, expert_bytes, n_expert,
                offsetof(block_iq3_s, qs), QK_K / 4,
                [](const block_iq3_s & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
                    uint8_t * qh       = tail;
                    uint8_t * signs    = qh + (QK_K / 32) * nblocks;
                    uint8_t * metadata = signs + (QK_K / 8) * nblocks + ib * (sizeof(ggml_half) + IQ3S_N_SCALE);
                    for (int j = 0; j < QK_K / 32; ++j) qh[ib * (QK_K / 32) + j] = x.qh[j];
                    for (int j = 0; j < QK_K / 8; ++j)  signs[ib * (QK_K / 8) + j] = x.signs[j];
                    *reinterpret_cast<ggml_half *>(metadata) = x.d;
                    for (int j = 0; j < IQ3S_N_SCALE; ++j) metadata[sizeof(ggml_half) + j] = x.scales[j];
                }, stream);
            return true;
        case GGML_TYPE_Q2_K:
            reorder_qw_planar_moe_oop<block_q2_K>(src_dev, dst_dev, expert_bytes, n_expert,
                offsetof(block_q2_K, qs), QK_K / 4,
                [](const block_q2_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
                    uint8_t * scales = tail;
                    for (int j = 0; j < QK_K / 16; ++j) scales[ib * (QK_K / 16) + j] = x.scales[j];
                    ((sycl::half2 *) (scales + (QK_K / 16) * nblocks))[ib] = x.dm;
                }, stream);
            return true;
        case GGML_TYPE_Q3_K:
            reorder_qw_planar_moe_oop<block_q3_K>(src_dev, dst_dev, expert_bytes, n_expert,
                offsetof(block_q3_K, qs), QK_K / 4,
                [](const block_q3_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
                    uint8_t * hmask  = tail;
                    uint8_t * scales = hmask + (QK_K / 8) * nblocks;
                    for (int j = 0; j < QK_K / 8; ++j) hmask[ib * (QK_K / 8) + j] = x.hmask[j];
                    for (int j = 0; j < 12; ++j) scales[ib * 12 + j] = x.scales[j];
                    ((sycl::half *) (scales + 12 * nblocks))[ib] = x.d;
                }, stream);
            return true;
        case GGML_TYPE_Q4_K:
            reorder_qw_planar_moe_oop<block_q4_K>(src_dev, dst_dev, expert_bytes, n_expert,
                offsetof(block_q4_K, qs), QK_K / 2,
                [](const block_q4_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
                    uint8_t * scales = tail;
                    for (int j = 0; j < K_SCALE_SIZE; ++j) scales[ib * K_SCALE_SIZE + j] = x.scales[j];
                    ((sycl::half2 *) (scales + K_SCALE_SIZE * nblocks))[ib] = x.dm;
                }, stream);
            return true;
        case GGML_TYPE_Q5_K:
            reorder_qw_planar_moe_oop<block_q5_K>(src_dev, dst_dev, expert_bytes, n_expert,
                offsetof(block_q5_K, qs), QK_K / 2,
                [](const block_q5_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
                    uint8_t * qh     = tail;
                    uint8_t * scales = qh + (QK_K / 8) * nblocks;
                    for (int j = 0; j < QK_K / 8; ++j) qh[ib * (QK_K / 8) + j] = x.qh[j];
                    for (int j = 0; j < K_SCALE_SIZE; ++j) scales[ib * K_SCALE_SIZE + j] = x.scales[j];
                    ((sycl::half2 *) (scales + K_SCALE_SIZE * nblocks))[ib] = x.dm;
                }, stream);
            return true;
        case GGML_TYPE_Q6_K:
            reorder_qw_planar_moe_oop<block_q6_K>(src_dev, dst_dev, expert_bytes, n_expert,
                offsetof(block_q6_K, ql), QK_K / 2,
                [](const block_q6_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
                    uint8_t * qh     = tail;
                    uint8_t * scales = qh + (QK_K / 4) * nblocks;
                    for (int j = 0; j < QK_K / 4; ++j) qh[ib * (QK_K / 4) + j] = x.qh[j];
                    for (int j = 0; j < QK_K / 16; ++j) scales[ib * (QK_K / 16) + j] = x.scales[j];
                    ((sycl::half *) (scales + (QK_K / 16) * nblocks))[ib] = x.d;
                }, stream);
            return true;
        case GGML_TYPE_Q8_0:
            reorder_qw_planar_moe_oop<block_q8_0>(src_dev, dst_dev, expert_bytes, n_expert,
                offsetof(block_q8_0, qs), QK8_0,
                [](const block_q8_0 & x, int64_t ib, uint8_t * tail, int64_t) {
                    reinterpret_cast<sycl::half *>(tail)[ib] = x.d;
                }, stream);
            return true;
        case GGML_TYPE_IQ4_XS:
            reorder_qw_planar_moe_oop<block_iq4_xs>(src_dev, dst_dev, expert_bytes, n_expert,
                offsetof(block_iq4_xs, qs), sizeof(block_iq4_xs) - offsetof(block_iq4_xs, qs),
                [](const block_iq4_xs & x, int64_t ib, uint8_t * tail, int64_t) {
                    constexpr size_t rec = offsetof(block_iq4_xs, qs);
                    const uint8_t * p = reinterpret_cast<const uint8_t *>(&x);
                    for (size_t j = 0; j < rec; ++j) tail[(size_t) ib * rec + j] = p[j];
                }, stream);
            return true;
        case GGML_TYPE_MXFP4:
            reorder_qw_planar_moe_oop<block_mxfp4>(src_dev, dst_dev, expert_bytes, n_expert,
                offsetof(block_mxfp4, qs), QK_MXFP4 / 2,
                [](const block_mxfp4 & x, int64_t ib, uint8_t * tail, int64_t) {
                    tail[ib] = x.e;
                }, stream);
            return true;
        default:
            return false;
    }
}

template <typename block_t, typename ReadTail>
static void unreorder_qw_planar_moe_oop(const uint8_t * src_dev, uint8_t * dst_dev, size_t expert_bytes, int64_t n_expert,
                                        size_t head_offset, size_t head_bytes, ReadTail read_tail, dpct::queue_ptr stream) {
    GGML_ASSERT(expert_bytes % sizeof(block_t) == 0);
    const int64_t blocks_per_expert = (int64_t) (expert_bytes / sizeof(block_t));
    const int64_t total_blocks = blocks_per_expert * n_expert;
    stream->parallel_for((size_t) total_blocks, [=](auto gb_) {
        const int64_t   gb   = (int64_t) gb_;
        const int64_t   e    = gb / blocks_per_expert;
        const int64_t   ib   = gb % blocks_per_expert;
        const uint8_t * base = src_dev + (size_t) e * expert_bytes;
        block_t         x    = {};
        uint8_t *       dst  = reinterpret_cast<uint8_t *>(&x) + head_offset;
        for (size_t j = 0; j < head_bytes; ++j) {
            dst[j] = base[(size_t) ib * head_bytes + j];
        }
        read_tail(x, ib, base + (size_t) blocks_per_expert * head_bytes, blocks_per_expert);
        ((block_t *) (dst_dev + (size_t) e * expert_bytes))[ib] = x;
    });
}

template <typename block_t>
static void unreorder_qw_layout_moe_oop(const uint8_t * src_dev, uint8_t * dst_dev, size_t expert_bytes, int64_t n_expert,
                                        dpct::queue_ptr stream) {
    using L = ggml_sycl_layout<block_t>;
    static_assert(L::N > 1 && !L::seg[1].join, "the first field has a stream of its own");
    unreorder_qw_planar_moe_oop<block_t>(src_dev, dst_dev, expert_bytes, n_expert, L::seg[0].aos, L::seg[0].size,
        [](block_t & x, int64_t ib, const uint8_t * tail, int64_t nblocks) {
            uint8_t * b = reinterpret_cast<uint8_t *>(&x);
            for (int f = 1; f < L::N; ++f) {
                const uint8_t * src = tail + ggml_sycl_layout_at<L>(f, ib, nblocks) - nblocks * L::seg[0].size;
                for (int j = 0; j < L::seg[f].size; ++j) {
                    b[L::seg[f].aos + j] = src[j];
                }
            }
        }, stream);
}

static bool unreorder_qw_moe_slice_oop(ggml_type type, const uint8_t * src_dev, uint8_t * dst_dev,
                                       size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    switch (type) {
        case GGML_TYPE_IQ2_XXS:
            unreorder_qw_layout_moe_oop<block_iq2_xxs>(src_dev, dst_dev, expert_bytes, n_expert, stream);
            return true;
        case GGML_TYPE_IQ2_XS:
            unreorder_qw_layout_moe_oop<block_iq2_xs>(src_dev, dst_dev, expert_bytes, n_expert, stream);
            return true;
        case GGML_TYPE_IQ2_S:
            unreorder_qw_layout_moe_oop<block_iq2_s>(src_dev, dst_dev, expert_bytes, n_expert, stream);
            return true;
        case GGML_TYPE_IQ3_XXS:
            unreorder_qw_planar_moe_oop<block_iq3_xxs>(src_dev, dst_dev, expert_bytes, n_expert,
                offsetof(block_iq3_xxs, qs), 3 * QK_K / 8,
                [](block_iq3_xxs & x, int64_t ib, const uint8_t * tail, int64_t) {
                    x.d = reinterpret_cast<const ggml_half *>(tail)[ib];
                }, stream);
            return true;
        case GGML_TYPE_IQ3_S:
            unreorder_qw_planar_moe_oop<block_iq3_s>(src_dev, dst_dev, expert_bytes, n_expert,
                offsetof(block_iq3_s, qs), QK_K / 4,
                [](block_iq3_s & x, int64_t ib, const uint8_t * tail, int64_t nblocks) {
                    const uint8_t * qh       = tail;
                    const uint8_t * signs    = qh + (QK_K / 32) * nblocks;
                    const uint8_t * metadata = signs + (QK_K / 8) * nblocks + ib * (sizeof(ggml_half) + IQ3S_N_SCALE);
                    for (int j = 0; j < QK_K / 32; ++j) x.qh[j] = qh[ib * (QK_K / 32) + j];
                    for (int j = 0; j < QK_K / 8; ++j)  x.signs[j] = signs[ib * (QK_K / 8) + j];
                    x.d = *reinterpret_cast<const ggml_half *>(metadata);
                    for (int j = 0; j < IQ3S_N_SCALE; ++j) x.scales[j] = metadata[sizeof(ggml_half) + j];
                }, stream);
            return true;
        case GGML_TYPE_Q2_K:
            unreorder_qw_planar_moe_oop<block_q2_K>(src_dev, dst_dev, expert_bytes, n_expert,
                offsetof(block_q2_K, qs), QK_K / 4,
                [](block_q2_K & x, int64_t ib, const uint8_t * tail, int64_t nblocks) {
                    const uint8_t * scales = tail;
                    for (int j = 0; j < QK_K / 16; ++j) x.scales[j] = scales[ib * (QK_K / 16) + j];
                    x.dm = ((const sycl::half2 *) (scales + (QK_K / 16) * nblocks))[ib];
                }, stream);
            return true;
        case GGML_TYPE_Q3_K:
            unreorder_qw_planar_moe_oop<block_q3_K>(src_dev, dst_dev, expert_bytes, n_expert,
                offsetof(block_q3_K, qs), QK_K / 4,
                [](block_q3_K & x, int64_t ib, const uint8_t * tail, int64_t nblocks) {
                    const uint8_t * hmask  = tail;
                    const uint8_t * scales = hmask + (QK_K / 8) * nblocks;
                    for (int j = 0; j < QK_K / 8; ++j) x.hmask[j] = hmask[ib * (QK_K / 8) + j];
                    for (int j = 0; j < 12; ++j) x.scales[j] = scales[ib * 12 + j];
                    x.d = ((const sycl::half *) (scales + 12 * nblocks))[ib];
                }, stream);
            return true;
        case GGML_TYPE_Q4_K:
            unreorder_qw_planar_moe_oop<block_q4_K>(src_dev, dst_dev, expert_bytes, n_expert,
                offsetof(block_q4_K, qs), QK_K / 2,
                [](block_q4_K & x, int64_t ib, const uint8_t * tail, int64_t nblocks) {
                    const uint8_t * scales = tail;
                    for (int j = 0; j < K_SCALE_SIZE; ++j) x.scales[j] = scales[ib * K_SCALE_SIZE + j];
                    x.dm = ((const sycl::half2 *) (scales + K_SCALE_SIZE * nblocks))[ib];
                }, stream);
            return true;
        case GGML_TYPE_Q5_K:
            unreorder_qw_planar_moe_oop<block_q5_K>(src_dev, dst_dev, expert_bytes, n_expert,
                offsetof(block_q5_K, qs), QK_K / 2,
                [](block_q5_K & x, int64_t ib, const uint8_t * tail, int64_t nblocks) {
                    const uint8_t * qh     = tail;
                    const uint8_t * scales = qh + (QK_K / 8) * nblocks;
                    for (int j = 0; j < QK_K / 8; ++j) x.qh[j] = qh[ib * (QK_K / 8) + j];
                    for (int j = 0; j < K_SCALE_SIZE; ++j) x.scales[j] = scales[ib * K_SCALE_SIZE + j];
                    x.dm = ((const sycl::half2 *) (scales + K_SCALE_SIZE * nblocks))[ib];
                }, stream);
            return true;
        case GGML_TYPE_Q6_K:
            unreorder_qw_planar_moe_oop<block_q6_K>(src_dev, dst_dev, expert_bytes, n_expert,
                offsetof(block_q6_K, ql), QK_K / 2,
                [](block_q6_K & x, int64_t ib, const uint8_t * tail, int64_t nblocks) {
                    const uint8_t * qh     = tail;
                    const uint8_t * scales = qh + (QK_K / 4) * nblocks;
                    for (int j = 0; j < QK_K / 4; ++j) x.qh[j] = qh[ib * (QK_K / 4) + j];
                    for (int j = 0; j < QK_K / 16; ++j) x.scales[j] = scales[ib * (QK_K / 16) + j];
                    x.d = ((const sycl::half *) (scales + (QK_K / 16) * nblocks))[ib];
                }, stream);
            return true;
        case GGML_TYPE_Q8_0:
            unreorder_qw_planar_moe_oop<block_q8_0>(src_dev, dst_dev, expert_bytes, n_expert,
                offsetof(block_q8_0, qs), QK8_0,
                [](block_q8_0 & x, int64_t ib, const uint8_t * tail, int64_t) {
                    x.d = reinterpret_cast<const sycl::half *>(tail)[ib];
                }, stream);
            return true;
        case GGML_TYPE_IQ4_XS:
            unreorder_qw_planar_moe_oop<block_iq4_xs>(src_dev, dst_dev, expert_bytes, n_expert,
                offsetof(block_iq4_xs, qs), sizeof(block_iq4_xs) - offsetof(block_iq4_xs, qs),
                [](block_iq4_xs & x, int64_t ib, const uint8_t * tail, int64_t) {
                    constexpr size_t rec = offsetof(block_iq4_xs, qs);
                    uint8_t * p = reinterpret_cast<uint8_t *>(&x);
                    for (size_t j = 0; j < rec; ++j) p[j] = tail[(size_t) ib * rec + j];
                }, stream);
            return true;
        case GGML_TYPE_MXFP4:
            unreorder_qw_planar_moe_oop<block_mxfp4>(src_dev, dst_dev, expert_bytes, n_expert,
                offsetof(block_mxfp4, qs), QK_MXFP4 / 2,
                [](block_mxfp4 & x, int64_t ib, const uint8_t * tail, int64_t) {
                    x.e = tail[ib];
                }, stream);
            return true;
        default:
            return false;
    }
}

static void ggml_sycl_moe_cache_reorder_slots_sync(const ggml_tensor * tensor, size_t offset, size_t size, dpct::queue_ptr stream) {
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(tensor->extra);
    if (!g_ggml_sycl_moe_cache_reorder || tensor->view_src != nullptr ||
        extra == nullptr || !extra->optimized_feature.reorder ||
        tensor->ne[2] <= 1 || strncmp(tensor->name, "moe_cache.", 10) != 0 || size == 0) {
        return;
    }
    const size_t expert_bytes = tensor->nb[2];
    const size_t s_beg = offset / expert_bytes;
    const size_t s_end = (offset + size) / expert_bytes;
    if (s_end > s_beg) {
        sycl_reorder_temp_buffer tmp(stream, expert_bytes);
        GGML_ASSERT(tmp);
        for (size_t s = s_beg; s < s_end; ++s) {
            uint8_t * slot_ptr = (uint8_t *) tensor->data + s * expert_bytes;
            SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(tmp.ptr, slot_ptr, expert_bytes)));
            reorder_qw_moe_slice_oop(tensor->type, (const uint8_t *) tmp.ptr, slot_ptr, expert_bytes, 1, stream);
        }
    }
}

static int ggml_sycl_moe_cache_cpy_reordered(const ggml_tensor * src, ggml_tensor * dst, dpct::queue_ptr stream) {
    auto is_reordered_moe = [](const ggml_tensor * t) -> bool {
        const ggml_tensor * root = t->view_src ? t->view_src : t;
        const auto * ex = static_cast<const ggml_tensor_extra_gpu *>(root->extra);
        if (!ex || !ex->optimized_feature.reorder) {
            return false;
        }
        if (t->view_src != nullptr) {
            const size_t off = (size_t) ((const char *) t->data - (const char *) root->data);
            return root->nb[2] > 0 && t->nb[2] == root->nb[2] && (off % root->nb[2]) == 0;
        }
        return t->ne[2] > 1;
    };
    const bool src_reordered = is_reordered_moe(src);
    const bool dst_reordered = is_reordered_moe(dst);
    if (src_reordered == dst_reordered) {
        return 0;
    }
    const ggml_backend_buffer_t src_buf = src->view_src ? src->view_src->buffer : src->buffer;
    const ggml_backend_buffer_t dst_buf = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (src_buf->buft == dst_buf->buft &&
        src->type == dst->type && src->nb[2] == dst->nb[2] && src->ne[2] == dst->ne[2] &&
        ggml_is_contiguous(src) && ggml_is_contiguous(dst)) {
        if (src_reordered) {
            if (unreorder_qw_moe_slice_oop(src->type, (const uint8_t *) src->data, (uint8_t *) dst->data,
                    src->nb[2], src->ne[2], stream)) {
                return 1;
            }
        } else {
            if (reorder_qw_moe_slice_oop(src->type, (const uint8_t *) src->data, (uint8_t *) dst->data,
                    src->nb[2], src->ne[2], stream)) {
                return 1;
            }
        }
    }
    return -1;
}

static bool reorder_qw(const ggml_tensor * src0, dpct::queue_ptr stream) {
    uint8_t * data_device = (uint8_t *) src0->data;
    size_t ncols = src0->ne[0];
    size_t nrows = src0->ne[1];
    size_t size = ggml_nbytes(src0);

    // MoE expert weights are addressed per expert via nb[2], so each slice must
    // remain self-contained after reorder.
    if (src0->ne[2] > 1) {
        GGML_ASSERT((size_t) size == (size_t) src0->ne[2] * src0->nb[2]);
        switch (src0->type) {
            case GGML_TYPE_Q5_0:
                return reorder_qw_q5_0_moe(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_Q8_0:
                return reorder_qw_q8_0_moe(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_Q2_K:
                return reorder_qw_q2_k_moe(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_Q3_K:
                return reorder_qw_each_expert(data_device, src0->nb[2], src0->ne[2],
                                              [&](uint8_t * x, size_t n) { return reorder_qw_q3_k(x, n, 0, stream); });
            case GGML_TYPE_IQ2_XXS:
                return reorder_qw_each_expert(data_device, src0->nb[2], src0->ne[2], [&](uint8_t * x, size_t n) {
                    return reorder_qw_layout<block_iq2_xxs>(x, n, stream);
                });
            case GGML_TYPE_IQ2_XS:
                return reorder_qw_each_expert(data_device, src0->nb[2], src0->ne[2], [&](uint8_t * x, size_t n) {
                    return reorder_qw_layout<block_iq2_xs>(x, n, stream);
                });
            case GGML_TYPE_IQ2_S:
                return reorder_qw_each_expert(data_device, src0->nb[2], src0->ne[2], [&](uint8_t * x, size_t n) {
                    return reorder_qw_layout<block_iq2_s>(x, n, stream);
                });
            case GGML_TYPE_Q4_K:
                return reorder_qw_q4_k_moe(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_Q5_K:
                return reorder_qw_q5_k_moe(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_Q6_K:
                return reorder_qw_q6_k_moe(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_MXFP4:
                return reorder_qw_mxfp4_moe(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_NVFP4:
                return reorder_qw_nvfp4_moe(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_IQ3_XXS:
                return reorder_qw_iq3_xxs_moe(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_IQ3_S:
                return reorder_qw_iq3_s_moe(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_IQ4_NL:
                return reorder_qw_iq4_moe<block_iq4_nl>(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_IQ4_XS:
                return reorder_qw_iq4_moe<block_iq4_xs>(data_device, src0->nb[2], src0->ne[2], stream);
            default:
                return false;
        }
    }

    switch (src0->type) {
        case GGML_TYPE_Q4_0:
            return reorder_qw_q4_0(data_device, ncols, nrows, size, 0, stream);
        case GGML_TYPE_Q8_0:
            return reorder_qw_q8_0(data_device, ncols, nrows, size, 0, stream);
        case GGML_TYPE_Q2_K:
            return reorder_qw_q2_k(data_device, size, 0, stream);
        case GGML_TYPE_Q3_K:
            return reorder_qw_q3_k(data_device, size, 0, stream);
        case GGML_TYPE_Q4_K:
            return reorder_qw_q4_k(data_device, size, 0, stream);
        case GGML_TYPE_Q5_K:
            return reorder_qw_q5_k(data_device, size, 0, stream);
        case GGML_TYPE_Q6_K:
            return reorder_qw_q6_k(data_device, size, 0, stream);
        case GGML_TYPE_IQ3_XXS:
            return reorder_qw_iq3_xxs(data_device, size, stream);
        case GGML_TYPE_IQ3_S:
            return reorder_qw_iq3_s(data_device, size, stream);
        case GGML_TYPE_IQ4_NL:
            return reorder_qw_iq4<block_iq4_nl>(data_device, size, stream);
        case GGML_TYPE_IQ4_XS:
            return reorder_qw_iq4<block_iq4_xs>(data_device, size, stream);
        default:
            return false;
    }
}

static bool should_reorder_tensor(ggml_backend_sycl_context& ctx, const ggml_tensor * dst) {
    if (!g_ggml_sycl_enable_optimize || //allow optimize, controlled by $GGML_SYCL_ENABLE_OPT
        !ctx.opt_feature.reorder ||      //allow this device due to good perf, skip the devices with bad perf.
        dst->op != GGML_OP_MUL_MAT ||
        dst->src[1]->ne[2] != 1 || dst->src[1]->ne[3] != 1) {
        return false;
    }
    const int64_t ncols = dst->src[1]->ne[1];
    if (ncols <= 8) {
        return true;
    }
    // Also bootstrap reorder for XMX-sized batches (e.g. DFlash2 bs=16 draft/verify, DDTree M=17..80)
    // so models that never see ne[1] <= 8 still switch into the reordered Xe2 XMX kernel.
    const ggml_tensor * src0 = dst->src[0];
    return src0 && ggml_sycl_xmx_enabled(ctx.device) && ggml_sycl_xmx_supports_type(src0->type) &&
           ggml_sycl_supports_reorder_mmvq(src0->type) &&
           ncols <= g_ggml_sycl_xmx_max_cols &&
           src0->ne[0] >= 4 * QK_K && src0->ne[0] % QK_K == 0;
}

static void opt_for_reorder(ggml_backend_sycl_context * ctx, const ggml_tensor * src0, const ggml_tensor * /* src1 */,
                            ggml_tensor * dst, mul_mat_algo mm_algorithm) {
    if (!should_reorder_tensor(*ctx, dst)) {
        return;
    }

    ggml_tensor_extra_gpu * extra = static_cast<ggml_tensor_extra_gpu *>(src0->extra);
    if (!extra || extra->optimized_feature.reorder || extra->optimized_feature.tiles || extra->optimized_feature.plain) {
        return;  // Skip permutations and already reordered tensors
    }

    switch (mm_algorithm) {
        case mul_mat_algo::DMMV:
            if (!ggml_sycl_supports_reorder_dmmv(src0->type)) {
                return;
            }
            break;
        case mul_mat_algo::MMVQ:
            if (!ggml_sycl_supports_reorder_mmvq(src0->type)) {
                return;
            }
            break;
        case mul_mat_algo::MUL_MAT_SYCL:
            if (!ggml_sycl_supports_reorder_mul_mat_sycl(src0->type)) {
                return;
            }
            break;
    }

    if (reorder_qw(src0, ctx->stream())) {
        extra->optimized_feature.reorder = true;
        ++g_ggml_sycl_layout_changes;  // Used to decode/dequan in next steps and avoid re-reordering
        // Drain one-time reorder BCS memcpy + async_free before any cross-device P2P barrier.
        // Safe only outside active SYCL command_graph recording.
        if (ggml_sycl_info().active_device_count > 1 && !g_ggml_sycl_recording_graph) {
            ctx->stream()->wait();
        }
    }
}

void ggml_sycl_opt_for_reorder_dmmv(ggml_backend_sycl_context & ctx, const ggml_tensor * src0,
                                    const ggml_tensor * src1, ggml_tensor * dst) {
    opt_for_reorder(&ctx, src0, src1, dst, mul_mat_algo::DMMV);
}

static ggml_tensor_extra_gpu * ggml_sycl_layout_of(const ggml_tensor * tensor) {
    const ggml_tensor * w = tensor->view_src != nullptr ? tensor->view_src : tensor;
    return w->extra != nullptr && w->buffer != nullptr && ggml_backend_buffer_is_sycl(w->buffer) ? static_cast<ggml_tensor_extra_gpu *>(w->extra) : nullptr;
}

static void restore_weight(const ggml_tensor * w) {
    auto * extra = static_cast<ggml_tensor_extra_gpu *>(w->extra);
    auto * bctx  = static_cast<ggml_backend_sycl_buffer_context *>(w->buffer->context);
    auto & dev   = dpct::dev_mgr::instance().get_device(bctx->device);
    dev.queues_wait_and_throw();
    dpct::queue_ptr stream = bctx->stream ? bctx->stream : &dev.default_queue();

    const size_t size = ggml_nbytes(w);
    std::vector<uint64_t> source(size, 0);
    std::vector<uint8_t>  bytes(size);
    ggml_tensor numbers = *w;
    numbers.data = ggml_sycl_malloc_device(size, *stream);
    GGML_ASSERT(numbers.data != nullptr && "no memory to restore the layout of a weight");
    for (int shift = 0; shift < 64 && (size - 1) >> shift != 0; shift += 8) {
        for (size_t i = 0; i < size; ++i) {
            bytes[i] = (uint8_t) (i >> shift);
        }
        stream->memcpy(numbers.data, bytes.data(), size).wait();
        if (extra->optimized_feature.tiles) {
            ggml_sycl_to_tiles(*stream, &numbers);
        } else {
            GGML_ASSERT(reorder_qw(&numbers, stream));
        }
        stream->memcpy(bytes.data(), numbers.data, size).wait();
        for (size_t i = 0; i < size; ++i) {
            source[i] |= (uint64_t) bytes[i] << shift;
        }
    }
    ggml_sycl_free_device(numbers.data, *stream);

    std::vector<uint8_t> plain(size);
    stream->memcpy(bytes.data(), w->data, size).wait();
    for (size_t i = 0; i < size; ++i) {
        plain[source[i]] = bytes[i];
    }
    stream->memcpy(w->data, plain.data(), size).wait();
    extra->optimized_feature.reorder = false;
    extra->optimized_feature.tiles   = false;
    ++g_ggml_sycl_layout_changes;
}

static void ggml_sycl_restore_layout(const ggml_tensor * tensor) {
    const auto * extra = ggml_sycl_layout_of(tensor);
    if (extra != nullptr && (extra->optimized_feature.reorder || extra->optimized_feature.tiles)) {
        restore_weight(tensor->view_src != nullptr ? tensor->view_src : tensor);
    }
}

static void ggml_sycl_forget_layout(const ggml_tensor * tensor, size_t size) {
    auto * extra = ggml_sycl_layout_of(tensor);
    if (extra == nullptr) {
        return;
    }
    const ggml_tensor * w = tensor->view_src != nullptr ? tensor->view_src : tensor;
    const optimize_feature & has = extra->optimized_feature;
    if (!has.reorder && !has.tiles) {
        return;
    }
    if (size != ggml_nbytes(w)) {
        ggml_sycl_restore_layout(w);
    }
    extra->optimized_feature.reorder = false;
    extra->optimized_feature.tiles   = false;
    ++g_ggml_sycl_layout_changes;
}

static void ggml_sycl_settle_layouts(const ggml_cgraph * cgraph) {
    const auto settle = [](const ggml_tensor * t, bool optimize_feature::* rule) {
        auto * extra = ggml_sycl_layout_of(t);
        if (extra == nullptr || extra->optimized_feature.*rule) {
            return;
        }
        if (extra->optimized_feature.tiles || rule == &optimize_feature::plain) {
            ggml_sycl_restore_layout(t);
        }
        extra->optimized_feature.no_tiles = true;
        extra->optimized_feature.*rule    = true;
    };
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (ggml_sycl_is_idle(node)) {
            continue;
        }
        if (node->view_src != nullptr) {
            settle(node, &optimize_feature::plain);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * src = node->src[j];
            if (src == nullptr || (src->extra == nullptr && src->view_src == nullptr)) {
                continue;
            }
            const bool is_product = node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID;
            if (j != 0 || src->view_src != nullptr || (!is_product && node->op != GGML_OP_GET_ROWS)) {
                settle(src, &optimize_feature::plain);
            } else if (!is_product || node->src[1]->type != GGML_TYPE_F32 || (node->op == GGML_OP_MUL_MAT && ggml_nrows(node->src[1]) != node->src[1]->ne[1])) {
                settle(src, &optimize_feature::no_tiles);
            }
        }
    }
}

// Lazily reorder supported MoE expert weights once their fused path is used.
static void opt_for_reorder_id(ggml_backend_sycl_context * ctx, const ggml_tensor * src0) {
    if (!g_ggml_sycl_enable_optimize || !ctx->opt_feature.reorder) {
        return;
    }
    // Only the formats whose grouped GEMM gains from the reorder are reordered for MoE. Q4_0, Q4_1, Q5_0,
    // Q5_1, NVFP4 and IQ1_M lose 3-37% in the ESIMD grouped GEMM with it, and Q1_0, Q2_0, IQ1_S and IQ4_NL
    // gain nothing there; a weight has one layout for all its kernels.
    switch (src0->type) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_MXFP4:
            break;
        default:
            return;
    }
    // The MoE mat-vec has no fallback for a reordered type it cannot read.
    if (!ggml_sycl_mul_mat_vec_q_id_reorder_supports_type(src0->type)) {
        return;
    }
    // Q5_0, MXFP4, NVFP4, IQ4_NL, and IQ4_XS reorder kernels use 8/16-byte vector loads, so every expert slice must stay aligned.
    if ((src0->type == GGML_TYPE_Q5_0 || src0->type == GGML_TYPE_MXFP4 || src0->type == GGML_TYPE_NVFP4 ||
         src0->type == GGML_TYPE_IQ4_NL || src0->type == GGML_TYPE_IQ4_XS) &&
        (src0->nb[2] % 16 != 0 || (uintptr_t) src0->data % 16 != 0)) {
        return;
    }
    if (src0->type == GGML_TYPE_Q2_K && (src0->nb[2] % 4 != 0 || (uintptr_t) src0->data % 4 != 0)) {
        return;
    }
    if (auto * ex_t = static_cast<ggml_tensor_extra_gpu *>(src0->extra); !ex_t || ex_t->optimized_feature.tiles || ex_t->optimized_feature.plain) {
        return;
    }
    if (src0->type == GGML_TYPE_IQ3_XXS && (src0->nb[2] % 8 != 0 || (uintptr_t) src0->data % 8 != 0)) {
        return;
    }
    if (src0->type == GGML_TYPE_IQ3_S && (src0->nb[2] % 2 != 0 || (uintptr_t) src0->data % 2 != 0)) {
        return;
    }
    // The grouped GEMM loads reordered Q3_K qs and hmask as 16-byte vectors.
    if (src0->type == GGML_TYPE_Q3_K && ((src0->nb[2] / sizeof(block_q3_K)) % 16 != 0 || (uintptr_t) src0->data % 16 != 0)) {
        return;
    }
    // The reordered IQ2_XXS mat-vec and dequantizer load each sub-block's sign/scale word as 4 bytes; a slice
    // of an odd number of 66-byte blocks would put every other expert at 2 mod 4.
    if (src0->type == GGML_TYPE_IQ2_XXS && (src0->nb[2] % 4 != 0 || (uintptr_t) src0->data % 4 != 0)) {
        return;
    }
    ggml_tensor_extra_gpu * extra = static_cast<ggml_tensor_extra_gpu *>(src0->extra);
    if (!extra || extra->optimized_feature.reorder) {
        return;
    }
    if (reorder_qw(src0, ctx->stream())) {
        extra->optimized_feature.reorder = true;
        // Drain one-time reorder BCS memcpy + async_free before any cross-device P2P barrier.
        // Safe only outside active SYCL command_graph recording.
        if (ggml_sycl_info().active_device_count > 1 && !g_ggml_sycl_recording_graph) {
            ctx->stream()->wait();
        }
    }
}


static bool can_use_dequantize_mul_mat_vec(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    // The F16 qk=1 kernel iterates with stride 2*DMMV_X, requiring ne[0] to be
    // a multiple of 2*DMMV_X. BF16 uses a direct F32 GEMV kernel that handles any ne[0].
    // Quantized types use block-structured kernels that only need ne[0] % DMMV_X == 0.
    if (src0->type == GGML_TYPE_BF16 && !ggml_is_contiguous(src0)) {
        return false;
    }
    const int64_t dmmv_x_required = src0->type == GGML_TYPE_F16  ? 2 * GGML_SYCL_DMMV_X :
                                    src0->type == GGML_TYPE_BF16 ? 1 :
                                                                   GGML_SYCL_DMMV_X;
    return ggml_sycl_supports_dmmv(src0->type) && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           src0->ne[0] % dmmv_x_required == 0 && src1->ne[1] == 1;
}

// reordered weights of the types in ggml_sycl_xmx_supports_type() take the XMX kernel for wider batches
static bool can_use_xmx_batch(int device, const ggml_tensor * src0, const ggml_tensor * src1) {
#ifdef GGML_SYCL_MMVQ_HAS_XMX
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(src0->extra);
    return ggml_sycl_xmx_enabled(device) && ggml_sycl_xmx_supports_type(src0->type) && extra &&
           extra->optimized_feature.reorder && src1->ne[1] <= g_ggml_sycl_xmx_max_cols && src1->ne[2] == 1 &&
           src1->ne[3] == 1 &&
           (src1->ne[1] <= 8 || (src0->ne[0] >= 4 * QK_K && src0->ne[0] % QK_K == 0));
#else
    GGML_UNUSED(device);
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);
    return false;
#endif // GGML_SYCL_MMVQ_HAS_XMX
}

static bool can_use_mul_mat_vec_q(int device, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    return ggml_is_quantized(src0->type) && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           (src1->ne[1] <= MMVQ_MAX_BATCH_SIZE || can_use_xmx_batch(device, src0, src1));
}

static bool can_use_mul_mat_q(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    // mmvq and mmq need the __dp4a instruction which is available for gen12+
    // Workaround in https://github.com/ggml-org/llama.cpp/commit/95f84d5ce8b449a9b16009434aca800df504a02e
    if (!ggml_sycl_supports_mmq(src0->type) || src0->type == GGML_TYPE_IQ2_XXS) {
        return false;
    }
#if defined(GGML_SYCL_SUPPORT_XMX) && !defined(GGML_SYCL_FORCE_MMQ)
    if (src1->ne[1] > MMQ_MAX_BATCH_SIZE) {
        return false;
    }
#endif // GGML_SYCL_SUPPORT_XMX && !GGML_SYCL_FORCE_MMQ
    return src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;
}

static void ggml_sycl_mul_mat(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);

    // Handle HADAMARAD hint given from further up the pipeline and pass it to the correct
    // kernel.
    //
    // The op check is not redundant: this backend also routes MUL_MAT_ID through here with a
    // stack copy of dst, which carries MUL_MAT_ID's own op_params. ggml_mul_mat_set_hint()
    // asserts GGML_OP_MUL_MAT for the same reason.
    if (dst->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(dst, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
        ggml_sycl_op_fwht(ctx, src1, dst)) {
        return;
    }

    if (ggml_sycl_is_in_tiles(src0)) {
        ggml_sycl_mul_mat_tiles(ctx, dst);
        return;
    }

    if (ggml_sycl_can_mul_mat_dense(ctx, dst)) {
        opt_for_reorder(&ctx, src0, src1, dst, mul_mat_algo::MMVQ);
        if (ggml_sycl_mul_mat_dense(ctx, dst)) {
            return;
        }
    }

    const bool split = ggml_backend_buffer_is_sycl_split(src0->buffer);
    int64_t min_compute_capability = INT_MAX;

    if (split) {
        ggml_backend_sycl_split_buffer_type_context * buft_ctx =
            (ggml_backend_sycl_split_buffer_type_context *) src0->buffer->buft->context;
        auto & tensor_split = buft_ctx->tensor_split;
        for (int id = 0; id < ggml_sycl_info().device_count; ++id) {
            // skip devices that are not going to do any work:
            if (tensor_split[id] >= (id + 1 < ggml_sycl_info().device_count ? tensor_split[id + 1] : 1.0f)) {
                continue;
            }

            if (min_compute_capability > ggml_sycl_info().devices[id].cc) {
                min_compute_capability = ggml_sycl_info().devices[id].cc;
            }
        }
    } else {
        min_compute_capability = ggml_sycl_info().devices[ctx.device].cc;
    }

    // check data types and tensor shapes for custom matrix multiplication kernels:
    bool use_dequantize_mul_mat_vec = can_use_dequantize_mul_mat_vec(src0, src1, dst);
    if (src0->type == GGML_TYPE_Q5_0 && src0->extra &&
        static_cast<const ggml_tensor_extra_gpu *>(src0->extra)->optimized_feature.reorder) {
        use_dequantize_mul_mat_vec = false;
    }
    if (src1->ne[1] == 1 && ggml_sycl_xmx_min_cols(src0->type) == 1 && can_use_xmx_batch(ctx.device, src0, src1)) {
        use_dequantize_mul_mat_vec = false;
    }
#ifdef GGML_SYCL_F16
    // dmmv may convert src1 to f16 in this build [TAG_GGML_PREC]; BF16 reads src1 directly as f32.
    if (src0->type != GGML_TYPE_BF16) {
        use_dequantize_mul_mat_vec = use_dequantize_mul_mat_vec && ggml_sycl_src1_f16_ok(dst);
    }
#endif

    // Bootstrap reorder before checking can_use_xmx_batch() for ne[1] in (MMVQ_MAX_BATCH_SIZE..xmx_max_cols].
    if (!split && !g_ggml_sycl_prioritize_dmmv && ggml_is_quantized(src0->type) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src1->ne[1] > MMVQ_MAX_BATCH_SIZE && src1->ne[1] <= g_ggml_sycl_xmx_max_cols &&
        should_reorder_tensor(ctx, dst)) {
        opt_for_reorder(&ctx, src0, src1, dst, mul_mat_algo::MMVQ);
    }

    bool use_mul_mat_vec_q = can_use_mul_mat_vec_q(ctx.device, src0, src1, dst);

    bool use_mul_mat_q = can_use_mul_mat_q(src0, src1, dst);

    // When reorder is enabled, both ESIMD, MMVQ and DMMV kernels may be used. For
    // best performance use ESIMD when supported, followed by MMVQ, and finally DMMV.
    // But the reordered ESIMD path cannot be used without reordered MMVQ. A later
    // multi-token call (ne[1] in 2..8) will take the MMVQ path and it would read the
    // reordered bytes as if they were still the unreordered layout.

    if (!g_ggml_sycl_prioritize_dmmv && ((should_reorder_tensor(ctx, dst) &&
                                          ggml_sycl_supports_reorder_mmvq(src0->type)))) {
        bool use = g_ggml_sycl_enable_esimd && ggml_sycl_supports_reorder_esimd(src0->type);
        // Arc770 get benefit with Q4_0 by skipping MMVQ path
        if (!(ggml_sycl_info().devices[ctx.device].hw_info.arch ==
                    gpu_arch::intel_gpu_acm_g10 &&
                src0->type == GGML_TYPE_Q4_0)) {
            use = use || !use_mul_mat_vec_q;
        }
        use_dequantize_mul_mat_vec = use_dequantize_mul_mat_vec && use;
    }

    if (!split && src0->type == GGML_TYPE_F16 && ggml_is_permuted(src0) && ggml_is_permuted(src1) && src1->ne[1] == 1) {
        // TODO: Refactor and cleanup of mul mat dispatching.
        if (src0->ne[3] == 1 && src1->ne[3] == 1) {
            // KQ single-batch
            // mmv p021 was specific for these dimensions
            ggml_sycl_mul_mat_vec_p021(ctx, src0, src1, dst);
        } else {
            // The kernel from the if path is faster for that specific case, but does not support all mul mats.
            ggml_sycl_mul_mat_batched_sycl(ctx, src0, src1, dst);
        }
    } else if (!split && (src0->type == GGML_TYPE_F16
#ifdef GGML_SYCL_HAS_BF16
                          || src0->type == GGML_TYPE_BF16
#endif
                         ) && !ggml_is_contiguous(src0) && !ggml_is_transposed(src1) && src1->ne[1] == 1 && src1->ne[3] == 1) {
        // KQV single-batch
        ggml_sycl_mul_mat_vec_nc(ctx, src0, src1, dst);
    } else if (!split && src0->type == GGML_TYPE_F16 && !ggml_is_transposed(src0) && !ggml_is_transposed(src1) && src1->ne[2] * src1->ne[3] > 1) {
        // KQ + KQV multi-batch
        ggml_sycl_mul_mat_batched_sycl(ctx, src0, src1, dst);
#if defined(GGML_SYCL_HAS_BF16)
    } else if (!split && src0->type == GGML_TYPE_BF16 && !ggml_is_transposed(src0) && !ggml_is_transposed(src1) && src1->ne[2] * src1->ne[3] > 1) {
        // KQ + KQV multi-batch, native BF16 batched GEMM (oneDNN / oneMKL)
        ggml_sycl_mul_mat_batched_sycl<sycl::ext::oneapi::bfloat16>(ctx, src0, src1, dst);
#endif
    } else if (!split && ggml_sycl_mul_mat_f32_small_k(ctx, src0, src1, dst)) {
        return;
    } else if (!split && can_use_mul_mat_batched_f32(src0, src1, dst)) {
        ggml_sycl_mul_mat_batched_f32(ctx, src0, src1, dst);
    } else if (use_dequantize_mul_mat_vec) {
        opt_for_reorder(&ctx, src0, src1, dst, mul_mat_algo::DMMV);
        ggml_sycl_op_mul_mat<no_quantize_q8_1>(ctx, src0, src1, dst, ggml_sycl_op_dequantize_mul_mat_vec);
    } else if (use_mul_mat_vec_q) {
        opt_for_reorder(&ctx, src0, src1, dst, mul_mat_algo::MMVQ);
        ggml_tensor_extra_gpu * extra = static_cast<ggml_tensor_extra_gpu *>(src0->extra);
        if (extra && extra->optimized_feature.reorder) {
            ggml_sycl_op_mul_mat<quantize_and_reorder_q8_1_soa>(ctx, src0, src1, dst, ggml_sycl_op_mul_mat_vec_q);
        } else {
            ggml_sycl_op_mul_mat<quantize_q8_1>(ctx, src0, src1, dst, ggml_sycl_op_mul_mat_vec_q);
        }
    } else if (use_mul_mat_q) {
        ggml_sycl_op_mul_mat<quantize_q8_1>(ctx, src0, src1, dst, ggml_sycl_op_mul_mat_q);
    } else {
        ggml_sycl_op_mul_mat<no_quantize_q8_1>(ctx, src0, src1, dst, ggml_sycl_op_mul_mat_sycl);
    }
}

// {mul_mat(gate), mul_mat(up), GLU} over the standard (non-reorder) weight layout,
// for quant pairs the reorder kernel does not cover (mixed gate/up types, e.g. UD-Q4_K_XL's
// iq4_xs gate + q5_K up). Two launches replace five: one shared q8_1 quantization and one
// dual-GEMV+GLU.
static bool ggml_sycl_mul_mat_glu_mmvq_plain(ggml_backend_sycl_context & ctx, ggml_tensor * glu,
                                             ggml_tensor * gate, ggml_tensor * up, const ggml_tensor * wu,
                                             const ggml_tensor * wg, const ggml_tensor * act) {
    // weights already migrated to the reorder layout would be misread by the plain kernel
    const auto * extra_u = static_cast<const ggml_tensor_extra_gpu *>(wu->extra);
    const auto * extra_g = static_cast<const ggml_tensor_extra_gpu *>(wg->extra);
    if ((extra_u && extra_u->optimized_feature.reorder) || (extra_g && extra_g->optimized_feature.reorder)) {
        return false;
    }

    // the plain kernel only covers q5_K / iq4_xs pairs: bail before quantizing the activation
    const auto plain_type = [](ggml_type t) { return t == GGML_TYPE_Q5_K || t == GGML_TYPE_IQ4_XS; };
    if (!plain_type(wu->type) || !plain_type(wg->type)) {
        return false;
    }

    // log the up mat-mul: glu's own srcs are the two intermediates the fusion never materialises
    scope_op_debug_print scope_dbg_print(__func__, up, /*num_src=*/2, " : fused with gate + GLU (plain layout)");

    const int64_t ne00 = wu->ne[0];
    const int64_t ne11 = act->ne[1];

    const queue_ptr stream = ctx.stream();
    const int src1_padded_cols = GGML_PAD((int) ne00, MATRIX_ROW_PADDING);

    ggml_sycl_pool_alloc<char> src1_q8_alloc;
    char * src1_ddq = ggml_sycl_get_or_quantize_q8_1<quantize_q8_1>(
        ctx, (const float *) act->data, ggml_nbytes(act), ne00, ne11, src1_padded_cols,
        src1_q8_alloc, stream, up);

    return ggml_sycl_mul_mat_vec_q_glu_plain(wg->type, wu->type, ggml_get_glu_op(glu), wg->data, wu->data,
                                             src1_ddq, (float *) glu->data, (int) ne00, (int) wu->ne[1],
                                             (int) ne11,
                                             /*stride_col_y=*/src1_padded_cols / QK8_1,
                                             /*stride_col_dst=*/(int) glu->ne[0], stream);
    GGML_UNUSED(gate);
}

// Gate and up weights of one type on the XMX engines: one launch reads the activations once and applies the GLU.
// Both weights must already be in the reorder layout. Returns false if the kernel declined.
static bool ggml_sycl_mul_mat_glu_xmx(ggml_backend_sycl_context & ctx,
                                      ggml_tensor *               glu,
                                      ggml_tensor *               up,
                                      const ggml_tensor *         wu,
                                      const ggml_tensor *         wg,
                                      const ggml_tensor *         act) {
    const int64_t ne00 = wu->ne[0];
    const int64_t ne11 = act->ne[1];

    const queue_ptr stream           = ctx.stream();
    const int       src1_padded_cols = GGML_PAD((int) ne00, MATRIX_ROW_PADDING);
    const int       stride_y_bytes   = src1_padded_cols * (int) sizeof(block_q8_1) / QK8_1;

    // log the up mat-mul: glu's own srcs are the two intermediates the fusion never materialises
    scope_op_debug_print scope_dbg_print(__func__, up, /*num_src=*/2, " : fused with gate + GLU (XMX)");

    ggml_sycl_pool_alloc<char> src1_q8_alloc;
    char *                     src1_ddq = ggml_sycl_get_or_quantize_q8_1<quantize_and_reorder_q8_1_soa>(
        ctx, (const float *) act->data, ggml_nbytes(act), ne00, ne11, src1_padded_cols,
        src1_q8_alloc, stream, up);

    return ggml_sycl_mul_mat_vec_q_glu_xmx(ctx.device, wu->type, ggml_get_glu_op(glu), wu->data, wg->data, src1_ddq,
                                           (float *) glu->data, (int) ne00, (int) wu->ne[1], (int) ne11, stride_y_bytes,
                                           /*stride_col_dst=*/(int) glu->ne[0], stream);
}

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
// {mul_mat(gate), mul_mat(up), GLU} on the reorder layout via the ESIMD DMMV kernel, for
// same-type K-quant or Q8_0 pairs and a single activation column. It reads the F32 activation
// directly, so one launch replaces three and no q8_1 quantization is needed.
static bool ggml_sycl_mul_mat_glu_dmmv_esimd(ggml_backend_sycl_context & ctx, ggml_tensor * glu,
                                             ggml_tensor * gate, ggml_tensor * up, const ggml_tensor * wu,
                                             const ggml_tensor * wg, const ggml_tensor * act) {
    // install the reorder (SoA) layout the kernel needs, as the unfused DMMV path would
    opt_for_reorder(&ctx, wu, act, up, mul_mat_algo::DMMV);
    opt_for_reorder(&ctx, wg, act, gate, mul_mat_algo::DMMV);

    const auto * extra_u = static_cast<const ggml_tensor_extra_gpu *>(wu->extra);
    const auto * extra_g = static_cast<const ggml_tensor_extra_gpu *>(wg->extra);
    if (!extra_u || !extra_g || !extra_u->optimized_feature.reorder || !extra_g->optimized_feature.reorder) {
        return false;
    }

    // the kernel reads the activation while writing the output; if ggml-alloc reused act's memory for glu,
    // stage the small activation vector into a temporary pool buffer before launching the fused kernel.
    const char * act_begin = (const char *) act->data;
    const char * glu_begin = (const char *) glu->data;
    const bool overlaps = act_begin < glu_begin + ggml_nbytes(glu) && glu_begin < act_begin + ggml_nbytes(act);
    ggml_sycl_pool_alloc<float> act_tmp(ctx.pool());
    const float * act_ptr = (const float *) act->data;
    if (overlaps) {
        act_tmp.alloc(ggml_nelements(act));
        ctx.stream()->memcpy(act_tmp.get(), act->data, ggml_nbytes(act));
        act_ptr = act_tmp.get();
    }

    // log the up mat-mul: glu's own srcs are the two intermediates the fusion never materialises
    scope_op_debug_print scope_dbg_print(__func__, up, /*num_src=*/2, " : fused with gate + GLU (ESIMD)");

    return ggml_sycl_dequantize_mul_mat_vec_glu_reorder_esimd(wu->type, ggml_get_glu_op(glu), wu->data, wg->data,
                                                              act_ptr, (float *) glu->data,
                                                              (int) wu->ne[0], (int) wu->ne[1], ctx.stream());
}
#endif

static bool ggml_sycl_mul_mat_id_mmvq_eligible(
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst);

static bool ggml_sycl_ranges_overlap(const void * a, size_t a_bytes, const void * b, size_t b_bytes) {
    const char * ab = (const char *) a;
    const char * bb = (const char *) b;
    return ab < bb + b_bytes && bb < ab + a_bytes;
}

// Fused MoE {MUL_MAT_ID(gate_up), VIEW(gate), VIEW(up), GLU} for small-batch reordered Q8_0 via ESIMD.
static bool ggml_sycl_mul_mat_id_split_glu_fused(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int node_idx) {
    static const int moe_glu_fuse = ggml_sycl_get_env("GGML_SYCL_MOE_GLU_FUSE", 1);
    static const int moe_esimd    = ggml_sycl_get_env("GGML_SYCL_MOE_ESIMD", 1);
    if (!g_ggml_sycl_enable_fusion || !moe_glu_fuse || !moe_esimd || !g_ggml_sycl_enable_esimd) {
        return false;
    }
    if (!ggml_can_fuse_subgraph(cgraph, node_idx,
            { GGML_OP_MUL_MAT_ID, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_GLU }, { node_idx + 3 })) {
        return false;
    }
    ggml_tensor * gate_up = cgraph->nodes[node_idx];
    ggml_tensor * v0      = cgraph->nodes[node_idx + 1];
    ggml_tensor * v1      = cgraph->nodes[node_idx + 2];
    ggml_tensor * glu     = cgraph->nodes[node_idx + 3];

    const ggml_glu_op glu_op = ggml_get_glu_op(glu);
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU) {
        return false;
    }
    if (ggml_get_src_scale(gate_up, 0) != nullptr) {
        return false;
    }
    const ggml_tensor * v_gate = glu->src[0];
    const ggml_tensor * v_up   = glu->src[1];
    if (!((v_gate == v0 && v_up == v1) || (v_gate == v1 && v_up == v0))) {
        return false;
    }
    if (v_gate->view_src != gate_up || v_up->view_src != gate_up) {
        return false;
    }
    const int64_t n_ff = gate_up->ne[0] / 2;
    const int64_t n_tokens = gate_up->ne[2];
    if (gate_up->ne[0] != 2 * n_ff || v_gate->ne[0] != n_ff || v_up->ne[0] != n_ff ||
        v_gate->ne[1] != gate_up->ne[1] || v_up->ne[1] != gate_up->ne[1] ||
        v_gate->ne[2] != n_tokens || v_up->ne[2] != n_tokens || n_tokens < 1 ||
        v_gate->nb[1] != gate_up->nb[1] || v_up->nb[1] != gate_up->nb[1] ||
        v_gate->nb[2] != gate_up->nb[2] || v_up->nb[2] != gate_up->nb[2]) {
        return false;
    }
    const size_t half_bytes = (size_t) n_ff * gate_up->nb[0];
    bool swapped = ggml_get_op_params_i32(glu, 1) != 0;
    if (v_gate->view_offs == 0 && v_up->view_offs == half_bytes) {
        // normal
    } else if (v_gate->view_offs == half_bytes && v_up->view_offs == 0) {
        swapped = !swapped;
    } else {
        return false;
    }

    const ggml_tensor * src0 = gate_up->src[0];
    const ggml_tensor * src1 = gate_up->src[1];
    const ggml_tensor * ids  = gate_up->src[2];
    if (src0->type != GGML_TYPE_Q8_0 || ggml_backend_buffer_is_sycl_split(src0->buffer) ||
        !ggml_is_contiguous(src0) || !ggml_is_contiguous(glu) || glu->type != GGML_TYPE_F32 ||
        glu->ne[0] != n_ff || glu->ne[1] != ids->ne[0] || glu->ne[2] != n_tokens) {
        return false;
    }
    if (!ggml_sycl_mul_mat_id_mmvq_eligible(src0, src1, ids, gate_up)) {
        return false;
    }
    const bool ov_src1 = ggml_sycl_ranges_overlap(glu->data, ggml_nbytes(glu), src1->data, ggml_nbytes(src1));
    const bool ov_ids  = ggml_sycl_ranges_overlap(glu->data, ggml_nbytes(glu), ids->data,  ggml_nbytes(ids));

    opt_for_reorder_id(&ctx, src0);
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(src0->extra);
    if (!extra || !extra->optimized_feature.reorder) {
        return false;
    }
    ggml_sycl_pool_alloc<uint8_t> src1_tmp(ctx.pool());
    ggml_sycl_pool_alloc<uint8_t> ids_tmp(ctx.pool());
    const float *   src1_ptr = (const float *) src1->data;
    const int32_t * ids_ptr  = (const int32_t *) ids->data;
    if (ov_src1) {
        src1_tmp.alloc(ggml_nbytes(src1));
        ctx.stream()->memcpy(src1_tmp.get(), src1->data, ggml_nbytes(src1));
        src1_ptr = (const float *) src1_tmp.get();
    }
    if (ov_ids) {
        ids_tmp.alloc(ggml_nbytes(ids));
        ctx.stream()->memcpy(ids_tmp.get(), ids->data, ggml_nbytes(ids));
        ids_ptr = (const int32_t *) ids_tmp.get();
    }
    const size_t src1_f32_stride = (src1->ne[1] == 1) ? 0 : src1->nb[1];
    return ggml_sycl_dequantize_mul_mat_vec_q8_0_id_glu_reorder_esimd(
        glu_op, src0->data, src0->data, src1_ptr, ids_ptr,
        (float *) glu->data, (int) src1->ne[0], (int) src0->ne[1], (int) n_ff,
        /*split_gate_up=*/ true, swapped, (int) ids->ne[0], (int) n_tokens,
        src0->nb[2], ids->nb[1], glu->nb[1], glu->nb[2], src1_f32_stride, src1->nb[2], ctx.stream());
}

// Fused MoE {MUL_MAT_ID(gate), MUL_MAT_ID(up), GLU} for small-batch same-type reordered expert weights.
static bool ggml_sycl_mul_mat_id_glu_fused(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int node_idx) {
    static const int moe_glu_fuse = ggml_sycl_get_env("GGML_SYCL_MOE_GLU_FUSE", 1);
    static const int moe_esimd    = ggml_sycl_get_env("GGML_SYCL_MOE_ESIMD", 1);
    if (!g_ggml_sycl_enable_fusion || !moe_glu_fuse) {
        return false;
    }
    if (!ggml_can_fuse_subgraph(cgraph, node_idx,
            { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU }, { node_idx + 2 })) {
        return false;
    }
    ggml_tensor * n0  = cgraph->nodes[node_idx];
    ggml_tensor * n1  = cgraph->nodes[node_idx + 1];
    ggml_tensor * glu = cgraph->nodes[node_idx + 2];

    const ggml_glu_op glu_op = ggml_get_glu_op(glu);
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU) {
        return false;
    }
    const bool swapped = ggml_get_op_params_i32(glu, 1) != 0;
    ggml_tensor * gate = swapped ? glu->src[1] : glu->src[0];
    ggml_tensor * up   = swapped ? glu->src[0] : glu->src[1];
    if (!((gate == n0 && up == n1) || (gate == n1 && up == n0))) {
        return false;
    }
    if (ggml_get_src_scale(gate, 0) != nullptr || ggml_get_src_scale(up, 0) != nullptr) {
        return false;
    }

    const ggml_tensor * wg  = gate->src[0];
    const ggml_tensor * wu  = up->src[0];
    const ggml_tensor * act = gate->src[1];
    if (ggml_sycl_is_in_tiles(wg) || ggml_sycl_is_in_tiles(wu)) {
        return false;
    }
    const ggml_tensor * ids = gate->src[2];
    if (act != up->src[1] || ids != up->src[2] || wg->type != wu->type ||
        !ggml_are_same_shape(wg, wu) || wg->nb[2] != wu->nb[2] ||
        !ggml_is_contiguous(wg) || !ggml_is_contiguous(wu) || !ggml_is_contiguous(glu) ||
        ggml_backend_buffer_is_sycl_split(wg->buffer) || ggml_backend_buffer_is_sycl_split(wu->buffer) ||
        glu->type != GGML_TYPE_F32 || glu->ne[0] != wg->ne[1] || glu->ne[1] != ids->ne[0] || glu->ne[2] != act->ne[2]) {
        return false;
    }
    if (!ggml_sycl_mul_mat_vec_q_id_reorder_supports_type(wg->type) ||
        !ggml_sycl_mul_mat_id_mmvq_eligible(wg, act, ids, gate) ||
        !ggml_sycl_mul_mat_id_mmvq_eligible(wu, act, ids, up)) {
        return false;
    }
    if (ggml_sycl_ranges_overlap(glu->data, ggml_nbytes(glu), act->data, ggml_nbytes(act)) ||
        ggml_sycl_ranges_overlap(glu->data, ggml_nbytes(glu), ids->data, ggml_nbytes(ids))) {
        return false;
    }

    opt_for_reorder_id(&ctx, wg);
    opt_for_reorder_id(&ctx, wu);
    const auto * eg = static_cast<const ggml_tensor_extra_gpu *>(wg->extra);
    const auto * eu = static_cast<const ggml_tensor_extra_gpu *>(wu->extra);
    if (!eg || !eg->optimized_feature.reorder || !eu || !eu->optimized_feature.reorder) {
        return false;
    }

    const queue_ptr stream         = ctx.stream();
    const int64_t   ne10           = act->ne[0];
    const int64_t   ne11           = act->ne[1];
    const int       n_experts_used = (int) ids->ne[0];
    const int       n_tokens       = (int) act->ne[2];
    const int       nrows          = (int) wg->ne[1];

    if (moe_esimd && g_ggml_sycl_enable_esimd && wg->type == GGML_TYPE_Q8_0) {
        const size_t src1_f32_stride = (ne11 == 1) ? 0 : act->nb[1];
        if (ggml_sycl_dequantize_mul_mat_vec_q8_0_id_glu_reorder_esimd(
                glu_op, wg->data, wu->data, (const float *) act->data, (const int32_t *) ids->data,
                (float *) glu->data, (int) ne10, nrows, nrows,
                /*split_gate_up=*/ false, /*swapped=*/ false, n_experts_used, n_tokens,
                wg->nb[2], ids->nb[1], glu->nb[1], glu->nb[2], src1_f32_stride, act->nb[2], stream)) {
            return true;
        }
    }

    const int     src1_padded_cols = GGML_PAD((int) ne10, MATRIX_ROW_PADDING);
    const int64_t total_src1_rows  = ne11 * n_tokens;
    ggml_sycl_pool_alloc<char> src1_q8_alloc;
    char * src1_ddq = ggml_sycl_get_or_quantize_q8_1<quantize_and_reorder_q8_1_soa>(
        ctx, (const float *) act->data, ggml_nbytes(act), ne10, total_src1_rows, src1_padded_cols,
        src1_q8_alloc, stream, glu);

    const size_t bytes_per_qrow    = (size_t) src1_padded_cols * sizeof(block_q8_1) / QK8_1;
    const size_t src1_row_stride   = (ne11 == 1) ? 0 : bytes_per_qrow;
    const size_t src1_token_stride = (size_t) ne11 * bytes_per_qrow;

    if (ggml_sycl_mul_mat_vec_q_id_glu_xmx(
            ctx, wg->type, glu_op, wg->data, wu->data, src1_ddq, (const int32_t *) ids->data,
            (float *) glu->data, (int) ne10, nrows, (int) wg->ne[2], n_experts_used, n_tokens,
            wg->nb[2], ids->nb[1], glu->nb[1], glu->nb[2], src1_row_stride, src1_token_stride,
            (int) bytes_per_qrow, stream)) {
        return true;
    }

    return ggml_sycl_mul_mat_vec_q_id_glu_reorder(
        wg->type, glu_op, wg->data, wu->data, src1_ddq, (const int32_t *) ids->data,
        (float *) glu->data, (int) ne10, nrows, n_experts_used, n_tokens,
        wg->nb[2], ids->nb[1], glu->nb[1], glu->nb[2], src1_row_stride, src1_token_stride, stream);
}

// Fused dense-FFN mat-vec for the {mul_mat(gate), mul_mat(up), GLU} subgraph at node_idx.
// Returns false if it declined, in which case the caller runs the three nodes normally.
static bool ggml_sycl_mul_mat_glu_fused(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int node_idx) {
    if (!ggml_sycl_can_fuse(cgraph, node_idx, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, {})) {
        return false;
    }

    ggml_tensor *       glu  = cgraph->nodes[node_idx + 2];
    ggml_tensor *       gate = glu->src[0];
    ggml_tensor *       up   = glu->src[1];
    const ggml_tensor * wu   = up->src[0];
    const ggml_tensor * wg   = gate->src[0];
    const ggml_tensor * act  = up->src[1];

    // this writes glu->data directly rather than the per-device row slices that
    // ggml_sycl_op_mul_mat() stitches back together, so it cannot serve split weights
    if (ggml_backend_buffer_is_sycl_split(wu->buffer) || ggml_backend_buffer_is_sycl_split(wg->buffer)) {
        return false;
    }
    if (ggml_sycl_is_in_tiles(wu) || ggml_sycl_is_in_tiles(wg)) {
        return false;
    }

#ifdef GGML_SYCL_HAS_BF16
    if (wu->type == GGML_TYPE_BF16 && wg->type == GGML_TYPE_BF16) {
        const char * act_begin = (const char *) act->data;
        const char * glu_begin = (const char *) glu->data;
        const bool overlaps = act_begin < glu_begin + ggml_nbytes(glu) && glu_begin < act_begin + ggml_nbytes(act);
        ggml_sycl_pool_alloc<float> act_tmp(ctx.pool());
        const float * act_ptr = (const float *) act->data;
        if (overlaps) {
            const size_t n = ggml_nelements(act);
            act_tmp.alloc(n);
            ctx.stream()->memcpy(act_tmp.get(), act_ptr, n * sizeof(float));
            act_ptr = act_tmp.get();
        }
        scope_op_debug_print scope_dbg_print(__func__, up, /*num_src=*/2, " : fused with gate + GLU (BF16)");
        SYCL_CHECK(ggml_sycl_set_device(ctx.device));
        return ggml_sycl_mul_mat_bf16_glu(ggml_get_glu_op(glu), wg->data, wu->data, act_ptr, (float *) glu->data,
                                          (int) wu->ne[0], (int) wu->ne[1], (int) act->ne[1], (int) glu->ne[0],
                                          ctx.device, ctx.stream());
    }
#endif

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    // single-column same-type K-quant or Q8_0 pairs take the ESIMD kernel, as the unfused mul-mats
    // would via DMMV; if the reorder layout could not be installed, fall through to mmvq
    if (g_ggml_sycl_enable_esimd && wu->type == wg->type && act->ne[1] == 1 &&
        ggml_sycl_supports_reorder_esimd(wu->type) &&
        ggml_sycl_mul_mat_glu_dmmv_esimd(ctx, glu, gate, up, wu, wg, act)) {
        return true;
    }
#endif

    // with DMMV prioritised the unfused path would not have gone through mmvq at all
    if (g_ggml_sycl_prioritize_dmmv) {
        return false;
    }

    // gate and up of one type the XMX kernel handles, it needs the reorder layout like the unfused mmvq path
    if (wg->type == wu->type && ggml_sycl_xmx_supports_type(wu->type) && gate->src[1] == act &&
        act->ne[1] >= ggml_sycl_xmx_min_cols(wu->type) && act->ne[1] <= g_ggml_sycl_xmx_glu_max_cols) {
        opt_for_reorder(&ctx, wu, act, up, mul_mat_algo::MMVQ);
        opt_for_reorder(&ctx, wg, act, gate, mul_mat_algo::MMVQ);
        if (can_use_xmx_batch(ctx.device, wu, act) && can_use_xmx_batch(ctx.device, wg, act) &&
            ggml_sycl_mul_mat_glu_xmx(ctx, glu, up, wu, wg, act)) {
            return true;
        }
    }

    // the kernels below take up to MMVQ_MAX_BATCH_SIZE columns, a wider batch got here for the XMX kernel
    if (act->ne[1] > MMVQ_MAX_BATCH_SIZE) {
        return false;
    }

    // quant pairs the reorder kernel does not serve (mixed gate/up types, q5_K off BMG) take the
    // standard-layout fused path instead; same-type q4_K / q5_K keep the reorder path below
    const bool reorder_pair = wg->type == wu->type &&
        (wu->type == GGML_TYPE_Q4_K || (wu->type == GGML_TYPE_Q5_K && ggml_sycl_q5_k_mmvq_reuse(ctx.device)));
    if (!reorder_pair) {
        const auto is_plain_type = [](ggml_type type) {
            return type == GGML_TYPE_Q5_K || type == GGML_TYPE_IQ4_XS;
        };
        if (!is_plain_type(wu->type) || !is_plain_type(wg->type)) {
            return false;
        }
        return ggml_sycl_mul_mat_glu_mmvq_plain(ctx, glu, gate, up, wu, wg, act);
    }

    // past 5 columns the two unfused q5_K GEMVs are faster than the fused kernel
    if (wu->type == GGML_TYPE_Q5_K && act->ne[1] > 5) {
        return false;
    }

    // install the reorder (SoA) layout the fused kernel needs, as the unfused mmvq path would;
    // a no-op once done. after the bail checks so a declined op does not pay for it.
    opt_for_reorder(&ctx, wu, act, up, mul_mat_algo::MMVQ);
    opt_for_reorder(&ctx, wg, act, gate, mul_mat_algo::MMVQ);

    const auto * extra_u = static_cast<const ggml_tensor_extra_gpu *>(wu->extra);
    const auto * extra_g = static_cast<const ggml_tensor_extra_gpu *>(wg->extra);
    if (!extra_u || !extra_g || !extra_u->optimized_feature.reorder || !extra_g->optimized_feature.reorder) {
        return false;
    }

    // log the up mat-mul: glu's own srcs are the two intermediates the fusion never materialises
    scope_op_debug_print scope_dbg_print(__func__, up, /*num_src=*/2, " : fused with gate + GLU");

    const int64_t ne00 = wu->ne[0];
    const int64_t ne11 = act->ne[1];

    const queue_ptr stream           = ctx.stream();
    const int       src1_padded_cols = GGML_PAD((int) ne00, MATRIX_ROW_PADDING);

    // one activation, quantized once and fully consumed into src1_ddq before the GEMV on this
    // in-order queue, so glu->data aliasing the dead activation needs no memory-range check
    ggml_sycl_pool_alloc<char> src1_q8_alloc;
    char *                     src1_ddq = ggml_sycl_get_or_quantize_q8_1<quantize_and_reorder_q8_1_soa>(
        ctx, (const float *) act->data, ggml_nbytes(act), ne00, ne11, src1_padded_cols,
        src1_q8_alloc, stream, glu);

    return ggml_sycl_mul_mat_vec_q_glu_reorder(wu->type, ggml_get_glu_op(glu), wu->data, wg->data, src1_ddq,
                                               (float *) glu->data, (int) ne00, (int) wu->ne[1], (int) ne11,
                                               /*stride_col_y_bytes=*/src1_padded_cols * (int) sizeof(block_q8_1) /
                                                   QK8_1,
                                               /*stride_col_dst=*/(int) glu->ne[0], stream);
}

// Batch the run of consecutive L2_NORM siblings starting at node_idx into one launch.
// Returns the number of extra graph nodes consumed, or 0 if the run is shorter than two
// (the caller then runs the norm through the per-tensor kernel).
static int ggml_sycl_l2_norm_batch_fused(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int node_idx) {
    static const int enable_l2_batch = ggml_sycl_get_env("GGML_SYCL_L2_NORM_BATCH", 1);
    const ggml_tensor * node = cgraph->nodes[node_idx];
    const ggml_backend_buffer_type_t dev_buft = ggml_backend_sycl_buffer_type(ctx.device);
    if (!enable_l2_batch || node->type != GGML_TYPE_F32 ||
        node->src[0]->type != GGML_TYPE_F32 || node->src[0]->ne[0] >= 1024 ||
        !node->buffer || !node->src[0]->buffer ||
        ggml_backend_buffer_is_sycl_split(node->buffer) || ggml_backend_buffer_is_sycl_split(node->src[0]->buffer) ||
        node->buffer->buft != dev_buft || node->src[0]->buffer->buft != dev_buft) {
        return 0;
    }

    ggml_tensor * batch[GGML_SYCL_L2_BATCH_MAX];
    int           count = 0;
    int           last  = node_idx;
    float         eps0;
    memcpy(&eps0, node->op_params, sizeof(float));

    // Conservative aliasing test: the batched norms run concurrently in one kernel,
    // so none may read what another writes, and none may write where another writes.
    auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * ab = (const char *) a->data;
        const char * bb = (const char *) b->data;
        return ab < bb + ggml_nbytes(b) && bb < ab + ggml_nbytes(a);
    };

    for (int j = node_idx; j < cgraph->n_nodes && count < GGML_SYCL_L2_BATCH_MAX; ++j) {
        ggml_tensor * nj = cgraph->nodes[j];
        if (ggml_is_empty(nj) || nj->op == GGML_OP_RESHAPE || nj->op == GGML_OP_TRANSPOSE ||
            nj->op == GGML_OP_VIEW || nj->op == GGML_OP_PERMUTE || nj->op == GGML_OP_NONE ||
            (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;  // not a launch; cannot break a run of adjacent norms
        }
        if (nj->op != GGML_OP_L2_NORM || nj->type != GGML_TYPE_F32 ||
            nj->src[0]->type != GGML_TYPE_F32 || !ggml_are_same_shape(nj, node) ||
            !ggml_are_same_shape(nj->src[0], node->src[0]) ||
            !nj->buffer || !nj->src[0]->buffer ||
            ggml_backend_buffer_is_sycl_split(nj->buffer) || ggml_backend_buffer_is_sycl_split(nj->src[0]->buffer) ||
            nj->buffer->buft != dev_buft || nj->src[0]->buffer->buft != dev_buft) {
            break;  // any other launch ends the run
        }
        bool same_nb = true;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (nj->nb[d] != node->nb[d] || nj->src[0]->nb[d] != node->src[0]->nb[d]) {
                same_nb = false;
                break;
            }
        }
        if (!same_nb) {
            break;  // one nb[] stride set is shared by the whole batch
        }
        float epsj;
        memcpy(&epsj, nj->op_params, sizeof(float));
        if (epsj != eps0) {
            break;  // eps mismatch ends the run
        }
        bool indep = true;
        for (int k = 0; k < count; ++k) {
            if (overlaps(nj->src[0], batch[k]) || overlaps(nj, batch[k])) {
                indep = false;
                break;
            }
        }
        if (!indep) {
            break;  // an overlapping tensor would race inside one launch
        }
        batch[count++] = nj;
        last           = j;
    }
    if (count < 2) {
        return 0;  // a lone norm falls through to the per-tensor kernel
    }
    ggml_sycl_l2_norm_batch(ctx, batch, count);
    return last - node_idx;
}


__dpct_inline__ static void k_copy_src1_to_contiguous(
    const char *__restrict__ src1_original, char *__restrict__ src1_contiguous,
    const mmid_row_mapping *__restrict__ row_mapping,
    int64_t ne11, int64_t ne10, size_t nb11, size_t nb12,
    const sycl::nd_item<3> &item_ct1) {
    const int32_t src1_row = item_ct1.get_group(2);

    const int32_t iid1 = row_mapping[src1_row].i2;
    const int32_t id   = row_mapping[src1_row].i1;

    const int64_t i11 = id % ne11;
    const int64_t i12 = iid1;

    const float * src1_row_original = (const float *)(src1_original + i11*nb11 + i12*nb12);
    float * src1_row_contiguous = (float *)(src1_contiguous + src1_row*nb11);

#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < ne10;
         i += item_ct1.get_local_range(2)) {
        src1_row_contiguous[i] = src1_row_original[i];
    }
}

__dpct_inline__ static void k_copy_dst_from_contiguous(
    char *__restrict__ dst_original, const char *__restrict__ dst_contiguous,
    const mmid_row_mapping *__restrict__ row_mapping, int64_t ne0, size_t nb1,
    size_t nb2, const sycl::nd_item<3> &item_ct1) {
    int32_t i = item_ct1.get_group(2);

    const int32_t i1 = row_mapping[i].i1;
    const int32_t i2 = row_mapping[i].i2;

    const float * dst_row_contiguous = (const float *)(dst_contiguous + i*nb1);
    float * dst_row_original = (float *)(dst_original + i1*nb1 + i2*nb2);

#pragma unroll
    for (int j = item_ct1.get_local_id(2); j < ne0;
         j += item_ct1.get_local_range(2)) {
        dst_row_original[j] = dst_row_contiguous[j];
    }
}

__dpct_inline__ static void k_zero_dst_rows(
    char *__restrict__ dst_original,
    const mmid_row_mapping *__restrict__ row_mapping, int64_t ne0, size_t nb1,
    size_t nb2, const sycl::nd_item<3> &item_ct1) {
    int32_t i = item_ct1.get_group(2);

    const int32_t i1 = row_mapping[i].i1;
    const int32_t i2 = row_mapping[i].i2;

    float * dst_row_original = (float *)(dst_original + i1*nb1 + i2*nb2);

    for (int j = item_ct1.get_local_id(2); j < ne0;
         j += item_ct1.get_local_range(2)) {
        dst_row_original[j] = 0.0f;
    }
}

static int ggml_sycl_mmid_mmvq_max_tokens(const ggml_tensor * src0, const ggml_tensor * ids) {
    static const int env_override = ggml_sycl_get_env("GGML_SYCL_MMID_MMVQ_MAX_TOKENS", 0);
    if (env_override > 0) {
        return env_override;
    }
    const ggml_type type = src0->type;
    // NVFP4 and BF16 have Xe2 ESIMD load_2d grouped GEMM that overtakes flat-route GEMV
    // around 6 tokens; quantized MoE types benefit from flat-route + fused GLU through 8 tokens.
    if (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_BF16) {
        return 4;
    }
    // Fine-grained Q8_0 MoE (>= 128 experts, <= 8 active per token, e.g. Qwen4 256x8) stays
    // sparse (< 1.5 tokens/active expert) through T = 24, where fused ESIMD GLU + fused wsum
    // avoid grouped-GEMM zero-padding, device sorting, and packed_b gather overhead.
    if ((type == GGML_TYPE_Q8_0 || type == GGML_TYPE_MXFP4) &&
        src0->ne[2] >= 128 && ids != nullptr && ids->ne[0] <= 12) {
        return 24;
    }
    return 8;
}

// layout checks for the fused MMVQ path; the type check is ggml_sycl_mul_mat_vec_q_id_supports_type
static bool ggml_sycl_mul_mat_id_mmvq_eligible(
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst) {
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];

    if (ne12 < 1 || ne12 > ggml_sycl_mmid_mmvq_max_tokens(src0, ids)) return false;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (ne10 != src0->ne[0] || ne10 % QK8_1 != 0) return false;
    // experts may be strided (nb[2] > ne[1]*nb[1]); the kernels need packed rows within an expert
    if (src0->nb[0] != ggml_type_size(src0->type) || src0->nb[1] != ggml_row_size(src0->type, src0->ne[0])) return false;
    if (!ggml_is_contiguous(src1)) return false;

    const int64_t n_ids_per_group = ids->ne[0];
    if (ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) != 0) return false;
    if (ids->ne[1] != ne12) return false;
    if (ne11 != 1 && ne11 != n_ids_per_group) return false;

    return true;
}

// returns true when ggml_sycl_mul_mat_id takes the fused MMVQ path
static bool ggml_sycl_mul_mat_id_bf16_mv_ok(const ggml_tensor * src0) {
    return src0->type == GGML_TYPE_BF16 && ggml_is_contiguous(src0) &&
           ((uintptr_t) src0->data % 8) == 0 && (src0->nb[2] % 8) == 0;
}

static bool ggml_sycl_mul_mat_id_should_use_mmvq(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    if (!ggml_sycl_mul_mat_id_mmvq_eligible(src0, dst->src[1], dst->src[2], dst)) {
        return false;
    }
    if (ggml_sycl_mul_mat_id_bf16_mv_ok(src0)) {
        return true;
    }
    const bool reordered = src0->extra && ((const ggml_tensor_extra_gpu *) src0->extra)->optimized_feature.reorder;
    return reordered ? ggml_sycl_mul_mat_vec_q_id_reorder_supports_type(src0->type) :
                       ggml_sycl_mul_mat_vec_q_id_supports_type(src0->type);
}

static ggml_sycl_scale_args ggml_sycl_make_mul_mat_id_scale_args(const ggml_tensor * dst) {
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    if (scale == nullptr) {
        return {};
    }
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    const int64_t ne0                = dst->ne[0];
    const int64_t n_expert           = dst->src[0]->ne[2];
    const bool    per_channel_expert = scale->ne[0] == ne0 && scale->ne[1] == n_expert;
    const bool    per_expert         = ggml_nelements(scale) == n_expert || per_channel_expert;
    const size_t  ch_str             = per_channel_expert ? scale->nb[0] : (!per_expert && scale->ne[0] == ne0 ? scale->nb[0] : 0);
    const size_t  exp_str            = per_expert ? (per_channel_expert ? scale->nb[1] : scale->nb[0]) : 0;
    return { (const char *) scale->data, ch_str, exp_str };
}

// Fused MoE decode / speculative verify (ne12 <= MMVQ_MAX_BATCH_SIZE) fast path. Returns false to fall back to
// the device-scheduled grouped GEMM (when eligible) or the per-expert loop below.
static bool ggml_sycl_mul_mat_id_mmvq_fused(
    ggml_backend_sycl_context & ctx, const ggml_tensor * src0,
    const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    ggml_sycl_scale_args scale)
{
    if (!ggml_sycl_mul_mat_id_should_use_mmvq(dst)) return false;

    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int     n_tokens = (int) src1->ne[2];
    const int     n_experts_used = (int) ids->ne[0];
    const int     nrows = (int) src0->ne[1];

    if (src0->type == GGML_TYPE_BF16) {
        const size_t src1_row_stride = (ne11 == 1) ? 0 : src1->nb[1];
        ggml_sycl_mul_mat_vec_bf16_id(
            src0->data, (const float *) src1->data, (const int32_t *) ids->data,
            (float *) dst->data, (int) ne10, nrows, n_experts_used, n_tokens,
            src0->nb[2], ids->nb[1], dst->nb[1], dst->nb[2],
            src1_row_stride, src1->nb[2], ctx.stream(), scale);
        return true;
    }

    const queue_ptr stream           = ctx.stream();
    const int       src1_padded_cols = GGML_PAD((int) ne10, MATRIX_ROW_PADDING);

    // Lazily reorder supported expert weights into a per-expert SoA layout, then run the reorder
    // GEMV. Placed after the bail checks so a non-dispatchable op does not pay the reorder cost.
    opt_for_reorder_id(&ctx, src0);
    const ggml_tensor_extra_gpu * src0_extra =
        static_cast<const ggml_tensor_extra_gpu *>(src0->extra);
    const bool use_reorder = src0_extra && src0_extra->optimized_feature.reorder;

    static const int moe_esimd = ggml_sycl_get_env("GGML_SYCL_MOE_ESIMD", 1);
    if (moe_esimd && g_ggml_sycl_enable_esimd && use_reorder &&
        (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_MXFP4)) {
        const size_t src1_f32_stride = (ne11 == 1) ? 0 : src1->nb[1];
        const bool ok = (src0->type == GGML_TYPE_Q8_0)
            ? ggml_sycl_dequantize_mul_mat_vec_q8_0_id_reorder_esimd(
                src0->data, (const float *) src1->data, (const int32_t *) ids->data,
                (float *) dst->data, (int) ne10, nrows, n_experts_used, n_tokens,
                src0->nb[2], ids->nb[1], dst->nb[1], dst->nb[2],
                src1_f32_stride, src1->nb[2], stream, scale)
            : ggml_sycl_dequantize_mul_mat_vec_mxfp4_id_reorder_esimd(
                src0->data, (const float *) src1->data, (const int32_t *) ids->data,
                (float *) dst->data, (int) ne10, nrows, n_experts_used, n_tokens,
                src0->nb[2], ids->nb[1], dst->nb[1], dst->nb[2],
                src1_f32_stride, src1->nb[2], stream, scale);
        if (ok) {
            return true;
        }
    }
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    // reads the f32 activation itself, so the q8_1 quantize below is skipped (single-token only, unscaled)
    if (n_tokens == 1 && !scale.data && use_reorder && g_ggml_sycl_enable_esimd && src0->type == GGML_TYPE_Q3_K &&
        ggml_sycl_mul_mat_vec_q_id_reorder_esimd(src0->type, src0->data, (const float *) src1->data,
            (const int32_t *) ids->data, (float *) dst->data, (int) ne10, nrows, n_experts_used,
            /*expert_weight_stride=*/ src0->nb[2], /*dst_row_stride=*/ dst->nb[1],
            /*src1_row_stride=*/ ne11 == 1 ? 0 : src1->nb[1], stream)) {
        return true;
    }
#endif

    const int64_t total_src1_rows = ne11 * n_tokens;
    ggml_sycl_pool_alloc<char> src1_q8_alloc;
    char * src1_ddq = use_reorder
        ? ggml_sycl_get_or_quantize_q8_1<quantize_and_reorder_q8_1_soa>(
            ctx, (const float *) src1->data, ggml_nbytes(src1), ne10, total_src1_rows,
            src1_padded_cols, src1_q8_alloc, stream, dst)
        : ggml_sycl_get_or_quantize_q8_1<quantize_q8_1>(
            ctx, (const float *) src1->data, ggml_nbytes(src1), ne10, total_src1_rows,
            src1_padded_cols, src1_q8_alloc, stream, dst);

    const size_t bytes_per_qrow    = (size_t) src1_padded_cols * sizeof(block_q8_1) / QK8_1;
    const size_t src1_row_stride   = (ne11 == 1) ? 0 : bytes_per_qrow;
    const size_t src1_token_stride = (size_t) ne11 * bytes_per_qrow;

    if (use_reorder) {
        if (!scale.data && ggml_sycl_mul_mat_vec_q_id_xmx(
                ctx, src0->type, src0->data, src1_ddq, (const int32_t *) ids->data,
                (float *) dst->data, (int) ne10, nrows, (int) src0->ne[2], n_experts_used, n_tokens,
                /*expert_weight_stride=*/ src0->nb[2], ids->nb[1],
                /*dst_row_stride=*/ dst->nb[1], dst->nb[2],
                src1_row_stride, src1_token_stride, (int) bytes_per_qrow, stream)) {
            return true;
        }

        return ggml_sycl_mul_mat_vec_q_id_reorder(
            src0->type, src0->data, src1_ddq, (const int32_t *) ids->data,
            (float *) dst->data, (int) ne10, nrows, n_experts_used, n_tokens,
            /*expert_weight_stride=*/ src0->nb[2], ids->nb[1],
            /*dst_row_stride=*/ dst->nb[1], dst->nb[2],
            src1_row_stride, src1_token_stride, stream, scale);
    }
    return ggml_sycl_mul_mat_vec_q_id(
        src0->type, src0->data, src1_ddq, (const int32_t *) ids->data,
        (float *) dst->data, (int) ne10, nrows, n_experts_used, n_tokens,
        /*expert_weight_stride=*/ src0->nb[2], ids->nb[1],
        /*dst_row_stride=*/ dst->nb[1], dst->nb[2],
        src1_row_stride, src1_token_stride, stream, scale);
}

// counting sort of the routed rows by expert id (row_id_i, as chosen by the router):
// builds a projection of a memory layout where each expert's slice is contiguous
static void mmid_counting_sort_rows(
        const ggml_tensor * ids, const char * ids_host,
        int64_t n_ids, int64_t n_as, int64_t n_routed_rows,
        std::vector<int64_t> & expert_counts,
        std::vector<int64_t> & expert_row_offsets,
        std::vector<mmid_row_mapping> & routed_row_src,
        std::vector<mmid_row_mapping> & skipped_row_dst) {

    // frequencies: how many routed rows each expert "owns"
    expert_counts.assign(n_as, 0);
    for (int64_t iid1 = 0; iid1 < ids->ne[1]; iid1++) {
        for (int64_t id = 0; id < n_ids; id++) {
            const int32_t row_id_i = *(const int32_t *) (ids_host + iid1*ids->nb[1] + id*ids->nb[0]);
            GGML_ASSERT(row_id_i == -1 || (row_id_i >= 0 && row_id_i < n_as));
            if (row_id_i == -1) {
                continue;
            }
            expert_counts[row_id_i]++;
        }
    }

    // where each expert's slice starts (row indices) and the previous ends
    expert_row_offsets.assign(n_as + 1, 0);
    for (int64_t i02 = 0; i02 < n_as; i02++) {
        expert_row_offsets[i02 + 1] = expert_row_offsets[i02] + expert_counts[i02];
    }

    std::vector<int64_t> expert_row_next = expert_row_offsets;
    routed_row_src.resize(n_routed_rows);
    skipped_row_dst.clear();
    for (int64_t iid1 = 0; iid1 < ids->ne[1]; iid1++) {
        for (int64_t id = 0; id < n_ids; id++) {
            const int32_t row_id_i = *(const int32_t *) (ids_host + iid1*ids->nb[1] + id*ids->nb[0]);
            GGML_ASSERT(row_id_i == -1 || (row_id_i >= 0 && row_id_i < n_as));

            // a skipped slot has no expert, its dst row is zeroed instead
            if (row_id_i == -1) {
                skipped_row_dst.push_back({(int32_t) id, (int32_t) iid1});
                continue;
            }

            // find and validate the next free row for a given expert (row_id_i)
            const int64_t routed_row = expert_row_next[row_id_i]++;
            GGML_ASSERT(routed_row >= expert_row_offsets[row_id_i]);
            GGML_ASSERT(routed_row < expert_row_offsets[row_id_i + 1]);
            routed_row_src[routed_row] = {(int32_t) id, (int32_t) iid1};
        }
    }
    routed_row_src.resize(expert_row_offsets[n_as]);
}

// true when the device MoE schedule may handle this MUL_MAT_ID: enabled, prefill, and an
// f32/i32 layout it accepts; ggml_sycl_grouped_dequant_gemm_device decides type and width
static bool ggml_sycl_mul_mat_id_device_sched_eligible(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    return (g_ggml_sycl_mmid_sched & GGML_SYCL_MMID_SCHED_DEVICE) && src1->ne[2] != 1 && ggml_is_contiguous(src0) &&
           ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) &&
           src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           src1->nb[1] == sizeof(float)*src1->ne[0] && dst->nb[1] == sizeof(float)*dst->ne[0];
}

static bool ggml_sycl_mul_mat_id(ggml_backend_sycl_context & ctx,
                                 ggml_tensor *dst) try {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/3);
    const ggml_tensor *src0 = dst->src[0];
    const ggml_tensor *src1 = dst->src[1];
    GGML_ASSERT(!ggml_backend_buffer_is_sycl_split(src0->buffer) && "mul_mat_id does not support split buffers");

    const ggml_tensor *ids = dst->src[2];
    GGML_TENSOR_BINARY_OP_LOCALS

    const queue_ptr stream = ctx.stream();

    const int64_t n_as = ne02;
    const int64_t n_ids = ids->ne[0];

    if (ggml_sycl_is_in_tiles(src0)) {
        ggml_sycl_mul_mat_id_tiles(ctx, dst);
        return false;
    }

    const ggml_sycl_scale_args scale = ggml_sycl_make_mul_mat_id_scale_args(dst);

    if (ggml_sycl_mul_mat_id_mmvq_fused(ctx, src0, src1, ids, dst, scale)) {
        return true;
    }
    GGML_ASSERT(!ggml_sycl_mul_mat_id_should_use_mmvq(dst));

    // The per-expert loop below reads the experts in whatever layout they have: reorder MXFP4 here as well, so prompt processing does not depend on a single-token decode having run first.
    if (src0->type == GGML_TYPE_MXFP4) {
        opt_for_reorder_id(&ctx, src0);
    }

    if (ggml_sycl_mul_mat_id_device_sched_eligible(dst)) {
        if (g_ggml_sycl_dynamic_precision != GGML_SYCL_DYNAMIC_PRECISION_F32 &&
            ggml_sycl_xmx_gather_type_enabled(src0->type)) {
            opt_for_reorder_id(&ctx, src0);
        }
        const bool reordered = src0->extra && ((const ggml_tensor_extra_gpu *) src0->extra)->optimized_feature.reorder;
        const ggml_sycl_grouped_gemm_rows src1_rows = { (char *) src1->data, nullptr, ne11, nb11, nb12 };
        const ggml_sycl_grouped_gemm_rows dst_rows = { (char *) dst->data, nullptr, ne1, nb1, nb2 };
        if (ggml_sycl_grouped_dequant_gemm_device(src0->type, reordered, src0->data, nb02, src1_rows,
                ggml_sycl_src1_prec(dst), dst_rows, (const int32_t *) ids->data, ids->nb[1], n_as, n_ids,
                ids->ne[1], ne01, ne10, ctx.pool(), stream, scale)) {
            return true;
        }
    }

    std::vector<char> ids_host(ggml_nbytes(ids));
    const char * ids_dev = (const char *) ids->data;

    SYCL_CHECK(CHECK_TRY_ERROR(
        stream->memcpy(ids_host.data(), ids_dev, ggml_nbytes(ids))));

    // also ensures ctx.mmid_row_mapping_host and ctx.mmid_tile_schedule_host are drained before we
    // refill them: the grouped GEMM enqueues an async copy out of the tile schedule, so removing
    // this wait would let the next node overwrite a buffer the device is still reading
    SYCL_CHECK(CHECK_TRY_ERROR(stream->wait()));

    ggml_tensor src0_row = *src0;
    ggml_tensor src1_row = *src1;
    ggml_tensor dst_row = *dst;

    char *src0_original = (char *)src0->data;
    char *src1_original = (char *)src1->data;
    char *dst_original = (char *)dst->data;

    src0_row.ne[2] = 1;
    src0_row.ne[3] = 1;
    src0_row.nb[3] = nb02;

    src1_row.ne[1] = 1;
    src1_row.ne[2] = 1;
    src1_row.ne[3] = 1;
    src1_row.nb[2] = nb11;
    src1_row.nb[3] = nb11;

    dst_row.ne[1] = 1;
    dst_row.ne[2] = 1;
    dst_row.ne[3] = 1;
    dst_row.nb[2] = nb1;
    dst_row.nb[3] = nb1;
    if (ne12 == 1) {
        for (int64_t iid1 = 0; iid1 < ids->ne[1]; iid1++) {
            for (int64_t id = 0; id < n_ids; id++) {
                const int32_t i02 = *(const int32_t *) (ids_host.data() + iid1*ids->nb[1] + id*ids->nb[0]);
                GGML_ASSERT(i02 == -1 || (i02 >= 0 && i02 < n_as));

                const int64_t i11 = id % ne11;
                const int64_t i12 = iid1;

                const int64_t i1 = id;
                const int64_t i2 = i12;

            if (i02 == -1) { // skipped slot
                SYCL_CHECK(CHECK_TRY_ERROR(
                        stream->memset(dst_original + i1*nb1 + i2*nb2, 0, ne0*sizeof(float))));
                continue;
            }

            src0_row.data = src0_original + i02*nb02;
            src1_row.data = src1_original + i11*nb11 + i12*nb12;
            dst_row.data = dst_original + i1*nb1 + i2*nb2;

            ggml_sycl_mul_mat(ctx, &src0_row, &src1_row, &dst_row);
            }
        }
    } else {
        const int64_t n_routed_rows = ids->ne[1] * n_ids;
        ggml_sycl_pool_alloc<char> src1_contiguous(ctx.pool(), sizeof(float)*n_routed_rows*ne10);
        ggml_sycl_pool_alloc<char>  dst_contiguous(ctx.pool(), sizeof(float)*n_routed_rows*ne0);

        src1_row.data = src1_contiguous.get();
        dst_row.data  =  dst_contiguous.get();

        // how many "owned" routed rows to pass to each expert
        std::vector<int64_t> expert_row_counts;
        // where each expert's slice starts and the previous ends (row indices, right-exclusive)
        std::vector<int64_t> expert_row_offsets;
        // the sources (slot/token pairs) of contiguous rows to guide k_copy_src1_to_contiguous
        std::vector<mmid_row_mapping> & routed_row_src = ctx.mmid_row_mapping_host;
        // the slot/token pairs of the skipped slots, whose dst rows are zeroed
        std::vector<mmid_row_mapping> skipped_row_dst;

        mmid_counting_sort_rows(ids, ids_host.data(), n_ids, n_as, n_routed_rows,
                                expert_row_counts, expert_row_offsets, routed_row_src, skipped_row_dst);

        const int64_t n_valid_rows = (int64_t) routed_row_src.size();

        ggml_sycl_pool_alloc<mmid_row_mapping> dev_row_mapping(ctx.pool(), n_routed_rows);
        SYCL_CHECK(CHECK_TRY_ERROR(
                stream->memcpy(dev_row_mapping.get(), routed_row_src.data(), n_valid_rows*sizeof(mmid_row_mapping))));

        const unsigned int max_work_group_size = ggml_sycl_info().max_work_group_sizes[ctx.device];
        assert(max_work_group_size % (WARP_SIZE * WARP_SIZE) == 0);

        if (!skipped_row_dst.empty()) {
            ggml_sycl_pool_alloc<mmid_row_mapping> dev_skipped(ctx.pool(), skipped_row_dst.size());
            SYCL_CHECK(CHECK_TRY_ERROR(
                    stream->memcpy(dev_skipped.get(), skipped_row_dst.data(), skipped_row_dst.size()*sizeof(mmid_row_mapping))));

            sycl::range<3> block_dims(1, 1, std::min((unsigned int)ne0, max_work_group_size));
            sycl::range<3> grid_dims(1, 1, skipped_row_dst.size());
            stream->submit([&](sycl::handler &cgh) {
                mmid_row_mapping *__restrict dev_skipped_get = dev_skipped.get();

                cgh.parallel_for(
                    sycl::nd_range<3>(grid_dims * block_dims, block_dims),
                    [=](sycl::nd_item<3> item_ct1) {
                        k_zero_dst_rows(dst_original, dev_skipped_get, ne0, nb1, nb2, item_ct1);
                    });
            });
            SYCL_CHECK(CHECK_TRY_ERROR(stream->wait()));
        }

        if (n_valid_rows > 0) {
            sycl::range<3> block_dims(1, 1, std::min((unsigned int)ne10, max_work_group_size));
            sycl::range<3> grid_dims(1, 1, n_valid_rows);
            stream->submit([&](sycl::handler &cgh) {
                char *__restrict src1_contiguous_get =
                    src1_contiguous.get();
                mmid_row_mapping *__restrict dev_row_mapping_get =
                    dev_row_mapping.get();

                cgh.parallel_for(
                    sycl::nd_range<3>(grid_dims * block_dims, block_dims),
                    [=](sycl::nd_item<3> item_ct1) {
                        k_copy_src1_to_contiguous(
                            src1_original, src1_contiguous_get,
                            dev_row_mapping_get,
                            ne11, ne10, nb11, nb12,
                            item_ct1);
                    });
            });
        }

        bool grouped = false;
        if (ggml_is_contiguous(src0) && src1->type == GGML_TYPE_F32 &&
            dst->type == GGML_TYPE_F32 && nb11 == sizeof(float)*ne10 && nb1 == sizeof(float)*ne0) {
            // the grouped GEMM reads the reorder (SoA) layout faster, and the first decode step installs it
            // anyway: install it here already, so prefill does not depend on whether a decode ran before
            if (g_ggml_sycl_dynamic_precision != GGML_SYCL_DYNAMIC_PRECISION_F32 &&
                ggml_sycl_xmx_gather_type_enabled(src0->type)) {
                opt_for_reorder_id(&ctx, src0);
            }
            const bool src0_reordered =
                src0->extra && ((const ggml_tensor_extra_gpu *) src0->extra)->optimized_feature.reorder;
            grouped = ggml_sycl_grouped_dequant_gemm(src0->type, src0_reordered, src0_original, nb02,
                                                     (const float *) src1_contiguous.get(), ggml_sycl_src1_prec(dst),
                                                     (float *) dst_contiguous.get(),
                                                     expert_row_offsets.data(), n_as, ne01, ne10, n_routed_rows,
                                                     ctx.mmid_tile_schedule_host, ctx.pool(), stream);
        }

        for (int64_t i02 = 0; i02 < n_as && !grouped; i02++) {
            const int64_t num_src1_rows = expert_row_counts[i02];

            if (num_src1_rows == 0) {
                continue;
            }

            const int64_t expert_row_offset = expert_row_offsets[i02];

            src0_row.data = src0_original + i02*nb02;

            GGML_ASSERT(nb11 == sizeof(float)*ne10);
            GGML_ASSERT(nb1 == sizeof(float)*ne0);
            src1_row.data = src1_contiguous.get() + expert_row_offset*nb11;
            src1_row.ne[1] = num_src1_rows;

            src1_row.nb[1] = nb11;
            src1_row.nb[2] = num_src1_rows*nb11;
            src1_row.nb[3] = num_src1_rows*nb11;

            dst_row.data = dst_contiguous.get() + expert_row_offset*nb1;
            dst_row.ne[1] = num_src1_rows;
            dst_row.nb[1] = nb1;
            dst_row.nb[2] = num_src1_rows*nb1;
            dst_row.nb[3] = num_src1_rows*nb1;

            ggml_sycl_mul_mat(ctx, &src0_row, &src1_row, &dst_row);
        }

        if (n_valid_rows > 0) {
            sycl::range<3> block_dims(1, 1, std::min((unsigned int)ne0, max_work_group_size));
            sycl::range<3> grid_dims(1, 1, n_valid_rows);
            stream->submit([&](sycl::handler &cgh) {
                const char *__restrict dst_contiguous_get =
                    dst_contiguous.get();
                const mmid_row_mapping *__restrict dev_row_mapping_get =
                    dev_row_mapping.get();

                cgh.parallel_for(
                    sycl::nd_range<3>(grid_dims * block_dims, block_dims),
                    [=](sycl::nd_item<3> item_ct1) {
                        k_copy_dst_from_contiguous(dst_original,
                                                   dst_contiguous_get,
                                                   dev_row_mapping_get,
                                                   ne0, nb1, nb2, item_ct1);
                    });
            });
        }
    }
    return false;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_sycl_scale(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_scale(ctx, dst);
}

static void ggml_sycl_pool2d(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_pool2d(ctx, dst);
}

static void ggml_sycl_pool1d(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_pool1d(ctx, dst);
}

static void ggml_sycl_im2col(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    ggml_sycl_op_im2col(ctx, dst);
}

static void ggml_sycl_im2col_3d(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    ggml_sycl_op_im2col_3d(ctx, dst);
}

static void ggml_sycl_col2im_1d(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_col2im_1d(ctx, dst);
}

static void ggml_sycl_conv_3d(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    ggml_sycl_op_conv_3d(ctx, dst);
}

static void ggml_sycl_sum(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    GGML_ASSERT(ggml_is_contiguous(dst->src[0]));
    ggml_sycl_op_sum(ctx, dst);
}

static void ggml_sycl_sum_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    GGML_ASSERT(ggml_is_contiguous(dst->src[0]));
    ggml_sycl_op_sum_rows(ctx, dst);
}

static void ggml_sycl_mean(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    GGML_ASSERT(ggml_is_contiguous(dst->src[0]));
    ggml_sycl_op_mean(ctx, dst);
}

static void ggml_sycl_argsort(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    GGML_ASSERT(ggml_is_contiguous(dst->src[0]));
    ggml_sycl_op_argsort(ctx, dst);
}

static void ggml_sycl_argmax(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    GGML_ASSERT(ggml_is_matrix(dst->src[0]));
    ggml_sycl_op_argmax(ctx, dst);
}


static void ggml_sycl_set_main_device(const int main_device) try {
    if (get_current_device_id() == main_device) {
        return;
    }
    check_allow_gpu_index(main_device);
    SYCL_CHECK(ggml_sycl_set_device(main_device));

    if (g_ggml_sycl_debug) {
        dpct::device_info prop;
        SYCL_CHECK(CHECK_TRY_ERROR(dpct::get_device_info(
            prop, dpct::dev_mgr::instance().get_device(main_device))));
        GGML_LOG_INFO("Using device %d (%s) as main device\n",
                main_device, prop.get_name());
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_sycl_op_mul_mat_scale(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const bool is_id = dst->op == GGML_OP_MUL_MAT_ID;
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    GGML_ASSERT(scale != nullptr && scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(dst));

    float *      dst_d   = (float *) dst->data;
    const char * scale_d = (const char *) scale->data;
    queue_ptr    stream  = ctx.stream();

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];

    // MUL_MAT_ID always checks ids so skipped slots (expert < 0) stay zero even for infinite per-tensor scales;
    // per-expert scales index by expert (scalar [n_expert] or 2D per-channel [n_out, n_expert]).
    const bool per_channel_expert = is_id && scale->ne[0] == ne0 && scale->ne[1] == dst->src[0]->ne[2];
    const bool per_expert = is_id && (ggml_nelements(scale) == dst->src[0]->ne[2] || per_channel_expert);

    constexpr int64_t block_size = 256;
    if (is_id) {
        const ggml_tensor * ids     = dst->src[2];
        const char *        ids_d   = (const char *) ids->data;
        const size_t        ids_nb0 = ids->nb[0];
        const size_t        ids_nb1 = ids->nb[1];
        const size_t        ch_str  = per_channel_expert ? scale->nb[0] : (!per_expert && scale->ne[0] == ne0 ? scale->nb[0] : 0);
        const size_t        exp_str = per_expert ? (per_channel_expert ? scale->nb[1] : scale->nb[0]) : 0;
        const int64_t       total   = ne0 * ne1 * ne2;
        if (total == 0) {
            return;
        }
        const int64_t n_blocks = (total + block_size - 1) / block_size;
        stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_blocks * block_size), sycl::range<1>(block_size)),
            [=](sycl::nd_item<1> item) {
                const int64_t i = (int64_t) item.get_global_id(0);
                if (i >= total) {
                    return;
                }
                const int64_t i0 = i % ne0;
                const int64_t i1 = (i / ne0) % ne1;
                const int64_t i2 = i / (ne0 * ne1);
                const int32_t expert = *(const int32_t *) (ids_d + i1 * ids_nb0 + i2 * ids_nb1);
                if (expert < 0) {
                    return;
                }
                dst_d[i] *= *(const float *) (scale_d + i0 * ch_str + (int64_t) expert * exp_str);
            });
    } else {
        const int64_t sne0 = scale->ne[0], sne1 = scale->ne[1], sne2 = scale->ne[2], sne3 = scale->ne[3];
        const size_t  snb0 = scale->nb[0], snb1 = scale->nb[1], snb2 = scale->nb[2], snb3 = scale->nb[3];
        const int64_t total = ne0 * ne1 * ne2 * ne3;
        if (total == 0) {
            return;
        }
        const int64_t n_blocks = (total + block_size - 1) / block_size;
        stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_blocks * block_size), sycl::range<1>(block_size)),
            [=](sycl::nd_item<1> item) {
                const int64_t i = (int64_t) item.get_global_id(0);
                if (i >= total) {
                    return;
                }
                const int64_t i0 = i % ne0;
                const int64_t i1 = (i / ne0) % ne1;
                const int64_t i2 = (i / (ne0 * ne1)) % ne2;
                const int64_t i3 = i / (ne0 * ne1 * ne2);
                const size_t  si = (i0 % sne0) * snb0 + (i1 % sne1) * snb1 + (i2 % sne2) * snb2 + (i3 % sne3) * snb3;
                dst_d[i] *= *(const float *) (scale_d + si);
            });
    }
}

static bool ggml_sycl_compute_forward(ggml_backend_sycl_context & ctx, struct ggml_tensor * dst) try {
    GGML_SYCL_DEBUG("[SYCL] ggml_sycl_compute_forward: dst=%s, op=%s\n", dst->name, ggml_op_name(dst->op));
    if (!g_sycl_loaded) return false;

    if (dst->src[0] != nullptr && ggml_backend_buffer_is_sycl_split(dst->src[0]->buffer)) {
        ggml_sycl_set_peer_access(dst->src[1]->ne[1], ctx.device);
    }

    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_sycl_argmax(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_sycl_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_sycl_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_3D:
            ggml_sycl_conv_3d(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_sycl_op_conv_transpose_1d(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_sycl_op_conv2d_transpose(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_sycl_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_sycl_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_sycl_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_sycl_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_sycl_op_set(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_sycl_op_set_rows(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_sycl_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_sycl_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_sycl_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_sycl_op_lightning_indexer(ctx, dst);
            break;
        case GGML_OP_TOP_K_MASK:
            ggml_sycl_op_top_k_mask(ctx, dst);
            break;
        case GGML_OP_CUSTOM:
            {
                const char * id = ggml_internal_op_id(dst);
                if (id != nullptr && std::strcmp(id, "ggml_internal_top_k_rows") == 0) {
                    ggml_sycl_op_top_k_rows(ctx, dst);
                } else if (id != nullptr && std::strcmp(id, "ggml_internal_dflash2_conv") == 0) {
                    ggml_sycl_op_dflash2_conv(ctx, dst);
                } else if (id != nullptr && std::strcmp(id, "ggml_internal_dflash2_selector") == 0) {
                    ggml_sycl_op_dflash2_selector(ctx, dst);
                } else {
                    return false;
                }
            }
            break;
        case GGML_OP_DUP:
            ggml_sycl_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
            ggml_sycl_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_sycl_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_sycl_sub(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_sycl_count_equal(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_sycl_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_sycl_mul(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_sycl_log(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_sycl_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_NEG:
                    ggml_sycl_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_sycl_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_sycl_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_sycl_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_sycl_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_sycl_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_sycl_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_sycl_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_sycl_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_sycl_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_sycl_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_sycl_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_sycl_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_sycl_softplus(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_sycl_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_ABS:
                    ggml_sycl_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_sycl_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_sycl_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_sycl_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_sycl_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_sycl_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_sycl_trunc(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_sycl_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_sycl_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_sycl_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_sycl_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_sycl_swiglu_clamp(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_sycl_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_sycl_geglu_quick(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_sycl_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_sycl_group_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_sycl_op_concat(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_sycl_op_pad_reflect_1d(ctx,dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_sycl_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_sycl_pad(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_sycl_leaky_relu(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_sycl_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_sycl_rms_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_sycl_l2_norm(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
            if (dst->src[0]->ne[3] != dst->src[1]->ne[3]) {
                return false;
            }
            /* ggml_sycl_mul_mat_id is dependent on ggml_sycl_mul_mat */
            ggml_sycl_mul_mat(ctx, dst->src[0], dst->src[1], dst);
            if (ggml_get_src_scale(dst, 0) != nullptr) {
                ggml_sycl_op_mul_mat_scale(ctx, dst);
            }
            break;
        case GGML_OP_MUL_MAT_ID:
            if (dst->src[0]->ne[3] != dst->src[1]->ne[3]) {
                return false;
            }
            if (!ggml_sycl_mul_mat_id(ctx, dst) && ggml_get_src_scale(dst, 0) != nullptr) {
                ggml_sycl_op_mul_mat_scale(ctx, dst);
            }
            break;
        case GGML_OP_OUT_PROD:
            ggml_sycl_op_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_sycl_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_sycl_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_sycl_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_sycl_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_sycl_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_sycl_clamp(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_sycl_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_sycl_dup(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            GGML_SYCL_DEBUG("%s: Tensor NO-OP\n", __func__);
            break;
        case GGML_OP_TRI:
            ggml_sycl_op_tri(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_sycl_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_sycl_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_sycl_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_sycl_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_sycl_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_sycl_rope_back(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_sycl_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_sycl_im2col_3d(ctx, dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_sycl_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_sycl_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_sycl_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_sycl_sum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_sycl_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_sycl_mean(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_sycl_argsort(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_sycl_op_top_k(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_sycl_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_sycl_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_sycl_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_sycl_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_sycl_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_sycl_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_sycl_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_sycl_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_sycl_ssm_scan(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_sycl_fill(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_sycl_cumsum(ctx, dst);
            break;
        case GGML_OP_DIAG:
            ggml_sycl_diag(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_sycl_solve_tri(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_sycl_roll(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_sycl_arange(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_sycl_flash_attn_ext(ctx, dst);
            break;
        default:
            return false;
    }

    return true;
} catch (sycl::exception & e) {
    std::cerr << e.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::cerr << "Error OP "<<ggml_op_name(dst->op)<< std::endl;
    std::exit(1);
}

GGML_API void ggml_backend_sycl_get_device_description(int device, char *description,
                                      size_t description_size) try {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_get_device_description\n");
    dpct::device_info prop;
    SYCL_CHECK(CHECK_TRY_ERROR(dpct::get_device_info(
        prop, dpct::dev_mgr::instance().get_device(device))));
    snprintf(description, description_size, "%s", prop.get_name());
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool sycl_get_mem_info(int device, size_t * free, size_t * total) {
    GGML_SYCL_DEBUG("[SYCL] [%s] g_ggml_sycl_get_mem_api=%d\n",
        __func__, g_ggml_sycl_get_mem_api);

    MemoryAPIType mem_api_type = MemoryAPIType::MEMORY_API_TYPE_SYCL;

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
    mem_api_type = get_zes_init_res() == ZE_RESULT_SUCCESS ?
        (MemoryAPIType) g_ggml_sycl_get_mem_api : MemoryAPIType::MEMORY_API_TYPE_SYCL;
#else
    mem_api_type = MemoryAPIType::MEMORY_API_TYPE_SYCL;
#endif
    bool res = get_memory_size(dpct::dev_mgr::instance().get_device(device),
        *free, *total, mem_api_type);
    GGML_SYCL_DEBUG("[SYCL] [%s] total = %zu free = %zu\n", __func__, *total, *free);
    return res;
}

void ggml_backend_sycl_get_device_memory(int device, size_t * free, size_t * total) try {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_get_device_memory\n");
    if (!sycl_get_mem_info(device, free, total)) {
        GGML_ABORT("[%s] failed to get device memory size", __func__);
    }
    ggml_sycl_memtrace_report_device("device memory query", device, *free, *total);
} catch (const sycl::exception & exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_sycl_get_name(ggml_backend_t backend) {

    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *)backend->context;

    return sycl_ctx->name.c_str();
}

static void ggml_backend_sycl_free(ggml_backend_t backend) {
    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *)backend->context;

    delete sycl_ctx;
    delete backend;
}

static void ggml_backend_sycl_set_tensor_async(ggml_backend_t backend,
                                               ggml_tensor *tensor,
                                               const void *data, size_t offset,
                                               size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu\n", size, offset);
    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *)backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_sycl_buffer_type(sycl_ctx->device) && "unsupported buffer type");
    ggml_sycl_set_device(sycl_ctx->device);
    const queue_ptr stream = sycl_ctx->stream(sycl_ctx->device, 0);
    ggml_backend_sycl_buffer_context * buf_ctx = (ggml_backend_sycl_buffer_context *) buf->context;

    auto staged_h2d = [&](char * dev_dst, const char * host_src, size_t nbytes) {
        if (g_ggml_sycl_async_staging && nbytes >= 65536 &&
            buf_ctx != nullptr && buf_ctx->stream == stream &&
            sycl::get_pointer_type(host_src, stream->get_context()) == sycl::usm::alloc::unknown &&
            ggml_sycl_buffer_init_staging(buf_ctx)) {
            size_t rem = nbytes;
            while (rem > 0) {
                const size_t chunk = std::min(rem, buf_ctx->staging_slot_size);
                const int    slot  = buf_ctx->staging.next;
                buf_ctx->staging.next = (buf_ctx->staging.next + 1) % (int) buf_ctx->staging.submitted.size();
                if (buf_ctx->staging.submitted[slot]) {
                    buf_ctx->staging.events[slot].wait_and_throw();
                }
                void * stage = (char *) buf_ctx->staging.data + slot * buf_ctx->staging_slot_size;
                memcpy(stage, host_src, chunk);
                buf_ctx->staging.events[slot]    = stream->memcpy(dev_dst, stage, chunk);
                buf_ctx->staging.submitted[slot] = true;
                host_src += chunk;
                dev_dst  += chunk;
                rem      -= chunk;
            }
            return;
        }
        SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(dev_dst, host_src, nbytes)));
    };

    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(tensor->extra);
    if (g_ggml_sycl_moe_cache_reorder && tensor->view_src == nullptr &&
        extra != nullptr && extra->optimized_feature.reorder &&
        tensor->ne[2] > 1 && strncmp(tensor->name, "moe_cache.", 10) == 0 && size > 0) {
        const size_t expert_bytes = tensor->nb[2];
        const size_t max_chunk_bytes = 16u << 20;
        if (offset % expert_bytes == 0 && size % expert_bytes == 0) {
            const int64_t n_experts = (int64_t) (size / expert_bytes);
            const int64_t chunk_exp = std::max<int64_t>(1, std::min<int64_t>(n_experts, (int64_t) (max_chunk_bytes / expert_bytes)));
            ggml_sycl_pool_alloc<uint8_t> scratch(sycl_ctx->pool(), (size_t) chunk_exp * expert_bytes);
            for (int64_t e0 = 0; e0 < n_experts; e0 += chunk_exp) {
                const int64_t n_ch = std::min(chunk_exp, n_experts - e0);
                const size_t  b_ch = (size_t) n_ch * expert_bytes;
                staged_h2d((char *) scratch.get(), (const char *) data + (size_t) e0 * expert_bytes, b_ch);
                reorder_qw_moe_slice_oop(tensor->type, scratch.get(),
                        (uint8_t *) tensor->data + offset + (size_t) e0 * expert_bytes,
                        expert_bytes, n_ch, stream);
            }
            return;
        }
        // Partial-piece upload (e.g. moe_cache_reader 2 MiB chunks): write raw bytes, then reorder any
        // expert slot whose final byte arrived in (offset, offset + size].
        staged_h2d((char *) tensor->data + offset, (const char *) data, size);
        const size_t s_beg = offset / expert_bytes;
        const size_t s_end = (offset + size) / expert_bytes;
        if (s_end > s_beg) {
            ggml_sycl_pool_alloc<uint8_t> scratch(sycl_ctx->pool(), expert_bytes);
            for (size_t s = s_beg; s < s_end; ++s) {
                uint8_t * slot_ptr = (uint8_t *) tensor->data + s * expert_bytes;
                SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(scratch.get(), slot_ptr, expert_bytes)));
                reorder_qw_moe_slice_oop(tensor->type, scratch.get(), slot_ptr, expert_bytes, 1, stream);
            }
        }
        return;
    }

    staged_h2d((char *) tensor->data + offset, (const char *) data, size);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_backend_sycl_get_tensor_async(ggml_backend_t backend,
                                               const ggml_tensor *tensor,
                                               void *data, size_t offset,
                                               size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu\n", size, offset);
    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *)backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_sycl_buffer_type(sycl_ctx->device) && "unsupported buffer type");
    const queue_ptr stream = sycl_ctx->stream(sycl_ctx->device, 0);
    SYCL_CHECK(CHECK_TRY_ERROR((stream)->memcpy(
        data, (const char *)tensor->data + offset, size)));
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static bool ggml_backend_sycl_cpy_tensor_async(ggml_backend_t backend_src,
                                               ggml_backend_t backend_dst,
                                               const ggml_tensor * src,
                                               ggml_tensor * dst) try {
    if (ggml_backend_is_meta(backend_src)) {
        ggml_backend_t simple_src_backend = nullptr;
        const ggml_tensor * simple_src = ggml_backend_meta_get_mirrored_simple_tensor(
            backend_src, src, backend_dst, &simple_src_backend);
        if (simple_src == nullptr || simple_src_backend == nullptr) {
            return false;
        }
        backend_src = simple_src_backend;
        src         = simple_src;
    }
    if (!ggml_backend_is_sycl(backend_src) || !ggml_backend_is_sycl(backend_dst)) {
        return false;
    }
    ggml_backend_sycl_context * sycl_ctx_src = (ggml_backend_sycl_context *) backend_src->context;
    ggml_backend_sycl_context * sycl_ctx_dst = (ggml_backend_sycl_context *) backend_dst->context;
    const ggml_backend_buffer_t src_buf = src->view_src ? src->view_src->buffer : src->buffer;
    const ggml_backend_buffer_t dst_buf = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (src_buf == nullptr || dst_buf == nullptr) {
        return false;
    }
    const ggml_backend_buffer_type_t src_buft = ggml_backend_sycl_buffer_type(sycl_ctx_src->device);
    const ggml_backend_buffer_type_t dst_buft = ggml_backend_sycl_buffer_type(sycl_ctx_dst->device);
    const bool is_cpy_supported =
        src_buf->buft == src_buft && dst_buf->buft == dst_buft &&
        ggml_is_contiguous(src) && ggml_is_contiguous(dst) &&
        ggml_nbytes(src) == ggml_nbytes(dst);
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": dst", dst).c_str());
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(" src", src).c_str());
    GGML_SYCL_DEBUG(" is_cpy_supported=%d\n", is_cpy_supported);
    if (!is_cpy_supported) {
        return false;
    }
    const queue_ptr stream_src = sycl_ctx_src->stream(sycl_ctx_src->device, 0);
    const queue_ptr stream_dst = sycl_ctx_dst->stream(sycl_ctx_dst->device, 0);
    if (sycl_ctx_src->device == sycl_ctx_dst->device) {
        ggml_sycl_set_device(sycl_ctx_dst->device);
        if (stream_src != stream_dst) {
            SYCL_CHECK(CHECK_TRY_ERROR(stream_src->wait()));
        } else {
            const int rc = ggml_sycl_moe_cache_cpy_reordered(src, dst, stream_dst);
            if (rc == 1) {
                return true;
            }
            if (rc < 0) {
                return false;
            }
        }
        SYCL_CHECK(CHECK_TRY_ERROR(stream_dst->memcpy(
            dst->data, src->data, ggml_nbytes(dst))));
        return true;
    }
#ifndef GGML_SYCL_NO_PEER_COPY
    if (stream_dst->get_context() == stream_src->get_context() &&
        sycl_ctx_src->device >= 0 && sycl_ctx_src->device < GGML_SYCL_MAX_DEVICES &&
        sycl_ctx_dst->device >= 0 && sycl_ctx_dst->device < GGML_SYCL_MAX_DEVICES) {
        static std::atomic<int> p2p_state[GGML_SYCL_MAX_DEVICES][GGML_SYCL_MAX_DEVICES] = {};
        static std::mutex p2p_mutex;
        int state = p2p_state[sycl_ctx_dst->device][sycl_ctx_src->device].load(std::memory_order_acquire);
        if (state == 0) {
            std::lock_guard<std::mutex> lock(p2p_mutex);
            state = p2p_state[sycl_ctx_dst->device][sycl_ctx_src->device].load(std::memory_order_relaxed);
            if (state == 0) {
                try {
                    sycl::device d_dst = stream_dst->get_device();
                    sycl::device d_src = stream_src->get_device();
                    if (d_dst.get_backend() == sycl::backend::ext_oneapi_level_zero &&
                        d_src.get_backend() == sycl::backend::ext_oneapi_level_zero &&
                        d_dst.ext_oneapi_can_access_peer(d_src, sycl::ext::oneapi::peer_access::access_supported)) {
                        d_dst.ext_oneapi_enable_peer_access(d_src);
                        state = 1;
                    } else {
                        state = -1;
                    }
                } catch (const sycl::exception &) {
                    state = -1;
                }
                p2p_state[sycl_ctx_dst->device][sycl_ctx_src->device].store(state, std::memory_order_release);
            }
        }
        if (state == 1) {
            SYCL_CHECK(CHECK_TRY_ERROR(stream_src->wait()));
            SYCL_CHECK(CHECK_TRY_ERROR(stream_dst->wait()));
            SYCL_CHECK(CHECK_TRY_ERROR(stream_dst->memcpy(
                dst->data, src->data, ggml_nbytes(dst)).wait()));
            return true;
        }
    }
#endif
    return false;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_backend_sycl_synchronize(ggml_backend_t backend) try {
    GGML_SYCL_DEBUG("[SYCL] call %s\n", __func__);
    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *)backend->context;
    const queue_ptr stream = sycl_ctx->stream(sycl_ctx->device, 0);
    SYCL_CHECK(CHECK_TRY_ERROR((stream)->wait()));

    GGML_UNUSED(backend);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static bool ggml_sycl_prepare_norm_q8_spec(
        ggml_backend_sycl_context & ctx,
        const ggml_cgraph *         cgraph,
        int                         scan_start,
        const ggml_tensor *         norm_out,
        ggml_sycl_q8_1_emit_spec &  spec) {
    spec = {};
    static const int enable_norm_q8  = ggml_sycl_get_env("GGML_SYCL_NORM_Q8", 1);
    static const int enable_q8_cache = ggml_sycl_get_env("GGML_SYCL_Q8_1_CACHE", 1);
    if (!enable_norm_q8 || !enable_q8_cache || g_ggml_sycl_recording_graph) {
        return false;
    }
    if (norm_out == nullptr || norm_out->type != GGML_TYPE_F32 || !ggml_is_contiguous(norm_out) ||
        ((uintptr_t) norm_out->data % 16) != 0) {
        return false;
    }
    const int64_t ne10   = norm_out->ne[0];
    const int64_t nrows1 = ggml_nrows(norm_out);
    if (ne10 < 64 || (ne10 % 64) != 0 || (ne10 / 4) % WARP_SIZE != 0 || nrows1 < 1) {
        return false;
    }
    if (nrows1 > std::max<int64_t>(g_ggml_sycl_xmx_max_cols, MMVQ_MAX_BATCH_SIZE)) {
        return false;
    }

    const int scan_end = std::min(cgraph->n_nodes, scan_start + 32);
    int want_slot = -1;
    for (int k = scan_start; k < scan_end; ++k) {
        const ggml_tensor * cn = cgraph->nodes[k];
        if (cn->op != GGML_OP_MUL_MAT && cn->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        const ggml_tensor * s0 = cn->src[0];
        const ggml_tensor * s1 = cn->src[1];
        if (!ggml_is_quantized(s0->type) || s1 == nullptr || s1->type != GGML_TYPE_F32) {
            continue;
        }
        if (s1->data != norm_out->data || s1->ne[0] != ne10 || ggml_nrows(s1) != nrows1 || !ggml_is_contiguous(s1)) {
            continue;
        }
        if (ggml_backend_buffer_is_sycl_split(s0->buffer)) {
            continue;
        }
        const auto * ex = static_cast<const ggml_tensor_extra_gpu *>(s0->extra);
        const bool is_reordered = (ex != nullptr && ex->optimized_feature.reorder);
        if (cn->op == GGML_OP_MUL_MAT) {
            if (!can_use_mul_mat_vec_q(ctx.device, s0, s1, const_cast<ggml_tensor *>(cn)) &&
                !(ggml_sycl_xmx_enabled(ctx.device) && ggml_sycl_xmx_supports_type(s0->type) &&
                  ggml_sycl_supports_reorder_mmvq(s0->type) && nrows1 <= g_ggml_sycl_xmx_max_cols &&
                  s0->ne[0] >= 4 * QK_K && (s0->ne[0] % QK_K) == 0)) {
                continue;
            }
            want_slot = (is_reordered || (ctx.opt_feature.reorder && ggml_sycl_supports_reorder_mmvq(s0->type))) ? 1 : 0;
            break;
        } else {
            // MUL_MAT_ID MMVQ/XMX
            if (!ggml_sycl_mul_mat_id_should_use_mmvq(cn)) {
                continue;
            }
            want_slot = is_reordered ? 1 : 0;
            break;
        }
    }
    if (want_slot < 0) {
        return false;
    }
    const int64_t kx_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    if (want_slot == 0 && kx_padded != ne10) {
        return false;
    }
    const size_t q8_bytes = (size_t) nrows1 * (size_t) kx_padded * sizeof(block_q8_1) / QK8_1;
    if (q8_bytes == 0 || q8_bytes > (16ULL * 1024ULL * 1024ULL)) {
        return false;
    }
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    void * buf = ctx.q8_1_cache.slots[want_slot].ensure_buf(q8_bytes, ctx.stream());
    if (buf == nullptr) {
        return false;
    }
    spec.buf       = buf;
    spec.slot_idx  = want_slot;
    spec.kx        = ne10;
    spec.kx_padded = kx_padded;
    spec.nrows     = nrows1;
    return true;
}

static void ggml_sycl_commit_norm_q8_spec(
        ggml_backend_sycl_context &      ctx,
        const ggml_tensor *              norm_out,
        const ggml_sycl_q8_1_emit_spec & spec) {
    auto & slot = ctx.q8_1_cache.slots[spec.slot_idx];
    slot.src1_ptr        = norm_out->data;
    slot.src1_bytes      = ggml_nbytes(norm_out);
    slot.ne10            = spec.kx;
    slot.nrows1          = spec.nrows;
    slot.padded_col_size = spec.kx_padded;
    slot.valid           = true;
    ctx.q8_1_cache.slots[1 - spec.slot_idx].invalidate_if_overlaps(norm_out->data, ggml_nbytes(norm_out));
}

static bool ggml_sycl_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
// returns the number of following nodes to skip (0 = no fusion)
// ported from ggml_cuda_try_gdn_cache_fusion - pure graph inspection, backend-agnostic
static int ggml_sycl_try_gdn_cache_fusion(const ggml_cgraph * cgraph, int node_idx,
                                          ggml_sycl_gated_delta_net_fused_cache & fused_state_cpy) {
    if (!g_ggml_sycl_enable_fusion) {
        return 0;
    }

    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output, and the cpy
    // found below is taken to be its only reader, as it is in every graph that builds this op
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_q     = gdn->src[0];
    const ggml_tensor * src_k     = gdn->src[1];
    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_k       = src_k->ne[0];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_out     = src_q->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_k * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_out, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_out * n_seqs);

    // the cpy must be the first node the compute loop below runs, so nothing can read the cache first.
    // skip exactly what that loop skips: views, no-ops, and nodes the graph does not compute.
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_sycl_is_view_or_noop(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view, with the per-seq stride D that the kernel assumes.
    // ggml_cpy pins src to the same element count, so src needs no shape check of its own.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) ||
        dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    // replay: the kernel reads the pending inputs (src[6..8]) while it writes the cache, so they must not share memory
    const auto overlaps = [](const ggml_tensor * x, const ggml_tensor * y) {
        const char * x0 = (const char *) x->data;
        const char * y0 = (const char *) y->data;
        return x0 < y0 + ggml_nbytes(y) && y0 < x0 + ggml_nbytes(x);
    };
    for (int s = 6; s <= 8; ++s) {
        if (gdn->src[s] != nullptr && overlaps(gdn->src[s], dst)) {
            return 0;
        }
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;

    // replay (not KDA): the next 4 real nodes may store the k, v, g, beta inputs into the pending rows
    if (gdn->src[6] != nullptr && gdn->src[3]->ne[0] == 1) {
        float * in_dst[4];
        int64_t in_nb2[4];
        int64_t in_nb3[4];
        int     skip_in = skip;
        int     n_in    = 0;
        for (int j = node_idx + skip + 1; n_in < 4 && j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_sycl_is_view_or_noop(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                continue;
            }
            const ggml_tensor * in = gdn->src[1 + n_in];
            const ggml_tensor * s0 = n->src[0];
            const ggml_tensor * d  = n->src[1];
            // the cpy reads the whole input, directly or through a view of the same data
            const bool whole_in = s0 == in || (s0 != nullptr && s0->data == in->data && ggml_are_same_shape(s0, in) &&
                                               ggml_are_same_stride(s0, in));
            if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || !whole_in ||
                d->type != GGML_TYPE_F32 || d->data == nullptr || !ggml_are_same_shape(d, in) ||
                d->nb[0] != sizeof(float) || d->nb[1] != d->ne[0]*sizeof(float) ||
                d->nb[2] != d->ne[0]*d->ne[1]*sizeof(float) ||
                overlaps(d, gdn->src[6]) || overlaps(d, gdn->src[7]) || overlaps(d, gdn->src[8])) {
                break;
            }
            in_dst[n_in] = (float *) d->data;
            in_nb2[n_in] = d->nb[2] / sizeof(float);
            in_nb3[n_in] = d->nb[3] / sizeof(float);
            skip_in      = j - node_idx;
            ++n_in;
        }
        if (n_in == 4) {
            for (int c = 0; c < 4; ++c) {
                fused_state_cpy.in_dst[c] = in_dst[c];
                fused_state_cpy.in_nb2[c] = in_nb2[c];
                fused_state_cpy.in_nb3[c] = in_nb3[c];
            }
            skip = skip_in;
        }
    }

    return skip;
}

static bool ggml_sycl_get_pure_scale(const ggml_tensor * t, float & scale_out) {
    if (t->op != GGML_OP_SCALE || t->type != GGML_TYPE_F32 || t->src[0]->type != GGML_TYPE_F32) {
        return false;
    }
    float s, b;
    memcpy(&s, (const float *) t->op_params + 0, sizeof(float));
    memcpy(&b, (const float *) t->op_params + 1, sizeof(float));
    if (b != 0.0f) {
        return false;
    }
    scale_out = s;
    return true;
}

// Match {UNARY(tanh|sigmoid|silu), MUL, ADD|SUB} for contiguous same-shape F32 tensors.
static bool ggml_sycl_try_fuse_unary_mul_bin(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (!g_ggml_sycl_enable_fusion || i + 2 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * u   = cgraph->nodes[i + 0];
    const ggml_tensor * m   = cgraph->nodes[i + 1];
    ggml_tensor *       bin = cgraph->nodes[i + 2];
    if (u->op != GGML_OP_UNARY || m->op != GGML_OP_MUL ||
        (bin->op != GGML_OP_ADD && bin->op != GGML_OP_SUB)) {
        return false;
    }
    const ggml_unary_op uop = ggml_get_unary_op(u);
    if (uop != GGML_UNARY_OP_TANH && uop != GGML_UNARY_OP_SIGMOID && uop != GGML_UNARY_OP_SILU) {
        return false;
    }
    if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL, bin->op }, { i + 2 })) {
        return false;
    }
    const ggml_tensor * sc = (m->src[0] == u) ? m->src[1] : ((m->src[1] == u) ? m->src[0] : nullptr);
    if (sc == nullptr) {
        return false;
    }
    int sub_mode = 0;
    const ggml_tensor * acc = nullptr;
    if (bin->op == GGML_OP_ADD) {
        acc = (bin->src[0] == m) ? bin->src[1] : ((bin->src[1] == m) ? bin->src[0] : nullptr);
        sub_mode = 0;
    } else {
        if (bin->src[1] == m) {
            acc = bin->src[0];
            sub_mode = 1; // acc - op(x)*sc
        } else if (bin->src[0] == m) {
            acc = bin->src[1];
            sub_mode = 2; // op(x)*sc - acc
        }
    }
    const ggml_tensor * x = u->src[0];
    if (!acc || !x || x->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 ||
        acc->type != GGML_TYPE_F32 || bin->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(sc) || !ggml_is_contiguous(acc) || !ggml_is_contiguous(bin) ||
        !ggml_are_same_shape(x, bin) || !ggml_are_same_shape(sc, bin) || !ggml_are_same_shape(acc, bin)) {
        return false;
    }
    const size_t nbytes = ggml_nbytes(bin);
    if ((bin->data != x->data   && ggml_sycl_ranges_overlap(bin->data, nbytes, x->data,   ggml_nbytes(x))) ||
        (bin->data != sc->data  && ggml_sycl_ranges_overlap(bin->data, nbytes, sc->data,  ggml_nbytes(sc))) ||
        (bin->data != acc->data && ggml_sycl_ranges_overlap(bin->data, nbytes, acc->data, ggml_nbytes(acc)))) {
        return false;
    }
    ggml_sycl_op_unary_mul_bin_fused(ctx, uop, sub_mode, x, sc, acc, bin);
    return true;
}

struct ggml_sycl_moe_weighted_sum_match {
    const ggml_tensor * experts = nullptr;
    const ggml_tensor * weights = nullptr;
    ggml_tensor *       dst     = nullptr;
    int                 skip    = 0;
};

// Match MoE weighted expert reduction: {MUL(experts, weights), VIEW x K, ADD x (K-1)}
static bool ggml_sycl_match_moe_weighted_sum(const ggml_cgraph * cgraph, int i, ggml_sycl_moe_weighted_sum_match & m) {
    m = {};
    if (!g_ggml_sycl_enable_fusion) {
        return false;
    }
    const ggml_tensor * mul_n = cgraph->nodes[i];
    if (mul_n->op != GGML_OP_MUL || mul_n->type != GGML_TYPE_F32 || (mul_n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const ggml_tensor * s0 = mul_n->src[0];
    const ggml_tensor * s1 = mul_n->src[1];
    if (!s0 || !s1 || s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * experts = nullptr;
    const ggml_tensor * weights = nullptr;
    if (s0->ne[0] > 1 && s1->ne[0] == 1) {
        experts = s0;
        weights = s1;
    } else if (s1->ne[0] > 1 && s0->ne[0] == 1) {
        experts = s1;
        weights = s0;
    } else {
        return false;
    }
    const int64_t n_embd   = experts->ne[0];
    const int64_t n_exp    = experts->ne[1];
    const int64_t n_tokens = experts->ne[2];
    if (n_exp < 2 || n_exp > 16 || experts->ne[3] != 1 || n_tokens < 1 ||
        weights->ne[1] != n_exp || (weights->ne[2] != n_tokens && weights->ne[2] != 1) || weights->ne[3] != 1 ||
        experts->nb[0] != sizeof(float) || experts->nb[1] % sizeof(float) != 0 || experts->nb[2] % sizeof(float) != 0 ||
        weights->nb[1] % sizeof(float) != 0 || weights->nb[2] % sizeof(float) != 0 ||
        mul_n->ne[0] != n_embd || mul_n->ne[1] != n_exp || mul_n->ne[2] != n_tokens || mul_n->ne[3] != 1) {
        return false;
    }
    const int K = (int) n_exp;
    if (i + 2 * K - 1 >= cgraph->n_nodes) {
        return false;
    }
    if (ggml_node_get_use_count(cgraph, i) != K) {
        return false;
    }
    // Accept both views-first (single-GPU) and interleaved VIEW/ADD DFS order (TP=2 ggml-meta split graphs).
    const ggml_tensor * views[16] = {};
    int                 n_views   = 0;
    int                 n_adds    = 0;
    const ggml_tensor * acc       = nullptr;
    ggml_tensor *       dst       = nullptr;
    for (int off = 1; off <= 2 * K - 1; ++off) {
        ggml_tensor * cand = cgraph->nodes[i + off];
        if (cand->op == GGML_OP_VIEW) {
            if (n_views >= K || cand->view_src != mul_n || (cand->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                cand->ne[0] != n_embd || cand->ne[1] != n_tokens || cand->ne[2] != 1 || cand->ne[3] != 1 ||
                cand->nb[0] != sizeof(float) || cand->nb[1] != mul_n->nb[2] ||
                cand->view_offs != (size_t) n_views * mul_n->nb[1] ||
                ggml_node_get_use_count(cgraph, i + off) != 1) {
                return false;
            }
            views[n_views++] = cand;
            continue;
        }
        if (cand->op != GGML_OP_ADD || cand->type != GGML_TYPE_F32 ||
            n_views < 2 || n_adds + 1 >= n_views ||
            cand->ne[0] != n_embd || cand->ne[1] != n_tokens || cand->ne[2] != 1 || cand->ne[3] != 1 ||
            cand->nb[0] != sizeof(float) || cand->nb[1] % sizeof(float) != 0) {
            return false;
        }
        const ggml_tensor * lhs = (n_adds == 0) ? views[0] : acc;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (!((cand->src[0] == lhs && cand->src[1] == rhs) || (cand->src[0] == rhs && cand->src[1] == lhs))) {
            return false;
        }
        if (n_adds < K - 2) {
            if ((cand->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, i + off) != 1) {
                return false;
            }
        }
        acc = cand;
        dst = cand;
        n_adds++;
    }
    if (n_views != K || n_adds != K - 1) {
        return false;
    }
    if (!dst) {
        return false;
    }
    m.experts = experts;
    m.weights = weights;
    m.dst     = dst;
    m.skip    = 2 * K - 1;
    return true;
}

static int ggml_sycl_try_fuse_moe_weighted_sum(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_sycl_moe_weighted_sum_match m;
    if (!ggml_sycl_match_moe_weighted_sum(cgraph, i, m)) {
        return 0;
    }
    if (ggml_sycl_ranges_overlap(m.dst->data, ggml_nbytes(m.dst), m.experts->data, ggml_nbytes(m.experts)) ||
        ggml_sycl_ranges_overlap(m.dst->data, ggml_nbytes(m.dst), m.weights->data, ggml_nbytes(m.weights))) {
        return 0;
    }
    ggml_sycl_op_moe_weighted_sum_fused(ctx, m.experts, m.weights, m.dst);
    return m.skip;
}

static int ggml_sycl_try_fuse_situ(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (!g_ggml_sycl_enable_fusion || i + 8 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * s0  = cgraph->nodes[i + 0];
    const ggml_tensor * t0  = cgraph->nodes[i + 1];
    const ggml_tensor * s1  = cgraph->nodes[i + 2];
    const ggml_tensor * sig = cgraph->nodes[i + 3];
    const ggml_tensor * m0  = cgraph->nodes[i + 4];
    float k0 = 0.0f, k1 = 0.0f;
    if (!ggml_sycl_get_pure_scale(s0, k0) ||
        t0->op != GGML_OP_UNARY || ggml_get_unary_op(t0) != GGML_UNARY_OP_TANH || t0->src[0] != s0 ||
        !ggml_sycl_get_pure_scale(s1, k1) || s1->src[0] != t0 ||
        sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[0] != s0->src[0] ||
        m0->op != GGML_OP_MUL ||
        !((m0->src[0] == s1 && m0->src[1] == sig) || (m0->src[0] == sig && m0->src[1] == s1))) {
        return 0;
    }

    const bool has_view = (i + 9 < cgraph->n_nodes && cgraph->nodes[i + 5]->op == GGML_OP_VIEW);
    const int  off      = has_view ? 1 : 0;
    const ggml_tensor * s2  = cgraph->nodes[i + 5 + off];
    const ggml_tensor * t1  = cgraph->nodes[i + 6 + off];
    const ggml_tensor * s3  = cgraph->nodes[i + 7 + off];
    ggml_tensor *       out = cgraph->nodes[i + 8 + off];
    float k2 = 0.0f, k3 = 0.0f;
    if (!ggml_sycl_get_pure_scale(s2, k2) ||
        (has_view && s2->src[0] != cgraph->nodes[i + 5]) ||
        t1->op != GGML_OP_UNARY || ggml_get_unary_op(t1) != GGML_UNARY_OP_TANH || t1->src[0] != s2 ||
        !ggml_sycl_get_pure_scale(s3, k3) || s3->src[0] != t1 ||
        out->op != GGML_OP_MUL || out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out) ||
        !((out->src[0] == m0 && out->src[1] == s3) || (out->src[0] == s3 && out->src[1] == m0))) {
        return 0;
    }

    const ggml_tensor * g = s0->src[0];
    const ggml_tensor * u = s2->src[0];
    if (g->type != GGML_TYPE_F32 || u->type != GGML_TYPE_F32 ||
        g->nb[0] != sizeof(float) || u->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(g, out) || !ggml_are_same_shape(u, out)) {
        return 0;
    }

    bool ok = false;
    if (has_view) {
        ok = ggml_can_fuse_subgraph(
            cgraph, i,
            { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL,
              GGML_OP_VIEW, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL },
            { i + 5, i + 9 });
    } else {
        ok = ggml_can_fuse_subgraph(
            cgraph, i,
            { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL,
              GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL },
            { i + 8 });
    }
    if (!ok) {
        return 0;
    }

    ggml_sycl_op_situ_fused(ctx, g, u, out, k0, k1, k2, k3);
    return 8 + off;
}

static bool ggml_sycl_should_fuse_rope_set_rows(const ggml_tensor * rope, const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {
    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    if (rope->src[0]->ne[3] != 1 || set_rows->ne[3] != 1) {
        return false;
    }
    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16) {
        return false;
    }
    if (rope->src[0]->type != GGML_TYPE_F32 && !(rope->src[0]->type == GGML_TYPE_F16 && set_rows->type == GGML_TYPE_F16)) {
        return false;
    }
    if (set_rows->src[1]->type != GGML_TYPE_I64 || set_rows->src[0] != view || view->view_src != rope) {
        return false;
    }
    if (!ggml_is_contiguous(view) || view->view_offs != 0 || view->ne[0] != rope->ne[0] * rope->ne[1] ||
        view->ne[1] != rope->ne[2] || view->ne[2] != 1 || view->ne[3] != 1 ||
        rope->nb[1] != ggml_row_size(rope->type, rope->ne[0])) {
        return false;
    }
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }
    const void * dst_p = set_rows->data;
    const size_t dst_b = ggml_nbytes(set_rows);
    if (ggml_sycl_ranges_overlap(dst_p, dst_b, rope->src[0]->data, ggml_nbytes(rope->src[0])) ||
        ggml_sycl_ranges_overlap(dst_p, dst_b, rope->src[1]->data, ggml_nbytes(rope->src[1])) ||
        ggml_sycl_ranges_overlap(dst_p, dst_b, set_rows->src[1]->data, ggml_nbytes(set_rows->src[1])) ||
        (rope->src[2] && ggml_sycl_ranges_overlap(dst_p, dst_b, rope->src[2]->data, ggml_nbytes(rope->src[2])))) {
        return false;
    }
    return true;
}

static bool ggml_sycl_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm, const ggml_tensor * mul,
                                                    const ggml_tensor * rope, const ggml_tensor * set_rows) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }
    const ggml_tensor * x = rms_norm->src[0];
    if (x->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }
    if (rope->src[0] != mul || (mul->src[0] != rms_norm && mul->src[1] != rms_norm)) {
        return false;
    }
    // the fused kernel does not write rms_norm or mul, so they cannot be the weight or freq factors
    if (mul->src[0] == mul->src[1]) {
        return false;
    }
    for (int k = 1; k < GGML_MAX_SRC; ++k) {
        if (rope->src[k] == rms_norm || rope->src[k] == mul) {
            return false;
        }
    }
    const ggml_tensor * mul_w = (mul->src[0] == rms_norm) ? mul->src[1] : mul->src[0];
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }
    if (!ggml_are_same_shape(rms_norm, mul) || !ggml_are_same_shape(mul, rope)) {
        return false;
    }
    if (!ggml_is_contiguous_rows(x) || !ggml_is_contiguous_rows(mul_w) || !ggml_is_contiguous_rows(rope)) {
        return false;
    }
    const int mode   = ((const int32_t *) rope->op_params)[2];
    const int n_dims = ((const int32_t *) rope->op_params)[1];
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }
    if (n_offs != 0 || n_dims % 2 != 0 || x->ne[0] % 2 != 0) {
        return false;
    }
    if (mode & GGML_ROPE_TYPE_MROPE) {
        int sections[4];
        memcpy(sections, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
        const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) || sect_dims <= 0) {
            return false;
        }
    }
    const ggml_tensor * out   = set_rows ? set_rows : rope;
    const void *        dst_p = out->data;
    const size_t        dst_b = ggml_nbytes(out);
    if (ggml_sycl_ranges_overlap(dst_p, dst_b, mul_w->data, ggml_nbytes(mul_w)) ||
        ggml_sycl_ranges_overlap(dst_p, dst_b, rope->src[1]->data, ggml_nbytes(rope->src[1])) ||
        (rope->src[2] && ggml_sycl_ranges_overlap(dst_p, dst_b, rope->src[2]->data, ggml_nbytes(rope->src[2])))) {
        return false;
    }
    if (set_rows != nullptr) {
        if (ggml_sycl_ranges_overlap(dst_p, dst_b, x->data, ggml_nbytes(x)) ||
            ggml_sycl_ranges_overlap(dst_p, dst_b, set_rows->src[1]->data, ggml_nbytes(set_rows->src[1]))) {
            return false;
        }
    } else if (ggml_sycl_ranges_overlap(dst_p, dst_b, x->data, ggml_nbytes(x))) {
        if (dst_p != x->data || x->nb[1] != rope->nb[1] || x->nb[2] != rope->nb[2] || x->nb[3] != rope->nb[3]) {
            return false;
        }
    }
    return true;
}

// Helper: advance to the next non-empty compute node in cgraph, returning -1 if none.
static int ggml_sycl_next_compute_node(const ggml_cgraph * cgraph, int start) {
    for (int j = start; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if ((t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_op_is_empty(t->op)) {
            continue;
        }
        return j;
    }
    return -1;
}

// Fuse Q_norm(+RoPE) + [SET_ROWS(V)] + K_norm(+RoPE)+SET_ROWS(K) [+ SET_ROWS(V)] into ONE single SYCL launch.
// Covers both RoPE (SWA / DFlash2 / Qwen4) and NoPE (Global layers), for F16 / F32 / Q8_0 KV caches.
static int ggml_sycl_try_fuse_qkv_prep(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const int fuse_qkv = ggml_sycl_get_env("GGML_SYCL_FUSE_QKV_PREP", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_qkv) {
        return 0;
    }
    const int idx_q_rms = i;
    ggml_tensor * q_rms = cgraph->nodes[idx_q_rms];
    if (q_rms->op != GGML_OP_RMS_NORM || q_rms->type != GGML_TYPE_F32 ||
        (q_rms->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, idx_q_rms) != 1) {
        return 0;
    }
    const int idx_q_mul = ggml_sycl_next_compute_node(cgraph, idx_q_rms + 1);
    if (idx_q_mul < 0) return 0;
    ggml_tensor * q_mul = cgraph->nodes[idx_q_mul];
    if (q_mul->op != GGML_OP_MUL || q_mul->type != GGML_TYPE_F32 ||
        (q_mul->src[0] != q_rms && q_mul->src[1] != q_rms)) {
        return 0;
    }

    int idx_q_rope = -1;
    ggml_tensor * q_rope = nullptr;
    ggml_tensor * q_out  = q_mul;
    int cur_next = ggml_sycl_next_compute_node(cgraph, idx_q_mul + 1);
    if (cur_next < 0) return 0;
    if (cgraph->nodes[cur_next]->op == GGML_OP_ROPE && cgraph->nodes[cur_next]->src[0] == q_mul) {
        if ((q_mul->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, idx_q_mul) != 1) {
            return 0;
        }
        idx_q_rope = cur_next;
        q_rope = cgraph->nodes[idx_q_rope];
        q_out  = q_rope;
        cur_next = ggml_sycl_next_compute_node(cgraph, idx_q_rope + 1);
        if (cur_next < 0) return 0;
    }
    const bool has_rope = (q_rope != nullptr);

    // Optional V_set between Q and K (standard build_attn order: Q -> SET_ROWS(V) -> K -> SET_ROWS(K))
    int idx_v_mid = -1;
    ggml_tensor * v_set_mid = nullptr;
    if (cgraph->nodes[cur_next]->op == GGML_OP_SET_ROWS) {
        idx_v_mid = cur_next;
        v_set_mid = cgraph->nodes[idx_v_mid];
        cur_next = ggml_sycl_next_compute_node(cgraph, idx_v_mid + 1);
        if (cur_next < 0) return 0;
    }

    // K branch: RMS_NORM -> MUL [-> ROPE] -> [VIEW/RESHAPE] -> SET_ROWS
    const int idx_k_rms = cur_next;
    ggml_tensor * k_rms = cgraph->nodes[idx_k_rms];
    if (k_rms->op != GGML_OP_RMS_NORM || k_rms->type != GGML_TYPE_F32 ||
        (k_rms->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, idx_k_rms) != 1) {
        return 0;
    }
    const int idx_k_mul = ggml_sycl_next_compute_node(cgraph, idx_k_rms + 1);
    if (idx_k_mul < 0) return 0;
    ggml_tensor * k_mul = cgraph->nodes[idx_k_mul];
    if (k_mul->op != GGML_OP_MUL || k_mul->type != GGML_TYPE_F32 ||
        (k_mul->src[0] != k_rms && k_mul->src[1] != k_rms) ||
        (k_mul->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, idx_k_mul) != 1) {
        return 0;
    }

    int idx_k_rope = -1;
    ggml_tensor * k_rope = nullptr;
    ggml_tensor * k_pre  = k_mul;
    cur_next = ggml_sycl_next_compute_node(cgraph, idx_k_mul + 1);
    if (cur_next < 0) return 0;
    if (has_rope) {
        if (cgraph->nodes[cur_next]->op != GGML_OP_ROPE || cgraph->nodes[cur_next]->src[0] != k_mul) {
            return 0;
        }
        idx_k_rope = cur_next;
        k_rope = cgraph->nodes[idx_k_rope];
        if ((k_rope->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, idx_k_rope) != 1) {
            return 0;
        }
        if (memcmp(q_rope->op_params, k_rope->op_params, sizeof(q_rope->op_params)) != 0 ||
            q_rope->src[1] != k_rope->src[1] || q_rope->src[2] != k_rope->src[2]) {
            return 0;
        }
        k_pre = k_rope;
        cur_next = ggml_sycl_next_compute_node(cgraph, idx_k_rope + 1);
        if (cur_next < 0) return 0;
    } else if (cgraph->nodes[cur_next]->op == GGML_OP_ROPE) {
        return 0;
    }

    const int idx_k_set = cur_next;
    ggml_tensor * k_set = cgraph->nodes[idx_k_set];
    if (k_set->op != GGML_OP_SET_ROWS || k_set->ne[2] != 1 || k_set->ne[3] != 1 ||
        (k_set->type != GGML_TYPE_F16 && k_set->type != GGML_TYPE_F32 && k_set->type != GGML_TYPE_Q8_0) ||
        k_set->src[1]->type != GGML_TYPE_I64 || !ggml_is_contiguous(k_set->src[1])) {
        return 0;
    }
    const ggml_tensor * k_view = k_set->src[0];
    if (!k_view || k_view->op != GGML_OP_VIEW || k_view->view_src != k_pre || k_view->view_offs != 0 ||
        (k_view->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * q_x = q_rms->src[0];
    const ggml_tensor * q_w = (q_mul->src[0] == q_rms) ? q_mul->src[1] : q_mul->src[0];
    const ggml_tensor * k_x = k_rms->src[0];
    const ggml_tensor * k_w = (k_mul->src[0] == k_rms) ? k_mul->src[1] : k_mul->src[0];
    const int64_t head_dim = q_x->ne[0];
    const int64_t n_tokens = q_x->ne[2];
    if (q_x->type != GGML_TYPE_F32 || k_x->type != GGML_TYPE_F32 ||
        q_w->type != GGML_TYPE_F32 || k_w->type != GGML_TYPE_F32 ||
        q_x->ne[3] != 1 || k_x->ne[3] != 1 || k_x->ne[0] != head_dim || k_x->ne[2] != n_tokens ||
        head_dim <= 0 || head_dim > 256 || (head_dim % 2) != 0 ||
        q_x->nb[0] != sizeof(float) || k_x->nb[0] != sizeof(float) ||
        q_out->nb[0] != sizeof(float) ||
        q_w->ne[1] != 1 || q_w->ne[2] != 1 || q_w->ne[3] != 1 || !ggml_is_contiguous(q_w) ||
        k_w->ne[1] != 1 || k_w->ne[2] != 1 || k_w->ne[3] != 1 || !ggml_is_contiguous(k_w) ||
        k_view->ne[0] != head_dim * k_x->ne[1] || k_view->ne[1] != n_tokens ||
        k_set->src[1]->ne[0] != n_tokens || k_set->ne[0] != head_dim * k_x->ne[1]) {
        return 0;
    }
    if (k_set->type == GGML_TYPE_Q8_0 && ((head_dim % QK8_0) != 0 || head_dim > 256)) {
        return 0;
    }
    if (has_rope) {
        if (!ggml_sycl_should_fuse_rms_norm_mul_rope(q_rms, q_mul, q_rope, nullptr)) {
            return 0;
        }
        const int mode = ((const int32_t *) q_rope->op_params)[2];
        if ((mode & GGML_ROPE_TYPE_VISION) != 0) {
            return 0;
        }
    } else {
        float qe = 0.0f, ke = 0.0f;
        memcpy(&qe, q_rms->op_params, sizeof(float));
        memcpy(&ke, k_rms->op_params, sizeof(float));
        if (!(qe >= 0.0f) || !(ke >= 0.0f)) return 0;
    }

    for (int j = idx_q_rms + 1; j < idx_k_set; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t == k_view && ggml_node_get_use_count(cgraph, j) != 1) {
            return 0;
        }
        if (ggml_op_is_empty(t->op) && t != k_view &&
            (t->src[0] == q_rms || t->src[0] == k_rms || t->src[0] == k_mul || (has_rope && (t->src[0] == q_mul || t->src[0] == k_rope)))) {
            return 0;
        }
    }

    auto validate_v = [&](ggml_tensor * vc) -> bool {
        if (!vc || vc->op != GGML_OP_SET_ROWS || vc->type != k_set->type ||
            vc->ne[2] != 1 || vc->ne[3] != 1 ||
            vc->src[0]->type != GGML_TYPE_F32 || vc->src[0]->nb[0] != sizeof(float) ||
            vc->src[0]->ne[2] != 1 || vc->src[0]->ne[3] != 1 ||
            vc->src[0]->ne[0] <= 0 || (vc->src[0]->ne[0] % head_dim) != 0 ||
            vc->src[0]->ne[1] != n_tokens || vc->ne[0] != vc->src[0]->ne[0] ||
            vc->src[1]->type != GGML_TYPE_I64 || !ggml_is_contiguous(vc->src[1]) ||
            vc->src[1]->ne[0] != n_tokens) {
            return false;
        }
        if (ggml_sycl_ranges_overlap(vc->src[0]->data, ggml_nbytes(vc->src[0]), q_out->data, ggml_nbytes(q_out)) ||
            ggml_sycl_ranges_overlap(vc->src[0]->data, ggml_nbytes(vc->src[0]), k_set->data, ggml_nbytes(k_set)) ||
            ggml_sycl_ranges_overlap(vc->data, ggml_nbytes(vc), q_out->data, ggml_nbytes(q_out)) ||
            ggml_sycl_ranges_overlap(vc->data, ggml_nbytes(vc), k_set->data, ggml_nbytes(k_set)) ||
            ggml_sycl_ranges_overlap(vc->data, ggml_nbytes(vc), q_x->data, ggml_nbytes(q_x)) ||
            ggml_sycl_ranges_overlap(vc->data, ggml_nbytes(vc), k_x->data, ggml_nbytes(k_x)) ||
            ggml_sycl_ranges_overlap(vc->data, ggml_nbytes(vc), vc->src[0]->data, ggml_nbytes(vc->src[0]))) {
            return false;
        }
        return true;
    };

    int last_idx = idx_k_set;
    ggml_tensor * v_set = nullptr;
    if (v_set_mid != nullptr) {
        if (!validate_v(v_set_mid)) {
            return 0;
        }
        v_set = v_set_mid;
    } else {
        const int idx_v_cand = ggml_sycl_next_compute_node(cgraph, idx_k_set + 1);
        if (idx_v_cand > 0 && validate_v(cgraph->nodes[idx_v_cand])) {
            bool v_safe = true;
            for (int j = idx_k_set + 1; j < idx_v_cand; ++j) {
                const ggml_tensor * t = cgraph->nodes[j];
                if (t->src[0] == k_set || t->src[0] == q_out) {
                    v_safe = false;
                    break;
                }
            }
            if (v_safe) {
                v_set = cgraph->nodes[idx_v_cand];
                last_idx = idx_v_cand;
            }
        }
    }

    if (ggml_sycl_ranges_overlap(q_out->data, ggml_nbytes(q_out), k_x->data, ggml_nbytes(k_x)) ||
        ggml_sycl_ranges_overlap(q_out->data, ggml_nbytes(q_out), k_set->data, ggml_nbytes(k_set)) ||
        ggml_sycl_ranges_overlap(q_out->data, ggml_nbytes(q_out), q_w->data, ggml_nbytes(q_w)) ||
        ggml_sycl_ranges_overlap(q_out->data, ggml_nbytes(q_out), k_w->data, ggml_nbytes(k_w)) ||
        ggml_sycl_ranges_overlap(k_set->data, ggml_nbytes(k_set), q_x->data, ggml_nbytes(q_x)) ||
        ggml_sycl_ranges_overlap(k_set->data, ggml_nbytes(k_set), k_x->data, ggml_nbytes(k_x)) ||
        ggml_sycl_ranges_overlap(k_set->data, ggml_nbytes(k_set), k_set->src[1]->data, ggml_nbytes(k_set->src[1]))) {
        return 0;
    }
    if (ggml_sycl_ranges_overlap(q_out->data, ggml_nbytes(q_out), q_x->data, ggml_nbytes(q_x))) {
        if (q_out->data != q_x->data || q_out->nb[1] != q_x->nb[1] || q_out->nb[2] != q_x->nb[2]) {
            return 0;
        }
    }

    ggml_sycl_op_qkv_prep_fused(ctx, q_rms, q_mul, q_rope, k_rms, k_mul, k_rope, k_set, v_set);
    ctx.q8_1_cache.invalidate_if_overlaps(q_out->data, ggml_nbytes(q_out));
    ctx.q8_1_cache.invalidate_if_overlaps(k_set->data, ggml_nbytes(k_set));
    if (v_set) {
        ctx.q8_1_cache.invalidate_if_overlaps(v_set->data, ggml_nbytes(v_set));
    }
    return last_idx - i;
}

static int ggml_sycl_try_fuse_rms_norm_mul_rope(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const int fuse_qknorm_rope = ggml_sycl_get_env("GGML_SYCL_FUSE_QKNORM_ROPE", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_qknorm_rope) {
        return 0;
    }
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, { i + 4 })) {
        ggml_tensor * rms      = cgraph->nodes[i + 0];
        ggml_tensor * mul      = cgraph->nodes[i + 1];
        ggml_tensor * rope     = cgraph->nodes[i + 2];
        ggml_tensor * view     = cgraph->nodes[i + 3];
        ggml_tensor * set_rows = cgraph->nodes[i + 4];
        if (ggml_sycl_should_fuse_rope_set_rows(rope, view, set_rows) &&
            ggml_sycl_should_fuse_rms_norm_mul_rope(rms, mul, rope, set_rows)) {
            ggml_sycl_op_rms_norm_mul_rope_fused(ctx, rms, mul, rope, set_rows);
            return 4;
        }
    }
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, { i + 2 })) {
        ggml_tensor * rms  = cgraph->nodes[i + 0];
        ggml_tensor * mul  = cgraph->nodes[i + 1];
        ggml_tensor * rope = cgraph->nodes[i + 2];
        if (ggml_sycl_should_fuse_rms_norm_mul_rope(rms, mul, rope, nullptr)) {
            ggml_sycl_op_rms_norm_mul_rope_fused(ctx, rms, mul, rope, nullptr);
            return 2;
        }
    }
    return 0;
}

// Fuse GDN post-norm: {RMS_NORM(x), MUL(w), [0..3 VIEW/RESHAPE(z)], UNARY(SILU|SIGMOID, z), MUL(out)} -> single kernel.
struct ggml_sycl_rms_norm_mul_silu_match {
    ggml_tensor * rms     = nullptr;
    ggml_tensor * mul_w   = nullptr;
    ggml_tensor * silu    = nullptr;
    ggml_tensor * mul_out = nullptr;
    const ggml_tensor * x = nullptr;
    const ggml_tensor * w = nullptr;
    const ggml_tensor * z = nullptr;
    int           skip    = 0;
};

static bool ggml_sycl_match_rms_norm_mul_silu(const ggml_cgraph * cgraph, int i, ggml_sycl_rms_norm_mul_silu_match & m) {
    static const int fuse_gdn_norm = ggml_sycl_get_env("GGML_SYCL_FUSE_GDN_NORM", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_gdn_norm || i + 3 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * rms   = cgraph->nodes[i];
    ggml_tensor * mul_w = cgraph->nodes[i + 1];
    if (rms->op != GGML_OP_RMS_NORM || mul_w->op != GGML_OP_MUL ||
        (rms->flags & GGML_TENSOR_FLAG_OUTPUT) || (mul_w->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1) {
        return false;
    }

    auto is_norm_gate = [](const ggml_tensor * t) {
        if (t->op != GGML_OP_UNARY) {
            return false;
        }
        const ggml_unary_op u = ggml_get_unary_op(t);
        return u == GGML_UNARY_OP_SILU || u == GGML_UNARY_OP_SIGMOID;
    };

    int nv = 0;
    while (nv < 3 && i + 2 + nv < cgraph->n_nodes &&
           (cgraph->nodes[i + 2 + nv]->op == GGML_OP_VIEW || cgraph->nodes[i + 2 + nv]->op == GGML_OP_RESHAPE)) {
        const ggml_tensor * v = cgraph->nodes[i + 2 + nv];
        if ((v->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, i + 2 + nv) != 1) {
            return false;
        }
        nv++;
    }
    if (i + 3 + nv >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * silu    = cgraph->nodes[i + 2 + nv];
    ggml_tensor * mul_out = cgraph->nodes[i + 3 + nv];
    if (!is_norm_gate(silu) || mul_out->op != GGML_OP_MUL ||
        (silu->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, i + 2 + nv) != 1) {
        return false;
    }
    for (int k = 0; k < nv; ++k) {
        const ggml_tensor * v    = cgraph->nodes[i + 2 + k];
        const ggml_tensor * next = cgraph->nodes[i + 2 + k + 1];
        if (next->src[0] != v && next->view_src != v) {
            return false;
        }
    }

    const ggml_tensor * x = rms->src[0];
    if (!x || x->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 ||
        mul_w->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32 || mul_out->type != GGML_TYPE_F32) {
        return false;
    }
    if (mul_w->src[0] != rms && mul_w->src[1] != rms) {
        return false;
    }
    const ggml_tensor * w = (mul_w->src[0] == rms) ? mul_w->src[1] : mul_w->src[0];
    if (!w || w->type != GGML_TYPE_F32) {
        return false;
    }
    if (!((mul_out->src[0] == mul_w && mul_out->src[1] == silu) ||
          (mul_out->src[1] == mul_w && mul_out->src[0] == silu))) {
        return false;
    }
    const ggml_tensor * z = silu->src[0];
    if (!z || z->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(x, rms) || !ggml_are_same_shape(x, mul_w) ||
        !ggml_are_same_shape(x, z) || !ggml_are_same_shape(x, mul_out)) {
        return false;
    }
    if (w->ne[0] != x->ne[0] ||
        (x->ne[1] % w->ne[1]) != 0 || (x->ne[2] % w->ne[2]) != 0 || (x->ne[3] % w->ne[3]) != 0) {
        return false;
    }
    constexpr size_t fs = sizeof(float);
    if (x->nb[0] != fs || w->nb[0] != fs || z->nb[0] != fs || mul_out->nb[0] != fs) {
        return false;
    }
    m.rms     = rms;
    m.mul_w   = mul_w;
    m.silu    = silu;
    m.mul_out = mul_out;
    m.x       = x;
    m.w       = w;
    m.z       = z;
    m.skip    = 3 + nv;
    return true;
}

static int ggml_sycl_try_fuse_rms_norm_mul_silu(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_sycl_rms_norm_mul_silu_match m;
    if (!ggml_sycl_match_rms_norm_mul_silu(cgraph, i, m)) {
        return 0;
    }
    auto same_layout = [](const ggml_tensor * a, const ggml_tensor * b) {
        return a->data == b->data &&
               a->nb[0] == b->nb[0] && a->nb[1] == b->nb[1] &&
               a->nb[2] == b->nb[2] && a->nb[3] == b->nb[3];
    };
    if (ggml_sycl_ranges_overlap(m.mul_out->data, ggml_nbytes(m.mul_out), m.w->data, ggml_nbytes(m.w))) {
        return 0;
    }
    if (ggml_sycl_ranges_overlap(m.mul_out->data, ggml_nbytes(m.mul_out), m.x->data, ggml_nbytes(m.x)) && !same_layout(m.mul_out, m.x)) {
        return 0;
    }
    if (ggml_sycl_ranges_overlap(m.mul_out->data, ggml_nbytes(m.mul_out), m.z->data, ggml_nbytes(m.z)) && !same_layout(m.mul_out, m.z)) {
        return 0;
    }
    ggml_sycl_op_rms_norm_mul_silu_fused(ctx, m.rms, m.mul_w, m.silu, m.mul_out);
    return m.skip;
}

static bool ggml_sycl_try_fuse_rms_norm_triple(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const int fuse_g4 = ggml_sycl_get_env("GGML_SYCL_FUSE_GEMMA4_NORMS", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_g4 || i + 6 >= cgraph->n_nodes) {
        return false;
    }
    if (!ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_MUL },
            { i + 1, i + 3, i + 6 })) {
        return false;
    }
    ggml_tensor * rms1   = cgraph->nodes[i + 0];
    ggml_tensor * mul1   = cgraph->nodes[i + 1];
    ggml_tensor * rms2   = cgraph->nodes[i + 2];
    ggml_tensor * mul2   = cgraph->nodes[i + 3];
    ggml_tensor * rms3   = cgraph->nodes[i + 4];
    ggml_tensor * scale3 = cgraph->nodes[i + 5];
    ggml_tensor * mul3   = cgraph->nodes[i + 6];

    const ggml_tensor * x = rms1->src[0];
    if (!x || rms2->src[0] != x || rms3->src[0] != x) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || mul1->type != GGML_TYPE_F32 || mul2->type != GGML_TYPE_F32 || mul3->type != GGML_TYPE_F32) {
        return false;
    }
    float eps1 = 0.0f, eps2 = 0.0f, eps3 = 0.0f, bias3 = 0.0f;
    memcpy(&eps1, rms1->op_params, sizeof(float));
    memcpy(&eps2, rms2->op_params, sizeof(float));
    memcpy(&eps3, rms3->op_params, sizeof(float));
    memcpy(&bias3, (const float *) scale3->op_params + 1, sizeof(float));
    if (eps1 != eps2 || eps1 != eps3 || bias3 != 0.0f) {
        return false;
    }
    if (scale3->src[0] != rms3) {
        return false;
    }
    const ggml_tensor * w1 = (mul1->src[0] == rms1) ? mul1->src[1] : (mul1->src[1] == rms1 ? mul1->src[0] : nullptr);
    const ggml_tensor * w2 = (mul2->src[0] == rms2) ? mul2->src[1] : (mul2->src[1] == rms2 ? mul2->src[0] : nullptr);
    const ggml_tensor * w3 = (mul3->src[0] == scale3) ? mul3->src[1] : (mul3->src[1] == scale3 ? mul3->src[0] : nullptr);
    if (!w1 || !w2 || !w3) {
        return false;
    }
    if (w1->type != GGML_TYPE_F32 || w2->type != GGML_TYPE_F32 || w3->type != GGML_TYPE_F32) {
        return false;
    }
    if (x->ne[2] != 1 || x->ne[3] != 1 ||
        ggml_nelements(w1) != x->ne[0] || !ggml_is_contiguous(w1) ||
        ggml_nelements(w2) != x->ne[0] || !ggml_is_contiguous(w2) ||
        ggml_nelements(w3) != x->ne[0] || !ggml_is_contiguous(w3) ||
        !ggml_is_contiguous_rows(x) || !ggml_is_contiguous_rows(mul1) ||
        !ggml_is_contiguous_rows(mul2) || !ggml_is_contiguous_rows(mul3) ||
        !ggml_are_same_shape(x, mul1) || !ggml_are_same_shape(x, mul2) || !ggml_are_same_shape(x, mul3)) {
        return false;
    }
    const ggml_tensor * outs[3] = { mul1, mul2, mul3 };
    const ggml_tensor * ins[4]  = { x, w1, w2, w3 };
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 4; ++b) {
            if (ggml_sycl_ranges_overlap(outs[a]->data, ggml_nbytes(outs[a]), ins[b]->data, ggml_nbytes(ins[b]))) {
                return false;
            }
        }
        for (int c = a + 1; c < 3; ++c) {
            if (ggml_sycl_ranges_overlap(outs[a]->data, ggml_nbytes(outs[a]), outs[c]->data, ggml_nbytes(outs[c]))) {
                return false;
            }
        }
    }
    ggml_sycl_op_rms_norm_triple_fused(ctx, rms1, mul1, mul2, scale3, mul3);
    return true;
}

static bool ggml_sycl_try_fuse_rms_norm_set_rows(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const int fuse_rms_sr = ggml_sycl_get_env("GGML_SYCL_FUSE_RMS_SET_ROWS", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_rms_sr) {
        return false;
    }
    if (!ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_RMS_NORM, GGML_OP_VIEW, GGML_OP_SET_ROWS }, { i + 2 })) {
        return false;
    }
    ggml_tensor * rms      = cgraph->nodes[i + 0];
    ggml_tensor * view     = cgraph->nodes[i + 1];
    ggml_tensor * set_rows = cgraph->nodes[i + 2];
    if (view->view_src != rms || set_rows->src[0] != view) {
        return false;
    }
    const ggml_tensor * src0 = rms->src[0];
    if (src0->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 ||
        src0->ne[3] != 1 || src0->ne[0] >= 1024 || set_rows->ne[3] != 1 ||
        set_rows->src[1]->type != GGML_TYPE_I64 ||
        (set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_F32)) {
        return false;
    }
    if (!ggml_is_contiguous(view) || view->view_offs != 0 ||
        view->ne[0] != rms->ne[0] * rms->ne[1] || view->ne[1] != rms->ne[2] ||
        view->ne[2] != 1 || view->ne[3] != 1 ||
        rms->nb[1] != ggml_row_size(rms->type, rms->ne[0])) {
        return false;
    }
    if (ggml_sycl_ranges_overlap(set_rows->data, ggml_nbytes(set_rows), src0->data, ggml_nbytes(src0)) ||
        ggml_sycl_ranges_overlap(set_rows->data, ggml_nbytes(set_rows), set_rows->src[1]->data, ggml_nbytes(set_rows->src[1]))) {
        return false;
    }
    ggml_sycl_op_rms_norm_set_rows_fused(ctx, rms, set_rows);
    return true;
}

static bool ggml_sycl_try_fuse_l2_norm_scale_set_rows(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const int fuse_l2_sr = ggml_sycl_get_env("GGML_SYCL_FUSE_L2_SET_ROWS", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_l2_sr) {
        return false;
    }
    if (!ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_L2_NORM, GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, { i + 3 })) {
        return false;
    }
    ggml_tensor * l2       = cgraph->nodes[i + 0];
    ggml_tensor * scale    = cgraph->nodes[i + 1];
    ggml_tensor * view     = cgraph->nodes[i + 2];
    ggml_tensor * set_rows = cgraph->nodes[i + 3];
    float k = 0.0f;
    if (!ggml_sycl_get_pure_scale(scale, k) || scale->src[0] != l2 ||
        view->view_src != scale || set_rows->src[0] != view) {
        return false;
    }
    const ggml_tensor * src0 = l2->src[0];
    if (src0->type != GGML_TYPE_F32 || l2->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32 ||
        src0->ne[3] != 1 || src0->ne[0] >= 1024 || set_rows->ne[3] != 1 ||
        set_rows->src[1]->type != GGML_TYPE_I64 ||
        (set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_F32)) {
        return false;
    }
    if (!ggml_is_contiguous(view) || view->view_offs != 0 ||
        view->ne[0] != scale->ne[0] * scale->ne[1] || view->ne[1] != scale->ne[2] ||
        view->ne[2] != 1 || view->ne[3] != 1 ||
        scale->nb[1] != ggml_row_size(scale->type, scale->ne[0])) {
        return false;
    }
    if (ggml_sycl_ranges_overlap(set_rows->data, ggml_nbytes(set_rows), src0->data, ggml_nbytes(src0)) ||
        ggml_sycl_ranges_overlap(set_rows->data, ggml_nbytes(set_rows), set_rows->src[1]->data, ggml_nbytes(set_rows->src[1]))) {
        return false;
    }
    ggml_sycl_op_l2_norm_scale_set_rows_fused(ctx, l2, scale, set_rows);
    return true;
}

// Fused MoE {MUL_MAT_ID(gate), MUL_MAT_ID(up), GLU} via dual-A ESIMD grouped GEMM.
// Used when n_tokens exceeds the MMVQ threshold (e.g. prefill on separate-weight MoE models),
// sharing one device schedule, one pack_b pass, and one B-tile load across gate and up.
static bool ggml_sycl_mul_mat_id_esimd_glu_fused(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int node_idx) {
    static const int esimd_glu = ggml_sycl_get_env("GGML_SYCL_MMID_ESIMD_GLU", 1);
    if (!g_ggml_sycl_enable_fusion || !esimd_glu || !g_ggml_sycl_enable_esimd ||
        !(g_ggml_sycl_mmid_sched & GGML_SYCL_MMID_SCHED_DEVICE) ||
        g_ggml_sycl_dynamic_precision == GGML_SYCL_DYNAMIC_PRECISION_F32) {
        return false;
    }
    if (!ggml_can_fuse_subgraph(cgraph, node_idx,
            { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU }, { node_idx + 2 })) {
        return false;
    }
    const ggml_tensor * n0  = cgraph->nodes[node_idx];
    const ggml_tensor * n1  = cgraph->nodes[node_idx + 1];
    ggml_tensor *       glu = cgraph->nodes[node_idx + 2];

    const ggml_glu_op glu_op = ggml_get_glu_op(glu);
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU) {
        return false;
    }
    const bool swapped = ggml_get_op_params_i32(glu, 1) != 0;
    const ggml_tensor * gate = swapped ? glu->src[1] : glu->src[0];
    const ggml_tensor * up   = swapped ? glu->src[0] : glu->src[1];
    if (!((gate == n0 && up == n1) || (gate == n1 && up == n0))) {
        return false;
    }
    if (ggml_sycl_src1_prec(gate) != ggml_sycl_src1_prec(up)) {
        return false;
    }
    const ggml_tensor * wg     = gate->src[0];
    const ggml_tensor * wu     = up->src[0];
    const ggml_tensor * act_in = gate->src[1];
    const ggml_tensor * ids    = gate->src[2];
    if (act_in != up->src[1] || ids != up->src[2] || wg == wu ||
        wg->type != wu->type || !ggml_are_same_shape(wg, wu) || wg->nb[2] != wu->nb[2] ||
        !ggml_sycl_xmx_gather_type_enabled(wg->type) ||
        !ggml_is_contiguous(wg) || !ggml_is_contiguous(wu) ||
        ggml_backend_buffer_is_sycl_split(wg->buffer) || ggml_backend_buffer_is_sycl_split(wu->buffer) ||
        ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
        act_in->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 ||
        act_in->nb[1] != sizeof(float) * act_in->ne[0] || glu->nb[1] != sizeof(float) * glu->ne[0] ||
        !ggml_is_contiguous(glu) ||
        glu->ne[0] != wg->ne[1] || glu->ne[1] != ids->ne[0] || glu->ne[2] != ids->ne[1] ||
        act_in->ne[2] != ids->ne[1] || act_in->ne[2] <= 1 ||
        ggml_sycl_mul_mat_id_should_use_mmvq(gate)) {
        return false;
    }
    opt_for_reorder_id(&ctx, wg);
    opt_for_reorder_id(&ctx, wu);
    const bool rg = wg->extra && ((const ggml_tensor_extra_gpu *) wg->extra)->optimized_feature.reorder;
    const bool ru = wu->extra && ((const ggml_tensor_extra_gpu *) wu->extra)->optimized_feature.reorder;
    if (rg != ru) {
        return false;
    }

    const bool ov_src1 = ggml_sycl_ranges_overlap(glu->data, ggml_nbytes(glu), act_in->data, ggml_nbytes(act_in));
    const bool ov_ids  = ggml_sycl_ranges_overlap(glu->data, ggml_nbytes(glu), ids->data,    ggml_nbytes(ids));
    ggml_sycl_pool_alloc<uint8_t> src1_tmp(ctx.pool());
    ggml_sycl_pool_alloc<uint8_t> ids_tmp(ctx.pool());
    char *          src1_ptr = (char *) act_in->data;
    const int32_t * ids_ptr  = (const int32_t *) ids->data;
    if (ov_src1) {
        src1_tmp.alloc(ggml_nbytes(act_in));
        ctx.stream()->memcpy(src1_tmp.get(), act_in->data, ggml_nbytes(act_in));
        src1_ptr = (char *) src1_tmp.get();
    }
    if (ov_ids) {
        ids_tmp.alloc(ggml_nbytes(ids));
        ctx.stream()->memcpy(ids_tmp.get(), ids->data, ggml_nbytes(ids));
        ids_ptr = (const int32_t *) ids_tmp.get();
    }
    const ggml_sycl_grouped_gemm_rows src1_rows = { src1_ptr, nullptr, act_in->ne[1], act_in->nb[1], act_in->nb[2] };
    const ggml_sycl_grouped_gemm_rows dst_rows  = { (char *) glu->data, nullptr, glu->ne[1], glu->nb[1], glu->nb[2] };
    const ggml_sycl_scale_args sc_g = ggml_sycl_make_mul_mat_id_scale_args(gate);
    const ggml_sycl_scale_args sc_u = ggml_sycl_make_mul_mat_id_scale_args(up);
    const int act_kind = glu_op == GGML_GLU_OP_GEGLU ? GGML_SYCL_FG_ACT_GEGLU : GGML_SYCL_FG_ACT_SWIGLU;
    return ggml_sycl_grouped_dequant_gemm_device_glu(
        wg->type, rg, wg->data, wu->data, wg->nb[2], src1_rows, ggml_sycl_src1_prec(gate),
        dst_rows, ids_ptr, ids->nb[1], wg->ne[2], ids->ne[0], ids->ne[1], wg->ne[1], act_in->ne[0],
        ctx.pool(), ctx.stream(), sc_g, sc_u, act_kind);
}

// Fused depth-attention mix() (Inkling-2-Mini):
// Matches the graph emitted by llama_model_inkling2::graph::mix():
//   [RMS_NORM(cur)], [CONCAT(blocks, last)], TRANSPOSE(states), CONT(tr),
//   [REPEAT(query)], MUL_MAT(states, queries), SOFT_MAX(mm0), MUL_MAT(cont, sm),
//   [PERMUTE(mm1, 0,2,1,3), CONT(perm)]
// Invoked at RMS_NORM, CONCAT, or CONT (when TRANSPOSE at i-1 was skipped as a noop).
static int ggml_sycl_try_fuse_depth_mix(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const int fuse_depth_mix = ggml_sycl_get_env("GGML_SYCL_FUSE_DEPTH_MIX", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_depth_mix) {
        return 0;
    }

    int start = i;
    int pos   = i;

    const ggml_tensor * rms_node    = nullptr;
    const ggml_tensor * concat_node = nullptr;

    if (cgraph->nodes[pos]->op == GGML_OP_RMS_NORM) {
        rms_node = cgraph->nodes[pos++];
        if (pos < cgraph->n_nodes && cgraph->nodes[pos]->op == GGML_OP_CONCAT) {
            concat_node = cgraph->nodes[pos++];
        }
    } else if (cgraph->nodes[pos]->op == GGML_OP_CONCAT) {
        concat_node = cgraph->nodes[pos++];
    } else if (cgraph->nodes[pos]->op == GGML_OP_CONT) {
        if (pos == 0 || cgraph->nodes[pos - 1]->op != GGML_OP_TRANSPOSE) {
            return 0;
        }
        start = pos - 1;
        pos   = start;
    } else {
        return 0;
    }

    // Require TRANSPOSE, CONT
    if (pos + 4 >= cgraph->n_nodes ||
        cgraph->nodes[pos]->op != GGML_OP_TRANSPOSE ||
        cgraph->nodes[pos + 1]->op != GGML_OP_CONT) {
        return 0;
    }
    const int tr_idx   = pos;
    const int cont_idx = pos + 1;
    const ggml_tensor * tr   = cgraph->nodes[tr_idx];
    const ggml_tensor * cont = cgraph->nodes[cont_idx];
    pos += 2;

    // Optional REPEAT(query) for T > 1
    const ggml_tensor * rep = nullptr;
    if (pos < cgraph->n_nodes && cgraph->nodes[pos]->op == GGML_OP_REPEAT) {
        rep = cgraph->nodes[pos++];
    }

    // Require MUL_MAT(states, queries), SOFT_MAX, MUL_MAT(cont, sm)
    if (pos + 2 >= cgraph->n_nodes ||
        cgraph->nodes[pos]->op != GGML_OP_MUL_MAT ||
        cgraph->nodes[pos + 1]->op != GGML_OP_SOFT_MAX ||
        cgraph->nodes[pos + 2]->op != GGML_OP_MUL_MAT) {
        return 0;
    }
    const ggml_tensor * mm0 = cgraph->nodes[pos];
    const ggml_tensor * sm  = cgraph->nodes[pos + 1];
    ggml_tensor *       mm1 = cgraph->nodes[pos + 2];
    pos += 3;

    // Optional trailing PERMUTE(0, 2, 1, 3), CONT for Q > 1 && T > 1
    bool out_dtq = false;
    ggml_tensor * out_dst = mm1;
    int last_idx = pos - 1;
    if (pos + 1 < cgraph->n_nodes &&
        cgraph->nodes[pos]->op == GGML_OP_PERMUTE &&
        cgraph->nodes[pos + 1]->op == GGML_OP_CONT) {
        const ggml_tensor * perm = cgraph->nodes[pos];
        ggml_tensor * pcont      = cgraph->nodes[pos + 1];
        if (perm->src[0] == mm1 && pcont->src[0] == perm &&
            perm->ne[0] == mm1->ne[0] && perm->ne[1] == mm1->ne[2] &&
            perm->ne[2] == mm1->ne[1] && perm->ne[3] == 1 &&
            perm->nb[0] == mm1->nb[0] && perm->nb[1] == mm1->nb[2] && perm->nb[2] == mm1->nb[1]) {
            out_dtq  = true;
            out_dst  = pcont;
            last_idx = pos + 1;
        }
    }

    // Build expected op sequence + outputs list for ggml_can_fuse_subgraph
    const int n_ops = last_idx - start + 1;
    if (n_ops > 12) {
        return 0;
    }
    enum ggml_op ops[12];
    for (int k = 0; k < n_ops; ++k) {
        ops[k] = cgraph->nodes[start + k]->op;
    }
    int outputs[2];
    int n_outputs = 0;
    if (rms_node == nullptr && concat_node == nullptr) {
        // tr has an external view_src (states); include it in outputs and verify single internal use below
        outputs[n_outputs++] = tr_idx;
    }
    outputs[n_outputs++] = last_idx;
    if (!ggml_can_fuse_subgraph(cgraph, start, (size_t) n_ops, ops, outputs, (size_t) n_outputs)) {
        return 0;
    }
    if (rms_node == nullptr && concat_node == nullptr && ggml_node_get_use_count(cgraph, tr_idx) != 1) {
        return 0;
    }

    // Validate tensor wiring
    const ggml_tensor * states = mm0->src[0];
    const ggml_tensor * q_in   = mm0->src[1];
    if (!states || !q_in || (rep != nullptr && q_in != rep)) {
        return 0;
    }
    const ggml_tensor * queries = rep ? rep->src[0] : q_in;
    if (!queries || sm->src[0] != mm0 || sm->src[1] != nullptr || sm->src[2] != nullptr ||
        tr->src[0] != states || cont->src[0] != tr || mm1->src[0] != cont || mm1->src[1] != sm) {
        return 0;
    }
    if (ggml_get_src_scale(mm0, 0) != nullptr || ggml_get_src_scale(mm1, 0) != nullptr) {
        return 0;
    }

    const ggml_tensor * states_a = states;
    const ggml_tensor * states_b = nullptr;
    bool  norm_b   = false;
    float norm_eps = 1e-6f;

    if (concat_node != nullptr) {
        if (states != concat_node) {
            return 0;
        }
        int32_t dim = 0;
        memcpy(&dim, concat_node->op_params, sizeof(int32_t));
        if (dim != 1) {
            return 0;
        }
        states_a = concat_node->src[0];
        states_b = concat_node->src[1];
        if (rms_node != nullptr) {
            if (states_b != rms_node) {
                return 0;
            }
            states_b = rms_node->src[0];
            memcpy(&norm_eps, rms_node->op_params, sizeof(float));
            norm_b = true;
        }
    } else if (rms_node != nullptr) {
        if (states != rms_node) {
            return 0;
        }
        states_a = nullptr;
        states_b = rms_node->src[0];
        memcpy(&norm_eps, rms_node->op_params, sizeof(float));
        norm_b = true;
    }

    float scale = 1.0f, max_bias = 0.0f;
    memcpy(&scale,    (const float *) sm->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) sm->op_params + 1, sizeof(float));
    if (max_bias != 0.0f || (norm_b && !(norm_eps >= 0.0f))) {
        return 0;
    }

    if (queries->type != GGML_TYPE_F32 || out_dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(queries) || !ggml_is_contiguous(out_dst)) {
        return 0;
    }
    if (states_a != nullptr && (states_a->type != GGML_TYPE_F32 || !ggml_is_contiguous(states_a) || states_a->ne[3] != 1)) {
        return 0;
    }
    if (states_b != nullptr && (states_b->type != GGML_TYPE_F32 || !ggml_is_contiguous(states_b) || states_b->ne[3] != 1)) {
        return 0;
    }
    const ggml_tensor * ref = states_a ? states_a : states_b;
    if (!ref) {
        return 0;
    }
    const int64_t D   = ref->ne[0];
    const int64_t T   = ref->ne[2];
    const int64_t B_a = states_a ? states_a->ne[1] : 0;
    const int64_t B_b = states_b ? states_b->ne[1] : 0;
    const int64_t B   = B_a + B_b;
    const int64_t Q   = queries->ne[1];
    const int64_t Tq  = queries->ne[2];
    if (states_a && states_b && (states_a->ne[0] != D || states_b->ne[0] != D || states_a->ne[2] != T || states_b->ne[2] != T)) {
        return 0;
    }
    if (norm_b && B_b != 1) {
        return 0;
    }
    if (rep && (rep->ne[0] != D || rep->ne[1] != Q || rep->ne[2] != T || rep->ne[3] != 1 || Tq != 1)) {
        return 0;
    }
    if (queries->ne[3] != 1 || out_dst->ne[3] != 1 ||
        queries->ne[0] != D || (Tq != T && Tq != 1) ||
        B < 1 || B > 64 || D < 4 || (D % 4) != 0 || D > 4096 || Q < 1) {
        return 0;
    }
    if (out_dtq) {
        if (out_dst->ne[0] != D || out_dst->ne[1] != T || out_dst->ne[2] != Q) {
            return 0;
        }
    } else {
        if (out_dst->ne[0] != D || out_dst->ne[1] != Q || out_dst->ne[2] != T) {
            return 0;
        }
    }
    if ((states_a && ((uintptr_t) states_a->data % 16) != 0) ||
        (states_b && ((uintptr_t) states_b->data % 16) != 0) ||
        ((uintptr_t) queries->data % 16) != 0 || ((uintptr_t) out_dst->data % 16) != 0) {
        return 0;
    }

    const bool overlap =
        (states_a && ggml_sycl_ranges_overlap(out_dst->data, ggml_nbytes(out_dst), states_a->data, ggml_nbytes(states_a))) ||
        (states_b && ggml_sycl_ranges_overlap(out_dst->data, ggml_nbytes(out_dst), states_b->data, ggml_nbytes(states_b))) ||
        ggml_sycl_ranges_overlap(out_dst->data, ggml_nbytes(out_dst), queries->data, ggml_nbytes(queries));
    if (overlap) {
        ggml_sycl_pool_alloc<float> tmp_out(ctx.pool(), (size_t) (Q * D * T));
        ggml_tensor dst_tmp = *out_dst;
        dst_tmp.data = tmp_out.get();
        ggml_sycl_op_depth_mix_fused(ctx, states_a, states_b, norm_b, norm_eps, queries, &dst_tmp, scale, out_dtq);
        ctx.stream()->memcpy(out_dst->data, tmp_out.get(), ggml_nbytes(out_dst));
    } else {
        ggml_sycl_op_depth_mix_fused(ctx, states_a, states_b, norm_b, norm_eps, queries, out_dst, scale, out_dtq);
    }
    return last_idx - i;
}

// Fused 8-op Inkling loop controller:
//   {MUL_MAT(w_f, gate), UNARY(TANH), MUL(f, cur), SUB(cur, f*cur), MUL_MAT(w_g, gate), UNARY(TANH), MUL(g, msg), ADD}

struct ggml_sycl_pad_mm_sub_match {
    const ggml_tensor * src0     = nullptr;
    const ggml_tensor * src1     = nullptr;
    const ggml_tensor * sub_src  = nullptr;
    ggml_tensor *       out      = nullptr;
    int64_t             pad_rows = 0;
    int                 last_idx = -1;
};

// Matches Inkling attn_rel_bias chain:
//   PAD(src0, lp=0, rp1>0, circular=0) -> MUL_MAT(pad, src1) [-> [RESHAPE] -> SUB(mm, sub_src)]
static bool ggml_sycl_match_pad_small_k_mm_sub(const ggml_cgraph * cgraph, int i, ggml_sycl_pad_mm_sub_match & m) {
    m = {};
    if (!g_ggml_sycl_enable_fusion || i + 1 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * pad = cgraph->nodes[i];
    ggml_tensor *       mm  = cgraph->nodes[i + 1];
    if (pad->op != GGML_OP_PAD || mm->op != GGML_OP_MUL_MAT || mm->src[0] != pad) {
        return false;
    }
    if ((pad->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (mm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }
    if ((pad->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_node_get_use_count(cgraph, i) != 1) {
        return false;
    }
    if (ggml_get_src_scale(mm, 0) != nullptr || ggml_get_src_scale(mm, 1) != nullptr) {
        return false;
    }
    const int32_t lp0      = ggml_get_op_params_i32(pad, 0);
    const int32_t rp0      = ggml_get_op_params_i32(pad, 1);
    const int32_t lp1      = ggml_get_op_params_i32(pad, 2);
    const int32_t rp1      = ggml_get_op_params_i32(pad, 3);
    const int32_t lp2      = ggml_get_op_params_i32(pad, 4);
    const int32_t rp2      = ggml_get_op_params_i32(pad, 5);
    const int32_t lp3      = ggml_get_op_params_i32(pad, 6);
    const int32_t rp3      = ggml_get_op_params_i32(pad, 7);
    const int32_t circular = ggml_get_op_params_i32(pad, 8);
    if (lp0 != 0 || rp0 != 0 || lp1 != 0 || rp1 <= 0 || lp2 != 0 || rp2 != 0 || lp3 != 0 || rp3 != 0 || circular != 0) {
        return false;
    }
    const ggml_tensor * src0 = pad->src[0];
    const ggml_tensor * src1 = mm->src[1];
    if (!src0 || !src1 || src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(mm) ||
        src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t N = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (K < 4 || K > 32 || (K % 4) != 0 || N < 1 || N > 4096 || src0->ne[1] + rp1 != mm->ne[0]) {
        return false;
    }

    m.src0     = src0;
    m.src1     = src1;
    m.pad_rows = rp1;
    m.out      = mm;
    m.last_idx = i + 1;

    // Optional trailing [RESHAPE] -> SUB(mm, sub_src)
    if ((mm->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_node_get_use_count(cgraph, i + 1) == 1) {
        int sub_idx = i + 2;
        const ggml_tensor * rsh = nullptr;
        if (sub_idx + 1 < cgraph->n_nodes && cgraph->nodes[sub_idx]->op == GGML_OP_RESHAPE &&
            (cgraph->nodes[sub_idx]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            ggml_node_get_use_count(cgraph, sub_idx) == 1) {
            rsh = cgraph->nodes[sub_idx];
            sub_idx++;
        }
        if (sub_idx < cgraph->n_nodes) {
            ggml_tensor * sub = cgraph->nodes[sub_idx];
            if (sub->op == GGML_OP_SUB && (sub->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                sub->src[0] == mm && sub->src[1] != nullptr &&
                (rsh == nullptr || sub->src[1] == rsh) &&
                sub->type == GGML_TYPE_F32 && ggml_is_contiguous(sub) &&
                sub->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(sub->src[1]) &&
                sub->src[1]->ne[0] == 1 && sub->src[1]->ne[1] == sub->ne[1] &&
                sub->src[1]->ne[2] == sub->ne[2] && sub->src[1]->ne[3] == sub->ne[3] &&
                ggml_are_same_shape(mm, sub)) {
                m.sub_src  = sub->src[1];
                m.out      = sub;
                m.last_idx = sub_idx;
            }
        }
    }
    return true;
}

static int ggml_sycl_try_fuse_pad_small_k_mm_sub(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_sycl_pad_mm_sub_match m;
    if (!ggml_sycl_match_pad_small_k_mm_sub(cgraph, i, m)) {
        return 0;
    }
    if (ggml_backend_buffer_is_sycl_split(m.src0->buffer) ||
        ggml_backend_buffer_is_sycl_split(m.src1->buffer) ||
        (m.sub_src && ggml_backend_buffer_is_sycl_split(m.sub_src->buffer))) {
        return 0;
    }
    if (ggml_sycl_ranges_overlap(m.out->data, ggml_nbytes(m.out), m.src0->data, ggml_nbytes(m.src0)) ||
        ggml_sycl_ranges_overlap(m.out->data, ggml_nbytes(m.out), m.src1->data, ggml_nbytes(m.src1)) ||
        (m.sub_src && ggml_sycl_ranges_overlap(m.out->data, ggml_nbytes(m.out), m.sub_src->data, ggml_nbytes(m.sub_src)))) {
        return 0;
    }
    if (!ggml_sycl_mul_mat_f32_small_k(ctx, m.src0, m.src1, m.out, m.pad_rows, m.sub_src)) {
        return 0;
    }
    return m.last_idx - i;
}


struct ggml_sycl_loop_ctrl_pre_match {
    const ggml_tensor * w_down = nullptr;
    const ggml_tensor * cur    = nullptr;
    const ggml_tensor * msg    = nullptr;
    ggml_tensor *       out    = nullptr;
    float               eps    = 1e-6f;
};

// Matches Inkling loop controller pre-projection:
//   CONCAT(reshape(cur, D, 1, T), reshape(msg, D, 1, T), axis=1) -> RMS_NORM -> RESHAPE(2*D, T) -> MUL_MAT(w_down_bf16)
static bool ggml_sycl_match_loop_ctrl_pre(const ggml_cgraph * cgraph, int i, ggml_sycl_loop_ctrl_pre_match & m) {
    m = {};
    static const int fuse_loop_ctrl = ggml_sycl_get_env("GGML_SYCL_FUSE_LOOP_CTRL", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_loop_ctrl || i + 3 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * cat  = cgraph->nodes[i + 0];
    const ggml_tensor * norm = cgraph->nodes[i + 1];
    const ggml_tensor * rsh  = cgraph->nodes[i + 2];
    ggml_tensor *       mm   = cgraph->nodes[i + 3];
    if (cat->op != GGML_OP_CONCAT || norm->op != GGML_OP_RMS_NORM ||
        rsh->op != GGML_OP_RESHAPE || mm->op != GGML_OP_MUL_MAT) {
        return false;
    }
    if ((cat->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (norm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        (mm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }
    if ((cat->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_node_get_use_count(cgraph, i + 0) != 1 ||
        (norm->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_node_get_use_count(cgraph, i + 1) != 1 ||
        (rsh->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_node_get_use_count(cgraph, i + 2) != 1) {
        return false;
    }
    if (norm->src[0] != cat || rsh->src[0] != norm || mm->src[1] != rsh) {
        return false;
    }
    if (ggml_get_op_params_i32(cat, 0) != 1) {
        return false;
    }
    if (ggml_get_src_scale(mm, 0) != nullptr || ggml_get_src_scale(mm, 1) != nullptr) {
        return false;
    }
    const ggml_tensor * w_down = mm->src[0];
    const ggml_tensor * cur    = cat->src[0];
    const ggml_tensor * msg    = cat->src[1];
    if (!w_down || !cur || !msg || w_down->type != GGML_TYPE_BF16 ||
        cur->type != GGML_TYPE_F32 || msg->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(w_down) || !ggml_is_contiguous(cur) || !ggml_is_contiguous(msg) || !ggml_is_contiguous(mm)) {
        return false;
    }
    const int64_t D = cur->ne[0];
    const int64_t T = cur->ne[2];
    const int64_t R = w_down->ne[1];
    if (D < 4 || D > 4096 || (D % 4) != 0 || T < 1 || T > 16 || R < 1 || R > 256) {
        return false;
    }
    if (cur->ne[1] != 1 || cur->ne[3] != 1 || msg->ne[0] != D || msg->ne[1] != 1 || msg->ne[2] != T || msg->ne[3] != 1 ||
        rsh->ne[0] != 2 * D || rsh->ne[1] != T || rsh->ne[2] != 1 || rsh->ne[3] != 1 ||
        w_down->ne[0] != 2 * D || w_down->ne[2] != 1 || w_down->ne[3] != 1 ||
        mm->ne[0] != R || mm->ne[1] != T || mm->ne[2] != 1 || mm->ne[3] != 1) {
        return false;
    }
    m.w_down = w_down;
    m.cur    = cur;
    m.msg    = msg;
    m.out    = mm;
    m.eps    = ggml_get_op_params_f32(norm, 0);
    return true;
}

static int ggml_sycl_try_fuse_loop_ctrl_pre(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_sycl_loop_ctrl_pre_match m;
    if (!ggml_sycl_match_loop_ctrl_pre(cgraph, i, m)) {
        return 0;
    }
    if (ggml_backend_buffer_is_sycl_split(m.w_down->buffer) ||
        ggml_backend_buffer_is_sycl_split(m.cur->buffer) ||
        ggml_backend_buffer_is_sycl_split(m.msg->buffer)) {
        return 0;
    }
    if (((uintptr_t) m.w_down->data % 8) != 0 || ((uintptr_t) m.cur->data % 16) != 0 ||
        ((uintptr_t) m.msg->data % 16) != 0) {
        return 0;
    }
    if (ggml_sycl_ranges_overlap(m.out->data, ggml_nbytes(m.out), m.w_down->data, ggml_nbytes(m.w_down)) ||
        ggml_sycl_ranges_overlap(m.out->data, ggml_nbytes(m.out), m.cur->data, ggml_nbytes(m.cur)) ||
        ggml_sycl_ranges_overlap(m.out->data, ggml_nbytes(m.out), m.msg->data, ggml_nbytes(m.msg))) {
        return 0;
    }
    ggml_sycl_op_loop_ctrl_pre_fused(ctx, m.w_down, m.cur, m.msg, m.out, m.eps);
    return 3;
}

struct ggml_sycl_dspark_rnn_match {
    const ggml_tensor * w_joint    = nullptr;
    const ggml_tensor * b_joint    = nullptr;
    const ggml_tensor * state      = nullptr;
    const ggml_tensor * w1_prev    = nullptr;
    const ggml_tensor * hidden_i   = nullptr;
    const ggml_tensor * f_rnn      = nullptr;
    ggml_tensor *       out_state  = nullptr;
    ggml_tensor *       out_markov = nullptr;
    int                 last_idx   = -1;
};

static bool ggml_sycl_match_dspark_rnn_step(const ggml_cgraph * cgraph, int i, ggml_sycl_dspark_rnn_match & m) {
    m = {};
    static const int fuse_dspark_rnn = ggml_sycl_get_env("GGML_SYCL_FUSE_DSPARK_RNN", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_dspark_rnn || i + 5 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * c0 = cgraph->nodes[i];
    if (c0->op != GGML_OP_CONCAT || (c0->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        (c0->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_get_op_params_i32(c0, 0) != 0 ||
        c0->type != GGML_TYPE_F32 || c0->ne[2] != 1 || c0->ne[3] != 1 ||
        ggml_node_get_use_count(cgraph, i) != 1) {
        return false;
    }
    const ggml_tensor * state   = c0->src[0];
    const ggml_tensor * w1_prev = c0->src[1];
    if (!state || !w1_prev || state->type != GGML_TYPE_F32 || w1_prev->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(state, w1_prev) || state->ne[2] != 1 || state->ne[3] != 1 ||
        state->nb[0] != sizeof(float) || w1_prev->nb[0] != sizeof(float)) {
        return false;
    }
    const int64_t R = state->ne[0];
    const int64_t B = state->ne[1];
    if (R < 4 || (R % 4) != 0 || R > 1024 || B < 1 || B > 16) {
        return false;
    }

    int cur = i + 1;
    if (cur >= cgraph->n_nodes) return false;
    const ggml_tensor * c1 = cgraph->nodes[cur];
    if (c1->op != GGML_OP_CONCAT || (c1->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        (c1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_get_op_params_i32(c1, 0) != 0 ||
        c1->src[0] != c0 || c1->type != GGML_TYPE_F32 || ggml_node_get_use_count(cgraph, cur) != 1) {
        return false;
    }
    const ggml_tensor * hidden_i = c1->src[1];
    if (!hidden_i || hidden_i->type != GGML_TYPE_F32 || hidden_i->ne[1] != B ||
        hidden_i->ne[2] != 1 || hidden_i->ne[3] != 1 || hidden_i->nb[0] != sizeof(float)) {
        return false;
    }
    const int64_t D = hidden_i->ne[0];
    if (D < 4 || (D % 4) != 0) {
        return false;
    }
    cur++;

    const ggml_tensor * joint_in = c1;
    const ggml_tensor * f_rnn    = nullptr;
    if (cur < cgraph->n_nodes && cgraph->nodes[cur]->op == GGML_OP_CONCAT &&
        cgraph->nodes[cur]->src[0] == c1 && ggml_get_op_params_i32(cgraph->nodes[cur], 0) == 0) {
        const ggml_tensor * c2 = cgraph->nodes[cur];
        if ((c2->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (c2->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            c2->type != GGML_TYPE_F32 || ggml_node_get_use_count(cgraph, cur) != 1) {
            return false;
        }
        f_rnn = c2->src[1];
        if (!f_rnn || f_rnn->type != GGML_TYPE_F32 || f_rnn->ne[0] != D || f_rnn->ne[1] != B ||
            f_rnn->ne[2] != 1 || f_rnn->ne[3] != 1 || f_rnn->nb[0] != sizeof(float)) {
            return false;
        }
        joint_in = c2;
        cur++;
    }
    const int64_t K = joint_in->ne[0];
    if (K != 2 * R + D + (f_rnn ? D : 0) || K > 8192) {
        return false;
    }

    if (cur + 1 >= cgraph->n_nodes) return false;
    const ggml_tensor * mm = cgraph->nodes[cur++];
    const ggml_tensor * jb = cgraph->nodes[cur++];
    if (mm->op != GGML_OP_MUL_MAT || mm->src[1] != joint_in ||
        (mm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (mm->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ggml_node_get_use_count(cgraph, cur - 2) != 1 ||
        ggml_get_src_scale(mm, 0) != nullptr || ggml_get_src_scale(mm, 1) != nullptr) {
        return false;
    }
    const ggml_tensor * w_joint = mm->src[0];
    if (!w_joint || w_joint->type != GGML_TYPE_BF16 || !ggml_is_contiguous(w_joint) ||
        w_joint->ne[0] != K || w_joint->ne[1] != 3 * R || w_joint->ne[2] != 1 || w_joint->ne[3] != 1) {
        return false;
    }
    if (jb->op != GGML_OP_ADD || (jb->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        (jb->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || jb->type != GGML_TYPE_F32 ||
        (jb->src[0] != mm && jb->src[1] != mm)) {
        return false;
    }
    const ggml_tensor * b_joint = (jb->src[0] == mm) ? jb->src[1] : jb->src[0];
    if (!b_joint || b_joint->type != GGML_TYPE_F32 || !ggml_is_contiguous(b_joint) ||
        b_joint->ne[0] != 3 * R || b_joint->ne[1] != 1 || b_joint->ne[2] != 1 || b_joint->ne[3] != 1) {
        return false;
    }
    const int jb_idx  = cur - 1;
    const int jb_uses = ggml_node_get_use_count(cgraph, jb_idx);

    auto match_chunk_unary = [&](int & idx, int64_t expected_chunk, ggml_unary_op uop, ggml_tensor *& out_t) -> bool {
        if (idx >= cgraph->n_nodes) return false;
        const ggml_tensor * v = cgraph->nodes[idx];
        if (v->op != GGML_OP_VIEW || v->src[0] != jb || (v->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            v->ne[0] != R || v->ne[1] != B || v->ne[2] != 1 || v->ne[3] != 1 ||
            v->view_offs != (size_t) expected_chunk * (size_t) R * sizeof(float) ||
            ggml_node_get_use_count(cgraph, idx) != 1) {
            return false;
        }
        idx++;
        const ggml_tensor * u_in = v;
        if (idx < cgraph->n_nodes && cgraph->nodes[idx]->op == GGML_OP_CONT && cgraph->nodes[idx]->src[0] == v) {
            if ((cgraph->nodes[idx]->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                ggml_node_get_use_count(cgraph, idx) != 1) {
                return false;
            }
            u_in = cgraph->nodes[idx++];
        }
        if (idx >= cgraph->n_nodes) return false;
        ggml_tensor * u = cgraph->nodes[idx];
        if (u->op != GGML_OP_UNARY || ggml_get_unary_op(u) != uop || u->src[0] != u_in ||
            (u->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || u->type != GGML_TYPE_F32 || !ggml_is_contiguous(u)) {
            return false;
        }
        out_t = u;
        idx++;
        return true;
    };

    ggml_tensor * out_state  = nullptr;
    ggml_tensor * out_markov = nullptr;
    if (jb_uses == 1) {
        if (!match_chunk_unary(cur, 2, GGML_UNARY_OP_TANH, out_markov)) {
            return false;
        }
    } else if (jb_uses == 3) {
        ggml_tensor * cand = nullptr;
        ggml_tensor * gate = nullptr;
        int cand_idx = -1, gate_idx = -1;
        int save = cur;
        if (match_chunk_unary(cur, 1, GGML_UNARY_OP_TANH, cand)) {
            cand_idx = cur - 1;
            if (!match_chunk_unary(cur, 0, GGML_UNARY_OP_SIGMOID, gate)) return false;
            gate_idx = cur - 1;
        } else {
            cur = save;
            if (!match_chunk_unary(cur, 0, GGML_UNARY_OP_SIGMOID, gate)) return false;
            gate_idx = cur - 1;
            if (!match_chunk_unary(cur, 1, GGML_UNARY_OP_TANH, cand)) return false;
            cand_idx = cur - 1;
        }
        if ((cand->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_node_get_use_count(cgraph, cand_idx) != 2 ||
            (gate->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_node_get_use_count(cgraph, gate_idx) != 1) {
            return false;
        }
        if (cur + 2 >= cgraph->n_nodes) return false;
        const ggml_tensor * sub = cgraph->nodes[cur++];
        const ggml_tensor * mul = cgraph->nodes[cur++];
        ggml_tensor *       add = cgraph->nodes[cur++];
        if (sub->op != GGML_OP_SUB || sub->src[0] != state || sub->src[1] != cand ||
            (sub->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_node_get_use_count(cgraph, cur - 3) != 1 ||
            mul->op != GGML_OP_MUL || !((mul->src[0] == gate && mul->src[1] == sub) || (mul->src[0] == sub && mul->src[1] == gate)) ||
            (mul->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_node_get_use_count(cgraph, cur - 2) != 1 ||
            add->op != GGML_OP_ADD || !((add->src[0] == cand && add->src[1] == mul) || (add->src[0] == mul && add->src[1] == cand)) ||
            (add->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add)) {
            return false;
        }
        out_state = add;
        if (!match_chunk_unary(cur, 2, GGML_UNARY_OP_TANH, out_markov)) {
            return false;
        }
    } else {
        return false;
    }

    m.w_joint    = w_joint;
    m.b_joint    = b_joint;
    m.state      = state;
    m.w1_prev    = w1_prev;
    m.hidden_i   = hidden_i;
    m.f_rnn      = f_rnn;
    m.out_state  = out_state;
    m.out_markov = out_markov;
    m.last_idx   = cur - 1;
    return true;
}

static int ggml_sycl_try_fuse_dspark_rnn_step(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_sycl_dspark_rnn_match m;
    if (!ggml_sycl_match_dspark_rnn_step(cgraph, i, m)) {
        return 0;
    }
    if (ggml_backend_buffer_is_sycl_split(m.w_joint->buffer) ||
        ggml_backend_buffer_is_sycl_split(m.b_joint->buffer) ||
        ggml_backend_buffer_is_sycl_split(m.state->buffer) ||
        ggml_backend_buffer_is_sycl_split(m.w1_prev->buffer) ||
        ggml_backend_buffer_is_sycl_split(m.hidden_i->buffer) ||
        (m.f_rnn && ggml_backend_buffer_is_sycl_split(m.f_rnn->buffer))) {
        return 0;
    }
    if (((uintptr_t) m.w_joint->data % 8) != 0 || ((uintptr_t) m.state->data % 16) != 0 ||
        ((uintptr_t) m.w1_prev->data % 16) != 0 || ((uintptr_t) m.hidden_i->data % 16) != 0 ||
        (m.f_rnn && ((uintptr_t) m.f_rnn->data % 16) != 0) ||
        (m.state->nb[1] % 16) != 0 || (m.w1_prev->nb[1] % 16) != 0 ||
        (m.hidden_i->nb[1] % 16) != 0 || (m.f_rnn && (m.f_rnn->nb[1] % 16) != 0)) {
        return 0;
    }
    const ggml_tensor * ins[] = { m.w_joint, m.b_joint, m.state, m.w1_prev, m.hidden_i, m.f_rnn };
    for (const ggml_tensor * in : ins) {
        if (!in) continue;
        if (ggml_sycl_ranges_overlap(m.out_markov->data, ggml_nbytes(m.out_markov), in->data, ggml_nbytes(in))) {
            return 0;
        }
        if (m.out_state && ggml_sycl_ranges_overlap(m.out_state->data, ggml_nbytes(m.out_state), in->data, ggml_nbytes(in))) {
            return 0;
        }
    }
    if (m.out_state && ggml_sycl_ranges_overlap(m.out_state->data, ggml_nbytes(m.out_state), m.out_markov->data, ggml_nbytes(m.out_markov))) {
        return 0;
    }
    ggml_sycl_op_dspark_rnn_step_fused(ctx, m.w_joint, m.b_joint, m.state, m.w1_prev, m.hidden_i, m.f_rnn, m.out_state, m.out_markov);
    return m.last_idx - i;
}


struct ggml_sycl_bf16_mv_epilogue_match {
    const ggml_tensor * w           = nullptr;
    const ggml_tensor * x           = nullptr;
    const ggml_tensor * b1          = nullptr;
    const ggml_tensor * b2          = nullptr;
    ggml_tensor *       out         = nullptr;
    bool                has_softcap = false;
    float               k0          = 1.0f;
    float               k1          = 1.0f;
    int                 last_idx    = -1;
};

// Matches DSpark Markov head projection + bias + base_i + optional softcap:
//   MUL_MAT(w_bf16 [K,M], x_f32 [K,N]) -> ADD(mm, b1) -> [VIEW] -> ADD(add1, b2) [-> SCALE(k0,0) -> TANH -> SCALE(k1,0)]
static bool ggml_sycl_match_bf16_mv_add2_softcap(const ggml_cgraph * cgraph, int i, ggml_sycl_bf16_mv_epilogue_match & m) {
    m = {};
    if (!g_ggml_sycl_enable_fusion || i + 2 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * mm = cgraph->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT || mm->type != GGML_TYPE_F32 ||
        (mm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        (mm->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_node_get_use_count(cgraph, i) != 1) {
        return false;
    }
    if (ggml_get_src_scale(mm, 0) != nullptr || ggml_get_src_scale(mm, 1) != nullptr) {
        return false;
    }
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    if (!w || !x || w->type != GGML_TYPE_BF16 || x->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(mm) ||
        w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1) {
        return false;
    }
    const int64_t K = w->ne[0];
    const int64_t M = w->ne[1];
    const int64_t N = x->ne[1];
    if (K < 4 || K > 512 || (K % 4) != 0 || M < 4096 || N < 1 || N > 4) {
        return false;
    }

    auto valid_bias = [&](const ggml_tensor * b) -> bool {
        return b != nullptr && b->type == GGML_TYPE_F32 && ggml_is_contiguous(b) &&
               b->ne[0] == M && (b->ne[1] == 1 || b->ne[1] == N) && b->ne[2] == 1 && b->ne[3] == 1;
    };

    ggml_tensor * add1 = cgraph->nodes[i + 1];
    if (add1->op != GGML_OP_ADD || (add1->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        add1->type != GGML_TYPE_F32 || !ggml_is_contiguous(add1) || !ggml_are_same_shape(add1, mm) ||
        !(add1->src[0] == mm || add1->src[1] == mm)) {
        return false;
    }
    const ggml_tensor * b1 = (add1->src[0] == mm) ? add1->src[1] : add1->src[0];
    if (!valid_bias(b1)) {
        return false;
    }

    int cur_idx = i + 1;
    ggml_tensor * cur_out = add1;
    const ggml_tensor * b2 = nullptr;

    // Require second ADD (add1 + base_i) so we only match the full Markov vocab projection
    if ((add1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_node_get_use_count(cgraph, i + 1) != 1) {
        return false;
    }
    int add2_idx = i + 2;
    const ggml_tensor * opt_v = nullptr;
    if (add2_idx + 1 < cgraph->n_nodes && cgraph->nodes[add2_idx]->op == GGML_OP_VIEW &&
        (cgraph->nodes[add2_idx]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        ggml_node_get_use_count(cgraph, add2_idx) == 1) {
        opt_v = cgraph->nodes[add2_idx];
        add2_idx++;
    }
    if (add2_idx >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * add2 = cgraph->nodes[add2_idx];
    if (add2->op != GGML_OP_ADD || (add2->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        add2->type != GGML_TYPE_F32 || !ggml_is_contiguous(add2) || !ggml_are_same_shape(add2, mm) ||
        !(add2->src[0] == add1 || add2->src[1] == add1)) {
        return false;
    }
    b2 = (add2->src[0] == add1) ? add2->src[1] : add2->src[0];
    if ((opt_v != nullptr && b2 != opt_v) || !valid_bias(b2)) {
        return false;
    }
    cur_idx = add2_idx;
    cur_out = add2;

    // Optional trailing softcap: SCALE(k0, 0) -> UNARY(TANH) -> SCALE(k1, 0)
    bool  has_sc = false;
    float k0 = 1.0f, k1 = 1.0f;
    if (cur_idx + 3 < cgraph->n_nodes &&
        (cur_out->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_node_get_use_count(cgraph, cur_idx) == 1) {
        const ggml_tensor * s0 = cgraph->nodes[cur_idx + 1];
        const ggml_tensor * t0 = cgraph->nodes[cur_idx + 2];
        ggml_tensor *       s1 = cgraph->nodes[cur_idx + 3];
        if (ggml_sycl_get_pure_scale(s0, k0) && s0->src[0] == cur_out &&
            (s0->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_node_get_use_count(cgraph, cur_idx + 1) == 1 &&
            t0->op == GGML_OP_UNARY && ggml_get_unary_op(t0) == GGML_UNARY_OP_TANH && t0->src[0] == s0 &&
            (t0->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_node_get_use_count(cgraph, cur_idx + 2) == 1 &&
            ggml_sycl_get_pure_scale(s1, k1) && s1->src[0] == t0 &&
            s1->type == GGML_TYPE_F32 && ggml_is_contiguous(s1) && ggml_are_same_shape(s1, mm)) {
            has_sc  = true;
            cur_idx = cur_idx + 3;
            cur_out = s1;
        }
    }

    m.w           = w;
    m.x           = x;
    m.b1          = b1;
    m.b2          = b2;
    m.out         = cur_out;
    m.has_softcap = has_sc;
    m.k0          = k0;
    m.k1          = k1;
    m.last_idx    = cur_idx;
    return true;
}

static int ggml_sycl_try_fuse_bf16_mv_add2_softcap(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_sycl_bf16_mv_epilogue_match m;
    if (!ggml_sycl_match_bf16_mv_add2_softcap(cgraph, i, m)) {
        return 0;
    }
    if (ggml_backend_buffer_is_sycl_split(m.w->buffer) ||
        ggml_backend_buffer_is_sycl_split(m.x->buffer) ||
        ggml_backend_buffer_is_sycl_split(m.b1->buffer) ||
        ggml_backend_buffer_is_sycl_split(m.b2->buffer)) {
        return 0;
    }
    if (((uintptr_t) m.w->data % 8) != 0) {
        return 0;
    }
    if (ggml_sycl_ranges_overlap(m.out->data, ggml_nbytes(m.out), m.w->data, ggml_nbytes(m.w)) ||
        ggml_sycl_ranges_overlap(m.out->data, ggml_nbytes(m.out), m.x->data, ggml_nbytes(m.x)) ||
        ggml_sycl_ranges_overlap(m.out->data, ggml_nbytes(m.out), m.b1->data, ggml_nbytes(m.b1)) ||
        ggml_sycl_ranges_overlap(m.out->data, ggml_nbytes(m.out), m.b2->data, ggml_nbytes(m.b2))) {
        return 0;
    }
    ggml_sycl_op_bf16_mv_add2_softcap(ctx, m.w, m.x, m.b1, m.b2, m.out, m.has_softcap, m.k0, m.k1);
    return m.last_idx - i;
}

// 4C: GDN beta_alpha tail
struct ggml_sycl_gdn_ba_match {
    const ggml_tensor * alpha     = nullptr;
    const ggml_tensor * dt        = nullptr;
    const ggml_tensor * ssm_a     = nullptr;
    ggml_tensor *       gate_out  = nullptr;
    const ggml_tensor * beta      = nullptr;
    ggml_tensor *       beta_out  = nullptr;
    bool                has_clamp = false;
    float               clamp_min = 0.0f;
    float               clamp_max = 0.0f;
    int                 skip      = 0;
};

static bool ggml_sycl_match_gdn_beta_alpha(const ggml_cgraph * cgraph, int i, ggml_sycl_gdn_ba_match & m) {
    static const int fuse_ba = ggml_sycl_get_env("GGML_SYCL_FUSE_GDN_BA", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_ba || i + 2 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * add_n = cgraph->nodes[i + 0];
    ggml_tensor * sp_n  = cgraph->nodes[i + 1];
    ggml_tensor * mul_n = cgraph->nodes[i + 2];
    if (add_n->op != GGML_OP_ADD || sp_n->op != GGML_OP_UNARY ||
        ggml_get_unary_op(sp_n) != GGML_UNARY_OP_SOFTPLUS || mul_n->op != GGML_OP_MUL) {
        return false;
    }
    if ((add_n->flags & GGML_TENSOR_FLAG_OUTPUT) || (sp_n->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_node_get_use_count(cgraph, i + 0) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1) {
        return false;
    }
    if (sp_n->src[0] != add_n || (mul_n->src[0] != sp_n && mul_n->src[1] != sp_n)) {
        return false;
    }
    const ggml_tensor * a0 = add_n->src[0];
    const ggml_tensor * a1 = add_n->src[1];
    const ggml_tensor * alpha = nullptr;
    const ggml_tensor * dt    = nullptr;
    if (ggml_are_same_shape(a0, add_n) && ggml_nrows(a1) == 1 && a1->ne[0] == a0->ne[0]) {
        alpha = a0; dt = a1;
    } else if (ggml_are_same_shape(a1, add_n) && ggml_nrows(a0) == 1 && a0->ne[0] == a1->ne[0]) {
        alpha = a1; dt = a0;
    } else {
        return false;
    }
    const ggml_tensor * ssm_a = (mul_n->src[0] == sp_n) ? mul_n->src[1] : mul_n->src[0];
    if (!alpha || !dt || !ssm_a ||
        alpha->type != GGML_TYPE_F32 || dt->type != GGML_TYPE_F32 ||
        ssm_a->type != GGML_TYPE_F32 || mul_n->type != GGML_TYPE_F32) {
        return false;
    }
    if (alpha->ne[3] != 1 || !ggml_are_same_shape(alpha, mul_n) ||
        alpha->nb[0] != sizeof(float) || (alpha->nb[1] % sizeof(float)) != 0 || (alpha->nb[2] % sizeof(float)) != 0 ||
        !ggml_is_contiguous(dt) || !ggml_is_contiguous(ssm_a) || !ggml_is_contiguous(mul_n) ||
        ggml_nrows(ssm_a) != 1 || ssm_a->ne[0] != alpha->ne[0]) {
        return false;
    }

    m.alpha    = alpha;
    m.dt       = dt;
    m.ssm_a    = ssm_a;
    m.gate_out = mul_n;
    m.beta     = nullptr;
    m.beta_out = nullptr;
    m.skip     = 2;

    int j = i + 3;
    if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_CLAMP &&
        cgraph->nodes[j]->src[0] == mul_n &&
        !(mul_n->flags & GGML_TENSOR_FLAG_OUTPUT) &&
        ggml_node_get_use_count(cgraph, i + 2) == 1 &&
        cgraph->nodes[j]->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(mul_n, cgraph->nodes[j]) &&
        ggml_is_contiguous(cgraph->nodes[j])) {
        m.has_clamp = true;
        m.clamp_min = ggml_get_op_params_f32(cgraph->nodes[j], 0);
        m.clamp_max = ggml_get_op_params_f32(cgraph->nodes[j], 1);
        m.gate_out  = cgraph->nodes[j];
        m.skip      = 3;
        j++;
    }
    int nv = 0;
    while (nv < 4 && j < cgraph->n_nodes &&
           (cgraph->nodes[j]->op == GGML_OP_VIEW || cgraph->nodes[j]->op == GGML_OP_RESHAPE)) {
        j++;
        nv++;
    }
    if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_UNARY &&
        ggml_get_unary_op(cgraph->nodes[j]) == GGML_UNARY_OP_SIGMOID) {
        ggml_tensor * sig_n = cgraph->nodes[j];
        const ggml_tensor * beta = sig_n->src[0];
        const ggml_tensor * beta_root = (beta && beta->view_src) ? beta->view_src : beta;
        if (beta && beta != mul_n && beta_root != mul_n &&
            beta->type == GGML_TYPE_F32 && sig_n->type == GGML_TYPE_F32 &&
            beta->ne[0] == 1 && beta->ne[1] == alpha->ne[0] &&
            beta->ne[2] == alpha->ne[1] && beta->ne[3] == alpha->ne[2] &&
            ggml_are_same_shape(beta, sig_n) && ggml_is_contiguous(sig_n) &&
            beta->nb[0] == sizeof(float) && (beta->nb[1] % sizeof(float)) == 0 &&
            (beta->nb[2] % sizeof(float)) == 0 && (beta->nb[3] % sizeof(float)) == 0) {
            m.beta     = beta;
            m.beta_out = sig_n;
            m.skip     = j - i;
        }
    }
    return true;
}

static int ggml_sycl_try_fuse_gdn_beta_alpha(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_sycl_gdn_ba_match m;
    if (!ggml_sycl_match_gdn_beta_alpha(cgraph, i, m)) {
        return 0;
    }
    if (ggml_sycl_ranges_overlap(m.gate_out->data, ggml_nbytes(m.gate_out), m.alpha->data, ggml_nbytes(m.alpha)) ||
        ggml_sycl_ranges_overlap(m.gate_out->data, ggml_nbytes(m.gate_out), m.dt->data, ggml_nbytes(m.dt)) ||
        ggml_sycl_ranges_overlap(m.gate_out->data, ggml_nbytes(m.gate_out), m.ssm_a->data, ggml_nbytes(m.ssm_a))) {
        return 0;
    }
    if (m.beta_out) {
        if (ggml_sycl_ranges_overlap(m.beta_out->data, ggml_nbytes(m.beta_out), m.gate_out->data, ggml_nbytes(m.gate_out)) ||
            ggml_sycl_ranges_overlap(m.beta_out->data, ggml_nbytes(m.beta_out), m.alpha->data, ggml_nbytes(m.alpha)) ||
            ggml_sycl_ranges_overlap(m.beta_out->data, ggml_nbytes(m.beta_out), m.dt->data, ggml_nbytes(m.dt)) ||
            ggml_sycl_ranges_overlap(m.beta_out->data, ggml_nbytes(m.beta_out), m.ssm_a->data, ggml_nbytes(m.ssm_a)) ||
            ggml_sycl_ranges_overlap(m.beta_out->data, ggml_nbytes(m.beta_out), m.beta->data, ggml_nbytes(m.beta)) ||
            ggml_sycl_ranges_overlap(m.gate_out->data, ggml_nbytes(m.gate_out), m.beta->data, ggml_nbytes(m.beta))) {
            m.beta     = nullptr;
            m.beta_out = nullptr;
            m.skip     = m.has_clamp ? 3 : 2;
        }
    }
    ggml_sycl_op_gdn_beta_alpha_fused(ctx, m.alpha, m.dt, m.ssm_a, m.gate_out, m.beta, m.beta_out, m.has_clamp, m.clamp_min, m.clamp_max);
    return m.skip;
}

// 4D-1: QSA k_raw zero-pad + SET_ROWS
struct ggml_sycl_qsa_k_raw_match {
    const ggml_tensor * k_raw    = nullptr;
    const ggml_tensor * k_idxs   = nullptr;
    ggml_tensor *       set_rows = nullptr;
    int64_t             pad_ne0  = 0;
    float               pad_val  = 0.0f;
    int                 skip     = 0;
};


// Fused Q8_0 MUL_MAT(ssm_beta_alpha) + ADD(alpha, dt) + SOFTPLUS + MUL(ssm_a) + SIGMOID(beta)
struct ggml_sycl_ssm_ba_mm_match {
    const ggml_tensor * w_ba     = nullptr;
    const ggml_tensor * cur      = nullptr;
    const ggml_tensor * dt       = nullptr;
    const ggml_tensor * ssm_a    = nullptr;
    ggml_tensor *       gate_out = nullptr;
    ggml_tensor *       beta_out = nullptr;
    int                 H        = 0;
    int                 T        = 0;
    int                 alpha_row_off = 0;
    int                 beta_row_off  = 0;
    int                 skip     = 0;
};

static bool ggml_sycl_match_ssm_ba_mm(const ggml_cgraph * cgraph, int i, ggml_sycl_ssm_ba_mm_match & m) {
    static const int fuse_ssm_ba_mm = ggml_sycl_get_env("GGML_SYCL_FUSE_SSM_BA_MM", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_ssm_ba_mm || i + 4 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * mm = cgraph->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT || (mm->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_node_get_use_count(cgraph, i) != 2 || mm->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * w_ba = mm->src[0];
    const ggml_tensor * cur  = mm->src[1];
    if (!w_ba || !cur || w_ba->type != GGML_TYPE_Q8_0 || cur->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(w_ba) || !ggml_is_contiguous(cur) ||
        w_ba->ne[2] != 1 || w_ba->ne[3] != 1 || cur->ne[2] != 1 || cur->ne[3] != 1) {
        return false;
    }
    const int64_t K = w_ba->ne[0];
    const int64_t M = w_ba->ne[1];
    const int64_t T = cur->ne[1];
    static const int ssm_ba_max_t = ggml_sycl_get_env("GGML_SYCL_SSM_BA_MAX_T", 64);
    if ((K % QK8_0) != 0 || cur->ne[0] != K || T < 1 || T > ssm_ba_max_t || (M % 2) != 0 || M < 2 || M > 256) {
        return false;
    }

    int j = i + 1;
    for (int nv = 0; nv < 4 && j < cgraph->n_nodes &&
         (cgraph->nodes[j]->op == GGML_OP_VIEW || cgraph->nodes[j]->op == GGML_OP_RESHAPE); ++nv, ++j) {
        if (cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }
    }
    if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_ADD) {
        return false;
    }
    ggml_sycl_gdn_ba_match bam;
    if (!ggml_sycl_match_gdn_beta_alpha(cgraph, j, bam) || bam.beta_out == nullptr) {
        return false;
    }
    if (bam.alpha->view_src != mm || bam.beta->view_src != mm) {
        return false;
    }
    const int64_t H = bam.alpha->ne[0];
    if (M != 2 * H || bam.alpha->ne[1] * bam.alpha->ne[2] != T ||
        (bam.alpha->view_offs % sizeof(float)) != 0 || (bam.beta->view_offs % sizeof(float)) != 0 ||
        bam.alpha->nb[1] != (size_t) M * sizeof(float) || bam.beta->nb[2] != (size_t) M * sizeof(float) ||
        bam.beta->nb[1] != sizeof(float)) {
        return false;
    }
    const int a_off = (int) (bam.alpha->view_offs / sizeof(float));
    const int b_off = (int) (bam.beta->view_offs / sizeof(float));
    if (!((a_off == 0 && b_off == (int) H) || (b_off == 0 && a_off == (int) H))) {
        return false;
    }

    m.w_ba          = w_ba;
    m.cur           = cur;
    m.dt            = bam.dt;
    m.ssm_a         = bam.ssm_a;
    m.gate_out      = bam.gate_out;
    m.beta_out      = bam.beta_out;
    m.H             = (int) H;
    m.T             = (int) T;
    m.alpha_row_off = a_off;
    m.beta_row_off  = b_off;
    m.skip          = (j + bam.skip) - i;
    return true;
}

static int ggml_sycl_try_fuse_ssm_ba_mm(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_sycl_ssm_ba_mm_match m;
    if (!ggml_sycl_match_ssm_ba_mm(cgraph, i, m)) {
        return 0;
    }
    if (ggml_backend_buffer_is_sycl_split(m.w_ba->buffer)) {
        return 0;
    }
    if (ggml_sycl_ranges_overlap(m.gate_out->data, ggml_nbytes(m.gate_out), m.beta_out->data, ggml_nbytes(m.beta_out)) ||
        ggml_sycl_ranges_overlap(m.gate_out->data, ggml_nbytes(m.gate_out), m.w_ba->data, ggml_nbytes(m.w_ba)) ||
        ggml_sycl_ranges_overlap(m.gate_out->data, ggml_nbytes(m.gate_out), m.cur->data, ggml_nbytes(m.cur)) ||
        ggml_sycl_ranges_overlap(m.gate_out->data, ggml_nbytes(m.gate_out), m.dt->data, ggml_nbytes(m.dt)) ||
        ggml_sycl_ranges_overlap(m.gate_out->data, ggml_nbytes(m.gate_out), m.ssm_a->data, ggml_nbytes(m.ssm_a)) ||
        ggml_sycl_ranges_overlap(m.beta_out->data, ggml_nbytes(m.beta_out), m.w_ba->data, ggml_nbytes(m.w_ba)) ||
        ggml_sycl_ranges_overlap(m.beta_out->data, ggml_nbytes(m.beta_out), m.cur->data, ggml_nbytes(m.cur)) ||
        ggml_sycl_ranges_overlap(m.beta_out->data, ggml_nbytes(m.beta_out), m.dt->data, ggml_nbytes(m.dt)) ||
        ggml_sycl_ranges_overlap(m.beta_out->data, ggml_nbytes(m.beta_out), m.ssm_a->data, ggml_nbytes(m.ssm_a))) {
        return 0;
    }
    const ggml_tensor_extra_gpu * extra = static_cast<const ggml_tensor_extra_gpu *>(m.w_ba->extra);
    const bool reordered = (extra != nullptr && extra->optimized_feature.reorder);
    scope_op_debug_print scope_dbg_print(__func__, m.gate_out, /*num_src=*/4, " : fused q8_0_ssm_beta_alpha");
    ggml_sycl_op_q8_0_mm_gdn_beta_alpha_fused(
        m.w_ba->data, reordered, (const float *) m.cur->data,
        (const float *) m.dt->data, (const float *) m.ssm_a->data,
        (float *) m.gate_out->data, (float *) m.beta_out->data,
        (int) m.w_ba->ne[0], m.H, m.T, m.alpha_row_off, m.beta_row_off,
        ctx.device, ctx.stream());
    return m.skip;
}

static bool ggml_sycl_match_qsa_k_raw_set_rows(const ggml_cgraph * cgraph, int i, ggml_sycl_qsa_k_raw_match & m) {
    static const int fuse_qsa = ggml_sycl_get_env("GGML_SYCL_FUSE_QSA", 15);
    if (!g_ggml_sycl_enable_fusion || !(fuse_qsa & 1) || i + 2 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * fill_n   = cgraph->nodes[i + 0];
    ggml_tensor * concat_n = cgraph->nodes[i + 1];
    if (fill_n->op != GGML_OP_FILL || concat_n->op != GGML_OP_CONCAT ||
        ggml_get_op_params_i32(concat_n, 0) != 0 ||
        (fill_n->flags & GGML_TENSOR_FLAG_OUTPUT) || (concat_n->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_node_get_use_count(cgraph, i + 0) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1) {
        return false;
    }
    if (concat_n->src[1] != fill_n || fill_n->type != GGML_TYPE_F32 || concat_n->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * k_raw = concat_n->src[0];
    if (!k_raw || k_raw->type != GGML_TYPE_F32 || !ggml_is_contiguous(k_raw) ||
        k_raw->ne[2] != 1 || k_raw->ne[3] != 1 || fill_n->ne[2] != 1 || fill_n->ne[3] != 1 ||
        fill_n->ne[1] != k_raw->ne[1]) {
        return false;
    }

    int j = i + 2;
    const ggml_tensor * cur_t = concat_n;
    for (int nv = 0; nv < 4 && j < cgraph->n_nodes &&
         (cgraph->nodes[j]->op == GGML_OP_VIEW || cgraph->nodes[j]->op == GGML_OP_RESHAPE); ++nv, ++j) {
        const ggml_tensor * v = cgraph->nodes[j];
        if (v->src[0] == cur_t || v->view_src == cur_t) {
            if ((v->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, j) != 1) {
                return false;
            }
            cur_t = v;
        }
    }
    if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_SET_ROWS) {
        return false;
    }
    ggml_tensor * sr = cgraph->nodes[j];
    if (sr->src[0] != cur_t || !ggml_is_contiguous(cur_t) ||
        sr->ne[0] != k_raw->ne[0] + fill_n->ne[0] || sr->ne[2] != 1 || sr->ne[3] != 1 ||
        cur_t->ne[0] != sr->ne[0] || cur_t->ne[1] != k_raw->ne[1] || cur_t->ne[2] != 1 || cur_t->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * idxs = sr->src[1];
    if (!idxs || idxs->type != GGML_TYPE_I64 || !ggml_is_contiguous(idxs) ||
        idxs->ne[0] != k_raw->ne[1] || idxs->ne[1] != 1 || idxs->ne[2] != 1 || idxs->ne[3] != 1) {
        return false;
    }
    if (sr->type == GGML_TYPE_Q8_0) {
        if ((k_raw->ne[0] % QK8_0) != 0 || (fill_n->ne[0] % QK8_0) != 0) {
            return false;
        }
    } else if (sr->type != GGML_TYPE_F16 && sr->type != GGML_TYPE_F32) {
        return false;
    }

    m.k_raw    = k_raw;
    m.k_idxs   = idxs;
    m.set_rows = sr;
    m.pad_ne0  = fill_n->ne[0];
    m.pad_val  = ggml_get_op_params_f32(fill_n, 0);
    m.skip     = j - i;
    return true;
}

static int ggml_sycl_try_fuse_qsa_k_raw_set_rows(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_sycl_qsa_k_raw_match m;
    if (!ggml_sycl_match_qsa_k_raw_set_rows(cgraph, i, m)) {
        return 0;
    }
    if (ggml_sycl_ranges_overlap(m.set_rows->data, ggml_nbytes(m.set_rows), m.k_raw->data, ggml_nbytes(m.k_raw)) ||
        ggml_sycl_ranges_overlap(m.set_rows->data, ggml_nbytes(m.set_rows), m.k_idxs->data, ggml_nbytes(m.k_idxs))) {
        return 0;
    }
    ggml_sycl_op_set_rows_zero_pad(ctx, m.k_raw, m.k_idxs, m.set_rows, m.pad_ne0, m.pad_val);
    return m.skip;
}

// 4D-2: QSA kpool mean + RMSNorm + MUL + ROPE [+ SET_ROWS]
struct ggml_sycl_qsa_kpool_match {
    const ggml_tensor * rows_src = nullptr;
    int                 kpool    = 0;
    float               scale    = 1.0f;
    const ggml_tensor * rms_norm = nullptr;
    const ggml_tensor * mul_w    = nullptr;
    ggml_tensor *       rope     = nullptr;
    ggml_tensor *       set_rows = nullptr;
    int                 skip     = 0;
};

static bool ggml_sycl_match_qsa_kpool(const ggml_cgraph * cgraph, int i, ggml_sycl_qsa_kpool_match & m) {
    static const int fuse_qsa = ggml_sycl_get_env("GGML_SYCL_FUSE_QSA", 15);
    if (!g_ggml_sycl_enable_fusion || !(fuse_qsa & 2) || i + 6 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * cont0 = cgraph->nodes[i];
    if (cont0->op != GGML_OP_CONT || (cont0->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_node_get_use_count(cgraph, i) != 1 || cont0->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * slice0 = cont0->src[0];
    if (!slice0 || slice0->op != GGML_OP_VIEW || !slice0->view_src || slice0->view_offs != 0) {
        return false;
    }
    const ggml_tensor * rows = slice0->view_src;
    if (rows->type != GGML_TYPE_F32 || !ggml_is_contiguous(rows) || rows->ne[3] != 1) {
        return false;
    }
    const int64_t D     = rows->ne[0];
    const int64_t kpool = rows->ne[1];
    const int64_t n_new = rows->ne[2];
    if (D <= 0 || D > 512 || (D % 2) != 0 || kpool < 2 || kpool > 16 || n_new <= 0) {
        return false;
    }
    if (slice0->ne[0] != D || slice0->ne[1] != n_new || slice0->ne[2] != 1 || slice0->ne[3] != 1 ||
        slice0->nb[0] != sizeof(float) || slice0->nb[1] != rows->nb[2]) {
        return false;
    }

    int j = i + 1;
    const ggml_tensor * acc = cont0;
    for (int64_t k = 1; k < kpool; ++k) {
        if (j + 1 >= cgraph->n_nodes) {
            return false;
        }
        const ggml_tensor * vk = cgraph->nodes[j];
        const ggml_tensor * ak = cgraph->nodes[j + 1];
        if (vk->op != GGML_OP_VIEW || ak->op != GGML_OP_ADD ||
            (vk->flags & GGML_TENSOR_FLAG_OUTPUT) || (ak->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_node_get_use_count(cgraph, j) != 1 || ggml_node_get_use_count(cgraph, j + 1) != 1) {
            return false;
        }
        if (vk->view_src != rows || vk->view_offs != (size_t) k * rows->nb[1] ||
            vk->ne[0] != D || vk->ne[1] != n_new || vk->ne[2] != 1 || vk->ne[3] != 1 ||
            vk->nb[0] != sizeof(float) || vk->nb[1] != rows->nb[2]) {
            return false;
        }
        if (!((ak->src[0] == acc && ak->src[1] == vk) || (ak->src[1] == acc && ak->src[0] == vk))) {
            return false;
        }
        acc = ak;
        j += 2;
    }

    if (j + 4 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * sc_n  = cgraph->nodes[j + 0];
    const ggml_tensor * rms_n = cgraph->nodes[j + 1];
    const ggml_tensor * mul_n = cgraph->nodes[j + 2];
    if (sc_n->op != GGML_OP_SCALE || rms_n->op != GGML_OP_RMS_NORM || mul_n->op != GGML_OP_MUL ||
        sc_n->src[0] != acc || rms_n->src[0] != sc_n ||
        (mul_n->src[0] != rms_n && mul_n->src[1] != rms_n) ||
        ggml_get_op_params_f32(sc_n, 1) != 0.0f) {
        return false;
    }
    if ((sc_n->flags & GGML_TENSOR_FLAG_OUTPUT) || (rms_n->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        (mul_n->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_node_get_use_count(cgraph, j + 0) != 1 ||
        ggml_node_get_use_count(cgraph, j + 1) != 1 ||
        ggml_node_get_use_count(cgraph, j + 2) != 1) {
        return false;
    }
    const ggml_tensor * w = (mul_n->src[0] == rms_n) ? mul_n->src[1] : mul_n->src[0];
    if (!w || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || w->ne[0] != D || ggml_nrows(w) != 1) {
        return false;
    }

    j += 3;
    const ggml_tensor * cur_t = mul_n;
    for (int nv = 0; nv < 2 && j < cgraph->n_nodes &&
         (cgraph->nodes[j]->op == GGML_OP_RESHAPE || cgraph->nodes[j]->op == GGML_OP_VIEW); ++nv, ++j) {
        const ggml_tensor * v = cgraph->nodes[j];
        if ((v->src[0] != cur_t && v->view_src != cur_t) ||
            (v->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, j) != 1) {
            return false;
        }
        cur_t = v;
    }
    if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_ROPE) {
        return false;
    }
    ggml_tensor * rope_n = cgraph->nodes[j];
    if (rope_n->src[0] != cur_t || rope_n->type != GGML_TYPE_F32 || !ggml_is_contiguous(rope_n) ||
        rope_n->ne[0] != D || rope_n->ne[1] != 1 || rope_n->ne[2] != n_new || rope_n->ne[3] != 1) {
        return false;
    }
    const int rope_mode = ((const int32_t *) rope_n->op_params)[2];
    if (rope_mode != GGML_ROPE_TYPE_NORMAL && rope_mode != GGML_ROPE_TYPE_NEOX &&
        rope_mode != GGML_ROPE_TYPE_MROPE && rope_mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }
    if (!rope_n->src[1] || rope_n->src[1]->type != GGML_TYPE_I32 ||
        (rope_n->src[2] && rope_n->src[2]->type != GGML_TYPE_F32)) {
        return false;
    }

    const ggml_tensor * rows_base = (rows->op == GGML_OP_RESHAPE && rows->src[0] && ggml_is_contiguous(rows->src[0]))
        ? rows->src[0] : rows;

    m.rows_src = rows_base;
    m.kpool    = (int) kpool;
    m.scale    = ggml_get_op_params_f32(sc_n, 0);
    m.rms_norm = rms_n;
    m.mul_w    = w;
    m.rope     = rope_n;
    m.set_rows = nullptr;
    m.skip     = j - i;

    if (!(rope_n->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cgraph, j) == 1) {
        int k_idx = j + 1;
        const ggml_tensor * r_cur = rope_n;
        bool views_ok = true;
        for (int nv = 0; nv < 4 && k_idx < cgraph->n_nodes &&
             (cgraph->nodes[k_idx]->op == GGML_OP_RESHAPE || cgraph->nodes[k_idx]->op == GGML_OP_VIEW); ++nv, ++k_idx) {
            const ggml_tensor * v = cgraph->nodes[k_idx];
            if (v->src[0] == r_cur || v->view_src == r_cur) {
                if ((v->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, k_idx) != 1) {
                    views_ok = false;
                    break;
                }
                r_cur = v;
            }
        }
        if (views_ok && k_idx < cgraph->n_nodes && cgraph->nodes[k_idx]->op == GGML_OP_SET_ROWS) {
            ggml_tensor * sr = cgraph->nodes[k_idx];
            const ggml_tensor * idxs = sr->src[1];
            const bool type_ok = (sr->type == GGML_TYPE_Q8_0 && (D % QK8_0) == 0) ||
                                 sr->type == GGML_TYPE_F16 || sr->type == GGML_TYPE_F32;
            if (type_ok && sr->src[0] == r_cur && sr->ne[0] == D && sr->ne[2] == 1 && sr->ne[3] == 1 &&
                idxs && idxs->type == GGML_TYPE_I64 && ggml_is_contiguous(idxs) &&
                idxs->ne[0] == n_new && idxs->ne[1] == 1 && idxs->ne[2] == 1 && idxs->ne[3] == 1) {
                m.set_rows = sr;
                m.skip     = k_idx - i;
            }
        }
    }
    return true;
}

static int ggml_sycl_try_fuse_qsa_kpool(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_sycl_qsa_kpool_match m;
    if (!ggml_sycl_match_qsa_kpool(cgraph, i, m)) {
        return 0;
    }
    ggml_tensor * out = m.set_rows ? m.set_rows : m.rope;
    if (ggml_sycl_ranges_overlap(out->data, ggml_nbytes(out), m.rows_src->data, ggml_nbytes(m.rows_src)) ||
        ggml_sycl_ranges_overlap(out->data, ggml_nbytes(out), m.mul_w->data, ggml_nbytes(m.mul_w)) ||
        ggml_sycl_ranges_overlap(out->data, ggml_nbytes(out), m.rope->src[1]->data, ggml_nbytes(m.rope->src[1])) ||
        (m.rope->src[2] && ggml_sycl_ranges_overlap(out->data, ggml_nbytes(out), m.rope->src[2]->data, ggml_nbytes(m.rope->src[2]))) ||
        (m.set_rows && ggml_sycl_ranges_overlap(out->data, ggml_nbytes(out), m.set_rows->src[1]->data, ggml_nbytes(m.set_rows->src[1])))) {
        return 0;
    }
    ggml_sycl_op_qsa_kpool_fuse(ctx, m.rows_src, m.kpool, m.scale, m.rms_norm, m.mul_w, m.rope, m.set_rows);
    return m.skip;
}

// 4D-4: CONT(strided 3D/4D view) -> UNARY(SIGMOID|SILU) -> MUL(other, unary)
struct ggml_sycl_cont_unary_mul_match {
    const ggml_tensor * strided_src = nullptr;
    const ggml_tensor * other_src   = nullptr;
    ggml_tensor *       dst         = nullptr;
    ggml_unary_op       uop         = GGML_UNARY_OP_SIGMOID;
};

static bool ggml_sycl_match_cont_unary_mul(const ggml_cgraph * cgraph, int i, ggml_sycl_cont_unary_mul_match & m) {
    static const int fuse_qsa = ggml_sycl_get_env("GGML_SYCL_FUSE_QSA", 15);
    if (!g_ggml_sycl_enable_fusion || !(fuse_qsa & 8) || i + 2 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * cont_n = cgraph->nodes[i + 0];
    const ggml_tensor * un_n   = cgraph->nodes[i + 1];
    ggml_tensor *       mul_n  = cgraph->nodes[i + 2];
    if (cont_n->op != GGML_OP_CONT || un_n->op != GGML_OP_UNARY || mul_n->op != GGML_OP_MUL) {
        return false;
    }
    const ggml_unary_op uop = ggml_get_unary_op(un_n);
    if (uop != GGML_UNARY_OP_SIGMOID && uop != GGML_UNARY_OP_SILU) {
        return false;
    }
    if ((cont_n->flags & GGML_TENSOR_FLAG_OUTPUT) || (un_n->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_node_get_use_count(cgraph, i + 0) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1) {
        return false;
    }
    if (un_n->src[0] != cont_n || (mul_n->src[0] != un_n && mul_n->src[1] != un_n)) {
        return false;
    }
    const ggml_tensor * ssrc  = cont_n->src[0];
    const ggml_tensor * other = (mul_n->src[0] == un_n) ? mul_n->src[1] : mul_n->src[0];
    if (!ssrc || !other ||
        ssrc->type != GGML_TYPE_F32 || cont_n->type != GGML_TYPE_F32 ||
        other->type != GGML_TYPE_F32 || mul_n->type != GGML_TYPE_F32) {
        return false;
    }
    if (ssrc->nb[0] != sizeof(float) || (ssrc->nb[1] % sizeof(float)) != 0 ||
        (ssrc->nb[2] % sizeof(float)) != 0 || (ssrc->nb[3] % sizeof(float)) != 0 ||
        !ggml_is_contiguous(other) || !ggml_is_contiguous(mul_n) ||
        !ggml_are_same_shape(other, mul_n) || !ggml_are_same_shape(cont_n, mul_n) ||
        ggml_nelements(ssrc) != ggml_nelements(mul_n)) {
        return false;
    }
    m.strided_src = ssrc;
    m.other_src   = other;
    m.dst         = mul_n;
    m.uop         = uop;
    return true;
}


// Fused DFlash2 dynamic grouped causal 1D conv (build_dflash2_conv):
// Replaces CONT + REPEAT + ADD(base) + n_taps * (PAD + CONT + MUL + ADD) with 1 SYCL kernel.
static int ggml_sycl_try_fuse_dflash2_conv(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const int fuse_df2_conv = ggml_sycl_get_env("GGML_SYCL_FUSE_DFLASH2_CONV", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_df2_conv || i + 4 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * c_cont = cgraph->nodes[i];
    if (c_cont->op != GGML_OP_CONT || c_cont->type != GGML_TYPE_F32 ||
        (c_cont->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, i) != 1) {
        return 0;
    }
    const ggml_tensor * coeffs_side = c_cont->src[0];
    if (!coeffs_side || coeffs_side->type != GGML_TYPE_F32 || coeffs_side->ne[3] != 1) {
        return 0;
    }
    const int64_t n_groups = coeffs_side->ne[0];
    const int64_t K        = coeffs_side->ne[1];
    const int64_t n_tokens = coeffs_side->ne[2];
    if (n_groups < 1 || K < 1 || K > 8 || n_tokens < 1 ||
        coeffs_side->nb[0] != sizeof(float) ||
        coeffs_side->nb[1] != (size_t) n_groups * sizeof(float) ||
        (coeffs_side->nb[2] % sizeof(float)) != 0) {
        return 0;
    }
    const int64_t dyn_tok_stride = (int64_t) (coeffs_side->nb[2] / sizeof(float));

    auto unwrap_zero_view = [](const ggml_tensor * t, const ggml_tensor * target) -> bool {
        for (int depth = 0; depth < 4 && t != nullptr; ++depth) {
            if (t == target) {
                return true;
            }
            if ((t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->view_offs == 0) {
                t = t->view_src ? t->view_src : t->src[0];
            } else {
                break;
            }
        }
        return false;
    };

    int j = i + 1;
    // Skip zero-cost RESHAPE/VIEW to REPEAT
    while (j < cgraph->n_nodes && (cgraph->nodes[j]->op == GGML_OP_RESHAPE || cgraph->nodes[j]->op == GGML_OP_VIEW)) {
        if (cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_OUTPUT) return 0;
        ++j;
    }
    if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_REPEAT) {
        return 0;
    }
    const ggml_tensor * c_rep = cgraph->nodes[j];
    if (c_rep->type != GGML_TYPE_F32 || (c_rep->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_node_get_use_count(cgraph, j) != 1 ||
        !unwrap_zero_view(c_rep->src[0], c_cont) ||
        c_rep->src[0]->ne[0] != 1 || c_rep->src[0]->ne[1] != n_groups ||
        c_rep->src[0]->ne[2] != K || c_rep->src[0]->ne[3] != n_tokens ||
        c_rep->ne[1] != n_groups || c_rep->ne[2] != K || c_rep->ne[3] != n_tokens ||
        c_rep->ne[0] < 1) {
        return 0;
    }
    const int64_t group_size = c_rep->ne[0];
    const int64_t D = group_size * n_groups;
    ++j;

    // Skip base_side VIEW/RESHAPE to ADD(weight_all)
    while (j < cgraph->n_nodes && (cgraph->nodes[j]->op == GGML_OP_RESHAPE || cgraph->nodes[j]->op == GGML_OP_VIEW)) {
        if (cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_OUTPUT) return 0;
        ++j;
    }
    if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_ADD) {
        return 0;
    }
    const int idx_weight_all = j;
    const ggml_tensor * weight_all = cgraph->nodes[j];
    if (weight_all->type != GGML_TYPE_F32 || (weight_all->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        weight_all->src[0] != c_rep) {
        return 0;
    }
    const ggml_tensor * base_side = weight_all->src[1];
    if (!base_side || base_side->type != GGML_TYPE_F32 || !ggml_is_contiguous(base_side) ||
        base_side->ne[0] != group_size || base_side->ne[1] != n_groups ||
        base_side->ne[2] != K || base_side->ne[3] != 1) {
        return 0;
    }
    ++j;

    // Tap 0: skip VIEW/RESHAPE to CONT(weight_all tap=0)
    while (j < cgraph->n_nodes && (cgraph->nodes[j]->op == GGML_OP_RESHAPE || cgraph->nodes[j]->op == GGML_OP_VIEW)) {
        if (cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_OUTPUT) return 0;
        ++j;
    }
    if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_CONT) {
        return 0;
    }
    const ggml_tensor * t0_cont = cgraph->nodes[j];
    if (t0_cont->type != GGML_TYPE_F32 || (t0_cont->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_node_get_use_count(cgraph, j) != 1) {
        return 0;
    }
    const ggml_tensor * w0_view = t0_cont->src[0];
    if (!w0_view || w0_view->view_src != weight_all || w0_view->view_offs != 0 ||
        w0_view->ne[0] != group_size || w0_view->ne[1] != n_groups ||
        w0_view->ne[2] != 1 || w0_view->ne[3] != n_tokens ||
        w0_view->nb[1] != weight_all->nb[1] || w0_view->nb[3] != weight_all->nb[3]) {
        return 0;
    }
    ++j;

    while (j < cgraph->n_nodes && (cgraph->nodes[j]->op == GGML_OP_RESHAPE || cgraph->nodes[j]->op == GGML_OP_VIEW)) {
        if (cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_OUTPUT) return 0;
        ++j;
    }
    if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_MUL) {
        return 0;
    }
    int idx_result = j;
    ggml_tensor * result = cgraph->nodes[j];
    if (result->type != GGML_TYPE_F32 || !ggml_is_contiguous(result) ||
        result->ne[0] != D || result->ne[1] != n_tokens || result->ne[2] != 1 || result->ne[3] != 1) {
        return 0;
    }
    const ggml_tensor * v0 = nullptr;
    if (unwrap_zero_view(result->src[0], t0_cont)) {
        v0 = result->src[1];
    } else if (unwrap_zero_view(result->src[1], t0_cont)) {
        v0 = result->src[0];
    } else {
        return 0;
    }
    if (!v0 || v0->type != GGML_TYPE_F32 || !ggml_is_contiguous(v0) ||
        v0->ne[0] != D || v0->ne[1] != n_tokens || v0->ne[2] != 1 || v0->ne[3] != 1) {
        return 0;
    }
    const float * hid_ptr = (const float *) v0->data;
    const ggml_tensor * hid_buf_t = v0;
    ++j;

    int n_taps = 1;
    int64_t block_size = 1;
    // Match tap = 1 .. K-1
    for (int tap = 1; tap < K; ++tap) {
        if ((result->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, idx_result) != 1) {
            break;
        }
        int k = j;
        const ggml_tensor * tk_pad  = nullptr;
        const ggml_tensor * tk_cont = nullptr;
        int idx_pad = -1, idx_cont = -1;
        bool ok = true;
        while (k < cgraph->n_nodes && (!tk_pad || !tk_cont)) {
            const ggml_tensor * nd = cgraph->nodes[k];
            if (nd->op == GGML_OP_RESHAPE || nd->op == GGML_OP_VIEW) {
                if (nd->flags & GGML_TENSOR_FLAG_OUTPUT) { ok = false; break; }
                ++k;
                continue;
            }
            if (nd->op == GGML_OP_PAD && !tk_pad) {
                if (nd->type != GGML_TYPE_F32 || (nd->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                    ggml_node_get_use_count(cgraph, k) != 1) { ok = false; break; }
                const int32_t * pp = (const int32_t *) nd->op_params;
                if (pp[0] != 0 || pp[1] != 0 || pp[2] != tap || pp[3] != 0 ||
                    pp[4] != 0 || pp[5] != 0 || pp[6] != 0 || pp[7] != 0) { ok = false; break; }
                const ggml_tensor * psrc = nd->src[0];
                if (!psrc || psrc->type != GGML_TYPE_F32 || psrc->data != (const void *) hid_ptr ||
                    psrc->ne[0] != D || psrc->ne[1] < 1 || psrc->ne[2] < 1 || psrc->ne[3] != 1) { ok = false; break; }
                const int64_t bs = psrc->ne[1] + tap;
                const int64_t nb = psrc->ne[2];
                if (bs * nb != n_tokens ||
                    psrc->nb[0] != sizeof(float) ||
                    psrc->nb[1] != (size_t) D * sizeof(float) ||
                    psrc->nb[2] != (size_t) bs * D * sizeof(float)) { ok = false; break; }
                if (n_taps > 1 && bs != block_size) { ok = false; break; }
                block_size = bs;
                tk_pad = nd;
                idx_pad = k;
                ++k;
                continue;
            }
            if (nd->op == GGML_OP_CONT && !tk_cont) {
                if (nd->type != GGML_TYPE_F32 || (nd->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                    ggml_node_get_use_count(cgraph, k) != 1) { ok = false; break; }
                const ggml_tensor * wv = nd->src[0];
                if (!wv || wv->view_src != weight_all ||
                    wv->view_offs != (size_t) tap * weight_all->nb[2] ||
                    wv->ne[0] != group_size || wv->ne[1] != n_groups ||
                    wv->ne[2] != 1 || wv->ne[3] != n_tokens ||
                    wv->nb[1] != weight_all->nb[1] || wv->nb[3] != weight_all->nb[3]) { ok = false; break; }
                tk_cont = nd;
                idx_cont = k;
                ++k;
                continue;
            }
            ok = false;
            break;
        }
        if (!ok || !tk_pad || !tk_cont) {
            break;
        }
        (void) idx_pad; (void) idx_cont;
        while (k < cgraph->n_nodes && (cgraph->nodes[k]->op == GGML_OP_RESHAPE || cgraph->nodes[k]->op == GGML_OP_VIEW)) {
            if (cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_OUTPUT) { ok = false; break; }
            ++k;
        }
        if (!ok || k >= cgraph->n_nodes || cgraph->nodes[k]->op != GGML_OP_MUL) {
            break;
        }
        const ggml_tensor * tk_mul = cgraph->nodes[k];
        const bool tk_ok = (unwrap_zero_view(tk_mul->src[0], tk_cont) && unwrap_zero_view(tk_mul->src[1], tk_pad)) ||
                           (unwrap_zero_view(tk_mul->src[1], tk_cont) && unwrap_zero_view(tk_mul->src[0], tk_pad));
        if (tk_mul->type != GGML_TYPE_F32 || (tk_mul->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_node_get_use_count(cgraph, k) != 1 || !tk_ok) {
            break;
        }
        ++k;
        if (k >= cgraph->n_nodes || cgraph->nodes[k]->op != GGML_OP_ADD) {
            break;
        }
        ggml_tensor * tk_add = cgraph->nodes[k];
        if (tk_add->type != GGML_TYPE_F32 || !ggml_is_contiguous(tk_add) ||
            tk_add->ne[0] != D || tk_add->ne[1] != n_tokens || tk_add->ne[2] != 1 || tk_add->ne[3] != 1 ||
            tk_add->src[0] != result || tk_add->src[1] != tk_mul) {
            break;
        }
        result = tk_add;
        idx_result = k;
        n_taps = tap + 1;
        j = k + 1;
    }

    if (ggml_node_get_use_count(cgraph, idx_weight_all) != n_taps) {
        return 0;
    }

    // Optional trailing residual ADD(result, res) (e.g. attn_conv_out + inpSA, ffn_conv_out + inpFF)
    const float * res_ptr = nullptr;
    if (!(result->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cgraph, idx_result) == 1 &&
        idx_result + 1 < cgraph->n_nodes && cgraph->nodes[idx_result + 1]->op == GGML_OP_ADD) {
        ggml_tensor * add_res = cgraph->nodes[idx_result + 1];
        const ggml_tensor * other = (add_res->src[0] == result) ? add_res->src[1]
                                  : (add_res->src[1] == result) ? add_res->src[0] : nullptr;
        if (other && add_res->type == GGML_TYPE_F32 && other->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(add_res) && ggml_is_contiguous(other) &&
            add_res->ne[0] == D && add_res->ne[1] == n_tokens && add_res->ne[2] == 1 && add_res->ne[3] == 1 &&
            other->ne[0] == D && other->ne[1] == n_tokens && other->ne[2] == 1 && other->ne[3] == 1) {
            const size_t hid_bytes_chk = (size_t) n_tokens * D * sizeof(float);
            const size_t dyn_bytes_chk = ((size_t) (n_tokens - 1) * dyn_tok_stride + (size_t) n_taps * n_groups) * sizeof(float);
            const size_t base_bytes_chk = (size_t) n_taps * D * sizeof(float);
            // Allow in-place add_res->data == other->data (each thread reads other[idx] and writes dst[idx] once)
            if (!ggml_sycl_ranges_overlap(add_res->data, ggml_nbytes(add_res), hid_ptr, hid_bytes_chk) &&
                !ggml_sycl_ranges_overlap(add_res->data, ggml_nbytes(add_res), coeffs_side->data, dyn_bytes_chk) &&
                !ggml_sycl_ranges_overlap(add_res->data, ggml_nbytes(add_res), base_side->data, base_bytes_chk) &&
                (add_res->data == other->data || !ggml_sycl_ranges_overlap(add_res->data, ggml_nbytes(add_res), other->data, ggml_nbytes(other)))) {
                res_ptr = (const float *) other->data;
                result = add_res;
                idx_result = idx_result + 1;
            }
        }
    }

    const size_t hid_bytes = (size_t) n_tokens * D * sizeof(float);
    const size_t dyn_bytes = ((size_t) (n_tokens - 1) * dyn_tok_stride + (size_t) n_taps * n_groups) * sizeof(float);
    const size_t base_bytes = (size_t) n_taps * D * sizeof(float);
    if (ggml_sycl_ranges_overlap(result->data, ggml_nbytes(result), hid_ptr, hid_bytes) ||
        ggml_sycl_ranges_overlap(result->data, ggml_nbytes(result), coeffs_side->data, dyn_bytes) ||
        ggml_sycl_ranges_overlap(result->data, ggml_nbytes(result), base_side->data, base_bytes)) {
        return 0;
    }
    (void) hid_buf_t;

    scope_op_debug_print scope_dbg_print(__func__, result, /*num_src=*/3, res_ptr ? " : fused dflash2_conv_add" : " : fused dflash2_conv");
    ggml_sycl_op_dflash2_conv_fused(
        ctx,
        hid_ptr,
        (const float *) coeffs_side->data,
        (const float *) base_side->data,
        res_ptr,
        (float *) result->data,
        (int) D, (int) group_size, (int) n_groups,
        n_taps, (int) block_size, (int) n_tokens, (int) dyn_tok_stride);
    return idx_result - i;
}

static int ggml_sycl_try_fuse_cont_unary_mul(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_sycl_cont_unary_mul_match m;
    if (!ggml_sycl_match_cont_unary_mul(cgraph, i, m)) {
        return 0;
    }
    if (ggml_sycl_ranges_overlap(m.dst->data, ggml_nbytes(m.dst), m.strided_src->data, ggml_nbytes(m.strided_src)) ||
        (m.dst->data != m.other_src->data &&
         ggml_sycl_ranges_overlap(m.dst->data, ggml_nbytes(m.dst), m.other_src->data, ggml_nbytes(m.other_src)))) {
        return 0;
    }
    ggml_sycl_op_strided_unary_mul_fused(ctx, m.strided_src, m.other_src, m.dst, m.uop);
    return 2;
}

// Batch two consecutive identical {RMS_NORM, SCALE} pairs (e.g. GDN build_gdn_l2_norm on q_conv & k_conv)
struct ggml_sycl_rms_norm_scale_pair_match {
    ggml_tensor * rms0   = nullptr;
    ggml_tensor * scale0 = nullptr;
    ggml_tensor * rms1   = nullptr;
    ggml_tensor * scale1 = nullptr;
    int           skip   = 0;
};

static bool ggml_sycl_match_rms_norm_scale_pair(const ggml_cgraph * cgraph, int i, ggml_sycl_rms_norm_scale_pair_match & m) {
    static const int fuse_gdn_norm = ggml_sycl_get_env("GGML_SYCL_FUSE_GDN_NORM", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_gdn_norm || i + 3 >= cgraph->n_nodes) {
        return false;
    }
    if (!ggml_sycl_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        return false;
    }
    int j = i + 2;
    int nv = 0;
    while (nv < 3 && j < cgraph->n_nodes &&
           (cgraph->nodes[j]->op == GGML_OP_VIEW || cgraph->nodes[j]->op == GGML_OP_RESHAPE)) {
        j++;
        nv++;
    }
    if (j + 1 >= cgraph->n_nodes ||
        !ggml_sycl_can_fuse(cgraph, j, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        return false;
    }
    ggml_tensor * rms0   = cgraph->nodes[i + 0];
    ggml_tensor * scale0 = cgraph->nodes[i + 1];
    ggml_tensor * rms1   = cgraph->nodes[j + 0];
    ggml_tensor * scale1 = cgraph->nodes[j + 1];
    const ggml_tensor * x0 = rms0->src[0];
    const ggml_tensor * x1 = rms1->src[0];
    const ggml_tensor * x1_root = (x1 && x1->view_src) ? x1->view_src : x1;
    if (!x0 || !x1 || x1 == scale0 || x1 == rms0 || x1_root == scale0 || x1_root == rms0 ||
        x0->type != GGML_TYPE_F32 || x1->type != GGML_TYPE_F32 ||
        scale0->type != GGML_TYPE_F32 || scale1->type != GGML_TYPE_F32 ||
        x0->ne[0] >= 1024 ||
        !ggml_are_same_shape(x0, x1) || !ggml_are_same_shape(scale0, scale1) ||
        !ggml_are_same_shape(x0, scale0)) {
        return false;
    }
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (x0->nb[d] != x1->nb[d] || scale0->nb[d] != scale1->nb[d] ||
            (x0->nb[d] % sizeof(float)) != 0 || (scale0->nb[d] % sizeof(float)) != 0) {
            return false;
        }
    }
    float eps0 = 0.0f, eps1 = 0.0f, sc0 = 1.0f, sc1 = 1.0f, b0 = 0.0f, b1 = 0.0f;
    memcpy(&eps0, rms0->op_params, sizeof(float));
    memcpy(&eps1, rms1->op_params, sizeof(float));
    memcpy(&sc0,  scale0->op_params, sizeof(float));
    memcpy(&sc1,  scale1->op_params, sizeof(float));
    memcpy(&b0,   (const float *) scale0->op_params + 1, sizeof(float));
    memcpy(&b1,   (const float *) scale1->op_params + 1, sizeof(float));
    if (eps0 != eps1 || sc0 != sc1 || b0 != 0.0f || b1 != 0.0f) {
        return false;
    }
    m.rms0   = rms0;
    m.scale0 = scale0;
    m.rms1   = rms1;
    m.scale1 = scale1;
    m.skip   = (j + 1) - i;
    return true;
}

static int ggml_sycl_try_fuse_rms_norm_scale_pair(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_sycl_rms_norm_scale_pair_match m;
    if (!ggml_sycl_match_rms_norm_scale_pair(cgraph, i, m)) {
        return 0;
    }
    const ggml_tensor * x0 = m.rms0->src[0];
    const ggml_tensor * x1 = m.rms1->src[0];
    if (ggml_sycl_ranges_overlap(m.scale0->data, ggml_nbytes(m.scale0), m.scale1->data, ggml_nbytes(m.scale1)) ||
        ggml_sycl_ranges_overlap(m.scale0->data, ggml_nbytes(m.scale0), x1->data, ggml_nbytes(x1)) ||
        ggml_sycl_ranges_overlap(m.scale1->data, ggml_nbytes(m.scale1), x0->data, ggml_nbytes(x0)) ||
        (m.scale0->data != x0->data && ggml_sycl_ranges_overlap(m.scale0->data, ggml_nbytes(m.scale0), x0->data, ggml_nbytes(x0))) ||
        (m.scale1->data != x1->data && ggml_sycl_ranges_overlap(m.scale1->data, ggml_nbytes(m.scale1), x1->data, ggml_nbytes(x1)))) {
        return 0;
    }
    ggml_sycl_op_rms_norm_scale_pair_fused(ctx, m.rms0, m.scale0, m.rms1, m.scale1);
    return m.skip;
}


struct ggml_sycl_mmid_wsum_match {
    ggml_tensor *                mmid = nullptr;
    ggml_sycl_moe_weighted_sum_match wm;
    int                          skip = 0;
};

static bool ggml_sycl_match_mul_mat_id_wsum(const ggml_cgraph * cgraph, int i, ggml_sycl_mmid_wsum_match & m) {
    static const int fuse_wsum = ggml_sycl_get_env("GGML_SYCL_FUSE_MMID_WSUM", 1);
    static const int moe_esimd = ggml_sycl_get_env("GGML_SYCL_MOE_ESIMD", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_wsum || !moe_esimd || !g_ggml_sycl_enable_esimd || i + 2 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * mmid = cgraph->nodes[i];
    if (mmid->op != GGML_OP_MUL_MAT_ID || (mmid->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        (mmid->src[0]->type != GGML_TYPE_Q8_0 && mmid->src[0]->type != GGML_TYPE_MXFP4) ||
        !ggml_sycl_mul_mat_id_should_use_mmvq(mmid) ||
        ggml_node_get_use_count(cgraph, i) != 1) {
        return false;
    }
    if (!ggml_sycl_match_moe_weighted_sum(cgraph, i + 1, m.wm)) {
        return false;
    }
    if (m.wm.experts != mmid) {
        return false;
    }
    if (m.wm.weights != nullptr && (m.wm.weights->type != GGML_TYPE_F32 || m.wm.weights->nb[0] != sizeof(float))) {
        return false;
    }
    if (m.wm.dst->type != GGML_TYPE_F32 || m.wm.dst->nb[0] != sizeof(float)) {
        return false;
    }
    m.mmid = mmid;
    m.skip = 1 + m.wm.skip;
    return true;
}

static int ggml_sycl_try_fuse_mul_mat_id_wsum(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_sycl_mmid_wsum_match m;
    if (!ggml_sycl_match_mul_mat_id_wsum(cgraph, i, m)) {
        return 0;
    }
    const ggml_tensor * src0    = m.mmid->src[0];
    const ggml_tensor * src1    = m.mmid->src[1];
    const ggml_tensor * ids     = m.mmid->src[2];
    const ggml_tensor * weights = m.wm.weights;
    ggml_tensor *       dst     = m.wm.dst;

    if (ggml_backend_buffer_is_sycl_split(src0->buffer)) {
        return 0;
    }
    if (ggml_sycl_ranges_overlap(dst->data, ggml_nbytes(dst), src1->data, ggml_nbytes(src1)) ||
        ggml_sycl_ranges_overlap(dst->data, ggml_nbytes(dst), ids->data, ggml_nbytes(ids)) ||
        (weights && ggml_sycl_ranges_overlap(dst->data, ggml_nbytes(dst), weights->data, ggml_nbytes(weights)))) {
        return 0;
    }

    opt_for_reorder_id(&ctx, src0);
    const ggml_tensor_extra_gpu * src0_extra = static_cast<const ggml_tensor_extra_gpu *>(src0->extra);
    if (!src0_extra || !src0_extra->optimized_feature.reorder) {
        return 0;
    }

    const int64_t ne10           = src1->ne[0];
    const int64_t ne11           = src1->ne[1];
    const int     n_tokens       = (int) src1->ne[2];
    const int     n_experts_used = (int) ids->ne[0];
    const int     nrows          = (int) src0->ne[1];
    const size_t  src1_f32_stride = (ne11 == 1) ? 0 : src1->nb[1];
    const size_t  w_row_stride    = weights ? weights->nb[1] : 0;
    const size_t  w_tok_stride    = (weights && weights->ne[2] > 1) ? weights->nb[2] : 0;
    const ggml_sycl_scale_args scale = ggml_sycl_make_mul_mat_id_scale_args(m.mmid);

    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2,
        src0->type == GGML_TYPE_MXFP4 ? " : fused mul_mat_id_mxfp4 + moe_wsum" : " : fused mul_mat_id_q8_0 + moe_wsum");
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const bool ok = (src0->type == GGML_TYPE_MXFP4)
        ? ggml_sycl_dequantize_mul_mat_vec_mxfp4_id_wsum_reorder_esimd(
            src0->data, (const float *) src1->data, (const int32_t *) ids->data,
            weights ? (const float *) weights->data : nullptr, (float *) dst->data,
            (int) ne10, nrows, n_experts_used, n_tokens,
            src0->nb[2], ids->nb[1], w_row_stride, w_tok_stride,
            dst->nb[1], src1_f32_stride, src1->nb[2], ctx.stream(), scale)
        : ggml_sycl_dequantize_mul_mat_vec_q8_0_id_wsum_reorder_esimd(
            src0->data, (const float *) src1->data, (const int32_t *) ids->data,
            weights ? (const float *) weights->data : nullptr, (float *) dst->data,
            (int) ne10, nrows, n_experts_used, n_tokens,
            src0->nb[2], ids->nb[1], w_row_stride, w_tok_stride,
            dst->nb[1], src1_f32_stride, src1->nb[2], ctx.stream(), scale);
    if (!ok) {
        return 0;
    }
    return m.skip;
}

// Fuses MUL_MAT_ID(MXFP4) -> SCALE(s0) -> TANH -> SCALE(s1) -> RELU -> SQR into 1 ESIMD kernel.
static int ggml_sycl_try_fuse_mmid_relu_clamp_sqr(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const int fuse_rc = ggml_sycl_get_env("GGML_SYCL_FUSE_RELU_CLAMP_SQR", 1);
    static const int moe_esimd = ggml_sycl_get_env("GGML_SYCL_MOE_ESIMD", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_rc || !moe_esimd || !g_ggml_sycl_enable_esimd || i + 5 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor *       mmid = cgraph->nodes[i + 0];
    const ggml_tensor * s0   = cgraph->nodes[i + 1];
    const ggml_tensor * t0   = cgraph->nodes[i + 2];
    const ggml_tensor * s1   = cgraph->nodes[i + 3];
    const ggml_tensor * r0   = cgraph->nodes[i + 4];
    ggml_tensor *       out  = cgraph->nodes[i + 5];
    float k0 = 0.0f, k1 = 0.0f;
    if (mmid->op != GGML_OP_MUL_MAT_ID || mmid->src[0]->type != GGML_TYPE_MXFP4 ||
        !ggml_sycl_mul_mat_id_should_use_mmvq(mmid) ||
        !ggml_sycl_get_pure_scale(s0, k0) || s0->src[0] != mmid || k0 <= 0.0f ||
        t0->op != GGML_OP_UNARY || ggml_get_unary_op(t0) != GGML_UNARY_OP_TANH || t0->src[0] != s0 ||
        !ggml_sycl_get_pure_scale(s1, k1) || s1->src[0] != t0 || k1 <= 0.0f ||
        r0->op != GGML_OP_UNARY || ggml_get_unary_op(r0) != GGML_UNARY_OP_RELU || r0->src[0] != s1 ||
        out->op != GGML_OP_SQR || out->src[0] != r0 || out->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(out) || !ggml_are_same_shape(mmid, out)) {
        return 0;
    }
    if (!ggml_can_fuse(cgraph, i, { GGML_OP_MUL_MAT_ID, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SQR })) {
        return 0;
    }
    const ggml_tensor * src0 = mmid->src[0];
    const ggml_tensor * src1 = mmid->src[1];
    const ggml_tensor * ids  = mmid->src[2];
    if (ggml_backend_buffer_is_sycl_split(src0->buffer) ||
        ggml_sycl_ranges_overlap(out->data, ggml_nbytes(out), src1->data, ggml_nbytes(src1)) ||
        ggml_sycl_ranges_overlap(out->data, ggml_nbytes(out), ids->data, ggml_nbytes(ids))) {
        return 0;
    }
    opt_for_reorder_id(&ctx, src0);
    const ggml_tensor_extra_gpu * src0_extra = static_cast<const ggml_tensor_extra_gpu *>(src0->extra);
    if (!src0_extra || !src0_extra->optimized_feature.reorder) {
        return 0;
    }
    const int64_t ne10            = src1->ne[0];
    const int64_t ne11            = src1->ne[1];
    const int     n_tokens        = (int) src1->ne[2];
    const int     n_experts_used  = (int) ids->ne[0];
    const int     nrows           = (int) src0->ne[1];
    const size_t  src1_f32_stride = (ne11 == 1) ? 0 : src1->nb[1];
    const ggml_sycl_scale_args scale = ggml_sycl_make_mul_mat_id_scale_args(mmid);
    scope_op_debug_print scope_dbg_print(__func__, out, /*num_src=*/2, " : fused mul_mat_id_mxfp4 + relu_clamp_sqr");
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    if (!ggml_sycl_dequantize_mul_mat_vec_mxfp4_id_reorder_esimd(
            src0->data, (const float *) src1->data, (const int32_t *) ids->data,
            (float *) out->data, (int) ne10, nrows, n_experts_used, n_tokens,
            src0->nb[2], ids->nb[1], out->nb[1], out->nb[2],
            src1_f32_stride, src1->nb[2], ctx.stream(), scale, k0, k1)) {
        return 0;
    }
    return 5;
}


// Fuses Mamba2/GDP output gate + per-head RMS norm + weight mul:
//   SILU(z) -> MUL(out, silu_z) -> RESHAPE([v,h,T]) -> RMS_NORM -> RESHAPE([v*h,T]) -> MUL(w)
static int ggml_sycl_try_fuse_silu_mul_rms_norm_mul(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const int fuse_m2 = ggml_sycl_get_env("GGML_SYCL_FUSE_MAMBA2_NORM", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_m2 || i + 5 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * silu = cgraph->nodes[i + 0];
    const ggml_tensor * mul1 = cgraph->nodes[i + 1];
    const ggml_tensor * rsh1 = cgraph->nodes[i + 2];
    const ggml_tensor * rms  = cgraph->nodes[i + 3];
    const ggml_tensor * rsh2 = cgraph->nodes[i + 4];
    ggml_tensor *       mul2 = cgraph->nodes[i + 5];

    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU ||
        mul1->op != GGML_OP_MUL || rsh1->op != GGML_OP_RESHAPE ||
        rms->op  != GGML_OP_RMS_NORM || rsh2->op != GGML_OP_RESHAPE ||
        mul2->op != GGML_OP_MUL) {
        return 0;
    }
    const ggml_tensor * out_t = (mul1->src[0] == silu) ? mul1->src[1] : ((mul1->src[1] == silu) ? mul1->src[0] : nullptr);
    const ggml_tensor * w_t   = (mul2->src[0] == rsh2) ? mul2->src[1] : ((mul2->src[1] == rsh2) ? mul2->src[0] : nullptr);
    const ggml_tensor * z_t   = silu->src[0];
    if (!out_t || !w_t || !z_t || rsh1->src[0] != mul1 || rms->src[0] != rsh1 || rsh2->src[0] != rms) {
        return 0;
    }
    if (out_t->type != GGML_TYPE_F32 || z_t->type != GGML_TYPE_F32 ||
        w_t->type != GGML_TYPE_F32 || mul2->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(out_t) || !ggml_is_contiguous(z_t) ||
        !ggml_is_contiguous(w_t) || !ggml_is_contiguous(mul2) ||
        !ggml_are_same_shape(out_t, z_t) || !ggml_are_same_shape(out_t, mul2) ||
        rms->ne[3] != 1) {
        return 0;
    }
    const int64_t v = rms->ne[0];
    const int64_t h = rms->ne[1];
    const int64_t T = rms->ne[2];
    if (v <= 0 || h <= 0 || T <= 0 || mul2->ne[0] != v * h || mul2->ne[1] != T || mul2->ne[2] != 1 || mul2->ne[3] != 1) {
        return 0;
    }
    const int64_t w_ne = ggml_nelements(w_t);
    if (w_ne != v * h && w_ne != v) {
        return 0;
    }
    if (!ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL },
            { i + 5 })) {
        return 0;
    }
    const bool single_pass_64 = (v == 64) &&
                                (((uintptr_t) out_t->data & 15) == 0) && (((uintptr_t) z_t->data & 15) == 0) &&
                                (((uintptr_t) w_t->data   & 15) == 0) && (((uintptr_t) mul2->data & 15) == 0);
    const bool ov_out = ggml_sycl_ranges_overlap(mul2->data, ggml_nbytes(mul2), out_t->data, ggml_nbytes(out_t));
    const bool ov_z   = ggml_sycl_ranges_overlap(mul2->data, ggml_nbytes(mul2), z_t->data,   ggml_nbytes(z_t));
    const bool ov_w   = ggml_sycl_ranges_overlap(mul2->data, ggml_nbytes(mul2), w_t->data,   ggml_nbytes(w_t));
    if (ov_w || (ov_out && !(single_pass_64 && mul2->data == out_t->data)) ||
        (ov_z && !(single_pass_64 && mul2->data == z_t->data))) {
        return 0;
    }
    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));
    ggml_sycl_op_silu_mul_rms_norm_mul_fused(ctx, out_t, z_t, w_t, mul2, v, h, T, eps);
    return 5;
}

// Fuses CONCAT(a, b, axis=0) -> CONCAT(ab, c, axis=0) into 1 pass.
static int ggml_sycl_try_fuse_concat3_axis0(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const int fuse_c3 = ggml_sycl_get_env("GGML_SYCL_FUSE_QKV_CONCAT3", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_c3 || i + 1 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * c1 = cgraph->nodes[i + 0];
    ggml_tensor *       c2 = cgraph->nodes[i + 1];
    if (c1->op != GGML_OP_CONCAT || c2->op != GGML_OP_CONCAT ||
        ggml_get_op_params_i32(c1, 0) != 0 || ggml_get_op_params_i32(c2, 0) != 0 ||
        c2->src[0] != c1) {
        return 0;
    }
    const ggml_tensor * a = c1->src[0];
    const ggml_tensor * b = c1->src[1];
    const ggml_tensor * c = c2->src[1];
    if (!a || !b || !c ||
        a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
        c->type != GGML_TYPE_F32 || c2->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(a) || !ggml_is_contiguous(b) ||
        !ggml_is_contiguous(c) || !ggml_is_contiguous(c2)) {
        return 0;
    }
    if (!ggml_can_fuse(cgraph, i, { GGML_OP_CONCAT, GGML_OP_CONCAT })) {
        return 0;
    }
    if (ggml_sycl_ranges_overlap(c2->data, ggml_nbytes(c2), a->data, ggml_nbytes(a)) ||
        ggml_sycl_ranges_overlap(c2->data, ggml_nbytes(c2), b->data, ggml_nbytes(b)) ||
        ggml_sycl_ranges_overlap(c2->data, ggml_nbytes(c2), c->data, ggml_nbytes(c))) {
        return 0;
    }
    ggml_sycl_op_concat3_axis0(ctx, a, b, c, c2);
    return 1;
}

// Fuses 3 Q8_0 MUL_MATs on the same T=1 F32 activation + 2 axis-0 CONCATs into 1 ESIMD kernel.
static int ggml_sycl_try_fuse_q8_0_qkv_concat3(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const int fuse_c3 = ggml_sycl_get_env("GGML_SYCL_FUSE_QKV_CONCAT3", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_c3 || !g_ggml_sycl_enable_esimd || i + 4 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor *       m0 = cgraph->nodes[i + 0];
    ggml_tensor *       m1 = cgraph->nodes[i + 1];
    ggml_tensor *       m2 = cgraph->nodes[i + 2];
    const ggml_tensor * c1 = cgraph->nodes[i + 3];
    ggml_tensor *       c2 = cgraph->nodes[i + 4];
    if (m0->op != GGML_OP_MUL_MAT || m1->op != GGML_OP_MUL_MAT || m2->op != GGML_OP_MUL_MAT ||
        c1->op != GGML_OP_CONCAT || c2->op != GGML_OP_CONCAT ||
        ggml_get_op_params_i32(c1, 0) != 0 || ggml_get_op_params_i32(c2, 0) != 0 ||
        c1->src[0] != m0 || c1->src[1] != m1 || c2->src[0] != c1 || c2->src[1] != m2) {
        return 0;
    }
    if (ggml_get_src_scale(m0, 0) != nullptr || ggml_get_src_scale(m1, 0) != nullptr || ggml_get_src_scale(m2, 0) != nullptr) {
        return 0;
    }
    const ggml_tensor * act = m0->src[1];
    if (!act || m1->src[1] != act || m2->src[1] != act ||
        act->type != GGML_TYPE_F32 || act->ne[1] < 1 || act->ne[1] > g_ggml_sycl_xmx_max_cols ||
        act->ne[2] != 1 || act->ne[3] != 1 ||
        !ggml_is_contiguous(act) || c2->type != GGML_TYPE_F32 || !ggml_is_contiguous(c2)) {
        return 0;
    }
    const ggml_tensor * w0 = m0->src[0];
    const ggml_tensor * w1 = m1->src[0];
    const ggml_tensor * w2 = m2->src[0];
    if (!w0 || !w1 || !w2 ||
        w0->type != GGML_TYPE_Q8_0 || w1->type != GGML_TYPE_Q8_0 || w2->type != GGML_TYPE_Q8_0 ||
        w0->ne[0] != act->ne[0] || w1->ne[0] != act->ne[0] || w2->ne[0] != act->ne[0] ||
        (w0->ne[0] % QK8_0) != 0 || (w0->ne[1] & 1) != 0 || (w1->ne[1] & 1) != 0 ||
        w0->ne[2] != 1 || w0->ne[3] != 1 || w1->ne[2] != 1 || w1->ne[3] != 1 || w2->ne[2] != 1 || w2->ne[3] != 1 ||
        !ggml_is_contiguous(w0) || !ggml_is_contiguous(w1) || !ggml_is_contiguous(w2)) {
        return 0;
    }
    if (!ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_CONCAT, GGML_OP_CONCAT },
            { i + 4 })) {
        return 0;
    }
    if (ggml_backend_buffer_is_sycl_split(w0->buffer) ||
        ggml_backend_buffer_is_sycl_split(w1->buffer) ||
        ggml_backend_buffer_is_sycl_split(w2->buffer) ||
        ggml_sycl_ranges_overlap(c2->data, ggml_nbytes(c2), act->data, ggml_nbytes(act))) {
        return 0;
    }
    if (act->ne[1] == 1) {
        opt_for_reorder(&ctx, w0, act, m0, mul_mat_algo::DMMV);
        opt_for_reorder(&ctx, w1, act, m1, mul_mat_algo::DMMV);
        opt_for_reorder(&ctx, w2, act, m2, mul_mat_algo::DMMV);
        const auto * e0 = static_cast<const ggml_tensor_extra_gpu *>(w0->extra);
        const auto * e1 = static_cast<const ggml_tensor_extra_gpu *>(w1->extra);
        const auto * e2 = static_cast<const ggml_tensor_extra_gpu *>(w2->extra);
        if (!e0 || !e0->optimized_feature.reorder ||
            !e1 || !e1->optimized_feature.reorder ||
            !e2 || !e2->optimized_feature.reorder) {
            return 0;
        }
        scope_op_debug_print scope_dbg_print(__func__, c2, /*num_src=*/3, " : fused q8_0_qkv_concat3");
        SYCL_CHECK(ggml_sycl_set_device(ctx.device));
        if (!ggml_sycl_dequantize_mul_mat_vec_q8_0_qkv_concat3_reorder_esimd(
                w0->data, w1->data, w2->data, (const float *) act->data, (float *) c2->data,
                (int) w0->ne[0], (int) w0->ne[1], (int) w1->ne[1], (int) w2->ne[1], ctx.stream())) {
            return 0;
        }
        return 4;
    }
    static const int fuse_c3_xmx = ggml_sycl_get_env("GGML_SYCL_FUSE_QKV_CONCAT3_XMX", 1);
    if (!fuse_c3_xmx || w0->ne[0] < 4 * QK_K || (w0->ne[0] % QK_K) != 0 ||
        (w0->ne[1] % 16) != 0 || (w1->ne[1] % 16) != 0) {
        return 0;
    }
    if (!g_ggml_sycl_recording_graph) {
        opt_for_reorder_id(&ctx, w0);
        opt_for_reorder_id(&ctx, w1);
        opt_for_reorder_id(&ctx, w2);
    }
    const auto * e0 = static_cast<const ggml_tensor_extra_gpu *>(w0->extra);
    const auto * e1 = static_cast<const ggml_tensor_extra_gpu *>(w1->extra);
    const auto * e2 = static_cast<const ggml_tensor_extra_gpu *>(w2->extra);
    if (!e0 || !e0->optimized_feature.reorder ||
        !e1 || !e1->optimized_feature.reorder ||
        !e2 || !e2->optimized_feature.reorder) {
        return 0;
    }
    const queue_ptr stream = ctx.stream();
    const int src1_padded_cols = GGML_PAD((int) w0->ne[0], MATRIX_ROW_PADDING);
    const int stride_y_bytes   = src1_padded_cols * (int) sizeof(block_q8_1) / QK8_1;
    ggml_sycl_pool_alloc<char> src1_q8_alloc;
    char * src1_ddq = ggml_sycl_get_or_quantize_q8_1<quantize_and_reorder_q8_1_soa>(
        ctx, (const float *) act->data, ggml_nbytes(act), w0->ne[0], act->ne[1], src1_padded_cols,
        src1_q8_alloc, stream, m0);
    scope_op_debug_print scope_dbg_print(__func__, c2, /*num_src=*/3, " : fused q8_0_qkv_concat3 (XMX)");
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    if (!ggml_sycl_mul_mat_vec_q8_0_qkv_concat3_xmx(
            ctx.device, w0->data, w1->data, w2->data, src1_ddq, (float *) c2->data,
            (int) w0->ne[0], (int) w0->ne[1], (int) w1->ne[1], (int) w2->ne[1],
            (int) act->ne[1], stride_y_bytes, stream)) {
        return 0;
    }
    return 4;
}

// Fuses MUL_MAT(Q8_0, ne11==1) -> UNARY(SIGMOID) into 1 ESIMD kernel.
static int ggml_sycl_try_fuse_q8_0_mm_sigmoid(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const int fuse_sig = ggml_sycl_get_env("GGML_SYCL_FUSE_Q8_SIGMOID", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_sig || !g_ggml_sycl_enable_esimd || i + 1 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * mm  = cgraph->nodes[i + 0];
    ggml_tensor * sig = cgraph->nodes[i + 1];
    if (mm->op != GGML_OP_MUL_MAT || sig->op != GGML_OP_UNARY ||
        ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[0] != mm ||
        ggml_get_src_scale(mm, 0) != nullptr) {
        return 0;
    }
    const ggml_tensor * w   = mm->src[0];
    const ggml_tensor * act = mm->src[1];
    if (!w || !act || w->type != GGML_TYPE_Q8_0 || act->type != GGML_TYPE_F32 ||
        mm->type != GGML_TYPE_F32 || sig->type != GGML_TYPE_F32 ||
        w->ne[2] != 1 || w->ne[3] != 1 || act->ne[1] < 1 || act->ne[1] > g_ggml_sycl_xmx_max_cols ||
        act->ne[2] != 1 || act->ne[3] != 1 ||
        act->ne[0] != w->ne[0] || (w->ne[0] % QK8_0) != 0 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(act) || !ggml_is_contiguous(sig) ||
        !ggml_are_same_shape(mm, sig)) {
        return 0;
    }
    if (!ggml_can_fuse(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_UNARY })) {
        return 0;
    }
    if (ggml_backend_buffer_is_sycl_split(w->buffer) ||
        ggml_sycl_ranges_overlap(sig->data, ggml_nbytes(sig), act->data, ggml_nbytes(act))) {
        return 0;
    }
    if (act->ne[1] == 1) {
        opt_for_reorder(&ctx, w, act, mm, mul_mat_algo::DMMV);
        const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(w->extra);
        if (!extra || !extra->optimized_feature.reorder) {
            return 0;
        }
        scope_op_debug_print scope_dbg_print(__func__, sig, /*num_src=*/2, " : fused q8_0_mm + sigmoid");
        SYCL_CHECK(ggml_sycl_set_device(ctx.device));
        if (!ggml_sycl_dequantize_mul_mat_vec_q8_0_sigmoid_reorder_esimd(
                w->data, (const float *) act->data, (float *) sig->data,
                (int) w->ne[0], (int) w->ne[1], ctx.stream())) {
            return 0;
        }
        return 1;
    }
    static const int fuse_ep_xmx = ggml_sycl_get_env("GGML_SYCL_FUSE_Q8_EPILOGUE_XMX", 1);
    if (!fuse_ep_xmx || w->ne[0] < 4 * QK_K || (w->ne[0] % QK_K) != 0) {
        return 0;
    }
    if (!g_ggml_sycl_recording_graph) {
        opt_for_reorder_id(&ctx, w);
    }
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(w->extra);
    if (!extra || !extra->optimized_feature.reorder) {
        return 0;
    }
    const queue_ptr stream = ctx.stream();
    const int src1_padded_cols = GGML_PAD((int) w->ne[0], MATRIX_ROW_PADDING);
    const int stride_y_bytes   = src1_padded_cols * (int) sizeof(block_q8_1) / QK8_1;
    ggml_sycl_pool_alloc<char> src1_q8_alloc;
    char * src1_ddq = ggml_sycl_get_or_quantize_q8_1<quantize_and_reorder_q8_1_soa>(
        ctx, (const float *) act->data, ggml_nbytes(act), w->ne[0], act->ne[1], src1_padded_cols,
        src1_q8_alloc, stream, mm);
    scope_op_debug_print scope_dbg_print(__func__, sig, /*num_src=*/2, " : fused q8_0_mm + sigmoid (XMX)");
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    if (!ggml_sycl_mul_mat_vec_q8_0_sigmoid_xmx(
            ctx.device, w->data, src1_ddq, (float *) sig->data,
            (int) w->ne[0], (int) w->ne[1], (int) act->ne[1], stride_y_bytes, (int) sig->ne[0], stream)) {
        return 0;
    }
    return 1;
}

static int ggml_sycl_try_fuse_q8_0_mm_add(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const int fuse_add = ggml_sycl_get_env("GGML_SYCL_FUSE_Q8_ADD", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_add || !g_ggml_sycl_enable_esimd || i + 1 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * mm  = cgraph->nodes[i + 0];
    ggml_tensor * add = cgraph->nodes[i + 1];
    if (mm->op != GGML_OP_MUL_MAT || add->op != GGML_OP_ADD ||
        ggml_get_src_scale(mm, 0) != nullptr) {
        return 0;
    }
    const ggml_tensor * other = (add->src[0] == mm) ? add->src[1] : ((add->src[1] == mm) ? add->src[0] : nullptr);
    const ggml_tensor * w     = mm->src[0];
    const ggml_tensor * act   = mm->src[1];
    if (!other || !w || !act ||
        w->type != GGML_TYPE_Q8_0 || act->type != GGML_TYPE_F32 ||
        mm->type != GGML_TYPE_F32 || other->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 ||
        w->ne[2] != 1 || w->ne[3] != 1 || act->ne[1] < 1 || act->ne[1] > g_ggml_sycl_xmx_max_cols ||
        act->ne[2] != 1 || act->ne[3] != 1 ||
        act->ne[0] != w->ne[0] || (w->ne[0] % QK8_0) != 0 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(act) || !ggml_is_contiguous(other) || !ggml_is_contiguous(add) ||
        !ggml_are_same_shape(mm, other) || !ggml_are_same_shape(mm, add)) {
        return 0;
    }
    if (!ggml_can_fuse(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_ADD })) {
        return 0;
    }
    if (ggml_backend_buffer_is_sycl_split(w->buffer) ||
        ggml_backend_buffer_is_sycl_split(other->buffer) ||
        ggml_sycl_ranges_overlap(add->data, ggml_nbytes(add), act->data, ggml_nbytes(act)) ||
        (add->data != other->data && ggml_sycl_ranges_overlap(add->data, ggml_nbytes(add), other->data, ggml_nbytes(other)))) {
        return 0;
    }
    if (act->ne[1] == 1) {
        opt_for_reorder(&ctx, w, act, mm, mul_mat_algo::DMMV);
        const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(w->extra);
        if (!extra || !extra->optimized_feature.reorder) {
            return 0;
        }
        scope_op_debug_print scope_dbg_print(__func__, add, /*num_src=*/2, " : fused q8_0_mm + add");
        SYCL_CHECK(ggml_sycl_set_device(ctx.device));
        if (!ggml_sycl_dequantize_mul_mat_vec_q8_0_add_reorder_esimd(
                w->data, (const float *) act->data, (const float *) other->data, (float *) add->data,
                (int) w->ne[0], (int) w->ne[1], ctx.stream())) {
            return 0;
        }
        return 1;
    }
    static const int fuse_ep_xmx = ggml_sycl_get_env("GGML_SYCL_FUSE_Q8_EPILOGUE_XMX", 1);
    if (!fuse_ep_xmx || (w->ne[0] % QK_K) != 0 || (w->ne[0] < 4 * QK_K && act->ne[1] > 8)) {
        return 0;
    }
    if (!g_ggml_sycl_recording_graph) {
        opt_for_reorder_id(&ctx, w);
    }
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(w->extra);
    if (!extra || !extra->optimized_feature.reorder) {
        return 0;
    }
    const queue_ptr stream = ctx.stream();
    const int src1_padded_cols = GGML_PAD((int) w->ne[0], MATRIX_ROW_PADDING);
    const int stride_y_bytes   = src1_padded_cols * (int) sizeof(block_q8_1) / QK8_1;
    ggml_sycl_pool_alloc<char> src1_q8_alloc;
    char * src1_ddq = ggml_sycl_get_or_quantize_q8_1<quantize_and_reorder_q8_1_soa>(
        ctx, (const float *) act->data, ggml_nbytes(act), w->ne[0], act->ne[1], src1_padded_cols,
        src1_q8_alloc, stream, mm);
    scope_op_debug_print scope_dbg_print(__func__, add, /*num_src=*/2, " : fused q8_0_mm + add (XMX)");
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    if (!ggml_sycl_mul_mat_vec_q8_0_add_xmx(
            ctx.device, w->data, src1_ddq, (const float *) other->data, (float *) add->data,
            (int) w->ne[0], (int) w->ne[1], (int) act->ne[1], stride_y_bytes, (int) add->ne[0], stream)) {
        return 0;
    }
    return 1;
}

struct ggml_sycl_wide_res_read_info {
    const ggml_tensor * streams = nullptr;
    const ggml_tensor * read_w  = nullptr;
    const ggml_tensor * norm_w  = nullptr;
    ggml_tensor *       out     = nullptr;
    int                 K       = 0;
    int                 D       = 0;
    int                 T       = 0;
    float               eps     = 0.0f;
};

static bool ggml_sycl_match_wide_res_read_at(const ggml_cgraph * cgraph, int idx, ggml_sycl_wide_res_read_info & info) {
    if (idx + 3 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * mm  = cgraph->nodes[idx + 0];
    const ggml_tensor * rsh = cgraph->nodes[idx + 1];
    const ggml_tensor * rms = cgraph->nodes[idx + 2];
    ggml_tensor *       mul = cgraph->nodes[idx + 3];
    if (mm->op != GGML_OP_MUL_MAT || rsh->op != GGML_OP_RESHAPE ||
        rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL ||
        rsh->src[0] != mm || rms->src[0] != rsh ||
        ggml_get_src_scale(mm, 0) != nullptr) {
        return false;
    }
    const ggml_tensor * w       = mm->src[0];
    const ggml_tensor * streams = mm->src[1];
    const ggml_tensor * norm_w  = (mul->src[0] == rms) ? mul->src[1] : ((mul->src[1] == rms) ? mul->src[0] : nullptr);
    if (!w || !streams || !norm_w ||
        w->type != GGML_TYPE_F32 || streams->type != GGML_TYPE_F32 ||
        norm_w->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
        w->ne[0] < 2 || w->ne[0] > 8 || w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1 ||
        streams->ne[0] != w->ne[0] || streams->ne[2] != 1 || streams->ne[3] != 1 ||
        rms->ne[2] != 1 || rms->ne[3] != 1 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(streams) ||
        !ggml_is_contiguous(norm_w) || !ggml_is_contiguous(mul) ||
        !ggml_are_same_shape(rms, mul)) {
        return false;
    }
    const int K = (int) w->ne[0];
    const int D = (int) rms->ne[0];
    const int T = (int) rms->ne[1];
    if (D <= 0 || T <= 0 || streams->ne[1] != (int64_t) D * T ||
        norm_w->ne[0] != D || norm_w->ne[1] != 1 || norm_w->ne[2] != 1 || norm_w->ne[3] != 1) {
        return false;
    }
    if (!ggml_can_fuse_subgraph(cgraph, idx,
            { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_RMS_NORM, GGML_OP_MUL },
            { idx + 3 })) {
        return false;
    }
    if (ggml_backend_buffer_is_sycl_split(w->buffer) ||
        ggml_backend_buffer_is_sycl_split(streams->buffer) ||
        ggml_backend_buffer_is_sycl_split(norm_w->buffer)) {
        return false;
    }
    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));
    info.streams = streams;
    info.read_w  = w;
    info.norm_w  = norm_w;
    info.out     = mul;
    info.K       = K;
    info.D       = D;
    info.T       = T;
    info.eps     = eps;
    return true;
}

// Fuses 1 or 2 wide-residual read+rms_norm+mul chains sharing the same streams tensor (+ fused Q8_1 emit).
static int ggml_sycl_try_fuse_wide_res_read_norm(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i,
                                                 const void ** keep_ptr) {
    static const int fuse_wr = ggml_sycl_get_env("GGML_SYCL_FUSE_WIDE_RES", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_wr) {
        return 0;
    }
    ggml_sycl_wide_res_read_info r1;
    if (!ggml_sycl_match_wide_res_read_at(cgraph, i, r1)) {
        return 0;
    }
    // Single-pass register kernel (D <= 4096) finishes reading streams BEFORE the barrier, so only multi-token
    // or non-register overlap with streams is unsafe. Keep exact non-overlap with weights/norm.
    const bool r1_ov_s = ggml_sycl_ranges_overlap(r1.out->data, ggml_nbytes(r1.out), r1.streams->data, ggml_nbytes(r1.streams));
    if ((r1_ov_s && !(r1.T == 1 && r1.D <= 4096)) ||
        ggml_sycl_ranges_overlap(r1.out->data, ggml_nbytes(r1.out), r1.read_w->data,  ggml_nbytes(r1.read_w)) ||
        ggml_sycl_ranges_overlap(r1.out->data, ggml_nbytes(r1.out), r1.norm_w->data,  ggml_nbytes(r1.norm_w))) {
        return 0;
    }
    ggml_sycl_wide_res_read_info r2;
    if (ggml_sycl_match_wide_res_read_at(cgraph, i + 4, r2) &&
        r2.streams == r1.streams && r2.K == r1.K && r2.D == r1.D && r2.T == r1.T &&
        !ggml_sycl_ranges_overlap(r2.out->data, ggml_nbytes(r2.out), r1.streams->data, ggml_nbytes(r1.streams)) &&
        !ggml_sycl_ranges_overlap(r2.out->data, ggml_nbytes(r2.out), r2.read_w->data,  ggml_nbytes(r2.read_w)) &&
        !ggml_sycl_ranges_overlap(r2.out->data, ggml_nbytes(r2.out), r2.norm_w->data,  ggml_nbytes(r2.norm_w)) &&
        !ggml_sycl_ranges_overlap(r2.out->data, ggml_nbytes(r2.out), r1.out->data,     ggml_nbytes(r1.out))) {
        ggml_sycl_q8_1_emit_spec q8_spec;
        const bool has_q8 = ggml_sycl_prepare_norm_q8_spec(ctx, cgraph, i + 8, r1.out, q8_spec);
        bool q8_emitted = false;
        scope_op_debug_print scope_dbg_print(__func__, r2.out, /*num_src=*/2, " : fused wide_res_read_norm x2");
        ggml_sycl_op_wide_res_read_norm_fused(ctx,
            (const float *) r1.streams->data,
            (const float *) r1.read_w->data, (const float *) r1.norm_w->data, (float *) r1.out->data,
            (const float *) r2.read_w->data, (const float *) r2.norm_w->data, (float *) r2.out->data,
            r1.K, r1.D, r1.T, r1.eps, r2.eps, has_q8 ? &q8_spec : nullptr, &q8_emitted);
        if (q8_emitted) {
            ggml_sycl_commit_norm_q8_spec(ctx, r1.out, q8_spec);
            if (keep_ptr) *keep_ptr = r1.out->data;
        }
        return 7;
    }
    ggml_sycl_q8_1_emit_spec q8_spec;
    const bool has_q8 = ggml_sycl_prepare_norm_q8_spec(ctx, cgraph, i + 4, r1.out, q8_spec);
    bool q8_emitted = false;
    scope_op_debug_print scope_dbg_print(__func__, r1.out, /*num_src=*/2, " : fused wide_res_read_norm");
    ggml_sycl_op_wide_res_read_norm_fused(ctx,
        (const float *) r1.streams->data,
        (const float *) r1.read_w->data, (const float *) r1.norm_w->data, (float *) r1.out->data,
        nullptr, nullptr, nullptr,
        r1.K, r1.D, r1.T, r1.eps, 0.0f, has_q8 ? &q8_spec : nullptr, &q8_emitted);
    if (q8_emitted) {
        ggml_sycl_commit_norm_q8_spec(ctx, r1.out, q8_spec);
        if (keep_ptr) *keep_ptr = r1.out->data;
    }
    return 3;
}

// Fuses wide-residual write step (+ fused Q8_1 emit):
//   Case A (skip=6): MUL_MAT(w[1,K], u) -> ADD(mp, wu) -> MUL_MAT(mix[K,K], ns) -> read_norm(rw[K,1], ns)
//   Case B (skip=5): MUL_MAT(w[1,K], u) -> ADD(mp, wu) -> read_norm(rw[K,1], ns)
//   Case C (skip=1): MUL_MAT(w[1,K], u) -> ADD(mp, wu)
static int ggml_sycl_try_fuse_wide_res_write_step(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i,
                                                  const void ** keep_ptr) {
    static const int fuse_wr = ggml_sycl_get_env("GGML_SYCL_FUSE_WIDE_RES", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_wr || i + 1 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * mm_w = cgraph->nodes[i + 0];
    ggml_tensor *       add  = cgraph->nodes[i + 1];
    if (mm_w->op != GGML_OP_MUL_MAT || add->op != GGML_OP_ADD ||
        ggml_get_src_scale(mm_w, 0) != nullptr ||
        (mm_w->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, i) != 1) {
        return 0;
    }
    const ggml_tensor * w  = mm_w->src[0];
    const ggml_tensor * u  = mm_w->src[1];
    const ggml_tensor * mp = (add->src[0] == mm_w) ? add->src[1] : ((add->src[1] == mm_w) ? add->src[0] : nullptr);
    if (!w || !u || !mp ||
        w->type != GGML_TYPE_F32 || u->type != GGML_TYPE_F32 ||
        mp->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 ||
        w->ne[0] != 1 || w->ne[1] < 2 || w->ne[1] > 8 || w->ne[2] != 1 || w->ne[3] != 1 ||
        u->ne[0] != 1 || u->ne[2] != 1 || u->ne[3] != 1 ||
        mp->ne[0] != w->ne[1] || mp->ne[1] != u->ne[1] || mp->ne[2] != 1 || mp->ne[3] != 1 ||
        !ggml_are_same_shape(mp, add) ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(u) ||
        !ggml_is_contiguous(mp) || !ggml_is_contiguous(add) ||
        ggml_backend_buffer_is_sycl_split(w->buffer) ||
        ggml_backend_buffer_is_sycl_split(u->buffer) ||
        ggml_backend_buffer_is_sycl_split(mp->buffer)) {
        return 0;
    }

    const int K  = (int) w->ne[1];
    const int DT = (int) u->ne[1];
    const int add_uses = ggml_node_get_use_count(cgraph, i + 1);
    const bool add_is_out = (add->flags & GGML_TENSOR_FLAG_OUTPUT) != 0;

    auto safe_dst_vs_inputs = [&](const ggml_tensor * dst, bool allow_same_as_mp, bool allow_same_as_u_post_barrier) -> bool {
        if (!dst) return true;
        if (ggml_sycl_ranges_overlap(dst->data, ggml_nbytes(dst), w->data, ggml_nbytes(w))) {
            return false;
        }
        if (ggml_sycl_ranges_overlap(dst->data, ggml_nbytes(dst), u->data, ggml_nbytes(u))) {
            if (!allow_same_as_u_post_barrier) {
                return false;
            }
        }
        if (ggml_sycl_ranges_overlap(dst->data, ggml_nbytes(dst), mp->data, ggml_nbytes(mp))) {
            if (!allow_same_as_mp || dst->data != mp->data) {
                return false;
            }
        }
        return true;
    };

    // Case A: write + add + mix_next + read_norm (skip = 6)
    if (i + 6 < cgraph->n_nodes) {
        ggml_tensor * mm_mix = cgraph->nodes[i + 2];
        ggml_sycl_wide_res_read_info ri;
        if (mm_mix->op == GGML_OP_MUL_MAT && mm_mix->src[1] == add &&
            ggml_get_src_scale(mm_mix, 0) == nullptr &&
            mm_mix->src[0]->type == GGML_TYPE_F32 && mm_mix->type == GGML_TYPE_F32 &&
            mm_mix->src[0]->ne[0] == K && mm_mix->src[0]->ne[1] == K &&
            mm_mix->src[0]->ne[2] == 1 && mm_mix->src[0]->ne[3] == 1 &&
            ggml_is_contiguous(mm_mix->src[0]) && ggml_is_contiguous(mm_mix) &&
            !ggml_backend_buffer_is_sycl_split(mm_mix->src[0]->buffer) &&
            ggml_sycl_match_wide_res_read_at(cgraph, i + 3, ri) &&
            ri.streams == add && ri.K == K && ri.D * ri.T == DT) {
            const bool write_streams = add_is_out || (add_uses > 2);
            const ggml_tensor * mix_w = mm_mix->src[0];
            // ri.out is written strictly AFTER the WG barrier in single-pass mode (D <= 4096),
            // so when T == 1 (1 WG) or ri.out->data == u->data (each WG reads/writes its own token slice),
            // overlap with dead input u is race-free!
            const bool ri_u_safe = (ri.D <= 4096) && (ri.T == 1 || ri.out->data == u->data);
            const bool ri_mp_safe = (ri.D <= 4096) && (ri.T == 1);
            bool ok = safe_dst_vs_inputs(mm_mix, /*allow_same_as_mp=*/ true, /*u=*/ false) &&
                      !ggml_sycl_ranges_overlap(ri.out->data, ggml_nbytes(ri.out), w->data,         ggml_nbytes(w)) &&
                      (ri_u_safe  || !ggml_sycl_ranges_overlap(ri.out->data, ggml_nbytes(ri.out), u->data,  ggml_nbytes(u))) &&
                      (ri_mp_safe || !ggml_sycl_ranges_overlap(ri.out->data, ggml_nbytes(ri.out), mp->data, ggml_nbytes(mp))) &&
                      !ggml_sycl_ranges_overlap(mm_mix->data, ggml_nbytes(mm_mix), mix_w->data,     ggml_nbytes(mix_w)) &&
                      !ggml_sycl_ranges_overlap(mm_mix->data, ggml_nbytes(mm_mix), ri.read_w->data, ggml_nbytes(ri.read_w)) &&
                      !ggml_sycl_ranges_overlap(mm_mix->data, ggml_nbytes(mm_mix), ri.norm_w->data, ggml_nbytes(ri.norm_w)) &&
                      !ggml_sycl_ranges_overlap(mm_mix->data, ggml_nbytes(mm_mix), ri.out->data,    ggml_nbytes(ri.out)) &&
                      !ggml_sycl_ranges_overlap(ri.out->data, ggml_nbytes(ri.out), mix_w->data,     ggml_nbytes(mix_w)) &&
                      !ggml_sycl_ranges_overlap(ri.out->data, ggml_nbytes(ri.out), ri.read_w->data, ggml_nbytes(ri.read_w)) &&
                      !ggml_sycl_ranges_overlap(ri.out->data, ggml_nbytes(ri.out), ri.norm_w->data, ggml_nbytes(ri.norm_w));
            if (ok && write_streams) {
                ok = safe_dst_vs_inputs(add, /*allow_same_as_mp=*/ true, /*u=*/ false) &&
                     !ggml_sycl_ranges_overlap(add->data, ggml_nbytes(add), mm_mix->data, ggml_nbytes(mm_mix)) &&
                     !ggml_sycl_ranges_overlap(add->data, ggml_nbytes(add), ri.out->data, ggml_nbytes(ri.out)) &&
                     !ggml_sycl_ranges_overlap(add->data, ggml_nbytes(add), mix_w->data,  ggml_nbytes(mix_w));
            }
            if (ok) {
                ggml_sycl_q8_1_emit_spec q8_spec;
                const bool has_q8 = ggml_sycl_prepare_norm_q8_spec(ctx, cgraph, i + 7, ri.out, q8_spec);
                bool q8_emitted = false;
                scope_op_debug_print scope_dbg_print(__func__, ri.out, /*num_src=*/2, " : fused wide_res_write_mix_read");
                ggml_sycl_op_wide_res_write_step_fused(ctx,
                    (const float *) mp->data, (const float *) u->data, (const float *) w->data,
                    write_streams ? (float *) add->data : nullptr, write_streams,
                    (const float *) mix_w->data, (float *) mm_mix->data,
                    (const float *) ri.read_w->data, (const float *) ri.norm_w->data, (float *) ri.out->data,
                    K, ri.D, ri.T, ri.eps, has_q8 ? &q8_spec : nullptr, &q8_emitted);
                if (q8_emitted) {
                    ggml_sycl_commit_norm_q8_spec(ctx, ri.out, q8_spec);
                    if (keep_ptr) *keep_ptr = ri.out->data;
                }
                return 6;
            }
        }
    }

    // Case B: write + add + read_norm (skip = 5)
    if (i + 5 < cgraph->n_nodes) {
        ggml_sycl_wide_res_read_info ri;
        if (ggml_sycl_match_wide_res_read_at(cgraph, i + 2, ri) &&
            ri.streams == add && ri.K == K && ri.D * ri.T == DT) {
            const bool write_streams = add_is_out || (add_uses > 1);
            const bool ri_u_safe  = (ri.D <= 4096) && (ri.T == 1 || ri.out->data == u->data);
            const bool ri_mp_safe = (ri.D <= 4096) && (ri.T == 1);
            bool ok = !ggml_sycl_ranges_overlap(ri.out->data, ggml_nbytes(ri.out), w->data,         ggml_nbytes(w)) &&
                      (ri_u_safe  || !ggml_sycl_ranges_overlap(ri.out->data, ggml_nbytes(ri.out), u->data,  ggml_nbytes(u))) &&
                      (ri_mp_safe || !ggml_sycl_ranges_overlap(ri.out->data, ggml_nbytes(ri.out), mp->data, ggml_nbytes(mp))) &&
                      !ggml_sycl_ranges_overlap(ri.out->data, ggml_nbytes(ri.out), ri.read_w->data, ggml_nbytes(ri.read_w)) &&
                      !ggml_sycl_ranges_overlap(ri.out->data, ggml_nbytes(ri.out), ri.norm_w->data, ggml_nbytes(ri.norm_w));
            if (ok && write_streams) {
                ok = safe_dst_vs_inputs(add, /*allow_same_as_mp=*/ true, /*u=*/ false) &&
                     !ggml_sycl_ranges_overlap(add->data, ggml_nbytes(add), ri.out->data,    ggml_nbytes(ri.out)) &&
                     !ggml_sycl_ranges_overlap(add->data, ggml_nbytes(add), ri.read_w->data, ggml_nbytes(ri.read_w)) &&
                     !ggml_sycl_ranges_overlap(add->data, ggml_nbytes(add), ri.norm_w->data, ggml_nbytes(ri.norm_w));
            }
            if (ok) {
                ggml_sycl_q8_1_emit_spec q8_spec;
                const bool has_q8 = ggml_sycl_prepare_norm_q8_spec(ctx, cgraph, i + 6, ri.out, q8_spec);
                bool q8_emitted = false;
                scope_op_debug_print scope_dbg_print(__func__, ri.out, /*num_src=*/2, " : fused wide_res_write_read");
                ggml_sycl_op_wide_res_write_step_fused(ctx,
                    (const float *) mp->data, (const float *) u->data, (const float *) w->data,
                    write_streams ? (float *) add->data : nullptr, write_streams,
                    nullptr, nullptr,
                    (const float *) ri.read_w->data, (const float *) ri.norm_w->data, (float *) ri.out->data,
                    K, ri.D, ri.T, ri.eps, has_q8 ? &q8_spec : nullptr, &q8_emitted);
                if (q8_emitted) {
                    ggml_sycl_commit_norm_q8_spec(ctx, ri.out, q8_spec);
                    if (keep_ptr) *keep_ptr = ri.out->data;
                }
                return 5;
            }
        }
    }

    // Case C: plain write + add (skip = 1)
    if (safe_dst_vs_inputs(add, /*allow_same_as_mp=*/ true, /*u=*/ false)) {
        scope_op_debug_print scope_dbg_print(__func__, add, /*num_src=*/2, " : fused wide_res_write_add");
        ggml_sycl_op_wide_res_write_step_fused(ctx,
            (const float *) mp->data, (const float *) u->data, (const float *) w->data,
            (float *) add->data, true,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            K, DT, 1, 0.0f);
        return 1;
    }
    return 0;
}

// Fuses MUL_MAT(Q8_0, ne11==1) -> SCALE(s0) -> TANH -> SCALE(s1) -> RELU -> SQR into 1 ESIMD kernel.
static int ggml_sycl_try_fuse_q8_0_mm_relu_clamp_sqr(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const int fuse_rc = ggml_sycl_get_env("GGML_SYCL_FUSE_RELU_CLAMP_SQR", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_rc || !g_ggml_sycl_enable_esimd || i + 5 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor *       mm  = cgraph->nodes[i + 0];
    const ggml_tensor * s0  = cgraph->nodes[i + 1];
    const ggml_tensor * t0  = cgraph->nodes[i + 2];
    const ggml_tensor * s1  = cgraph->nodes[i + 3];
    const ggml_tensor * r0  = cgraph->nodes[i + 4];
    ggml_tensor *       out = cgraph->nodes[i + 5];
    if (mm->op != GGML_OP_MUL_MAT || ggml_get_src_scale(mm, 0) != nullptr) {
        return 0;
    }
    const ggml_tensor * w   = mm->src[0];
    const ggml_tensor * act = mm->src[1];
    float k0 = 0.0f, k1 = 0.0f;
    if (!w || !act || w->type != GGML_TYPE_Q8_0 || act->type != GGML_TYPE_F32 ||
        mm->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32 ||
        w->ne[2] != 1 || w->ne[3] != 1 || act->ne[1] < 1 || act->ne[1] > g_ggml_sycl_xmx_max_cols ||
        act->ne[2] != 1 || act->ne[3] != 1 ||
        act->ne[0] != w->ne[0] || (w->ne[0] % QK8_0) != 0 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(act) || !ggml_is_contiguous(out) ||
        !ggml_sycl_get_pure_scale(s0, k0) || s0->src[0] != mm || k0 <= 0.0f ||
        t0->op != GGML_OP_UNARY || ggml_get_unary_op(t0) != GGML_UNARY_OP_TANH || t0->src[0] != s0 ||
        !ggml_sycl_get_pure_scale(s1, k1) || s1->src[0] != t0 || k1 <= 0.0f ||
        r0->op != GGML_OP_UNARY || ggml_get_unary_op(r0) != GGML_UNARY_OP_RELU || r0->src[0] != s1 ||
        out->op != GGML_OP_SQR || out->src[0] != r0 || !ggml_are_same_shape(mm, out)) {
        return 0;
    }
    if (!ggml_can_fuse(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SQR })) {
        return 0;
    }
    if (ggml_backend_buffer_is_sycl_split(w->buffer) ||
        ggml_sycl_ranges_overlap(out->data, ggml_nbytes(out), act->data, ggml_nbytes(act))) {
        return 0;
    }
    if (act->ne[1] == 1) {
        opt_for_reorder(&ctx, w, act, mm, mul_mat_algo::DMMV);
        const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(w->extra);
        if (!extra || !extra->optimized_feature.reorder) {
            return 0;
        }
        scope_op_debug_print scope_dbg_print(__func__, out, /*num_src=*/2, " : fused q8_0_mm + relu_clamp_sqr");
        SYCL_CHECK(ggml_sycl_set_device(ctx.device));
        if (!ggml_sycl_dequantize_mul_mat_vec_q8_0_relu_clamp_sqr_reorder_esimd(
                w->data, (const float *) act->data, (float *) out->data,
                (int) w->ne[0], (int) w->ne[1], k0, k1, ctx.stream())) {
            return 0;
        }
        return 5;
    }
    static const int fuse_ep_xmx = ggml_sycl_get_env("GGML_SYCL_FUSE_Q8_EPILOGUE_XMX", 1);
    if (!fuse_ep_xmx || w->ne[0] < 4 * QK_K || (w->ne[0] % QK_K) != 0) {
        return 0;
    }
    if (!g_ggml_sycl_recording_graph) {
        opt_for_reorder_id(&ctx, w);
    }
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(w->extra);
    if (!extra || !extra->optimized_feature.reorder) {
        return 0;
    }
    const queue_ptr stream = ctx.stream();
    const int src1_padded_cols = GGML_PAD((int) w->ne[0], MATRIX_ROW_PADDING);
    const int stride_y_bytes   = src1_padded_cols * (int) sizeof(block_q8_1) / QK8_1;
    ggml_sycl_pool_alloc<char> src1_q8_alloc;
    char * src1_ddq = ggml_sycl_get_or_quantize_q8_1<quantize_and_reorder_q8_1_soa>(
        ctx, (const float *) act->data, ggml_nbytes(act), w->ne[0], act->ne[1], src1_padded_cols,
        src1_q8_alloc, stream, mm);
    scope_op_debug_print scope_dbg_print(__func__, out, /*num_src=*/2, " : fused q8_0_mm + relu_clamp_sqr (XMX)");
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    if (!ggml_sycl_mul_mat_vec_q8_0_relu_clamp_sqr_xmx(
            ctx.device, w->data, src1_ddq, (float *) out->data,
            (int) w->ne[0], (int) w->ne[1], (int) act->ne[1], stride_y_bytes, (int) out->ne[0], k0, k1, stream)) {
        return 0;
    }
    return 5;
}

struct ggml_sycl_q8_hc_silu_match {
    const ggml_tensor * w            = nullptr;
    const ggml_tensor * act          = nullptr;
    ggml_tensor *       mm           = nullptr;
    ggml_tensor *       scale_node   = nullptr;
    ggml_tensor *       silu_node    = nullptr;
    int                 skip         = 0;
    bool                has_view     = false;
    int                 view_col_off = 0;
    int                 view_ne0     = 0;
    float               scale        = 1.0f;
};

static bool ggml_sycl_match_q8_0_hc_scale_silu(const ggml_cgraph * cgraph, int i, ggml_sycl_q8_hc_silu_match & m) {
    static const int fuse_q8_hc = ggml_sycl_get_env("GGML_SYCL_FUSE_Q8_HC_SILU", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_q8_hc || !g_ggml_sycl_enable_esimd || i + 2 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * mm         = cgraph->nodes[i + 0];
    ggml_tensor * scale_node = cgraph->nodes[i + 1];
    if (mm->op != GGML_OP_MUL_MAT || scale_node->op != GGML_OP_SCALE ||
        scale_node->src[0] != mm || ggml_get_src_scale(mm, 0) != nullptr ||
        ggml_get_op_params_f32(scale_node, 1) != 0.0f) {
        return false;
    }
    const ggml_tensor * w   = mm->src[0];
    const ggml_tensor * act = mm->src[1];
    if (!w || !act || w->type != GGML_TYPE_Q8_0 || act->type != GGML_TYPE_F32 ||
        mm->type != GGML_TYPE_F32 || scale_node->type != GGML_TYPE_F32) {
        return false;
    }
    if (w->ne[2] != 1 || w->ne[3] != 1 || act->ne[2] != 1 || act->ne[3] != 1 ||
        act->ne[0] != w->ne[0] || (w->ne[0] % QK8_0) != 0 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(act) || !ggml_is_contiguous(scale_node)) {
        return false;
    }
    static const int q8_hc_int8_prefill       = ggml_sycl_get_env("GGML_SYCL_Q8_HC_INT8_XMX_PREFILL", 1);
    static const int q8_hc_int8_prefill_min_t = ggml_sycl_get_env("GGML_SYCL_Q8_HC_INT8_XMX_PREFILL_MIN_T", 128);
    const bool prefill_ok = q8_hc_int8_prefill && act->ne[1] > g_ggml_sycl_xmx_max_cols &&
                            act->ne[1] >= q8_hc_int8_prefill_min_t &&
                            w->ne[1] >= 16 && w->ne[1] <= 512 &&
                            w->ne[0] >= 4 * QK_K && (w->ne[0] % QK_K) == 0 &&
                            ((uintptr_t) act->data % 16) == 0;
    if (act->ne[1] < 1 || (act->ne[1] > g_ggml_sycl_xmx_max_cols && !prefill_ok)) {
        return false;
    }

    const float sc = ggml_get_op_params_f32(scale_node, 0);

    // Case A: MUL_MAT -> SCALE -> VIEW -> SILU
    if (i + 3 < cgraph->n_nodes &&
        cgraph->nodes[i + 2]->op == GGML_OP_VIEW &&
        cgraph->nodes[i + 3]->op == GGML_OP_UNARY &&
        ggml_get_unary_op(cgraph->nodes[i + 3]) == GGML_UNARY_OP_SILU) {
        const ggml_tensor * view_node = cgraph->nodes[i + 2];
        ggml_tensor *       silu_node = cgraph->nodes[i + 3];
        if (view_node->view_src == scale_node && silu_node->src[0] == view_node &&
            silu_node->type == GGML_TYPE_F32 && ggml_is_contiguous(silu_node) &&
            view_node->ne[2] == 1 && view_node->ne[3] == 1 &&
            view_node->ne[1] == scale_node->ne[1] &&
            view_node->nb[0] == sizeof(float) && view_node->nb[1] == scale_node->nb[1] &&
            (view_node->view_offs % sizeof(float)) == 0 &&
            silu_node->ne[0] == view_node->ne[0] && silu_node->ne[1] == view_node->ne[1] &&
            silu_node->ne[2] == 1 && silu_node->ne[3] == 1) {
            const int col_off = (int) (view_node->view_offs / sizeof(float));
            if (col_off >= 0 && col_off + view_node->ne[0] <= scale_node->ne[0] &&
                ggml_can_fuse_subgraph(cgraph, i,
                    { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY },
                    { i + 1, i + 3 })) {
                m.w            = w;
                m.act          = act;
                m.mm           = mm;
                m.scale_node   = scale_node;
                m.silu_node    = silu_node;
                m.skip         = 3;
                m.has_view     = true;
                m.view_col_off = col_off;
                m.view_ne0     = (int) view_node->ne[0];
                m.scale        = sc;
                return true;
            }
        }
    }

    // Case B: MUL_MAT -> SCALE -> SILU (no intermediate scale output needed)
    if (cgraph->nodes[i + 2]->op == GGML_OP_UNARY &&
        ggml_get_unary_op(cgraph->nodes[i + 2]) == GGML_UNARY_OP_SILU) {
        ggml_tensor * silu_node = cgraph->nodes[i + 2];
        if (silu_node->src[0] == scale_node && silu_node->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(silu_node) && ggml_are_same_shape(silu_node, scale_node) &&
            ggml_can_fuse_subgraph(cgraph, i,
                { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY },
                { i + 2 })) {
            m.w            = w;
            m.act          = act;
            m.mm           = mm;
            m.scale_node   = scale_node;
            m.silu_node    = silu_node;
            m.skip         = 2;
            m.has_view     = false;
            m.view_col_off = 0;
            m.view_ne0     = (int) scale_node->ne[0];
            m.scale        = sc;
            return true;
        }
    }
    return false;
}

static int ggml_sycl_try_fuse_q8_0_hc_scale_silu(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_sycl_q8_hc_silu_match m;
    if (!ggml_sycl_match_q8_0_hc_scale_silu(cgraph, i, m)) {
        return 0;
    }
    if (ggml_backend_buffer_is_sycl_split(m.w->buffer)) {
        return 0;
    }
    if (m.has_view &&
        (ggml_sycl_ranges_overlap(m.scale_node->data, ggml_nbytes(m.scale_node), m.silu_node->data, ggml_nbytes(m.silu_node)) ||
         ggml_sycl_ranges_overlap(m.scale_node->data, ggml_nbytes(m.scale_node), m.act->data, ggml_nbytes(m.act)))) {
        return 0;
    }
    if (ggml_sycl_ranges_overlap(m.silu_node->data, ggml_nbytes(m.silu_node), m.act->data, ggml_nbytes(m.act))) {
        return 0;
    }

    const int64_t ne00 = m.w->ne[0];
    const int64_t ne01 = m.w->ne[1];
    const int64_t ne11 = m.act->ne[1];

    if (ne11 == 1) {
        opt_for_reorder(&ctx, m.w, m.act, m.mm, mul_mat_algo::DMMV);
        const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(m.w->extra);
        if (!extra || !extra->optimized_feature.reorder) {
            return 0;
        }
        scope_op_debug_print scope_dbg_print(__func__, m.silu_node, /*num_src=*/2, " : fused q8_0_hc_scale_silu (ESIMD)");
        SYCL_CHECK(ggml_sycl_set_device(ctx.device));
        if (!ggml_sycl_dequantize_mul_mat_vec_q8_0_hc_scale_silu_reorder_esimd(
                m.w->data, (const float *) m.act->data,
                m.has_view ? (float *) m.scale_node->data : nullptr,
                (float *) m.silu_node->data,
                (int) ne00, (int) ne01, m.view_col_off, m.view_ne0, m.scale, m.has_view, ctx.stream())) {
            return 0;
        }
        return m.skip;
    }

    // Multi-column T=2..XMX_MAX_COLS and prefill via Q8_0 XMX DPAS + fused scale/SiLU epilogue
    if (ne00 < 4 * QK_K || (ne00 % QK_K) != 0) {
        return 0;
    }
    if (!g_ggml_sycl_recording_graph) {
        opt_for_reorder_id(&ctx, m.w);
    }
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(m.w->extra);
    if (!extra || !extra->optimized_feature.reorder) {
        return 0;
    }
    const queue_ptr stream                    = ctx.stream();
    static const int q8_hc_int8_prefill       = ggml_sycl_get_env("GGML_SYCL_Q8_HC_INT8_XMX_PREFILL", 1);
    static const int q8_hc_int8_prefill_min_t = ggml_sycl_get_env("GGML_SYCL_Q8_HC_INT8_XMX_PREFILL_MIN_T", 128);
    if (q8_hc_int8_prefill && ne11 >= q8_hc_int8_prefill_min_t && ne01 >= 16 && ne01 <= 512) {
        scope_op_debug_print scope_dbg_print(__func__, m.silu_node, /*num_src=*/2, " : fused q8_0_hc_scale_silu (INT8-XMX prefill)");
        SYCL_CHECK(ggml_sycl_set_device(ctx.device));
        if (ggml_sycl_mul_mat_vec_q8_0_hc_scale_silu_int8_prefill_xmx(
                ctx.device, m.w->data, (const float *) m.act->data,
                m.has_view ? (float *) m.scale_node->data : nullptr,
                (float *) m.silu_node->data,
                (int) ne00, (int) ne01, (int) ne11,
                (int) m.scale_node->ne[0], (int) m.silu_node->ne[0],
                m.scale, m.view_col_off, m.view_ne0, m.has_view, stream)) {
            return m.skip;
        }
    }
    if (ne11 > g_ggml_sycl_xmx_max_cols) {
        return 0;
    }
    static const int q8_hc_bf16_xmx  = ggml_sycl_get_env("GGML_SYCL_Q8_HC_BF16_XMX", 1);
    if (q8_hc_bf16_xmx && ne11 >= 2 && ne11 <= 8 && ne01 <= 512) {
        scope_op_debug_print scope_dbg_print(__func__, m.silu_node, /*num_src=*/2, " : fused q8_0_hc_scale_silu (BF16-XMX direct)");
        SYCL_CHECK(ggml_sycl_set_device(ctx.device));
        if (ggml_sycl_mul_mat_vec_q8_0_hc_scale_silu_bf16_xmx(
                ctx.device, m.w->data, (const float *) m.act->data,
                m.has_view ? (float *) m.scale_node->data : nullptr,
                (float *) m.silu_node->data,
                (int) ne00, (int) ne01, (int) ne11,
                (int) m.scale_node->ne[0], (int) m.silu_node->ne[0],
                m.scale, m.view_col_off, m.view_ne0, m.has_view, stream)) {
            return m.skip;
        }
    }
    const int       src1_padded_cols = GGML_PAD((int) ne00, MATRIX_ROW_PADDING);
    const int       stride_y_bytes   = src1_padded_cols * (int) sizeof(block_q8_1) / QK8_1;
    ggml_sycl_pool_alloc<char> src1_q8_alloc;
    char * src1_ddq = ggml_sycl_get_or_quantize_q8_1<quantize_and_reorder_q8_1_soa>(
        ctx, (const float *) m.act->data, ggml_nbytes(m.act), ne00, ne11, src1_padded_cols,
        src1_q8_alloc, stream, m.mm);
    scope_op_debug_print scope_dbg_print(__func__, m.silu_node, /*num_src=*/2, " : fused q8_0_hc_scale_silu (XMX)");
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    if (!ggml_sycl_mul_mat_vec_q8_0_hc_scale_silu_xmx(
            ctx.device, m.w->data, src1_ddq,
            m.has_view ? (float *) m.scale_node->data : nullptr,
            (float *) m.silu_node->data,
            (int) ne00, (int) ne01, (int) ne11, stride_y_bytes,
            (int) m.scale_node->ne[0], (int) m.silu_node->ne[0],
            m.scale, m.view_col_off, m.view_ne0, m.has_view, stream)) {
        return 0;
    }
    return m.skip;
}

struct ggml_sycl_gated_shexp_match {
    const ggml_tensor * w     = nullptr;
    const ggml_tensor * cur   = nullptr;
    const ggml_tensor * shexp = nullptr;
    const ggml_tensor * moe   = nullptr;
    ggml_tensor *       out   = nullptr;
};

static bool ggml_sycl_match_gated_shexp_add(const ggml_cgraph * cgraph, int i, ggml_sycl_gated_shexp_match & m) {
    static const int fuse_shexp = ggml_sycl_get_env("GGML_SYCL_FUSE_SHEXP", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_shexp || i + 3 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * mm  = cgraph->nodes[i + 0];
    const ggml_tensor * sig = cgraph->nodes[i + 1];
    const ggml_tensor * mul = cgraph->nodes[i + 2];
    ggml_tensor *       add = cgraph->nodes[i + 3];

    if (mm->op != GGML_OP_MUL_MAT || sig->op != GGML_OP_UNARY ||
        ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
        mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD) {
        return false;
    }
    if (sig->src[0] != mm || (mul->src[0] != sig && mul->src[1] != sig) ||
        (add->src[0] != mul && add->src[1] != mul)) {
        return false;
    }
    if (ggml_get_src_scale(mm, 0) != nullptr) {
        return false;
    }

    const ggml_tensor * w     = mm->src[0];
    const ggml_tensor * cur   = mm->src[1];
    const ggml_tensor * shexp = (mul->src[0] == sig) ? mul->src[1] : mul->src[0];
    const ggml_tensor * moe   = (add->src[0] == mul) ? add->src[1] : add->src[0];

    if (!w || !cur || !shexp || !moe ||
        w->type != GGML_TYPE_F32 || cur->type != GGML_TYPE_F32 ||
        shexp->type != GGML_TYPE_F32 || moe->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32) {
        return false;
    }
    if (w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1 ||
        cur->ne[0] != w->ne[0] || cur->ne[2] != 1 || cur->ne[3] != 1 ||
        shexp->ne[1] != cur->ne[1] || shexp->ne[2] != 1 || shexp->ne[3] != 1 ||
        !ggml_are_same_shape(shexp, moe) || !ggml_are_same_shape(shexp, add)) {
        return false;
    }
    if (w->ne[0] < 4 || (w->ne[0] % 4) != 0 || shexp->ne[0] < 4 || (shexp->ne[0] % 4) != 0) {
        return false;
    }
    if (!ggml_is_contiguous(w) || !ggml_is_contiguous(cur) ||
        !ggml_is_contiguous(shexp) || !ggml_is_contiguous(moe) || !ggml_is_contiguous(add)) {
        return false;
    }
    if (!ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i + 3 })) {
        return false;
    }

    m.w     = w;
    m.cur   = cur;
    m.shexp = shexp;
    m.moe   = moe;
    m.out   = add;
    return true;
}

static int ggml_sycl_try_fuse_gated_shexp_add(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_sycl_gated_shexp_match m;
    if (!ggml_sycl_match_gated_shexp_add(cgraph, i, m)) {
        return 0;
    }
    if (ggml_backend_buffer_is_sycl_split(m.w->buffer)) {
        return 0;
    }
    if (((uintptr_t) m.w->data % 16) != 0 || ((uintptr_t) m.cur->data % 16) != 0 ||
        ((uintptr_t) m.shexp->data % 16) != 0 || ((uintptr_t) m.moe->data % 16) != 0 ||
        ((uintptr_t) m.out->data % 16) != 0) {
        return 0;
    }
    const bool bad_alias =
        ggml_sycl_ranges_overlap(m.out->data, ggml_nbytes(m.out), m.w->data, ggml_nbytes(m.w)) ||
        (ggml_sycl_ranges_overlap(m.out->data, ggml_nbytes(m.out), m.cur->data, ggml_nbytes(m.cur)) &&
         !(m.out->data == m.cur->data && m.out->ne[0] == m.cur->ne[0])) ||
        (ggml_sycl_ranges_overlap(m.out->data, ggml_nbytes(m.out), m.shexp->data, ggml_nbytes(m.shexp)) &&
         m.out->data != m.shexp->data) ||
        (ggml_sycl_ranges_overlap(m.out->data, ggml_nbytes(m.out), m.moe->data, ggml_nbytes(m.moe)) &&
         m.out->data != m.moe->data);
    if (bad_alias) {
        return 0;
    }

    scope_op_debug_print scope_dbg_print(__func__, m.out, /*num_src=*/2, " : fused gated_shexp_add");
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    ggml_sycl_op_gated_shexp_add_fused(
        (const float *) m.w->data,
        (const float *) m.cur->data,
        (const float *) m.shexp->data,
        (const float *) m.moe->data,
        (float *) m.out->data,
        (int) m.w->ne[0], (int) m.shexp->ne[0], (int) m.cur->ne[1],
        ctx.device, ctx.stream());
    return 3;
}

static int ggml_sycl_try_fuse_loop_ctrl(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const int fuse_loop_ctrl = ggml_sycl_get_env("GGML_SYCL_FUSE_LOOP_CTRL", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_loop_ctrl || i + 7 >= cgraph->n_nodes) {
        return 0;
    }
    if (!ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
              GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i + 7 })) {
        return 0;
    }
    const ggml_tensor * mm_f  = cgraph->nodes[i + 0];
    const ggml_tensor * th_f  = cgraph->nodes[i + 1];
    const ggml_tensor * mul_f = cgraph->nodes[i + 2];
    const ggml_tensor * sub_f = cgraph->nodes[i + 3];
    const ggml_tensor * mm_g  = cgraph->nodes[i + 4];
    const ggml_tensor * th_g  = cgraph->nodes[i + 5];
    const ggml_tensor * mul_g = cgraph->nodes[i + 6];
    ggml_tensor *       add_o = cgraph->nodes[i + 7];

    if (ggml_get_unary_op(th_f) != GGML_UNARY_OP_TANH || ggml_get_unary_op(th_g) != GGML_UNARY_OP_TANH) {
        return 0;
    }
    if (th_f->src[0] != mm_f || th_g->src[0] != mm_g) {
        return 0;
    }
    const ggml_tensor * w_f  = mm_f->src[0];
    const ggml_tensor * gate = mm_f->src[1];
    const ggml_tensor * w_g  = mm_g->src[0];
    if (!w_f || !w_g || !gate || mm_g->src[1] != gate) {
        return 0;
    }
    if (ggml_get_src_scale(mm_f, 0) != nullptr || ggml_get_src_scale(mm_g, 0) != nullptr) {
        return 0;
    }
    const ggml_tensor * cur = (mul_f->src[0] == th_f) ? mul_f->src[1] :
                              (mul_f->src[1] == th_f) ? mul_f->src[0] : nullptr;
    if (!cur || sub_f->src[0] != cur || sub_f->src[1] != mul_f) {
        return 0;
    }
    const ggml_tensor * msg = (mul_g->src[0] == th_g) ? mul_g->src[1] :
                              (mul_g->src[1] == th_g) ? mul_g->src[0] : nullptr;
    if (!msg) {
        return 0;
    }
    if (!((add_o->src[0] == sub_f && add_o->src[1] == mul_g) ||
          (add_o->src[0] == mul_g && add_o->src[1] == sub_f))) {
        return 0;
    }
    if (w_f->type != GGML_TYPE_BF16 || w_g->type != GGML_TYPE_BF16 ||
        gate->type != GGML_TYPE_F32 || cur->type != GGML_TYPE_F32 ||
        msg->type != GGML_TYPE_F32 || add_o->type != GGML_TYPE_F32) {
        return 0;
    }
    if (ggml_backend_buffer_is_sycl_split(w_f->buffer) || ggml_backend_buffer_is_sycl_split(w_g->buffer) ||
        !ggml_is_contiguous(w_f) || !ggml_is_contiguous(w_g) || !ggml_is_contiguous(gate) ||
        !ggml_is_contiguous(cur) || !ggml_is_contiguous(msg) || !ggml_is_contiguous(add_o)) {
        return 0;
    }
    const int64_t R = gate->ne[0];
    const int64_t T = gate->ne[1];
    const int64_t D = w_f->ne[1];
    if (R < 4 || R > 256 || (R % 4) != 0 || D < 1 || T < 1 || T > 16 ||
        w_f->ne[0] != R || w_g->ne[0] != R || w_g->ne[1] != D ||
        w_f->ne[2] != 1 || w_f->ne[3] != 1 || w_g->ne[2] != 1 || w_g->ne[3] != 1 ||
        gate->ne[2] != 1 || gate->ne[3] != 1 ||
        cur->ne[0] != D || cur->ne[1] != T || cur->ne[2] != 1 || cur->ne[3] != 1 ||
        msg->ne[0] != D || msg->ne[1] != T || msg->ne[2] != 1 || msg->ne[3] != 1 ||
        add_o->ne[0] != D || add_o->ne[1] != T || add_o->ne[2] != 1 || add_o->ne[3] != 1) {
        return 0;
    }
    if (((uintptr_t) w_f->data % 8) != 0 || ((uintptr_t) w_g->data % 8) != 0) {
        return 0;
    }
    if (ggml_sycl_ranges_overlap(add_o->data, ggml_nbytes(add_o), w_f->data, ggml_nbytes(w_f)) ||
        ggml_sycl_ranges_overlap(add_o->data, ggml_nbytes(add_o), w_g->data, ggml_nbytes(w_g)) ||
        ggml_sycl_ranges_overlap(add_o->data, ggml_nbytes(add_o), gate->data, ggml_nbytes(gate)) ||
        (add_o->data != cur->data && ggml_sycl_ranges_overlap(add_o->data, ggml_nbytes(add_o), cur->data, ggml_nbytes(cur))) ||
        (add_o->data != msg->data && ggml_sycl_ranges_overlap(add_o->data, ggml_nbytes(add_o), msg->data, ggml_nbytes(msg)))) {
        return 0;
    }
    ggml_sycl_op_loop_ctrl_fused(ctx, w_f, w_g, gate, cur, msg, add_o);
    return 7;
}

// Fuses post-norm + residual add + pre-norm (+ optional Q8_1 emit):
//   RMS_NORM(x, eps1) -> MUL(post_w) -> ADD(res_in) -> RMS_NORM(eps2) -> MUL(pre_w)
// where ADD (i+2) and MUL2 (i+4) are both written out.
static int ggml_sycl_try_fuse_post_norm_add_pre_norm(
        ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i, const void ** keep_ptr) {
    static const int fuse_pn = ggml_sycl_get_env("GGML_SYCL_FUSE_POST_PRE_NORM", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_pn || i + 4 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * rms1 = cgraph->nodes[i + 0];
    ggml_tensor * mul1 = cgraph->nodes[i + 1];
    ggml_tensor * add  = cgraph->nodes[i + 2];
    ggml_tensor * rms2 = cgraph->nodes[i + 3];
    ggml_tensor * mul2 = cgraph->nodes[i + 4];
    if (rms1->op != GGML_OP_RMS_NORM || mul1->op != GGML_OP_MUL || add->op != GGML_OP_ADD ||
        rms2->op != GGML_OP_RMS_NORM || mul2->op != GGML_OP_MUL) {
        return 0;
    }
    if ((mul1->src[0] != rms1 && mul1->src[1] != rms1) ||
        (add->src[0]  != mul1 && add->src[1]  != mul1) ||
        rms2->src[0]  != add ||
        (mul2->src[0] != rms2 && mul2->src[1] != rms2)) {
        return 0;
    }
    if (!ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL },
            { i + 2, i + 4 })) {
        return 0;
    }
    ggml_sycl_q8_1_emit_spec q8_spec;
    const bool has_q8 = ggml_sycl_prepare_norm_q8_spec(ctx, cgraph, i + 5, mul2, q8_spec);
    bool q8_emitted = false;
    if (!ggml_sycl_op_post_norm_add_pre_norm_fused(ctx, rms1, mul1, add, rms2, mul2,
                                                   has_q8 ? &q8_spec : nullptr, &q8_emitted)) {
        return 0;
    }
    ctx.q8_1_cache.invalidate_if_overlaps(add->data, ggml_nbytes(add), q8_emitted ? mul2->data : nullptr);
    if (q8_emitted) {
        ggml_sycl_commit_norm_q8_spec(ctx, mul2, q8_spec);
        if (keep_ptr) {
            *keep_ptr = mul2->data;
        }
    } else {
        ctx.q8_1_cache.invalidate_if_overlaps(mul2->data, ggml_nbytes(mul2));
    }
    return 4;
}

// Fuses 2..4 consecutive same-input same-type (Q4_K / Q8_0) XMX MUL_MAT ops into 1 ESIMD launch.
// Eliminates tiny low-occupancy K/V launches (e.g. Muse Glimmer Q[2048]+K[128]+V[128]+Gate[2048]).
static int ggml_sycl_try_fuse_multi_mul_mat_xmx(
        ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const int fuse_mm = ggml_sycl_get_env("GGML_SYCL_FUSE_MULTI_MM", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_mm || g_ggml_sycl_prioritize_dmmv || !ggml_sycl_xmx_enabled(ctx.device)) {
        return 0;
    }
    ggml_tensor * n0 = cgraph->nodes[i];
    if (n0->op != GGML_OP_MUL_MAT || n0->type != GGML_TYPE_F32 || !ggml_is_contiguous(n0)) {
        return 0;
    }
    const ggml_tensor * w0  = n0->src[0];
    const ggml_tensor * act = n0->src[1];
    if (!w0 || !act || (w0->type != GGML_TYPE_Q4_K && w0->type != GGML_TYPE_Q8_0) ||
        act->type != GGML_TYPE_F32 || !ggml_is_contiguous(act) ||
        act->ne[2] != 1 || act->ne[3] != 1 ||
        w0->ne[0] < 4 * QK_K || (w0->ne[0] % QK_K) != 0 ||
        act->ne[1] < ggml_sycl_xmx_min_cols(w0->type) || act->ne[1] > g_ggml_sycl_xmx_max_cols ||
        ggml_backend_buffer_is_sycl_split(w0->buffer) || !ggml_is_contiguous(w0)) {
        return 0;
    }

    ggml_tensor * nodes[4] = { n0, nullptr, nullptr, nullptr };
    int count = 1;
    int last_idx = i;
    for (int j = i + 1; j < cgraph->n_nodes && count < 4; ++j) {
        ggml_tensor * nk = cgraph->nodes[j];
        if ((nk->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_op_is_empty(nk->op)) {
            continue;
        }
        if (nk->op != GGML_OP_MUL_MAT || nk->type != GGML_TYPE_F32 || !ggml_is_contiguous(nk)) {
            break;
        }
        const ggml_tensor * wk = nk->src[0];
        const ggml_tensor * ak = nk->src[1];
        if (!wk || !ak || wk->type != w0->type || !ggml_is_contiguous(wk) ||
            ggml_backend_buffer_is_sycl_split(wk->buffer) ||
            ak->data != act->data || ak->ne[0] != act->ne[0] || ak->ne[1] != act->ne[1] ||
            ak->ne[2] != 1 || ak->ne[3] != 1 || !ggml_is_contiguous(ak) ||
            wk->ne[0] != w0->ne[0]) {
            break;
        }
        // Do not steal the first node of a {MUL_MAT, MUL_MAT, GLU} fused SwiGLU pair.
        if (j + 2 < cgraph->n_nodes && cgraph->nodes[j + 2]->op == GGML_OP_GLU) {
            break;
        }
        bool overlap = ggml_sycl_ranges_overlap(nk->data, ggml_nbytes(nk), act->data, ggml_nbytes(act));
        for (int p = 0; p < count && !overlap; ++p) {
            if (ggml_sycl_ranges_overlap(nk->data, ggml_nbytes(nk), nodes[p]->data, ggml_nbytes(nodes[p]))) {
                overlap = true;
            }
        }
        if (overlap) {
            break;
        }
        nodes[count++] = nk;
        last_idx = j;
    }
    if (count < 2) {
        return 0;
    }
    if (ggml_sycl_ranges_overlap(n0->data, ggml_nbytes(n0), act->data, ggml_nbytes(act))) {
        return 0;
    }

    for (int k = 0; k < count; ++k) {
        opt_for_reorder(&ctx, nodes[k]->src[0], act, nodes[k], mul_mat_algo::MMVQ);
        const auto * ex = static_cast<const ggml_tensor_extra_gpu *>(nodes[k]->src[0]->extra);
        if (!ex || !ex->optimized_feature.reorder) {
            return 0;
        }
    }

    const int64_t ne00 = w0->ne[0];
    const int64_t ne11 = act->ne[1];
    const queue_ptr stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const int src1_padded_cols = GGML_PAD((int) ne00, MATRIX_ROW_PADDING);
    const int stride_y_bytes   = src1_padded_cols * (int) sizeof(block_q8_1) / QK8_1;

    ggml_sycl_pool_alloc<char> src1_q8_alloc;
    char * src1_ddq = ggml_sycl_get_or_quantize_q8_1<quantize_and_reorder_q8_1_soa>(
        ctx, (const float *) act->data, ggml_nbytes(act), ne00, ne11, src1_padded_cols,
        src1_q8_alloc, stream, n0);

    scope_op_debug_print scope_dbg_print(__func__, n0, /*num_src=*/2, " : fused multi-output XMX");
    const bool ok = ggml_sycl_mul_mat_vec_q_multi_xmx(
        ctx.device, w0->type,
        nodes[0]->src[0]->data,
        nodes[1]->src[0]->data,
        count >= 3 ? nodes[2]->src[0]->data : nullptr,
        count >= 4 ? nodes[3]->src[0]->data : nullptr,
        src1_ddq,
        (float *) nodes[0]->data,
        (float *) nodes[1]->data,
        count >= 3 ? (float *) nodes[2]->data : nullptr,
        count >= 4 ? (float *) nodes[3]->data : nullptr,
        (int) ne00,
        (int) nodes[0]->src[0]->ne[1],
        (int) nodes[1]->src[0]->ne[1],
        count >= 3 ? (int) nodes[2]->src[0]->ne[1] : 0,
        count >= 4 ? (int) nodes[3]->src[0]->ne[1] : 0,
        (int) nodes[0]->ne[0],
        (int) nodes[1]->ne[0],
        count >= 3 ? (int) nodes[2]->ne[0] : 0,
        count >= 4 ? (int) nodes[3]->ne[0] : 0,
        (int) ne11, stride_y_bytes, stream);
    if (ok) {
        for (int k = 1; k < count; ++k) {
            ctx.q8_1_cache.invalidate_if_overlaps(nodes[k]->data, ggml_nbytes(nodes[k]));
        }
        return last_idx - i;
    }
    return 0;
}

static int ggml_sycl_try_fuse_scale_tanh_scale(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (!g_ggml_sycl_enable_fusion || i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * s0  = cgraph->nodes[i + 0];
    float k0 = 0.0f, k1 = 0.0f;
    // 4-op logit softcap fold: SCALE(k_a) -> SCALE(k_b) -> TANH -> SCALE(k_out)
    if (i + 3 < cgraph->n_nodes && ggml_sycl_get_pure_scale(s0, k0) && s0->src[0]->nb[0] == sizeof(float)) {
        const ggml_tensor * s_b = cgraph->nodes[i + 1];
        const ggml_tensor * t_m = cgraph->nodes[i + 2];
        ggml_tensor *       s_o = cgraph->nodes[i + 3];
        float kb = 0.0f, ko = 0.0f;
        if (ggml_sycl_get_pure_scale(s_b, kb) && s_b->src[0] == s0 &&
            t_m->op == GGML_OP_UNARY && ggml_get_unary_op(t_m) == GGML_UNARY_OP_TANH && t_m->src[0] == s_b &&
            ggml_sycl_get_pure_scale(s_o, ko) && s_o->src[0] == t_m &&
            ggml_is_contiguous(s_o) && ggml_are_same_shape(s0->src[0], s_o) &&
            ggml_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE })) {
            ggml_sycl_op_scale_tanh_scale_fused(ctx, s0->src[0], s_o, k0 * kb, ko);
            return 3;
        }
    }
    const ggml_tensor * t0  = cgraph->nodes[i + 1];
    ggml_tensor *       s1  = cgraph->nodes[i + 2];
    if (!ggml_sycl_get_pure_scale(s0, k0) ||
        t0->op != GGML_OP_UNARY || ggml_get_unary_op(t0) != GGML_UNARY_OP_TANH || t0->src[0] != s0 ||
        !ggml_sycl_get_pure_scale(s1, k1) || s1->src[0] != t0 ||
        s0->src[0]->nb[0] != sizeof(float)) {
        return 0;
    }
    if (k0 > 0.0f && k1 > 0.0f && i + 3 < cgraph->n_nodes) {
        ggml_tensor * r0 = cgraph->nodes[i + 3];
        if (r0->op == GGML_OP_UNARY && ggml_get_unary_op(r0) == GGML_UNARY_OP_RELU && r0->src[0] == s1 &&
            r0->type == GGML_TYPE_F32) {
            if (i + 4 < cgraph->n_nodes) {
                ggml_tensor * sq = cgraph->nodes[i + 4];
                if (sq->op == GGML_OP_SQR && sq->src[0] == r0 && sq->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(sq) && ggml_are_same_shape(s0->src[0], sq) &&
                    ggml_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SQR })) {
                    ggml_sycl_op_scale_tanh_scale_relu_sqr_fused(ctx, s0->src[0], sq, k0, k1, /*do_sqr=*/ true);
                    return 4;
                }
            }
            if (ggml_is_contiguous(r0) && ggml_are_same_shape(s0->src[0], r0) &&
                ggml_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY })) {
                ggml_sycl_op_scale_tanh_scale_relu_sqr_fused(ctx, s0->src[0], r0, k0, k1, /*do_sqr=*/ false);
                return 3;
            }
        }
    }
    if (!ggml_is_contiguous(s1) || !ggml_are_same_shape(s0->src[0], s1)) {
        return 0;
    }
    if (!ggml_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE })) {
        return 0;
    }
    ggml_sycl_op_scale_tanh_scale_fused(ctx, s0->src[0], s1, k0, k1);
    return 2;
}


struct ggml_sycl_li_gr_pair {
    const ggml_tensor * k_src;
    const ggml_tensor * k_rows;
};

struct ggml_sycl_prescan_plan {
    uint64_t fp1 = 0;
    uint64_t fp2 = 0;
    int      n_nodes = -1;
    std::vector<uint8_t> node_skip; // bit0=conv_gr bit1=li_gr bit2=gdn_pend_gr bit3=gdn_pro bit4=qsa_tkm bit5=const_fill bit6=conv_replay
    std::unordered_set<const ggml_tensor *> skip_conv_get_rows;
    std::unordered_map<const ggml_tensor *, float> const_fill_consumer_val;
    std::unordered_map<const ggml_tensor *, ggml_sycl_li_gr_pair> li_get_rows_map;
    std::unordered_map<const ggml_tensor *, const ggml_tensor *> fa_qsa_tkm_map;
    std::unordered_map<const ggml_tensor *, std::pair<const ggml_tensor *, const ggml_tensor *>> fa_qsa_rows_map;
    std::unordered_map<const ggml_tensor *, ggml_sycl_gated_delta_net_prologue> gdn_prologue_map;
    std::unordered_map<const ggml_tensor *, ggml_sycl_conv_replay_match> conv_replay_at_conv;
    bool has_const_fill  = false;
    bool has_li_gr       = false;
    bool has_fa_qsa_tkm  = false;
    bool has_fa_qsa_rows = false;
    bool has_gdn_pro     = false;
    bool has_conv_replay = false;
};

static inline uint64_t ggml_sycl_mix64(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

static inline void ggml_sycl_prescan_fingerprint(const ggml_cgraph * cgraph, uint64_t & out_fp1, uint64_t & out_fp2) {
    uint64_t h1 = ggml_sycl_mix64(0x243f6a8885a308d3ULL, (uint64_t) cgraph->n_nodes | ((uint64_t) cgraph->n_leafs << 32));
    uint64_t h2 = ggml_sycl_mix64(0x13198a2e03707344ULL, ((uint64_t) g_ggml_sycl_enable_fusion << 1) | (uint64_t) g_ggml_sycl_fuse_conv_window | (g_ggml_sycl_layout_changes.load(std::memory_order_relaxed) << 4));
    const int n_nodes = cgraph->n_nodes;
    for (int k = 0; k < n_nodes; ++k) {
        const ggml_tensor * n = cgraph->nodes[k];
        const uint64_t meta = ((uint64_t) n->op) |
                              ((uint64_t) n->type << 8) |
                              ((uint64_t) n->flags << 16) |
                              ((uint64_t) (uint32_t) n->op_params[0] << 32);
        h1 = ggml_sycl_mix64(h1, (uintptr_t) n);
        h1 = ggml_sycl_mix64(h1, meta);
        h1 = ggml_sycl_mix64(h1, (uintptr_t) n->data ^ ((uintptr_t) n->view_src * 0x9e3779b97f4a7c15ULL) ^ (uint64_t) n->view_offs);
        const uint64_t shape = (uint64_t) n->ne[0] ^ ((uint64_t) n->ne[1] << 17) ^ ((uint64_t) n->ne[2] << 34) ^ ((uint64_t) n->ne[3] << 51);
        const uint64_t stride = (uint64_t) n->nb[0] ^ ((uint64_t) n->nb[1] << 16) ^ ((uint64_t) n->nb[2] << 32) ^ ((uint64_t) n->nb[3] << 48);
        h2 = ggml_sycl_mix64(h2, shape ^ stride);
        const ggml_tensor * s0 = n->src[0];
        const ggml_tensor * s1 = n->src[1];
        const ggml_tensor * s2 = n->src[2];
        const ggml_tensor * s3 = n->src[3];
        h2 = ggml_sycl_mix64(h2, (uintptr_t) s0 ^ ((uintptr_t) s1 << 7) ^ ((uintptr_t) s2 << 13) ^ ((uintptr_t) s3 << 19));
        if (s0) {
            h1 = ggml_sycl_mix64(h1, (uintptr_t) s0->data ^ ((uint64_t) s0->ne[0] << 1) ^ ((uint64_t) s0->ne[1] << 24));
        }
        if (s1) {
            h2 = ggml_sycl_mix64(h2, (uintptr_t) s1->data ^ ((uint64_t) s1->ne[0] << 1));
        }
        if (n->op == GGML_OP_GATED_DELTA_NET) {
            for (int s = 4; s < 10; ++s) {
                const ggml_tensor * ss = n->src[s];
                h2 = ggml_sycl_mix64(h2, (uintptr_t) ss ^ (ss ? ((uintptr_t) ss->data ^ ((uint64_t) ss->ne[0] << 1)) : 0ULL));
            }
        } else if (n->op == GGML_OP_SSM_CONV && n->src[2] != nullptr) {
            const ggml_tensor * s2 = n->src[2];
            h2 = ggml_sycl_mix64(h2, (uintptr_t) s2 ^ (uintptr_t) s2->data ^ ((uint64_t) s2->ne[0] << 1));
        }
        if (n->op == GGML_OP_GET_ROWS || n->op == GGML_OP_FILL || n->op == GGML_OP_TOP_K_MASK ||
            n->op == GGML_OP_CUSTOM || n->op == GGML_OP_CONCAT || n->op == GGML_OP_RMS_NORM ||
            n->op == GGML_OP_SCALE || n->op == GGML_OP_CPY || n->op == GGML_OP_CONT) {
            h2 = ggml_sycl_mix64(h2, (uint64_t) ggml_node_get_use_count(cgraph, k) ^
                                     ((uint64_t) (uint32_t) n->op_params[1] << 16) ^
                                     ((uint64_t) (uint32_t) n->op_params[2] << 40));
        }
    }
    out_fp1 = h1;
    out_fp2 = h2;
}

static void ggml_backend_sycl_graph_compute_impl(ggml_backend_sycl_context * sycl_ctx, ggml_cgraph * cgraph) {
    ggml_sycl_settle_layouts(cgraph);
    sycl_ctx->q8_1_cache.invalidate();
    struct q8_1_end_guard {
        ggml_backend_sycl_context * ctx;
        ~q8_1_end_guard() { ctx->q8_1_cache.invalidate(); }
    } q8_end { sycl_ctx };
    static const int op_prof_en = ggml_sycl_get_env("GGML_SYCL_OP_PROF", 0);
    struct sycl_op_prof_table {
        std::mutex mu;
        struct entry { int64_t calls = 0; double ms = 0.0; };
        std::unordered_map<std::string, entry> stats;
        int64_t graphs = 0;
        ~sycl_op_prof_table() {
            if (stats.empty()) return;
            std::vector<std::pair<std::string, entry>> rows(stats.begin(), stats.end());
            std::sort(rows.begin(), rows.end(), [](const auto & a, const auto & b) { return a.second.ms > b.second.ms; });
            double tot = 0.0;
            for (const auto & r : rows) tot += r.second.ms;
            fprintf(stderr, "\n=== GGML_SYCL_OP_PROF (SYCL0 graphs=%lld total=%.2f ms) ===\n", (long long) graphs, tot);
            for (size_t k = 0; k < std::min<size_t>(rows.size(), 50); ++k) {
                const auto & r = rows[k];
                fprintf(stderr, "  %-42s calls=%6lld  total=%8.2f ms  avg=%6.3f ms (%5.1f%%)\n",
                        r.first.c_str(), (long long) r.second.calls, r.second.ms,
                        r.second.calls ? r.second.ms / r.second.calls : 0.0,
                        tot > 0.0 ? 100.0 * r.second.ms / tot : 0.0);
            }
        }
    };
    static sycl_op_prof_table op_prof_tbl;
    static std::atomic<int64_t> op_prof_gcount{0};
    bool do_op_prof = false;
    if (op_prof_en > 0 && sycl_ctx->device == 0 && !g_ggml_sycl_recording_graph) {
        const int64_t gidx = op_prof_gcount.fetch_add(1, std::memory_order_relaxed);
        if (gidx >= op_prof_en) {
            do_op_prof = true;
            std::lock_guard<std::mutex> lk(op_prof_tbl.mu);
            op_prof_tbl.graphs++;
        }
    }
    static const int use_prescan_cache = ggml_sycl_get_env("GGML_SYCL_PRESCAN_CACHE", 1);
    struct ggml_sycl_prescan_cache_tls {
        std::unordered_map<const ggml_cgraph *, ggml_sycl_prescan_plan> plans;
    };
    thread_local ggml_sycl_prescan_cache_tls tls_prescan_cache;
    ggml_sycl_prescan_plan local_plan;
    ggml_sycl_prescan_plan * plan_ptr = &local_plan;
    bool prescan_hit = false;
    uint64_t fp1 = 0, fp2 = 0;
    if (use_prescan_cache) {
        ggml_sycl_prescan_fingerprint(cgraph, fp1, fp2);
        auto it = tls_prescan_cache.plans.find(cgraph);
        if (it != tls_prescan_cache.plans.end() &&
            it->second.n_nodes == cgraph->n_nodes &&
            it->second.fp1 == fp1 && it->second.fp2 == fp2) {
            plan_ptr = &it->second;
            prescan_hit = true;
        } else {
            if (tls_prescan_cache.plans.size() >= 4096) {
                tls_prescan_cache.plans.clear();
            }
            plan_ptr = &tls_prescan_cache.plans[cgraph];
            *plan_ptr = ggml_sycl_prescan_plan{};
            plan_ptr->fp1 = fp1;
            plan_ptr->fp2 = fp2;
            plan_ptr->n_nodes = cgraph->n_nodes;
        }
    }
    ggml_sycl_prescan_plan & plan = *plan_ptr;
    auto & skip_conv_get_rows      = plan.skip_conv_get_rows;
    auto & const_fill_consumer_val = plan.const_fill_consumer_val;
    auto & li_get_rows_map         = plan.li_get_rows_map;
    auto & fa_qsa_tkm_map          = plan.fa_qsa_tkm_map;
    auto & fa_qsa_rows_map         = plan.fa_qsa_rows_map;
    auto & gdn_prologue_map        = plan.gdn_prologue_map;
    auto & conv_replay_at_conv     = plan.conv_replay_at_conv;

    if (!prescan_hit) {
    // Convert tiled weights before node 0 submits any kernel so Meta TP=2 never waits mid-graph after AllReduce.
    if (!g_ggml_sycl_recording_graph) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const ggml_tensor * node = cgraph->nodes[i];
            if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_sycl_is_view_or_noop(node)) {
                continue;
            }
            ggml_sycl_prepare_hyper_connection(*sycl_ctx, cgraph, i);
            ggml_sycl_prepare_dflash(*sycl_ctx, cgraph, i);
            if (node->op == GGML_OP_MUL_MAT_ID) {
                ggml_sycl_prepare_moe_tiles(*sycl_ctx, cgraph, i);
            }
        }
    }
    // Reserve nodes owned by k8 Xe2 fusions so legacy prescan skips do not clobber them.
    std::vector<uint8_t> k8_owned((size_t) cgraph->n_nodes, 0);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (ggml_sycl_is_idle(cgraph->nodes[i])) {
            continue;
        }
        int nk = ggml_sycl_match_dflash(*sycl_ctx, cgraph, i);
        if (nk == 0) nk = ggml_sycl_match_delta_net(*sycl_ctx, cgraph, i);
        if (nk == 0) nk = ggml_sycl_match_hyper_connection(*sycl_ctx, cgraph, i);
        if (nk == 0) nk = ggml_sycl_match_moe_tiles(*sycl_ctx, cgraph, i);
        if (nk == 0) nk = ggml_sycl_match_heads(*sycl_ctx, cgraph, i);
        if (nk == 0) nk = ggml_sycl_match_flash_attn_ext_few(*sycl_ctx, cgraph, i);
        if (nk == 0 && cgraph->nodes[i]->op == GGML_OP_LIGHTNING_INDEXER) nk = ggml_sycl_match_block_select(*sycl_ctx, cgraph, i);
        if (nk > 0) {
            for (int k = 0; k < nk && i + k < cgraph->n_nodes; ++k) {
                k8_owned[(size_t) (i + k)] = 1;
            }
            i += nk - 1;
        }
    }
    // Pre-scan conv_window matches that can read directly from cache[rs_s_copy[0]] so we can
    // safely elide build_rs() GET_ROWS nodes whose only non-empty consumers are disjoint conv_windows.
    if (g_ggml_sycl_fuse_conv_window && g_ggml_sycl_enable_fusion) {
        struct gr_conv_group {
            int                                     gr_idx        = -1;
            int                                     last_conv_idx = -1;
            const ggml_tensor *                     cache         = nullptr;
            std::vector<std::pair<int64_t,int64_t>> ranges;
            std::vector<const ggml_tensor *>        concats;
        };
        std::unordered_map<const ggml_tensor *, gr_conv_group> gr_groups;
        std::unordered_set<const ggml_tensor *>                matched_concats;
        std::unordered_set<const ggml_tensor *>                matched_cache_writers;
        auto tensor_base = [](const ggml_tensor * t) {
            while (t && t->view_src != nullptr) t = t->view_src;
            return t;
        };
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            if (k8_owned[(size_t) i]) continue;
            const ggml_tensor * n = cgraph->nodes[i];
            if (n->op != GGML_OP_CONCAT || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
            ggml_sycl_conv_window_match cm;
            if (!ggml_sycl_match_conv_window(cgraph, i, cm)) continue;
            if (cm.state_get_rows != nullptr) {
                auto & g = gr_groups[cm.state_get_rows];
                g.cache = tensor_base(cm.state_get_rows->src[0]);
                if (cm.last_idx > g.last_conv_idx) g.last_conv_idx = cm.last_idx;
                const int64_t r_beg = cm.state_chan_off;
                const int64_t r_end = r_beg + cm.concat->ne[1] * 3;
                g.ranges.push_back({ r_beg, r_end });
                g.concats.push_back(cm.concat);
                matched_concats.insert(cm.concat);
                if (cm.set_rows) matched_cache_writers.insert(cm.set_rows);
                for (int p = 0; p < cm.n_slots; ++p) if (cm.cpy[p]) matched_cache_writers.insert(cm.cpy[p]);
            }
            i = cm.last_idx;
        }
        if (!gr_groups.empty()) {
            std::unordered_map<const ggml_tensor *, int> non_cw_uses;
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * n = cgraph->nodes[i];
                auto it_self = gr_groups.find(n);
                if (it_self != gr_groups.end()) {
                    it_self->second.gr_idx = i;
                    continue;
                }
                if (ggml_sycl_is_view_or_noop(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
                if (matched_concats.count(n)) continue;
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (!n->src[s]) continue;
                    const ggml_tensor * b = tensor_base(n->src[s]);
                    if (gr_groups.count(b)) {
                        non_cw_uses[b]++;
                    }
                }
            }
            for (const auto & kv : gr_groups) {
                const ggml_tensor * gr = kv.first;
                const auto &        g  = kv.second;
                if (g.gr_idx < 0 || non_cw_uses.count(gr)) continue;
                bool ok = true;
                for (size_t a = 0; a < g.ranges.size() && ok; ++a) {
                    for (size_t b = a + 1; b < g.ranges.size(); ++b) {
                        if (g.ranges[a].first < g.ranges[b].second && g.ranges[b].first < g.ranges[a].second) {
                            ok = false;
                            break;
                        }
                    }
                }
                for (int k = g.gr_idx + 1; k <= g.last_conv_idx && ok; ++k) {
                    const ggml_tensor * n = cgraph->nodes[k];
                    if (ggml_sycl_is_view_or_noop(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
                    if (matched_cache_writers.count(n)) continue;
                    if (tensor_base(n) == g.cache ||
                        (n->op == GGML_OP_CPY && n->src[1] && tensor_base(n->src[1]) == g.cache) ||
                        (n->op == GGML_OP_SET_ROWS && n->src[2] && tensor_base(n->src[2]) == g.cache)) {
                        ok = false;
                    }
                }
                if (ok) {
                    skip_conv_get_rows.insert(gr);
                }
            }
        }
    }
    std::unordered_set<const ggml_tensor *> skip_const_fill;
    {
        static const int fuse_qsa = ggml_sycl_get_env("GGML_SYCL_FUSE_QSA", 15);
        if (g_ggml_sycl_enable_fusion && (fuse_qsa & 4)) {
            std::unordered_map<const ggml_tensor *, int> fill_idx;
            for (int k = 0; k < cgraph->n_nodes; ++k) {
                const ggml_tensor * n = cgraph->nodes[k];
                if (n->op == GGML_OP_FILL && (n->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                    !(n->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    (n->type == GGML_TYPE_F16 || n->type == GGML_TYPE_F32) &&
                    ggml_node_get_use_count(cgraph, k) == 1) {
                    fill_idx[n] = k;
                }
            }
            if (!fill_idx.empty()) {
                for (int k = 0; k < cgraph->n_nodes; ++k) {
                    const ggml_tensor * n = cgraph->nodes[k];
                    if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
                    if (n->op == GGML_OP_TOP_K_MASK && n->src[0] && n->src[0]->type == n->type) {
                        auto it = fill_idx.find(n->src[0]);
                        if (it != fill_idx.end() && it->second < k) {
                            skip_const_fill.insert(n->src[0]);
                            const_fill_consumer_val[n] = ggml_get_op_params_f32(n->src[0], 0);
                        }
                    } else if (n->op == GGML_OP_LIGHTNING_INDEXER && n->src[2] && n->src[2]->type == GGML_TYPE_F32) {
                        auto it = fill_idx.find(n->src[2]);
                        if (it != fill_idx.end() && it->second < k) {
                            skip_const_fill.insert(n->src[2]);
                            const_fill_consumer_val[n] = ggml_get_op_params_f32(n->src[2], 0);
                        }
                    }
                }
            }
        }
    }

    // Pre-scan GET_ROWS -> [optional RESHAPE] -> LIGHTNING_INDEXER fusion (read Q8_0/F16/etc. pooled K directly)
    std::unordered_set<const ggml_tensor *> skip_li_get_rows;
    {
        static const int fuse_li_gr = ggml_sycl_get_env("GGML_SYCL_FUSE_LI_GET_ROWS", 1);
        if (g_ggml_sycl_enable_fusion && fuse_li_gr) {
            auto tensor_base = [](const ggml_tensor * t) -> const ggml_tensor * {
                while (t && t->view_src) t = t->view_src;
                return t;
            };
            auto li_k_type_ok = [](ggml_type t) -> bool {
                return t == GGML_TYPE_F16 || t == GGML_TYPE_F32 || t == GGML_TYPE_BF16 ||
                       t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q5_1 || t == GGML_TYPE_Q5_0 ||
                       t == GGML_TYPE_Q4_1 || t == GGML_TYPE_Q4_0 || t == GGML_TYPE_IQ4_NL;
            };
            std::unordered_map<const ggml_tensor *, int> gr_idx;
            std::unordered_map<const ggml_tensor *, int> node_pos;
            for (int k = 0; k < cgraph->n_nodes; ++k) {
                const ggml_tensor * n = cgraph->nodes[k];
                node_pos[n] = k;
                if (n->op == GGML_OP_GET_ROWS && (n->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                    !(n->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    n->type == GGML_TYPE_F32 && n->ne[2] == 1 && n->ne[3] == 1 &&
                    n->src[0] && n->src[1] &&
                    li_k_type_ok(n->src[0]->type) &&
                    n->src[0]->ne[2] == 1 && n->src[0]->ne[3] == 1 &&
                    n->src[0]->nb[0] == ggml_type_size(n->src[0]->type) &&
                    n->src[1]->type == GGML_TYPE_I32 &&
                    n->src[1]->ne[1] == 1 && n->src[1]->ne[2] == 1 && n->src[1]->ne[3] == 1 &&
                    n->src[1]->nb[0] == sizeof(int32_t) &&
                    !ggml_backend_buffer_is_sycl_split(n->src[0]->buffer) &&
                    !ggml_backend_buffer_is_sycl_split(n->src[1]->buffer) &&
                    ggml_node_get_use_count(cgraph, k) == 1) {
                    gr_idx[n] = k;
                }
            }
            if (!gr_idx.empty()) {
                for (int k = 0; k < cgraph->n_nodes; ++k) {
                    const ggml_tensor * li = cgraph->nodes[k];
                    if (li->op != GGML_OP_LIGHTNING_INDEXER || (li->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                        continue;
                    }
                    const ggml_tensor * k_in = li->src[1];
                    if (!k_in || k_in->ne[1] != 1 || k_in->ne[3] != 1) {
                        continue;
                    }
                    const ggml_tensor * gr = k_in;
                    if (k_in->op == GGML_OP_RESHAPE && k_in->src[0] != nullptr) {
                        auto itp = node_pos.find(k_in);
                        if (itp == node_pos.end() || (k_in->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                            ggml_node_get_use_count(cgraph, itp->second) != 1) {
                            continue;
                        }
                        gr = k_in->src[0];
                    }
                    auto itg = gr_idx.find(gr);
                    if (itg == gr_idx.end() || itg->second >= k) {
                        continue;
                    }
                    if (gr->ne[0] != li->src[0]->ne[0] || gr->ne[1] != k_in->ne[2] || gr->src[1]->ne[0] != k_in->ne[2]) {
                        continue;
                    }
                    const ggml_tensor * k_base   = tensor_base(gr->src[0]);
                    const ggml_tensor * idx_base = tensor_base(gr->src[1]);
                    auto aliases = [](const ggml_tensor * a, const ggml_tensor * b) -> bool {
                        return a && b && (a == b || ggml_sycl_ranges_overlap(a->data, ggml_nbytes(a), b->data, ggml_nbytes(b)));
                    };
                    bool safe = !aliases(li, gr->src[0]) && !aliases(li, gr->src[1]);
                    for (int j = itg->second + 1; j < k && safe; ++j) {
                        const ggml_tensor * nj = cgraph->nodes[j];
                        if (ggml_sycl_is_view_or_noop(nj) || (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                            continue;
                        }
                        const ggml_tensor * w0 = tensor_base(nj);
                        const ggml_tensor * w1 = (nj->op == GGML_OP_CPY && nj->src[1]) ? tensor_base(nj->src[1]) : nullptr;
                        const ggml_tensor * w2 = (nj->op == GGML_OP_SET_ROWS && nj->src[2]) ? tensor_base(nj->src[2]) : nullptr;
                        if (aliases(w0, k_base) || aliases(w1, k_base) || aliases(w2, k_base) ||
                            aliases(w0, idx_base) || aliases(w1, idx_base) || aliases(w2, idx_base)) {
                            safe = false;
                            break;
                        }
                    }
                    if (safe) {
                        skip_li_get_rows.insert(gr);
                        li_get_rows_map[li] = { gr->src[0], gr->src[1] };
                    }
                }
            }
        }
    }

    // Pre-scan TOP_K_MASK(const 0.0f) -> [optional RESHAPE] -> FLASH_ATTN_EXT direct QSA bypass
    // and ggml_internal_top_k_rows (I32 + F16) -> FLASH_ATTN_EXT(kv_rows) direct QSA bypass
    std::unordered_set<const ggml_tensor *> skip_qsa_tkm;
    {
        static const int fuse_qsa_tkm_fa = ggml_sycl_get_env("GGML_SYCL_FUSE_QSA_TKM_FA", 1);
        if (g_ggml_sycl_enable_fusion && fuse_qsa_tkm_fa) {
            auto tensor_base = [](const ggml_tensor * t) -> const ggml_tensor * {
                while (t && t->view_src) t = t->view_src;
                return t;
            };
            std::unordered_map<const ggml_tensor *, int> tkm_idx;
            std::unordered_map<const ggml_tensor *, int> node_pos;
            for (int k = 0; k < cgraph->n_nodes; ++k) {
                const ggml_tensor * n = cgraph->nodes[k];
                node_pos[n] = k;
                const bool mask_const_zero = n->src[0] && n->src[0]->op == GGML_OP_FILL &&
                                             ggml_get_op_params_f32(n->src[0], 0) == 0.0f;
                const bool mask_f16        = n->src[0] && n->src[0]->type == GGML_TYPE_F16 &&
                                             n->src[2] == nullptr && n->src[3] == nullptr && n->src[4] == nullptr;
                if (!k8_owned[(size_t) k] && n->op == GGML_OP_TOP_K_MASK && (n->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                    !(n->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    (mask_const_zero || mask_f16) &&
                    ggml_node_get_use_count(cgraph, k) == 1) {
                    tkm_idx[n] = k;
                }
            }
            if (!tkm_idx.empty()) {
                for (int k = 0; k < cgraph->n_nodes; ++k) {
                    const ggml_tensor * fa = cgraph->nodes[k];
                    if (k8_owned[(size_t) k] || fa->op != GGML_OP_FLASH_ATTN_EXT || (fa->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || !fa->src[3] ||
                        ggml_sycl_flash_attn_ext_few_supported(sycl_ctx->device, fa)) {
                        continue;
                    }
                    const ggml_tensor * m_in = fa->src[3];
                    const ggml_tensor * tkm  = m_in;
                    if (m_in->op == GGML_OP_RESHAPE && m_in->src[0] != nullptr) {
                        auto itp = node_pos.find(m_in);
                        if (itp == node_pos.end() || (m_in->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                            ggml_node_get_use_count(cgraph, itp->second) != 1) {
                            continue;
                        }
                        tkm = m_in->src[0];
                    }
                    auto itt = tkm_idx.find(tkm);
                    if (itt == tkm_idx.end() || itt->second >= k) {
                        continue;
                    }
                    if (!ggml_sycl_flash_attn_ext_qsa_direct_supported(sycl_ctx->device, fa, tkm)) {
                        continue;
                    }
                    // Verify no compute node between tkm and fa (or fa itself) aliases/overwrites top_k/score/blocks/extra.
                    auto aliases = [](const ggml_tensor * a, const ggml_tensor * b) -> bool {
                        return a && b && (a == b || ggml_sycl_ranges_overlap(a->data, ggml_nbytes(a), b->data, ggml_nbytes(b)));
                    };
                    const bool mask_const_zero = tkm->src[0] && tkm->src[0]->op == GGML_OP_FILL &&
                                                 ggml_get_op_params_f32(tkm->src[0], 0) == 0.0f;
                    const ggml_tensor * mask_dep = mask_const_zero ? nullptr : tkm->src[0];
                    const ggml_tensor * deps[5] = {
                        tensor_base(mask_dep),
                        tensor_base(tkm->src[1]),
                        tensor_base(tkm->src[2]),
                        tensor_base(tkm->src[3]),
                        tensor_base(tkm->src[4]),
                    };
                    bool safe = !aliases(fa, mask_dep) &&
                                !aliases(fa, tkm->src[1]) && !aliases(fa, tkm->src[2]) &&
                                !aliases(fa, tkm->src[3]) && !aliases(fa, tkm->src[4]);
                    for (int j = itt->second + 1; j < k && safe; ++j) {
                        const ggml_tensor * nj = cgraph->nodes[j];
                        if (ggml_sycl_is_view_or_noop(nj) || (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                            continue;
                        }
                        const ggml_tensor * w0 = tensor_base(nj);
                        const ggml_tensor * w1 = (nj->op == GGML_OP_CPY && nj->src[1]) ? tensor_base(nj->src[1]) : nullptr;
                        const ggml_tensor * w2 = (nj->op == GGML_OP_SET_ROWS && nj->src[2]) ? tensor_base(nj->src[2]) : nullptr;
                        for (const ggml_tensor * d : deps) {
                            if (aliases(w0, d) || aliases(w1, d) || aliases(w2, d)) {
                                safe = false;
                                break;
                            }
                        }
                    }
                    if (safe) {
                        skip_qsa_tkm.insert(tkm);
                        fa_qsa_tkm_map[fa] = tkm;
                    }
                }
            }
            static const int fuse_qsa_rows = ggml_sycl_get_env("GGML_SYCL_FUSE_QSA_ROWS_FA", 1);
            if (fuse_qsa_rows) {
                auto is_tkr = [](const ggml_tensor * t) -> bool {
                    if (!t || t->op != GGML_OP_CUSTOM) {
                        return false;
                    }
                    const char * id = ggml_internal_op_id(t);
                    return id != nullptr && std::strcmp(id, "ggml_internal_top_k_rows") == 0;
                };
                std::unordered_map<const ggml_tensor *, int> tkr_idx;
                for (int k = 0; k < cgraph->n_nodes; ++k) {
                    const ggml_tensor * n = cgraph->nodes[k];
                    if (!k8_owned[(size_t) k] && is_tkr(n) && (n->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                        !(n->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                        ggml_node_get_use_count(cgraph, k) == 1) {
                        tkr_idx[n] = k;
                    }
                }
                if (!tkr_idx.empty()) {
                    auto aliases = [](const ggml_tensor * a, const ggml_tensor * b) -> bool {
                        return a && b && (a == b || ggml_sycl_ranges_overlap(a->data, ggml_nbytes(a), b->data, ggml_nbytes(b)));
                    };
                    for (int k = 0; k < cgraph->n_nodes; ++k) {
                        const ggml_tensor * fa = cgraph->nodes[k];
                        if (k8_owned[(size_t) k] || fa->op != GGML_OP_FLASH_ATTN_EXT || (fa->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                            !fa->src[3] || !fa->src[5] || ggml_sycl_flash_attn_ext_few_supported(sycl_ctx->device, fa)) {
                            continue;
                        }
                        const ggml_tensor * r_node = fa->src[5];
                        const ggml_tensor * m_in   = fa->src[3];
                        const ggml_tensor * m_node = m_in;
                        if (m_in->op == GGML_OP_RESHAPE && m_in->src[0] != nullptr) {
                            auto itp = node_pos.find(m_in);
                            if (itp == node_pos.end() || (m_in->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                                ggml_node_get_use_count(cgraph, itp->second) != 1) {
                                continue;
                            }
                            m_node = m_in->src[0];
                        }
                        auto itr = tkr_idx.find(r_node);
                        auto itm = tkr_idx.find(m_node);
                        if (itr == tkr_idx.end() || itm == tkr_idx.end() || itr->second >= k || itm->second >= k) {
                            continue;
                        }
                        if (!ggml_sycl_flash_attn_ext_qsa_rows_direct_supported(sycl_ctx->device, fa, r_node, m_node)) {
                            continue;
                        }
                        const ggml_tensor * deps[4] = {
                            tensor_base(r_node->src[0]),
                            tensor_base(r_node->src[1]),
                            tensor_base(r_node->src[2]),
                            tensor_base(r_node->src[3]),
                        };
                        bool safe = !aliases(fa, r_node->src[0]) && !aliases(fa, r_node->src[1]) &&
                                    !aliases(fa, r_node->src[2]) && !aliases(fa, r_node->src[3]);
                        const int first_idx = std::min(itr->second, itm->second);
                        for (int j = first_idx + 1; j < k && safe; ++j) {
                            const ggml_tensor * nj = cgraph->nodes[j];
                            if (ggml_sycl_is_view_or_noop(nj) || (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                                continue;
                            }
                            const ggml_tensor * w0 = tensor_base(nj);
                            const ggml_tensor * w1 = (nj->op == GGML_OP_CPY && nj->src[1]) ? tensor_base(nj->src[1]) : nullptr;
                            const ggml_tensor * w2 = (nj->op == GGML_OP_SET_ROWS && nj->src[2]) ? tensor_base(nj->src[2]) : nullptr;
                            for (const ggml_tensor * d : deps) {
                                if (aliases(w0, d) || aliases(w1, d) || aliases(w2, d)) {
                                    safe = false;
                                    break;
                                }
                            }
                        }
                        if (safe) {
                            skip_qsa_tkm.insert(r_node);
                            skip_qsa_tkm.insert(m_node);
                            fa_qsa_rows_map[fa] = { r_node, m_node };
                        }
                    }
                }
            }
        }
    }

    // Pre-scan GDN prologue (q/k RMS_NORM+SCALE) and direct pending-cache replay (GET_ROWS spk/spv/spgb -> GDN)
    std::unordered_set<const ggml_tensor *> skip_gdn_prologue_nodes;
    std::unordered_set<const ggml_tensor *> skip_gdn_pend_get_rows;
    {
        static const int fuse_gdn_pro  = ggml_sycl_get_env("GGML_SYCL_GDN_PROLOGUE", 1);
        static const int fuse_gdn_pend = ggml_sycl_get_env("GGML_SYCL_GDN_DIRECT_PEND", 1);
        if (g_ggml_sycl_enable_fusion && (fuse_gdn_pro || fuse_gdn_pend)) {
            auto tensor_base = [](const ggml_tensor * t) -> const ggml_tensor * {
                while (t && t->view_src) t = t->view_src;
                return t;
            };
            std::unordered_map<const ggml_tensor *, int> node_pos;
            for (int k = 0; k < cgraph->n_nodes; ++k) {
                node_pos[cgraph->nodes[k]] = k;
            }
            for (int k = 0; k < cgraph->n_nodes; ++k) {
                ggml_tensor * gdn = cgraph->nodes[k];
                if (gdn->op != GGML_OP_GATED_DELTA_NET || (gdn->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                    gdn->type != GGML_TYPE_F32) {
                    continue;
                }
                ggml_sycl_gated_delta_net_fused_cache fcache;
                const int cache_skip = ggml_sycl_try_gdn_cache_fusion(cgraph, k, fcache);

                ggml_sycl_gated_delta_net_prologue pro;
                const ggml_tensor * pro_skip_nodes[5] = {};
                const ggml_tensor * pend_gr_nodes[3]  = {};

                // Helper: verify tensor `t` (index `t_pos`) is used ONLY by gdn (and optionally fused in_dst[in_idx] inside (k, k+cache_skip])
                auto check_gdn_or_fcache_only = [&](const ggml_tensor * t, int t_pos, int in_idx) -> bool {
                    if (ggml_node_get_use_count(cgraph, t_pos) == 1) {
                        return true;
                    }
                    if (!(cache_skip > 0 && fcache.in_dst[in_idx] != nullptr)) {
                        return false;
                    }
                    for (int u = 0; u < cgraph->n_nodes; ++u) {
                        const ggml_tensor * nu = cgraph->nodes[u];
                        bool uses_t = false;
                        for (int s = 0; s < GGML_MAX_SRC; ++s) {
                            if (nu->src[s] == t) uses_t = true;
                        }
                        if (!uses_t || u == k) continue;
                        if (u > k && u <= k + cache_skip) {
                            if (nu->op == GGML_OP_VIEW) {
                                for (int v = 0; v < cgraph->n_nodes; ++v) {
                                    const ggml_tensor * nv = cgraph->nodes[v];
                                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                                        if (nv->src[s] == nu && !(v > k && v <= k + cache_skip)) {
                                            return false;
                                        }
                                    }
                                }
                            }
                        } else {
                            return false;
                        }
                    }
                    return true;
                };

                // 1) Try q/k RMS_NORM + SCALE prologue fusion (plus GDP T>=2 RESHAPE + raw_v CONT bypass)
                if (fuse_gdn_pro && ggml_sycl_gated_delta_net_esimd_prologue_supported(sycl_ctx->device, gdn, true, false)) {
                    static const int fuse_gdn_pro_t2 = ggml_sycl_get_env("GGML_SYCL_GDN_PROLOGUE_T2", 1);
                    const ggml_tensor * gq = gdn->src[0];
                    const ggml_tensor * gk = gdn->src[1];
                    const ggml_tensor * gv = gdn->src[2];
                    const bool is_gdp_rect_s1 = (gq && gk && gv &&
                                                 gk->ne[0] == 128 && gv->ne[0] == 64 &&
                                                 gv->ne[2] == 3 * gq->ne[2] && gv->ne[3] == 1);
                    const bool rsh_qk = fuse_gdn_pro_t2 && is_gdp_rect_s1 &&
                                        gq->op == GGML_OP_RESHAPE && gk->op == GGML_OP_RESHAPE &&
                                        gq->src[0] != nullptr && gk->src[0] != nullptr &&
                                        !(gq->flags & GGML_TENSOR_FLAG_OUTPUT) && !(gk->flags & GGML_TENSOR_FLAG_OUTPUT);
                    const ggml_tensor * sc_q = rsh_qk ? gq->src[0] : gq;
                    const ggml_tensor * sc_k = rsh_qk ? gk->src[0] : gk;
                    if (sc_q && sc_k && sc_q->op == GGML_OP_SCALE && sc_k->op == GGML_OP_SCALE &&
                        sc_q->src[0] && sc_k->src[0] &&
                        sc_q->src[0]->op == GGML_OP_RMS_NORM && sc_k->src[0]->op == GGML_OP_RMS_NORM &&
                        sc_q != sc_k) {
                        const ggml_tensor * rms_q = sc_q->src[0];
                        const ggml_tensor * rms_k = sc_k->src[0];
                        const ggml_tensor * raw_q = rms_q->src[0];
                        const ggml_tensor * raw_k = rms_k->src[0];
                        auto it_rq = node_pos.find(rms_q);
                        auto it_sq = node_pos.find(sc_q);
                        auto it_rk = node_pos.find(rms_k);
                        auto it_sk = node_pos.find(sc_k);
                        auto it_gq = node_pos.find(gq);
                        auto it_gk = node_pos.find(gk);
                        const bool rsh_shape_ok = !rsh_qk || (
                            it_gq != node_pos.end() && it_gk != node_pos.end() &&
                            ggml_node_get_use_count(cgraph, it_gq->second) == 1 &&
                            raw_q && raw_k &&
                            raw_q->ne[0] == 128 && raw_q->ne[1] == gq->ne[1] && raw_q->ne[2] == 1 && raw_q->ne[3] == gq->ne[2] &&
                            raw_k->ne[0] == 128 && raw_k->ne[1] == gk->ne[1] && raw_k->ne[2] == 3 && raw_k->ne[3] == gq->ne[2]);
                        if (rsh_shape_ok && raw_q && raw_k &&
                            it_rq != node_pos.end() && it_sq != node_pos.end() &&
                            it_rk != node_pos.end() && it_sk != node_pos.end() &&
                            it_rq->second < it_sq->second && it_sq->second < k &&
                            it_rk->second < it_sk->second && it_sk->second < k &&
                            !(rms_q->flags & GGML_TENSOR_FLAG_OUTPUT) && !(sc_q->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            !(rms_k->flags & GGML_TENSOR_FLAG_OUTPUT) && !(sc_k->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            ggml_node_get_use_count(cgraph, it_rq->second) == 1 &&
                            ggml_node_get_use_count(cgraph, it_sq->second) == 1 &&
                            ggml_node_get_use_count(cgraph, it_rk->second) == 1 &&
                            (!rsh_qk || ggml_node_get_use_count(cgraph, it_sk->second) == 1) &&
                            raw_q->type == GGML_TYPE_F32 && raw_k->type == GGML_TYPE_F32 &&
                            raw_q->nb[0] == sizeof(float) && raw_k->nb[0] == sizeof(float) &&
                            ggml_are_same_shape(raw_q, sc_q) && ggml_are_same_shape(raw_k, sc_k) &&
                            ((uintptr_t) raw_q->data % 16) == 0 && ((uintptr_t) raw_k->data % 16) == 0 &&
                            (raw_q->nb[1] % 16) == 0 && (raw_q->nb[2] % 16) == 0 && (raw_q->nb[3] % 16) == 0 &&
                            (raw_k->nb[1] % 16) == 0 && (raw_k->nb[2] % 16) == 0 && (raw_k->nb[3] % 16) == 0) {
                            float eps_q = 0.0f, eps_k = 0.0f, s_q = 1.0f, s_k = 1.0f, b_q = 0.0f, b_k = 0.0f;
                            memcpy(&eps_q, rms_q->op_params, sizeof(float));
                            memcpy(&eps_k, rms_k->op_params, sizeof(float));
                            memcpy(&s_q,   sc_q->op_params,  sizeof(float));
                            memcpy(&s_k,   sc_k->op_params,  sizeof(float));
                            memcpy(&b_q,   (const float *) sc_q->op_params + 1, sizeof(float));
                            memcpy(&b_k,   (const float *) sc_k->op_params + 1, sizeof(float));
                            if (eps_q == eps_k && s_q == s_k && b_q == 0.0f && b_k == 0.0f) {
                                const bool sc_k_ok = rsh_qk
                                    ? check_gdn_or_fcache_only(gk, it_gk->second, 0)
                                    : check_gdn_or_fcache_only(sc_k, it_sk->second, 0);
                                if (sc_k_ok) {
                                    // Verify no compute node between rms_q/rms_k and gdn overwrites raw_q or raw_k
                                    const ggml_tensor * rq_base = tensor_base(raw_q);
                                    const ggml_tensor * rk_base = tensor_base(raw_k);
                                    bool safe = true;
                                    const int first_pos = std::min(it_rq->second, it_rk->second);
                                    for (int j = first_pos + 1; j < k && safe; ++j) {
                                        const ggml_tensor * nj = cgraph->nodes[j];
                                        if (ggml_sycl_is_view_or_noop(nj) || (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                                            continue;
                                        }
                                        if (nj == rms_q || nj == sc_q || nj == rms_k || nj == sc_k) {
                                            continue;
                                        }
                                        const ggml_tensor * w0 = tensor_base(nj);
                                        const ggml_tensor * w1 = (nj->op == GGML_OP_CPY && nj->src[1]) ? tensor_base(nj->src[1]) : nullptr;
                                        const ggml_tensor * w2 = (nj->op == GGML_OP_SET_ROWS && nj->src[2]) ? tensor_base(nj->src[2]) : nullptr;
                                        auto ov = [](const ggml_tensor * a, const ggml_tensor * b) -> bool {
                                            return a && b && (a == b || ggml_sycl_ranges_overlap(a->data, ggml_nbytes(a), b->data, ggml_nbytes(b)));
                                        };
                                        if (ov(w0, rq_base) || ov(w1, rq_base) || ov(w2, rq_base) ||
                                            ov(w0, rk_base) || ov(w1, rk_base) || ov(w2, rk_base) ||
                                            ov(nj, raw_q)   || ov(nj, raw_k)) {
                                            safe = false;
                                        }
                                    }
                                    if (safe &&
                                        !ggml_sycl_ranges_overlap(gdn->data, ggml_nbytes(gdn), raw_q->data, ggml_nbytes(raw_q)) &&
                                        !ggml_sycl_ranges_overlap(gdn->data, ggml_nbytes(gdn), raw_k->data, ggml_nbytes(raw_k))) {
                                        pro.use_qk_norm = true;
                                        pro.raw_q       = (const float *) raw_q->data;
                                        pro.raw_k       = (const float *) raw_k->data;
                                        if (rsh_qk) {
                                            pro.sq1    = raw_q->nb[1] / sizeof(float);
                                            pro.sq2    = raw_q->nb[3] / sizeof(float);
                                            pro.sq3    = 0;
                                            pro.sk1    = raw_k->nb[1] / sizeof(float);
                                            pro.sk2    = raw_k->nb[2] / sizeof(float);
                                            pro.sk_tok = raw_k->nb[3] / sizeof(float);
                                            pro.sk3    = 0;
                                        } else {
                                            pro.sq1    = raw_q->nb[1] / sizeof(float);
                                            pro.sq2    = raw_q->nb[2] / sizeof(float);
                                            pro.sq3    = raw_q->nb[3] / sizeof(float);
                                            pro.sk1    = raw_k->nb[1] / sizeof(float);
                                            pro.sk2    = raw_k->nb[2] / sizeof(float);
                                            pro.sk_tok = 0;
                                            pro.sk3    = raw_k->nb[3] / sizeof(float);
                                        }
                                        pro.eps           = eps_q;
                                        pro.qk_scale      = s_q;
                                        pro_skip_nodes[0] = rms_q;
                                        pro_skip_nodes[1] = sc_q;
                                        pro_skip_nodes[2] = rms_k;
                                        pro_skip_nodes[3] = sc_k;
                                    }
                                }
                            }
                        }
                    }

                    // 1b) Bypass CONT on strided raw_v for GDP T>=2 (s==1): RESHAPE([64,H,3*T,1]) <- CONT <- VIEW([64,H,3,T])
                    if (fuse_gdn_pro_t2 && is_gdp_rect_s1 &&
                        gv->op == GGML_OP_RESHAPE && gv->src[0] != nullptr &&
                        gv->src[0]->op == GGML_OP_CONT && gv->src[0]->src[0] != nullptr &&
                        !(gv->flags & GGML_TENSOR_FLAG_OUTPUT) && !(gv->src[0]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                        const ggml_tensor * cont_v = gv->src[0];
                        const ggml_tensor * raw_v  = cont_v->src[0];
                        auto it_gv = node_pos.find(gv);
                        auto it_cv = node_pos.find(cont_v);
                        if (it_gv != node_pos.end() && it_cv != node_pos.end() && it_cv->second < k &&
                            ggml_node_get_use_count(cgraph, it_cv->second) == 1 &&
                            check_gdn_or_fcache_only(gv, it_gv->second, 1) &&
                            raw_v->type == GGML_TYPE_F32 && raw_v->nb[0] == sizeof(float) &&
                            raw_v->ne[0] == 64 && raw_v->ne[1] == gv->ne[1] && raw_v->ne[2] == 3 && raw_v->ne[3] == gq->ne[2] &&
                            ((uintptr_t) raw_v->data % 16) == 0 &&
                            (raw_v->nb[1] % 16) == 0 && (raw_v->nb[2] % 16) == 0 && (raw_v->nb[3] % 16) == 0) {
                            const ggml_tensor * rv_base = tensor_base(raw_v);
                            bool safe_v = !ggml_sycl_ranges_overlap(gdn->data, ggml_nbytes(gdn), raw_v->data, ggml_nbytes(raw_v));
                            for (int j = it_cv->second + 1; j < k && safe_v; ++j) {
                                const ggml_tensor * nj = cgraph->nodes[j];
                                if (ggml_sycl_is_view_or_noop(nj) || (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                                    continue;
                                }
                                if (nj == cont_v || nj == pro_skip_nodes[0] || nj == pro_skip_nodes[1] ||
                                    nj == pro_skip_nodes[2] || nj == pro_skip_nodes[3]) {
                                    continue;
                                }
                                const ggml_tensor * w0 = tensor_base(nj);
                                const ggml_tensor * w1 = (nj->op == GGML_OP_CPY && nj->src[1]) ? tensor_base(nj->src[1]) : nullptr;
                                const ggml_tensor * w2 = (nj->op == GGML_OP_SET_ROWS && nj->src[2]) ? tensor_base(nj->src[2]) : nullptr;
                                auto ov = [](const ggml_tensor * a, const ggml_tensor * b) -> bool {
                                    return a && b && (a == b || ggml_sycl_ranges_overlap(a->data, ggml_nbytes(a), b->data, ggml_nbytes(b)));
                                };
                                if (ov(w0, rv_base) || ov(w1, rv_base) || ov(w2, rv_base) || ov(nj, raw_v)) {
                                    safe_v = false;
                                }
                            }
                            if (safe_v) {
                                pro.use_raw_v     = true;
                                pro.raw_v         = (const float *) raw_v->data;
                                pro.sv1           = raw_v->nb[1] / sizeof(float);
                                pro.sv2           = raw_v->nb[2] / sizeof(float);
                                pro.sv_tok        = raw_v->nb[3] / sizeof(float);
                                pro.sv3           = 0;
                                pro_skip_nodes[4] = cont_v;
                            }
                        }
                    }
                }

                // 2) Try direct pending-cache replay (bypass GET_ROWS spk/spv/spgb when n_seqs == 1 and H/neqk1 <= 2)
                if (fuse_gdn_pend && gdn->src[6] != nullptr &&
                    ggml_sycl_gated_delta_net_esimd_prologue_supported(sycl_ctx->device, gdn, pro.use_qk_norm, true)) {
                    auto unwrap_gr = [&](const ggml_tensor * t) -> const ggml_tensor * {
                        if (!t) return nullptr;
                        if (t->op == GGML_OP_RESHAPE && t->src[0] != nullptr) {
                            auto itp = node_pos.find(t);
                            if (itp == node_pos.end() || (t->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                                ggml_node_get_use_count(cgraph, itp->second) != 1) {
                                return nullptr;
                            }
                            t = t->src[0];
                        }
                        if (t->op != GGML_OP_GET_ROWS || (t->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                            t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
                            t->ne[1] != 1 || t->ne[2] != 1 || t->ne[3] != 1) {
                            return nullptr;
                        }
                        auto itg = node_pos.find(t);
                        if (itg == node_pos.end() || itg->second >= k ||
                            ggml_node_get_use_count(cgraph, itg->second) != 1) {
                            return nullptr;
                        }
                        return t;
                    };
                    const ggml_tensor * gr_k  = unwrap_gr(gdn->src[6]);
                    const ggml_tensor * gr_v  = unwrap_gr(gdn->src[7]);
                    const ggml_tensor * gr_gb = unwrap_gr(gdn->src[8]);
                    if (gr_k && gr_v && gr_gb &&
                        gr_k->src[1] != nullptr && gr_k->src[1] == gr_v->src[1] && gr_k->src[1] == gr_gb->src[1] &&
                        gr_k->src[1]->type == GGML_TYPE_I32 && gr_k->src[1]->ne[0] == 1 &&
                        gr_k->src[1]->ne[1] == 1 && gr_k->src[1]->ne[2] == 1 && gr_k->src[1]->ne[3] == 1 &&
                        gr_k->src[1]->nb[0] == sizeof(int32_t) &&
                        gr_k->src[0] && gr_v->src[0] && gr_gb->src[0] &&
                        gr_k->src[0]->type == GGML_TYPE_F32 && gr_v->src[0]->type == GGML_TYPE_F32 && gr_gb->src[0]->type == GGML_TYPE_F32 &&
                        gr_k->src[0]->nb[0] == sizeof(float) && gr_v->src[0]->nb[0] == sizeof(float) && gr_gb->src[0]->nb[0] == sizeof(float) &&
                        gr_k->src[0]->ne[0] == gr_k->ne[0] && gr_v->src[0]->ne[0] == gr_v->ne[0] && gr_gb->src[0]->ne[0] == gr_gb->ne[0] &&
                        ((uintptr_t) gr_k->src[0]->data % 16) == 0 && (gr_k->src[0]->nb[1] % 16) == 0 &&
                        ((uintptr_t) gr_v->src[0]->data % 16) == 0 && (gr_v->src[0]->nb[1] % 16) == 0 &&
                        (gr_gb->src[0]->nb[1] % sizeof(float)) == 0 &&
                        !ggml_backend_buffer_is_sycl_split(gr_k->src[0]->buffer) &&
                        !ggml_backend_buffer_is_sycl_split(gr_v->src[0]->buffer) &&
                        !ggml_backend_buffer_is_sycl_split(gr_gb->src[0]->buffer)) {
                        auto aliases = [](const ggml_tensor * a, const ggml_tensor * b) -> bool {
                            return a && b && (a == b || ggml_sycl_ranges_overlap(a->data, ggml_nbytes(a), b->data, ggml_nbytes(b)));
                        };
                        const ggml_tensor * bases[4] = {
                            tensor_base(gr_k->src[0]), tensor_base(gr_v->src[0]),
                            tensor_base(gr_gb->src[0]), tensor_base(gr_k->src[1])
                        };
                        const int first_gr = std::min({ node_pos[gr_k], node_pos[gr_v], node_pos[gr_gb] });
                        bool safe = !aliases(gdn, gr_k->src[0]) && !aliases(gdn, gr_v->src[0]) &&
                                    !aliases(gdn, gr_gb->src[0]) && !aliases(gdn, gr_k->src[1]);
                        for (int j = first_gr + 1; j < k && safe; ++j) {
                            const ggml_tensor * nj = cgraph->nodes[j];
                            if (ggml_sycl_is_view_or_noop(nj) || (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                                continue;
                            }
                            if (nj == gr_k || nj == gr_v || nj == gr_gb) continue;
                            const ggml_tensor * w0 = tensor_base(nj);
                            const ggml_tensor * w1 = (nj->op == GGML_OP_CPY && nj->src[1]) ? tensor_base(nj->src[1]) : nullptr;
                            const ggml_tensor * w2 = (nj->op == GGML_OP_SET_ROWS && nj->src[2]) ? tensor_base(nj->src[2]) : nullptr;
                            for (const ggml_tensor * b : bases) {
                                if (aliases(w0, b) || aliases(w1, b) || aliases(w2, b)) {
                                    safe = false;
                                    break;
                                }
                            }
                        }
                        if (safe) {
                            pro.use_direct_pend = true;
                            pro.pend_k          = (const float *) gr_k->src[0]->data;
                            pro.pend_v          = (const float *) gr_v->src[0]->data;
                            pro.pend_gb         = (const float *) gr_gb->src[0]->data;
                            pro.pend_rows       = (const int32_t *) gr_k->src[1]->data;
                            pro.psk3            = gr_k->src[0]->nb[1] / sizeof(float);
                            pro.psv3            = gr_v->src[0]->nb[1] / sizeof(float);
                            pro.psg3            = gr_gb->src[0]->nb[1] / sizeof(float);
                            pend_gr_nodes[0]    = gr_k;
                            pend_gr_nodes[1]    = gr_v;
                            pend_gr_nodes[2]    = gr_gb;
                        }
                    }
                }

                if (pro.use_qk_norm || pro.use_raw_v || pro.use_direct_pend) {
                    for (const ggml_tensor * pn : pro_skip_nodes) {
                        if (pn != nullptr) {
                            skip_gdn_prologue_nodes.insert(pn);
                        }
                    }
                    if (pro.use_direct_pend) {
                        for (const ggml_tensor * gn : pend_gr_nodes) {
                            skip_gdn_pend_get_rows.insert(gn);
                        }
                    }
                    gdn_prologue_map[gdn] = pro;
                }
            }
        }
    }

    // Pre-scan build_conv_state_replay() + SSM_CONV [+ ADD] [+ SILU] matches
    std::unordered_set<const ggml_tensor *>                     skip_conv_replay_nodes;
    if (g_ggml_sycl_fuse_conv_window && g_ggml_sycl_enable_fusion) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const ggml_tensor * n = cgraph->nodes[i];
            if (n->op != GGML_OP_CONCAT || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
            if (ggml_get_op_params_i32(n, 0) != 1) continue;
            ggml_sycl_conv_replay_match crm;
            if (!ggml_sycl_match_conv_replay(cgraph, i, crm)) continue;
            if (crm.hist_get_rows != nullptr) {
                skip_conv_replay_nodes.insert(crm.hist_get_rows);
            }
            skip_conv_replay_nodes.insert(crm.win_get_rows);
            skip_conv_replay_nodes.insert(crm.concat);
            skip_conv_replay_nodes.insert(crm.cpy);
            skip_conv_replay_nodes.insert(crm.cont);
            conv_replay_at_conv[crm.conv] = crm;
            i = crm.last_idx;
        }
    }


        plan.node_skip.assign((size_t) cgraph->n_nodes, 0);
        const bool any_conv_gr = !skip_conv_get_rows.empty();
        const bool any_li_gr   = !skip_li_get_rows.empty();
        const bool any_gdn_pgr = !skip_gdn_pend_get_rows.empty();
        const bool any_gdn_pro = !skip_gdn_prologue_nodes.empty();
        const bool any_qsa_tkm = !skip_qsa_tkm.empty();
        const bool any_cfill   = !skip_const_fill.empty();
        const bool any_creplay = !skip_conv_replay_nodes.empty();
        if (any_conv_gr || any_li_gr || any_gdn_pgr || any_gdn_pro || any_qsa_tkm || any_cfill || any_creplay) {
            for (int k = 0; k < cgraph->n_nodes; ++k) {
                const ggml_tensor * nk = cgraph->nodes[k];
                uint8_t m = 0;
                if (nk->op == GGML_OP_GET_ROWS) {
                    if (any_conv_gr && skip_conv_get_rows.count(nk)) m |= 1;
                    if (any_li_gr   && skip_li_get_rows.count(nk))   m |= 2;
                    if (any_gdn_pgr && skip_gdn_pend_get_rows.count(nk)) m |= 4;
                }
                if (any_gdn_pro && skip_gdn_prologue_nodes.count(nk)) m |= 8;
                if (any_qsa_tkm && (nk->op == GGML_OP_TOP_K_MASK || nk->op == GGML_OP_CUSTOM) && skip_qsa_tkm.count(nk)) m |= 16;
                if (any_cfill   && nk->op == GGML_OP_FILL && skip_const_fill.count(nk)) m |= 32;
                if (any_creplay && skip_conv_replay_nodes.count(nk)) m |= 64;
                plan.node_skip[(size_t) k] = m;
            }
        }
        plan.has_const_fill  = !const_fill_consumer_val.empty();
        plan.has_li_gr       = !li_get_rows_map.empty();
        plan.has_fa_qsa_tkm  = !fa_qsa_tkm_map.empty();
        plan.has_fa_qsa_rows = !fa_qsa_rows_map.empty();
        plan.has_gdn_pro     = !gdn_prologue_map.empty();
        plan.has_conv_replay = !conv_replay_at_conv.empty();
    }
    ggml_sycl_conv_window_match conv_window;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        struct op_prof_scope {
            bool active;
            ggml_backend_sycl_context * ctx;
            sycl_op_prof_table * tbl;
            std::string tag;
            std::chrono::steady_clock::time_point t0;
            op_prof_scope(bool a, ggml_backend_sycl_context * c, sycl_op_prof_table * t, const ggml_tensor * n)
                : active(a), ctx(c), tbl(t) {
                if (!active) return;
                if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_is_empty(n) || ggml_op_is_empty(n->op)) {
                    active = false;
                    return;
                }
                char buf[96];
                if (n->op == GGML_OP_MUL_MAT && n->src[0] && n->src[1]) {
                    snprintf(buf, sizeof(buf), "MM_%s_K%lld_N%lld_M%lld",
                             ggml_type_name(n->src[0]->type), (long long) n->src[0]->ne[0],
                             (long long) n->src[0]->ne[1], (long long) n->src[1]->ne[1]);
                } else {
                    snprintf(buf, sizeof(buf), "%s_%lldx%lld", ggml_op_name(n->op),
                             (long long) n->ne[0], (long long) n->ne[1]);
                }
                tag = buf;
                ctx->stream()->wait();
                t0 = std::chrono::steady_clock::now();
            }
            ~op_prof_scope() {
                if (!active) return;
                ctx->stream()->wait();
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::lock_guard<std::mutex> lk(tbl->mu);
                auto & e = tbl->stats[tag];
                e.calls++;
                e.ms += ms;
            }
        } op_prof_guard(do_op_prof, sycl_ctx, &op_prof_tbl, node);
        if (ggml_sycl_is_view_or_noop(node)) {
            continue;
        }
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (plan.node_skip[(size_t) i] != 0) {
            continue;
        }
        const int q8_op_start_i = i;
        struct q8_1_inv_guard {
            ggml_backend_sycl_context * ctx;
            const ggml_cgraph *         cg;
            int                         start_i;
            int &                       cur_i;
            const void *                keep_ptr = nullptr;
            ~q8_1_inv_guard() {
                if (!ctx->q8_1_cache.any_valid()) {
                    return;
                }
                static const int exact_inv       = ggml_sycl_get_env("GGML_SYCL_Q8_1_EXACT_INV", 1);
                static const int keep_across_gdn = ggml_sycl_get_env("GGML_SYCL_Q8_1_KEEP_ACROSS_GDN", 1);
                for (int k = start_i; k <= cur_i && k < cg->n_nodes; ++k) {
                    const ggml_tensor * n = cg->nodes[k];
                    if (ggml_sycl_is_view_or_noop(n)) {
                        continue;
                    }
                    if (n->op == GGML_OP_CUSTOM ||
                        (!keep_across_gdn && (n->op == GGML_OP_GATED_DELTA_NET || n->op == GGML_OP_SSM_CONV)) ||
                        (!exact_inv && (n->op == GGML_OP_SET_ROWS || n->op == GGML_OP_CPY))) {
                        ctx->q8_1_cache.invalidate();
                        return;
                    }
                    ctx->q8_1_cache.invalidate_if_overlaps(n->data, ggml_nbytes(n), keep_ptr);
                    if (n->view_src != nullptr) {
                        ctx->q8_1_cache.invalidate_if_overlaps(n->view_src->data, ggml_nbytes(n->view_src), keep_ptr);
                    }
                    if (n->op == GGML_OP_CPY && n->src[1] != nullptr) {
                        ctx->q8_1_cache.invalidate_if_overlaps(n->src[1]->data, ggml_nbytes(n->src[1]), keep_ptr);
                        if (n->src[1]->view_src != nullptr) {
                            ctx->q8_1_cache.invalidate_if_overlaps(n->src[1]->view_src->data, ggml_nbytes(n->src[1]->view_src), keep_ptr);
                        }
                    }
                }
            }
        } q8_inv { sycl_ctx, cgraph, q8_op_start_i, i, nullptr };

        // k8 Xe2 DPAS/ESIMD multi-op fusions (per-module env-gated).
        if (conv_window.concat == nullptr) {
            static const int k8_dbg = ggml_sycl_get_env("GGML_SYCL_K8_DEBUG", 0);
            struct k8_stats_t {
                std::atomic<int64_t> dn{0}, hc{0}, mt{0}, mm{0}, hd{0}, fa{0}, bs{0};
                int dbg = 0;
                ~k8_stats_t() {
                    if (dbg) {
                        fprintf(stderr, "[K8_STATS] delta_net=%lld hc=%lld moe_tiles=%lld dense_mm=%lld heads=%lld fattn_few=%lld block_select=%lld\n",
                            (long long)dn.load(), (long long)hc.load(), (long long)mt.load(), (long long)mm.load(),
                            (long long)hd.load(), (long long)fa.load(), (long long)bs.load());
                    }
                }
            };
            static k8_stats_t k8_st;
            if (k8_dbg) k8_st.dbg = 1;
            int n_k8 = 0;
            if (n_k8 == 0 && (n_k8 = ggml_sycl_try_fuse_dflash(*sycl_ctx, cgraph, i)) > 0) {
                if (k8_dbg) k8_st.hd.fetch_add(1, std::memory_order_relaxed);
            } else if (n_k8 == 0 && (n_k8 = ggml_sycl_try_fuse_delta_net(*sycl_ctx, cgraph, i)) > 0) {
                if (k8_dbg) k8_st.dn.fetch_add(1, std::memory_order_relaxed);
            } else if (n_k8 == 0 && (n_k8 = ggml_sycl_try_fuse_hyper_connection(*sycl_ctx, cgraph, i)) > 0) {
                if (k8_dbg) k8_st.hc.fetch_add(1, std::memory_order_relaxed);
            } else if (n_k8 == 0 && (n_k8 = ggml_sycl_try_fuse_moe_tiles(*sycl_ctx, cgraph, i)) > 0) {
                if (k8_dbg) k8_st.mt.fetch_add(1, std::memory_order_relaxed);
            } else if (n_k8 == 0 && (n_k8 = ggml_sycl_try_fuse_mul_mats(*sycl_ctx, cgraph, i)) > 0) {
                if (k8_dbg) k8_st.mm.fetch_add(1, std::memory_order_relaxed);
            } else if (n_k8 == 0 && (n_k8 = ggml_sycl_try_fuse_heads(*sycl_ctx, cgraph, i)) > 0) {
                if (k8_dbg) k8_st.hd.fetch_add(1, std::memory_order_relaxed);
            } else if (n_k8 == 0 && (n_k8 = ggml_sycl_try_fuse_flash_attn_ext_few(*sycl_ctx, cgraph, i)) > 0) {
                if (k8_dbg) k8_st.fa.fetch_add(1, std::memory_order_relaxed);
            } else if (n_k8 == 0 && node->op == GGML_OP_LIGHTNING_INDEXER && (n_k8 = ggml_sycl_try_fuse_block_select(*sycl_ctx, cgraph, i)) > 0) {
                if (k8_dbg) k8_st.bs.fetch_add(1, std::memory_order_relaxed);
            }
            if (n_k8 > 0) {
                i += n_k8 - 1;
                continue;
            }
        }

        // Run the window and cache updates at the convolution.
        if (conv_window.concat == nullptr && node->op == GGML_OP_CONCAT &&
            ggml_sycl_match_conv_window(cgraph, i, conv_window)) {
            continue;
        }
        if (conv_window.concat != nullptr) {
            if (std::find(conv_window.cont, conv_window.cont + conv_window.n_slots, node) != conv_window.cont + conv_window.n_slots ||
                std::find(conv_window.cpy, conv_window.cpy + conv_window.n_slots, node) != conv_window.cpy + conv_window.n_slots ||
                node == conv_window.arange || node == conv_window.scale_rev ||
                node == conv_window.cast_rev || node == conv_window.set_rows) {
                continue;
            }
            if (node == conv_window.conv) {
                const bool direct_state = conv_window.state_get_rows != nullptr &&
                                          skip_conv_get_rows.count(conv_window.state_get_rows) > 0;
                ggml_sycl_ssm_conv_window(*sycl_ctx, conv_window, direct_state);
                if (sycl_ctx->q8_1_cache.any_valid()) {
                    for (int p = 0; p < conv_window.n_slots; ++p) {
                        if (conv_window.cpy[p] && conv_window.cpy[p]->src[1]) {
                            const ggml_tensor * d = conv_window.cpy[p]->src[1];
                            sycl_ctx->q8_1_cache.invalidate_if_overlaps(d->data, ggml_nbytes(d));
                            if (d->view_src) sycl_ctx->q8_1_cache.invalidate_if_overlaps(d->view_src->data, ggml_nbytes(d->view_src));
                        }
                    }
                    if (conv_window.set_rows) {
                        sycl_ctx->q8_1_cache.invalidate_if_overlaps(conv_window.set_rows->data, ggml_nbytes(conv_window.set_rows));
                        if (conv_window.set_rows->view_src) {
                            sycl_ctx->q8_1_cache.invalidate_if_overlaps(conv_window.set_rows->view_src->data, ggml_nbytes(conv_window.set_rows->view_src));
                        }
                    }
                }
                i           = conv_window.last_idx;
                conv_window = {};
                continue;
            }
        }

        if (!conv_replay_at_conv.empty() && node->op == GGML_OP_SSM_CONV) {
            auto it_cr = conv_replay_at_conv.find(node);
            if (it_cr != conv_replay_at_conv.end()) {
                const auto & crm = it_cr->second;
                SYCL_CHECK(ggml_sycl_set_device(sycl_ctx->device));
                ggml_sycl_ssm_conv_replay(*sycl_ctx, crm, crm.hist_get_rows != nullptr);
                if (sycl_ctx->q8_1_cache.any_valid() && crm.cpy && crm.cpy->src[1]) {
                    const ggml_tensor * d = crm.cpy->src[1];
                    sycl_ctx->q8_1_cache.invalidate_if_overlaps(d->data, ggml_nbytes(d));
                    if (d->view_src) sycl_ctx->q8_1_cache.invalidate_if_overlaps(d->view_src->data, ggml_nbytes(d->view_src));
                }
                i = crm.last_idx;
                continue;
            }
        }

        // Batch 2..4 consecutive F32->F32 2D GET_ROWS sharing the same src[1] index tensor (e.g. GDN replay spk/spv/spgb)
        if (node->op == GGML_OP_GET_ROWS && g_ggml_sycl_enable_fusion) {
            static const int batch_gr = ggml_sycl_get_env("GGML_SYCL_BATCH_GET_ROWS", 1);
            if (batch_gr && node->type == GGML_TYPE_F32 && node->src[0] && node->src[1] &&
                node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_I32 &&
                node->ne[2] == 1 && node->ne[3] == 1 &&
                node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1 &&
                node->src[1]->ne[1] == 1 && node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
                node->nb[0] == sizeof(float) && (node->nb[1] % sizeof(float)) == 0 &&
                node->src[0]->nb[0] == sizeof(float) && (node->src[0]->nb[1] % sizeof(float)) == 0 &&
                (node->src[1]->nb[0] % sizeof(int32_t)) == 0 &&
                !ggml_backend_buffer_is_sycl_split(node->src[0]->buffer) &&
                !ggml_sycl_ranges_overlap(node->data, ggml_nbytes(node), node->src[1]->data, ggml_nbytes(node->src[1]))) {
                ggml_tensor * gr_batch[4] = { node, nullptr, nullptr, nullptr };
                int gr_cnt = 1;
                int last_gr_i = i;
                for (int j = i + 1; j < cgraph->n_nodes && gr_cnt < 4; ++j) {
                    ggml_tensor * nj = cgraph->nodes[j];
                    if (ggml_sycl_is_view_or_noop(nj) || (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                        continue;
                    }
                    if (plan.node_skip[(size_t) j] & (1 | 2 | 4 | 64)) {
                        continue;
                    }
                    if (nj->op != GGML_OP_GET_ROWS || nj->type != GGML_TYPE_F32 ||
                        !nj->src[0] || nj->src[1] != node->src[1] ||
                        nj->src[0]->type != GGML_TYPE_F32 ||
                        nj->ne[2] != 1 || nj->ne[3] != 1 ||
                        nj->src[0]->ne[2] != 1 || nj->src[0]->ne[3] != 1 ||
                        nj->nb[0] != sizeof(float) || (nj->nb[1] % sizeof(float)) != 0 ||
                        nj->src[0]->nb[0] != sizeof(float) || (nj->src[0]->nb[1] % sizeof(float)) != 0 ||
                        ggml_backend_buffer_is_sycl_split(nj->src[0]->buffer)) {
                        break;
                    }
                    bool ov = false;
                    for (int k = 0; k < gr_cnt; ++k) {
                        if (ggml_sycl_ranges_overlap(nj->data, ggml_nbytes(nj), gr_batch[k]->data, ggml_nbytes(gr_batch[k])) ||
                            ggml_sycl_ranges_overlap(nj->data, ggml_nbytes(nj), gr_batch[k]->src[0]->data, ggml_nbytes(gr_batch[k]->src[0])) ||
                            ggml_sycl_ranges_overlap(gr_batch[k]->data, ggml_nbytes(gr_batch[k]), nj->src[0]->data, ggml_nbytes(nj->src[0]))) {
                            ov = true;
                            break;
                        }
                    }
                    if (ov || ggml_sycl_ranges_overlap(nj->data, ggml_nbytes(nj), nj->src[1]->data, ggml_nbytes(nj->src[1]))) {
                        break;
                    }
                    gr_batch[gr_cnt++] = nj;
                    last_gr_i = j;
                }
                if (gr_cnt >= 2) {
                    SYCL_CHECK(ggml_sycl_set_device(sycl_ctx->device));
                    ggml_sycl_op_get_rows_f32_batch(*sycl_ctx, gr_batch, gr_cnt);
                    i = last_gr_i;
                    continue;
                }
            }
        }

        const int nodes_to_skip = ggml_sycl_fuse(*sycl_ctx, cgraph, i);
        if (nodes_to_skip != 0) {
            i += nodes_to_skip;
            continue;
        }
#ifndef NDEBUG
        assert(node->buffer->buft == ggml_backend_sycl_buffer_type(sycl_ctx->device));
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (node->src[j] != nullptr) {
                assert(node->src[j]->buffer->buft == ggml_backend_sycl_buffer_type(sycl_ctx->device));
            }
        }
#endif
        if (node->op == GGML_OP_FILL) {
            const int qsa_kr_skip = ggml_sycl_try_fuse_qsa_k_raw_set_rows(*sycl_ctx, cgraph, i);
            if (qsa_kr_skip > 0) {
                i += qsa_kr_skip;
                continue;
            }
        }
        if (node->op == GGML_OP_CONT) {
            const int qsa_kp_skip = ggml_sycl_try_fuse_qsa_kpool(*sycl_ctx, cgraph, i);
            if (qsa_kp_skip > 0) {
                i += qsa_kp_skip;
                continue;
            }
            const int cont_um_skip = ggml_sycl_try_fuse_cont_unary_mul(*sycl_ctx, cgraph, i);
            if (cont_um_skip > 0) {
                i += cont_um_skip;
                continue;
            }
            const int df2_conv_skip = ggml_sycl_try_fuse_dflash2_conv(*sycl_ctx, cgraph, i);
            if (df2_conv_skip > 0) {
                i += df2_conv_skip;
                continue;
            }
        }
        if (plan.has_const_fill && node->op == GGML_OP_TOP_K_MASK) {
            auto it_cf = const_fill_consumer_val.find(node);
            if (it_cf != const_fill_consumer_val.end()) {
                ggml_sycl_op_top_k_mask(*sycl_ctx, node, true, it_cf->second);
                continue;
            }
        }
        if ((plan.has_const_fill || plan.has_li_gr) && node->op == GGML_OP_LIGHTNING_INDEXER) {
            auto it_cf = const_fill_consumer_val.find(node);
            auto it_gr = li_get_rows_map.find(node);
            if (it_cf != const_fill_consumer_val.end() || it_gr != li_get_rows_map.end()) {
                const bool use_cw = (it_cf != const_fill_consumer_val.end());
                const float cw    = use_cw ? it_cf->second : 0.0f;
                const ggml_tensor * k_ovr  = (it_gr != li_get_rows_map.end()) ? it_gr->second.k_src  : nullptr;
                const ggml_tensor * k_rows = (it_gr != li_get_rows_map.end()) ? it_gr->second.k_rows : nullptr;
                ggml_sycl_op_lightning_indexer(*sycl_ctx, node, use_cw, cw, k_ovr, k_rows);
                continue;
            }
        }
        if ((plan.has_fa_qsa_rows || plan.has_fa_qsa_tkm) && node->op == GGML_OP_FLASH_ATTN_EXT) {
            auto it_qsa_rows = fa_qsa_rows_map.find(node);
            if (it_qsa_rows != fa_qsa_rows_map.end()) {
                if (ggml_sycl_flash_attn_ext_qsa_rows_direct(*sycl_ctx, node, it_qsa_rows->second.first)) {
                    continue;
                }
                ggml_sycl_op_top_k_rows(*sycl_ctx, const_cast<ggml_tensor *>(it_qsa_rows->second.first));
                ggml_sycl_op_top_k_rows(*sycl_ctx, const_cast<ggml_tensor *>(it_qsa_rows->second.second));
            }
            auto it_qsa = fa_qsa_tkm_map.find(node);
            if (it_qsa != fa_qsa_tkm_map.end()) {
                if (ggml_sycl_flash_attn_ext_qsa_direct(*sycl_ctx, node, it_qsa->second)) {
                    continue;
                }
                // Fallback if direct path declined unexpectedly: run the skipped TOP_K_MASK first
                auto it_cf = const_fill_consumer_val.find(it_qsa->second);
                if (it_cf != const_fill_consumer_val.end()) {
                    ggml_sycl_op_top_k_mask(*sycl_ctx, const_cast<ggml_tensor *>(it_qsa->second), true, it_cf->second);
                } else {
                    ggml_sycl_op_top_k_mask(*sycl_ctx, const_cast<ggml_tensor *>(it_qsa->second));
                }
            }
        }
        // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache (+ optional prologue / direct pending replay)
        if (node->op == GGML_OP_GATED_DELTA_NET) {
            ggml_sycl_gated_delta_net_fused_cache fused_state_cpy;
            const int gdn_nodes_to_skip = ggml_sycl_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
            auto it_gpro = plan.has_gdn_pro ? gdn_prologue_map.find(node) : gdn_prologue_map.end();
            if (plan.has_gdn_pro && it_gpro != gdn_prologue_map.end()) {
                ggml_sycl_op_gated_delta_net_prologue(
                    *sycl_ctx, node, gdn_nodes_to_skip > 0 ? &fused_state_cpy : nullptr, it_gpro->second);
                i += gdn_nodes_to_skip;
                continue;
            }
            if (gdn_nodes_to_skip > 0) {
                ggml_sycl_op_gated_delta_net_fused_cache(*sycl_ctx, node, fused_state_cpy);
                i += gdn_nodes_to_skip;
                continue;
            }
        }
        if (node->op == GGML_OP_ADD &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
            ggml_sycl_q8_1_emit_spec q8_spec;
            const bool has_q8 = ggml_sycl_prepare_norm_q8_spec(*sycl_ctx, cgraph, i + 3, cgraph->nodes[i + 2], q8_spec);
            bool q8_emitted = false;
            if (ggml_sycl_op_add_rms_norm_fused(*sycl_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2],
                                                has_q8 ? &q8_spec : nullptr, &q8_emitted)) {
                if (q8_emitted) {
                    ggml_sycl_commit_norm_q8_spec(*sycl_ctx, cgraph->nodes[i + 2], q8_spec);
                    q8_inv.keep_ptr = cgraph->nodes[i + 2]->data;
                }
                i += 2;
                continue;
            }
        }
        if (node->op == GGML_OP_RMS_NORM) {
            const int qkv_skip = ggml_sycl_try_fuse_qkv_prep(*sycl_ctx, cgraph, i);
            if (qkv_skip > 0) {
                i += qkv_skip;
                continue;
            }
            const int qkr_skip = ggml_sycl_try_fuse_rms_norm_mul_rope(*sycl_ctx, cgraph, i);
            if (qkr_skip > 0) {
                i += qkr_skip;
                continue;
            }
            if (ggml_sycl_try_fuse_rms_norm_set_rows(*sycl_ctx, cgraph, i)) {
                i += 2;
                continue;
            }
        }
        if (node->op == GGML_OP_ROPE && g_ggml_sycl_enable_fusion &&
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, { i + 2 }) &&
            ggml_sycl_should_fuse_rope_set_rows(node, cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
            ggml_sycl_rope_fused(*sycl_ctx, node, cgraph->nodes[i + 2]);
            i += 2;
            continue;
        }
        if (node->op == GGML_OP_RMS_NORM && ggml_sycl_try_fuse_rms_norm_triple(*sycl_ctx, cgraph, i)) {
            i += 6;
            continue;
        }
        {
            static const int fuse_g4 = ggml_sycl_get_env("GGML_SYCL_FUSE_GEMMA4_NORMS", 1);
            if (fuse_g4 && node->op == GGML_OP_RMS_NORM &&
                ggml_sycl_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_MUL }, {})) {
                ggml_sycl_op_rms_norm_fused_add(*sycl_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3]);
                i += 3;
                continue;
            }
        }
        if (node->op == GGML_OP_RMS_NORM) {
            const int pn_skip = ggml_sycl_try_fuse_post_norm_add_pre_norm(*sycl_ctx, cgraph, i, &q8_inv.keep_ptr);
            if (pn_skip > 0) {
                i += pn_skip;
                continue;
            }
        }
        if (node->op == GGML_OP_RMS_NORM &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
            ggml_sycl_op_rms_norm_fused_add(*sycl_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
            i += 2;
            continue;
        }
        if (node->op == GGML_OP_RMS_NORM) {
            const int gdn_norm_skip = ggml_sycl_try_fuse_rms_norm_mul_silu(*sycl_ctx, cgraph, i);
            if (gdn_norm_skip > 0) {
                i += gdn_norm_skip;
                continue;
            }
        }
        if (node->op == GGML_OP_RMS_NORM &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
            ggml_sycl_q8_1_emit_spec q8_spec;
            const bool has_q8 = ggml_sycl_prepare_norm_q8_spec(*sycl_ctx, cgraph, i + 2, cgraph->nodes[i + 1], q8_spec);
            if (ggml_sycl_op_rms_norm_fused(*sycl_ctx, node, cgraph->nodes[i + 1], has_q8 ? &q8_spec : nullptr)) {
                ggml_sycl_commit_norm_q8_spec(*sycl_ctx, cgraph->nodes[i + 1], q8_spec);
                q8_inv.keep_ptr = cgraph->nodes[i + 1]->data;
            }
            i++;
            continue;
        }
        {
            static const int fuse_g4 = ggml_sycl_get_env("GGML_SYCL_FUSE_GEMMA4_NORMS", 1);
            if (fuse_g4 && node->op == GGML_OP_RMS_NORM &&
                ggml_sycl_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_MUL }, {})) {
                ggml_sycl_op_rms_norm_scale_mul_fused(*sycl_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
                i += 2;
                continue;
            }
        }
        // qwen35/qwen4 GDN l2 norms are emitted as adjacent rms_norm + scalar scale pairs
        if (node->op == GGML_OP_RMS_NORM) {
            const int pair_skip = ggml_sycl_try_fuse_rms_norm_scale_pair(*sycl_ctx, cgraph, i);
            if (pair_skip > 0) {
                i += pair_skip;
                continue;
            }
        }
        if (node->op == GGML_OP_RMS_NORM &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
            ggml_sycl_op_rms_norm_scale_fused(*sycl_ctx, node, cgraph->nodes[i + 1]);
            i++;
            continue;
        }
        if (node->op == GGML_OP_RMS_NORM) {
            const int depth_mix_skip = ggml_sycl_try_fuse_depth_mix(*sycl_ctx, cgraph, i);
            if (depth_mix_skip > 0) {
                i += depth_mix_skip;
                continue;
            }
        }
        if (node->op == GGML_OP_ADD &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_ADD }, {})) {
            ggml_sycl_op_add_add_fused(*sycl_ctx, node, cgraph->nodes[i + 1]);
            i++;
            continue;
        }
        if (node->op == GGML_OP_UNARY) {
            const int hc_post_skip = ggml_sycl_try_fuse_hc_post(*sycl_ctx, cgraph, i, !g_ggml_sycl_recording_graph, &q8_inv.keep_ptr);
            if (hc_post_skip > 0) {
                i += hc_post_skip;
                continue;
            }
            const int m2_norm_skip = ggml_sycl_try_fuse_silu_mul_rms_norm_mul(*sycl_ctx, cgraph, i);
            if (m2_norm_skip > 0) {
                i += m2_norm_skip;
                continue;
            }
            if (ggml_sycl_try_fuse_unary_mul_bin(*sycl_ctx, cgraph, i)) {
                i += 2;
                continue;
            }
            if (ggml_sycl_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { ggml_get_unary_op(node) })) {
                ggml_tensor * mul_t   = cgraph->nodes[i + 1];
                ggml_tensor * q8_t    = mul_t;
                int           q8_scan = i + 2;
                if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_RESHAPE &&
                    cgraph->nodes[i + 2]->src[0] == mul_t && ggml_is_contiguous(cgraph->nodes[i + 2])) {
                    q8_t    = cgraph->nodes[i + 2];
                    q8_scan = i + 3;
                }
                ggml_sycl_q8_1_emit_spec q8_spec;
                const bool has_q8 = ggml_sycl_prepare_norm_q8_spec(*sycl_ctx, cgraph, q8_scan, q8_t, q8_spec);
                bool q8_emitted = false;
                ggml_sycl_op_unary_mul_fused(*sycl_ctx, node, mul_t,
                                             has_q8 ? &q8_spec : nullptr, &q8_emitted);
                if (q8_emitted) {
                    ggml_sycl_commit_norm_q8_spec(*sycl_ctx, q8_t, q8_spec);
                    q8_inv.keep_ptr = q8_t->data;
                }
                i++;
                continue;
            }
        }
        if (node->op == GGML_OP_ADD) {
            const int gdn_ba_skip = ggml_sycl_try_fuse_gdn_beta_alpha(*sycl_ctx, cgraph, i);
            if (gdn_ba_skip > 0) {
                i += gdn_ba_skip;
                continue;
            }
        }
        // ADD(bias) + UNARY + MUL(scale) with both broadcast over dim 0, the form the branch
        // above cannot take; ggml_get_unary_op() asserts, so check the op first.
        if (node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL },
                               { ggml_get_unary_op(cgraph->nodes[i + 1]) })) {
            ggml_sycl_op_add_unary_mul_fused(*sycl_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
            i += 2;
            continue;
        }

        if (node->op == GGML_OP_MUL) {
            const int moe_sum_skip = ggml_sycl_try_fuse_moe_weighted_sum(*sycl_ctx, cgraph, i);
            if (moe_sum_skip > 0) {
                i += moe_sum_skip;
                continue;
            }
            // Inkling clip() + tau: MUL(x, scale) -> L2_NORM -> SCALE(threshold) -> MUL(tau)
            if (ggml_sycl_can_fuse(cgraph, i, { GGML_OP_MUL, GGML_OP_L2_NORM, GGML_OP_SCALE, GGML_OP_MUL }, {})) {
                ggml_sycl_op_mul_l2_norm_scale_fused(*sycl_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3]);
                i += 3;
                continue;
            }
            // Inkling clip(): MUL(x, scale) -> L2_NORM -> SCALE(threshold)
            if (ggml_sycl_can_fuse(cgraph, i, { GGML_OP_MUL, GGML_OP_L2_NORM, GGML_OP_SCALE }, {})) {
                ggml_sycl_op_mul_l2_norm_scale_fused(*sycl_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
                i += 2;
                continue;
            }
        }

        // Batch consecutive independent same-shape F32 L2_NORM siblings (the GDN q/k
        // norms) into one launch; sources are strided views of the fused qkv buffer, so
        // the scan skips the interleaved view nodes instead of breaking on them.
        if (node->op == GGML_OP_L2_NORM) {
            const int l2_batch_skip = ggml_sycl_l2_norm_batch_fused(*sycl_ctx, cgraph, i);
            if (l2_batch_skip > 0) {
                i += l2_batch_skip;
                continue;
            }
            if (ggml_sycl_try_fuse_l2_norm_scale_set_rows(*sycl_ctx, cgraph, i)) {
                i += 3;
                continue;
            }
            if (ggml_sycl_can_fuse(cgraph, i, { GGML_OP_L2_NORM, GGML_OP_SCALE }, {})) {
                ggml_sycl_op_l2_norm_scale_fused(*sycl_ctx, node, cgraph->nodes[i + 1]);
                i++;
                continue;
            }
        }

        if (node->op == GGML_OP_SSM_CONV &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
            ggml_sycl_ssm_conv_fused(*sycl_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
            i += 2;
            continue;
        }

        if (node->op == GGML_OP_SSM_CONV &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
            ggml_sycl_ssm_conv_fused(*sycl_ctx, node, nullptr, cgraph->nodes[i + 1]);
            i++;
            continue;
        }

        if (node->op == GGML_OP_SCALE) {
            const int hc_post_skip = ggml_sycl_try_fuse_hc_post(*sycl_ctx, cgraph, i, !g_ggml_sycl_recording_graph, &q8_inv.keep_ptr);
            if (hc_post_skip > 0) {
                i += hc_post_skip;
                continue;
            }
            const int hc_ss_skip = ggml_sycl_try_fuse_hc_scale_silu(*sycl_ctx, cgraph, i);
            if (hc_ss_skip > 0) {
                i += hc_ss_skip;
                continue;
            }
            const int situ_skip = ggml_sycl_try_fuse_situ(*sycl_ctx, cgraph, i);
            if (situ_skip > 0) {
                i += situ_skip;
                continue;
            }
            const int sts_skip = ggml_sycl_try_fuse_scale_tanh_scale(*sycl_ctx, cgraph, i);
            if (sts_skip > 0) {
                i += sts_skip;
                continue;
            }
        }

        if (node->op == GGML_OP_CONCAT) {
            const int c3_skip = ggml_sycl_try_fuse_concat3_axis0(*sycl_ctx, cgraph, i);
            if (c3_skip > 0) {
                i += c3_skip;
                continue;
            }
            const int lcp_skip = ggml_sycl_try_fuse_loop_ctrl_pre(*sycl_ctx, cgraph, i);
            if (lcp_skip > 0) {
                i += lcp_skip;
                continue;
            }
            const int drnn_skip = ggml_sycl_try_fuse_dspark_rnn_step(*sycl_ctx, cgraph, i);
            if (drnn_skip > 0) {
                i += drnn_skip;
                continue;
            }
            const int depth_mix_skip = ggml_sycl_try_fuse_depth_mix(*sycl_ctx, cgraph, i);
            if (depth_mix_skip > 0) {
                i += depth_mix_skip;
                continue;
            }
        }

        if (node->op == GGML_OP_CONT) {
            const int depth_mix_skip = ggml_sycl_try_fuse_depth_mix(*sycl_ctx, cgraph, i);
            if (depth_mix_skip > 0) {
                i += depth_mix_skip;
                continue;
            }
        }

        if (node->op == GGML_OP_PAD) {
            const int pad_mm_skip = ggml_sycl_try_fuse_pad_small_k_mm_sub(*sycl_ctx, cgraph, i);
            if (pad_mm_skip > 0) {
                i += pad_mm_skip;
                continue;
            }
        }

        if (node->op == GGML_OP_MUL_MAT) {
            const int hc_up_skip = ggml_sycl_try_fuse_hc_up_pre(*sycl_ctx, cgraph, i);
            if (hc_up_skip > 0) {
                i += hc_up_skip;
                continue;
            }
            const int ssm_ba_skip = ggml_sycl_try_fuse_ssm_ba_mm(*sycl_ctx, cgraph, i);
            if (ssm_ba_skip > 0) {
                i += ssm_ba_skip;
                continue;
            }
            const int q8_hc_skip = ggml_sycl_try_fuse_q8_0_hc_scale_silu(*sycl_ctx, cgraph, i);
            if (q8_hc_skip > 0) {
                i += q8_hc_skip;
                continue;
            }
            const int wr_ws_skip = ggml_sycl_try_fuse_wide_res_write_step(*sycl_ctx, cgraph, i, &q8_inv.keep_ptr);
            if (wr_ws_skip > 0) {
                i += wr_ws_skip;
                continue;
            }
            const int wr_rn_skip = ggml_sycl_try_fuse_wide_res_read_norm(*sycl_ctx, cgraph, i, &q8_inv.keep_ptr);
            if (wr_rn_skip > 0) {
                i += wr_rn_skip;
                continue;
            }
            const int q8_qkv_skip = ggml_sycl_try_fuse_q8_0_qkv_concat3(*sycl_ctx, cgraph, i);
            if (q8_qkv_skip > 0) {
                i += q8_qkv_skip;
                continue;
            }
            const int q8_rc_skip = ggml_sycl_try_fuse_q8_0_mm_relu_clamp_sqr(*sycl_ctx, cgraph, i);
            if (q8_rc_skip > 0) {
                i += q8_rc_skip;
                continue;
            }
            const int q8_sig_skip = ggml_sycl_try_fuse_q8_0_mm_sigmoid(*sycl_ctx, cgraph, i);
            if (q8_sig_skip > 0) {
                i += q8_sig_skip;
                continue;
            }
            const int shexp_skip = ggml_sycl_try_fuse_gated_shexp_add(*sycl_ctx, cgraph, i);
            if (shexp_skip > 0) {
                i += shexp_skip;
                continue;
            }
            const int q8_add_skip = ggml_sycl_try_fuse_q8_0_mm_add(*sycl_ctx, cgraph, i);
            if (q8_add_skip > 0) {
                i += q8_add_skip;
                continue;
            }
            const int loop_ctrl_skip = ggml_sycl_try_fuse_loop_ctrl(*sycl_ctx, cgraph, i);
            if (loop_ctrl_skip > 0) {
                i += loop_ctrl_skip;
                continue;
            }
            const int mv_ep_skip = ggml_sycl_try_fuse_bf16_mv_add2_softcap(*sycl_ctx, cgraph, i);
            if (mv_ep_skip > 0) {
                i += mv_ep_skip;
                continue;
            }
            if (ggml_sycl_mul_mat_glu_fused(*sycl_ctx, cgraph, i)) {
                i += 2;
                continue;
            }
            const int multi_mm_skip = ggml_sycl_try_fuse_multi_mul_mat_xmx(*sycl_ctx, cgraph, i);
            if (multi_mm_skip > 0) {
                i += multi_mm_skip;
                continue;
            }
        }

        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int wsum_skip = ggml_sycl_try_fuse_mul_mat_id_wsum(*sycl_ctx, cgraph, i);
            if (wsum_skip > 0) {
                i += wsum_skip;
                continue;
            }
            const int mmid_rc_skip = ggml_sycl_try_fuse_mmid_relu_clamp_sqr(*sycl_ctx, cgraph, i);
            if (mmid_rc_skip > 0) {
                i += mmid_rc_skip;
                continue;
            }
            if (ggml_sycl_mul_mat_id_split_glu_fused(*sycl_ctx, cgraph, i)) {
                i += 3;
                continue;
            }
            if (ggml_sycl_mul_mat_id_glu_fused(*sycl_ctx, cgraph, i)) {
                i += 2;
                continue;
            }
            if (ggml_sycl_mul_mat_id_esimd_glu_fused(*sycl_ctx, cgraph, i)) {
                i += 2;
                continue;
            }
        }

        bool ok = ggml_sycl_compute_forward(*sycl_ctx, node);
        if (!ok) {
            GGML_LOG_ERROR("%s: error: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
        }
        GGML_ASSERT(ok);
    }
}

#ifdef GGML_SYCL_GRAPH
static int64_t ggml_sycl_graph_batch_tokens(ggml_cgraph * cgraph) {
    int64_t max_tok = 0;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) {
            // For 2D MUL_MAT, ne[1] is n_tokens; for 3D batched MUL_MAT (e.g. attn_rel_bias [bins, n_head, T]),
            // ne[2] is n_tokens; for MUL_MAT_ID, src[2] (ids) ne[1] is n_tokens.
            int64_t nt = 0;
            if (node->op == GGML_OP_MUL_MAT_ID && node->src[2]) {
                nt = node->src[2]->ne[1];
            } else if (node->ne[2] == 1 && node->ne[3] == 1) {
                nt = node->ne[1];
            } else {
                nt = node->ne[2] * node->ne[3];
            }
            if (nt > max_tok) {
                max_tok = nt;
            }
        }
    }
    return max_tok;
}

static uint64_t ggml_sycl_graph_get_key(ggml_cgraph * cgraph) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix((uint64_t) (uintptr_t) cgraph->nodes[0]);
    mix((uint64_t) cgraph->n_nodes);
    mix((uint64_t) ggml_sycl_graph_batch_tokens(cgraph));
    return h;
}

static bool ggml_sycl_graph_update_required(ggml_sycl_graph * graph, ggml_cgraph * cgraph) {
    bool res = false;

    if (cgraph->uid != 0 && cgraph->uid == graph->uid) {
        GGML_SYCL_DEBUG("[SYCL-GRAPH] graph id %" PRIu64 " reused\n", cgraph->uid);
        GGML_ASSERT((int) graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    if ((int) graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_sycl_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

// Reports if ggml_sycl_mul_mat() gives this node to oneDNN. oneDNN chains the submission on events
// made before recording started, which SYCL graphs do not allow.
static bool mul_mat_uses_onednn(int device, ggml_tensor * dst) {
#if GGML_SYCL_DNNL
    if (!g_ggml_sycl_enable_dnn || ggml_sycl_is_in_tiles(dst->src[0])) {
        return false;
    }

    ggml_tensor * src0 = dst->src[0];
    ggml_tensor * src1 = dst->src[1];

    // the branch order below follows the dispatch in ggml_sycl_mul_mat(); the F16 branches end in
    // a vector kernel or the batched oneMKL path, neither of which uses oneDNN
    if (!ggml_backend_buffer_is_sycl_split(src0->buffer) && src0->type == GGML_TYPE_F16) {
        if (ggml_is_permuted(src0) && ggml_is_permuted(src1) && src1->ne[1] == 1) {
            return false;
        }
        if (!ggml_is_contiguous(src0) && !ggml_is_transposed(src1) && src1->ne[1] == 1 && src1->ne[3] == 1) {
            return false;
        }
        if (!ggml_is_transposed(src0) && !ggml_is_transposed(src1) && src1->ne[2] * src1->ne[3] > 1) {
            return false;
        }
    }
#if defined(GGML_SYCL_HAS_BF16) && (GGML_SYCL_DNNL)
    if (!ggml_backend_buffer_is_sycl_split(src0->buffer) && src0->type == GGML_TYPE_BF16 &&
        !ggml_is_transposed(src0) && !ggml_is_transposed(src1) && src1->ne[2] * src1->ne[3] > 1) {
        return g_ggml_sycl_enable_dnn && ggml_sycl_dnnl_has_optimized_gemm(device);
    }
#endif
    if (can_use_mul_mat_batched_f32(src0, src1, dst)) {
        return false;
    }

    // ggml_sycl_op_mul_mat_sycl() is the last resort of the dispatch and the only user of oneDNN.
    // The reorder decision that ggml_sycl_mul_mat() makes between DMMV and MMVQ is left out here:
    // neither uses a library.
    if (can_use_dequantize_mul_mat_vec(src0, src1, dst) || can_use_mul_mat_vec_q(device, src0, src1, dst) ||
        can_use_mul_mat_q(src0, src1, dst)) {
        return false;
    }

    // the branch order below follows ggml_sycl_op_mul_mat_sycl(); graphs are single device only, so
    // row_diff == src0->ne[1] and src1_ncols == src1->ne[1] there
#if defined(GGML_SYCL_HAS_BF16)
    if (src0->type == GGML_TYPE_BF16 && ggml_is_contiguous(src0)) {
        // Direct Xe2 ESIMD XMX kernel handles small-batch BF16 (any nrows >= 1, ncols % 16 == 0) without oneDNN.
        static const int bf16_esimd_max_n = ggml_sycl_get_env("GGML_SYCL_BF16_ESIMD_MAX_N", 16);
        if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(src1) &&
            src1->ne[1] <= bf16_esimd_max_n && src1->ne[2] == 1 && src1->ne[3] == 1 &&
            src0->ne[0] >= 16 && (src0->ne[0] % 16) == 0 && src0->ne[1] >= 1 &&
            ggml_sycl_xmx_enabled(device)) {
            return false;
        }
        return true;
    }
#endif
#ifdef GGML_SYCL_F16
    if ((src0->type == GGML_TYPE_F16 || ggml_is_quantized(src0->type)) && ggml_is_contiguous(src0) &&
        ggml_prec_get_acc(dst) == GGML_PREC_UNDEFINED) {
        return true;
    }
#endif
    // Direct small-K F32 MUL_MAT uses ggml_sycl_mul_mat_f32_small_k() without oneDNN/oneMKL.
    if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
        src0->ne[2] == 1 && src0->ne[3] == 1) {
        const int64_t N_cols = src1->ne[1] * src1->ne[2] * src1->ne[3];
        if (src0->ne[0] >= 1 && src0->ne[0] <= 8 && src0->ne[1] >= 1 && src0->ne[1] <= 8 && N_cols <= 4194304) {
            return false;
        }
        if (src0->ne[0] >= 4 && src0->ne[0] <= 32 && (src0->ne[0] % 4) == 0 && N_cols <= 4096) {
            return false;
        }
    }
    // Small-batch F32 MUL_MAT uses ggml_sycl_mul_mat_f32_small() without oneDNN/oneMKL.
    if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src1->ne[1] <= 16 && (src0->ne[0] % 4) == 0 &&
        ((uintptr_t) src0->data % 16) == 0 && ((uintptr_t) src1->data % 16) == 0) {
        return false;
    }
    // the F32 branch only uses oneDNN for large GEMMs and calls oneMKL directly otherwise
    const int64_t gemm_flops = src0->ne[1] * src1->ne[1] * src0->ne[0];
    return gemm_flops >= SYCL_F32_DNNL_MIN_GEMM_FLOPS;
#else
    GGML_UNUSED(device);
    GGML_UNUSED(dst);
    return false;
#endif
}

// returns true when ggml_sycl_mul_mat_id takes the fallback path that requires stream synchronization:
// neither the fused MMVQ path nor the device-scheduled grouped GEMM (GGML_SYCL_MMID_SCHED) handles dst
static bool ggml_sycl_mul_mat_id_needs_sync(ggml_backend_sycl_context * ctx, const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    if (!src0 || !src1 || !ids || ggml_backend_buffer_is_sycl_split(src0->buffer)) {
        return true;
    }
    const bool reordered = src0->extra && ((const ggml_tensor_extra_gpu *) src0->extra)->optimized_feature.reorder;
    if (ggml_sycl_is_in_tiles(src0) || ggml_sycl_mul_mat_id_should_use_mmvq(dst)) {
        return false;
    }
    return !ggml_sycl_mul_mat_id_device_sched_eligible(dst) ||
           !ggml_sycl_grouped_dequant_gemm_device_supported(src0->type, reordered, ggml_sycl_src1_prec(dst),
               src0->ne[2], ids->ne[0], ids->ne[1], src0->ne[1], src0->ne[0], ctx->stream());
}

// mirrors the paths in ggml_sycl_mul_mat_id() that call opt_for_reorder_id()
static bool mul_mat_id_reorders_src0(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    if (ggml_sycl_mul_mat_id_should_use_mmvq(dst) || src0->type == GGML_TYPE_MXFP4) {
        return true;
    }
    return ggml_sycl_mul_mat_id_device_sched_eligible(dst) &&
           g_ggml_sycl_dynamic_precision != GGML_SYCL_DYNAMIC_PRECISION_F32 &&
           ggml_sycl_xmx_gather_type_enabled(src0->type);
}

// true when the node and its SYCL sources live in this device's buffers (no split or other-device buffers)
static bool graph_node_is_in_local_device(ggml_backend_buffer_type_t device_buft, const ggml_tensor * node) {
    if (!node->buffer || node->buffer->buft != device_buft) {
        return false;
    }
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        const ggml_tensor * src = node->src[j];
        if (!src || !src->buffer) {
            continue;
        }
        if (ggml_backend_buffer_is_sycl_split(src->buffer) ||
            (ggml_backend_buffer_is_sycl(src->buffer) && src->buffer->buft != device_buft)) {
            return false;
        }
    }
    return true;
}

static bool check_graph_compatibility(ggml_backend_sycl_context * ctx, ggml_cgraph * cgraph) {
    static const int allow_multi_dev_graph = ggml_sycl_get_env("GGML_SYCL_GRAPH_MULTI_DEV", 0);
    if (ctx->in_comm_group && !allow_multi_dev_graph) {
        // Avoid cross-queue Level Zero barrier interaction on TP meta graphs unless explicitly enabled
        GGML_LOG_DEBUG("%s: disabling SYCL graphs on TP comm backend\n", __func__);
        return false;
    }
    // Only capture SYCL graphs for decode / small speculative verify batches (<= 16 tokens).
    // Prompt prefills are compute-bound and incur one-time graph finalization overhead.
    static const int graph_max_tokens = ggml_sycl_get_env("GGML_SYCL_GRAPH_MAX_TOKENS", 16);
    if (graph_max_tokens > 0 && ggml_sycl_graph_batch_tokens(cgraph) > graph_max_tokens) {
        return false;
    }

    const ggml_backend_buffer_type_t device_buft = ggml_backend_sycl_buffer_type(ctx->device);

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        // skip the nodes that ggml_backend_sycl_graph_compute_impl() does not run
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_sycl_is_view_or_noop(node)) {
            continue;
        }

        const ggml_op node_op = node->op;

        if (!graph_node_is_in_local_device(device_buft, node)) {
            GGML_LOG_DEBUG("%s: disabling SYCL graphs due to node %s not being device local\n", __func__,
                           ggml_op_name(node_op));
            return false;
        }

        ggml_sycl_prepare_hyper_connection(*ctx, cgraph, i);
        ggml_sycl_prepare_dflash(*ctx, cgraph, i);
        // Reorder expert weights before recording, so the reorder state that
        // ggml_sycl_mul_mat_id_needs_sync() sees is the one the recorded graph runs with.
        if (node_op == GGML_OP_MUL_MAT_ID) {
            ggml_sycl_prepare_moe_tiles(*ctx, cgraph, i);
            if (mul_mat_id_reorders_src0(node)) {
                opt_for_reorder_id(ctx, node->src[0]);
            }
        }

        switch (node_op) {
            default:
                break;
            case GGML_OP_MUL_MAT_ID:
                // The ggml_sycl_mul_mat_id() fallback path does a blocking host wait on the sycl
                // queue after submitting a memcpy operation, but wait() can't be called on a queue
                // that is recording to a graph.
                if (ggml_sycl_mul_mat_id_needs_sync(ctx, node)) {
                    GGML_LOG_DEBUG("%s: disabling SYCL graphs due to host wait in %s\n", __func__,
                                   ggml_op_name(node_op));
                    return false;
                }
                break;
            case GGML_OP_FLASH_ATTN_EXT:
                if (ggml_sycl_flash_attn_ext_uses_onednn(ctx->device, node)) {
                    GGML_LOG_DEBUG("%s: disabling SYCL graphs due to %s using oneDNN\n", __func__,
                                   ggml_op_name(node_op));
                    return false;
                }
                break;
            case GGML_OP_MUL_MAT:
                // We cannot use graphs with ggml_sycl_mul_mat() when SYCL async memory allocation extensions are not available,
                // as SYCL malloc / free and host wait calls are not supported when recording to a graph which are all present
                // in reordering.
                if (!g_ggml_sycl_use_async_mem_op) {
                    GGML_LOG_DEBUG(
                        "%s: disabling SYCL graphs due to unsupported node type when using a compiler without the "
                        "oneAPI async memory allocation extension "
                        "%s\n",
                        __func__, ggml_op_name(node_op));
                    return false;
                }
#ifndef GGML_SYCL_GRAPH_DNNL_SUPPORTED
                if (mul_mat_uses_onednn(ctx->device, node)) {
                    GGML_LOG_DEBUG("%s: disabling SYCL graphs due to %s using oneDNN\n", __func__,
                                   ggml_op_name(node_op));
                    return false;
                }
#endif
                break;
            case GGML_OP_OUT_PROD:
            case GGML_OP_CONV_3D:
            case GGML_OP_SOLVE_TRI:
                // these call oneMKL and wait on the host
                GGML_LOG_DEBUG("%s: disabling SYCL graphs due to unsupported node type %s\n", __func__,
                               ggml_op_name(node_op));
                return false;
        }
    }
    return true;
}
#endif

static ggml_status ggml_backend_sycl_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    auto * sycl_ctx = static_cast<ggml_backend_sycl_context *>(backend->context);

    // set the device on every call: a graph replay does not go through
    // ggml_backend_sycl_graph_compute_impl()
    ggml_sycl_set_main_device(sycl_ctx->device);

#ifdef GGML_SYCL_GRAPH
    bool              use_sycl_graph = false;
    ggml_sycl_graph * graph          = nullptr;

    if (g_ggml_sycl_enable_graph) {
        if (!ggml_sycl_info().devices[sycl_ctx->device].graph_support) {
            // the device does not change, so report this once
            if (sycl_ctx->graph_compatible != false) {
                GGML_LOG_DEBUG("%s: disabling SYCL graphs due to unsupported graph feature on device\n", __func__);
                GGML_LOG_INFO("%s: disabling SYCL graphs\n", __func__);
                sycl_ctx->graph_compatible = false;
            }
        } else {
            graph = sycl_ctx->sycl_graph(ggml_sycl_graph_get_key(cgraph));

            // The nodes of a cgraph do not change while its uid does not, so the compatibility scan
            // runs again only when the uid changes. A uid of 0 means it is not set.
            if (cgraph->uid == 0 || cgraph->uid != graph->compatible_uid) {
                graph->compatible_uid = cgraph->uid;
                graph->compatible     = check_graph_compatibility(sycl_ctx, cgraph);

                if (sycl_ctx->graph_compatible != graph->compatible) {
                    if (graph->compatible) {
                        GGML_LOG_INFO("%s: enabling SYCL graphs\n", __func__);
                    } else {
                        GGML_LOG_INFO("%s: disabling SYCL graphs\n", __func__);
                    }
                    sycl_ctx->graph_compatible = graph->compatible;
                }
            }

            use_sycl_graph = graph->compatible;
        }
    }
    if (use_sycl_graph) {
        const bool properties_changed = ggml_sycl_graph_update_required(graph, cgraph);
        bool replay_graph = false;
        bool sycl_graph_update_required = false;

        graph->stable_calls = properties_changed ? 0 : std::min(graph->stable_calls, g_ggml_sycl_graph_warmup - 1) + 1;
        if (!graph->warmup_complete) {
            // Warmup: record only after GGML_SYCL_GRAPH_WARMUP calls in a row with no property change.
            if (!properties_changed && graph->stable_calls >= g_ggml_sycl_graph_warmup) {
                graph->warmup_complete = true;
                replay_graph = true;
                sycl_graph_update_required = true;
                GGML_SYCL_DEBUG("[SYCL-GRAPH] warmup complete\n");
            }
        } else {
            // Post-warmup: replay graph while properties remain stable.
            if (properties_changed) {
                graph->warmup_complete = false;
                GGML_SYCL_DEBUG("[SYCL-GRAPH] warmup reset\n");
            } else {
                replay_graph = true;
                sycl_graph_update_required = graph->exec_graph == nullptr;
            }
        }

        if (replay_graph) {
            if (sycl_graph_update_required) {
                const bool graph_update_support = ggml_sycl_info().devices[sycl_ctx->device].graph_update_support;

                sycl_ex::command_graph model_sycl_graph(*(sycl_ctx->stream()), {sycl_ex::property::graph::assume_buffer_outlives_graph{}});

                struct recording_guard {
                    bool prev;
                    recording_guard() : prev(g_ggml_sycl_recording_graph) { g_ggml_sycl_recording_graph = true; }
                    ~recording_guard() { g_ggml_sycl_recording_graph = prev; }
                };
                {
                    recording_guard rg;
                    model_sycl_graph.begin_recording(*(sycl_ctx->stream()));
                    ggml_backend_sycl_graph_compute_impl(sycl_ctx, cgraph);
                    model_sycl_graph.end_recording();
                }

                if (!graph->exec_graph || !graph_update_support) {
                    auto exec_graph = graph_update_support ? model_sycl_graph.finalize(sycl_ex::property::graph::updatable{}) :
                                                             model_sycl_graph.finalize();
                    graph->exec_graph = std::make_unique<
                        sycl_ex::command_graph<sycl_ex::graph_state::executable>>(exec_graph);
                } else {
                    try {
                        graph->exec_graph->update(model_sycl_graph);
                        GGML_SYCL_DEBUG("[SYCL-GRAPH] update success\n");
                    } catch (sycl::exception const & e) {
                        // the executable graph cannot be updated due to violated constraints,
                        // so finalize the recorded graph again
                        GGML_SYCL_DEBUG("[SYCL-GRAPH] Exception when updating graph, %s\n", e.what());
                        auto exec_graph = model_sycl_graph.finalize({sycl_ex::property::graph::updatable{}});
                        graph->exec_graph = std::make_unique<
                            sycl_ex::command_graph<sycl_ex::graph_state::executable>>(exec_graph);
                    }
                }
            }

            sycl_ctx->stream()->ext_oneapi_graph(*(graph->exec_graph));
        } else {
            ggml_backend_sycl_graph_compute_impl(sycl_ctx, cgraph);
        }
    } else
#endif
    {
        ggml_backend_sycl_graph_compute_impl(sycl_ctx, cgraph);
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_sycl_event_record(ggml_backend_t backend, ggml_backend_event_t event)
try
{
    ggml_backend_sycl_context *sycl_ctx =
        (ggml_backend_sycl_context *)backend->context;

    sycl::event *sycl_event = static_cast<sycl::event *>(event->context);

    const queue_ptr &stream = sycl_ctx->stream(sycl_ctx->device, 0);
    // Record the current state of the queue
    SYCL_CHECK(CHECK_TRY_ERROR(*sycl_event = stream->ext_oneapi_submit_barrier()));
}
catch (sycl::exception const &exc)
{
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__
              << ", line:" << __LINE__ << std::endl;
    std::exit(1);
}

static void ggml_backend_sycl_event_wait(ggml_backend_t backend, ggml_backend_event_t event) try {
    GGML_SYCL_DEBUG("[SYCL] call %s\n", __func__);
    sycl::event* sycl_event = static_cast<sycl::event*>(event->context);

    if (ggml_backend_is_sycl(backend)) {
        SYCL_CHECK(CHECK_TRY_ERROR(sycl_event->wait()));
    } else
        GGML_ABORT("fatal error");
} catch (sycl::exception const& exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__
              << ", line:" << __LINE__ << std::endl;
    std::exit(1);
}

static void ggml_backend_sycl_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph,
                                              ggml_backend_graph_optimize_params * params) {
    auto & k8_ctx = *static_cast<ggml_backend_sycl_context *>(backend->context);
    auto add_k8_alloc_deps = [&](int start, int last_node) {
        for (int k = start; k < last_node; ++k) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[k], cgraph->nodes[last_node]);
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[k]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[k]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        i = std::max({ i,
            ggml_sycl_gather_delta_net(k8_ctx, cgraph, i, params),
            ggml_sycl_gather_hyper_connection(k8_ctx, cgraph, i, params),
            ggml_sycl_gather_moe_tiles(k8_ctx, cgraph, i, params),
            ggml_sycl_gather_mul_mats(k8_ctx, cgraph, i) });
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (const int n = std::max({ ggml_sycl_match_dflash(k8_ctx, cgraph, i),
                                     ggml_sycl_match_heads(k8_ctx, cgraph, i),
                                     ggml_sycl_match_flash_attn_ext_few(k8_ctx, cgraph, i),
                                     cgraph->nodes[i]->op == GGML_OP_LIGHTNING_INDEXER ? ggml_sycl_match_block_select(k8_ctx, cgraph, i) : 0 })) {
            add_k8_alloc_deps(i, i + n - 1);
            i += n - 1;
        }
    }
    auto add_compute_dep = [&](const ggml_tensor * t, ggml_tensor * until) {
        if (t == nullptr) {
            return;
        }
        ggml_tensor * base = const_cast<ggml_tensor *>(t);
        while (base->view_src != nullptr) {
            base = base->view_src;
        }
        if (base->buffer != nullptr) {
            return;
        }
        params->add_alloc_dep(params->user_data, base, until);
    };
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_sycl_conv_window_match match;
        if (cgraph->nodes[i]->op != GGML_OP_CONCAT || !ggml_sycl_match_conv_window(cgraph, i, match)) {
            continue;
        }
        // Inputs and delayed cache writes must stay allocated until the fused kernel.
        ggml_tensor * cache_dst = match.set_rows ? match.set_rows->src[2] : match.cpy[0]->src[1];
        const ggml_tensor * gr_src = match.state_get_rows ? match.state_get_rows->src[0] : nullptr;
        const ggml_tensor * gr_idx = match.state_get_rows ? match.state_get_rows->src[1] : nullptr;
        const ggml_tensor * conv_deps[] = { match.concat->src[0], match.concat->src[1], cache_dst, match.dyn_taps, match.post_add, gr_src, gr_idx };
        for (const ggml_tensor * t : conv_deps) {
            add_compute_dep(t, match.out);
        }
        i = match.last_idx;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op == GGML_OP_CONCAT) {
            ggml_sycl_loop_ctrl_pre_match lm;
            if (ggml_sycl_match_loop_ctrl_pre(cgraph, i, lm)) {
                add_compute_dep(lm.cur, lm.out);
                add_compute_dep(lm.msg, lm.out);
                i += 3;
                continue;
            }
            ggml_sycl_dspark_rnn_match dm;
            if (ggml_sycl_match_dspark_rnn_step(cgraph, i, dm)) {
                const ggml_tensor * d_deps[] = { dm.w_joint, dm.b_joint, dm.state, dm.w1_prev, dm.hidden_i, dm.f_rnn };
                for (const ggml_tensor * t : d_deps) {
                    add_compute_dep(t, dm.out_markov);
                    if (dm.out_state) add_compute_dep(t, dm.out_state);
                }
                i = dm.last_idx;
                continue;
            }
        }
        if (cgraph->nodes[i]->op == GGML_OP_CONCAT && ggml_get_op_params_i32(cgraph->nodes[i], 0) == 1) {
            ggml_sycl_conv_replay_match crm;
            if (ggml_sycl_match_conv_replay(cgraph, i, crm)) {
                const ggml_tensor * hr_src = crm.hist_get_rows ? crm.hist_get_rows->src[0] : nullptr;
                const ggml_tensor * hr_idx = crm.hist_get_rows ? crm.hist_get_rows->src[1] : nullptr;
                const ggml_tensor * bias_t = crm.add ? ((crm.add->src[0] == crm.conv) ? crm.add->src[1] : crm.add->src[0]) : nullptr;
                const ggml_tensor * cr_deps[] = {
                    crm.win_get_rows->src[0], crm.win_get_rows->src[1], crm.concat->src[1],
                    crm.cpy->src[1], crm.conv->src[1], crm.conv->src[2], bias_t, hr_src, hr_idx
                };
                for (const ggml_tensor * t : cr_deps) {
                    add_compute_dep(t, crm.out);
                }
                i = crm.last_idx;
                continue;
            }
        }
        if (cgraph->nodes[i]->op == GGML_OP_PAD) {
            ggml_sycl_pad_mm_sub_match pm;
            if (ggml_sycl_match_pad_small_k_mm_sub(cgraph, i, pm)) {
                add_compute_dep(pm.src0, pm.out);
                add_compute_dep(pm.src1, pm.out);
                add_compute_dep(pm.sub_src, pm.out);
                i = pm.last_idx;
                continue;
            }
        }
        if (cgraph->nodes[i]->op == GGML_OP_MUL) {
            ggml_sycl_moe_weighted_sum_match wm;
            if (ggml_sycl_match_moe_weighted_sum(cgraph, i, wm)) {
                add_compute_dep(wm.experts, wm.dst);
                add_compute_dep(wm.weights, wm.dst);
                i += wm.skip;
                continue;
            }
        }
        if (cgraph->nodes[i]->op == GGML_OP_RMS_NORM) {
            ggml_sycl_rms_norm_mul_silu_match rnm;
            if (ggml_sycl_match_rms_norm_mul_silu(cgraph, i, rnm)) {
                add_compute_dep(rnm.x, rnm.mul_out);
                add_compute_dep(rnm.w, rnm.mul_out);
                add_compute_dep(rnm.z, rnm.mul_out);
                i += rnm.skip;
                continue;
            }
            ggml_sycl_rms_norm_scale_pair_match rsp;
            if (ggml_sycl_match_rms_norm_scale_pair(cgraph, i, rsp)) {
                add_compute_dep(rsp.rms0->src[0], rsp.scale1);
                add_compute_dep(rsp.rms1->src[0], rsp.scale0);
                add_compute_dep(rsp.scale0, rsp.scale1);
                i += rsp.skip;
                continue;
            }
        }
        if (cgraph->nodes[i]->op == GGML_OP_ADD) {
            ggml_sycl_gdn_ba_match bam;
            if (ggml_sycl_match_gdn_beta_alpha(cgraph, i, bam)) {
                add_compute_dep(bam.alpha, bam.gate_out);
                add_compute_dep(bam.dt, bam.gate_out);
                add_compute_dep(bam.ssm_a, bam.gate_out);
                if (bam.beta_out) {
                    add_compute_dep(bam.alpha, bam.beta_out);
                    add_compute_dep(bam.dt, bam.beta_out);
                    add_compute_dep(bam.ssm_a, bam.beta_out);
                    add_compute_dep(bam.beta, bam.beta_out);
                    add_compute_dep(bam.gate_out, bam.beta_out);
                }
                i += bam.skip;
                continue;
            }
        }
        if (cgraph->nodes[i]->op == GGML_OP_FILL) {
            ggml_sycl_qsa_k_raw_match krm;
            if (ggml_sycl_match_qsa_k_raw_set_rows(cgraph, i, krm)) {
                add_compute_dep(krm.k_raw, krm.set_rows);
                add_compute_dep(krm.k_idxs, krm.set_rows);
                i += krm.skip;
                continue;
            }
        }
        if (cgraph->nodes[i]->op == GGML_OP_CONT) {
            ggml_sycl_qsa_kpool_match kpm;
            if (ggml_sycl_match_qsa_kpool(cgraph, i, kpm)) {
                ggml_tensor * out = kpm.set_rows ? kpm.set_rows : kpm.rope;
                add_compute_dep(kpm.rows_src, out);
                add_compute_dep(kpm.mul_w, out);
                add_compute_dep(kpm.rope->src[1], out);
                if (kpm.rope->src[2]) add_compute_dep(kpm.rope->src[2], out);
                if (kpm.set_rows) add_compute_dep(kpm.set_rows->src[1], out);
                i += kpm.skip;
                continue;
            }
            ggml_sycl_cont_unary_mul_match cum;
            if (ggml_sycl_match_cont_unary_mul(cgraph, i, cum)) {
                add_compute_dep(cum.strided_src, cum.dst);
                add_compute_dep(cum.other_src, cum.dst);
                i += 2;
                continue;
            }
        }
        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT_ID) {
            ggml_sycl_mmid_wsum_match wm2;
            if (ggml_sycl_match_mul_mat_id_wsum(cgraph, i, wm2)) {
                add_compute_dep(wm2.mmid->src[0], wm2.wm.dst);
                add_compute_dep(wm2.mmid->src[1], wm2.wm.dst);
                add_compute_dep(wm2.mmid->src[2], wm2.wm.dst);
                add_compute_dep(wm2.wm.weights, wm2.wm.dst);
                i += wm2.skip;
                continue;
            }
        }
        if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT) {
            ggml_sycl_ssm_ba_mm_match sbam;
            if (ggml_sycl_match_ssm_ba_mm(cgraph, i, sbam)) {
                add_compute_dep(sbam.w_ba, sbam.gate_out);
                add_compute_dep(sbam.cur, sbam.gate_out);
                add_compute_dep(sbam.dt, sbam.gate_out);
                add_compute_dep(sbam.ssm_a, sbam.gate_out);
                add_compute_dep(sbam.w_ba, sbam.beta_out);
                add_compute_dep(sbam.cur, sbam.beta_out);
                add_compute_dep(sbam.dt, sbam.beta_out);
                add_compute_dep(sbam.ssm_a, sbam.beta_out);
                add_compute_dep(sbam.gate_out, sbam.beta_out);
                i += sbam.skip;
                continue;
            }
            ggml_sycl_q8_hc_silu_match qhm;
            if (ggml_sycl_match_q8_0_hc_scale_silu(cgraph, i, qhm)) {
                add_compute_dep(qhm.w, qhm.silu_node);
                add_compute_dep(qhm.act, qhm.silu_node);
                if (qhm.has_view) {
                    add_compute_dep(qhm.scale_node, qhm.silu_node);
                }
                i += qhm.skip;
                continue;
            }
            ggml_sycl_gated_shexp_match sm;
            if (ggml_sycl_match_gated_shexp_add(cgraph, i, sm)) {
                add_compute_dep(sm.w, sm.out);
                add_compute_dep(sm.cur, sm.out);
                add_compute_dep(sm.shexp, sm.out);
                add_compute_dep(sm.moe, sm.out);
                i += 3;
                continue;
            }
            if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU &&
                ggml_sycl_can_fuse(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, {})) {
                ggml_tensor * glu = cgraph->nodes[i + 2];
                add_compute_dep(glu->src[0]->src[0], glu);
                add_compute_dep(glu->src[1]->src[0], glu);
                add_compute_dep(glu->src[1]->src[1], glu);
                i += 2;
                continue;
            }
            ggml_sycl_bf16_mv_epilogue_match bm;
            if (ggml_sycl_match_bf16_mv_add2_softcap(cgraph, i, bm)) {
                add_compute_dep(bm.x, bm.out);
                add_compute_dep(bm.b1, bm.out);
                add_compute_dep(bm.b2, bm.out);
                i = bm.last_idx;
                continue;
            }
        }
    }
    // Keep GET_ROWS inputs live until LIGHTNING_INDEXER when fused (GGML_SYCL_FUSE_LI_GET_ROWS),
    // keep TOP_K_MASK inputs live until FLASH_ATTN_EXT when bypassed (GGML_SYCL_FUSE_QSA_TKM_FA),
    // and keep raw q/k + pending cache/rows live until GATED_DELTA_NET when fused (Track 2A).
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * n = cgraph->nodes[i];
        if (n->op == GGML_OP_GATED_DELTA_NET) {
            if (n->src[0] && n->src[0]->op == GGML_OP_SCALE && n->src[0]->src[0] &&
                n->src[0]->src[0]->op == GGML_OP_RMS_NORM) {
                add_compute_dep(n->src[0]->src[0]->src[0], n);
            }
            if (n->src[1] && n->src[1]->op == GGML_OP_SCALE && n->src[1]->src[0] &&
                n->src[1]->src[0]->op == GGML_OP_RMS_NORM) {
                add_compute_dep(n->src[1]->src[0]->src[0], n);
            }
            for (int s = 6; s <= 8; ++s) {
                const ggml_tensor * p_in = n->src[s];
                if (!p_in) continue;
                const ggml_tensor * gr = (p_in->op == GGML_OP_RESHAPE && p_in->src[0]) ? p_in->src[0] : p_in;
                if (gr->op == GGML_OP_GET_ROWS && gr->src[0] && gr->src[1]) {
                    add_compute_dep(gr->src[0], n);
                    add_compute_dep(gr->src[1], n);
                }
            }
        } else if (n->op == GGML_OP_LIGHTNING_INDEXER && n->src[1]) {
            const ggml_tensor * k_in = n->src[1];
            const ggml_tensor * gr   = (k_in->op == GGML_OP_RESHAPE && k_in->src[0]) ? k_in->src[0] : k_in;
            if (gr->op == GGML_OP_GET_ROWS && gr->src[0] && gr->src[1]) {
                add_compute_dep(gr->src[0], n);
                add_compute_dep(gr->src[1], n);
            }
        } else if (n->op == GGML_OP_FLASH_ATTN_EXT && n->src[3]) {
            const ggml_tensor * m_in = n->src[3];
            const ggml_tensor * tkm  = (m_in->op == GGML_OP_RESHAPE && m_in->src[0]) ? m_in->src[0] : m_in;
            if (tkm->op == GGML_OP_TOP_K_MASK) {
                add_compute_dep(tkm->src[0], n);
                add_compute_dep(tkm->src[1], n);
                add_compute_dep(tkm->src[2], n);
                add_compute_dep(tkm->src[3], n);
                add_compute_dep(tkm->src[4], n);
            } else if (n->src[5] && n->src[5]->op == GGML_OP_CUSTOM && tkm->op == GGML_OP_CUSTOM) {
                const char * id_r = ggml_internal_op_id(n->src[5]);
                const char * id_m = ggml_internal_op_id(tkm);
                if (id_r && id_m && std::strcmp(id_r, "ggml_internal_top_k_rows") == 0 &&
                    std::strcmp(id_m, "ggml_internal_top_k_rows") == 0) {
                    add_compute_dep(n->src[5]->src[0], n);
                    add_compute_dep(n->src[5]->src[1], n);
                    add_compute_dep(n->src[5]->src[2], n);
                    add_compute_dep(n->src[5]->src[3], n);
                }
            }
        }
    }
    // Keep wide-residual write_step inputs live across mm_mix so gallocr never aliases mm_mix onto u.
    for (int i = 0; i + 2 < cgraph->n_nodes; ++i) {
        ggml_tensor * mm_w   = cgraph->nodes[i + 0];
        ggml_tensor * add    = cgraph->nodes[i + 1];
        ggml_tensor * mm_mix = cgraph->nodes[i + 2];
        if (mm_w->op == GGML_OP_MUL_MAT && add->op == GGML_OP_ADD && mm_mix->op == GGML_OP_MUL_MAT &&
            mm_w->src[0] && mm_w->src[1] &&
            mm_w->src[0]->type == GGML_TYPE_F32 && mm_w->src[0]->ne[0] == 1 &&
            mm_w->src[0]->ne[1] >= 2 && mm_w->src[0]->ne[1] <= 8 &&
            (add->src[0] == mm_w || add->src[1] == mm_w) &&
            mm_mix->src[1] == add && mm_mix->src[0] &&
            mm_mix->src[0]->ne[0] == mm_w->src[0]->ne[1] && mm_mix->src[0]->ne[1] == mm_w->src[0]->ne[1]) {
            ggml_tensor * mp = (add->src[0] == mm_w) ? add->src[1] : add->src[0];
            add_compute_dep(mm_w->src[1], mm_mix);
            add_compute_dep(mp, mm_mix);
        }
    }
    ggml_sycl_topk_moe_add_alloc_deps(cgraph, params);
    ggml_sycl_hc_add_alloc_deps(cgraph, params);
}

static ggml_backend_i ggml_backend_sycl_interface = {
    /* .get_name                = */ ggml_backend_sycl_get_name,
    /* .free                    = */ ggml_backend_sycl_free,
    /* .set_tensor_async        = */ ggml_backend_sycl_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_sycl_get_tensor_async,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ ggml_backend_sycl_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_sycl_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_sycl_graph_compute,
    /* .event_record            = */ ggml_backend_sycl_event_record,
    /* .event_wait              = */ ggml_backend_sycl_event_wait,
    /* .graph_optimize          = */ ggml_backend_sycl_graph_optimize,
};

static ggml_guid_t ggml_backend_sycl_guid() {
    static ggml_guid guid = { 0x58, 0x05, 0x13, 0x8f, 0xcd, 0x3a, 0x61, 0x9d, 0xe7, 0xcd, 0x98, 0xa9, 0x03, 0xfd, 0x7c, 0x53 };
    return &guid;
}

bool ggml_backend_is_sycl(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_sycl_guid());
}

int ggml_backend_sycl_get_device_count(void) {
    return ggml_sycl_info().device_count;
}


// backend device

static const char * ggml_backend_sycl_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_sycl_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *)dev->context;
    return ctx->description.c_str();
}

static void ggml_backend_sycl_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_SYCL_DEBUG("[SYCL] call %s\n", __func__);
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *) dev->context;
    if (!sycl_get_mem_info(ctx->device, free, total)) {
        GGML_ABORT("[%s] failed to get device memory size", __func__);
    }
    GGML_SYCL_DEBUG("[SYCL] call %s total %zu free %zu\n", __func__, *total, *free);
    ggml_sycl_memtrace_report_device("device memory query (dev)", ctx->device, *free, *total);
}

static enum ggml_backend_dev_type ggml_backend_sycl_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *)dev->context;
    const sycl_device_info & info = ggml_sycl_info().devices[ctx->device];
    if (info.l0_device_type_valid && !info.l0_discrete_gpu) {
        return GGML_BACKEND_DEVICE_TYPE_IGPU;
    }
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_sycl_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name        = ggml_backend_sycl_device_get_name(dev);
    props->description = ggml_backend_sycl_device_get_description(dev);
    props->type        = ggml_backend_sycl_device_get_type(dev);
    ggml_backend_sycl_device_get_memory(dev, &props->memory_free, &props->memory_total);

    bool host_buffer = getenv("GGML_SYCL_NO_PINNED") == nullptr;
#ifdef GGML_SYCL_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ true,
    };
}

static ggml_backend_t ggml_backend_sycl_device_init(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *)dev->context;
    return ggml_backend_sycl_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_sycl_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *)dev->context;
    return ggml_backend_sycl_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_sycl_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *) dev->context;
    return ggml_backend_sycl_host_buffer_type_for_device(ctx->device);
}

static ggml_backend_buffer_t ggml_backend_sycl_device_buffer_from_host_ptr(ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_UNUSED(dev);
    GGML_UNUSED(ptr);
    GGML_UNUSED(size);
    GGML_UNUSED(max_tensor_size);
    return nullptr;
}

static bool do_ggml_backend_sycl_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    const ggml_tensor * src0_scale = ggml_get_src_scale(op, 0);
    if (src0_scale != nullptr) {
        if ((op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID) ||
            src0_scale->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(op) ||
            (src0_scale->buffer != nullptr && ggml_backend_buffer_is_sycl_split(src0_scale->buffer)) ||
            (op->src[0]->buffer != nullptr && ggml_backend_buffer_is_sycl_split(op->src[0]->buffer))) {
            return false;
        }
    }

    ggml_backend_sycl_device_context *sycl_ctx =
        (ggml_backend_sycl_device_context *)dev->context;
    int device = sycl_ctx->device;
    switch (op->op) {
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            }
        case GGML_OP_CONV_2D:
            // WHCN: contiguous [KW,KH,IC,OC] kernel and [W,H,C,N] input
            // CWHN: channel-fastest input (C fastest) and kernel with OC fastest
            return (ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) ||
                   (op->src[1]->nb[2] == ggml_type_size(op->src[1]->type) &&
                    op->src[0]->nb[3] == ggml_type_size(op->src[0]->type));
        case GGML_OP_CONV_2D_DW: {
            // WHCN: contiguous [KW,KH,1,C] kernel and [W,H,C,N] input
            // CWHN: channel-fastest input and kernel (C fastest)
            const ggml_tensor * kernel = op->src[0];
            const ggml_tensor * input  = op->src[1];
            const bool whcn = ggml_is_contiguous(kernel) && ggml_is_contiguous(input);
            const bool cwhn = ggml_is_contiguous_channels(input) &&
                              kernel->nb[3] == ggml_type_size(kernel->type) &&
                              kernel->nb[0] == kernel->ne[3] * kernel->nb[3] &&
                              kernel->nb[1] == kernel->ne[0] * kernel->nb[0];
            return (kernel->type == GGML_TYPE_F32 || kernel->type == GGML_TYPE_F16
#ifdef GGML_SYCL_HAS_BF16
                    || kernel->type == GGML_TYPE_BF16
#endif
                   ) &&
                   input->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && (whcn || cwhn);
        }
        case GGML_OP_CONV_TRANSPOSE_2D:
            return true;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_CEIL:
                    return true;
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    return true;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    // the fused GLU kernels only have f32/f16 instantiations
                    return ggml_is_contiguous_1(op->src[0]) &&
                           (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16);
                default:
                    return false;
            }
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                if (op->type != GGML_TYPE_F32) { // the kernels write an F32 result
                    return false;
                }
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];

                if (a->ne[3] != b->ne[3]) {
                    return false;
                }

                ggml_type src0_type = op->src[0]->type;

                // TODO: The configuration below needs more work to be supported with oneDNN
                if (ggml_is_permuted(a) && !ggml_is_contiguous(a) &&
                    a->ne[2] > 1 && a->ne[3] > 1 && src0_type == GGML_TYPE_F16) {
                  return false;
                }

                // TODO: This specific configuration can fail with oneDNN and needs more debugging
                if (!ggml_is_permuted(a) && ggml_is_permuted(b) && b->ne[2] > 1 && b->ne[3] > 1 &&
                    a->ne[0] > 128 && a->ne[2] == 1 && src0_type == GGML_TYPE_F16) {
                    return false;
                }

                if (src0_type == GGML_TYPE_TQ2_0 || src0_type == GGML_TYPE_TQ1_0 || src0_type == GGML_TYPE_PTQ1_0) {
                    return false;
                }

                // MUL_MAT_ID copies the src1 rows as F32
                if (op->op == GGML_OP_MUL_MAT_ID && b->type != GGML_TYPE_F32) {
                    return false;
                }

                if (op->op == GGML_OP_MUL_MAT &&
                    (ggml_prec_get_src(op, 1) == GGML_PREC_BF16 || ggml_prec_get_src(op, 1) == GGML_PREC_F32)) {
                    return false;
                }

                return true;
            }
        case GGML_OP_OUT_PROD:
            return ggml_is_contiguous(op->src[0]) && op->type == GGML_TYPE_F32 &&
                   (op->src[0]->type == GGML_TYPE_F32 ||
                    (op->src[0]->type == GGML_TYPE_Q1_0 && op->src[0]->ne[2] == op->src[1]->ne[2] &&
                     op->src[0]->ne[3] == op->src[1]->ne[3])) &&
                   op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_I32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_0:
                        return true;
                    default:
                        return false;
                }
            }
        case GGML_OP_GET_ROWS_BACK:
            // return true;
             return op->type == GGML_TYPE_F32 &&
                 (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                 op->src[1]->type == GGML_TYPE_I32 &&
                 op->ne[2] == 1 && op->ne[3] == 1;
         case GGML_OP_SET:
               return (op->type == GGML_TYPE_F32) &&
                      (op->src[0] && op->src[1]) &&
                      (op->src[0]->type == GGML_TYPE_F32) &&
                      (op->src[1]->type == GGML_TYPE_F32);

        case GGML_OP_SET_ROWS:
            {
                if (op->type == GGML_TYPE_TQ2_0 || op->type == GGML_TYPE_TQ1_0 || op->type == GGML_TYPE_PTQ1_0) {
                    return false;
                }
                auto res = (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                           (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
                return res;
            }
        case GGML_OP_DSV4_HC_PRE:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_POST:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 &&
                (op->src[3] == nullptr || op->src[3]->type == GGML_TYPE_F32) &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_LIGHTNING_INDEXER:
            return op->src[0]->type == GGML_TYPE_F32 &&
                (op->src[1]->type == GGML_TYPE_F16 || op->src[1]->type == GGML_TYPE_F32 ||
                 op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_Q8_0 ||
                 op->src[1]->type == GGML_TYPE_Q5_1 || op->src[1]->type == GGML_TYPE_Q5_0 ||
                 op->src[1]->type == GGML_TYPE_Q4_1 || op->src[1]->type == GGML_TYPE_Q4_0 ||
                 op->src[1]->type == GGML_TYPE_IQ4_NL) &&
                op->src[2]->type == GGML_TYPE_F32 &&
                (op->src[3]->type == GGML_TYPE_F16 || op->src[3]->type == GGML_TYPE_I32) &&
                op->type == GGML_TYPE_F32 &&
                op->src[0]->ne[0] == WARP_SIZE * 8;
        case GGML_OP_TOP_K_MASK:
            return (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32) &&
                op->src[0]->type == op->type;
        case GGML_OP_CUSTOM:
            {
                const char * id = ggml_internal_op_id(op);
                if (id == nullptr) {
                    return false;
                }
                if (std::strcmp(id, "ggml_internal_top_k_rows") == 0) {
                    return ggml_sycl_internal_top_k_rows_supported(op);
                }
                if (std::strcmp(id, "ggml_internal_dflash2_conv") == 0) {
                    return ggml_sycl_internal_dflash2_conv_supported(op);
                }
                if (std::strcmp(id, "ggml_internal_dflash2_selector") == 0) {
                    return ggml_sycl_internal_dflash2_selector_supported(op, ((ggml_backend_sycl_device_context *) dev->context)->device);
                }
                return false;
            }
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;

                if (src0_type == GGML_TYPE_F16) {
                    if (src1_type == GGML_TYPE_Q2_K ||
                        src1_type == GGML_TYPE_Q3_K ||
                        src1_type == GGML_TYPE_Q4_K ||
                        src1_type == GGML_TYPE_Q5_K ||
                        src1_type == GGML_TYPE_Q6_K ||
                        src1_type == GGML_TYPE_IQ2_XXS ||
                        src1_type == GGML_TYPE_IQ2_XS ||
                        src1_type == GGML_TYPE_IQ2_S ||
                        src1_type == GGML_TYPE_IQ3_XXS ||
                        src1_type == GGML_TYPE_IQ1_S ||
                        src1_type == GGML_TYPE_IQ1_M ||
                        src1_type == GGML_TYPE_IQ3_S ||
                        src1_type == GGML_TYPE_IQ4_XS) {
                        return false;
                    }
                }

                if (src0_type == GGML_TYPE_BF16) {
                    if (src1_type == GGML_TYPE_Q4_0 || //big error in ut
                        src1_type == GGML_TYPE_Q4_1 || //big error in ut
                        src1_type == GGML_TYPE_Q8_0 || //big error in ut
                        src1_type == GGML_TYPE_Q2_K ||
                        src1_type == GGML_TYPE_Q3_K ||
                        src1_type == GGML_TYPE_Q4_K ||
                        src1_type == GGML_TYPE_Q5_K ||
                        src1_type == GGML_TYPE_Q6_K ||
                        src1_type == GGML_TYPE_IQ2_XXS ||
                        src1_type == GGML_TYPE_IQ2_XS ||
                        src1_type == GGML_TYPE_IQ2_S ||
                        src1_type == GGML_TYPE_IQ3_XXS ||
                        src1_type == GGML_TYPE_IQ1_S ||
                        src1_type == GGML_TYPE_IQ1_M ||
                        src1_type == GGML_TYPE_IQ3_S ||
                        src1_type == GGML_TYPE_IQ4_XS) {
                        return false;
                    }
                }

                if (src0_type == GGML_TYPE_F32) {
                    if (src1_type == GGML_TYPE_Q2_K ||
                        src1_type == GGML_TYPE_Q3_K ||
                        src1_type == GGML_TYPE_Q4_K ||
                        src1_type == GGML_TYPE_Q5_K ||
                        src1_type == GGML_TYPE_Q6_K ||
                        src1_type == GGML_TYPE_IQ2_XXS ||
                        src1_type == GGML_TYPE_IQ2_XS ||
                        src1_type == GGML_TYPE_IQ2_S ||
                        src1_type == GGML_TYPE_IQ3_XXS ||
                        src1_type == GGML_TYPE_IQ1_S ||
                        src1_type == GGML_TYPE_IQ1_M ||
                        src1_type == GGML_TYPE_IQ3_S ||
                        src1_type == GGML_TYPE_IQ4_XS) {
                        return false;
                    }
                }

                if (src1_type == GGML_TYPE_F32) {
                    if (src0_type == GGML_TYPE_Q1_0 ||
                        src0_type == GGML_TYPE_NVFP4 ||
                        src0_type == GGML_TYPE_Q2_K ||
                        src0_type == GGML_TYPE_Q3_K ||
                        src0_type == GGML_TYPE_Q4_K ||
                        src0_type == GGML_TYPE_Q5_K ||
                        src0_type == GGML_TYPE_Q6_K ||
                        src0_type == GGML_TYPE_IQ2_XXS ||
                        src0_type == GGML_TYPE_IQ2_XS ||
                        src0_type == GGML_TYPE_IQ2_S ||
                        src0_type == GGML_TYPE_IQ3_XXS ||
                        src0_type == GGML_TYPE_IQ1_S ||
                        src0_type == GGML_TYPE_IQ1_M ||
                        src0_type == GGML_TYPE_IQ3_S ||
                        src0_type == GGML_TYPE_IQ4_NL ||
                        src0_type == GGML_TYPE_IQ4_XS
                    ) {
                        return false;
                    }
                }

                if (src0_type == src1_type) {
                    if (src1_type == GGML_TYPE_IQ2_XXS ||
                        src1_type == GGML_TYPE_IQ2_XS ||
                        src1_type == GGML_TYPE_IQ2_S ||
                        src1_type == GGML_TYPE_IQ3_XXS ||
                        src1_type == GGML_TYPE_IQ3_S ||
                        src1_type == GGML_TYPE_IQ1_S ||
                        src1_type == GGML_TYPE_IQ1_M ||
                        src1_type == GGML_TYPE_TQ2_0 ||
                        src1_type == GGML_TYPE_TQ1_0 ||
                        src1_type == GGML_TYPE_PTQ1_0) {
                        return false;
                    }
                }

                if (src0_type == GGML_TYPE_TQ2_0 || src1_type == GGML_TYPE_TQ2_0 ||
                    src0_type == GGML_TYPE_TQ1_0 || src1_type == GGML_TYPE_TQ1_0 ||
                    src0_type == GGML_TYPE_PTQ1_0 || src1_type == GGML_TYPE_PTQ1_0) {
                    return false;
                }

                return true;
            }
        case GGML_OP_REPEAT_BACK:
            {
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32;
            }
        case GGML_OP_CONCAT:
        case GGML_OP_DUP:
        case GGML_OP_ARGMAX:
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_SUB:
        case GGML_OP_COUNT_EQUAL:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_REPEAT:
            return true;
        case GGML_OP_PAD_REFLECT_1D:
            return ggml_is_contiguous(op->src[0]) && op-> type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_CLAMP:
        case GGML_OP_LOG:
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
            return true;
        case GGML_OP_GROUP_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op);
        case GGML_OP_RMS_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_RMS_NORM_BACK:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_SCALE:
            // the scale kernel is f32 only
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && ggml_are_same_shape(op->src[0], op);
        case GGML_OP_CONT:
            return true;
        case GGML_OP_TRI:
            {
                const ggml_tensor * src0 = op->src[0];
                return src0 &&
                       op->type == GGML_TYPE_F32 &&
                       ggml_is_contiguous(src0);
            }
        case GGML_OP_SOFT_MAX:
            return true;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f;
        }
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_UPSCALE:
            return true;
        case GGML_OP_COL2IM_1D:
            return ggml_is_contiguous(op->src[0]) &&
                   (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16
#ifdef GGML_SYCL_HAS_BF16
                    || op->type == GGML_TYPE_BF16
#endif
                   ) &&
                   op->src[0]->type == op->type;
        case GGML_OP_CONV_3D: {
            const int32_t * opts = (const int32_t *) op->op_params;
            // zero kernel volume, channels or output makes the im2col GEMM degenerate (k == 0 or m == 0)
            // and MKL BLAS rejects it; let those fall back to the CPU backend
            const int64_t knl_n_total = op->src[0]->ne[0] * op->src[0]->ne[1] * op->src[0]->ne[2] * opts[9];
            const int64_t patch_total = op->ne[0] * op->ne[1] * op->ne[2] * opts[10];
            return op->type == GGML_TYPE_F32 &&
                   (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op->src[1]) &&
                   knl_n_total > 0 && patch_total > 0;
        }
        case GGML_OP_SUM:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_ARGSORT:
            return true;
        case GGML_OP_TOP_K: {
            const ggml_tensor * src0 = op->src[0];
            const int k = op->ne[0];
            return src0 &&
                op->type == GGML_TYPE_I32 &&
                src0->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(src0) &&
                k > 0 && k <= src0->ne[0];
        }
        case GGML_OP_POOL_2D:
        case GGML_OP_POOL_1D:
        case GGML_OP_ACC:
            return true;
        case GGML_OP_PAD:
            if (ggml_get_op_params_i32(op, 8) != 0) {
                return false;
            }
            return true;
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_RWKV_WKV7:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            return true;
        case GGML_OP_GATED_DELTA_NET: {
            const bool qkv_ok = op->src[0]->type == GGML_TYPE_F32
#ifdef GGML_SYCL_HAS_BF16
                || op->src[0]->type == GGML_TYPE_BF16
#endif
                ;
            // replay of pending tokens (src[6..9]) always has a single state slot
            return qkv_ok && op->src[1]->type == op->src[0]->type && op->src[2]->type == op->src[0]->type &&
                   (op->src[6] == nullptr || ggml_get_op_params_i32(op, 0) == 1);
        }
        case GGML_OP_SSM_CONV: {
            const bool sx_ok = op->src[0]->type == GGML_TYPE_F32
#ifdef GGML_SYCL_HAS_BF16
                || op->src[0]->type == GGML_TYPE_BF16
#endif
                ;
            return sx_ok && op->type == op->src[0]->type && op->src[1]->type == GGML_TYPE_F32;
        }
        case GGML_OP_ROLL:
            return op->type == GGML_TYPE_F32;
        case GGML_OP_ARANGE:
            return op->type == GGML_TYPE_F32;
        case GGML_OP_SSM_SCAN:
            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 128 || d_state == 256) && d_head % WARP_SIZE == 0)
                return (op->src[0]->ne[0] == 128 || op->src[0]->ne[0] == 256) && op->src[0]->ne[1] % WARP_SIZE == 0;
            } else {
                // TODO Mamba-1 not yet ported to SYCL
                return false;
            }
        case GGML_OP_FILL:
            return op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16;
        case GGML_OP_CUMSUM:
        case GGML_OP_DIAG:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            return true;
        case GGML_OP_SOLVE_TRI:
            return op->src[0]->ne[0] <= SYCL_SOLVE_TRI_MAX_N && op->src[1]->ne[0] <= SYCL_SOLVE_TRI_MAX_K;
        case GGML_OP_FLASH_ATTN_EXT:
            // dense bias is not supported
            return (!ggml_flash_attn_ext_has_bias(op) || ggml_flash_attn_ext_bias_is_indexed(op)) && ggml_sycl_flash_attn_ext_supported(device, op);
        default:
            return false;
    }

    GGML_UNUSED(dev);
}

static bool ggml_backend_sycl_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    bool res = do_ggml_backend_sycl_device_supports_op(dev, op);
    GGML_SYCL_DEBUG("[SYCL] call %s op->op=%s op->type=%s -> %s\n", __func__, ggml_op_name(op->op),
                    ggml_type_name(op->type), res ? "true" : "false");
    return res;
}

static bool ggml_backend_sycl_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    if (buft->iface.get_name != ggml_backend_sycl_buffer_type_get_name) {
        return false;
    }
    ggml_backend_sycl_buffer_type_context * buft_ctx = (ggml_backend_sycl_buffer_type_context *)buft->context;
    ggml_backend_sycl_device_context * sycl_ctx = (ggml_backend_sycl_device_context *)dev->context;
    return buft_ctx->device == sycl_ctx->device;
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_sycl_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_sycl_device_context * sycl_ctx = (ggml_backend_sycl_device_context *)dev->context;
    return get_op_batch_size(op) >= sycl_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t
ggml_backend_sycl_device_event_new(ggml_backend_dev_t dev) {

#ifdef GGML_SYCL_NO_PEER_COPY
    return nullptr;
#else
  sycl::event *event_ptr = new sycl::event();

  return new ggml_backend_event{
      /* .device = */ dev,
      /* .context = */ event_ptr,
  };
#endif
}

static void ggml_backend_sycl_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) try {
  GGML_UNUSED(dev);
  if (event == nullptr) {
    return;
  }

  if (event->context != nullptr) {
    sycl::event *sycl_event = static_cast<sycl::event *>(event->context);
    delete sycl_event;
    event->context = nullptr;
  }

  delete event;
} catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}


static void ggml_backend_sycl_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) try {
  GGML_UNUSED(dev);
  GGML_SYCL_DEBUG("[SYCL] call %s\n", __func__);

  sycl::event *sycl_event = static_cast<sycl::event *>(event->context);
  SYCL_CHECK(CHECK_TRY_ERROR(sycl_event->wait()));
} catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static const ggml_backend_device_i ggml_backend_sycl_device_interface = {
    /* .get_name                = */ ggml_backend_sycl_device_get_name,
    /* .get_description         = */ ggml_backend_sycl_device_get_description,
    /* .get_memory              = */ ggml_backend_sycl_device_get_memory,
    /* .get_type                = */ ggml_backend_sycl_device_get_type,
    /* .get_props               = */ ggml_backend_sycl_device_get_props,
    /* .init_backend            = */ ggml_backend_sycl_device_init,
    /* .get_buffer_type         = */ ggml_backend_sycl_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_sycl_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ ggml_backend_sycl_device_buffer_from_host_ptr,
    /* .supports_op             = */ ggml_backend_sycl_device_supports_op,
    /* .supports_buft           = */ ggml_backend_sycl_device_supports_buft,
    /* .offload_op              = */ ggml_backend_sycl_device_offload_op,
    /* .event_new               = */ ggml_backend_sycl_device_event_new,
    /* .event_free              = */ ggml_backend_sycl_device_event_free,
    /* .event_synchronize       = */ ggml_backend_sycl_device_event_synchronize,
};

// backend reg

struct ggml_backend_sycl_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_sycl_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_SYCL_NAME;
}

static size_t ggml_backend_sycl_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_sycl_reg_context * ctx = (ggml_backend_sycl_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_sycl_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_sycl_reg_context * ctx = (ggml_backend_sycl_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

// ==========================================================================
// Tensor parallelism (--split-mode tensor) for the SYCL backend.
//
// The meta-backend invokes these three entry points via get_proc_address:
//   * ggml_backend_sycl_comm_init             - one-time per-graph setup
//   * ggml_backend_sycl_comm_allreduce_tensor - per-allreduce step
//   * ggml_backend_sycl_comm_free             - tear-down
//
// For N=2 (dual-GPU), selects the fastest safe transport per tensor size:
//
//   * Direct P2P fused kernel (same SYCL context + peer access supported +
//     nelem <= GGML_SYCL_COMM_P2P_MAX_NELEM, default 65536):
//     Unidirectional single-GPU fused load+add+store over peer USM
//     (q1 barrier -> q0 kernel reads/writes both tensors -> q1 barrier).
//     Zero host RAM traffic, zero temp buffers, zero host wait(), and
//     acyclic cross-queue sync (avoids PCIe root-complex P2P contention).
//
//   * Large / non-P2P path: double-buffered pinned host staging.
//     Double-buffering eliminates the per-call e_h2d.wait() stall on the
//     host thread when devices share a SYCL context. For FP32 tensors >= 32K
//     elements, BF16 compression halves PCIe payload with vectorized packs.
//
// Runtime controls:
//   * GGML_SYCL_COMM_P2P           (default 1): enable direct P2P kernel
//   * GGML_SYCL_COMM_P2P_MAX_NELEM (default 65536): max nelem for P2P kernel
//   * GGML_SYCL_COMM_ASYNC_HOST    (default 1): double-buffered async host path
// ==========================================================================

struct ggml_backend_sycl_comm_context {
    std::vector<ggml_backend_t> backends;
    // ONE persistent per-device byte buffer, 4*nelem bytes.  Both the
    // FP32 small-tensor path and the BF16 large-tensor path share it
    // by reinterpreting.
    std::unique_ptr<ggml_sycl_pool_alloc<uint8_t>> buf0;
    std::unique_ptr<ggml_sycl_pool_alloc<uint8_t>> buf1;
    int64_t buf_nelem = 0;

    // Double-buffered pinned host staging per device context.
    uint8_t * host_out[2][2] = { { nullptr, nullptr }, { nullptr, nullptr } };
    uint8_t * host_in[2]     = { nullptr, nullptr };  // only used by separate-context fallback
    size_t    host_bytes     = 0;
    int       host_slot      = 0;
    sycl::event prev_h2d[2][2];
    bool        prev_h2d_valid[2] = { false, false };

    // Direct GPU-to-GPU P2P support (same SYCL context + bidirectional peer access).
    bool    p2p_enabled   = false;
    int64_t p2p_max_nelem = 65536;
    int     p2p_mode      = 2; // 0=legacy float4, 1=ESIMD 512B unidir, 2=hybrid (unidir<=8192, dual-push>8192)
    float * p2p_scratch[2][2] = { { nullptr, nullptr }, { nullptr, nullptr } }; // [slot][dev] ping-pong scratch
    size_t  p2p_scratch_nelem = 0;
    int     p2p_slot      = 0;
    bool    async_host    = true;
    int     last_path     = 0; // 0=none, 1=p2p, 2=host

    void free_p2p() {
        for (int i = 0; i < 2; ++i) {
            const sycl::context sctx = ((ggml_backend_sycl_context *) backends[i]->context)->stream()->get_context();
            for (int s = 0; s < 2; ++s) {
                if (p2p_scratch[s][i]) { sycl::free(p2p_scratch[s][i], sctx); p2p_scratch[s][i] = nullptr; }
            }
        }
        p2p_scratch_nelem = 0;
        p2p_slot = 0;
    }

    // SYCL_ENABLE_DEFAULT_CONTEXTS=1 (or default on Linux oneAPI) sets comm_exchange_fast
    using exchange_fn_t = void (*)(ggml_backend_sycl_comm_context * comm, queue_ptr q0, queue_ptr q1,
                                   void * dst0, const void * src1, void * dst1, const void * src0,
                                   size_t nbytes);
    exchange_fn_t comm_exchange = nullptr;

    void free_host() {
        for (int i = 0; i < 2; ++i) {
            const sycl::context sctx = ((ggml_backend_sycl_context *) backends[i]->context)->stream()->get_context();
            for (int s = 0; s < 2; ++s) {
                if (host_out[s][i]) { sycl::free(host_out[s][i], sctx); host_out[s][i] = nullptr; }
            }
            if (host_in[i]) { sycl::free(host_in[i], sctx); host_in[i] = nullptr; }
        }
        host_bytes = 0;
        host_slot = 0;
        prev_h2d_valid[0] = false;
        prev_h2d_valid[1] = false;
    }
};

// dst0 <- src1 and dst1 <- src0 through double-buffered pinned host memory.
static void ggml_sycl_comm_exchange_fast(ggml_backend_sycl_comm_context * comm, queue_ptr q0, queue_ptr q1,
                                         void * dst0, const void * src1, void * dst1, const void * src0,
                                         size_t nbytes) {
    if (comm->host_bytes < nbytes) {
        q0->wait();
        q1->wait();
        comm->free_host();
        const int n_slots = comm->async_host ? 2 : 1;
        for (int s = 0; s < n_slots; ++s) {
            comm->host_out[s][0] = sycl::malloc_host<uint8_t>(nbytes, q0->get_context());
            comm->host_out[s][1] = sycl::malloc_host<uint8_t>(nbytes, q1->get_context());
            GGML_ASSERT(comm->host_out[s][0] && comm->host_out[s][1]);
        }
        comm->host_bytes = nbytes;
    }

    const int slot = comm->async_host ? comm->host_slot : 0;
    if (comm->async_host && comm->prev_h2d_valid[slot]) {
        // Ensure prior H2D reads from this slot completed before reusing it.
        // Because slot alternates every call, this wait is already satisfied
        // in the common case (a full transformer layer elapsed).
        comm->prev_h2d[slot][0].wait();
        comm->prev_h2d[slot][1].wait();
        comm->prev_h2d_valid[slot] = false;
    }

    uint8_t * h0 = comm->host_out[slot][0];
    uint8_t * h1 = comm->host_out[slot][1];

    // Step 1: Concurrently copy from GPUs into host buffers (Asynchronous)
    sycl::event e_d2h_0 = q0->memcpy(h0, src0, nbytes);
    sycl::event e_d2h_1 = q1->memcpy(h1, src1, nbytes);

    // Step 2: Asynchronous Barrier Interlocking
    q0->ext_oneapi_submit_barrier({e_d2h_1});
    q1->ext_oneapi_submit_barrier({e_d2h_0});

    // Step 3: Cross-upload directly from the opposing host buffer.
    sycl::event e_h2d_0 = q0->memcpy(dst0, h1, nbytes);
    sycl::event e_h2d_1 = q1->memcpy(dst1, h0, nbytes);

    if (comm->async_host) {
        comm->prev_h2d[slot][0]    = e_h2d_0;
        comm->prev_h2d[slot][1]    = e_h2d_1;
        comm->prev_h2d_valid[slot] = true;
        comm->host_slot            = slot ^ 1;
    } else {
        e_h2d_0.wait();
        e_h2d_1.wait();
    }
}

// dst0 <- src1 and dst1 <- src0 through pinned host memory, with a single host wait (separate contexts)
static void ggml_sycl_comm_exchange(ggml_backend_sycl_comm_context * comm, queue_ptr q0, queue_ptr q1,
                                    void * dst0, const void * src1, void * dst1, const void * src0,
                                    size_t nbytes) {
    if (comm->host_bytes < nbytes) {
        q0->wait();
        q1->wait();
        comm->free_host();
        comm->host_out[0][0] = sycl::malloc_host<uint8_t>(nbytes, q0->get_context());
        comm->host_in[0]     = sycl::malloc_host<uint8_t>(nbytes, q0->get_context());
        comm->host_out[0][1] = sycl::malloc_host<uint8_t>(nbytes, q1->get_context());
        comm->host_in[1]     = sycl::malloc_host<uint8_t>(nbytes, q1->get_context());
        GGML_ASSERT(comm->host_out[0][0] && comm->host_in[0] && comm->host_out[0][1] && comm->host_in[1]);
        comm->host_bytes = nbytes;
    }

    sycl::event e0 = q0->memcpy(comm->host_out[0][0], src0, nbytes);
    sycl::event e1 = q1->memcpy(comm->host_out[0][1], src1, nbytes);
    e0.wait();
    e1.wait();
    std::memcpy(comm->host_in[0], comm->host_out[0][1], nbytes);
    std::memcpy(comm->host_in[1], comm->host_out[0][0], nbytes);
    q0->memcpy(dst0, comm->host_in[0], nbytes);
    q1->memcpy(dst1, comm->host_in[1], nbytes);
}

void * ggml_backend_sycl_comm_init(ggml_backend_t * backends, size_t n_backends) try {
    for (size_t i = 0; i < n_backends; ++i) {
        if (!ggml_backend_is_sycl(backends[i])) {
            return nullptr;
        }
    }

    // Initial version: N=2 only. For N!=2, returning null makes the
    // meta-backend skip this backend-specific allreduce entirely.
    if (n_backends != 2) {
        return nullptr;
    }

    auto * ctx = new ggml_backend_sycl_comm_context;
    g_ggml_sycl_active_comm_count.fetch_add(1, std::memory_order_relaxed);
    ctx->backends.assign(backends, backends + n_backends);
    auto * sctx0 = (ggml_backend_sycl_context *) backends[0]->context;
    auto * sctx1 = (ggml_backend_sycl_context *) backends[1]->context;
    sctx0->in_comm_group = true;
    sctx1->in_comm_group = true;
    ctx->buf0 = std::make_unique<ggml_sycl_pool_alloc<uint8_t>>(sctx0->pool());
    ctx->buf1 = std::make_unique<ggml_sycl_pool_alloc<uint8_t>>(sctx1->pool());

    ctx->async_host    = ggml_sycl_get_env("GGML_SYCL_COMM_ASYNC_HOST", 1) != 0;
    ctx->p2p_max_nelem = std::max(0, ggml_sycl_get_env("GGML_SYCL_COMM_P2P_MAX_NELEM", 65536));
    ctx->p2p_mode      = ggml_sycl_get_env("GGML_SYCL_COMM_P2P_MODE", 2);
    const bool want_p2p = ggml_sycl_get_env("GGML_SYCL_COMM_P2P", 1) != 0;

#if defined(_WIN32) || defined(_WIN64) // Not supported on Windows
    ctx->comm_exchange = ggml_sycl_comm_exchange;
#else
    queue_ptr q0 = sctx0->stream();
    queue_ptr q1 = sctx1->stream();
    const bool same_ctx = (q0->get_context() == q1->get_context());
    ctx->comm_exchange = same_ctx ? ggml_sycl_comm_exchange_fast : ggml_sycl_comm_exchange;

    if (want_p2p && same_ctx && ctx->p2p_max_nelem > 0) {
        try {
            sycl::device d0 = q0->get_device();
            sycl::device d1 = q1->get_device();
            if (d0.get_backend() == sycl::backend::ext_oneapi_level_zero &&
                d1.get_backend() == sycl::backend::ext_oneapi_level_zero &&
                d0.ext_oneapi_can_access_peer(d1, sycl::ext::oneapi::peer_access::access_supported) &&
                d1.ext_oneapi_can_access_peer(d0, sycl::ext::oneapi::peer_access::access_supported)) {
                d0.ext_oneapi_enable_peer_access(d1);
                d1.ext_oneapi_enable_peer_access(d0);
                ctx->p2p_enabled = true;
                GGML_LOG_INFO("%s: enabled direct SYCL P2P allreduce (max_nelem=%lld, async_host=%d)\n",
                              __func__, (long long) ctx->p2p_max_nelem, (int) ctx->async_host);
            }
        } catch (const sycl::exception & e) {
            GGML_LOG_WARN("%s: P2P peer access probe failed (%s), using host-staged exchange\n",
                          __func__, e.what());
            ctx->p2p_enabled = false;
        }
    }
#endif
    return ctx;
}
catch (const sycl::exception &) { return nullptr; }
catch (...)                     { return nullptr; }

void ggml_backend_sycl_comm_free(void * comm_ctx_v) {
    auto * comm_ctx = static_cast<ggml_backend_sycl_comm_context *>(comm_ctx_v);
    if (comm_ctx == nullptr) {
        return;
    }

    // Sync both per-device queues so the pool_alloc destructors don't
    // return memory still in use by the last kernel.
    if (comm_ctx->backends.size() == 2) {
        auto * sctx0 = (ggml_backend_sycl_context *) comm_ctx->backends[0]->context;
        auto * sctx1 = (ggml_backend_sycl_context *) comm_ctx->backends[1]->context;
        try {
            sctx0->stream()->wait();
            sctx1->stream()->wait();
            comm_ctx->free_p2p();
            comm_ctx->free_host();
        } catch (...) { /* best effort during shutdown */ }
    }

    g_ggml_sycl_active_comm_count.fetch_sub(1, std::memory_order_relaxed);
    delete comm_ctx;
}

bool ggml_backend_sycl_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) try {
    if (comm_ctx_v == nullptr) {
        return false;
    }

    auto * comm_ctx = static_cast<ggml_backend_sycl_comm_context *>(comm_ctx_v);
    const size_t n_backends = comm_ctx->backends.size();

    // Fast path: N=2, F32/F16, contiguous, matching shapes.
    if (n_backends != 2) {
        return false;
    }
    if (tensors[0]->type != tensors[1]->type) {
        return false;
    }
    if (tensors[0]->type != GGML_TYPE_F32 && tensors[0]->type != GGML_TYPE_F16) {
        return false;
    }
    if (!ggml_is_contiguous(tensors[0]) || !ggml_is_contiguous(tensors[1])) {
        return false;
    }
    if (ggml_nelements(tensors[0]) != ggml_nelements(tensors[1])) {
        return false;
    }

    const int64_t nelem  = ggml_nelements(tensors[0]);
    const size_t  nbytes = ggml_nbytes(tensors[0]);
    if (nelem == 0) {
        return true;
    }

    auto * ctx0 = (ggml_backend_sycl_context *) comm_ctx->backends[0]->context;
    auto * ctx1 = (ggml_backend_sycl_context *) comm_ctx->backends[1]->context;
    queue_ptr q0 = ctx0->stream();
    queue_ptr q1 = ctx1->stream();

    // Zero tensors skipped due to a zero-sized slice before reducing (matches CUDA/fallback behavior, #35716).
    const bool compute0 = (tensors[0]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    const bool compute1 = (tensors[1]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    if (!compute0 && !compute1) {
        q0->memset(tensors[0]->data, 0, nbytes);
        q1->memset(tensors[1]->data, 0, nbytes);
        return true;
    }
    if (!compute0) {
        q0->memset(tensors[0]->data, 0, nbytes);
    }
    if (!compute1) {
        q1->memset(tensors[1]->data, 0, nbytes);
    }

    // Respect GGML_TENSOR_FLAG_COMPUTE: an inactive rank contributes 0 and its buffer must not be read.
    const bool active0 = (tensors[0]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    const bool active1 = (tensors[1]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    if (!active0 || !active1) {
        if (!active0 && !active1) {
            q0->memset(tensors[0]->data, 0, nbytes);
            q1->memset(tensors[1]->data, 0, nbytes);
            return true;
        }
        queue_ptr q_src = active0 ? q0 : q1;
        queue_ptr q_dst = active0 ? q1 : q0;
        const void * src_data = active0 ? tensors[0]->data : tensors[1]->data;
        void *       dst_data = active0 ? tensors[1]->data : tensors[0]->data;
        q_src->wait();
        q_dst->wait();
        comm_ctx->prev_h2d_valid[0] = false;
        comm_ctx->prev_h2d_valid[1] = false;
        comm_ctx->last_path = 0;
        if (comm_ctx->p2p_enabled && nelem <= comm_ctx->p2p_max_nelem) {
            q_src->memcpy(dst_data, src_data, nbytes).wait();
        } else {
            if (comm_ctx->host_bytes < nbytes) {
                comm_ctx->free_host();
                const int n_slots = comm_ctx->async_host ? 2 : 1;
                for (int sl = 0; sl < n_slots; ++sl) {
                    comm_ctx->host_out[sl][0] = sycl::malloc_host<uint8_t>(nbytes, q0->get_context());
                    comm_ctx->host_out[sl][1] = sycl::malloc_host<uint8_t>(nbytes, q1->get_context());
                }
                comm_ctx->host_bytes = nbytes;
            }
            uint8_t * hbuf = comm_ctx->host_out[0][active0 ? 0 : 1];
            q_src->memcpy(hbuf, src_data, nbytes).wait();
            q_dst->memcpy(dst_data, hbuf, nbytes).wait();
        }
        return true;
    }

    // Direct P2P unidirectional fused kernel path for latency-bound decode/verify tensors.
    // q1 signals ready -> q0 reads both tensors, adds, writes both -> q1 waits on q0 kernel.
    if (comm_ctx->p2p_enabled && nelem <= comm_ctx->p2p_max_nelem) {
        // Drain both queues on host -> P2P transitions to avoid Level Zero v2 cross-engine
        // (BCS memcpy barrier vs CCS kernel barrier) deadlocks on mixed prefill graphs.
        const bool from_host = (comm_ctx->last_path == 2);
        const bool want_dp   = !from_host && comm_ctx->p2p_mode >= 2 && g_ggml_sycl_enable_esimd &&
                               tensors[0]->type == GGML_TYPE_F32 && nelem > 8192 && (nelem % 128 == 0);
        const int  next_path = want_dp ? 3 : 1;
        const bool drained   = (comm_ctx->last_path != 0 && comm_ctx->last_path != next_path);
        if (drained) {
            q0->wait();
            q1->wait();
            comm_ctx->prev_h2d_valid[0] = false;
            comm_ctx->prev_h2d_valid[1] = false;
            comm_ctx->p2p_slot = 0;
        }

        // Hybrid ESIMD 512B dual-push ping-pong for larger F32 tensors (> 8192 elems = > 32 KiB):
        // full-duplex posted PCIe writes eliminate non-posted PCIe read RTT stalls.
        if (want_dp) {
            float * out0 = (float *) tensors[0]->data;
            float * out1 = (float *) tensors[1]->data;
            if (((uintptr_t) out0 & 63) == 0 && ((uintptr_t) out1 & 63) == 0) {
                if (comm_ctx->p2p_scratch_nelem < (size_t) nelem) {
                    q0->wait();
                    q1->wait();
                    comm_ctx->free_p2p();
                    const size_t alloc_n = std::max<size_t>((size_t) nelem, (size_t) comm_ctx->p2p_max_nelem);
                    for (int s = 0; s < 2; ++s) {
                        comm_ctx->p2p_scratch[s][0] = sycl::malloc_device<float>(alloc_n, q0->get_device(), q0->get_context());
                        comm_ctx->p2p_scratch[s][1] = sycl::malloc_device<float>(alloc_n, q1->get_device(), q1->get_context());
                    }
                    comm_ctx->p2p_scratch_nelem = alloc_n;
                }
                const int sl = comm_ctx->p2p_slot;
                if (ggml_sycl_p2p_allreduce_f32_dualpush_esimd(
                        out0, out1, comm_ctx->p2p_scratch[sl][0], comm_ctx->p2p_scratch[sl][1],
                        (size_t) nelem, q0, q1)) {
                    comm_ctx->p2p_slot = sl ^ 1;
                    comm_ctx->last_path = 3;
                    return true;
                }
            }
        }

        if (!drained) {
            sycl::event e1_ready = q1->ext_oneapi_submit_barrier();
            q0->ext_oneapi_submit_barrier({e1_ready});
        }

        sycl::event e_done;
        if (tensors[0]->type == GGML_TYPE_F32) {
            float * out0 = (float *) tensors[0]->data;
            float * out1 = (float *) tensors[1]->data;
            const bool aligned4 = (nelem % 4 == 0) &&
                                  (((uintptr_t) out0 & 15) == 0) &&
                                  (((uintptr_t) out1 & 15) == 0);
            if (comm_ctx->p2p_mode >= 1 && g_ggml_sycl_enable_esimd &&
                ggml_sycl_p2p_allreduce_f32_unidir_esimd(out0, out1, (size_t) nelem, q0, e_done)) {
                // handled by 512-byte ESIMD burst kernel
            } else if (aligned4) {
                const size_t nvec = (size_t) (nelem / 4);
                constexpr size_t WG = 256;
                const size_t nwg = std::min<size_t>((nvec + WG - 1) / WG, 32);
                e_done = q0->parallel_for(sycl::nd_range<1>(nwg * WG, WG), [=](sycl::nd_item<1> item) {
                    const size_t gid    = item.get_global_id(0);
                    const size_t stride = nwg * WG;
                    auto * v0 = reinterpret_cast<sycl::float4 *>(out0);
                    auto * v1 = reinterpret_cast<sycl::float4 *>(out1);
                    for (size_t i = gid; i < nvec; i += stride) {
                        const sycl::float4 s = v0[i] + v1[i];
                        v0[i] = s;
                        v1[i] = s;
                    }
                });
            } else {
                e_done = q0->parallel_for(sycl::range<1>((size_t) nelem), [=](sycl::id<1> idx) {
                    const size_t i = idx[0];
                    const float s = out0[i] + out1[i];
                    out0[i] = s;
                    out1[i] = s;
                });
            }
        } else {
            sycl::half * out0 = (sycl::half *) tensors[0]->data;
            sycl::half * out1 = (sycl::half *) tensors[1]->data;
            const bool aligned4 = (nelem % 4 == 0) &&
                                  (((uintptr_t) out0 & 7) == 0) &&
                                  (((uintptr_t) out1 & 7) == 0);
            if (aligned4) {
                const size_t nvec = (size_t) (nelem / 4);
                constexpr size_t WG = 256;
                const size_t nwg = std::min<size_t>((nvec + WG - 1) / WG, 32);
                e_done = q0->parallel_for(sycl::nd_range<1>(nwg * WG, WG), [=](sycl::nd_item<1> item) {
                    const size_t gid    = item.get_global_id(0);
                    const size_t stride = nwg * WG;
                    auto * v0 = reinterpret_cast<sycl::half4 *>(out0);
                    auto * v1 = reinterpret_cast<sycl::half4 *>(out1);
                    for (size_t i = gid; i < nvec; i += stride) {
                        const sycl::float4 a = v0[i].convert<float>();
                        const sycl::float4 b = v1[i].convert<float>();
                        const sycl::half4 s = (a + b).convert<sycl::half>();
                        v0[i] = s;
                        v1[i] = s;
                    }
                });
            } else {
                e_done = q0->parallel_for(sycl::range<1>((size_t) nelem), [=](sycl::id<1> idx) {
                    const size_t i = idx[0];
                    const sycl::half s = (sycl::half) ((float) out0[i] + (float) out1[i]);
                    out0[i] = s;
                    out1[i] = s;
                });
            }
        }

        if (drained) {
            e_done.wait();
        } else {
            q1->ext_oneapi_submit_barrier({e_done});
        }
        comm_ctx->last_path = 1;
        return true;
    }

    if (comm_ctx->last_path == 1 || comm_ctx->last_path == 3) {
        q0->wait();
        q1->wait();
    }
    comm_ctx->last_path = 2;

    // Grow per-device byte buffers if needed (4 * nelem bytes each).
    if (comm_ctx->buf_nelem < nelem) {
        q0->wait();
        q1->wait();
        comm_ctx->prev_h2d_valid[0] = false;
        comm_ctx->prev_h2d_valid[1] = false;
        comm_ctx->buf0->realloc(nelem * 4);
        comm_ctx->buf1->realloc(nelem * 4);
        comm_ctx->buf_nelem = nelem;
    }
    uint8_t * buf0 = comm_ctx->buf0->get();
    uint8_t * buf1 = comm_ctx->buf1->get();

    // F16 native path: direct 2-byte cross-device copy + add.
    if (tensors[0]->type == GGML_TYPE_F16) {
        sycl::half * f16_out0 = (sycl::half *) tensors[0]->data;
        sycl::half * f16_out1 = (sycl::half *) tensors[1]->data;
        sycl::half * f16_tmp0 = (sycl::half *) buf0;
        sycl::half * f16_tmp1 = (sycl::half *) buf1;

        comm_ctx->comm_exchange(comm_ctx, q0, q1, f16_tmp0, tensors[1]->data, f16_tmp1, tensors[0]->data, nbytes);

        q0->submit([&](sycl::handler & h) {
            h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
                f16_out0[i] = (sycl::half) ((float) f16_out0[i] + (float) f16_tmp0[i]);
            });
        });
        q1->submit([&](sycl::handler & h) {
            h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
                f16_out1[i] = (sycl::half) ((float) f16_out1[i] + (float) f16_tmp1[i]);
            });
        });
        return true;
    }

    float * out0 = (float *) tensors[0]->data;
    float * out1 = (float *) tensors[1]->data;

    // BF16 threshold: above this, the PCIe savings from halving the
    // cross-device bytes outweigh the 2 extra compress kernels.
    static constexpr int64_t BF16_THRESHOLD = 32768;

    if (nelem < BF16_THRESHOLD) {
        float * tmp0 = (float *) buf0;
        float * tmp1 = (float *) buf1;

        comm_ctx->comm_exchange(comm_ctx, q0, q1, tmp0, tensors[1]->data, tmp1, tensors[0]->data, nbytes);

        q0->submit([&](sycl::handler & h) {
            h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
                out0[i] += tmp0[i];
            });
        });
        q1->submit([&](sycl::handler & h) {
            h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
                out1[i] += tmp1[i];
            });
        });
        return true;
    }

    // BF16 large path: vectorized 4-wide pack/unpack + double-buffered host exchange.
    uint16_t * outbox0 = (uint16_t *) buf0;
    uint16_t * inbox0  = outbox0 + nelem;
    uint16_t * outbox1 = (uint16_t *) buf1;
    uint16_t * inbox1  = outbox1 + nelem;

    const bool aligned4 = (nelem % 4 == 0) &&
                          (((uintptr_t) out0 & 15) == 0) &&
                          (((uintptr_t) out1 & 15) == 0) &&
                          (((uintptr_t) outbox0 & 7) == 0) &&
                          (((uintptr_t) outbox1 & 7) == 0) &&
                          (((uintptr_t) inbox0 & 7) == 0) &&
                          (((uintptr_t) inbox1 & 7) == 0);

    // Phase A: compress each device's local partial in parallel.
    if (aligned4) {
        const size_t nvec = (size_t) (nelem / 4);
        q0->parallel_for(sycl::range<1>(nvec), [=](sycl::id<1> idx) {
            const size_t i = idx[0];
            const sycl::uint4 u = sycl::bit_cast<sycl::uint4>(reinterpret_cast<const sycl::float4 *>(out0)[i]);
            reinterpret_cast<sycl::ushort4 *>(outbox0)[i] = sycl::ushort4(
                (uint16_t) (u.x() >> 16), (uint16_t) (u.y() >> 16),
                (uint16_t) (u.z() >> 16), (uint16_t) (u.w() >> 16));
        });
        q1->parallel_for(sycl::range<1>(nvec), [=](sycl::id<1> idx) {
            const size_t i = idx[0];
            const sycl::uint4 u = sycl::bit_cast<sycl::uint4>(reinterpret_cast<const sycl::float4 *>(out1)[i]);
            reinterpret_cast<sycl::ushort4 *>(outbox1)[i] = sycl::ushort4(
                (uint16_t) (u.x() >> 16), (uint16_t) (u.y() >> 16),
                (uint16_t) (u.z() >> 16), (uint16_t) (u.w() >> 16));
        });
    } else {
        q0->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
            outbox0[i] = (uint16_t) (sycl::bit_cast<uint32_t>(out0[i]) >> 16);
        });
        q1->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
            outbox1[i] = (uint16_t) (sycl::bit_cast<uint32_t>(out1[i]) >> 16);
        });
    }

    // Phase B: exchange the compressed bytes.
    const size_t bf16_bytes = nelem * sizeof(uint16_t);
    comm_ctx->comm_exchange(comm_ctx, q0, q1, inbox0, outbox1, inbox1, outbox0, bf16_bytes);

    // Phase C: decompress + add into local FP32 partial.
    if (aligned4) {
        const size_t nvec = (size_t) (nelem / 4);
        q0->parallel_for(sycl::range<1>(nvec), [=](sycl::id<1> idx) {
            const size_t i = idx[0];
            const sycl::ushort4 b = reinterpret_cast<const sycl::ushort4 *>(inbox0)[i];
            const sycl::uint4 u(((uint32_t) b.x()) << 16, ((uint32_t) b.y()) << 16,
                                ((uint32_t) b.z()) << 16, ((uint32_t) b.w()) << 16);
            reinterpret_cast<sycl::float4 *>(out0)[i] += sycl::bit_cast<sycl::float4>(u);
        });
        q1->parallel_for(sycl::range<1>(nvec), [=](sycl::id<1> idx) {
            const size_t i = idx[0];
            const sycl::ushort4 b = reinterpret_cast<const sycl::ushort4 *>(inbox1)[i];
            const sycl::uint4 u(((uint32_t) b.x()) << 16, ((uint32_t) b.y()) << 16,
                                ((uint32_t) b.z()) << 16, ((uint32_t) b.w()) << 16);
            reinterpret_cast<sycl::float4 *>(out1)[i] += sycl::bit_cast<sycl::float4>(u);
        });
    } else {
        q0->submit([&](sycl::handler & h) {
            h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
                out0[i] += sycl::bit_cast<float>(((uint32_t) inbox0[i]) << 16);
            });
        });
        q1->submit([&](sycl::handler & h) {
            h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
                out1[i] += sycl::bit_cast<float>(((uint32_t) inbox1[i]) << 16);
            });
        });
    }

    return true;
}
catch (const sycl::exception &) { return false; }
catch (...)                     { return false; }


struct ggml_backend_sycl_comm_fused_ar_desc {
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

static bool ggml_backend_sycl_comm_allreduce_fused(void * comm_ctx_v, const void * desc_v) try {
    static const int fused_ar_en = ggml_sycl_get_env("GGML_SYCL_FUSED_AR", 1);
    if (!fused_ar_en || comm_ctx_v == nullptr || desc_v == nullptr || !g_ggml_sycl_enable_esimd) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_sycl_comm_context *>(comm_ctx_v);
    const auto * d  = static_cast<const ggml_backend_sycl_comm_fused_ar_desc *>(desc_v);
    if (comm_ctx->backends.size() != 2 || !comm_ctx->p2p_enabled || comm_ctx->p2p_mode < 1) {
        return false;
    }
    if (d->mode != 1 && d->mode != 2) {
        return false;
    }
    ggml_tensor * a0 = d->ar_in[0];
    ggml_tensor * a1 = d->ar_in[1];
    if (!a0 || !a1 || a0->type != GGML_TYPE_F32 || a1->type != GGML_TYPE_F32) {
        return false;
    }
    if ((a0->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (a1->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }
    const int64_t ncols = a0->ne[0];
    const int64_t nelem = ggml_nelements(a0);
    const int64_t fused_max_nelem = std::max<int64_t>(comm_ctx->p2p_max_nelem, 131072);
    if (ncols <= 0 || (ncols % 128) != 0 || ncols > 8192 || nelem <= 0 ||
        nelem > fused_max_nelem || nelem != ggml_nelements(a1) || a1->ne[0] != ncols) {
        return false;
    }
    const size_t nrows = (size_t) (nelem / ncols);
    if (!d->post_w[0] || !d->post_w[1] || !d->norm_out[0] || !d->norm_out[1]) {
        return false;
    }
    if (d->mode == 1 && (!d->residual[0] || !d->residual[1] || !d->res_out[0] || !d->res_out[1] || !d->pre_w[0] || !d->pre_w[1])) {
        return false;
    }

    auto * ctx0 = (ggml_backend_sycl_context *) comm_ctx->backends[0]->context;
    auto * ctx1 = (ggml_backend_sycl_context *) comm_ctx->backends[1]->context;
    queue_ptr q0 = ctx0->stream();
    queue_ptr q1 = ctx1->stream();

    const bool use_dualpush = (comm_ctx->p2p_mode >= 2 && nelem > 8192);
    const int  next_path    = use_dualpush ? 3 : 1;
    bool drained            = (comm_ctx->last_path != 0 && comm_ctx->last_path != next_path);
    if (drained) {
        q0->wait();
        q1->wait();
        comm_ctx->prev_h2d_valid[0] = false;
        comm_ctx->prev_h2d_valid[1] = false;
        comm_ctx->p2p_slot = 0;
    }

    if (use_dualpush && comm_ctx->p2p_scratch_nelem < (size_t) nelem) {
        if (!drained) {
            q0->wait();
            q1->wait();
            drained = true;
        }
        comm_ctx->free_p2p();
        const size_t alloc_n = std::max<size_t>((size_t) nelem, (size_t) comm_ctx->p2p_max_nelem);
        for (int s = 0; s < 2; ++s) {
            comm_ctx->p2p_scratch[s][0] = sycl::malloc_device<float>(alloc_n, q0->get_device(), q0->get_context());
            comm_ctx->p2p_scratch[s][1] = sycl::malloc_device<float>(alloc_n, q1->get_device(), q1->get_context());
        }
        comm_ctx->p2p_scratch_nelem = alloc_n;
    }

    const int sl = comm_ctx->p2p_slot;
    float * sc0 = use_dualpush ? comm_ctx->p2p_scratch[sl][0] : nullptr;
    float * sc1 = use_dualpush ? comm_ctx->p2p_scratch[sl][1] : nullptr;

    bool ok = false;
    if (d->mode == 1) {
        ok = ggml_sycl_p2p_allreduce_f32_fused_5op_dualpush_esimd(
            (float *) a0->data, (float *) a1->data, sc0, sc1,
            (const float *) d->post_w[0]->data, (const float *) d->post_w[1]->data,
            (const float *) d->residual[0]->data, (const float *) d->residual[1]->data,
            (float *) d->res_out[0]->data, (float *) d->res_out[1]->data,
            (const float *) d->pre_w[0]->data, (const float *) d->pre_w[1]->data,
            (float *) d->norm_out[0]->data, (float *) d->norm_out[1]->data,
            (size_t) ncols, nrows, d->post_eps, d->pre_eps, use_dualpush, !drained, q0, q1);
    } else {
        ok = ggml_sycl_p2p_allreduce_f32_fused_2op_esimd(
            (float *) a0->data, (float *) a1->data, sc0, sc1,
            (const float *) d->post_w[0]->data, (const float *) d->post_w[1]->data,
            (float *) d->norm_out[0]->data, (float *) d->norm_out[1]->data,
            (size_t) ncols, nrows, d->post_eps, use_dualpush, !drained, q0, q1);
    }
    if (ok) {
        if (use_dualpush) {
            comm_ctx->p2p_slot = sl ^ 1;
        }
        comm_ctx->last_path = next_path;
        ctx0->q8_1_cache.invalidate();
        ctx1->q8_1_cache.invalidate();
    }
    return ok;
}
catch (const sycl::exception &) { return false; }
catch (...)                     { return false; }

static void *ggml_backend_sycl_reg_get_proc_address(ggml_backend_reg_t reg, const char *name) {
    GGML_UNUSED(reg);

    if (strcmp(name, "ggml_backend_split_buffer_type") == 0) {
        return (void *)ggml_backend_sycl_split_buffer_type;
    }

    // Tensor parallelism (--split-mode tensor) entry points.
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_sycl_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_sycl_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_sycl_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_fused") == 0) {
        return (void *)ggml_backend_sycl_comm_allreduce_fused;
    }

    // SYCL doesn't support registering host memory, left here for reference
    // "ggml_backend_register_host_buffer"
    // "ggml_backend_unregister_host_buffer"
    GGML_UNUSED(name);
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_sycl_reg_interface = {
    /* .get_name          = */ ggml_backend_sycl_reg_get_name,
    /* .get_device_count  = */ ggml_backend_sycl_reg_get_device_count,
    /* .get_device        = */ ggml_backend_sycl_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_sycl_reg_get_proc_address,
};


// backend registry

ggml_backend_reg_t ggml_backend_sycl_reg() {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_reg\n");
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_check_sycl();
            ggml_backend_sycl_reg_context * ctx = new ggml_backend_sycl_reg_context;
            const int min_batch_size = getenv("GGML_OP_OFFLOAD_MIN_BATCH") ? atoi(getenv("GGML_OP_OFFLOAD_MIN_BATCH")) : 32;

            for (int i = 0; i < ggml_sycl_info().device_count; i++) {
                ggml_backend_sycl_device_context * dev_ctx = new ggml_backend_sycl_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_SYCL_NAME + std::to_string(i);

                ggml_sycl_set_device(i);

                dpct::device_info prop;
                SYCL_CHECK(CHECK_TRY_ERROR(dpct::get_device_info(
                    prop, dpct::dev_mgr::instance().get_device(i))));

                dev_ctx->description = prop.get_name();
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface       = */ ggml_backend_sycl_device_interface,
                    /* .reg         = */ &reg,
                    /* .context     = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_sycl_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

static void set_device_active(int device) {
    ggml_sycl_device_info & info = ggml_sycl_info();
    info.devices[device].active = true;
    int cnt = 0;
    for (int i = 0; i < info.device_count; i++) {
        if (info.devices[i].active)
            cnt++;
    }
    info.active_device_count = cnt;
}

ggml_backend_t ggml_backend_sycl_init(int device) {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_init. device=%d\n", device);
    ggml_check_sycl();

    check_allow_gpu_index(device);

    ggml_backend_sycl_context * ctx = new ggml_backend_sycl_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: error: failed to allocate context\n", __func__);
        return nullptr;
    };

    set_device_active(device);
    ggml_backend_t sycl_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_sycl_guid(),
        /* .iface   = */ ggml_backend_sycl_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_sycl_reg(), device),
        /* .context = */ ctx
    };

    return sycl_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_sycl_reg)
