/* Copyright 2022 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#include "xla/pjrt/c/pjrt_c_api_cpu.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <string>

#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_test.h"

namespace pjrt {
namespace {

const bool kUnused = (RegisterPjRtCApiTestFactory([]() { return GetPjrtApi(); },
                                                  /*platform_name=*/"cpu"),
                      true);

TEST(PjRtCApiCpuTest, CreateClientWithCreateOptions) {
  const PJRT_Api* api_ = GetPjrtApi();

  PJRT_Client_Create_Args args;
  args.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
  args.extension_start = nullptr;

  PJRT_NamedValue create_option;
  create_option.struct_size = PJRT_NamedValue_STRUCT_SIZE;
  create_option.extension_start = nullptr;
  create_option.name = "cpu_device_count";
  create_option.name_size = strlen("cpu_device_count");
  create_option.type = PJRT_NamedValue_Type::PJRT_NamedValue_kInt64;
  create_option.int64_value = 16;
  create_option.value_size = 1;

  args.create_options = &create_option;
  args.num_options = 1;
  args.client = nullptr;
  PJRT_Error* error = api_->PJRT_Client_Create(&args);
  ASSERT_EQ(error, nullptr);

  PJRT_Client_Devices_Args dev_args;
  dev_args.struct_size = PJRT_Client_Devices_Args_STRUCT_SIZE;
  dev_args.extension_start = nullptr;
  dev_args.client = args.client;
  error = api_->PJRT_Client_Devices(&dev_args);
  ASSERT_EQ(error, nullptr);
  ASSERT_EQ(dev_args.num_devices, 16);

  PJRT_Client_Destroy_Args destroy_args;
  destroy_args.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
  destroy_args.extension_start = nullptr;
  destroy_args.client = args.client;
  PJRT_Error* destroy_error = GetPjrtApi()->PJRT_Client_Destroy(&destroy_args);
  ASSERT_EQ(destroy_error, nullptr);
}

TEST(PjRtCApiCpuTest, CreateClientWithInvalidCreateOptions) {
  const PJRT_Api* api_ = GetPjrtApi();

  PJRT_Client_Create_Args args;
  args.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
  args.extension_start = nullptr;

  PJRT_NamedValue create_option;
  create_option.struct_size = PJRT_NamedValue_STRUCT_SIZE;
  create_option.extension_start = nullptr;
  create_option.name = "cpu_device_count";
  create_option.name_size = strlen("cpu_device_count");
  create_option.type = PJRT_NamedValue_Type::PJRT_NamedValue_kString;
  create_option.string_value = "invalid_int";
  create_option.value_size = strlen("invalid_int");

  args.create_options = &create_option;
  args.num_options = 1;
  args.client = nullptr;
  PJRT_Error* error = api_->PJRT_Client_Create(&args);
  ASSERT_NE(error, nullptr);

  PJRT_Error_GetCode_Args code_args;
  code_args.struct_size = PJRT_Error_GetCode_Args_STRUCT_SIZE;
  code_args.extension_start = nullptr;
  code_args.error = error;
  ASSERT_EQ(api_->PJRT_Error_GetCode(&code_args), nullptr);
  EXPECT_EQ(code_args.code, PJRT_Error_Code_INVALID_ARGUMENT);

  PJRT_Error_Message_Args message_args;
  message_args.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
  message_args.extension_start = nullptr;
  message_args.error = error;
  api_->PJRT_Error_Message(&message_args);
  EXPECT_NE(
      strstr(message_args.message,
             "Option passed to PJRT_Client_Create with name cpu_device_count "
             "has type index 0 but expected type index is 1"),
      nullptr);

  PJRT_Error_Destroy_Args destroy_args;
  destroy_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
  destroy_args.extension_start = nullptr;
  destroy_args.error = error;
  api_->PJRT_Error_Destroy(&destroy_args);
}

TEST(PjRtCApiCpuTest, CreateClientWithUnexpectedCreateOptions) {
  const PJRT_Api* api_ = GetPjrtApi();

  PJRT_Client_Create_Args args;
  args.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
  args.extension_start = nullptr;

  PJRT_NamedValue create_option;
  create_option.struct_size = PJRT_NamedValue_STRUCT_SIZE;
  create_option.extension_start = nullptr;
  create_option.name = "unexpected_option";
  create_option.name_size = strlen("unexpected_option");
  create_option.type = PJRT_NamedValue_Type::PJRT_NamedValue_kInt64;
  create_option.int64_value = 16;
  create_option.value_size = 1;

  args.create_options = &create_option;
  args.num_options = 1;
  args.client = nullptr;
  PJRT_Error* error = api_->PJRT_Client_Create(&args);
  ASSERT_NE(error, nullptr);

  PJRT_Error_GetCode_Args code_args;
  code_args.struct_size = PJRT_Error_GetCode_Args_STRUCT_SIZE;
  code_args.extension_start = nullptr;
  code_args.error = error;
  ASSERT_EQ(api_->PJRT_Error_GetCode(&code_args), nullptr);
  EXPECT_EQ(code_args.code, PJRT_Error_Code_INVALID_ARGUMENT);

  PJRT_Error_Message_Args message_args;
  message_args.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
  message_args.extension_start = nullptr;
  message_args.error = error;
  api_->PJRT_Error_Message(&message_args);
  EXPECT_NE(strstr(message_args.message,
                   "Unexpected option name passed to PJRT_Client_Create: "
                   "unexpected_option"),
            nullptr);

  PJRT_Error_Destroy_Args destroy_args;
  destroy_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
  destroy_args.extension_start = nullptr;
  destroy_args.error = error;
  api_->PJRT_Error_Destroy(&destroy_args);
}

TEST(PjRtCApiCpuTest, CreateClientWithAsynchronousOption) {
  const PJRT_Api* api_ = GetPjrtApi();

  PJRT_Client_Create_Args args;
  args.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
  args.extension_start = nullptr;

  PJRT_NamedValue create_option;
  create_option.struct_size = PJRT_NamedValue_STRUCT_SIZE;
  create_option.extension_start = nullptr;
  create_option.name = "asynchronous";
  create_option.name_size = strlen("asynchronous");
  create_option.type = PJRT_NamedValue_Type::PJRT_NamedValue_kBool;
  create_option.bool_value = true;
  create_option.value_size = 1;

  args.create_options = &create_option;
  args.num_options = 1;
  args.client = nullptr;
  PJRT_Error* error = api_->PJRT_Client_Create(&args);
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(args.client, nullptr);

  PJRT_Client_Destroy_Args destroy_args;
  destroy_args.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
  destroy_args.extension_start = nullptr;
  destroy_args.client = args.client;
  ASSERT_EQ(api_->PJRT_Client_Destroy(&destroy_args), nullptr);
}

TEST(PjRtCApiCpuTest, CreateClientWithProcessIdOption) {
  const PJRT_Api* api_ = GetPjrtApi();

  PJRT_Client_Create_Args args;
  args.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
  args.extension_start = nullptr;

  PJRT_NamedValue create_option;
  create_option.struct_size = PJRT_NamedValue_STRUCT_SIZE;
  create_option.extension_start = nullptr;
  create_option.name = "process_id";
  create_option.name_size = strlen("process_id");
  create_option.type = PJRT_NamedValue_Type::PJRT_NamedValue_kInt64;
  create_option.int64_value = 16;
  create_option.value_size = 1;

  args.create_options = &create_option;
  args.num_options = 1;
  args.client = nullptr;
  PJRT_Error* error = api_->PJRT_Client_Create(&args);
  ASSERT_EQ(error, nullptr);

  PJRT_Client_ProcessIndex_Args dev_args;
  dev_args.struct_size = PJRT_Client_ProcessIndex_Args_STRUCT_SIZE;
  dev_args.extension_start = nullptr;
  dev_args.client = args.client;
  error = api_->PJRT_Client_ProcessIndex(&dev_args);
  ASSERT_EQ(error, nullptr);
  ASSERT_EQ(dev_args.process_index, 16);

  PJRT_Client_Destroy_Args destroy_args;
  destroy_args.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
  destroy_args.extension_start = nullptr;
  destroy_args.client = args.client;
  PJRT_Error* destroy_error = GetPjrtApi()->PJRT_Client_Destroy(&destroy_args);
  ASSERT_EQ(destroy_error, nullptr);
}

void AwaitAndDestroyEvent(const PJRT_Api* api, PJRT_Event* event) {
  if (event == nullptr) {
    return;
  }
  PJRT_Event_Await_Args await_args{};
  await_args.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
  await_args.event = event;
  EXPECT_EQ(api->PJRT_Event_Await(&await_args), nullptr);

  PJRT_Event_Destroy_Args destroy_args{};
  destroy_args.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE;
  destroy_args.event = event;
  EXPECT_EQ(api->PJRT_Event_Destroy(&destroy_args), nullptr);
}

void DestroyBuffer(const PJRT_Api* api, PJRT_Buffer* buffer) {
  if (buffer == nullptr) {
    return;
  }
  PJRT_Buffer_Destroy_Args destroy_args{};
  destroy_args.struct_size = PJRT_Buffer_Destroy_Args_STRUCT_SIZE;
  destroy_args.buffer = buffer;
  EXPECT_EQ(api->PJRT_Buffer_Destroy(&destroy_args), nullptr);
}

struct CpuCApiTestContext {
  const PJRT_Api* api = GetPjrtApi();
  PJRT_Client* client = nullptr;
  PJRT_Device* device = nullptr;
  PJRT_Buffer* input_buffer = nullptr;
  PJRT_LoadedExecutable* executable = nullptr;
  std::array<float, 4> host_input = {10.0f, 20.0f, 30.0f, 40.0f};
  int64_t dim = 4;

  void SetUp() {
    PJRT_NamedValue create_option{};
    create_option.struct_size = PJRT_NamedValue_STRUCT_SIZE;
    create_option.name = "cpu_device_count";
    create_option.name_size = strlen("cpu_device_count");
    create_option.type = PJRT_NamedValue_Type::PJRT_NamedValue_kInt64;
    create_option.int64_value = 1;
    create_option.value_size = 1;

    PJRT_Client_Create_Args create_args{};
    create_args.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
    create_args.create_options = &create_option;
    create_args.num_options = 1;
    ASSERT_EQ(api->PJRT_Client_Create(&create_args), nullptr);
    client = create_args.client;

    PJRT_Client_AddressableDevices_Args dev_args{};
    dev_args.struct_size = PJRT_Client_AddressableDevices_Args_STRUCT_SIZE;
    dev_args.client = client;
    ASSERT_EQ(api->PJRT_Client_AddressableDevices(&dev_args), nullptr);
    ASSERT_GE(dev_args.num_addressable_devices, 1u);
    device = dev_args.addressable_devices[0];

    PJRT_Client_BufferFromHostBuffer_Args buf_args{};
    buf_args.struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE;
    buf_args.client = client;
    buf_args.data = host_input.data();
    buf_args.type = PJRT_Buffer_Type_F32;
    buf_args.dims = &dim;
    buf_args.num_dims = 1;
    buf_args.host_buffer_semantics =
        PJRT_HostBufferSemantics_kImmutableOnlyDuringCall;
    buf_args.device = device;
    ASSERT_EQ(api->PJRT_Client_BufferFromHostBuffer(&buf_args), nullptr);
    AwaitAndDestroyEvent(api, buf_args.done_with_host_buffer);
    input_buffer = buf_args.buffer;

    static constexpr char kMlirProgram[] =
        "module {\n"
        "  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {\n"
        "    %0 = mhlo.constant dense<1.000000e+00> : tensor<4xf32>\n"
        "    %1 = mhlo.add %arg0, %0 : tensor<4xf32>\n"
        "    return %1 : tensor<4xf32>\n"
        "  }\n"
        "}\n";
    PJRT_Program program{};
    program.struct_size = PJRT_Program_STRUCT_SIZE;
    program.code = const_cast<char*>(kMlirProgram);
    program.code_size = sizeof(kMlirProgram) - 1;
    program.format = "mlir";
    program.format_size = 4;

    static constexpr char kCompileOptions[] = "\x1a\x04\x20\x01\x28\x01";
    PJRT_Client_Compile_Args compile_args{};
    compile_args.struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE;
    compile_args.client = client;
    compile_args.program = &program;
    compile_args.compile_options = kCompileOptions;
    compile_args.compile_options_size = sizeof(kCompileOptions) - 1;
    ASSERT_EQ(api->PJRT_Client_Compile(&compile_args), nullptr);
    executable = compile_args.executable;
  }

  ~CpuCApiTestContext() {
    if (executable != nullptr) {
      PJRT_LoadedExecutable_Destroy_Args exec_destroy{};
      exec_destroy.struct_size = PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE;
      exec_destroy.executable = executable;
      EXPECT_EQ(api->PJRT_LoadedExecutable_Destroy(&exec_destroy), nullptr);
    }
    DestroyBuffer(api, input_buffer);
    if (client != nullptr) {
      PJRT_Client_Destroy_Args client_destroy{};
      client_destroy.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
      client_destroy.client = client;
      EXPECT_EQ(api->PJRT_Client_Destroy(&client_destroy), nullptr);
    }
  }

  // Constructs a valid baseline PJRT_Buffer_ToHostBuffer_Args configured to
  // copy all 4 floats (16 bytes) from src into dst using the default
  // (nullptr) host layout.
  PJRT_Buffer_ToHostBuffer_Args MakeValidToHostBufferArgs(
      PJRT_Buffer* src, std::array<float, 4>* dst) const {
    PJRT_Buffer_ToHostBuffer_Args args{};
    args.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE;
    args.src = src;
    args.host_layout = nullptr;
    args.dst = dst != nullptr ? dst->data() : nullptr;
    args.dst_size = dst != nullptr ? sizeof(*dst) : 0;
    args.event = nullptr;
    return args;
  }

  // Constructs a valid baseline PJRT_ExecuteOptions with no callbacks or
  // non-donatable input overrides.
  PJRT_ExecuteOptions MakeValidExecuteOptions() const {
    PJRT_ExecuteOptions options{};
    options.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;
    options.use_major_to_minor_data_layout_for_callbacks = true;
    return options;
  }

  // Constructs a valid baseline PJRT_LoadedExecutable_Execute_Args for a
  // 1-device, 1-argument multi-device launch (execute_device = nullptr,
  // device_complete_events = nullptr).
  PJRT_LoadedExecutable_Execute_Args MakeValidExecuteArgs(
      PJRT_ExecuteOptions* options, PJRT_Buffer* const* const* argument_lists,
      PJRT_Buffer** const* output_lists) const {
    PJRT_LoadedExecutable_Execute_Args args{};
    args.struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
    args.executable = executable;
    args.options = options;
    args.argument_lists = argument_lists;
    args.num_devices = 1;
    args.num_args = 1;
    args.output_lists = output_lists;
    args.device_complete_events = nullptr;
    args.execute_device = nullptr;
    return args;
  }

  std::array<float, 4> ReadBuffer(PJRT_Buffer* buffer) const {
    std::array<float, 4> dst = {0.0f, 0.0f, 0.0f, 0.0f};
    PJRT_Buffer_ToHostBuffer_Args args =
        MakeValidToHostBufferArgs(buffer, &dst);
    EXPECT_EQ(api->PJRT_Buffer_ToHostBuffer(&args), nullptr);
    AwaitAndDestroyEvent(api, args.event);
    return dst;
  }
};

TEST(PjRtCApiCpuTest, ExecuteSingleAndMultiDevicePaths) {
  CpuCApiTestContext ctx;
  ASSERT_NO_FATAL_FAILURE(ctx.SetUp());

  PJRT_ExecuteOptions options = ctx.MakeValidExecuteOptions();
  PJRT_Buffer* arg_ptrs[1] = {ctx.input_buffer};
  PJRT_Buffer* const* arg_lists[1] = {arg_ptrs};

  // 1. Baseline multi-device path (execute_device = nullptr,
  // device_complete_events = nullptr): use the unmodified valid execute args
  // to run Populate2DCppBuffers without allocating completion event futures.
  PJRT_Buffer* multi_out_ptrs[1] = {nullptr};
  PJRT_Buffer** multi_out_lists[1] = {multi_out_ptrs};
  PJRT_LoadedExecutable_Execute_Args multi_args =
      ctx.MakeValidExecuteArgs(&options, arg_lists, multi_out_lists);
  ASSERT_EQ(ctx.api->PJRT_LoadedExecutable_Execute(&multi_args), nullptr);
  ASSERT_NE(multi_out_ptrs[0], nullptr);
  const std::array<float, 4> expected = {11.0f, 21.0f, 31.0f, 41.0f};
  EXPECT_EQ(ctx.ReadBuffer(multi_out_ptrs[0]), expected);
  DestroyBuffer(ctx.api, multi_out_ptrs[0]);

  // 2. Single-device portable path with completion event: start from the valid
  // execute args and set execute_device = ctx.device (switching from
  // Execute to ExecutePortable / Populate1DCppBuffers) and
  // device_complete_events = &complete_event (enabling returned_futures).
  PJRT_Buffer* single_out_ptrs[1] = {nullptr};
  PJRT_Buffer** single_out_lists[1] = {single_out_ptrs};
  PJRT_Event* complete_event = nullptr;
  PJRT_LoadedExecutable_Execute_Args single_args =
      ctx.MakeValidExecuteArgs(&options, arg_lists, single_out_lists);
  single_args.execute_device = ctx.device;
  single_args.device_complete_events = &complete_event;
  ASSERT_EQ(ctx.api->PJRT_LoadedExecutable_Execute(&single_args), nullptr);
  AwaitAndDestroyEvent(ctx.api, complete_event);
  ASSERT_NE(single_out_ptrs[0], nullptr);
  EXPECT_EQ(ctx.ReadBuffer(single_out_ptrs[0]), expected);
  DestroyBuffer(ctx.api, single_out_ptrs[0]);

  // 3. Single-device path with options.context and device_complete_events =
  // nullptr: start from the valid execute args, set execute_device =
  // ctx.device, attach a PJRT_ExecuteContext to options.context, and destroy
  // the C wrapper immediately after PJRT_LoadedExecutable_Execute returns so
  // the single-device OnReady callback must keep execute_context alive without
  // writing to a null device_complete_events pointer.
  PJRT_ExecuteContext_Create_Args ctx_create_args{};
  ctx_create_args.struct_size = PJRT_ExecuteContext_Create_Args_STRUCT_SIZE;
  ASSERT_EQ(ctx.api->PJRT_ExecuteContext_Create(&ctx_create_args), nullptr);
  PJRT_ExecuteOptions ctx_options = ctx.MakeValidExecuteOptions();
  ctx_options.context = ctx_create_args.context;

  PJRT_Buffer* single_ctx_out_ptrs[1] = {nullptr};
  PJRT_Buffer** single_ctx_out_lists[1] = {single_ctx_out_ptrs};
  PJRT_LoadedExecutable_Execute_Args single_ctx_args =
      ctx.MakeValidExecuteArgs(&ctx_options, arg_lists, single_ctx_out_lists);
  single_ctx_args.execute_device = ctx.device;
  ASSERT_EQ(ctx.api->PJRT_LoadedExecutable_Execute(&single_ctx_args), nullptr);

  PJRT_ExecuteContext_Destroy_Args ctx_destroy_args{};
  ctx_destroy_args.struct_size = PJRT_ExecuteContext_Destroy_Args_STRUCT_SIZE;
  ctx_destroy_args.context = ctx_create_args.context;
  ASSERT_EQ(ctx.api->PJRT_ExecuteContext_Destroy(&ctx_destroy_args), nullptr);

  ASSERT_NE(single_ctx_out_ptrs[0], nullptr);
  EXPECT_EQ(ctx.ReadBuffer(single_ctx_out_ptrs[0]), expected);
  DestroyBuffer(ctx.api, single_ctx_out_ptrs[0]);
}

PJRT_Error_Code GetErrorCodeAndDestroy(const PJRT_Api* api, PJRT_Error* error,
                                       std::string* message_out = nullptr) {
  PJRT_Error_GetCode_Args code_args{};
  code_args.struct_size = PJRT_Error_GetCode_Args_STRUCT_SIZE;
  code_args.error = error;
  EXPECT_EQ(api->PJRT_Error_GetCode(&code_args), nullptr);
  if (message_out != nullptr) {
    PJRT_Error_Message_Args msg_args{};
    msg_args.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
    msg_args.error = error;
    api->PJRT_Error_Message(&msg_args);
    message_out->assign(msg_args.message, msg_args.message_size);
  }
  PJRT_Error_Destroy_Args destroy_args{};
  destroy_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
  destroy_args.error = error;
  api->PJRT_Error_Destroy(&destroy_args);
  return code_args.code;
}

PJRT_Event* CreateEvent(const PJRT_Api* api) {
  PJRT_Event_Create_Args create_args{};
  create_args.struct_size = PJRT_Event_Create_Args_STRUCT_SIZE;
  EXPECT_EQ(api->PJRT_Event_Create(&create_args), nullptr);
  EXPECT_NE(create_args.event, nullptr);
  return create_args.event;
}

void SetEvent(const PJRT_Api* api, PJRT_Event* event, PJRT_Error_Code code,
              const char* message = "") {
  PJRT_Event_Set_Args set_args{};
  set_args.struct_size = PJRT_Event_Set_Args_STRUCT_SIZE;
  set_args.event = event;
  set_args.error_code = code;
  set_args.error_message = message;
  set_args.error_message_size = strlen(message);
  EXPECT_EQ(api->PJRT_Event_Set(&set_args), nullptr);
}

bool IsEventReady(const PJRT_Api* api, PJRT_Event* event) {
  PJRT_Event_IsReady_Args ready_args{};
  ready_args.struct_size = PJRT_Event_IsReady_Args_STRUCT_SIZE;
  ready_args.event = event;
  EXPECT_EQ(api->PJRT_Event_IsReady(&ready_args), nullptr);
  return ready_args.is_ready;
}

void DestroyEvent(const PJRT_Api* api, PJRT_Event* event) {
  if (event == nullptr) {
    return;
  }
  PJRT_Event_Destroy_Args destroy_args{};
  destroy_args.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE;
  destroy_args.event = event;
  EXPECT_EQ(api->PJRT_Event_Destroy(&destroy_args), nullptr);
}

TEST(PjRtCApiCpuTest, ExecuteWaitEventsRoundTrip) {
  CpuCApiTestContext ctx;
  ASSERT_NO_FATAL_FAILURE(ctx.SetUp());

  PJRT_Buffer* arg_ptrs[1] = {ctx.input_buffer};
  PJRT_Buffer* const* arg_lists[1] = {arg_ptrs};
  const std::array<float, 4> expected = {11.0f, 21.0f, 31.0f, 41.0f};

  // 1. User-created PJRT_Event gates execution until signaled.
  PJRT_Event* gate = CreateEvent(ctx.api);
  PJRT_ExecuteOptions options1 = ctx.MakeValidExecuteOptions();
  options1.wait_events = &gate;
  options1.num_wait_events = 1;

  PJRT_Buffer* out1_ptrs[1] = {nullptr};
  PJRT_Buffer** out1_lists[1] = {out1_ptrs};
  PJRT_Event* exec1_event = nullptr;
  PJRT_LoadedExecutable_Execute_Args args1 =
      ctx.MakeValidExecuteArgs(&options1, arg_lists, out1_lists);
  args1.device_complete_events = &exec1_event;
  ASSERT_EQ(ctx.api->PJRT_LoadedExecutable_Execute(&args1), nullptr);
  ASSERT_NE(exec1_event, nullptr);
  EXPECT_FALSE(IsEventReady(ctx.api, exec1_event));

  // 2. Round-trip exec1's own PJRT_Event directly as wait_events to exec2.
  PJRT_ExecuteOptions options2 = ctx.MakeValidExecuteOptions();
  options2.wait_events = &exec1_event;
  options2.num_wait_events = 1;

  PJRT_Buffer* out2_ptrs[1] = {nullptr};
  PJRT_Buffer** out2_lists[1] = {out2_ptrs};
  PJRT_Event* exec2_event = nullptr;
  PJRT_LoadedExecutable_Execute_Args args2 =
      ctx.MakeValidExecuteArgs(&options2, arg_lists, out2_lists);
  args2.device_complete_events = &exec2_event;
  ASSERT_EQ(ctx.api->PJRT_LoadedExecutable_Execute(&args2), nullptr);
  ASSERT_NE(exec2_event, nullptr);
  // Caller may destroy wait events immediately after Execute returns.
  DestroyEvent(ctx.api, exec1_event);
  EXPECT_FALSE(IsEventReady(ctx.api, exec2_event));

  SetEvent(ctx.api, gate, PJRT_Error_Code_OK);
  DestroyEvent(ctx.api, gate);
  AwaitAndDestroyEvent(ctx.api, exec2_event);
  EXPECT_EQ(ctx.ReadBuffer(out1_ptrs[0]), expected);
  EXPECT_EQ(ctx.ReadBuffer(out2_ptrs[0]), expected);
  DestroyBuffer(ctx.api, out1_ptrs[0]);
  DestroyBuffer(ctx.api, out2_ptrs[0]);

  // 3. Round-trip copy events (done_with_host_buffer and ready event).
  PJRT_Client_BufferFromHostBuffer_Args copy_args{};
  copy_args.struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE;
  copy_args.client = ctx.client;
  copy_args.data = ctx.host_input.data();
  copy_args.type = PJRT_Buffer_Type_F32;
  copy_args.dims = &ctx.dim;
  copy_args.num_dims = 1;
  copy_args.host_buffer_semantics =
      PJRT_HostBufferSemantics_kImmutableOnlyDuringCall;
  copy_args.device = ctx.device;
  copy_args.execution_stream_id = 3;
  ASSERT_EQ(ctx.api->PJRT_Client_BufferFromHostBuffer(&copy_args), nullptr);

  PJRT_Buffer_ReadyEvent_Args ready_event_args{};
  ready_event_args.struct_size = PJRT_Buffer_ReadyEvent_Args_STRUCT_SIZE;
  ready_event_args.buffer = copy_args.buffer;
  ASSERT_EQ(ctx.api->PJRT_Buffer_ReadyEvent(&ready_event_args), nullptr);

  PJRT_Event* copy_waits[2] = {copy_args.done_with_host_buffer,
                               ready_event_args.event};
  PJRT_ExecuteOptions options3 = ctx.MakeValidExecuteOptions();
  options3.wait_events = copy_waits;
  options3.num_wait_events = 2;

  PJRT_Buffer* out3_ptrs[1] = {nullptr};
  PJRT_Buffer** out3_lists[1] = {out3_ptrs};
  PJRT_Event* exec3_event = nullptr;
  PJRT_LoadedExecutable_Execute_Args args3 =
      ctx.MakeValidExecuteArgs(&options3, arg_lists, out3_lists);
  args3.device_complete_events = &exec3_event;
  ASSERT_EQ(ctx.api->PJRT_LoadedExecutable_Execute(&args3), nullptr);
  DestroyEvent(ctx.api, copy_args.done_with_host_buffer);
  DestroyEvent(ctx.api, ready_event_args.event);
  AwaitAndDestroyEvent(ctx.api, exec3_event);
  EXPECT_EQ(ctx.ReadBuffer(out3_ptrs[0]), expected);
  DestroyBuffer(ctx.api, out3_ptrs[0]);
  DestroyBuffer(ctx.api, copy_args.buffer);

  // 4. Failed wait event aborts execution and reports error on completion.
  PJRT_Event* fail_gate = CreateEvent(ctx.api);
  PJRT_ExecuteOptions fail_options = ctx.MakeValidExecuteOptions();
  fail_options.wait_events = &fail_gate;
  fail_options.num_wait_events = 1;

  PJRT_Buffer* fail_out_ptrs[1] = {nullptr};
  PJRT_Buffer** fail_out_lists[1] = {fail_out_ptrs};
  PJRT_Event* fail_exec_event = nullptr;
  PJRT_LoadedExecutable_Execute_Args fail_args =
      ctx.MakeValidExecuteArgs(&fail_options, arg_lists, fail_out_lists);
  fail_args.device_complete_events = &fail_exec_event;
  ASSERT_EQ(ctx.api->PJRT_LoadedExecutable_Execute(&fail_args), nullptr);

  SetEvent(ctx.api, fail_gate, PJRT_Error_Code_FAILED_PRECONDITION,
           "wait failed");
  DestroyEvent(ctx.api, fail_gate);

  PJRT_Event_Await_Args await_fail{};
  await_fail.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
  await_fail.event = fail_exec_event;
  PJRT_Error* await_err = ctx.api->PJRT_Event_Await(&await_fail);
  ASSERT_NE(await_err, nullptr);
  std::string err_msg;
  EXPECT_EQ(GetErrorCodeAndDestroy(ctx.api, await_err, &err_msg),
            PJRT_Error_Code_INTERNAL);
  EXPECT_NE(err_msg.find("wait failed"), std::string::npos) << err_msg;
  DestroyEvent(ctx.api, fail_exec_event);
  DestroyBuffer(ctx.api, fail_out_ptrs[0]);

  // 4b. Already-ready failed wait_event propagates error at execution.
  PJRT_Event* pre_failed_gate = CreateEvent(ctx.api);
  SetEvent(ctx.api, pre_failed_gate, PJRT_Error_Code_FAILED_PRECONDITION,
           "already failed");
  PJRT_ExecuteOptions pre_fail_options = ctx.MakeValidExecuteOptions();
  pre_fail_options.wait_events = &pre_failed_gate;
  pre_fail_options.num_wait_events = 1;
  PJRT_Buffer* pre_fail_out_ptrs[1] = {nullptr};
  PJRT_Buffer** pre_fail_out_lists[1] = {pre_fail_out_ptrs};
  PJRT_Event* pre_fail_exec_event = nullptr;
  PJRT_LoadedExecutable_Execute_Args pre_fail_args = ctx.MakeValidExecuteArgs(
      &pre_fail_options, arg_lists, pre_fail_out_lists);
  pre_fail_args.device_complete_events = &pre_fail_exec_event;
  ASSERT_EQ(ctx.api->PJRT_LoadedExecutable_Execute(&pre_fail_args), nullptr);
  DestroyEvent(ctx.api, pre_failed_gate);

  PJRT_Event_Await_Args await_pre_fail{};
  await_pre_fail.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
  await_pre_fail.event = pre_fail_exec_event;
  PJRT_Error* pre_fail_err = ctx.api->PJRT_Event_Await(&await_pre_fail);
  ASSERT_NE(pre_fail_err, nullptr);
  std::string pre_fail_msg;
  EXPECT_EQ(GetErrorCodeAndDestroy(ctx.api, pre_fail_err, &pre_fail_msg),
            PJRT_Error_Code_INTERNAL);
  EXPECT_NE(pre_fail_msg.find("already failed"), std::string::npos)
      << pre_fail_msg;
  DestroyEvent(ctx.api, pre_fail_exec_event);
  DestroyBuffer(ctx.api, pre_fail_out_ptrs[0]);

  // 5. Invalid wait_events arguments are refused at issue.
  PJRT_ExecuteOptions null_array_opts = ctx.MakeValidExecuteOptions();
  null_array_opts.wait_events = nullptr;
  null_array_opts.num_wait_events = 1;
  PJRT_Buffer* err_out_ptrs[1] = {nullptr};
  PJRT_Buffer** err_out_lists[1] = {err_out_ptrs};
  PJRT_LoadedExecutable_Execute_Args null_array_args =
      ctx.MakeValidExecuteArgs(&null_array_opts, arg_lists, err_out_lists);
  PJRT_Error* err = ctx.api->PJRT_LoadedExecutable_Execute(&null_array_args);
  ASSERT_NE(err, nullptr);
  EXPECT_EQ(GetErrorCodeAndDestroy(ctx.api, err),
            PJRT_Error_Code_INVALID_ARGUMENT);

  PJRT_Event* null_elem = nullptr;
  PJRT_ExecuteOptions null_elem_opts = ctx.MakeValidExecuteOptions();
  null_elem_opts.wait_events = &null_elem;
  null_elem_opts.num_wait_events = 1;
  PJRT_LoadedExecutable_Execute_Args null_elem_args =
      ctx.MakeValidExecuteArgs(&null_elem_opts, arg_lists, err_out_lists);
  err = ctx.api->PJRT_LoadedExecutable_Execute(&null_elem_args);
  ASSERT_NE(err, nullptr);
  EXPECT_EQ(GetErrorCodeAndDestroy(ctx.api, err),
            PJRT_Error_Code_INVALID_ARGUMENT);
}

TEST(PjRtCApiCpuTest, ExecuteOrdersByExecutionStreamId) {
  CpuCApiTestContext ctx;
  ASSERT_NO_FATAL_FAILURE(ctx.SetUp());

  PJRT_Buffer* arg_ptrs[1] = {ctx.input_buffer};
  PJRT_Buffer* const* arg_lists[1] = {arg_ptrs};
  const std::array<float, 4> expected = {11.0f, 21.0f, 31.0f, 41.0f};

  // Hold stream 1 behind an unset wait event.
  PJRT_Event* stream1_gate = CreateEvent(ctx.api);
  PJRT_ExecuteOptions s1_first_opts = ctx.MakeValidExecuteOptions();
  s1_first_opts.execution_stream_id = 1;
  s1_first_opts.wait_events = &stream1_gate;
  s1_first_opts.num_wait_events = 1;

  PJRT_Buffer* s1_out1[1] = {nullptr};
  PJRT_Buffer** s1_out1_lists[1] = {s1_out1};
  PJRT_Event* s1_ev1 = nullptr;
  PJRT_LoadedExecutable_Execute_Args s1_args1 =
      ctx.MakeValidExecuteArgs(&s1_first_opts, arg_lists, s1_out1_lists);
  s1_args1.device_complete_events = &s1_ev1;
  ASSERT_EQ(ctx.api->PJRT_LoadedExecutable_Execute(&s1_args1), nullptr);

  // A second launch on stream 1 has no wait_events of its own, yet must wait
  // for the earlier stream-1 launch.
  PJRT_ExecuteOptions s1_second_opts = ctx.MakeValidExecuteOptions();
  s1_second_opts.execution_stream_id = 1;

  PJRT_Buffer* s1_out2[1] = {nullptr};
  PJRT_Buffer** s1_out2_lists[1] = {s1_out2};
  PJRT_Event* s1_ev2 = nullptr;
  PJRT_LoadedExecutable_Execute_Args s1_args2 =
      ctx.MakeValidExecuteArgs(&s1_second_opts, arg_lists, s1_out2_lists);
  s1_args2.device_complete_events = &s1_ev2;
  ASSERT_EQ(ctx.api->PJRT_LoadedExecutable_Execute(&s1_args2), nullptr);

  // A launch on stream 2 completes without waiting for blocked stream 1.
  PJRT_ExecuteOptions s2_opts = ctx.MakeValidExecuteOptions();
  s2_opts.execution_stream_id = 2;

  PJRT_Buffer* s2_out[1] = {nullptr};
  PJRT_Buffer** s2_out_lists[1] = {s2_out};
  PJRT_Event* s2_ev = nullptr;
  PJRT_LoadedExecutable_Execute_Args s2_args =
      ctx.MakeValidExecuteArgs(&s2_opts, arg_lists, s2_out_lists);
  s2_args.device_complete_events = &s2_ev;
  ASSERT_EQ(ctx.api->PJRT_LoadedExecutable_Execute(&s2_args), nullptr);

  AwaitAndDestroyEvent(ctx.api, s2_ev);
  EXPECT_EQ(ctx.ReadBuffer(s2_out[0]), expected);
  DestroyBuffer(ctx.api, s2_out[0]);

  // Stream 1's second launch is still blocked behind stream 1's first launch.
  EXPECT_FALSE(IsEventReady(ctx.api, s1_ev1));
  EXPECT_FALSE(IsEventReady(ctx.api, s1_ev2));

  SetEvent(ctx.api, stream1_gate, PJRT_Error_Code_OK);
  DestroyEvent(ctx.api, stream1_gate);

  AwaitAndDestroyEvent(ctx.api, s1_ev1);
  AwaitAndDestroyEvent(ctx.api, s1_ev2);
  EXPECT_EQ(ctx.ReadBuffer(s1_out1[0]), expected);
  EXPECT_EQ(ctx.ReadBuffer(s1_out2[0]), expected);
  DestroyBuffer(ctx.api, s1_out1[0]);
  DestroyBuffer(ctx.api, s1_out2[0]);
}

TEST(PjRtCApiCpuTest, ExecuteRejectsUnsupportedEngineTarget) {
  CpuCApiTestContext ctx;
  ASSERT_NO_FATAL_FAILURE(ctx.SetUp());

  PJRT_Buffer* arg_ptrs[1] = {ctx.input_buffer};
  PJRT_Buffer* const* arg_lists[1] = {arg_ptrs};

  for (PJRT_EngineTarget target :
       {PJRT_EngineTarget_kTensorCore, PJRT_EngineTarget_kSparseCore,
        static_cast<PJRT_EngineTarget>(3)}) {
    PJRT_ExecuteOptions options = ctx.MakeValidExecuteOptions();
    options.engine_target = target;
    PJRT_Buffer* out_ptrs[1] = {nullptr};
    PJRT_Buffer** out_lists[1] = {out_ptrs};
    PJRT_LoadedExecutable_Execute_Args args =
        ctx.MakeValidExecuteArgs(&options, arg_lists, out_lists);
    PJRT_Error* err = ctx.api->PJRT_LoadedExecutable_Execute(&args);
    ASSERT_NE(err, nullptr);
    EXPECT_EQ(GetErrorCodeAndDestroy(ctx.api, err),
              PJRT_Error_Code_INVALID_ARGUMENT);
    EXPECT_EQ(out_ptrs[0], nullptr);
  }
}

TEST(PjRtCApiCpuTest, TruncatedStructSizeBackwardsCompatibility) {
  CpuCApiTestContext ctx;
  ASSERT_NO_FATAL_FAILURE(ctx.SetUp());

  // 1. Old BufferFromHostBuffer_Args without execution_stream_id.
  PJRT_Client_BufferFromHostBuffer_Args buf_args{};
  buf_args.struct_size =
      PJRT_STRUCT_SIZE(PJRT_Client_BufferFromHostBuffer_Args, buffer);
  buf_args.client = ctx.client;
  buf_args.data = ctx.host_input.data();
  buf_args.type = PJRT_Buffer_Type_F32;
  buf_args.dims = &ctx.dim;
  buf_args.num_dims = 1;
  buf_args.host_buffer_semantics =
      PJRT_HostBufferSemantics_kImmutableOnlyDuringCall;
  buf_args.device = ctx.device;
  buf_args.execution_stream_id = 77;  // Must be ignored due to struct_size.
  ASSERT_EQ(ctx.api->PJRT_Client_BufferFromHostBuffer(&buf_args), nullptr);
  AwaitAndDestroyEvent(ctx.api, buf_args.done_with_host_buffer);
  ASSERT_NE(buf_args.buffer, nullptr);

  // 2. Old CreateUninitializedBuffer_Args without execution_stream_id.
  PJRT_Client_CreateUninitializedBuffer_Args uninit_args{};
  uninit_args.struct_size =
      PJRT_STRUCT_SIZE(PJRT_Client_CreateUninitializedBuffer_Args, buffer);
  uninit_args.client = ctx.client;
  uninit_args.shape_dims = &ctx.dim;
  uninit_args.shape_num_dims = 1;
  uninit_args.shape_element_type = PJRT_Buffer_Type_F32;
  uninit_args.device = ctx.device;
  uninit_args.execution_stream_id = 88;  // Must be ignored due to struct_size.
  ASSERT_EQ(ctx.api->PJRT_Client_CreateUninitializedBuffer(&uninit_args),
            nullptr);
  ASSERT_NE(uninit_args.buffer, nullptr);
  DestroyBuffer(ctx.api, uninit_args.buffer);

  // 3. Old PJRT_ExecuteOptions without v0.121 fields: trailing poisoned fields
  // must be ignored so execution succeeds cleanly.
  PJRT_ExecuteOptions old_options = ctx.MakeValidExecuteOptions();
  old_options.struct_size =
      PJRT_STRUCT_SIZE(PJRT_ExecuteOptions, num_custom_options);
  old_options.execution_stream_id = 42;
  old_options.wait_events = nullptr;
  old_options.num_wait_events = 99;
  old_options.engine_target = PJRT_EngineTarget_kSparseCore;

  PJRT_Buffer* arg_ptrs[1] = {buf_args.buffer};
  PJRT_Buffer* const* arg_lists[1] = {arg_ptrs};
  PJRT_Buffer* out_ptrs[1] = {nullptr};
  PJRT_Buffer** out_lists[1] = {out_ptrs};
  PJRT_LoadedExecutable_Execute_Args exec_args =
      ctx.MakeValidExecuteArgs(&old_options, arg_lists, out_lists);
  ASSERT_EQ(ctx.api->PJRT_LoadedExecutable_Execute(&exec_args), nullptr);
  const std::array<float, 4> expected = {11.0f, 21.0f, 31.0f, 41.0f};
  EXPECT_EQ(ctx.ReadBuffer(out_ptrs[0]), expected);
  DestroyBuffer(ctx.api, out_ptrs[0]);
  DestroyBuffer(ctx.api, buf_args.buffer);

  // 4. Null device and null memory are rejected cleanly with INVALID_ARGUMENT.
  PJRT_Client_BufferFromHostBuffer_Args null_h2d = buf_args;
  null_h2d.struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE;
  null_h2d.device = nullptr;
  null_h2d.memory = nullptr;
  null_h2d.buffer = nullptr;
  null_h2d.done_with_host_buffer = nullptr;
  PJRT_Error* err = ctx.api->PJRT_Client_BufferFromHostBuffer(&null_h2d);
  ASSERT_NE(err, nullptr);
  EXPECT_EQ(GetErrorCodeAndDestroy(ctx.api, err),
            PJRT_Error_Code_INVALID_ARGUMENT);

  PJRT_Client_CreateUninitializedBuffer_Args null_uninit = uninit_args;
  null_uninit.struct_size =
      PJRT_Client_CreateUninitializedBuffer_Args_STRUCT_SIZE;
  null_uninit.device = nullptr;
  null_uninit.memory = nullptr;
  null_uninit.buffer = nullptr;
  err = ctx.api->PJRT_Client_CreateUninitializedBuffer(&null_uninit);
  ASSERT_NE(err, nullptr);
  EXPECT_EQ(GetErrorCodeAndDestroy(ctx.api, err),
            PJRT_Error_Code_INVALID_ARGUMENT);
}

}  // namespace
}  // namespace pjrt
