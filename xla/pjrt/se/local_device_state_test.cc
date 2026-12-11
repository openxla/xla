/* Copyright 2026 The OpenXLA Authors.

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

#include "xla/pjrt/se/local_device_state.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/notification.h"
#include "xla/stream_executor/mock_platform.h"
#include "xla/stream_executor/mock_stream.h"
#include "xla/stream_executor/mock_stream_executor.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/stream.h"

namespace xla {
namespace {

using ::testing::_;
using ::testing::An;
using ::testing::Eq;
using ::testing::NiceMock;
using ::testing::Optional;
using ::testing::Return;
using ::testing::ReturnRef;
using ::testing::SizeIs;
using ::testing::VariantWith;

using PriorityArg = std::optional<std::variant<se::StreamPriority, int>>;

class LocalDeviceStateTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ON_CALL(platform_, id()).WillByDefault(Return(nullptr));
    ON_CALL(executor_, GetPlatform()).WillByDefault(Return(&platform_));
    ON_CALL(executor_, device_ordinal()).WillByDefault(Return(0));
    ON_CALL(executor_, numa_node()).WillByDefault(Return(-1));
    ON_CALL(executor_, SynchronizeAllActivity()).WillByDefault(Return(true));
    ON_CALL(executor_, CreateStream(_))
        .WillByDefault([this](PriorityArg priority) {
          created_priorities_.push_back(priority);
          auto stream = std::make_unique<NiceMock<se::MockStream>>();
          ON_CALL(*stream, parent()).WillByDefault(Return(&executor_));
          ON_CALL(*stream, ok()).WillByDefault(Return(true));
          ON_CALL(*stream, RefreshStatus())
              .WillByDefault(Return(absl::OkStatus()));
          ON_CALL(*stream, BlockHostUntilDone())
              .WillByDefault(Return(absl::OkStatus()));
          ON_CALL(*stream, WaitFor(An<se::Stream*>()))
              .WillByDefault(Return(absl::OkStatus()));
          ON_CALL(*stream, DoHostCallbackWithStatus(_))
              .WillByDefault([](absl::AnyInvocable<absl::Status() &&> cb) {
                return std::move(cb)();
              });
          ON_CALL(*stream, GetName()).WillByDefault(ReturnRef(empty_name_));
          return absl::StatusOr<std::unique_ptr<se::Stream>>(std::move(stream));
        });
  }

  std::unique_ptr<LocalDeviceState> CreateLocalDeviceState(
      std::optional<LocalDeviceState::StreamOptions> stream_options) {
    return std::make_unique<LocalDeviceState>(
        &executor_, /*client=*/nullptr, LocalDeviceState::kComputeSynchronized,
        /*max_inflight_computations=*/std::nullopt, /*allow_event_reuse=*/false,
        /*use_callback_stream=*/true, /*device_ordinal=*/0, stream_options);
  }

  void RunComputeCallback(LocalDeviceState& state) {
    absl::Notification done;
    ASSERT_OK(state.ThenExecuteCallback(state.compute_stream(),
                                        [&done]() { done.Notify(); }));
    done.WaitForNotification();
  }

  NiceMock<se::MockStreamExecutor> executor_;
  NiceMock<se::MockPlatform> platform_;
  std::vector<PriorityArg> created_priorities_;
  const std::string empty_name_;
};

TEST_F(LocalDeviceStateTest,
       CallbackAndPoolStreamsInheritStreamOptionsPriority) {
  auto state =
      CreateLocalDeviceState(LocalDeviceState::StreamOptions{.priority = -1});

  // First callback lazily creates a callback stream with configured priority;
  // subsequent callbacks on the same stream reuse it.
  const size_t before_callback = created_priorities_.size();
  RunComputeCallback(*state);
  RunComputeCallback(*state);
  ASSERT_THAT(created_priorities_, SizeIs(before_callback + 1));
  EXPECT_THAT(created_priorities_[before_callback],
              Optional(VariantWith<int>(-1)));

  // Concurrent borrows create pool streams with configured priority; returning
  // and re-borrowing reuses the pooled stream.
  const size_t before_pool = created_priorities_.size();
  std::unique_ptr<se::Stream> first_pool_stream = state->BorrowStreamFromPool();
  std::unique_ptr<se::Stream> second_pool_stream =
      state->BorrowStreamFromPool();
  ASSERT_THAT(created_priorities_, SizeIs(before_pool + 2));
  EXPECT_THAT(created_priorities_[before_pool], Optional(VariantWith<int>(-1)));
  EXPECT_THAT(created_priorities_[before_pool + 1],
              Optional(VariantWith<int>(-1)));

  state->ReturnStreamToPool(std::move(first_pool_stream));
  std::unique_ptr<se::Stream> reused_pool_stream =
      state->BorrowStreamFromPool();
  EXPECT_THAT(created_priorities_, SizeIs(before_pool + 2));
  state->ReturnStreamToPool(std::move(reused_pool_stream));
  state->ReturnStreamToPool(std::move(second_pool_stream));
}

TEST_F(LocalDeviceStateTest,
       CallbackAndPoolStreamsUseDefaultPriorityWhenUnset) {
  auto state = CreateLocalDeviceState(/*stream_options=*/std::nullopt);

  const size_t before_callback = created_priorities_.size();
  RunComputeCallback(*state);
  ASSERT_THAT(created_priorities_, SizeIs(before_callback + 1));
  EXPECT_THAT(created_priorities_[before_callback], Eq(std::nullopt));

  const size_t before_pool = created_priorities_.size();
  std::unique_ptr<se::Stream> pool_stream = state->BorrowStreamFromPool();
  ASSERT_THAT(created_priorities_, SizeIs(before_pool + 1));
  EXPECT_THAT(created_priorities_[before_pool], Eq(std::nullopt));
  state->ReturnStreamToPool(std::move(pool_stream));
}

}  // namespace
}  // namespace xla
