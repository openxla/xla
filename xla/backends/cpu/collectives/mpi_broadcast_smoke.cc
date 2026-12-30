/* Copyright 2023 The TensorFlow Authors. All Rights Reserved.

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

#include <array>
#include <cstdint>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "mpi.h"
#include "xla/backends/cpu/collectives/mpi_communicator.h"
#include "xla/core/collectives/communicator.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/stream_executor/device_address.h"
#include "xla/xla_data.pb.h"

namespace xla::cpu {
namespace {

void RunBroadcastTests() {
  int rank = 0;
  int size = 0;
  CHECK_EQ(MPI_Comm_rank(MPI_COMM_WORLD, &rank), MPI_SUCCESS);
  CHECK_EQ(MPI_Comm_size(MPI_COMM_WORLD, &size), MPI_SUCCESS);
  CHECK_EQ(size, 3);
  MpiCommunicator communicator(/*color=*/0, /*key=*/rank);
  Communicator::Executor executor;
  const se::DeviceAddressBase empty;

  for (int root = 0; root < size; ++root) {
    CHECK(communicator.Broadcast(empty, empty, S32, 0, RankId(root), executor)
              .Await()
              .ok());
    std::array<int32_t, 2> input = {rank + 10, rank + 20};
    std::array<int32_t, 2> output{};
    const se::DeviceAddressBase source =
        rank == root ? se::DeviceAddressBase(input.data(), sizeof(input))
                     : empty;
    CHECK(communicator
              .Broadcast(source,
                         se::DeviceAddressBase(output.data(), sizeof(output)),
                         S32, output.size(), RankId(root), executor)
              .Await()
              .ok());
    CHECK_EQ(output[0], root + 10);
    CHECK_EQ(output[1], root + 20);

    std::array<int32_t, 3> aliased = {rank + 30, rank + 40, 0};
    const se::DeviceAddressBase send(aliased.data(), 2 * sizeof(int32_t));
    const se::DeviceAddressBase receive(aliased.data() + 1,
                                        2 * sizeof(int32_t));
    CHECK(communicator.Broadcast(send, receive, S32, 2, RankId(root), executor)
              .Await()
              .ok());
    CHECK_EQ(aliased[1], root + 30);
    CHECK_EQ(aliased[2], root + 40);
  }

  int32_t value = rank;
  const se::DeviceAddressBase valid(&value, sizeof(value));
  const auto local_failure = communicator
                                 .Broadcast(valid, rank == 1 ? empty : valid,
                                            S32, 1, RankId(0), executor)
                                 .Await();
  CHECK_EQ(local_failure.code(), absl::StatusCode::kInvalidArgument);
  CHECK_EQ(communicator.Broadcast(empty, empty, S32, 0, RankId(rank), executor)
               .Await()
               .code(),
           absl::StatusCode::kInvalidArgument);
  CHECK_EQ(communicator.Broadcast(empty, empty, S4, 0, RankId(0), executor)
               .Await()
               .code(),
           absl::StatusCode::kInvalidArgument);
  CHECK(communicator.Broadcast(valid, valid, S32, 1, RankId(0), executor)
            .Await()
            .ok());
  CHECK_EQ(value, 0);
}

}  // namespace
}  // namespace xla::cpu

int main(int argc, char** argv) {
  CHECK_EQ(MPI_Init(&argc, &argv), MPI_SUCCESS);
  xla::cpu::RunBroadcastTests();
  CHECK_EQ(MPI_Finalize(), MPI_SUCCESS);
  return 0;
}
