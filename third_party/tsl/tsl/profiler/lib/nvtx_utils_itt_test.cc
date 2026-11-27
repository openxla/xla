/* Copyright 2026 The OpenXLA Authors. All Rights Reserved.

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

#include <cstdlib>
#include <deque>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "ittnotify.h"
#include "tsl/profiler/lib/nvtx_utils.h"

namespace tsl::profiler {
namespace {

// Stands in for an ITT collector by replacing the ittnotify function pointers.
struct FakeCollector {
  __itt_domain domain = {};
  std::string domain_name;
  std::deque<std::string> texts;
  std::deque<__itt_string_handle> handles;
  std::vector<std::string> created_strings;
  std::vector<std::string> events;
};

FakeCollector* collector = nullptr;

__itt_domain* ITTAPI DomainCreate(const char* name) {
  collector->domain_name = name;
  return &collector->domain;
}

__itt_string_handle* ITTAPI StringHandleCreate(const char* name) {
  collector->created_strings.push_back(name);
  __itt_string_handle& handle = collector->handles.emplace_back();
  handle.strA = collector->texts.emplace_back(name).c_str();
  return &handle;
}

void ITTAPI TaskBegin(const __itt_domain*, __itt_id, __itt_id,
                      __itt_string_handle* name) {
  collector->events.push_back(std::string("begin ") + name->strA);
}

void ITTAPI TaskEnd(const __itt_domain*) { collector->events.push_back("end"); }

void ITTAPI ThreadSetName(const char* name) {
  collector->events.push_back(std::string("thread ") + name);
}

void InstallFakeCollector(FakeCollector& fake, bool enabled) {
  collector = &fake;
  fake.domain.flags = enabled ? 1 : 0;
  __itt_domain_create_ptr = DomainCreate;
  __itt_string_handle_create_ptr = StringHandleCreate;
  __itt_task_begin_ptr = TaskBegin;
  __itt_task_end_ptr = TaskEnd;
  __itt_thread_set_name_ptr = ThreadSetName;
}

TEST(NvtxUtilsIttTest, TranslatesRangesToIttTasks) {
  FakeCollector fake;
  InstallFakeCollector(fake, /*enabled=*/true);

  ProfilerDomainHandle domain = DefaultProfilerDomain();
  ASSERT_NE(domain, nullptr);
  EXPECT_EQ(fake.domain_name, "XLA");

  StringHandle thunk = RegisterString(domain, "Thunk:#hlo_op=fusion#");
  EXPECT_EQ(RegisterString(domain, "Thunk:#hlo_op=fusion#"), thunk);
  RegisterString(domain, "HLO dump that is never used as a range name");

  NameCurrentThread("launcher");
  RangePush(domain, "XlaModule:#hlo_module=m#");
  for (int i = 0; i < 2; ++i) {
    detail::RangePush(domain, thunk, /*schema_id=*/0, /*payload=*/nullptr,
                      /*payload_size=*/0);
    RangePop(domain);
  }
  RangePop(domain);

  EXPECT_EQ(fake.events, (std::vector<std::string>{
                             "thread launcher",
                             "begin XlaModule:#hlo_module=m#",
                             "begin Thunk:#hlo_op=fusion#",
                             "end",
                             "begin Thunk:#hlo_op=fusion#",
                             "end",
                             "end",
                         }));
  EXPECT_EQ(fake.created_strings,
            (std::vector<std::string>{"XlaModule:#hlo_module=m#",
                                      "Thunk:#hlo_op=fusion#"}));
}

TEST(NvtxUtilsIttTest, DisabledDomainIsReportedAsNull) {
  // DefaultProfilerDomain() caches its result, so check it in a fresh process.
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        FakeCollector fake;
        InstallFakeCollector(fake, /*enabled=*/false);
        std::exit(DefaultProfilerDomain() == nullptr ? 0 : 1);
      },
      testing::ExitedWithCode(0), "");
}

}  // namespace
}  // namespace tsl::profiler
