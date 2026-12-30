# Copyright 2026 The OpenXLA Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Regression tests for Python GIL release in XLA profiler bindings."""

import gc

from absl.testing import absltest

from xla.python import _profiler  # pylint: disable=g-direct-tensorflow-import


def _python_work(iterations: int) -> int:
  """Runs small Python frames so PythonTracer records events."""
  total = 0
  for i in range(iterations):
    total += i
  return total


def _make_options(*, python_tracer_level: int = 0, continuous: bool = False):
  """Creates ProfileOptions with explicit Python tracer level and mode."""
  options = _profiler.ProfileOptions()
  options.python_tracer_level = python_tracer_level
  options.host_tracer_level = 0
  if continuous:
    options.advanced_configuration = {"enable_continuous_profiling": True}
  return options


class ProfilerGilTest(absltest.TestCase):

  def test_continuous_python_tracer_del_without_stop_does_not_deadlock(self):
    """Deleting an unstopped continuous session releases the GIL during stop."""
    options = _make_options(python_tracer_level=1, continuous=True)
    for _ in range(15):
      session = _profiler.ProfilerSession(options)
      self.assertGreater(_python_work(5000), 0)
      del session
      gc.collect()

    follow_up = _profiler.ProfilerSession(options)
    self.assertEqual(_python_work(10), 45)
    self.assertIn(b"/host:CPU", follow_up.stop())

  def test_profiler_server_teardown_succeeds(self):
    """Starting and deleting ProfilerServer via ProfilerServerWrapper works."""
    for _ in range(3):
      server = _profiler.start_server(0)
      self.assertIsNotNone(server)
      del server
      gc.collect()


if __name__ == "__main__":
  absltest.main()
