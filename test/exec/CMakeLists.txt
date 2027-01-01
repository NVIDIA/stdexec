# =============================================================================
# Copyright 2023 NVIDIA Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License. You may obtain a copy of
# the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.
# =============================================================================

set(exec_test_sources
    ../test_main.cpp
    test_schedule_all_inline_lifetime.cpp
    test_spawn_future_reentrant_cancel.cpp
    test_spawn_future_move_assignment.cpp
    test_bwos_lifo_queue.cpp
    test_atomic_intrusive_queue.cpp
    test_any_sender.cpp
    test_task.cpp
    test_timed_thread_scheduler.cpp
    test_timed_scheduler_fallback.cpp
    test_thread_pool_base.cpp
    test_variant_sender.cpp
    test_if_then_else.cpp
    test_type_async_scope.cpp
    test_completion_signatures.cpp
    test_get_completion_signatures_type.cpp
    test_create.cpp
    test_env.cpp
    test_into_tuple.cpp
    test_select.cpp
    test_intrusive_heap.cpp
    test_repeat_until.cpp
    test_repeat_n.cpp
    async_scope/test_dtor.cpp
    async_scope/test_spawn.cpp
    async_scope/test_spawn_future.cpp
    async_scope/test_start_now.cpp
    async_scope/test_empty.cpp
    async_scope/test_stop.cpp
    test_when_any.cpp
    test_at_coroutine_exit.cpp
    test_materialize.cpp
    test_started_by.cpp
    test_stopped_by.cpp
    test_reschedule.cpp
    $<$<BOOL:${STDEXEC_ENABLE_IO_URING}>:test_io_uring_context.cpp>
    $<$<BOOL:${STDEXEC_ENABLE_WINDOWS_THREAD_POOL}>:test_windows_thread_pool_context.cpp>
    test_trampoline_scheduler.cpp
    test_scheduler_concept.cpp
    test_sequence_senders.cpp
    test_static_thread_pool.cpp
    test_xorshift.cpp
    test_just_from.cpp
    test_fork_join.cpp
    test_cpo_split.cpp
    test_cpo_ensure_started.cpp
    test_execute.cpp
    test_split.cpp
    test_ensure_started.cpp
    test_start_detached.cpp
    test_stoppable_base.cpp
    sequence/test_any_sequence_of.cpp
    sequence/test_empty_sequence.cpp
    sequence/test_ignore_all_values.cpp
    sequence/test_iterate.cpp
    sequence/test_write_env_sequence.cpp
    sequence/test_starts_on_sequence.cpp
    sequence/test_transform_each.cpp
    sequence/test_merge.cpp
    sequence/test_sequence_any_sender.cpp
    # These tests cause Microsoft's compiler to run out of memory
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:sequence/test_merge_each.cpp>
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:sequence/test_merge_each_threaded.cpp>
    $<$<BOOL:${STDEXEC_ENABLE_LIBDISPATCH}>:test_libdispatch.cpp>
    test_unless_stop_requested.cpp
    test_function.cpp
    test_frame_allocator.cpp
    test_memory_resource_adaptor.cpp
    test_matching_completion_signature.cpp
    test_storage_for_completion_signatures.cpp
    test_storage_for_completion_signatures_facade.cpp
    test_exit_scope_sender.cpp
    test_enter_scope_sender.cpp
    test_enter_scopes.cpp
    test_within.cpp
    test_object.cpp
    test_lifetime.cpp
    test_sync_object.cpp
    test_nest_scopes.cpp)

set_source_files_properties(
  test_any_sender.cpp PROPERTIES COMPILE_FLAGS
                                 $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)

if(NOT STDEXEC_BUILD_MODULES)
  # None of the exec tests build successfully as modules yet.
  add_executable(test.exec ${exec_test_sources})

  add_compile_diagnostics(test.exec)
  target_link_libraries(
    test.exec
    PUBLIC STDEXEC::stdexec stdexec_executable_flags Catch2::Catch2WithMain
    PRIVATE common_test_settings)

  # Discover the Catch2 test built by the application
  catch_discover_tests(test.exec PROPERTIES TIMEOUT 30)
endif()

if(STDEXEC_ENABLE_ASIO)
  add_subdirectory(asio)
endif()

if(STDEXEC_ENABLE_TASKFLOW)
  add_subdirectory(taskflow)
endif()

if(STDEXEC_ENABLE_TBB)
  add_subdirectory(tbb)
endif()

# Test which parses a source file for an expected error message
stdexec_add_build_failure_test(
  NAME test_repeat_until_fail SOURCE test_repeat_until_fail.cpp
  LIBRARIES stdexec)

stdexec_add_build_failure_test(
  NAME test_repeat_n_fail SOURCE test_repeat_n_fail.cpp
  LIBRARIES stdexec)

stdexec_add_build_failure_test(
  NAME test_iterate_fail1 SOURCE sequence/test_iterate_fail1.cpp
  LIBRARIES stdexec)

# The exec headers do not build as modules yet, so these tests cannot produce
# the diagnostics they expect there.
if(NOT STDEXEC_BUILD_MODULES)
  stdexec_add_build_failure_test(
    NAME test_merge_fail1 SOURCE sequence/test_merge_fail1.cpp
    LIBRARIES stdexec)

  stdexec_add_build_failure_test(
    NAME test_merge_each_fail1 SOURCE sequence/test_merge_each_fail1.cpp
    LIBRARIES stdexec)

  stdexec_add_build_failure_test(
    NAME test_transform_each_fail1 SOURCE sequence/test_transform_each_fail1.cpp
    LIBRARIES stdexec)

  stdexec_add_build_failure_test(
    NAME test_ignore_all_values_fail1 SOURCE sequence/test_ignore_all_values_fail1.cpp
    LIBRARIES stdexec)

  stdexec_add_build_failure_test(
    NAME test_ignore_all_values_fail2 SOURCE sequence/test_ignore_all_values_fail2.cpp
    LIBRARIES stdexec)

  stdexec_add_build_failure_test(
    NAME test_transform_each_fail2 SOURCE sequence/test_transform_each_fail2.cpp
    LIBRARIES stdexec)

  stdexec_add_build_failure_test(
    NAME test_transform_each_fail3 SOURCE sequence/test_transform_each_fail3.cpp
    LIBRARIES stdexec)
endif()
