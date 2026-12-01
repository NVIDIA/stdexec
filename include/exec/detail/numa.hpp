/*
 * Copyright (c) 2021-2024 NVIDIA Corporation
 * Copyright (c) 2023 Maikel Nadolski
 *
 * Licensed under the Apache License Version 2.0 with LLVM Exceptions
 * (the "License"); you may not use this file except in compliance with
 * the License. You may obtain a copy of the License at
 *
 *   https://llvm.org/LICENSE.txt
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

#include "../../stdexec/__detail/__config.hpp"

#if STDEXEC_USE_MODULES() && !defined(STDEXEC_IN_MODULE_PURVIEW)
import stdexec;
#else
#  include "../../stdexec/__detail/__any.hpp"
#  include "../scope.hpp"  // IWYU pragma: keep

#  if !STDEXEC_USE_MODULES()
#    include <cstddef>
#    include <thread>
#    include <vector>  // IWYU pragma: keep
#  endif

#  include "../../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  namespace _numa
  {
    // NOLINTBEGIN(modernize-use-override)
    template <class Base>
    struct _ipolicy
      : STDEXEC::__any::__interface_base<_ipolicy,
                                         Base,
                                         STDEXEC::__any::__extends<STDEXEC::__any::__icopyable>,
                                         sizeof(void *)>
    {
      using _ipolicy::__interface_base::__interface_base;

      [[nodiscard]]
      constexpr virtual auto num_nodes() const noexcept -> std::size_t
      {
        return STDEXEC::__any::__value(*this).num_nodes();
      }

      [[nodiscard]]
      constexpr virtual auto num_cpus(int node) const noexcept -> std::size_t
      {
        return STDEXEC::__any::__value(*this).num_cpus(node);
      }

      // NOLINTNEXTLINE(modernize-use-nodiscard)
      constexpr virtual auto bind_to_node(int node) const noexcept -> int
      {
        return STDEXEC::__any::__value(*this).bind_to_node(node);
      }

      [[nodiscard]]
      constexpr virtual auto thread_index_to_node(std::size_t index) const noexcept -> int
      {
        return STDEXEC::__any::__value(*this).thread_index_to_node(index);
      }
    };
    // NOLINTEND(modernize-use-override)
  }  // namespace _numa
}  // namespace experimental::execution

STDEXEC_MODULE_EXPORT
namespace experimental::execution
{
  struct numa_policy final : STDEXEC::__any::__any<exec::_numa::_ipolicy>
  {
    using numa_policy::__any::__any;
  };

  struct no_numa_policy
  {
    [[nodiscard]]
    constexpr auto num_nodes() const noexcept -> std::size_t
    {
      return 1;
    }

    [[nodiscard]]
    auto num_cpus(int) const noexcept -> std::size_t
    {
      return std::thread::hardware_concurrency();
    }

    constexpr auto bind_to_node(int) const noexcept -> int  // NOLINT(modernize-use-nodiscard)
    {
      return 0;
    }

    [[nodiscard]]
    constexpr auto thread_index_to_node(std::size_t) const noexcept -> int
    {
      return 0;
    }
  };
}  // namespace experimental::execution

namespace exec = experimental::execution;

#  if STDEXEC_ENABLE_NUMA

#    if !STDEXEC_USE_MODULES()
#      include <numa.h>
#    endif

namespace experimental::execution
{
  inline std::size_t _get_numa_num_cpus(int node)
  {
    struct ::bitmask *cpus = ::numa_allocate_cpumask();
    if (!cpus)
    {
      return 0;
    }
    scope_guard sg{[&]() noexcept { ::numa_free_cpumask(cpus); }};
    int         rc = ::numa_node_to_cpus(node, cpus);
    if (rc < 0)
    {
      return 0;
    }
    std::size_t num_cpus = ::numa_bitmask_weight(cpus);
    return num_cpus;
  }
}  // namespace experimental::execution

STDEXEC_MODULE_EXPORT
namespace experimental::execution
{
  struct default_numa_policy
  {
    // The table of cumulative CPU counts is owned by the policy, and so by the
    // pool that holds the policy, rather than by a global. A global would have
    // to outlive every pool, including ones with static storage duration, which
    // is only possible by never destroying it, and that leaks it every time a
    // shared library using the pool is unloaded.
    default_numa_policy()
      : node_to_thread_index_(static_cast<std::size_t>(::numa_num_task_nodes()))
    {
      for (std::size_t node = 0, total_cpus = 0; node < node_to_thread_index_.size(); ++node)
      {
        total_cpus += exec::_get_numa_num_cpus(static_cast<int>(node));
        node_to_thread_index_[node] = static_cast<int>(total_cpus);
      }
    }

    [[nodiscard]]
    std::size_t num_nodes() const noexcept
    {
      return node_to_thread_index_.size();
    }

    [[nodiscard]]
    std::size_t num_cpus(int node) const noexcept
    {
      return exec::_get_numa_num_cpus(node);
    }

    int bind_to_node(int node) const noexcept  // NOLINT(modernize-use-nodiscard)
    {
      struct ::bitmask *nodes = ::numa_allocate_nodemask();
      if (!nodes)
      {
        return -1;
      }
      scope_guard sg{[&]() noexcept { ::numa_free_nodemask(nodes); }};
      ::numa_bitmask_setbit(nodes, node);
      ::numa_bind(nodes);
      return 0;
    }

    [[nodiscard]]
    int thread_index_to_node(std::size_t idx) const noexcept
    {
      int  index = static_cast<int>(idx) % node_to_thread_index_.back();
      auto it = std::upper_bound(node_to_thread_index_.begin(), node_to_thread_index_.end(), index);
      STDEXEC_ASSERT(it != node_to_thread_index_.end());
      return static_cast<int>(std::distance(node_to_thread_index_.begin(), it));
    }

   private:
    std::vector<int> node_to_thread_index_;
  };

  inline numa_policy get_numa_policy() noexcept
  {
    if (::numa_available() < 0)
    {
      return numa_policy{no_numa_policy{}};
    }
    return numa_policy{default_numa_policy{}};
  }

  template <class T>
  struct numa_allocator
  {
    using pointer       = T *;
    using const_pointer = T const *;
    using value_type    = T;

    explicit numa_allocator(int node) noexcept
      : node_(node)
    {}

    template <class U>
    explicit numa_allocator(numa_allocator<U> const &other) noexcept
      : node_(other.node_)
    {}

    void *do_allocate(std::size_t n)
    {
      return ::numa_alloc_onnode(n, node_);
    }

    void do_deallocate(void *p, std::size_t n)
    {
      ::numa_free(p, n);
    }

    T *allocate(std::size_t n)
    {
      return static_cast<T *>(do_allocate(n * sizeof(T)));
    }

    void deallocate(T *p, std::size_t n)
    {
      do_deallocate(p, n * sizeof(T));
    }

    friend bool operator==(numa_allocator const &, numa_allocator const &) noexcept = default;

   private:
    template <class>
    friend struct numa_allocator;

    int node_;
  };

  class nodemask
  {
    static nodemask make_any() noexcept
    {
      nodemask mask;
      ::copy_bitmask_to_nodemask(::numa_all_nodes_ptr, &mask.mask_);
      return mask;
    }

   public:
    nodemask() noexcept
    {
      ::copy_bitmask_to_nodemask(::numa_no_nodes_ptr, &mask_);
    }

    static nodemask const &any() noexcept
    {
      static STDEXEC::__indestructible<nodemask> const mask{make_any()};
      return mask.get();
    }

    bool operator[](std::size_t nodemask) const noexcept
    {
      ::bitmask mask;
      mask.maskp = const_cast<unsigned long *>(mask_.n);
      mask.size  = sizeof(nodemask_t);
      return ::numa_bitmask_isbitset(&mask, static_cast<unsigned int>(nodemask));
    }

    void set(std::size_t nodemask) noexcept
    {
      ::bitmask mask;
      mask.maskp = const_cast<unsigned long *>(mask_.n);
      mask.size  = sizeof(nodemask_t);
      ::numa_bitmask_setbit(&mask, static_cast<unsigned int>(nodemask));
    }

    bool get(std::size_t nodemask) const noexcept
    {
      ::bitmask mask;
      mask.maskp = const_cast<unsigned long *>(mask_.n);
      mask.size  = sizeof(nodemask_t);
      return ::numa_bitmask_isbitset(&mask, static_cast<unsigned int>(nodemask));
    }

    friend bool operator==(nodemask const &lhs, nodemask const &rhs) noexcept
    {
      ::bitmask lhs_mask;
      ::bitmask rhs_mask;
      lhs_mask.maskp = const_cast<unsigned long *>(lhs.mask_.n);
      lhs_mask.size  = sizeof(nodemask_t);
      rhs_mask.maskp = const_cast<unsigned long *>(rhs.mask_.n);
      rhs_mask.size  = sizeof(nodemask_t);
      return ::numa_bitmask_equal(&lhs_mask, &rhs_mask);
    }

   private:
    ::nodemask_t mask_{};
  };
}  // namespace experimental::execution

namespace exec = experimental::execution;

#  else

STDEXEC_MODULE_EXPORT
namespace experimental::execution
{
  using default_numa_policy = no_numa_policy;

  inline auto get_numa_policy() noexcept -> numa_policy
  {
    return numa_policy{default_numa_policy{}};
  }

  template <class T>
  struct numa_allocator : std::allocator<T>
  {
    constexpr numa_allocator(int) noexcept {}

    template <STDEXEC::__not_same_as<T> U>
    numa_allocator(numa_allocator<U> const &) noexcept
    {}
  };

  class nodemask
  {
    static auto make_any() noexcept -> nodemask
    {
      nodemask mask;
      mask.mask_ = true;
      return mask;
    }

   public:
    nodemask() noexcept = default;

    static auto any() noexcept -> nodemask const &
    {
      static nodemask mask = make_any();
      return mask;
    }

    auto operator[](std::size_t node) const noexcept -> bool
    {
      return mask_ && node == 0;
    }

    void set(std::size_t node) noexcept
    {
      mask_ |= node == 0;
    }

    friend auto operator==(nodemask const &lhs, nodemask const &rhs) noexcept -> bool
    {
      return lhs.mask_ == rhs.mask_;
    }

   private:
    bool mask_{false};
  };
}  // namespace experimental::execution

namespace exec = experimental::execution;

#  endif
#  include "../../stdexec/__detail/__epilogue.hpp"
#endif
