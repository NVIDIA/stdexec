/*
 * Copyright (c) 2026 Archit Singh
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

#include "../stdexec/execution.hpp"

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  /// @brief Customization tag shared by all specializations of exec::select.
  ///
  /// A domain can match every projection with `exec::sender_for<exec::select_t>`.
  /// The sender's data is a `std::index_sequence` in the requested order.
  struct select_t
  {};

  namespace _select
  {
    using namespace STDEXEC;

    struct SELECT_INDEX_OUT_OF_RANGE;
    struct SELECT_INDICES_MUST_BE_UNIQUE;

    struct _algo : __facade::__forwarding_defaults
    {
      template <class State, class Tag, class... Args>
      static constexpr auto
      __complete(__facade::__child<0>, State& state, Tag tag, Args&&... args) noexcept
      {
        return _complete(state.__data_, state, tag, static_cast<Args&&>(args)...);
      }

      template <std::size_t... Indices, class State, class Tag, class... Args>
      static constexpr auto
      _complete(std::index_sequence<Indices...>, State& state, Tag tag, Args&&... args) noexcept
      {
        if constexpr (!__same_as<Tag, set_value_t>)
        {
          return __facade::__send(state.__rcvr_, tag, static_cast<Args&&>(args)...);
        }
        else if constexpr (!((Indices < sizeof...(Args)) && ...))
        {
          return __facade::__type_error(__mexception<_WHAT_(_INVALID_ARGUMENT_),
                                                     _WHY_(SELECT_INDEX_OUT_OF_RANGE),
                                                     _WHERE_(_IN_ALGORITHM_, select_t),
                                                     _WITH_ARGUMENTS_(Args...)>());
        }
        else if constexpr (__mcall<__munique<__msize>, __msize_t<Indices>...>::value
                           != sizeof...(Indices))
        {
          // Forwarding the same rvalue twice could move from it twice.
          return __facade::__type_error(__mexception<_WHAT_(_INVALID_ARGUMENT_),
                                                     _WHY_(SELECT_INDICES_MUST_BE_UNIQUE),
                                                     _WHERE_(_IN_ALGORITHM_, select_t)>());
        }
        else
        {
          __tuple<Args&&...> refs{static_cast<Args&&>(args)...};
          return __facade::__send(state.__rcvr_,
                                  tag,
                                  STDEXEC::__get<Indices>(static_cast<decltype(refs)&&>(refs))...);
        }
      }
    };
  }  // namespace _select

  template <class Data, class Sender>
  struct select_sender : STDEXEC::__facade::__sender<select_t, Data, Sender>
  {};

  template <class Data, class Sender>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE
    select_sender(select_t, Data, Sender) -> select_sender<Data, Sender>;

  namespace _select
  {
    template <std::size_t... Indices>
    struct _fn
    {
      template <STDEXEC::sender Sender>
      constexpr auto
      operator()(Sender&& sndr) const noexcept(STDEXEC::__nothrow_decay_copyable<Sender>)
      {
        return select_sender{select_t{},
                             std::index_sequence<Indices...>{},
                             static_cast<Sender&&>(sndr)};
      }

      constexpr auto operator()() const noexcept
      {
        return STDEXEC::__closure(*this);
      }
    };
  }  // namespace _select

  /// @brief Forward selected values from a sender in the specified order.
  ///
  /// When the input sender completes with values, `select` forwards only the
  /// indexed arguments, preserving their value categories. An empty selection
  /// completes with no values. Errors and stopped completions pass through
  /// unchanged.
  ///
  /// Indices are zero-based and must be in range for every possible value
  /// completion. Each index may appear only once so that the same argument
  /// cannot be moved from twice.
  ///
  /// @code{.cpp}
  /// auto a = exec::select<2, 0>(stdexec::just(1, 2, 3));    // sends 3, 1
  /// auto b = stdexec::just(1, 2, 3) | exec::select<1>();    // sends 2
  /// @endcode
  ///
  /// @tparam Indices Positions to forward, in output order.
  template <std::size_t... Indices>
  inline constexpr _select::_fn<Indices...> select{};
}  // namespace experimental::execution

namespace exec = experimental::execution;

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  template <>
  struct __facade::__algorithm<exec::select_t> : exec::_select::_algo
  {};
}  // namespace STDEXEC

#include "../stdexec/__detail/__epilogue.hpp"
