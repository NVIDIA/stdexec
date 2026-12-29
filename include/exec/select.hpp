/*
 * Copyright (c) 2023 Maikel Nadolski
 * Copyright (c) 2023 NVIDIA Corporation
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
  template <std::size_t... Indices>
  struct select_t;

  namespace _select
  {
    using namespace STDEXEC;

    struct SELECT_INDEX_OUT_OF_RANGE;
    struct SELECT_INDICES_MUST_BE_UNIQUE;

    template <std::size_t... Indices>
    struct _algo : __facade::__defaults
    {
      template <class State, class Tag, class... Args>
      static constexpr auto
      __complete(__facade::__child<0>, State& state, Tag tag, Args&&... args) noexcept
      {
        if constexpr (!__same_as<Tag, set_value_t>)
          return __facade::__send(state.__rcvr_, tag, static_cast<Args&&>(args)...);
        else if constexpr (!((Indices < sizeof...(Args)) && ...))
          return __facade::__type_error(__mexception<_WHAT_(_INVALID_ARGUMENT_),
                                                     _WHY_(SELECT_INDEX_OUT_OF_RANGE),
                                                     _WHERE_(_IN_ALGORITHM_, select_t<Indices...>),
                                                     _WITH_ARGUMENTS_(Args...)>());
        else if constexpr (__mcall<__munique<__msize>, __msize_t<Indices>...>::value
                           != sizeof...(Indices))
          // Forwarding the same rvalue twice could move from it twice.
          return __facade::__type_error(
            __mexception<_WHAT_(_INVALID_ARGUMENT_),
                         _WHY_(SELECT_INDICES_MUST_BE_UNIQUE),
                         _WHERE_(_IN_ALGORITHM_, select_t<Indices...>)>());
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

  template <class Tag, class Sender>
  struct select_sender : STDEXEC::__facade::__sender<Tag, STDEXEC::__, Sender>
  {};

  template <class Tag, class Sender>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE
    select_sender(Tag, STDEXEC::__, Sender) -> select_sender<Tag, Sender>;

  /// Forward the selected values in index order. Indices are zero-based and must
  /// be distinct and valid for every value completion of the input sender.
  template <std::size_t... Indices>
  struct select_t
  {
    template <STDEXEC::sender Sender>
    constexpr auto
    operator()(Sender&& sndr) const noexcept(STDEXEC::__nothrow_decay_copyable<Sender>)
    {
      return select_sender{*this, STDEXEC::__(), static_cast<Sender&&>(sndr)};
    }

    constexpr auto operator()() const noexcept
    {
      return STDEXEC::__closure(*this);
    }
  };

  template <std::size_t... Indices>
  inline constexpr select_t<Indices...> select{};
}  // namespace experimental::execution

namespace exec = experimental::execution;

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  template <std::size_t... Indices>
  struct __facade::__algorithm<exec::select_t<Indices...>> : exec::_select::_algo<Indices...>
  {};
}  // namespace STDEXEC

#include "../stdexec/__detail/__epilogue.hpp"
