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
  struct materialize_t;
  struct dematerialize_t;

  struct DEMATERIALIZE_EXPECTS_VALUE_COMPLETIONS_WHERE_THE_FIRST_VALUE_IS_A_COMPLETION_TAG;
  struct AN_ERROR_COMPLETION_REQUIRES_EXACTLY_ONE_ARGUMENT;
  struct A_STOPPED_COMPLETION_REQUIRES_EXACTLY_ZERO_ARGUMENTS;

  namespace _materialize
  {
    using namespace STDEXEC;

    // materialize(sndr): every completion of the child becomes a value completion whose first
    // value is the completion's tag. (The arguments are forwarded as they are received, so
    // references are preserved.)
    struct _algo : __facade::__defaults
    {
      template <class State, class Tag, class... Args>
      static constexpr auto
      __complete(__facade::__child<0>, State& state, Tag, Args&&... args) noexcept
      {
        return __facade::__send(state.__rcvr_, set_value, Tag(), static_cast<Args&&>(args)...);
      }
    };
  }  // namespace _materialize

  namespace _dematerialize
  {
    using namespace STDEXEC;

    // dematerialize(sndr): a value completion whose first value is a completion tag becomes
    // the completion that the tag names, with the rest of the values as its arguments. The
    // child's other completions are forwarded.
    struct _algo : __facade::__defaults
    {
      template <class State, class Tag, class... Args>
      static constexpr auto
      __complete(__facade::__child<0>, State& state, Tag, Args&&... args) noexcept
      {
        if constexpr (!__same_as<Tag, set_value_t>)
          return __facade::__send(state.__rcvr_, Tag(), static_cast<Args&&>(args)...);
        else
          return _algo::__demat(state, static_cast<Args&&>(args)...);
      }

     private:
      template <class State, class First = void, class... Rest>
      static constexpr auto __demat(State& state, First&&, Rest&&... rest) noexcept
      {
        using tag_t = __decay_t<First>;
        if constexpr (!__completion_tag<tag_t>)
        {
          return __facade::__type_error(
            __mexception<
              _WHAT_(_INVALID_ARGUMENT_),
              _WHY_(
                DEMATERIALIZE_EXPECTS_VALUE_COMPLETIONS_WHERE_THE_FIRST_VALUE_IS_A_COMPLETION_TAG),
              _WHERE_(_IN_ALGORITHM_, dematerialize_t),
              _WITH_ARGUMENTS_(First, Rest...)>());
        }
        else if constexpr (tag_t() == set_error && sizeof...(Rest) != 1)
        {
          return __facade::__type_error(
            __mexception<_WHAT_(_INVALID_ARGUMENT_),
                         _WHY_(AN_ERROR_COMPLETION_REQUIRES_EXACTLY_ONE_ARGUMENT),
                         _WHERE_(_IN_ALGORITHM_, dematerialize_t),
                         _WITH_ARGUMENTS_(Rest...)>());
        }
        else if constexpr (tag_t() == set_stopped && sizeof...(Rest) != 0)
        {
          return __facade::__type_error(
            __mexception<_WHAT_(_INVALID_ARGUMENT_),
                         _WHY_(A_STOPPED_COMPLETION_REQUIRES_EXACTLY_ZERO_ARGUMENTS),
                         _WHERE_(_IN_ALGORITHM_, dematerialize_t),
                         _WITH_ARGUMENTS_(Rest...)>());
        }
        else
        {
          return __facade::__send(state.__rcvr_, tag_t(), static_cast<Rest&&>(rest)...);
        }
      }

      // A value completion with no values: there is no tag
      template <class State>
      static constexpr auto __demat(State&) noexcept
      {
        return __facade::__type_error(
          __mexception<
            _WHAT_(_INVALID_ARGUMENT_),
            _WHY_(
              DEMATERIALIZE_EXPECTS_VALUE_COMPLETIONS_WHERE_THE_FIRST_VALUE_IS_A_COMPLETION_TAG),
            _WHERE_(_IN_ALGORITHM_, dematerialize_t),
            _WITH_ARGUMENTS_()>());
      }
    };
  }  // namespace _dematerialize

  template <class _Sender>
  struct materialize_sender : STDEXEC::__facade::__sender<materialize_t, STDEXEC::__, _Sender>
  {};

  template <class _Sender>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE
    materialize_sender(materialize_t, STDEXEC::__, _Sender) -> materialize_sender<_Sender>;

  struct materialize_t
  {
    template <STDEXEC::sender Sender>
    constexpr auto operator()(Sender&& sndr) const  //
      noexcept(STDEXEC::__nothrow_decay_copyable<Sender>)
    {
      return materialize_sender{materialize_t(), STDEXEC::__(), static_cast<Sender&&>(sndr)};
    }

    STDEXEC_ATTRIBUTE(always_inline)
    auto operator()() const noexcept
    {
      return STDEXEC::__closure(*this);
    }
  };

  inline constexpr materialize_t materialize{};

  template <class _Sender>
  struct dematerialize_sender : STDEXEC::__facade::__sender<dematerialize_t, STDEXEC::__, _Sender>
  {};

  template <class _Sender>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE
    dematerialize_sender(dematerialize_t, STDEXEC::__, _Sender) -> dematerialize_sender<_Sender>;

  struct dematerialize_t
  {
    template <STDEXEC::sender Sender>
    constexpr auto operator()(Sender&& sndr) const  //
      noexcept(STDEXEC::__nothrow_decay_copyable<Sender>)
    {
      return dematerialize_sender{dematerialize_t(), STDEXEC::__(), static_cast<Sender&&>(sndr)};
    }

    STDEXEC_ATTRIBUTE(always_inline)
    constexpr auto operator()() const noexcept
    {
      return STDEXEC::__closure(*this);
    }
  };

  inline constexpr dematerialize_t dematerialize{};
}  // namespace experimental::execution

namespace exec = experimental::execution;

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  template <>
  struct __facade::__algorithm<exec::materialize_t> : exec::_materialize::_algo
  {};

  template <>
  struct __facade::__algorithm<exec::dematerialize_t> : exec::_dematerialize::_algo
  {};
}  // namespace STDEXEC

#include "../stdexec/__detail/__epilogue.hpp"
