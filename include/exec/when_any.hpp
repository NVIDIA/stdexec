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

#include "../stdexec/__detail/__storage.hpp"
#include "../stdexec/execution.hpp"
#include "../stdexec/stop_token.hpp"
#include "stoppable_base.hpp"

#include <exception>

#include "../stdexec/__detail/__prologue.hpp"

STDEXEC_PRAGMA_PUSH()
STDEXEC_PRAGMA_IGNORE_GNU("-Wmissing-braces")

namespace experimental::execution
{
  struct when_any_t;

  namespace __when_any
  {
    using namespace STDEXEC;

    struct __algo;

    // The storage for the result of the child that completes first. It is computed from the
    // children's *undecayed* completions: whether storing a result can throw (and so needs an
    // exception_ptr alternative) depends on the actual argument types, e.g., copying an lvalue
    // reference can be nothrow where moving the decayed value is not.
    template <class _Sender, class _Receiver, class _Indices>
    struct __storage_of;

    template <class _Sender, class _Receiver, std::size_t... _Is>
    struct __storage_of<_Sender, _Receiver, __indices<_Is...>>
    {
      using __t = __mapply_q<
        __results_storage,
        __concat_completion_signatures_t<
          STDEXEC::completion_signatures<set_stopped_t()>,
          __facade::__completions_of_t<__algo, __facade::__child<_Is>, _Sender, _Receiver>...>>;
    };

    template <class _Sender, class _Receiver>
    using __storage_t =
      __storage_of<_Sender, _Receiver, __make_indices<__nbr_children_of<_Sender>>>::__t;

    // when_any's operation state. (Its type does not name when_any's sender, so that the
    // types of the children's operations, which name it through their receivers, do not grow
    // with the square of the sender's size.) Forwards stop requests on the receiver's token to
    // __stop_source_.
    template <class _Receiver, class _ResultVariant>
    struct __state
      : stoppable_base_for_t<stop_token_of_t<env_of_t<_Receiver>&>,
                             __state<_Receiver, _ResultVariant>>
    {
      explicit __state(_Receiver&& __rcvr, std::size_t __n_senders) noexcept
        : __count_{__n_senders}
        , __rcvr_{static_cast<_Receiver&&>(__rcvr)}
      {}

      STDEXEC_IMMOVABLE(__state);

      void on_stop_requested() noexcept
      {
        __stop_source_.request_stop();
      }

      constexpr void __register_stop_callback() noexcept
      {
        this->register_stoppable(get_stop_token(STDEXEC::get_env(__rcvr_)));
      }

      constexpr void __deregister_stop_callback() noexcept
      {
        this->deregister_stoppable();
      }

      inplace_stop_source __stop_source_{};

      // If this hits true, we store the result
      __std::atomic<bool> __emplaced_{false};
      // If this hits zero, we forward any result to the receiver
      __std::atomic<std::size_t> __count_{};

      _Receiver      __rcvr_;
      _ResultVariant __result_;
    };

    // when_any(sndrs...): the children run concurrently, and see a stop token that the first
    // one to complete (with any completion) triggers. The last one to complete completes the
    // operation with the result of the first, or with stopped if the receiver has asked it to
    // stop.
    struct __algo : __facade::__defaults
    {
      // The children see when_any's stop token.
      template <std::size_t _Idx, class _Sender, class _Env>
      STDEXEC_ATTRIBUTE(host, device)
      static constexpr auto __env_for(__facade::__child<_Idx>,
                                      _Sender const &,
                                      _Env&& __env) noexcept -> decltype(auto)
      {
        return __env::__join(prop{get_stop_token, inplace_stop_token{}},
                             static_cast<_Env&&>(__env));
      }

      template <std::size_t _Idx, class _State>
      STDEXEC_ATTRIBUTE(host, device)
      static constexpr auto __get_env(__facade::__child<_Idx>, _State const & __state) noexcept
        -> decltype(auto)
      {
        return __env::__join(prop{get_stop_token, __state.__stop_source_.get_token()},
                             STDEXEC::get_env(__state.__rcvr_));
      }

      template <class _Sender, class _Receiver>
      STDEXEC_ATTRIBUTE(host, device)
      static constexpr auto __get_state(_Sender&&, _Receiver __rcvr) noexcept
        -> __state<_Receiver, __storage_t<_Sender, _Receiver>>
      {
        return __state<_Receiver, __storage_t<_Sender, _Receiver>>(static_cast<_Receiver&&>(__rcvr),
                                                                   __nbr_children_of<_Sender>);
      }

      // Only forward the request to the children. The callback can still be running on
      // another thread after the last child has arrived, so it must not arrive itself.
      template <class _State, class _Children>
      STDEXEC_ATTRIBUTE(host, device)
      static constexpr auto __start(_State& __state, _Children& __children) noexcept
      {
        __state.__register_stop_callback();
        return __facade::__choose(
          __state.__stop_source_.stop_requested(),
          [&]() noexcept { return __facade::__send(__state.__rcvr_, set_stopped); },
          [&]() noexcept { return __children.__start_all(); });
      }

      // A child completed. The first to do so saves its result and stops the others. This
      // relies on each child completing at most once.
      template <std::size_t _Idx, class _State, class _Tag, class... _Args>
      STDEXEC_ATTRIBUTE(host, device)
      static constexpr auto __complete(__facade::__child<_Idx>,
                                       _State& __state,
                                       _Tag,
                                       _Args&&... __args) noexcept
      {
        if constexpr (!__decay_copyable<_Args...>)
        {
          return __facade::__decay_copy_error<when_any_t, _Args...>();
        }
        else
        {
          __algo::__save(__state, _Tag(), static_cast<_Args&&>(__args)...);
          return __algo::__arrive(__state);
        }
      }

     private:
      template <class _State, class _Tag, class... _Args>
      STDEXEC_ATTRIBUTE(host, device)
      static constexpr void __save(_State& __state, _Tag, _Args&&... __args) noexcept
      {
        using __error_t  = __tuple<set_error_t, std::exception_ptr>;
        using __result_t = __decayed_tuple<_Tag, _Args...>;
        bool __expect    = false;
        if (__state.__emplaced_.compare_exchange_strong(__expect,
                                                        true,
                                                        __std::memory_order_relaxed,
                                                        __std::memory_order_relaxed))
        {
          STDEXEC_TRY
          {
            // This emplacement can happen only once
            __state.__result_.template emplace<__result_t>(_Tag{}, static_cast<_Args&&>(__args)...);
          }
          STDEXEC_CATCH_ALL
          {
            if constexpr (__nothrow_decay_copyable<_Args...>)
              __std::unreachable();
            else
              __state.__result_.template emplace<__error_t>(set_error_t{},
                                                            std::current_exception());
          }

          // stop pending operations
          __state.__stop_source_.request_stop();
        }
      }

      // The last child to arrive completes the operation. This makes the emplacement of the
      // result visible: __count_ goes from one to zero.
      template <class _State>
      STDEXEC_ATTRIBUTE(host, device)
      static constexpr auto __arrive(_State& __state) noexcept
      {
        return __facade::__when(
          __state.__count_.fetch_sub(1, __std::memory_order_acq_rel) == 1,
          [&]() noexcept
          {
            __state.__deregister_stop_callback();
            return __facade::__choose(
              get_stop_token(STDEXEC::get_env(__state.__rcvr_)).stop_requested(),
              [&]() noexcept { return __facade::__send(__state.__rcvr_, set_stopped); },
              [&]() noexcept { return __algo::__send_result(__state); });
          });
      }

      template <class _State>
      STDEXEC_ATTRIBUTE(host, device)
      static constexpr auto __send_result(_State& __state) noexcept
      {
        return __facade::__visit(
          __state.__result_,
          [&]<class _Alt>(_Alt& __alt) noexcept
          {
            return STDEXEC::__apply(
              [&]<class _Tag, class... _Ts>(_Tag, _Ts&... __ts) noexcept
              { return __facade::__send(__state.__rcvr_, _Tag(), static_cast<_Ts&&>(__ts)...); },
              __alt);
          });
      }
    };
  }  // namespace __when_any

  template <class... _Senders>
  struct when_any_sender : STDEXEC::__facade::__sender<when_any_t, STDEXEC::__, _Senders...>
  {};

  template <class... _Senders>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE
  when_any_sender(when_any_t, STDEXEC::__, _Senders...) -> when_any_sender<_Senders...>;

  struct when_any_t
  {
    auto operator()() const noexcept = delete;

    template <STDEXEC::sender... _CvSenders>
    constexpr auto operator()(_CvSenders&&... __sndrs) const
      noexcept(STDEXEC::__nothrow_decay_copyable<_CvSenders...>)
    {
      return when_any_sender{when_any_t(), STDEXEC::__(), static_cast<_CvSenders&&>(__sndrs)...};
    }
  };

  inline constexpr auto when_any = when_any_t();
}  // namespace experimental::execution

namespace exec = experimental::execution;

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  template <>
  struct __facade::__algorithm<exec::when_any_t> : exec::__when_any::__algo
  {};
}  // namespace STDEXEC

STDEXEC_PRAGMA_POP()

#include "../stdexec/__detail/__epilogue.hpp"
