/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Robert Leahy. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *
 * Licensed under the Apache License, Version 2.0 with LLVM Exceptions (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * https://llvm.org/LICENSE.txt
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "../stdexec/__detail/__atomic.hpp"
#include "../stdexec/__detail/__manual_lifetime.hpp"
#include "../stdexec/__detail/__sender_facade.hpp"
#include "../stdexec/__detail/__storage_for_completion_signatures.hpp"
#include "../stdexec/execution.hpp"

#include <cstdint>
#include <type_traits>
#include <utility>

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  struct stopped_by_t;

  namespace __stopped_by
  {
    using namespace STDEXEC;

    struct _STOP_FACTORY_MUST_BE_NOTHROW_INVOCABLE_;
    struct _STOP_FACTORY_MUST_RETURN_A_SENDER_;
    struct _STOP_SENDER_MUST_BE_NOTHROW_CONNECTABLE_;
    struct _STOP_SENDER_MUST_SEND_EXACTLY_A_NULLARY_VALUE_;
    struct _CLASSIFIER_MUST_BE_NOTHROW_INVOCABLE_FOR_EACH_COMPLETION_;

    struct __algo;

    struct __no_classifier
    {};

    // The data of a stopped_by sender. (Its members are not
    // [[no_unique_address]]: Clang 16 crashes generating the code that
    // aggregate-initializes it.)
    template <class _Factory, class _Classifier>
    struct __data
    {
      using __factory_t    = _Factory;
      using __classifier_t = _Classifier;

      _Factory    __factory_;
      _Classifier __classifier_;
    };

    // The keys of the nested operations: a stop request from the receiver,
    // and the operation of the sender that the stop factory returns for it
    struct __stop_request
    {};

    struct __stop_op
    {};

    // A sender known only by its completion, which says nothing about where
    // it completes. A stop request arrives on whatever thread requests stop.
    // Without an environment, the stop operation is not known either.
    struct __opaque_sender
    {
      using sender_concept        = sender_tag;
      using completion_signatures = STDEXEC::completion_signatures<set_value_t()>;
    };

    // Can stop be requested of an operation whose receiver is _Receiver?
    // Without an environment, the walk assumes so, so that the completions
    // that the sender declares then are those of any environment.
    template <class _Receiver>
    inline constexpr bool __stoppable_v = !unstoppable_token<stop_token_of_t<env_of_t<_Receiver>>>;

    template <>
    inline constexpr bool __stoppable_v<__facade::__no_env_receiver> = true;

    // The classifier says that a completion is to be sent as set_stopped_t().
    template <class _Classifier, class _Tag, class... _Args>
    concept __classifies = std::is_nothrow_invocable_r_v<bool,
                                                         _Classifier,
                                                         _Tag,
                                                         std::remove_reference_t<_Args> const &...>;

    // The completions that the operation stores: the child's, and
    // set_stopped_t() if there is a classifier
    template <class _Classifier, class _Completions>
    using __stored_sigs_t = std::conditional_t<
      __same_as<_Classifier, __no_classifier>,
      _Completions,
      __concat_completion_signatures_t<_Completions, completion_signatures<set_stopped_t()>>>;

    // (If the child does not type-check, the walk reports why. The state must
    // still be well-formed for it to get that far.)
    template <class _Completions>
    using __storage_t = storage_for_completion_signatures<
      std::conditional_t<__valid_completion_signatures<_Completions>,
                         _Completions,
                         completion_signatures<>>>;

    template <class _Sender, class _Receiver>
    using __child_rcvr_t =
      __facade::__receiver_t<__algo, __facade::__child<0>, void, _Sender, _Receiver>;

    // The operation of the stopped_by sender's child, as the stop factory
    // sees it in a walk. (It is connected to an archetype receiver.)
    template <class _Sender, class _Env>
    using __walk_child_op_t = connect_result_t<__facade::__nth_child_of_t<_Sender, 0>,
                                               __child_rcvr_t<_Sender, __receiver_archetype<_Env>>>;

    template <class _Sender>
    using __factory_of_t = __decay_t<__facade::__data_of_t<_Sender>>::__factory_t;

    template <class _Sender, class _Env>
    using __stop_sender_t =
      __invoke_result_t<__factory_of_t<_Sender>, __walk_child_op_t<_Sender, _Env>&>;

    // The stop callback, which passes the request to the algorithm
    template <class _State>
    struct __on_stop
    {
      void operator()() noexcept
      {
        (void) _State::__algo_t::__complete(__stop_request(), *__state_, set_value_t());
      }

      _State* __state_;
    };

    // The state of an operation whose receiver cannot be asked to stop: it
    // only runs the child. (The child is connected here, as it is in the
    // other state, below.)
    template <class _Sender, class _Receiver>
    struct __transparent_state
    {
      static constexpr bool __stoppable = false;

      using __child_t      = __facade::__nth_child_of_t<_Sender, 0>;
      using __child_rcvr_t = __facade::
        __receiver_t<__algo, __facade::__child<0>, __transparent_state, _Sender, _Receiver>;
      using __child_op_t =
        __facade::__state_op_t<_Receiver, connect_result_t, __child_t, __child_rcvr_t>;

      static constexpr bool __nothrow_v = __nothrow_connectable<__child_t, __child_rcvr_t>;

      constexpr explicit __transparent_state(_Sender&& __sndr, _Receiver&& __rcvr)
        noexcept(__nothrow_v)
        : __rcvr_(static_cast<_Receiver&&>(__rcvr))
        , __child_op_(__transparent_state::__connect_child(static_cast<_Sender&&>(__sndr), this))
      {}

      STDEXEC_IMMOVABLE(__transparent_state);

      _Receiver    __rcvr_;
      __child_op_t __child_op_;

     private:
      static constexpr auto __connect_child(_Sender&& __sndr, __transparent_state* __self)
        noexcept(__nothrow_v) -> __child_op_t
      {
        if constexpr (__facade::__walking_receiver<_Receiver>)
          return {};
        else
          return STDEXEC::connect(__facade::__get_child<0>(static_cast<_Sender&&>(__sndr)),
                                  __child_rcvr_t{__self});
      }
    };

    // The state of an operation whose receiver can be asked to stop. It counts
    // the participants that can complete the operation: start, the child, and
    // the stop operation while it runs. The last of them to finish sends the
    // child's stored completion. (When nothing else is running, the child sends
    // its completion without storing it.)
    template <class _Sender, class _Receiver>
    struct __state
    {
      static constexpr bool __stoppable = true;
      static constexpr bool __walking   = __facade::__walking_receiver<_Receiver>;
      static constexpr bool __no_env    = __same_as<_Receiver, __facade::__no_env_receiver>;

      using __algo_t       = __algo;
      using __data_t       = __decay_t<__facade::__data_of_t<_Sender>>;
      using __factory_t    = __data_t::__factory_t;
      using __classifier_t = __data_t::__classifier_t;
      using __child_t      = __facade::__nth_child_of_t<_Sender, 0>;
      using __child_rcvr_t =
        __facade::__receiver_t<__algo, __facade::__child<0>, __state, _Sender, _Receiver>;
      using __stop_rcvr_t = __facade::__receiver_t<__algo, __stop_op, __state, _Sender, _Receiver>;
      using __child_op_t =
        __facade::__state_op_t<_Receiver, connect_result_t, __child_t, __child_rcvr_t>;

      // (Named lazily, so that a walk does not name the operations.)
      struct __stop_op_lazy
      {
        using __t = connect_result_t<
          __invoke_result_t<__factory_t, connect_result_t<__child_t, __child_rcvr_t>&>,
          __stop_rcvr_t>;
      };

      using __stop_op_t =
        __facade::__lazy_state_ops_t<_Receiver, __stop_op_lazy, __facade::__walk_op>;
      using __stored_sigs_t = __stopped_by::__stored_sigs_t<
        __classifier_t,
        __facade::__completions_of_t<__algo, __facade::__child<0>, _Sender, _Receiver>>;
      using __storage_t = __stopped_by::__storage_t<__stored_sigs_t>;
      using __callback_t =
        stop_callback_for_t<stop_token_of_t<env_of_t<_Receiver>>, __on_stop<__state>>;

      static constexpr bool __nothrow_v = __nothrow_decay_copyable<__facade::__data_of_t<_Sender>>
                                       && __nothrow_connectable<__child_t, __child_rcvr_t>;

      constexpr explicit __state(_Sender&& __sndr, _Receiver&& __rcvr) noexcept(__nothrow_v)
        : __rcvr_(static_cast<_Receiver&&>(__rcvr))
        , __factory_(__facade::__get_data(static_cast<_Sender&&>(__sndr)).__factory_)
        , __classifier_(__facade::__get_data(static_cast<_Sender&&>(__sndr)).__classifier_)
        , __child_op_(__state::__connect_child(static_cast<_Sender&&>(__sndr), this))
      {}

      STDEXEC_IMMOVABLE(__state);

      void __register_callback() noexcept
      {
        __callback_.__construct(STDEXEC::get_stop_token(STDEXEC::get_env(__rcvr_)),
                                __on_stop<__state>{this});
        __has_callback_ = true;
      }

      void __deregister_callback() noexcept
      {
        __callback_.__destroy();
        __has_callback_ = false;
      }

      // Each participant publishes its work when it drops its reference, and
      // the last one acquires what the others published. (Not with a fence:
      // GCC's -fsanitize=thread does not support them.)
      auto __release_ref() noexcept -> bool
      {
        return __outstanding_.fetch_sub(1, __std::memory_order_acq_rel) == 1;
      }

      _Receiver                       __rcvr_;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      __factory_t                     __factory_;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      __classifier_t                  __classifier_;
      __manual_lifetime<__stop_op_t>  __stop_op_;
      __storage_t                     __storage_;
      __manual_lifetime<__callback_t> __callback_;
      __child_op_t                    __child_op_;
      // One reference for start, and one for the child. A stop request adds a
      // third for the stop operation, while it runs. (The byte-sized counter
      // and flag go last, where a compact child operation leaves room.)
      __std::atomic<std::uint8_t> __outstanding_{2};
      // Whether __callback_ holds a stop callback. Only the participant that
      // holds the last reference reads it.
      bool __has_callback_{false};

     private:
      static constexpr auto __connect_child(_Sender&& __sndr, __state* __self)
        noexcept(__nothrow_connectable<__child_t, __child_rcvr_t>) -> __child_op_t
      {
        if constexpr (__walking)
          return {};
        else
          return STDEXEC::connect(__facade::__get_child<0>(static_cast<_Sender&&>(__sndr)),
                                  __child_rcvr_t{__self});
      }
    };

    // stopped_by(sndr, factory[, classifier]): runs sndr. If the receiver
    // asks the operation to stop, the factory is called with sndr's operation,
    // and the sender it returns is connected and started: its job is to make
    // sndr's operation stop. The operation completes with sndr's completion
    // once both have finished. If there is a classifier, a completion for
    // which it returns true is sent as set_stopped_t(). If the receiver cannot
    // be asked to stop, stopped_by(sndr, ...) is sndr.
    struct __algo : __facade::__defaults
    {
      // The child is connected with the state, so that the stop factory can be
      // given its operation.
      static constexpr bool __connects_children = false;

      // (See __facade::__state_type_t.)
      template <class _Sender, class _Receiver>
      using __state_type = std::conditional_t<__stoppable_v<_Receiver>,
                                              __state<_Sender, _Receiver>,
                                              __transparent_state<_Sender, _Receiver>>;

      template <class _Sender, class _Receiver>
      static constexpr auto __get_state(_Sender&& __sndr, _Receiver __rcvr)
        noexcept(__state_type<_Sender, _Receiver>::__nothrow_v) -> __state_type<_Sender, _Receiver>
      {
        return __state_type<_Sender, _Receiver>(static_cast<_Sender&&>(__sndr),
                                                static_cast<_Receiver&&>(__rcvr));
      }

      // The stop request and the stop operation are known only by their
      // types: the request arrives from the stop callback, and the factory
      // makes the stop sender at run time.
      template <class _Sender, class... _Env>
      static constexpr auto
      __nested_sender(__stop_request, _Sender const &, _Env const &...) noexcept
        -> __mtype<__opaque_sender>
      {
        return {};
      }

      template <class _Sender>
      static constexpr auto
      __nested_sender(__stop_op, _Sender const &) noexcept -> __mtype<__opaque_sender>
      {
        return {};
      }

      template <class _Sender, class _Env>
      static constexpr auto __nested_sender(__stop_op, _Sender const &, _Env const &) noexcept
        -> __mtype<__stop_sender_t<_Sender, _Env>>
      {
        return {};
      }

      using __facade::__defaults::__nested_sender;

      template <class _State, class _Children>
      static constexpr auto __start(_State& __state, _Children&) noexcept
      {
        using __child_key_t = __facade::__child<0>;
        if constexpr (!_State::__stoppable)
        {
          return __facade::__start_nested<__child_key_t>(__state.__child_op_);
        }
        else if constexpr (!__completion_storage::__has_unique_normalized_completion_signatures<
                             typename _State::__stored_sigs_t>)
        {
          return __facade::__type_error(
            __mexception<_WHAT_(__completion_storage::__ambiguous_normalized_completion_signatures),
                         _WHERE_(_IN_ALGORITHM_, stopped_by_t),
                         _WITH_COMPLETION_SIGNATURES_(typename _State::__stored_sigs_t)>());
        }
        else if constexpr (!__completion_storage::__persistable_completion_signatures<
                             typename _State::__stored_sigs_t>::value)
        {
          return __facade::__type_error(
            __mexception<_WHAT_(__completion_storage::__non_persistable_completion_signature),
                         _WHERE_(_IN_ALGORITHM_, stopped_by_t),
                         _WITH_COMPLETION_SIGNATURES_(typename _State::__stored_sigs_t)>());
        }
        else
        {
          // The child is started before the stop callback is registered, so
          // that the stop factory is never given an operation that has not
          // started. The callback can run at once, if stop has been requested.
          using __result_t =
            __facade::__union_t<__facade::__effects<__facade::__starts<__child_key_t>,
                                                    __facade::__starts<__stop_request>>,
                                decltype(__algo::__complete_stored(__state))>;
          __result_t __result = __facade::__start_nested<__child_key_t>(__state.__child_op_);
          __state.__register_callback();
          if (__state.__release_ref()) [[unlikely]]
          {
            __result = __algo::__complete_stored(__state);
          }
          return __result;
        }
      }

      // A completion of the child
      template <class _State, class _Tag, class... _Args>
      static constexpr auto
      __complete(__facade::__child<0>, _State& __state, _Tag __tag, _Args&&... __args) noexcept
      {
        if constexpr (!_State::__stoppable)
        {
          return __facade::__send(__state.__rcvr_, __tag, static_cast<_Args&&>(__args)...);
        }
        else
        {
          using __classifier_t = _State::__classifier_t;
          using __stored_t     = decltype(__algo::__complete_stored(__state));
          using __result_t = __facade::__union_t<__facade::__effects<_Tag(_Args...)>, __stored_t>;
          constexpr bool __classify = !__same_as<__classifier_t, __no_classifier>
                                   && !__same_as<_Tag, set_stopped_t>;

          // (Without an environment, the classifier is not checked.)
          if constexpr (__classify && !_State::__no_env
                        && !__classifies<__classifier_t, _Tag, _Args...>)
          {
            return __facade::__type_error(
              __mexception<_WHAT_(_CLASSIFIER_MUST_BE_NOTHROW_INVOCABLE_FOR_EACH_COMPLETION_),
                           _WHERE_(_IN_ALGORITHM_, stopped_by_t),
                           _WITH_FUNCTION_(__classifier_t),
                           _WITH_ARGUMENTS_(_Tag, std::remove_reference_t<_Args> const &...)>());
          }
          else if constexpr (_State::__walking)
          {
            return __result_t();
          }
          else
          {
            if constexpr (__classify)
            {
              if (static_cast<bool>(__invoke(static_cast<__classifier_t&&>(__state.__classifier_),
                                             _Tag(),
                                             std::as_const(__args)...)))
              {
                __state.__storage_.arrive(set_stopped);
                return __result_t(__algo::__release(__state));
              }
            }

            // Usually, no stop has been requested. Then the stop callback is
            // retired, and, if it did not race with this, the completion is
            // sent without being stored.
            if (__state.__outstanding_.load(__std::memory_order_acquire) == 1) [[likely]]
            {
              __state.__deregister_callback();
              if (__state.__outstanding_.load(__std::memory_order_acquire) == 1) [[likely]]
              {
                return __result_t(
                  __facade::__send(__state.__rcvr_, __tag, static_cast<_Args&&>(__args)...));
              }
            }

            __state.__storage_.arrive(__tag, static_cast<_Args&&>(__args)...);
            return __result_t(__algo::__release(__state));
          }
        }
      }

      // The receiver asked the operation to stop (see __on_stop). Unless the
      // completion has been claimed, the stop factory is called with the
      // child's operation, and the sender it returns is started.
      template <class _State>
      static constexpr auto __complete(__stop_request, _State& __state, set_value_t) noexcept
      {
        using __started_t = __facade::__effects<__facade::__starts<__stop_op>>;
        using __factory_t = _State::__factory_t;
        if constexpr (_State::__no_env)
        {
          // Without an environment, the stop factory is not checked, and its
          // sender is not known (see __nested_sender).
          return __started_t();
        }
        else if constexpr (_State::__walking)
        {
          using __child_op_t =
            connect_result_t<typename _State::__child_t, typename _State::__child_rcvr_t>;
          using __stop_rcvr_t = _State::__stop_rcvr_t;
          if constexpr (!__nothrow_invocable<__factory_t, __child_op_t&>)
          {
            return __facade::__type_error(
              __mexception<_WHAT_(_STOP_FACTORY_MUST_BE_NOTHROW_INVOCABLE_),
                           _WHERE_(_IN_ALGORITHM_, stopped_by_t),
                           _WITH_FUNCTION_(__factory_t),
                           _WITH_ARGUMENTS_(__child_op_t&)>());
          }
          else if constexpr (!sender_in<__invoke_result_t<__factory_t, __child_op_t&>,
                                        env_of_t<__stop_rcvr_t>>)
          {
            return __facade::__type_error(
              __mexception<_WHAT_(_STOP_FACTORY_MUST_RETURN_A_SENDER_),
                           _WHERE_(_IN_ALGORITHM_, stopped_by_t),
                           _WITH_FUNCTION_(__factory_t),
                           _WITH_TYPE_<__invoke_result_t<__factory_t, __child_op_t&>>>());
          }
          else if constexpr (!__nothrow_connectable<__invoke_result_t<__factory_t, __child_op_t&>,
                                                    __stop_rcvr_t>)
          {
            return __facade::__type_error(
              __mexception<_WHAT_(_STOP_SENDER_MUST_BE_NOTHROW_CONNECTABLE_),
                           _WHERE_(_IN_ALGORITHM_, stopped_by_t),
                           _WITH_SENDER_<__invoke_result_t<__factory_t, __child_op_t&>>>());
          }
          else if constexpr (!__same_as<completion_signatures_of_t<
                                          __invoke_result_t<__factory_t, __child_op_t&>,
                                          env_of_t<__stop_rcvr_t>>,
                                        completion_signatures<set_value_t()>>)
          {
            return __facade::__type_error(
              __mexception<_WHAT_(_STOP_SENDER_MUST_SEND_EXACTLY_A_NULLARY_VALUE_),
                           _WHERE_(_IN_ALGORITHM_, stopped_by_t),
                           _WITH_SENDER_<__invoke_result_t<__factory_t, __child_op_t&>>>());
          }
          else
          {
            return __started_t();
          }
        }
        else
        {
          // If no participant is left, the completion has been claimed.
          // Destroying the callback synchronizes with this call, so it is
          // enough to return.
          return __facade::__when(__state.__outstanding_.fetch_add(1, __std::memory_order_relaxed)
                                    != 0,
                                  [&]() noexcept
                                  {
                                    auto& __op = __state.__stop_op_.__construct_from(
                                      STDEXEC::connect,
                                      __invoke(static_cast<__factory_t&&>(__state.__factory_),
                                               __state.__child_op_),
                                      typename _State::__stop_rcvr_t{&__state});
                                    return __facade::__start_nested<__stop_op>(__op);
                                  });
        }
      }

      // The stop operation finished.
      template <class _State>
      static constexpr auto __complete(__stop_op, _State& __state, set_value_t) noexcept
      {
        __state.__stop_op_.__destroy();
        return __algo::__release(__state);
      }

     private:
      // Drops a participant's reference. The last one sends the stored
      // completion.
      template <class _State>
      static constexpr auto __release(_State& __state) noexcept
      {
        return __facade::__when(__state.__release_ref(),
                                [&]() noexcept { return __algo::__complete_stored(__state); });
      }

      // The participant with the last reference (which has acquired what the
      // others published: see __release_ref) sends the stored completion.
      template <class _State>
      static constexpr auto __complete_stored(_State& __state) noexcept
      {
        if (__state.__has_callback_)
        {
          __state.__deregister_callback();
        }

        if constexpr (__same_as<typename _State::__storage_t,
                                storage_for_completion_signatures<completion_signatures<>>>)
        {
          return __facade::__effects<>();
        }
        else
        {
          return __facade::__visit(__state.__storage_.__get_variant(),
                                   [&]<class _Stored>(_Stored& __stored) noexcept
                                   {
                                     return STDEXEC::__apply(
                                       [&](auto&&... __args) noexcept
                                       {
                                         return __facade::__send(__state.__rcvr_,
                                                                 _Stored::tag(),
                                                                 static_cast<decltype(__args)&&>(
                                                                   __args)...);
                                       },
                                       static_cast<_Stored&&>(__stored).__forward_arguments());
                                   });
        }
      }
    };
  }  // namespace __stopped_by

  struct stopped_by_t
  {
    template <STDEXEC::sender          _Sender,
              STDEXEC::__movable_value _Factory,
              STDEXEC::__movable_value _Classifier>
    [[nodiscard]]
    constexpr auto
    operator()(_Sender&& __sndr, _Factory&& __factory, _Classifier&& __classifier) const
      noexcept(STDEXEC::__nothrow_decay_copyable<_Sender, _Factory, _Classifier>)
        -> STDEXEC::__well_formed_sender auto
    {
      using __data_t =
        __stopped_by::__data<STDEXEC::__decay_t<_Factory>, STDEXEC::__decay_t<_Classifier>>;
      return STDEXEC::__facade::__sender{
        stopped_by_t(),
        __data_t{static_cast<_Factory&&>(__factory), static_cast<_Classifier&&>(__classifier)},
        static_cast<_Sender&&>(__sndr)
      };
    }

    template <STDEXEC::sender _Sender, STDEXEC::__movable_value _Factory>
    [[nodiscard]]
    constexpr auto operator()(_Sender&& __sndr, _Factory&& __factory) const
      noexcept(STDEXEC::__nothrow_decay_copyable<_Sender, _Factory>)
        -> STDEXEC::__well_formed_sender auto
    {
      return (*this)(static_cast<_Sender&&>(__sndr),
                     static_cast<_Factory&&>(__factory),
                     __stopped_by::__no_classifier{});
    }

    template <STDEXEC::__movable_value _Factory>
    [[nodiscard]]
    constexpr auto
    operator()(_Factory&& __factory) const noexcept(STDEXEC::__nothrow_decay_copyable<_Factory>)
    {
      return STDEXEC::__closure(*this, static_cast<_Factory&&>(__factory));
    }

    template <STDEXEC::__movable_value _Factory, STDEXEC::__movable_value _Classifier>
      requires(!STDEXEC::sender<std::remove_cvref_t<_Factory>>)
    [[nodiscard]]
    constexpr auto operator()(_Factory&& __factory, _Classifier&& __classifier) const
      noexcept(STDEXEC::__nothrow_decay_copyable<_Factory, _Classifier>)
    {
      return STDEXEC::__closure(*this,
                                static_cast<_Factory&&>(__factory),
                                static_cast<_Classifier&&>(__classifier));
    }
  };

  inline constexpr stopped_by_t stopped_by{};
}  // namespace experimental::execution

namespace exec = experimental::execution;

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  template <>
  struct __facade::__algorithm<exec::stopped_by_t> : exec::__stopped_by::__algo
  {};
}  // namespace STDEXEC

#include "../stdexec/__detail/__epilogue.hpp"
