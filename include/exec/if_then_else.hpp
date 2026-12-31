/*
 * Copyright (c) 2026 Archit Singh
 * Copyright (c) 2026 NVIDIA Corporation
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

#include "../stdexec/__detail/__completion_signatures_of.hpp"
#include "../stdexec/__detail/__concepts.hpp"
#include "../stdexec/__detail/__connect.hpp"
#include "../stdexec/__detail/__diagnostics.hpp"
#include "../stdexec/__detail/__env.hpp"
#include "../stdexec/__detail/__just.hpp"
#include "../stdexec/__detail/__memory.hpp"
#include "../stdexec/__detail/__meta.hpp"
#include "../stdexec/__detail/__receivers.hpp"
#include "../stdexec/__detail/__sender_adaptor_closure.hpp"
#include "../stdexec/__detail/__sender_concepts.hpp"
#include "../stdexec/__detail/__sender_facade.hpp"
#include "../stdexec/__detail/__senders.hpp"  // IWYU pragma: keep for __well_formed_sender
#include "../stdexec/__detail/__tuple.hpp"
#include "../stdexec/__detail/__type_traits.hpp"
#include "../stdexec/__detail/__utility.hpp"
#include "../stdexec/__detail/__variant.hpp"
#include "../stdexec/functional.hpp"

#include <exception>

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  struct if_then_else_t;

  namespace _branch
  {
    using namespace STDEXEC;

    struct _THE_PREDICATE_MUST_RETURN_BOOL_;

    // The key of the operation of the selected branch: the closure _Closure
    // applied to just(args...), where the decayed types of the args are _Args
    template <class _Closure, class... _Args>
    struct _branch_op
    {};

    template <class _Closure, class... _Args>
    using _branch_sender_t = __call_result_t<_Closure, __just_sender<_Args...>>;

    struct _algo;

    template <class _Sender, class _Receiver, class _Data = __decay_t<__data_of<_Sender>>>
    struct _state;

    template <class _Sender, class _Receiver, class _Pred, class _Then, class _Else>
    struct _state<_Sender, _Receiver, __tuple<_Pred, _Then, _Else>>
    {
      using _receiver_type = _Receiver;
      using _pred_t        = _Pred;
      using _then_t        = _Then;
      using _else_t        = _Else;

      // The results of the child's value completions, decayed
      using _args_lists_t = __value_types_t<
        __facade::__completions_of_t<_algo, __facade::__child<0>, _Sender, _Receiver>,
        __mtransform<__q1<__decay_t>>,
        __munique<>>;

      // Where the branches start: where the child completed (see __facade::__env2s)
      using _env2s_t = __facade::__env2s<set_value_t,
                                         __decay_t<__child_of<_Sender>>,
                                         __decay_t<env_of_t<_Receiver>>,
                                         _args_lists_t>;

      template <class _Key>
      using _receiver_t = __facade::__receiver_t<_algo, _Key, _state, _Sender, _Receiver>;

      using _child_t      = __facade::__nth_child_of_t<_Sender, 0>;
      using _child_rcvr_t = _receiver_t<__facade::__child<0>>;

      template <class _Closure, class _List>
      struct _op_for;

      template <class _Closure, class... _Args>
      struct _op_for<_Closure, __mlist<_Args...>>
      {
        using __t = connect_result_t<_branch_sender_t<_Closure, _Args...>,
                                     _receiver_t<_branch_op<_Closure, _Args...>>>;
      };

      template <class... _Lists>
      struct _ops_for
      {
        using __t = __variant<connect_result_t<_child_t, _child_rcvr_t>,
                              typename _op_for<_Then, _Lists>::__t...,
                              typename _op_for<_Else, _Lists>::__t...>;
      };

      // (A walk does not name the operations: see __facade::__lazy_state_ops_t.)
      struct _ops_lazy
      {
        using __t = __mapply_q<_ops_for, _args_lists_t>::__t;
      };

      using _ops_t =
        __facade::__lazy_state_ops_t<_Receiver, _ops_lazy, __variant<__facade::__walk_op>>;

      static constexpr bool __nothrow_v = __nothrow_decay_copyable<__data_of<_Sender>>
                                       && __nothrow_connectable<_child_t, _child_rcvr_t>;

      constexpr explicit _state(_Sender&& __sndr, _Receiver&& __rcvr) noexcept(__nothrow_v)
        : __rcvr_(static_cast<_Receiver&&>(__rcvr))
        , __data_(
            STDEXEC::__allocator_aware_forward(__facade::__get_data(static_cast<_Sender&&>(__sndr)),
                                               __rcvr_))
        , __env2s_(__facade::__get_child<0>(__sndr), STDEXEC::get_env(__rcvr_))
      {
        __facade::__emplace_state_op<_Receiver, 0>(__ops_,
                                                   STDEXEC::connect,
                                                   __facade::__get_child<0>(
                                                     static_cast<_Sender&&>(__sndr)),
                                                   _child_rcvr_t{this});
      }

      STDEXEC_IMMOVABLE(_state);

      _Receiver                    __rcvr_;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      __tuple<_Pred, _Then, _Else> __data_;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _env2s_t const               __env2s_;
      // The operation of the child, and then of the selected branch
      _ops_t __ops_{__no_init};
    };

    // if_then_else(sndr, pred, then, else): when the child completes with
    // values, pred is called with them (as const lvalues) and selects one of the
    // two closures. The closure is applied to just(values...), and the resulting
    // sender is connected and started. Its completions, and the child's other
    // completions, are the operation's.
    struct _algo : __facade::__forwarding_defaults
    {
      // Without an environment, it is not known whether connecting the
      // branches' senders can throw.
      template <class _Sender>
      static constexpr bool __depends_on_env = true;

      // The child is connected with the state, where the operation of the
      // selected branch replaces the child's.
      static constexpr bool __connects_children = false;

      // Customizations are found in the domain where the child completes with
      // values, which is where the predicate is called.
      using __dispatch_source =
        __facade::__via<__facade::__child<0>, set_value_t, __facade::__from_start>;

      template <class _Sender, class _Receiver>
      using __state_type = _state<_Sender, _Receiver>;

      using __facade::__forwarding_defaults::__env_for;
      using __facade::__forwarding_defaults::__get_env;

      // A branch starts where the child completed, and its environment says so.
      template <class _Closure, class... _Args, class _Sender, class _Env>
      static constexpr auto
      __env_for(_branch_op<_Closure, _Args...>, _Sender const & __sndr, _Env&& __env) noexcept
      {
        return __facade::__mk_env2_for_t<set_value_t, _Args...>()(__facade::__get_child<0>(__sndr),
                                                                  __env)
          .__join(__fwd_env(static_cast<_Env&&>(__env)));
      }

      template <class _Closure, class... _Args, class _State>
      static constexpr auto
      __get_env(_branch_op<_Closure, _Args...>, _State const & __state) noexcept
      {
        return __state.__env2s_.template __get<_Args...>().__join(
          __fwd_env(STDEXEC::get_env(__state.__rcvr_)));
      }

      template <class _Closure, class... _Args, class _Sender, class... _Env>
      static constexpr auto
      __nested_sender(_branch_op<_Closure, _Args...>, _Sender const &, _Env const &...) noexcept
        -> __mtype<_branch_sender_t<_Closure, _Args...>>
      {
        return {};
      }

      template <class _State, class _Children>
      static constexpr auto __start(_State& __state, _Children&) noexcept
      {
        return __facade::__start_nested<__facade::__child<0>>(__var::__get<0>(__state.__ops_));
      }

      template <class _State, class... _Args>
      static constexpr auto
      __complete(__facade::__child<0>, _State& __state, set_value_t, _Args&&... __args) noexcept
      {
        using _pred_t = _State::_pred_t;
        using _then_t = _State::_then_t;
        using _else_t = _State::_else_t;
        using _just_t = __just_sender<__decay_t<_Args>...>;

        if constexpr (!__decay_copyable<_Args...>)
        {
          return __facade::__decay_copy_error<if_then_else_t, _Args...>();
        }
        else if constexpr (!__invocable<_pred_t, __cref_t<_Args>...>)
        {
          return __facade::__type_error(
            __callable_error_t<if_then_else_t, _pred_t, __cref_t<_Args>...>());
        }
        else if constexpr (!__same_as<__invoke_result_t<_pred_t, __cref_t<_Args>...>, bool>)
        {
          return __facade::__type_error(__mexception<_WHAT_(_INVALID_ARGUMENT_),
                                                     _WHY_(_THE_PREDICATE_MUST_RETURN_BOOL_),
                                                     _WHERE_(_IN_ALGORITHM_, if_then_else_t),
                                                     _WITH_FUNCTION_(_pred_t),
                                                     _WITH_ARGUMENTS_(__cref_t<_Args>...)>());
        }
        else if constexpr (!__callable<_then_t, _just_t>)
        {
          return __facade::__type_error(__callable_error_t<if_then_else_t, _then_t, _just_t>());
        }
        else if constexpr (!__callable<_else_t, _just_t>)
        {
          return __facade::__type_error(__callable_error_t<if_then_else_t, _else_t, _just_t>());
        }
        else
        {
          using _then_key_t = _branch_op<_then_t, __decay_t<_Args>...>;
          using _else_key_t = _branch_op<_else_t, __decay_t<_Args>...>;
          using _started_t =
            __facade::__union_t<__facade::__effects<__facade::__starts<_then_key_t>>,
                                __facade::__effects<__facade::__starts<_else_key_t>>>;
          constexpr bool _nothrow = __nothrow_invocable<_pred_t, __cref_t<_Args>...>
                                 && __nothrow_decay_copyable<_Args...>
                                 && _nothrow_branch<_State, _then_t, __decay_t<_Args>...>
                                 && _nothrow_branch<_State, _else_t, __decay_t<_Args>...>;

          auto _start_selected = [&]() noexcept(_nothrow) -> _started_t
          {
            auto& [__pred, __then, __else] = __state.__data_;
            if (__invoke(static_cast<_pred_t&&>(__pred), static_cast<__cref_t<_Args>>(__args)...))
              return _start_branch<_then_key_t>(__state,
                                                static_cast<_then_t&&>(__then),
                                                static_cast<_Args&&>(__args)...);
            else
              return _start_branch<_else_key_t>(__state,
                                                static_cast<_else_t&&>(__else),
                                                static_cast<_Args&&>(__args)...);
          };

          if constexpr (_nothrow)
          {
            return _start_selected();
          }
          else
          {
            using _result_t =
              __facade::__union_t<_started_t, __facade::__effects<set_error_t(std::exception_ptr)>>;
            STDEXEC_TRY
            {
              return _result_t(_start_selected());
            }
            STDEXEC_CATCH_ALL
            {
              return _result_t(
                __facade::__send(__state.__rcvr_, set_error, std::current_exception()));
            }
          }
        }
      }

      // The child's other completions, and those of the branch, are the operation's.
      template <class _Key, class _State, class _Tag, class... _Args>
      static constexpr auto
      __complete(_Key, _State& __state, _Tag __tag, _Args&&... __args) noexcept
      {
        return __facade::__send(__state.__rcvr_, __tag, static_cast<_Args&&>(__args)...);
      }

     private:
      template <class _State, class _Closure, class... _Args>
      static constexpr bool _nothrow_branch =
        __nothrow_callable<_Closure, __just_sender<_Args...>>
        && __nothrow_connectable<
          _branch_sender_t<_Closure, _Args...>,
          typename _State::template _receiver_t<_branch_op<_Closure, _Args...>>>;

      // The branch's sender owns the child's results before connecting it destroys the
      // child's operation.
      template <class _Key, class _State, class _Closure, class... _Args>
      static constexpr auto _start_branch(_State& __state, _Closure&& __closure, _Args&&... __args)
      {
        auto&& __sndr = static_cast<_Closure&&>(__closure)(
          STDEXEC::just(static_cast<_Args&&>(__args)...));
        auto& __op = __facade::__emplace_state_op<typename _State::_receiver_type>(
          __state.__ops_,
          STDEXEC::connect,
          static_cast<decltype(__sndr)&&>(__sndr),
          typename _State::template _receiver_t<_Key>{&__state});
        return __facade::__start_nested<_Key>(__op);
      }
    };
  }  // namespace _branch

  template <class _Sender, class _Pred, class _Then, class _Else>
  struct if_then_else_sender
    : STDEXEC::__facade::__sender<if_then_else_t, STDEXEC::__tuple<_Pred, _Then, _Else>, _Sender>
  {};

  template <class _Sender, class _Pred, class _Then, class _Else>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE
    if_then_else_sender(if_then_else_t, STDEXEC::__tuple<_Pred, _Then, _Else>, _Sender)
      -> if_then_else_sender<_Sender, _Pred, _Then, _Else>;

  //! Inspect the predecessor's values once, then forward them into the selected
  //! adaptor. Domains can customize the operation by matching if_then_else_t.
  //!
  //! The predicate sees the values as const lvalues, and must return bool. The
  //! selected adaptor is applied to just(values...).
  struct if_then_else_t
  {
    using __sender_adaptor = void;

    template <STDEXEC::sender _Sender,
              class _Pred,
              STDEXEC::__sender_adaptor_closure _Then,
              STDEXEC::__sender_adaptor_closure _Else>
    constexpr auto operator()(_Sender&& __sndr, _Pred __pred, _Then __then, _Else __else) const
      -> STDEXEC::__well_formed_sender auto
    {
      return if_then_else_sender{
        if_then_else_t(),
        STDEXEC::__tuple{static_cast<_Pred&&>(__pred),
                         static_cast<_Then&&>(__then),
                         static_cast<_Else&&>(__else)},
        static_cast<_Sender&&>(__sndr)
      };
    }

    template <class _Pred,
              STDEXEC::__sender_adaptor_closure _Then,
              STDEXEC::__sender_adaptor_closure _Else>
    constexpr auto operator()(_Pred __pred, _Then __then, _Else __else) const
    {
      return STDEXEC::__closure(*this,
                                static_cast<_Pred&&>(__pred),
                                static_cast<_Then&&>(__then),
                                static_cast<_Else&&>(__else));
    }
  };

  inline constexpr if_then_else_t if_then_else{};
}  // namespace experimental::execution

namespace exec = experimental::execution;

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  template <>
  struct __facade::__algorithm<exec::if_then_else_t> : exec::_branch::_algo
  {};
}  // namespace STDEXEC

#include "../stdexec/__detail/__epilogue.hpp"
