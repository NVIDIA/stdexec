/*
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

#include "__config.hpp"

#if STDEXEC_USE_MODULES() && !defined(STDEXEC_IN_MODULE_PURVIEW)

import stdexec;

#else

#  include "__execution_fwd.hpp"

// include these after __execution_fwd.hpp
#  include "../functional.hpp"
#  include "__concepts.hpp"
#  include "__diagnostics.hpp"
#  include "__meta.hpp"
#  include "__operation_states.hpp"
#  include "__partition_completion_signatures.hpp"
#  include "__receivers.hpp"
#  include "__tuple.hpp"
#  include "__type_traits.hpp"
#  include "__typeinfo.hpp"
#  include "__utility.hpp"
#  include "__variant.hpp"

#  if !STDEXEC_USE_MODULES()
#    include <cstddef>
#    include <exception>
#  endif

#  include "__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  namespace __facade
  {
    ////////////////////////////////////////////////////////////////////////////////////////
    // The type that a hook names: the type itself, or the type in an __mtype, which is how
    // a hook names a type that it cannot give as a value
    template <class _Ty>
    struct __unwrap_type
    {
      using __t = _Ty;
    };

    template <class _Ty>
    struct __unwrap_type<__mtype<_Ty>>
    {
      using __t = _Ty;
    };

    ////////////////////////////////////////////////////////////////////////////////////////
    // 1. Effects
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Key>
    struct __starts
    {};

    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class... _Items>
    struct __effects
    {
      __effects() = default;

      // A token for fewer effects converts to a token for more effects, so a control-flow
      // path that does less can return into a superset. Paths that do nothing return
      // `__effects<>{}`.
#  if STDEXEC_NVHPC()
      // (nvc++ skips a call that returns a token if the token is converted without being
      // read, and so loses the call's effects. This conversion reads it.)
      template <class... _Others>
        requires(__one_of<_Others, _Items...> && ...)
      constexpr __effects(__effects<_Others...> __other) noexcept
        : __nvhpc_read_(__other.__nvhpc_read_)
      {}

      bool __nvhpc_read_ = false;
#  else
      template <class... _Others>
        requires(__one_of<_Others, _Items...> && ...)
      constexpr __effects(__effects<_Others...>) noexcept
      {}
#  endif
    };

    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class... _Tokens>
    using __union_t = __mcall<__mconcat<__munique<__q<__effects>>>, _Tokens...>;

    // A handler that finds its inputs ill-typed returns a token holding an __mexception
    // that describes the problem. The walk raises it (see part 4 above).
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Error>
      requires __merror<_Error>
    [[nodiscard]]
    constexpr auto __type_error(_Error) noexcept -> __effects<_Error>
    {
      return {};
    }

    ////////////////////////////////////////////////////////////////////////////////////////
    // 2. Completing. __send is the only way an algorithm completes: it sends a completion to
    // the algorithm's receiver, and returns the token that records the completion.
    // (__send_tuple sends the elements of a tuple.) __start_nested is the only way it starts
    // a child or nested operation. (Call these with qualified names, so that
    // argument-dependent lookup does not look in the receiver's namespaces.)
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Receiver, class _Tag, class... _As>
    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    constexpr auto __send(_Receiver &__rcvr, _Tag, _As &&...__as) noexcept
      -> __effects<_Tag(_As...)>
    {
      _Tag()(static_cast<_Receiver &&>(__rcvr), static_cast<_As &&>(__as)...);
      return {};
    }

    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Key, class _OpState>
    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    constexpr auto __start_nested(_OpState &__op) noexcept -> __effects<__starts<_Key>>
    {
      STDEXEC::start(__op);
      return {};
    }

    // Sends its arguments as the arguments of a completion (for __send_tuple)
    struct __send_fn
    {
      template <class _Receiver, class _Tag, class... _As>
      STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
      constexpr auto operator()(_Receiver &__rcvr, _Tag, _As &&...__as) const noexcept  //
        -> __effects<_Tag(_As...)>
      {
        return __facade::__send(__rcvr, _Tag(), static_cast<_As &&>(__as)...);
      }
    };

    // Sends the elements of a tuple (an STDEXEC::__tuple) as the arguments of a completion,
    // as __send(__rcvr, _Tag(), __elements...) would
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Receiver, class _Tag, class _Tuple>
    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    constexpr auto __send_tuple(_Receiver &__rcvr, _Tag, _Tuple &&__tupl) noexcept
      -> __apply_result_t<__send_fn, _Tuple, _Receiver &, _Tag>
    {
      return STDEXEC::__apply(__send_fn(), static_cast<_Tuple &&>(__tupl), __rcvr, _Tag());
    }

    ////////////////////////////////////////////////////////////////////////////////////////
    // 3. Combinators for control flow whose paths complete differently
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Then, class _Else>
    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto __choose(bool __cond, _Then __then_fn, _Else __else_fn) noexcept
      -> __union_t<__call_result_t<_Then &>, __call_result_t<_Else &>>
    {
      if (__cond)
        return __then_fn();
      else
        return __else_fn();
    }

    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Then>
    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto __when(bool __cond, _Then __then_fn) noexcept -> __call_result_t<_Then &>
    {
      if (__cond)
        return __then_fn();
      else
        return {};
    }

    // Visits a variant that holds a value.
    //
    // (The result type is a template parameter so that it is not an expression in the
    // signature, which nvc++ cannot mangle into the name of the lambda below.)
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Fn,
              class... _Ts,
              class _Result = __union_t<__effects<>, __call_result_t<_Fn &, _Ts &>...>>
    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto __visit(__variant<_Ts...> &__var, _Fn __fn) noexcept -> _Result
    {
      if constexpr (sizeof...(_Ts) == 0)
      {
        return _Result();
      }
      else
      {
        return STDEXEC::__visit([&]<class _Alt>(_Alt &__alt) noexcept -> _Result
                                { return __fn(__alt); },
                                __var);
      }
    }

    // The token of sending the result of __fn(__args...) as a value, and the
    // exception as an error if the invocation can throw
    template <class _Fn, class... _Args>
    consteval auto __set_value_from_token() noexcept
    {
      using __value_t = __effects<__single_value_sig_t<__invoke_result_t<_Fn, _Args...>>>;
      if constexpr (__nothrow_invocable<_Fn, _Args...>)
        return __value_t();
      else
        return __union_t<__value_t, __effects<set_error_t(std::exception_ptr)>>();
    }

    // The type error that algorithms report when a completion's arguments, which they must
    // store, cannot be decay-copied
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _AlgoTag, class... _Args>
    [[nodiscard]]
    consteval auto __decay_copy_error() noexcept
    {
      // The first argument that cannot be decay-copied
      using __arg_t =
        __mcall<__mfind_if<__mcompose_q<__mnot, __decay_copyable_t>, __q<__mfront>>, _Args...>;
      return __facade::__type_error(__mexception<_WHAT_(_TYPE_IS_NOT_DECAY_COPYABLE_),
                                                 _WHERE_(_IN_ALGORITHM_, _AlgoTag),
                                                 _WITH_TYPE_<__arg_t>>());
    }

    // Invokes __fn(__args...) and sends the result as a value. If the invocation can
    // throw, sends the exception as an error. If __fn cannot be invoked with __args,
    // reports a type error on behalf of the algorithm _AlgoTag.
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _AlgoTag, class _Receiver, class _Fn, class... _Args>
    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto __set_value_from(_Receiver &__rcvr, _Fn &&__fn, _Args &&...__args) noexcept
    {
      if constexpr (!__invocable<_Fn, _Args...>)
      {
        return __facade::__type_error(__callable_error_t<_AlgoTag, __decay_t<_Fn>, _Args...>());
      }
      else
      {
        STDEXEC::__set_value_from(static_cast<_Receiver &&>(__rcvr),
                                  static_cast<_Fn &&>(__fn),
                                  static_cast<_Args &&>(__args)...);
        return __facade::__set_value_from_token<_Fn, _Args...>();
      }
    }

    ////////////////////////////////////////////////////////////////////////////////////////
    // 4. Provenance
    STDEXEC_MODULE_EXPORT_AUTHORING
    struct __from_start
    {};  // synchronously within start()

    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Key, class _Tag, class _Src>
    struct __via
    {};  // within nested op _Key's _Tag completion; _Key was started from _Src

    STDEXEC_MODULE_EXPORT_AUTHORING
    template <std::size_t _Idx>
    struct __child
    {};  // the key of the _Idx-th child sender

    // (Not __event, which is a keyword of MSVC.)
    template <class _Sig, class _Src>
    struct __walk_event
    {};
  }  // namespace __facade
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
