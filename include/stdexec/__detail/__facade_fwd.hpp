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
#  include "__concepts.hpp"
#  include "__meta.hpp"
#  include "__tuple.hpp"
#  include "__type_traits.hpp"

#  if !STDEXEC_USE_MODULES()
#    include <cstddef>
#  endif

#  include "__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  namespace __facade
  {
    ////////////////////////////////////////////////////////////////////////////////////////
    // The senders of facade algorithms (defined at the end of this file)

    // The facade algorithm that gives the senders with tag _Tag their behavior.
    // An algorithm specializes it for its tag:
    //
    //   template <>
    //   struct __facade::__algorithm<then_t> : __upon::__algo<then_t, set_value_t>
    //   {};
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Tag>
    struct __algorithm;

    // A sender of a facade algorithm: a tag, the algorithm's data, and its children
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Tag, class _Data, class... _Child>
    struct __sender;

    // A query that the attributes of a facade sender answer with the scheduler on which the
    // sender's completions with one signature happen: _Tag(_Ts...), once the arguments of
    // the completions are decayed. (get_completion_scheduler<_Tag> asks about all of the
    // sender's _Tag completions, which can happen on different schedulers.) It is asked as
    // attrs.query(__get_completion_scheduler_for_t<_Tag, _Ts...>(), env...), and it has no
    // answer unless those completions all get their scheduler from one place. See
    // __mk_env2_for_t, which asks it.
    template <class _Tag, class... _Ts>
    struct __get_completion_scheduler_for_t
    {};

    ////////////////////////////////////////////////////////////////////////////////////////
    // Access to the parts of a sender. The hooks that run at compile time and during
    // attribute queries are given the sender, as a __sender const &.

    // The sender's data, with the sender's value category
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Sender>
    STDEXEC_ATTRIBUTE(always_inline, host, device)
    constexpr auto __get_data(_Sender &&__sndr) noexcept -> decltype(auto)
    {
      return STDEXEC::__get<1>(static_cast<_Sender &&>(__sndr));
    }

    // The sender's _Idx-th child, with the sender's value category
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <std::size_t _Idx, class _Sender>
    STDEXEC_ATTRIBUTE(always_inline, host, device)
    constexpr auto __get_child(_Sender &&__sndr) noexcept -> decltype(auto)
    {
      return STDEXEC::__get<_Idx + 2>(static_cast<_Sender &&>(__sndr));
    }

    // The facade sender with the parts of __sndr (a facade sender) and the tag _Tag. A sender
    // that is lowered to another can be built as that sender with a tag of its own, which
    // makes it a sender that a domain can customize, and lowered by re-tagging it. (See
    // __transfer_when_all and __transfer_just.)
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Tag, class _Sender>
    constexpr auto __retagged(_Sender &&__sndr)
    {
      return STDEXEC::__apply(
        []<class _Data, class... _Child>(__ignore, _Data &&__data, _Child &&...__child)
        {
          return __sender{_Tag(),
                          static_cast<_Data &&>(__data),
                          static_cast<_Child &&>(__child)...};
        },
        static_cast<_Sender &&>(__sndr));
    }

    // The I-th child of a sender, with the sender's value category. (Read from the sender's
    // member __child_t, not by applying __m_at to its template arguments, a metaprogram that
    // adds several types to each use.)
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Sender, std::size_t _Idx>
    using __nth_child_of_t =
      __copy_cvref_t<_Sender, typename __decay_t<_Sender>::template __child_t<_Idx>>;

    // The data of a sender, with the sender's value category
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Sender>
    using __data_of_t = __copy_cvref_t<_Sender, typename __decay_t<_Sender>::__data_t>;

    // The number of children of a sender
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Sender>
    inline constexpr std::size_t __nbr_children_v = __mapply<__msize, __decay_t<_Sender>>::value
                                                  - 2;

    // The environment that the operation keyed by _Key sees, given the
    // environment of the receiver connected to the algorithm's sender. See
    // __defaults::__env_for.
    //
    // (An attribute query names the environment by its decayed type. Some environments
    // exist only by reference, and cannot be held by value: the environment of a type-erased
    // receiver is its interface. For them, the walk's environment is a const reference, as
    // the receiver's environment is.)
    template <class _Env>
    using __env_arg_t = __if_c<__nothrow_move_constructible<_Env>, _Env, _Env const &>;

    template <class _Algo, class _Key, class _Sender, class _Env>
    using __env_t = decltype(_Algo::__env_for(_Key(),
                                              __declval<__cref_t<_Sender>>(),
                                              __declval<__env_arg_t<_Env>>()));
  }  // namespace __facade
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
