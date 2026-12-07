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

#include "../../stdexec/concepts.hpp"
#include "../../stdexec/execution.hpp"
#include "../sender_for.hpp"
#include "../sequence_senders.hpp"

#include "stdexec/__detail/__diagnostics.hpp"
#include "stdexec/__detail/__meta.hpp"

#include "../../stdexec/__detail/__prologue.hpp"

STDEXEC_PRAGMA_PUSH()
STDEXEC_PRAGMA_IGNORE_EDG(not_used_in_template_function_params)

namespace experimental::execution
{
  template <class _Transform>
  struct _TRANSFORM_EACH_ADAPTOR_INVOCATION_FAILED_;

  template <class _Transform>
  struct _TRANSFORM_EACH_ITEM_TYPES_OF_THE_CHILD_ARE_INVALID_;

  template <class _Transform>
  struct _TRANSFORM_EACH_ITEM_TYPES_CALCULATION_FAILED_;

  template <class _Closure>
  struct _WITH_ADAPTOR_;

  struct _WITH_ITEM_SENDER_
  {};

  namespace __transform_each
  {
    using namespace STDEXEC;

    // The item sender wrapped by a per-item result. With constexpr exceptions a
    // failure is thrown when the result is evaluated, but its placeholder type
    // must still type-check in the reducer, so anything that is not an
    // `__mtype` maps to itself.
    template <class _Result>
    struct __item_sender_of
    {
      using __t = _Result;
    };

    template <class _ItemSender>
    struct __item_sender_of<__mtype<_ItemSender>>
    {
      using __t = _ItemSender;
    };

    // transform_each(sequence, adaptor): the items of the sequence, transformed by the adaptor.
    // It is a sequence sender even when the sequence is a plain sender (whose only item is
    // itself), and it can only be subscribed: connecting it would not apply the adaptor.
    struct __algo : __facade::__defaults
    {
      template <class>
      using __item_source = __facade::__child<0>;

      static constexpr bool __always_sequence  = true;
      static constexpr bool __supports_connect = false;

      // Subscribes the sequence like exec::subscribe, which adapts a sender that is not a
      // sequence sender.
      template <class _Key, class _State, class _Sequence, class _Receiver>
      static constexpr auto __subscribe(_Key, _State&, _Sequence&& __sequence, _Receiver __rcvr)
        noexcept(__nothrow_subscribable<_Sequence, _Receiver>)
          -> subscribe_result_t<_Sequence, _Receiver>
      {
        return exec::subscribe(static_cast<_Sequence&&>(__sequence),
                               static_cast<_Receiver&&>(__rcvr));
      }

      // Applies the adaptor to the item, and sends the result.
      template <class _Key, class _State, class _Rcvr, class _Item>
      static constexpr auto __next(_Key, _State& __state, _Rcvr& __rcvr, _Item&& __item) noexcept(
        __nothrow_callable<set_next_t, _Rcvr&, __call_result_t<decltype((__state.__data_)), _Item>>
        && __nothrow_callable<decltype((__state.__data_)), _Item>)
        -> next_sender_of_t<_Rcvr, __call_result_t<decltype((__state.__data_)), _Item>>
      {
        return exec::set_next(__rcvr, __state.__data_(static_cast<_Item&&>(__item)));
      }

      // The attributes of the sequence
      template <class _Sender>
      static constexpr auto __get_attrs(_Sender const & __sndr) noexcept -> decltype(auto)
      {
        return STDEXEC::get_env(__facade::__get_child<0>(__sndr));
      }

      template <class _Sender, class... _Env>
      static consteval auto __get_completion_signatures()
      {
        return exec::__sequence_completion_signatures_of<__facade::__nth_child_of_t<_Sender, 0>,
                                                         _Env...>();
      }

      static consteval auto __collect_item_types()
      {
        // Each argument is either an `__mtype<_ItemSender>` or an error (the
        // adaptor could not be applied to that item sender).
        return []<class... _Results>(_Results...)
        {
          return STDEXEC::__mcall<STDEXEC::__mtry<STDEXEC::__munique<STDEXEC::__qq<item_types>>>,
                                  typename __item_sender_of<_Results>::__t...>();
        };
      }

      // The items are the results of applying the adaptor to the sequence's.
      template <class _Self, class... _Env>
      static consteval auto __get_item_types()
      {
        using __closure_t  = __decay_t<__facade::__data_of_t<_Self>>&;
        using __child_t    = __facade::__nth_child_of_t<_Self, 0>;
        auto __child_items = exec::get_item_types<__child_t, _Env...>();

        if constexpr (STDEXEC::__merror<decltype(__child_items)>)
        {
          return exec::__invalid_item_types(__child_items);
        }
        else
        {
          return __child_items.__transform(
            []<class _ItemSender>()
            {
              if constexpr (!__callable<__closure_t, _ItemSender>)
              {
                return exec::__invalid_item_types<_TRANSFORM_EACH_ADAPTOR_INVOCATION_FAILED_<_Self>,
                                                  _WITH_SEQUENCE_<__child_t>,
                                                  __fn_t<_WITH_ENVIRONMENT_, _Env>...,
                                                  _WITH_ADAPTOR_<__facade::__data_of_t<_Self>>,
                                                  _WITH_ITEM_SENDER_(_ItemSender)>();
              }
              else
              {
                return STDEXEC::__mtype<__call_result_t<__closure_t, _ItemSender>>();
              }
            },
            __collect_item_types());
        }
      }
    };

    struct transform_each_t;

    template <class _Adaptor, class _Sequence>
    struct transform_each_sender
      : STDEXEC::__facade::__sender<transform_each_t, _Adaptor, _Sequence>
    {};

    template <class _Adaptor, class _Sequence>
    STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE transform_each_sender(transform_each_t, _Adaptor, _Sequence)
      -> transform_each_sender<_Adaptor, _Sequence>;

    struct transform_each_t
    {
      template <sender _Sequence, __sender_adaptor_closure _Adaptor>
      auto operator()(_Sequence&& __sndr, _Adaptor&& __adaptor) const
        noexcept(__nothrow_decay_copyable<_Sequence, _Adaptor>)  //
        -> __well_formed_sequence_sender auto
      {
        return transform_each_sender{transform_each_t(),
                                     static_cast<_Adaptor&&>(__adaptor),
                                     static_cast<_Sequence&&>(__sndr)};
      }

      template <class _Adaptor>
      STDEXEC_ATTRIBUTE(always_inline)
      constexpr auto
      operator()(_Adaptor&& __adaptor) const noexcept(__nothrow_decay_copyable<_Adaptor>)
      {
        return __closure(*this, static_cast<_Adaptor&&>(__adaptor));
      }
    };
  }  // namespace __transform_each

  using __transform_each::transform_each_t;
  inline constexpr transform_each_t transform_each{};
}  // namespace experimental::execution

namespace exec = experimental::execution;

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  template <>
  struct __facade::__algorithm<exec::transform_each_t> : exec::__transform_each::__algo
  {};
}  // namespace STDEXEC

STDEXEC_PRAGMA_POP()

#include "../../stdexec/__detail/__epilogue.hpp"
