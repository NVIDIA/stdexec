/*
 * Copyright (c) 2022 NVIDIA Corporation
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

#include "../stdexec/__detail/__meta.hpp"
#include "../stdexec/__detail/__sender_facade.hpp"
#include "../stdexec/__detail/__typeinfo.hpp"
#include "../stdexec/execution.hpp"

#if !STDEXEC_USE_MODULES()
#  include <optional>
#endif

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  namespace __create
  {
    using namespace STDEXEC;

    struct __void
    {
      template <class _Fun>
      void emplace(_Fun&& __fun) noexcept(__nothrow_callable<_Fun>)
      {
        static_cast<_Fun&&>(__fun)();
      }
    };

    template <class _Receiver, class _Args>
    struct __context
    {
      STDEXEC_ATTRIBUTE(no_unique_address) _Receiver receiver;
      STDEXEC_ATTRIBUTE(no_unique_address) _Args args;
    };

    template <class _Fun, class _Args>
    struct __data
    {
      _Fun  __fun_;
      _Args __args_;
    };

    // The key of the operation that the function starts, when it is called with the
    // context: it completes the context's receiver later, from wherever it likes
    struct __callback
    {};

    // The operation keyed by __callback, as the facade sees it: it completes as the
    // signatures say. Nothing says where. It is known only by its type.
    template <class _Completions>
    struct __callback_sender
    {
      using sender_concept        = STDEXEC::sender_tag;
      using completion_signatures = _Completions;
    };

    struct __algo;

    // The part of the state that the context's receiver uses. (It is complete while
    // __state's members are computed, which call the function with the context: so the
    // receiver's member functions can be instantiated then.)
    template <class _Receiver>
    struct __state_base
    {
      _Receiver __rcvr_;
    };

    template <class _Sender, class _Receiver>
    struct __state : __state_base<_Receiver>
    {
      using __data_t = __decay_t<__facade::__data_of_t<_Sender>>;
      using __fun_t  = decltype(__data_t::__fun_);
      using __args_t = decltype(__data_t::__args_);
      using __rcvr_t =
        __facade::__receiver_t<__algo, __callback, __state_base<_Receiver>, _Sender, _Receiver>;
      using __context_t = __context<__rcvr_t, __args_t>;

      static consteval auto __walking() noexcept -> bool
      {
        return __facade::__walking_receiver<_Receiver>;
      }

      // (The walk does not call the function, so it does not ask what the function returns.)
      using __result_t = __minvoke_or_q<__call_result_t, void, __fun_t, __context_t&>;
      using __result_storage_t =
        __if_c<__facade::__walking_receiver<_Receiver> || __same_as<__result_t, void>,
               __void,
               std::optional<__result_t>>;

      static constexpr bool __nothrow_v =
        __nothrow_constructible_from<__data_t, __facade::__data_of_t<_Sender>>;

      constexpr explicit __state(_Sender&& __sndr, _Receiver&& __rcvr) noexcept(__nothrow_v)
        : __state(__facade::__get_data(static_cast<_Sender&&>(__sndr)),
                  static_cast<_Receiver&&>(__rcvr))
      {}

      STDEXEC_IMMOVABLE(__state);

      void __call() noexcept
      {
        if constexpr (!__walking())
        {
          static_assert(__callable<__fun_t, __context_t&>,
                        "exec::create: the function cannot be called with the context");
          static_assert(__nothrow_callable<__fun_t, __context_t&>,
                        "exec::create: the function must be noexcept");
          __result_.emplace(
            __emplace_from{[&]() noexcept { return static_cast<__fun_t&&>(__fun_)(__ctx_); }});
        }
      }

      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      __context_t        __ctx_;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      __fun_t            __fun_;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      __result_storage_t __result_{};

     private:
      template <class _Data>
      constexpr explicit __state(_Data&& __data, _Receiver&& __rcvr)
        : __state_base<_Receiver>{static_cast<_Receiver&&>(__rcvr)}
        , __ctx_{__rcvr_t{this}, static_cast<_Data&&>(__data).__args_}
        , __fun_(static_cast<_Data&&>(__data).__fun_)
      {}
    };

    // Starts the operation keyed by __callback: calls the function with the context
    template <class _State>
    struct __call_op
    {
      using operation_state_concept = STDEXEC::operation_state_tag;

      void start() & noexcept
      {
        __state_->__call();
      }

      _State* __state_;
    };

    // create<Sigs...>(fn, args...): when the operation starts, fn is called with a context
    // that holds a receiver and the arguments. fn completes the receiver as Sigs... say,
    // when and where it likes, and its result (if any) lives as long as the operation.
    struct __algo : __facade::__defaults
    {
      template <class _Sender, class... _Env>
      static constexpr auto __nested_sender(__callback, _Sender const &, _Env const &...) noexcept
        -> __mtype<__callback_sender<typename __decay_t<_Sender>::__tag_t::__completions_t>>
      {
        return {};
      }

      using __facade::__defaults::__nested_sender;

      template <class _Sender, class _Receiver>
      static constexpr auto __get_state(_Sender&& __sndr, _Receiver __rcvr)
        noexcept(__state<_Sender, _Receiver>::__nothrow_v) -> __state<_Sender, _Receiver>
      {
        return __state<_Sender, _Receiver>(static_cast<_Sender&&>(__sndr),
                                           static_cast<_Receiver&&>(__rcvr));
      }

      template <class _State, class _Children>
      static constexpr auto __start(_State& __state, _Children&) noexcept
      {
        __call_op<_State> __op{&__state};
        return __facade::__start_nested<__callback>(__op);
      }
    };

    template <class _Tag, class _Data>
    struct create_sender : STDEXEC::__facade::__sender<_Tag, _Data>
    {};

    template <class _Tag, class _Data>
    STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE create_sender(_Tag, _Data) -> create_sender<_Tag, _Data>;

    template <__completion_signature... _Sigs>
    struct __create_t
    {
      using __completions_t = STDEXEC::completion_signatures<_Sigs...>;

      template <class _Fun, class... _Args>
        requires __std::move_constructible<_Fun>
              && __std::constructible_from<__decayed_std_tuple<_Args...>, _Args...>
      constexpr auto operator()(_Fun __fun, _Args&&... __args) const
      {
        using __data_t = __data<_Fun, __decayed_std_tuple<_Args...>>;
        return create_sender{
          __create_t(),
          __data_t{static_cast<_Fun&&>(__fun), {static_cast<_Args&&>(__args)...}}
        };
      }
    };
  }  // namespace __create

  template <class... _Sigs>
  extern STDEXEC::__undefined<_Sigs...> const create;

  template <STDEXEC::__completion_signature... _Sigs>
  inline constexpr __create::__create_t<_Sigs...> create<_Sigs...>{};

  template <STDEXEC::__completion_signature... _Sigs>
  inline constexpr __create::__create_t<_Sigs...>
    create<STDEXEC::completion_signatures<_Sigs...>>{};
}  // namespace experimental::execution

template <class... _Sigs>
struct STDEXEC::__facade::__algorithm<experimental::execution::__create::__create_t<_Sigs...>>
  : experimental::execution::__create::__algo
{};

namespace exec = experimental::execution;

#include "../stdexec/__detail/__epilogue.hpp"
