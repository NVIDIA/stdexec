/*
 * Copyright (c) 2025 Ian Petersen
 * Copyright (c) 2025 NVIDIA Corporation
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

#  include "__atomic.hpp"
#  include "__concepts.hpp"
#  include "__env.hpp"
#  include "__sender_concepts.hpp"
#  include "__sender_facade.hpp"
#  include "__stop_token.hpp"

#  if !STDEXEC_USE_MODULES()
#    include <utility>
#  endif

#  include "__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  //////////////////////////////////////////////////////////////////////////////
  // [exec.stop.when]
  namespace __stop_when_
  {

    ////////////////////////////////////////////////////////////////////////////
    struct __stop_when_t;

    template <class _Token, class _Sender>
    struct __stop_when_sender : __facade::__sender<__stop_when_t, _Token, _Sender>
    {};

    template <class _Token, class _Sender>
    STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE
      __stop_when_sender(__stop_when_t, _Token, _Sender) -> __stop_when_sender<_Token, _Sender>;

    struct __stop_when_t
    {
      template <sender _Sender, unstoppable_token _Token>
      constexpr auto operator()(_Sender&& __sndr, _Token&&) const
        noexcept(__nothrow_move_constructible<_Sender>) -> _Sender
      {
        return static_cast<_Sender&&>(__sndr);
      }

      template <sender _Sender, stoppable_token _Token>
      constexpr auto operator()(_Sender&& __sndr, _Token&& __token) const
        noexcept(__nothrow_decay_copyable<_Sender> && __nothrow_decay_copyable<_Token>)
      {
        return __stop_when_sender{__stop_when_t(),
                                  static_cast<_Token&&>(__token),
                                  static_cast<_Sender&&>(__sndr)};
      }
    };

    template <class _Token1, class _Token2>
    struct __fused_token
    {
      friend bool operator==(__fused_token const &, __fused_token const &) = default;

      [[nodiscard]]
      bool stop_requested() const noexcept
      {
        return __tkn1_.stop_requested() || __tkn2_.stop_requested();
      }

      [[nodiscard]]
      bool stop_possible() const noexcept
      {
        return __tkn1_.stop_possible() || __tkn2_.stop_possible();
      }

      template <class _Fn>
      struct callback_type : private __immovable
      {
        template <__decays_to<__fused_token> _FusedToken, class _Cb>
          requires __std::constructible_from<_Fn, _Cb>
        explicit callback_type(_FusedToken&& __ftkn, _Cb&& __fn)
          noexcept(__nothrow_constructible_from<_Fn, _Cb>)
          : __fn_(static_cast<_Cb&&>(__fn))
          , __cb1_(static_cast<_FusedToken&&>(__ftkn).__tkn1_, __cb_t{this})
          , __cb2_(static_cast<_FusedToken&&>(__ftkn).__tkn2_, __cb_t{this})
        {
          // Publish the callback. If a stop request arrived while the two
          // callbacks were being registered, call the function here, as a
          // single stop callback does when its token is already stopped.
          auto __expected = __state_t::__constructing;
          if (!__state_.compare_exchange_strong(__expected,
                                                __state_t::__ready,
                                                __std::memory_order_relaxed))
          {
            __state_.store(__state_t::__called, __std::memory_order_relaxed);
            __fn_();
          }
        }

        void operator()() noexcept
        {
          auto __state = __state_.load(__std::memory_order_relaxed);
          for (;;)
          {
            if (__state == __state_t::__ready)
            {
              if (__state_.compare_exchange_weak(__state,
                                                 __state_t::__called,
                                                 __std::memory_order_relaxed))
              {
                __fn_();
                return;
              }
            }
            else if (__state == __state_t::__constructing)
            {
              // The constructor has not finished. Calling the function now,
              // from another thread, would let it destroy this object while
              // the constructor is still registering the second callback.
              // Leave the call to the constructor.
              if (__state_.compare_exchange_weak(__state,
                                                 __state_t::__fired,
                                                 __std::memory_order_relaxed))
              {
                return;
              }
            }
            else
            {
              return;
            }
          }
        }

       private:
        struct __cb_t
        {
          void operator()() const noexcept
          {
            (*__self_)();
          }

          callback_type* __self_;
        };

        enum class __state_t : unsigned char
        {
          __constructing,  // the constructor is registering the callbacks
          __fired,         // ... and one of them has already run
          __ready,         // registered; the function has not been called
          __called         // the function has been called, or is about to be
        };

        using __cb1_t = stop_callback_for_t<_Token1, __cb_t>;
        using __cb2_t = stop_callback_for_t<_Token2, __cb_t>;

        // __state_ must be initialized before the callbacks: a callback
        // registered with an already-stopped token runs as part of the
        // callback's own construction, and it reads and writes __state_.
        _Fn                      __fn_;
        __std::atomic<__state_t> __state_{__state_t::__constructing};
        __cb1_t                  __cb1_;
        __cb2_t                  __cb2_;
      };

      _Token1 __tkn1_;
      _Token2 __tkn2_;
    };

    struct __fuse_token_fn
    {
      template <stoppable_token _SenderToken, unstoppable_token _ReceiverToken>
      [[nodiscard]]
      constexpr auto
      operator()(_SenderToken                    __sndr_token,
                 [[maybe_unused]] _ReceiverToken __rcvr_token) const noexcept -> _SenderToken
      {
        // when the receiver's stop token is unstoppable, the net token is just
        // the sender's captured token
        return __sndr_token;
      }

      template <stoppable_token _SenderToken, stoppable_token _ReceiverToken>
      [[nodiscard]]
      constexpr auto
      operator()(_SenderToken __sndr_token, _ReceiverToken __rcvr_token) const noexcept
        -> __fused_token<_SenderToken, _ReceiverToken>
      {
        // when the receiver's stop token is stoppable, the net token must be a
        // fused token that responds to signals from both the sender's captured
        // token and the receiver's token
        return __fused_token<_SenderToken, _ReceiverToken>{
          static_cast<_SenderToken&&>(__sndr_token),
          static_cast<_ReceiverToken&&>(__rcvr_token)};
      }
    };

    struct __mk_env2_fn
    {
      template <class _FusedToken, class _Env>
      [[nodiscard]]
      constexpr auto operator()(_FusedToken __fused_token, _Env&& __env) const noexcept
        -> __join_env_t<prop<get_stop_token_t, _FusedToken>, _Env>
      {
        return __env::__join(prop(get_stop_token, static_cast<_FusedToken&&>(__fused_token)),
                             static_cast<_Env&&>(__env));
      }
    };

    // The state holds the token that is stopped when the sender's token or the
    // receiver's is.
    template <class _Token, class _Receiver>
    struct __state
    {
      template <class _Sender>
      constexpr explicit __state(_Sender&& __sndr, _Receiver&& __rcvr) noexcept
        : __token_(__fuse_token_fn()(__facade::__get_data(static_cast<_Sender&&>(__sndr)),
                                     get_stop_token(STDEXEC::get_env(__rcvr))))
        , __rcvr_(static_cast<_Receiver&&>(__rcvr))
      {}

      _Token    __token_;
      _Receiver __rcvr_;
    };

    // __stop_when(sndr, token): the child sees the receiver's environment with a stop token
    // that is stopped when token or the receiver's stop token is. The facade derives the
    // completions and attributes, which are the child's in that environment.
    struct __algo : __facade::__defaults
    {
      template <class _Sender, class _Env>
      using __token_t = __call_result_t<__fuse_token_fn, __data_of<_Sender>, stop_token_of_t<_Env>>;

      template <class _Sender, class _Env>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __env_for(__facade::__child<0>,
                                      _Sender const & __sndr,
                                      _Env&&          __env) noexcept
      {
        auto __token = __fuse_token_fn()(__facade::__get_data(__sndr), get_stop_token(__env));
        return __mk_env2_fn()(std::move(__token), static_cast<_Env&&>(__env));
      }

      template <class _State>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __get_env(__facade::__child<0>, _State const & __state) noexcept
      {
        return __mk_env2_fn()(__state.__token_, STDEXEC::get_env(__state.__rcvr_));
      }

      template <class _Sender, class _Receiver>
      using __state_type = __state<__token_t<_Sender, env_of_t<_Receiver>>, _Receiver>;
    };
  }  // namespace __stop_when_

  using __stop_when_::__stop_when_t;

  //! @brief The stop-when sender adaptor, which fuses an additional stop token
  //!        into its child sender such that the sender responds to stop
  //!        requests from both the given stop token and the receiver's token
  //! @hideinitializer
  STDEXEC_MODULE_EXPORT_AUTHORING
  STDEXEC_GLOBAL_CONSTANT __stop_when_t __stop_when{};

  template <>
  struct __facade::__algorithm<__stop_when_t> : __stop_when_::__algo
  {};
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
