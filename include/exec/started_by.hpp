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

#include "../stdexec/execution.hpp"

#include <cstddef>
#include <exception>
#include <type_traits>

namespace experimental::execution
{
  namespace detail::started_by
  {
    struct default_base
    {};

    template <class Base, class... Args>
    struct BASE_MUST_BE_CONSTRUCTIBLE_FROM;

    template <class Initiation, class State>
    struct INITIATION_MUST_BE_INVOCABLE_WITH_OPERATION_STATE;

    template <class Derived, class Base, class Signatures>
    struct state_base;

    template <class Derived, class Base>
    struct state_base<Derived, Base, ::STDEXEC::completion_signatures<>> : Base
    {
      state_base() = default;

      using Base::Base;

      template <class... Args>
        requires(sizeof...(Args) != 0) && (!std::is_abstract_v<Base>)
             && ::STDEXEC::__std::constructible_from<Base, Args...>
      constexpr explicit state_base(Args&&... args)
        noexcept(::STDEXEC::__nothrow_constructible_from<Base, Args...>)
        : Base(static_cast<Args&&>(args)...)
      {}
    };

    template <class Derived, class Base, class Tag, class... Args>
    struct state_base<Derived, Base, ::STDEXEC::completion_signatures<Tag(Args...)>> : Base
    {
      state_base() = default;

      using Base::Base;

      template <class... BaseArgs>
        requires(sizeof...(BaseArgs) != 0) && (!std::is_abstract_v<Base>)
             && ::STDEXEC::__std::constructible_from<Base, BaseArgs...>
      constexpr explicit state_base(BaseArgs&&... args)
        noexcept(::STDEXEC::__nothrow_constructible_from<Base, BaseArgs...>)
        : Base(static_cast<BaseArgs&&>(args)...)
      {}

      // (Not constexpr: this can override a virtual function of Base, and Clang
      // instantiates a constexpr virtual function with its class, when Derived
      // is still incomplete.)
      void complete(Tag tag, Args&&... args) noexcept
      {
        static_cast<Derived&>(*this).do_complete(tag, static_cast<Args&&>(args)...);
      }
    };

    template <class Derived,
              class Base,
              class Tag,
              class... Args,
              class NextSignature,
              class... RemainingSignatures>
    struct state_base<
      Derived,
      Base,
      ::STDEXEC::completion_signatures<Tag(Args...), NextSignature, RemainingSignatures...>>
      : state_base<Derived,
                   Base,
                   ::STDEXEC::completion_signatures<NextSignature, RemainingSignatures...>>
    {
      using base_t =
        state_base<Derived,
                   Base,
                   ::STDEXEC::completion_signatures<NextSignature, RemainingSignatures...>>;

      state_base() = default;

      using base_t::base_t;

      template <class... BaseArgs>
        requires(sizeof...(BaseArgs) != 0) && (!std::is_abstract_v<Base>)
             && ::STDEXEC::__std::constructible_from<Base, BaseArgs...>
      constexpr explicit state_base(BaseArgs&&... args)
        noexcept(::STDEXEC::__nothrow_constructible_from<Base, BaseArgs...>)
        : base_t(static_cast<BaseArgs&&>(args)...)
      {}

      using base_t::complete;

      // (Not constexpr: this can override a virtual function of Base, and Clang
      // instantiates a constexpr virtual function with its class, when Derived
      // is still incomplete.)
      void complete(Tag tag, Args&&... args) noexcept
      {
        static_cast<Derived&>(*this).do_complete(tag, static_cast<Args&&>(args)...);
      }
    };

    template <class Signatures, class Base>
    struct base_probe : state_base<base_probe<Signatures, Base>, Base, Signatures>
    {
      using base_t = state_base<base_probe, Base, Signatures>;
      using base_t::base_t;

      template <class Tag, class... Args>
      constexpr void do_complete(Tag, Args&&...) noexcept
      {}
    };

    template <class Signatures, class Base, class Initiation, class Receiver>
    class state : public state_base<state<Signatures, Base, Initiation, Receiver>, Base, Signatures>
    {
      using base_t = state_base<state<Signatures, Base, Initiation, Receiver>, Base, Signatures>;

     public:
      using operation_state_concept = ::STDEXEC::operation_state_tag;

      template <class... Args>
      constexpr explicit state(Initiation init, Receiver rcvr, Args&&... args)
        noexcept(::STDEXEC::__nothrow_move_constructible<Initiation>
                 && ::STDEXEC::__nothrow_constructible_from<base_t, Args...>)
        : base_t(static_cast<Args&&>(args)...)
        , receiver_(static_cast<Receiver&&>(rcvr))
        , init_(static_cast<Initiation&&>(init))
      {}

      STDEXEC_IMMOVABLE(state);

      constexpr void start() & noexcept
      {
        STDEXEC_TRY
        {
          ::STDEXEC::__invoke(static_cast<Initiation&&>(init_), *this);
        }
        STDEXEC_CATCH_ALL
        {
          if constexpr (!::STDEXEC::__nothrow_invocable<Initiation, state&>)
          {
            ::STDEXEC::set_error(static_cast<Receiver&&>(receiver_), std::current_exception());
          }
        }
      }

      template <class Tag, class... Args>
      constexpr void do_complete(Tag tag, Args&&... args) noexcept
      {
        tag(static_cast<Receiver&&>(receiver_), static_cast<Args&&>(args)...);
      }

     private:
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      Receiver   receiver_;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      Initiation init_;
    };

    template <class Sender>
    using data_t = std::remove_cvref_t<Sender>::data_t;

    template <class Sender>
    using initiation_t = ::STDEXEC::__tuple_element_t<0, data_t<Sender>>;

    template <class Sender, std::size_t Index>
    using data_element_t = decltype(::STDEXEC::__get<Index>(::STDEXEC::__declval<Sender>().data_));

    template <class Signatures, class Base>
    struct impl
    {
      template <class Sender, class Receiver>
      using state_t = state<Signatures, Base, initiation_t<Sender>, Receiver>;

      template <class Sender, std::size_t... Indices>
      static consteval bool base_constructible(::STDEXEC::__indices<Indices...>)
      {
        return ::STDEXEC::__std::constructible_from<base_probe<Signatures, Base>,
                                                    data_element_t<Sender, Indices + 1>...>;
      }

      template <class Sender>
      static constexpr bool base_constructible_v = base_constructible<Sender>(
        ::STDEXEC::__make_indices<::STDEXEC::__tuple_size_v<data_t<Sender>> - 1>{});

      template <class Sender, class Receiver>
      static constexpr bool connectable_v = []
      {
        if constexpr (!base_constructible_v<Sender>)
        {
          return false;
        }
        else
        {
          using receiver_state_t = state_t<Sender, Receiver>;
          using archetype_state_t =
            state_t<Sender, ::STDEXEC::__receiver_archetype<::STDEXEC::env_of_t<Receiver>>>;
          using init_t = initiation_t<Sender>;

          return ::STDEXEC::__invocable<init_t, receiver_state_t&>
              && ::STDEXEC::__invocable<init_t, archetype_state_t&>
              && (::STDEXEC::__nothrow_invocable<init_t, receiver_state_t&>
                  == ::STDEXEC::__nothrow_invocable<init_t, archetype_state_t&>);
        }
      }();

      template <class Sender, class Receiver, std::size_t... Indices>
      static constexpr bool nothrow_connect(::STDEXEC::__indices<Indices...>)
      {
        return ::STDEXEC::__nothrow_constructible_from<state_t<Sender, Receiver>,
                                                       data_element_t<Sender, 0>,
                                                       Receiver,
                                                       data_element_t<Sender, Indices + 1>...>;
      }

      template <class Sender, class Receiver>
      static constexpr bool nothrow_connect_v = nothrow_connect<Sender, Receiver>(
        ::STDEXEC::__make_indices<::STDEXEC::__tuple_size_v<data_t<Sender>> - 1>{});

      template <class Sender, class Receiver, std::size_t... Indices>
      static constexpr auto
      connect_impl(Sender&& sndr, Receiver rcvr, ::STDEXEC::__indices<Indices...>)
        noexcept(nothrow_connect_v<Sender, Receiver>) -> state_t<Sender, Receiver>
      {
        auto& data = sndr.data_;
        return state_t<Sender, Receiver>(
          ::STDEXEC::__forward_like<Sender>(::STDEXEC::__get<0>(data)),
          static_cast<Receiver&&>(rcvr),
          ::STDEXEC::__forward_like<Sender>(::STDEXEC::__get<Indices + 1>(data))...);
      }

      template <class Sender, class... Env>
      static consteval auto get_completion_signatures()
      {
        if constexpr (sizeof...(Env) == 0)
        {
          return ::STDEXEC::__concat_completion_signatures_t<
            Signatures,
            ::STDEXEC::completion_signatures<::STDEXEC::set_error_t(std::exception_ptr)>>{};
        }
        else if constexpr (!base_constructible_v<Sender>)
        {
          return []<std::size_t... Indices>(::STDEXEC::__indices<Indices...>)
          {
            return ::STDEXEC::__throw_compile_time_error<
              BASE_MUST_BE_CONSTRUCTIBLE_FROM<Base, data_element_t<Sender, Indices + 1>...>,
              ::STDEXEC::_WITH_SENDER_(Sender)>();
          }(::STDEXEC::__make_indices<::STDEXEC::__tuple_size_v<data_t<Sender>> - 1>{});
        }
        else
        {
          using archetype_state_t = state_t<Sender, ::STDEXEC::__receiver_archetype<Env...>>;
          using init_t            = initiation_t<Sender>;

          if constexpr (!::STDEXEC::__invocable<init_t, archetype_state_t&>)
          {
            return ::STDEXEC::__throw_compile_time_error<
              INITIATION_MUST_BE_INVOCABLE_WITH_OPERATION_STATE<init_t, archetype_state_t>,
              ::STDEXEC::_WITH_SENDER_(Sender)>();
          }
          else
          {
            using additional_signatures_t = ::STDEXEC::__eptr_completion_unless_t<
              ::STDEXEC::__mbool<::STDEXEC::__nothrow_invocable<init_t, archetype_state_t&>>>;
            return ::STDEXEC::__concat_completion_signatures_t<Signatures,
                                                               additional_signatures_t>{};
          }
        }
      }

      static constexpr auto connect =
        []<class Sender, class Receiver>(Sender&& sndr, Receiver rcvr) noexcept(
          nothrow_connect_v<Sender, Receiver>)
        requires connectable_v<Sender, Receiver>
      {
        return connect_impl(
          static_cast<Sender&&>(sndr),
          static_cast<Receiver&&>(rcvr),
          ::STDEXEC::__make_indices<::STDEXEC::__tuple_size_v<data_t<Sender>> - 1>{});
      };
    };

    // The sender of started_by<Signatures, Base>(init, args...). Its data is
    // a tuple of the initiation and the arguments of the operation's base.
    template <class Signatures, class Base, class Data>
    struct sender
    {
      using sender_concept = ::STDEXEC::sender_tag;
      using data_t         = Data;
      using impl_t         = impl<Signatures, Base>;

      template <class Self, class... Env>
      static consteval auto get_completion_signatures()
      {
        return impl_t::template get_completion_signatures<Self, Env...>();
      }

      template <class Self, ::STDEXEC::receiver Receiver>
        requires(impl_t::template connectable_v<Self, Receiver>)
      [[nodiscard]]
      constexpr auto STDEXEC_EXPLICIT_THIS_BEGIN(connect)(this Self&& self, Receiver rcvr)
        noexcept(impl_t::template nothrow_connect_v<Self, Receiver>)
          -> impl_t::template state_t<Self, Receiver>
      {
        return impl_t::connect(static_cast<Self&&>(self), static_cast<Receiver&&>(rcvr));
      }
      STDEXEC_EXPLICIT_THIS_END(connect)

      Data data_;
    };
  }  // namespace detail::started_by

  //! @brief A sender factory that describes an asynchronous operation with
  //!        nothing but its completion signatures and a function that
  //!        initiates it.
  //!
  //! @c started_by is for wrapping an asynchronous operation that is not yet a
  //! sender, most often a C-style API that takes a callback and an opaque
  //! "closure" pointer. Writing such a wrapper by hand means writing a sender
  //! type, a @c connect function, and an operation state, almost all of which
  //! is boilerplate. With @c started_by you write only the part that is
  //! specific to the operation: the code that starts it.
  //!
  //! @code{.cpp}
  //! auto s1 = exec::started_by<Signatures>(init);
  //! auto s2 = exec::started_by<Signatures, Base>(init, args...);
  //! @endcode
  //!
  //! @c Signatures is a specialization of @c stdexec::completion_signatures
  //! that lists every way the operation can complete. It has to be spelled out
  //! because nothing about @c init reveals how, or when, the operation will
  //! eventually complete.
  //!
  //! @c init is the *initiation*: a callable that is invoked with an lvalue
  //! reference to the operation state when the operation is started. The
  //! operation state has one member function
  //!
  //! @code{.cpp}
  //! void complete(Tag, Args&&...) noexcept;
  //! @endcode
  //!
  //! for each completion signature <tt>Tag(Args...)</tt> in @c Signatures. The
  //! initiation arranges for exactly one of them to be called exactly once,
  //! now or later, from any thread. That call completes the operation: it
  //! passes its arguments to the corresponding completion function of the
  //! receiver.
  //!
  //! The operation state does not move and stays alive until @c complete is
  //! called, so the initiation may keep the reference, or a pointer made from
  //! it, for as long as the operation runs. This makes the address of the
  //! operation state a ready-made closure pointer for a C-style API, with no
  //! allocation. The initiation is itself stored in the operation state, so
  //! the captures of a lambda initiation stay valid for the same duration.
  //!
  //! **The operation state's base class.**
  //!
  //! The operation state derives publicly from @c Base, which defaults to an
  //! empty class. The trailing arguments @c args are stored in the sender and
  //! used to construct the @c Base subobject when the sender is connected.
  //! There are two reasons to supply a base class:
  //!
  //! - To give the operation state data members that cannot be captured by the
  //!   initiation because they are not movable, such as a @c std::atomic or a
  //!   list node whose address has been handed out.
  //! - To complete the operation without knowing the type of the receiver. If
  //!   @c Base declares
  //!   <tt>virtual void complete(Tag, Args&&...) noexcept = 0;</tt> for the
  //!   completion signatures in @c Signatures, the operation state overrides
  //!   them. Code that holds only a <tt>Base*</tt>, such as an intrusive queue
  //!   of pending operations, can then complete any operation in the queue.
  //!
  //! @c started_by is proposed for standardization in P4394, "started_by".
  //!
  //! **Completion signatures.**
  //!
  //! The sender produced by <tt>started_by<Signatures, Base>(init,
  //! args...)</tt> has completion signatures
  //!
  //! @code{.cpp}
  //! Signatures...                    // exactly as given
  //! set_error_t(std::exception_ptr)  // added when invoking init may throw
  //! @endcode
  //!
  //! Whether invoking @c init may throw is determined from the environment
  //! alone, by invoking it with the operation state of a stand-in receiver.
  //! Connecting the sender to a receiver for which the answer differs is
  //! ill-formed. When the sender is asked for its completion signatures
  //! without an environment, the @c std::exception_ptr error completion is
  //! always included.
  //!
  //! **Exception behavior.**
  //!
  //! If invoking @c init exits with an exception, the operation completes
  //! with <tt>set_error(std::current_exception())</tt>. An initiation that
  //! throws must therefore not also arrange for @c complete to be called. An
  //! initiation that is @c noexcept adds nothing to the completion signatures
  //! and no exception handling to the operation.
  //!
  //! Constructing the @c Base subobject from @c args happens when the sender
  //! is connected; an exception from it propagates out of @c connect.
  //!
  //! **Cancellation.**
  //!
  //! A @c started_by operation takes no notice of stop requests. It completes
  //! with @c set_stopped only if @c Signatures includes <tt>set_stopped_t()
  //! </tt> and the initiation arranges for
  //! <tt>complete(stdexec::set_stopped)</tt> to be called. To make an
  //! operation respond to stop requests, wrap its sender with
  //! @c exec::stopped_by.
  //!
  //! **Example.**
  //!
  //! Adapting a callback-based C-style API:
  //!
  //! @code{.cpp}
  //! #include <exec/started_by.hpp>
  //! #include <stdexec/execution.hpp>
  //! #include <cassert>
  //! #include <utility>
  //!
  //! // A C-style asynchronous API. It reports its result by calling `done`
  //! // with the closure pointer `arg`, a status code and the result.
  //! using add_callback = void (*)(void* arg, int status, int sum);
  //!
  //! void async_add(int a, int b, add_callback done, void* arg)
  //! {
  //!   done(arg, 0, a + b); // (a real API would call this later)
  //! }
  //!
  //! // The same operation as a sender:
  //! auto add(int a, int b)
  //! {
  //!   using signatures =
  //!     stdexec::completion_signatures<stdexec::set_value_t(int),
  //!                                    stdexec::set_error_t(int)>;
  //!
  //!   return exec::started_by<signatures>(
  //!     [a, b]<class Op>(Op& op) noexcept
  //!     {
  //!       async_add(
  //!         a,
  //!         b,
  //!         [](void* arg, int status, int sum) noexcept
  //!         {
  //!           auto& op = *static_cast<Op*>(arg);
  //!           if (status == 0)
  //!             op.complete(stdexec::set_value, std::move(sum));
  //!           else
  //!             op.complete(stdexec::set_error, std::move(status));
  //!         },
  //!         &op); // the operation state is the closure pointer
  //!     });
  //! }
  //!
  //! int main()
  //! {
  //!   auto [sum] = stdexec::sync_wait(add(40, 2)).value();
  //!   assert(sum == 42);
  //! }
  //! @endcode
  //!
  //! Completing through a base class, without knowing the receiver's type:
  //!
  //! @code{.cpp}
  //! #include <exec/start_detached.hpp>
  //! #include <exec/started_by.hpp>
  //! #include <stdexec/execution.hpp>
  //! #include <cassert>
  //!
  //! // What the queue below knows about a pending operation:
  //! struct pending
  //! {
  //!   virtual void complete(stdexec::set_value_t) noexcept = 0;
  //!
  //!   pending* next = nullptr;
  //! };
  //!
  //! // A minimal manual event loop: operations wait until run() is called.
  //! struct manual_loop
  //! {
  //!   auto wait()
  //!   {
  //!     using signatures =
  //!       stdexec::completion_signatures<stdexec::set_value_t()>;
  //!
  //!     // The operation state derives from `pending`, so it can be linked
  //!     // into the list and later completed through a `pending*`.
  //!     return exec::started_by<signatures, pending>(
  //!       [this](pending& op) noexcept
  //!       {
  //!         op.next = head_;
  //!         head_   = &op;
  //!       });
  //!   }
  //!
  //!   void run() noexcept
  //!   {
  //!     while (pending* op = head_)
  //!     {
  //!       head_ = op->next;
  //!       op->complete(stdexec::set_value);
  //!     }
  //!   }
  //!
  //!   pending* head_ = nullptr;
  //! };
  //!
  //! int main()
  //! {
  //!   manual_loop loop;
  //!   bool        done = false;
  //!
  //!   exec::start_detached(loop.wait()
  //!                        | stdexec::then([&]() noexcept { done = true; }));
  //!   assert(!done);
  //!
  //!   loop.run();
  //!   assert(done);
  //! }
  //! @endcode
  //!
  //! @tparam Signatures A specialization of
  //!                    @c stdexec::completion_signatures listing every way
  //!                    the operation can complete.
  //! @tparam Base       The class from which the operation state publicly
  //!                    derives. It must be a class type that is not @c final.
  //!                    Defaults to an empty class.
  //!
  //! @see exec::stopped_by — add stop-request handling to a sender
  //! @see exec::create     — a factory whose callable is given a context that
  //!                         holds the receiver
  //! @see exec::just_from  — a factory for operations that complete inline
  template <::STDEXEC::__valid_completion_signatures Signatures,
            ::STDEXEC::__class                       Base = detail::started_by::default_base>
    requires(!std::is_final_v<Base>)
  struct started_by_t
  {
    //! @brief Construct a sender whose operation is started by invoking
    //!        @c init with the operation state.
    //!
    //! @tparam Initiation A decay-copyable callable type (satisfying the
    //!                    internal <tt>__movable_value</tt> concept).
    //! @tparam Args       Decay-copyable types from which @c Base can be
    //!                    constructed.
    //!
    //! @param init The initiation. A decayed copy is stored in the sender and
    //!             moved, or copied if the sender is connected as an lvalue,
    //!             into the operation state. When the operation is started it
    //!             is invoked as an rvalue with an lvalue reference to the
    //!             operation state.
    //! @param args Arguments for the constructor of the operation state's
    //!             @c Base subobject. Decayed copies are stored in the sender
    //!             and forwarded to the constructor when the sender is
    //!             connected.
    //!
    //! @returns A sender that, when connected to a receiver and started,
    //!          invokes @c init with its operation state and completes when
    //!          one of that operation state's @c complete member functions is
    //!          called.
    //!
    //! @pre @c init must be invocable with an lvalue reference to the
    //!      operation state, and whether that invocation is @c noexcept must
    //!      not depend on the type of the receiver.
    //! @pre @c Base must be constructible from @c args.
    //! @pre After the operation is started, exactly one @c complete member
    //!      function of the operation state must be called, exactly once,
    //!      unless invoking @c init exits with an exception.
    template <::STDEXEC::__movable_value Initiation, ::STDEXEC::__movable_value... Args>
    [[nodiscard]]
    constexpr auto operator()(Initiation&& init, Args&&... args) const
      noexcept(::STDEXEC::__nothrow_decay_copyable<Initiation, Args...>)
        -> ::STDEXEC::__well_formed_sender auto
    {
      using data_t = ::STDEXEC::__decayed_tuple<Initiation, Args...>;
      return detail::started_by::sender<Signatures, Base, data_t>{
        data_t{static_cast<Initiation&&>(init), static_cast<Args&&>(args)...}
      };
    }
  };

  //! @brief The customization point object for the @c started_by sender
  //!        factory.
  //!
  //! <tt>started_by<Signatures, Base></tt> is an instance of
  //! @ref started_by_t. See @ref started_by_t for the full description, the
  //! completion signatures, exception and cancellation behavior, and usage
  //! examples.
  //!
  //! @hideinitializer
  template <::STDEXEC::__valid_completion_signatures Signatures,
            ::STDEXEC::__class                       Base = detail::started_by::default_base>
    requires(!std::is_final_v<Base>)
  inline constexpr started_by_t<Signatures, Base> started_by{};
}  // namespace experimental::execution

namespace exec = experimental::execution;
