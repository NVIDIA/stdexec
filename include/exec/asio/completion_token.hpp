/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *                         Copyright (c) 2025 Robert Leahy. All rights reserved.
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

#include <exec/asio/asio_config.hpp>

#include "../../stdexec/__detail/__config.hpp"

#include "as_default_on.hpp"

#if STDEXEC_USE_MODULES()
import std;
import stdexec;
#else
#  include "../../stdexec/__detail/__execution_fwd.hpp"

#  include "../../stdexec/__detail/__completion_signatures_of.hpp"
#  include "../../stdexec/__detail/__env.hpp"
#  include "../../stdexec/__detail/__queries.hpp"
#  include "../../stdexec/__detail/__receivers.hpp"
#  include "../../stdexec/__detail/__type_traits.hpp"
#  include "../../stdexec/functional.hpp"
#  include "../../stdexec/stop_token.hpp"

#  include <concepts>
#  include <exception>
#  include <mutex>
#  include <optional>
#  include <tuple>
#  include <type_traits>
#  include <utility>
#  include <version>
#endif

#include "../../stdexec/__detail/__prologue.hpp"

namespace experimental::execution::asio
{

  namespace detail::completion_token
  {

    // The machinery from here down through completion_token::set_value is to
    // work around the fact that Asio allows operations to declare signatures
    // which aren't reflective of the actual cv- & ref-qualifications with which
    // the values will actually be sent. This means that one or more conversions
    // may be required to actually send the values correctly which may throw and
    // which therefore must occur before the call to ::STDEXEC::set_value.

    // The technique used to achieve this is to utilize an unevaluated call
    // against overload_set to determine the matching Asio signature. Then
    // completion_token::convert is used to transform the values actually sent
    // by the Asio operation so that they match the selected completion
    // signature (this may throw). The converted values may then be sent to the
    // receiver with no possibility of throwing.
    template <typename>
    struct has_function_call_operator
    {
      struct type
      {};

      std::tuple<> operator()(type) const;
    };

    template <typename... Args>
    struct has_function_call_operator<::STDEXEC::set_value_t(Args...)>
    {
      std::tuple<Args...> operator()(Args...) const;
    };

    template <typename>
    struct overload_set;

    template <typename... Signatures>
    struct overload_set<::STDEXEC::completion_signatures<Signatures...>>
      : has_function_call_operator<Signatures>...
    {
      using has_function_call_operator<Signatures>::operator()...;
    };

    template <typename T, typename U>
    inline constexpr bool at_least_as_const_qualified_v = std::is_const_v<T> || !std::is_const_v<U>;
    template <typename T, typename U>
    inline constexpr bool at_least_as_volatile_qualified_v = std::is_volatile_v<T>
                                                          || !std::is_volatile_v<U>;
    template <typename T, typename U>
    inline constexpr bool at_least_as_qualified_v = at_least_as_const_qualified_v<T, U>
                                                 && at_least_as_volatile_qualified_v<T, U>;

    template <typename T, typename U>
      requires
#ifdef __cpp_lib_reference_from_temporary
      (std::is_convertible_v<U &&, T &&> && !std::reference_converts_from_temporary_v<T &&, U &&>)
#else
      (
        // Just using is_base_of_v is insufficient because it always reports
        // false for built-in types
        (std::is_base_of_v<std::remove_cvref_t<T>, std::remove_cvref_t<U>>
         || std::is_same_v<std::remove_cvref_t<T>, std::remove_cvref_t<U>>)
        &&
        // The returned type must be at least as cv-qualified as the input type
        // (it can be more cv-qualified)
        at_least_as_qualified_v<std::remove_reference_t<T>, std::remove_reference_t<U>>
        && (
          // Reference type must agree except...
          (std::is_lvalue_reference_v<T> == std::is_lvalue_reference_v<U>) ||
          // ...special rules for const& which allows rvalues to bind thereto
          (std::is_lvalue_reference_v<T> && std::is_const_v<std::remove_reference_t<T>>) ))
#endif
    constexpr T&& convert(U&& u) noexcept
    {
      return static_cast<U&&>(u);
    }

    template <typename T, typename U>
    constexpr std::remove_cvref_t<T> convert(U&& u)
    {
      return static_cast<U&&>(u);
    }

    template <typename Tuple, typename Receiver, std::size_t... Ns, typename... Args>
    constexpr void set_value_impl(Receiver&& r, std::index_sequence<Ns...>, Args&&... args)
    {
      ::STDEXEC::set_value(static_cast<Receiver&&>(r),
                           completion_token::convert<std::tuple_element_t<Ns, Tuple>>(
                             static_cast<Args&&>(args))...);
    }

    template <typename Signatures, typename Receiver, typename... Args>
    constexpr void set_value(Receiver&& r, Args&&... args)
    {
      using tuple = decltype(std::declval<overload_set<Signatures>>()(std::declval<Args>()...));
      completion_token::set_value_impl<tuple>(static_cast<Receiver&&>(r),
                                              std::make_index_sequence<std::tuple_size_v<tuple>>{},
                                              static_cast<Args&&>(args)...);
    }

    template <typename Signature>
    struct signature;

    template <typename... Args>
    struct signature<void(Args...)>
    {
      using type = ::STDEXEC::set_value_t(Args...);
    };

    template <typename... Signatures>
    using completion_signatures =
      ::STDEXEC::completion_signatures<typename signature<Signatures>::type...,
                                       ::STDEXEC::set_error_t(std::exception_ptr),
                                       ::STDEXEC::set_stopped_t()>;

    template <typename Mutex, typename Signatures, typename Receiver>
    struct operation_state_base
    {
      class frame_;

      template <typename T>
        requires std::constructible_from<Receiver, T>
      explicit operation_state_base(T&& t)
        noexcept(std::is_nothrow_constructible_v<Receiver, T>
                 && std::is_nothrow_default_constructible_v<asio_impl::cancellation_signal>)
        : r_(static_cast<T&&>(t))
      {}

      Receiver                       r_;
      asio_impl::cancellation_signal signal_;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      Mutex                          m_;
      frame_*                        frames_{nullptr};
      std::exception_ptr             ex_;
      bool                           abandoned_{false};

      class frame_
      {
        operation_state_base* self_;
        frame_*               prev_;
       public:
        explicit frame_(operation_state_base& self) noexcept
          : self_((self.m_.lock(), &self))
          , prev_(self.frames_)
        {
          self.frames_ = this;
        }

        frame_(frame_ const &) = delete;

        ~frame_() noexcept
        {
          if (self_)
          {
            std::unique_lock l(self_->m_, std::adopt_lock);
            STDEXEC_ASSERT(self_->frames_ == this);
            self_->frames_ = prev_;
            if (!self_->frames_ && self_->abandoned_)
            {
              // We are the last frame and the handler is gone so it's up to us
              // to finalize the operation
              l_.unlock();
              self_->callback_.reset();
              if (self_->ex_)
              {
                ::STDEXEC::set_error(static_cast<Receiver&&>(self_->r_), std::move(self_->ex_));
              }
              else
              {
                ::STDEXEC::set_stopped(static_cast<Receiver&&>(self_->r_));
              }
            }
          }
        }

        explicit operator bool() const noexcept
        {
          return bool(self_);
        }

        void release() noexcept
        {
          auto&& self = *self_;
          STDEXEC_ASSERT(this == self.frames_);
          for (;;)
          {
            STDEXEC_ASSERT(self.frames_);
            STDEXEC_ASSERT(self.frames_->self_ == &self);
            auto const current = std::exchange(self.frames_, self.frames_->prev_);
            current->self_     = nullptr;
            current->prev_     = nullptr;
            self.m_.unlock();
            if (!self.frames_)
            {
              break;
            }
          }
          STDEXEC_ASSERT(!self_);
        }
      };

      template <typename F>
      void run_(F&& f) noexcept
      {
        frame_ const frame(*this);
        STDEXEC_TRY
        {
          static_cast<F&&>(f)();
        }
        STDEXEC_CATCH_ALL
        {
          STDEXEC_ASSERT(frame);
          // Do not overwrite the first exception encountered
          if (!ex_)
          {
            ex_ = std::current_exception();
          }
        }
      }
     protected:
      struct on_stop_request_
      {
        void operator()() && noexcept
        {
          std::lock_guard const l(self_.m_);
          self_.signal_.emit(asio_impl::cancellation_type::all);
        }

        operation_state_base& self_;
      };
     public:
      std::optional<
        ::STDEXEC::stop_callback_for_t<::STDEXEC::stop_token_of_t<::STDEXEC::env_of_t<Receiver>>,
                                       on_stop_request_>>
        callback_;
    };

    template <typename Mutex, typename Signatures, typename Receiver>
    class completion_handler
    {
      using operation_state_type_ = operation_state_base<Mutex, Signatures, Receiver>;
      operation_state_type_* self_;
     public:
      explicit completion_handler(operation_state_type_& self) noexcept
        : self_(&self)
      {}

      completion_handler(completion_handler&& other) noexcept
        : self_(std::exchange(other.self_, nullptr))
      {}

      completion_handler& operator=(completion_handler const &) = delete;

      ~completion_handler() noexcept
      {
        if (self_)
        {
          // When this goes out of scope it might send set stopped or set error,
          // or it might defer that to the executor frames above us on the call
          // stack (if any)
          typename operation_state_type_::frame_ const frame(*self_);
          self_->abandoned_ = true;
        }
      }

      template <typename... Args>
      void operator()(Args&&... args) noexcept
      {
        STDEXEC_ASSERT(self_);
        {
          std::lock_guard const l(self_->m_);
          if (self_->frames_)
          {
            self_->frames_->release();
          }
          STDEXEC_ASSERT(!self_->frames_);
        }
        self_->callback_.reset();
        if (self_->ex_)
        {
          ::STDEXEC::set_error(static_cast<Receiver&&>(self_->r_), std::move(self_->ex_));
        }
        else
        {
          STDEXEC_TRY
          {
            completion_token::set_value<Signatures>(static_cast<Receiver&&>(self_->r_),
                                                    static_cast<Args&&>(args)...);
          }
          STDEXEC_CATCH_ALL
          {
            ::STDEXEC::set_error(static_cast<Receiver&&>(self_->r_), std::current_exception());
          }
        }
        // Makes destructor a no op, the operation is complete so there's
        // nothing more to do
        self_ = nullptr;
      }

      using cancellation_slot_type = asio_impl::cancellation_slot;

      auto get_cancellation_slot() const noexcept
      {
        STDEXEC_ASSERT(self_);
        return self_->signal_.slot();
      }

      operation_state_type_& state() const noexcept
      {
        STDEXEC_ASSERT(self_);
        return *self_;
      }
    };

    template <typename Mutex,
              typename Signatures,
              typename Receiver,
              typename Initiation,
              typename Args>
    class operation_state : operation_state_base<Mutex, Signatures, Receiver>
    {
      using base_ = operation_state_base<Mutex, Signatures, Receiver>;
      Initiation init_;
      Args       args_;
     public:
      template <typename T, typename U, typename V>
        requires std::constructible_from<base_, T> && std::constructible_from<Initiation, U>
                && std::constructible_from<Args, V>
      explicit operation_state(T&& t, U&& u, V&& v)
        noexcept(std::is_nothrow_constructible_v<base_, T>
                 && std::is_nothrow_constructible_v<Initiation, U>
                 && std::is_nothrow_constructible_v<Args, V>)
        : base_(static_cast<T&&>(t))
        , init_(static_cast<U&&>(u))
        , args_(static_cast<V&&>(v))
      {}

      void start() & noexcept
      {
        typename base_::frame_ const frame(*this);
        STDEXEC_TRY
        {
          std::apply(
            [&](auto&&... args)
            {
              ::STDEXEC::__invoke(static_cast<Initiation&&>(init_),
                                  completion_handler<Mutex, Signatures, Receiver>(*this),
                                  static_cast<decltype(args)&&>(args)...);
            },
            std::move(args_));
        }
        STDEXEC_CATCH_ALL
        {
          if (!base_::ex_)
          {
            base_::ex_ = std::current_exception();
          }
          // It's important that we fallthrough here, just because the
          // initiating function threw doesn't mean that there's no outstanding
          // operations
        }
        // In the case of an immediate completion *this may already be outside
        // its lifetime so we can't proceed into the branch
        if (frame)
        {
          base_::callback_.emplace(::STDEXEC::get_stop_token(::STDEXEC::get_env(base_::r_)),
                                   typename base_::on_stop_request_{*this});
        }
      }
    };

    template <typename Mutex, typename Signatures, typename Initiation, typename... Args>
    class sender
    {
      using args_type_ = std::tuple<std::decay_t<Args>...>;
      template <typename Receiver>
      using operation_state_type_ =
        operation_state<Mutex, Signatures, std::remove_cvref_t<Receiver>, Initiation, args_type_>;
     public:
      using sender_concept = ::STDEXEC::sender_tag;

      template <typename T, typename... Us>
        requires std::constructible_from<Initiation, T>
                && std::constructible_from<args_type_, Us...>
      constexpr explicit sender(T&& t, Us&&... us)
        noexcept(std::is_nothrow_constructible_v<Initiation, T>
                 && std::is_nothrow_constructible_v<args_type_, Us...>)
        : init_(static_cast<T&&>(t))
        , args_(static_cast<Us&&>(us)...)
      {}

      template <typename Self, typename... Env>
        requires std::is_constructible_v<Initiation, ::STDEXEC::__copy_cvref_t<Self, Initiation>>
              && std::is_constructible_v<args_type_, ::STDEXEC::__copy_cvref_t<Self, args_type_>>
      static consteval Signatures get_completion_signatures() noexcept
      {
        return {};
      }

      template <typename Receiver>
        requires ::STDEXEC::receiver_of<
          std::remove_cvref_t<Receiver>,
          ::STDEXEC::completion_signatures_of_t<sender const &, ::STDEXEC::env_of_t<Receiver>>>
      constexpr auto connect(Receiver&& receiver) const & noexcept(
        std::is_nothrow_constructible_v<operation_state_type_<Receiver>,
                                        Receiver,
                                        Initiation const &,
                                        args_type_ const &>)
      {
        return operation_state_type_<Receiver>(static_cast<Receiver&&>(receiver), init_, args_);
      }

      template <typename Receiver>
        requires ::STDEXEC::receiver_of<
          std::remove_cvref_t<Receiver>,
          ::STDEXEC::completion_signatures_of_t<sender, ::STDEXEC::env_of_t<Receiver>>>
      constexpr auto connect(Receiver&& receiver) && noexcept(
        std::is_nothrow_constructible_v<operation_state_type_<Receiver>,
                                        Receiver,
                                        Initiation,
                                        args_type_>)
      {
        return operation_state_type_<Receiver>(static_cast<Receiver&&>(receiver),
                                               static_cast<Initiation&&>(init_),
                                               static_cast<args_type_&&>(args_));
      }
     private:
      Initiation init_;
      args_type_ args_;
    };

    template <typename Mutex, typename Signatures, typename Receiver, typename Executor>
    class executor
    {
      using operation_state_type_ = operation_state_base<Mutex, Signatures, Receiver>;
      operation_state_type_& self_;
      Executor               ex_;

      template <typename F>
      constexpr auto wrap_(F f) const noexcept(std::is_nothrow_move_constructible_v<F>)
      {
        return [&self = self_, f = std::move(f)]() mutable noexcept
        {
          self.run_(std::move(f));
        };
      }
     public:
      constexpr explicit executor(operation_state_type_& self, Executor const & ex) noexcept
        : self_(self)
        , ex_(ex)
      {}

      template <typename Query>
        requires requires {
          asio_impl::query(std::declval<Executor const &>(), std::declval<Query const &>());
        }
      constexpr decltype(auto) query(Query const & q) const noexcept
      {
        return asio_impl::query(ex_, q);
      }

      template <typename... Args>
        requires requires {
          asio_impl::prefer(std::declval<Executor const &>(), std::declval<Args>()...);
        }
      constexpr decltype(auto) prefer(Args&&... args) const noexcept
      {
        auto const ex = asio_impl::prefer(ex_, static_cast<Args&&>(args)...);
        return executor<Mutex, Signatures, Receiver, std::remove_cvref_t<decltype(ex)>>(self_, ex);
      }

      template <typename... Args>
        requires requires {
          asio_impl::require(std::declval<Executor const &>(), std::declval<Args>()...);
        }
      constexpr decltype(auto) require(Args&&... args) const noexcept
      {
        auto const ex = asio_impl::require(ex_, static_cast<Args&&>(args)...);
        return executor<Mutex, Signatures, Receiver, std::remove_cvref_t<decltype(ex)>>(self_, ex);
      }

      template <typename T>
      void execute(T&& t) const noexcept
      {
        self_.run_([&]() { ex_.execute(wrap_(static_cast<T&&>(t))); });
      }

      constexpr void on_work_started() const noexcept
        requires requires { std::declval<Executor const &>().on_work_started(); }
      {
        ex_.on_work_started();
      }

      constexpr void on_work_finished() const noexcept
        requires requires { std::declval<Executor const &>().on_work_finished(); }
      {
        ex_.on_work_finished();
      }

      template <typename F, typename A>
        requires requires {
          std::declval<Executor const &>().dispatch(std::declval<F>(), std::declval<A const &>());
        }
      constexpr void dispatch(F&& f, A const & a) const noexcept
      {
        self_.run_([&]() { ex_.dispatch(wrap_(static_cast<F&&>(f)), a); });
      }

      template <typename F, typename A>
        requires requires {
          std::declval<Executor const &>().post(std::declval<F>(), std::declval<A const &>());
        }
      constexpr void post(F&& f, A const & a) const noexcept
      {
        self_.run_([&]() { ex_.post(wrap_(static_cast<F&&>(f)), a); });
      }

      template <typename F, typename A>
        requires requires {
          std::declval<Executor const &>().defer(std::declval<F>(), std::declval<A const &>());
        }
      constexpr void defer(F&& f, A const & a) const noexcept
      {
        self_.run_([&]() { ex_.defer(wrap_(static_cast<F&&>(f)), a); });
      }

      constexpr bool operator==(executor const & rhs) const noexcept
      {
        return (&self_ == &rhs.self_) && (ex_ == rhs.ex_);
      }

      bool operator!=(executor const & rhs) const = default;
    };

    template <typename Mutex>
    struct token
    {
      static constexpr auto as_default_on = asio::as_default_on<token>;
      template <typename IoObject>
      using as_default_on_t = asio::as_default_on_t<token, IoObject>;
    };

    struct null_basic_lockable
    {
      constexpr void lock() noexcept {}

      constexpr void unlock() noexcept {}
    };

  }  // namespace detail::completion_token

  using completion_token_t = detail::completion_token::token<std::recursive_mutex>;

  inline completion_token_t const completion_token{};

  using thread_unsafe_completion_token_t =
    detail::completion_token::token<detail::completion_token::null_basic_lockable>;

  inline thread_unsafe_completion_token_t const thread_unsafe_completion_token{};

}  // namespace experimental::execution::asio

namespace exec = experimental::execution;

namespace ASIOEXEC_ASIO_NAMESPACE
{

  template <typename Mutex, typename... Signatures>
  struct async_result<::exec::asio::detail::completion_token::token<Mutex>, Signatures...>
  {
    template <typename Initiation, typename... Args>
      requires(std::is_constructible_v<std::decay_t<Args>, Args> && ...)
    static constexpr auto initiate(Initiation&& i,
                                   ::exec::asio::detail::completion_token::token<Mutex> const &,
                                   Args&&... args)
    {
      return ::exec::asio::detail::completion_token::sender<
        Mutex,
        ::exec::asio::detail::completion_token::completion_signatures<Signatures...>,
        std::remove_cvref_t<Initiation>,
        Args...>(static_cast<Initiation&&>(i), static_cast<Args&&>(args)...);
    }
  };

  template <typename Mutex, typename Signatures, typename Receiver, typename Executor>
  struct associated_executor<
    ::exec::asio::detail::completion_token::completion_handler<Mutex, Signatures, Receiver>,
    Executor>
  {
    using type =
      ::exec::asio::detail::completion_token::executor<Mutex, Signatures, Receiver, Executor>;

    static type get(::exec::asio::detail::completion_token::completion_handler<Mutex,
                                                                               Signatures,
                                                                               Receiver> const & h,
                    Executor const & ex) noexcept
    {
      return type(h.state(), ex);
    }
  };

  template <typename Mutex, typename Signatures, typename Receiver, typename Allocator>
    requires ::STDEXEC::__callable<::STDEXEC::get_allocator_t, ::STDEXEC::env_of_t<Receiver>>
  struct associated_allocator<
    ::exec::asio::detail::completion_token::completion_handler<Mutex, Signatures, Receiver>,
    Allocator>
  {
    using type = std::remove_cvref_t<decltype(::STDEXEC::get_allocator(
      ::STDEXEC::get_env(std::declval<Receiver const &>())))>;

    static type get(::exec::asio::detail::completion_token::completion_handler<Mutex,
                                                                               Signatures,
                                                                               Receiver> const & h,
                    ::STDEXEC::__ignore = {}) noexcept
    {
      return ::STDEXEC::get_allocator(::STDEXEC::get_env(h.state().r_));
    }
  };

}  // namespace ASIOEXEC_ASIO_NAMESPACE

namespace exec = experimental::execution;

#include "../../stdexec/__detail/__epilogue.hpp"
