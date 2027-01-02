/*
 * Copyright (c) 2023 Lee Howes, Lucian Radu Teodorescu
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

#  include "__atomic.hpp"
#  include "__bulk.hpp"
#  include "__concat_completion_signatures.hpp"
#  include "__concepts.hpp"
#  include "__diagnostics.hpp"
#  include "__domain.hpp"
#  include "__get_completion_signatures.hpp"
#  include "__manual_lifetime.hpp"
#  include "__meta.hpp"
#  include "__parallel_scheduler_backend.hpp"
#  include "__parallel_scheduler_replacement_api.hpp"
#  include "__receivers.hpp"
#  include "__schedulers.hpp"
#  include "__sender_introspection.hpp"
#  include "__senders.hpp"
#  include "__transform_sender.hpp"
#  include "__tuple.hpp"
#  include "__type_traits.hpp"
#  include "__typeinfo.hpp"
#  include "__utility.hpp"
#  include "__variant.hpp"

#  if !STDEXEC_USE_MODULES()
#    include <concepts>
#    include <cstddef>
#    include <exception>
#    include <memory>
#    include <optional>
#    include <span>
#    include <stdexcept>
#    include <type_traits>
#    include <utility>
#  endif

#  include "__prologue.hpp"

#  if defined(STDEXEC_SYSTEM_CONTEXT_SCHEDULE_OP_SIZE)                                             \
    || defined(STDEXEC_SYSTEM_CONTEXT_SCHEDULE_OP_ALIGN)                                           \
    || defined(STDEXEC_SYSTEM_CONTEXT_BULK_SCHEDULE_OP_SIZE)                                       \
    || defined(STDEXEC_SYSTEM_CONTEXT_BULK_SCHEDULE_OP_ALIGN)
#    error STDEXEC_SYSTEM_CONTEXT_SCHEDULE_OP_SIZE, \
        STDEXEC_SYSTEM_CONTEXT_SCHEDULE_OP_ALIGN, \
        STDEXEC_SYSTEM_CONTEXT_BULK_SCHEDULE_OP_SIZE, and \
        STDEXEC_SYSTEM_CONTEXT_BULK_SCHEDULE_OP_ALIGN \
        have been renamed to \
        STDEXEC_PARALLEL_SCHEDULER_SCHEDULE_OP_SIZE, \
        STDEXEC_PARALLEL_SCHEDULER_SCHEDULE_OP_ALIGN, \
        STDEXEC_PARALLEL_SCHEDULER_BULK_SCHEDULE_OP_SIZE, and \
        STDEXEC_PARALLEL_SCHEDULER_BULK_SCHEDULE_OP_ALIGN, \
        respectively.
#  endif

// TODO: make these configurable by providing policy to the system context
#  ifndef STDEXEC_PARALLEL_SCHEDULER_SCHEDULE_OP_SIZE
#    define STDEXEC_PARALLEL_SCHEDULER_SCHEDULE_OP_SIZE 72
#  endif
#  ifndef STDEXEC_PARALLEL_SCHEDULER_SCHEDULE_OP_ALIGN
#    define STDEXEC_PARALLEL_SCHEDULER_SCHEDULE_OP_ALIGN 8
#  endif
#  ifndef STDEXEC_PARALLEL_SCHEDULER_BULK_SCHEDULE_OP_SIZE
#    define STDEXEC_PARALLEL_SCHEDULER_BULK_SCHEDULE_OP_SIZE 152
#  endif
#  ifndef STDEXEC_PARALLEL_SCHEDULER_BULK_SCHEDULE_OP_ALIGN
#    define STDEXEC_PARALLEL_SCHEDULER_BULK_SCHEDULE_OP_ALIGN 8
#  endif

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  struct CANNOT_DISPATCH_THE_BULK_ALGORITHM_TO_THE_PARALLEL_SCHEDULER;
  struct BECAUSE_THERE_IS_NO_PARALLEL_SCHEDULER_IN_THE_ENVIRONMENT;
  struct ADD_A_CONTINUES_ON_TRANSITION_TO_THE_PARALLEL_SCHEDULER_BEFORE_THE_BULK_ALGORITHM;

  namespace __detail
  {
    //! The type large enough to store the data produced by a sender.
    template <class _Sender, class _Env>
    using __sender_data_t = __value_types_of_t<_Sender, _Env, __q<__decayed_tuple>, __q<__variant>>;
  }  // namespace __detail

  STDEXEC_MODULE_EXPORT
  class parallel_scheduler;
  class __parallel_sender;

  template <bool, sender _Sender, std::integral _Size, class _Fn, bool>
  class __parallel_bulk_sender;

  //! Returns a scheduler that can add work to the underlying execution context.
  STDEXEC_MODULE_EXPORT
  auto get_parallel_scheduler() -> parallel_scheduler;

  //! Concept that matches `bulk_chunked` and `bulk_unchunked` senders.
  template <class _Sender>
  concept __bulk_chunked_or_unchunked = __sender_for<_Sender, bulk_chunked_t>
                                     || __sender_for<_Sender, bulk_unchunked_t>;

  //! The execution domain of the parallel_scheduler, used for the purposes of
  //! customizing sender algorithms such as `bulk_chunked` and `bulk_unchunked`.
  STDEXEC_MODULE_EXPORT
  struct __parallel_scheduler_domain : default_domain
  {
    template <__bulk_chunked_or_unchunked _Sender, class _Env>
    constexpr auto
    transform_sender(set_value_t, _Sender&& __sndr, _Env const & __env) const noexcept;
  };

  namespace __detail
  {
    using __backend_ptr_t =
      std::shared_ptr<parallel_scheduler_replacement::parallel_scheduler_backend>;

    template <class _SetTag>
    auto __make_parallel_scheduler_from(_SetTag, __backend_ptr_t) noexcept -> parallel_scheduler;

    //! Describes the environment of this sender.
    struct __parallel_scheduler_env
    {
      //! Returns the system scheduler as the completion scheduler for
      //! `set_value_t`.
      template <__one_of<set_value_t> _Tag>
      [[nodiscard]]
      auto query(get_completion_scheduler_t<_Tag>) const noexcept
      {
        return __detail::__make_parallel_scheduler_from(_Tag(), __sched_);
      }

      //! Returns the system scheduler as the completion domain for
      //! `set_value_t`.
      [[nodiscard]]
      auto query(get_completion_domain_t<set_value_t>) const noexcept -> __parallel_scheduler_domain
      {
        return {};
      }

      //! The underlying implementation of the scheduler we are using.
      __backend_ptr_t __sched_;
    };

    template <size_t _Size, size_t _Align>
    struct __aligned_storage
    {
      alignas(_Align) unsigned char __data_[_Size];

      auto __as_storage() noexcept -> std::span<std::byte>
      {
        return {reinterpret_cast<std::byte*>(__data_), _Size};
      }

      template <class _T>
      auto __as() noexcept -> _T&
      {
        static_assert(alignof(_T) <= _Align);
        return *reinterpret_cast<_T*>(__data_);
      }

      auto __as_ptr() noexcept -> void*
      {
        return __data_;
      }
    };

    /*
    Storage needed for a frontend operation-state:

    schedule:
    - __receiver_adapter::__vtable -- 8
    - __receiver_adapter::__rcvr_ (Rcvr) -- assuming 0
    - __system_op::__preallocated_ (__preallocated) -- 72
    - __system_op::__holds_backend_ (bool) -- 8 (with padding)
    ---------------------
    Total: 88; extra 16 bytes compared to backend needs.

    for bulk:
    - __bulk_state_base::__fun_ (_Fn) -- 0 (assuming empty function)
    - __bulk_state_base::__rcvr_ (_Rcvr) -- 0 (assuming empty receiver)
    - __forward_args_receiver::__vtable -- 8
    - __forward_args_receiver::__arguments_ (variant of tuples) -- 8 (depending on previous sender)
    - __bulk_state_base::__prepare_storage_for_backend (fun ptr) -- 8
    - __bulk_state_base::__size_ (_Size) -- 4
    - __bulk_state::__preallocated_ (__preallocated_) -- 152
      - __previous_operation_state_ (__inner_op_state) -- 104
        - __bulk_intermediate_receiver::__state_ (__state_&) -- 8
        - __bulk_intermediate_receiver::__sched_ (parallel_scheduler*) -- 8
    ---------------------
    Total: 176; extra 24 bytes compared to backend needs.

    [*] sizes taken on an Apple M2 Pro arm64 arch. They may differ on other architectures,
        or with different implementations.
    */

    //! The operation state used to execute the work described by this sender.
    template <class _Rcvr>
    struct __system_op
    {
      //! Constructs `this` from `__rcvr` and `__sched_impl`.
      __system_op(_Rcvr&& __rcvr, __backend_ptr_t __sched_impl)
        : __rcvr_{std::forward<_Rcvr>(__rcvr)}
      {
        //! Before the operation starts, we store the scheduler implementation
        //! in __preallocated_. After the operation starts, we don't need this
        //! pointer anymore, and the storage can be used by the backend
        auto* __p = &__preallocated_.__as<__backend_ptr_t>();
        std::construct_at(__p, std::move(__sched_impl));
      }

      STDEXEC_IMMOVABLE(__system_op);

      //! Destroys the scheduler implementation, if the operation was not started.
      ~__system_op()
      {
        if (__holds_backend_)
        {
          std::destroy_at(&__preallocated_.__as<__backend_ptr_t>());
        }
      }

      //! Starts the work stored in `this`.
      void start() & noexcept
      {
        auto& __sched_impl = __preallocated_.__as<__backend_ptr_t>();
        auto  __impl       = std::move(__sched_impl);
        std::destroy_at(&__sched_impl);
        __holds_backend_ = false;

        bool const __stop_requested = __rcvr_.__register_stop_callback();
        if (__stop_requested)
        {
          __rcvr_.set_stopped();
          return;
        }
        __impl->schedule(__rcvr_, __preallocated_.__as_storage());
      }

      //! Object that receives completion from the work described by the sender.
      __receiver_proxy<_Rcvr> __rcvr_;

      //! Preallocated space for storing the operation state on the
      //! implementation size. We also store here the backend interface for the
      //! scheduler before we actually start the operation.
      __aligned_storage<STDEXEC_PARALLEL_SCHEDULER_SCHEDULE_OP_SIZE,
                        STDEXEC_PARALLEL_SCHEDULER_SCHEDULE_OP_ALIGN>
        __preallocated_;

      //! Whether `__preallocated_` still holds the scheduler implementation.
      bool __holds_backend_ = true;
    };
  }  // namespace __detail

  //! The sender used to schedule new work in the system context.
  class __parallel_sender
  {
   public:
    //! Marks this type as being a sender
    using sender_concept = sender_tag;

    //! Implementation __detail. Constructs the sender to wrap `__impl`.
    explicit __parallel_sender(__detail::__backend_ptr_t __impl)
      : __sched_{std::move(__impl)}
    {}

    //! Declares the completion signals sent by `this`.
    template <class>
    static consteval auto get_completion_signatures() noexcept
    {
      return completion_signatures<set_value_t(),
                                   set_stopped_t(),
                                   set_error_t(std::exception_ptr)>();
    }

    //! Gets the environment of this sender.
    [[nodiscard]]
    auto get_env() const noexcept -> __detail::__parallel_scheduler_env
    {
      return {__sched_};
    }

    //! Value completion happens on the parallel scheduler.
    [[nodiscard]]
    auto query(get_completion_scheduler_t<set_value_t>) const noexcept -> parallel_scheduler;

    //! Connects `__self` to `__rcvr`, returning the operation state containing
    //! the work to be done.
    template <receiver _Rcvr>
    auto connect(_Rcvr __rcvr) && noexcept -> __detail::__system_op<_Rcvr>
    {
      return {std::move(__rcvr), std::move(__sched_)};
    }

    template <receiver _Rcvr>
    auto connect(_Rcvr __rcvr) const & noexcept -> __detail::__system_op<_Rcvr>
    {
      return {std::move(__rcvr), __sched_};
    }

   private:
    //! The underlying implementation of the system scheduler.
    __detail::__backend_ptr_t __sched_;
  };

  //! A scheduler that can add work to the system context.
  class parallel_scheduler
  {
   public:
    using scheduler_concept = scheduler_tag;

    parallel_scheduler() = delete;

    //! Returns `true` iff `*this` refers to the same scheduler as the argument.
    auto operator==(parallel_scheduler const &) const noexcept -> bool = default;

    //! Returns the forward progress guarantee of `this`.
    [[nodiscard]]
    auto query(get_forward_progress_guarantee_t) const noexcept -> forward_progress_guarantee;

    //! Returns the execution domain of `this`.
    [[nodiscard]]
    auto query(get_completion_domain_t<set_value_t>) const noexcept -> __parallel_scheduler_domain
    {
      return {};
    }

    //! Schedules new work, returning the sender that signals the start of the
    //! work.
    [[nodiscard]]
    auto schedule() const noexcept -> __parallel_sender
    {
      return __parallel_sender{__impl_};
    }

   private:
    template <bool, sender, std::integral, class, bool>
    friend class __parallel_bulk_sender;

    template <class _Tag>
    friend auto __detail::__make_parallel_scheduler_from(_Tag, __detail::__backend_ptr_t) noexcept
      -> parallel_scheduler;

    //! Implementation __detail. Constructs the scheduler to wrap `__impl`.
    explicit parallel_scheduler(__detail::__backend_ptr_t&& __impl)
      : __impl_(std::move(__impl))
    {}

    //! The underlying implementation of the scheduler.
    __detail::__backend_ptr_t __impl_;
  };

  //////////////////////////////////////////////////////////////////////////////
  // bulk

  namespace __detail
  {
    template <class _Ty>
    auto __make_parallel_scheduler_from(_Ty, __backend_ptr_t __impl) noexcept -> parallel_scheduler
    {
      return parallel_scheduler{std::move(__impl)};
    }

    //! Helper that knows how to store the values sent by `_Previous` and pass
    //! them to bulk item calls or to the completion signal. This represents the
    //! base class that abstracts the storage of the values sent by the previous
    //! sender. Derived class will properly implement the receiver methods.
    template <class _Previous, class _Env>
    struct __forward_args_receiver : parallel_scheduler_replacement::bulk_item_receiver_proxy
    {
      using __storage_t = __detail::__sender_data_t<_Previous, _Env>;

      //! Storage for the arguments received from the previous sender.
      __manual_lifetime<__storage_t> __arguments_;
    };

    //! Derived class that properly forwards the arguments received from
    //! `_Previous` to the receiver methods. Uses the storage defined in the
    //! base class. No extra data is added here.
    template <class _Previous, class _BulkState, class... _As>
    struct __typed_forward_args_receiver
      : __forward_args_receiver<_Previous, env_of_t<typename _BulkState::__rcvr_t>>
    {
      using __rcvr_t  = _BulkState::__rcvr_t;
      using __base_t  = __forward_args_receiver<_Previous, env_of_t<__rcvr_t>>;
      using __tuple_t = __decayed_tuple<_As...>;
      using __fun_t   = _BulkState::__fun_t;

      //! Whether calling the bulk functor can throw.
      static constexpr bool __nothrow_fun =
        _BulkState::__is_unchunked
          ? __nothrow_callable<__fun_t&, size_t, __decay_t<_As>&...>
          : __nothrow_callable<__fun_t&, size_t, size_t, __decay_t<_As>&...>;

      //! Stores `__as` in the base class storage, with the right types.
      explicit __typed_forward_args_receiver(_As&&... __as)
      {
        __base_t::__arguments_.__construct(__no_init);
        __base_t::__arguments_.__get().template emplace<__tuple_t>(std::forward<_As>(__as)...);
      }

      //! Calls `set_value()` on the final receiver of the bulk operation, using
      //! the values from the previous sender. They are sent from the operation
      //! state, which destroys them (see `__system_bulk_op`). Moving them out
      //! first would destroy what was moved from after the operation completes,
      //! on the thread that completes it, maybe after the receiver's owner is
      //! done with the operation.
      void set_value() noexcept override
      {
        auto __state = reinterpret_cast<_BulkState*>(this);
        if constexpr (!__nothrow_fun)
        {
          if (__state->__exception_)
          {
            __typed_forward_args_receiver::set_error(std::move(__state->__exception_));
            return;
          }
        }
        // __visit passes the receiver, then the tuple of values.
        auto const __send = [](auto&& __rcvr, auto&& __values) noexcept
        {
          STDEXEC::__apply(STDEXEC::set_value,
                           static_cast<decltype(__values)&&>(__values),
                           static_cast<decltype(__rcvr)&&>(__rcvr));
        };
        __visit(__send, std::move(__base_t::__arguments_.__get()), std::move(__state->__rcvr_));
      }

      //! Calls `set_error()` on the final receiver of the bulk operation,
      //! passing `__ex`.
      void set_error(std::exception_ptr __ex) noexcept override
      {
        auto __state = reinterpret_cast<_BulkState*>(this);
        STDEXEC::set_error(std::move(__state->__rcvr_), std::move(__ex));
      }

      //! Calls `set_stopped()` on the final receiver of the bulk operation.
      void set_stopped() noexcept override
      {
        auto __state = reinterpret_cast<_BulkState*>(this);
        STDEXEC::set_stopped(std::move(__state->__rcvr_));
      }

      //! Calls the bulk functor passing `__index` and the values from the
      //! previous sender.
      void execute(size_t __begin, size_t __end) noexcept override
      {
        if constexpr (__nothrow_fun)
        {
          __execute(__begin, __end);
        }
        else
        {
          STDEXEC_TRY
          {
            __execute(__begin, __end);
          }
          STDEXEC_CATCH_ALL
          {
            // Only the first exception is kept; it is reported from
            // `set_value()` once all the bulk work has completed.
            auto __state = reinterpret_cast<_BulkState*>(this);
            if (!__state->__has_exception_.exchange(true, __std::memory_order_relaxed))
            {
              __state->__exception_ = std::current_exception();
            }
          }
        }
      }

     private:
      void __execute(size_t __begin, size_t __end) noexcept(__nothrow_fun)
      {
        auto __state = reinterpret_cast<_BulkState*>(this);
        if constexpr (_BulkState::__is_unchunked)
        {
          (void) __end;  // not used
          // If we are not parallelizing, we need to run all the iterations
          // sequentially.
          size_t __increments = 1;
          if constexpr (!_BulkState::__parallelize)
          {
            __increments = __state->__size_ > 0 ? static_cast<size_t>(__state->__size_) : size_t{0};
          }
          for (size_t __i = __begin; __i < __begin + __increments; __i++)
          {
            __visit([&](auto& __values) { STDEXEC::__apply(__state->__fun_, __values, __i); },
                    __base_t::__arguments_.__get());
          }
        }
        else
        {
          // If we are not parallelizing, we need to pass the entire range to
          // the functor.
          if constexpr (!_BulkState::__parallelize)
          {
            __begin = 0;
            __end   = __state->__size_ > 0 ? static_cast<size_t>(__state->__size_) : size_t{0};
          }
          if (__begin == __end)
          {
            return;
          }
          __visit([&](auto& __values)
                  { STDEXEC::__apply(__state->__fun_, __values, __begin, __end); },
                  __base_t::__arguments_.__get());
        }
      }

     protected:
      void __query_env(__type_index __query_type,
                       __type_index __value_type,
                       void*        __dest) const noexcept override
      {
        if (__query_type == __mtypeid<get_stop_token_t>)
        {
          __query(get_stop_token, __value_type, __dest);
        }
      }

     private:
      void __query(get_stop_token_t, __type_index __value_type, void* __dest) const noexcept
      {
        auto __state         = reinterpret_cast<_BulkState const *>(this);
        using __stop_token_t = stop_token_of_t<env_of_t<__rcvr_t>>;
        if constexpr (std::is_same_v<inplace_stop_token, __stop_token_t>)
        {
          using __dest_t = std::optional<inplace_stop_token>;
          if (__value_type == __mtypeid<inplace_stop_token>)
          {
            *static_cast<__dest_t*>(__dest) = get_stop_token(STDEXEC::get_env(__state->__rcvr_));
          }
        }
      }
    };

    //! The state needed to execute the bulk sender created from system context,
    //! minus the preallocates space. The preallocated space is obtained by
    //! calling the `__prepare_storage_for_backend` function pointer.
    template <sender        _Previous,
              std::integral _Size,
              class _Fn,
              class _Rcvr,
              bool _IsUnchunked,
              bool _Parallelize>
    struct __bulk_state_base
    {
      using __rcvr_t                       = _Rcvr;
      using __fun_t                        = _Fn;
      using __forward_args_helper_t        = __forward_args_receiver<_Previous, env_of_t<__rcvr_t>>;
      static constexpr bool __is_unchunked = _IsUnchunked;
      static constexpr bool __parallelize  = _Parallelize;

      //! Storage for the arguments and the helper needed to pass the arguments
      //! from the previous bulk sender to the bulk functor and receiver. Needs
      //! to be the first member, to easier the convertion between
      //! `__forward_args_helper_` and `this`.
      alignas(__forward_args_helper_t) unsigned char __forward_args_helper_[sizeof(
        __forward_args_helper_t)]{};

      //! The function to be executed to perform the bulk work.
      STDEXEC_ATTRIBUTE(no_unique_address)
      _Fn __fun_;
      //! The receiver object that receives completion from the work described
      //! by the sender.
      STDEXEC_ATTRIBUTE(no_unique_address)
      _Rcvr __rcvr_;

      //! Function that prepares the preallocated storage for calling the
      //! backend. It is null once it has been called.
      std::span<std::byte> (*__prepare_storage_for_backend)(__bulk_state_base*){nullptr};
      //! The size of the bulk operation.
      _Size __size_;

      //! Set by the first bulk item call that throws.
      __std::atomic<bool> __has_exception_{false};
      //! The exception thrown by the first bulk item call that throws.
      std::exception_ptr __exception_;

      //! The object in `__forward_args_helper_` that holds the values sent by
      //! the previous sender, once there is one. The operation state destroys it.
      __forward_args_helper_t* __forward_args_{nullptr};

      __bulk_state_base(_Fn&& __fun, _Rcvr&& __rcvr, _Size __size)
        : __fun_{std::move(__fun)}
        , __rcvr_{std::move(__rcvr)}
        , __size_{__size}
      {}
    };

    //! Receiver that is used in "bulk" to connect to the input sender of the
    //! bulk operation.
    template <class _BulkState, sender _Previous>
    struct __bulk_intermediate_receiver
    {
      //! Declare that this is a `receiver`.
      using receiver_concept = receiver_tag;
      using __rcvr_t         = _BulkState::__rcvr_t;

      //! Object that holds the relevant data for the entire bulk operation.
      _BulkState& __state_;
      //! The underlying implementation of the scheduler we are using.
      __backend_ptr_t __sched_{nullptr};

      template <class... _As>
      void set_value(_As&&... __as) noexcept
      {
        auto st = get_stop_token(STDEXEC::get_env(__state_.__rcvr_));
        if (st.stop_requested())
        {
          STDEXEC::set_stopped(static_cast<__rcvr_t&&>(__state_.__rcvr_));
          return;
        }

        STDEXEC_TRY
        {
          // Store the input data in the shared state. Could throw if the types
          // are not nothrow decay-copyable.
          using __typed_forward_args_receiver_t =
            __typed_forward_args_receiver<_Previous, _BulkState, _As...>;
          auto __r = ::new (&__state_.__forward_args_helper_)
            __typed_forward_args_receiver_t(std::forward<_As>(__as)...);
          __state_.__forward_args_ = __r;

          auto __scheduler = __sched_;
          auto __size = __state_.__size_ > 0 ? static_cast<size_t>(__state_.__size_) : size_t{0};

          auto __storage = __state_.__prepare_storage_for_backend(&__state_);
          // This might destroy the `this` object.

          // Schedule the bulk work on the system scheduler. This will invoke
          // `execute` on our receiver multiple times, and then a completion
          // signal (e.g., `set_value`).
          if constexpr (_BulkState::__is_unchunked)
          {
            __scheduler->schedule_bulk_unchunked(_BulkState::__parallelize ? __size : 1,
                                                 *__r,
                                                 __storage);
          }
          else
          {
            __scheduler->schedule_bulk_chunked(_BulkState::__parallelize ? __size : 1,
                                               *__r,
                                               __storage);
          }
        }
        STDEXEC_CATCH_ALL
        {
          if constexpr (!__nothrow_decay_copyable<_As...>)
          {
            STDEXEC::set_error(std::move(__state_.__rcvr_), std::current_exception());
            return;
          }
        }
      }

      //! Invoked when the previous sender completes with "stopped" to stop the
      //! entire work.
      void set_stopped() noexcept
      {
        STDEXEC::set_stopped(std::move(__state_.__rcvr_));
      }

      //! Invoked when the previous sender completes with error to forward the
      //! error to the connected receiver.
      template <class _Error>
      void set_error(_Error&& __error) noexcept
      {
        STDEXEC::set_error(std::move(__state_.__rcvr_), std::forward<_Error>(__error));
      }

      //! Gets the environment of this receiver; returns the environment of the
      //! connected receiver.
      [[nodiscard]]
      auto get_env() const noexcept -> env_of_t<__rcvr_t>
      {
        return STDEXEC::get_env(__state_.__rcvr_);
      }
    };

    //! The operation state object for the system bulk sender.
    template <bool          _IsUnchunked,
              sender        _Previous,
              std::integral _Size,
              class _Fn,
              class _Rcvr,
              bool _Parallelize>
    struct __system_bulk_op
      : __bulk_state_base<_Previous, _Size, _Fn, _Rcvr, _IsUnchunked, _Parallelize>
    {
      //! The type that holds the state of the bulk operation.
      using __bulk_state_base_t =
        __bulk_state_base<_Previous, _Size, _Fn, _Rcvr, _IsUnchunked, _Parallelize>;

      //! The type of the receiver that will be connected to the previous
      //! sender.
      using __intermediate_receiver_t =
        __bulk_intermediate_receiver<__bulk_state_base_t, _Previous>;

      //! The type of inner operation state, which is the result of connecting
      //! the previous sender to the bulk intermediate receiver.
      using __inner_op_state = connect_result_t<_Previous, __intermediate_receiver_t>;

      static constexpr size_t _PreallocatedSize = STDEXEC::__umax(
        {size_t(STDEXEC_PARALLEL_SCHEDULER_BULK_SCHEDULE_OP_SIZE), sizeof(__inner_op_state)});
      static constexpr size_t _PreallocatedAlign = STDEXEC::__umax(
        {size_t(STDEXEC_PARALLEL_SCHEDULER_BULK_SCHEDULE_OP_ALIGN), alignof(__inner_op_state)});

      //! Preallocated space for storing the inner operation state, and then
      //! storage space for the backend call.
      __aligned_storage<_PreallocatedSize, _PreallocatedAlign> __preallocated_;

      //! Destroys the inner operation state object, and returns the
      //! preallocated storage for it to be used by the backend.
      static auto
      __prepare_storage_for_backend_impl(__bulk_state_base_t* __base) -> std::span<std::byte>
      {
        auto* __self = static_cast<__system_bulk_op*>(__base);
        // We don't need anymore the storage for the previous operation state.
        __self->__preallocated_.template __as<__inner_op_state>().~__inner_op_state();
        // Say that it is gone (see the destructor).
        __self->__prepare_storage_for_backend = nullptr;
        // Reuse the preallocated storage for the backend.
        return __self->__preallocated_.__as_storage();
      }

      //! Constructs `this` from `__snd` and `__rcvr`, using the object returned
      //! by `__initFunc` to start the operation.
      //!
      //! Using a functor to initialize the operation state allows the use of
      //! `this` to get the underlying implementation object.
      //!
      //! `_Snd` is a `__parallel_bulk_sender`.
      template <class _Snd, class _InitF>
      __system_bulk_op(_Snd&& __snd, _Rcvr&& __rcvr, _InitF&& __initFunc)
        : __bulk_state_base_t{std::move(__snd.__fun_), std::move(__rcvr), __snd.__size_}
      {
        // Write the function that prepares the storage for the backend.
        __bulk_state_base_t::__prepare_storage_for_backend =
          &__system_bulk_op::__prepare_storage_for_backend_impl;

        // Start using the preallocated buffer to store the inner operation
        // state.
        new (__preallocated_.__as_ptr()) __inner_op_state(static_cast<_InitF&&>(__initFunc)(*this));
      }

      __system_bulk_op(__system_bulk_op const &)                    = delete;
      __system_bulk_op(__system_bulk_op&&)                          = delete;
      auto operator=(__system_bulk_op const &) -> __system_bulk_op& = delete;
      auto operator=(__system_bulk_op&&) -> __system_bulk_op&       = delete;

      //! Destroys what the storage still holds: the inner operation state,
      //! unless the previous sender completed with a value (it is still there if
      //! the previous sender completed with an error or stopped, or the operation
      //! was not started), and the values that the previous sender sent.
      ~__system_bulk_op()
      {
        if (__bulk_state_base_t::__prepare_storage_for_backend != nullptr)
        {
          std::destroy_at(&__preallocated_.template __as<__inner_op_state>());
        }
        if (auto* __args = __bulk_state_base_t::__forward_args_)
        {
          __args->__arguments_.__destroy();
          std::destroy_at(__args);
        }
      }

      //! Starts the work stored in `*this`.
      void start() & noexcept
      {
        // Start previous operation state. Bulk operation will be started when
        // the previous sender completes.
        STDEXEC::start(__preallocated_.template __as<__inner_op_state>());
      }
    };
  }  // namespace __detail

  //! The sender used to schedule bulk work in the system context.
  template <bool _IsUnchunked, sender _Previous, std::integral _Size, class _Fn, bool _Parallelize>
  class __parallel_bulk_sender
  {
    template <bool, sender, std::integral, class, class, bool>
    friend struct __detail::__system_bulk_op;

   public:
    //! Marks this type as being a sender
    using sender_concept = sender_tag;

    //! Constructs `this`.
    __parallel_bulk_sender(parallel_scheduler __sched,
                           _Previous          __previous,
                           _Size              __size,
                           _Fn&&              __fun)
      : __sched_{__sched.__impl_}
      , __previous_{std::move(__previous)}
      , __size_{std::move(__size)}
      , __fun_{std::move(__fun)}
    {}

    //! Gets the environment of this sender.
    [[nodiscard]]
    auto get_env() const noexcept -> __detail::__parallel_scheduler_env
    {
      return {__sched_};
    }

    template <class _Op>
    struct __connect_fn
    {
      _Previous                 __previous;
      __detail::__backend_ptr_t __sched;

      auto operator()(_Op& __op) && noexcept
      {
        using __receiver_t = _Op::__intermediate_receiver_t;
        return STDEXEC::connect(std::move(__previous), __receiver_t{__op, std::move(__sched)});
      }
    };

    //! Connects `__self` to `__rcvr`, returning the operation state containing
    //! the work to be done.
    template <receiver _Rcvr>
    auto connect(_Rcvr __rcvr) && noexcept(__nothrow_move_constructible<_Rcvr>)
      -> __detail::__system_bulk_op<_IsUnchunked, _Previous, _Size, _Fn, _Rcvr, _Parallelize>
    {
      using __res_t =
        __detail::__system_bulk_op<_IsUnchunked, _Previous, _Size, _Fn, _Rcvr, _Parallelize>;
      return {
        std::move(*this),
        std::move(__rcvr),
        __connect_fn<__res_t>{std::move(__previous_), std::move(__sched_)}
      };
    }

    //! Gets the completion signatures for this sender.
    template <__decays_to<__parallel_bulk_sender> _Self, class... _Env>
    static consteval auto get_completion_signatures()
    {
      using __cv_previous_t = __copy_cvref_t<_Self, _Previous>;
      auto __completions    = STDEXEC::get_completion_signatures<__cv_previous_t, _Env...>();
      // The intermediate receiver completes with set_stopped if the connected
      // receiver's stop token has a stop request when the input completes.
      return STDEXEC::__concat_completion_signatures(__completions,
                                                     completion_signatures<set_stopped_t()>(),
                                                     __eptr_completion_t());
    }

   private:
    //! The underlying implementation of the scheduler we are using.
    __detail::__backend_ptr_t __sched_{nullptr};
    //! The previous sender, the one that produces the input value for the bulk
    //! function.
    _Previous __previous_;
    //! The size of the bulk operation.
    _Size __size_;
    //! The function to be executed to perform the bulk work.
    STDEXEC_ATTRIBUTE(no_unique_address)
    _Fn __fun_;
  };

  inline auto get_parallel_scheduler() -> parallel_scheduler
  {
    auto __impl = parallel_scheduler_replacement::query_parallel_scheduler_backend();
    if (!__impl)
    {
      STDEXEC_THROW(std::runtime_error{"No system context implementation found"});
    }
    return __detail::__make_parallel_scheduler_from(set_value, std::move(__impl));
  }

  [[deprecated("get_system_scheduler has been renamed get_parallel_scheduler")]]
  inline auto get_system_scheduler() -> parallel_scheduler
  {
    return get_parallel_scheduler();
  }

  inline auto __parallel_sender::query(get_completion_scheduler_t<set_value_t>) const noexcept
    -> parallel_scheduler
  {
    return __detail::__make_parallel_scheduler_from(set_value_t{}, __sched_);
  }

  inline auto parallel_scheduler::query(get_forward_progress_guarantee_t) const noexcept
    -> forward_progress_guarantee
  {
    return forward_progress_guarantee::parallel;
  }

  struct __transform_parallel_bulk_sender
  {
    template <class _Data, class _Previous>
    auto operator()(bulk_chunked_t, _Data&& __data, _Previous&& __previous) const noexcept
    {
      auto [__pol, __shape, __fn]  = static_cast<_Data&&>(__data);
      using __policy_t             = std::remove_cvref_t<decltype(__pol.__get())>;
      constexpr bool __parallelize = std::same_as<__policy_t, parallel_policy>
                                  || std::same_as<__policy_t, parallel_unsequenced_policy>;
      return __parallel_bulk_sender<false,
                                    _Previous,
                                    decltype(__shape),
                                    decltype(__fn),
                                    __parallelize>{__sched_,
                                                   static_cast<_Previous&&>(__previous),
                                                   __shape,
                                                   std::move(__fn)};
    }

    template <class _Data, class _Previous>
    auto operator()(bulk_unchunked_t, _Data&& __data, _Previous&& __previous) const noexcept
    {
      auto [__pol, __shape, __fn]  = static_cast<_Data&&>(__data);
      using __policy_t             = std::remove_cvref_t<decltype(__pol.__get())>;
      constexpr bool __parallelize = std::same_as<__policy_t, parallel_policy>
                                  || std::same_as<__policy_t, parallel_unsequenced_policy>;
      return __parallel_bulk_sender<true,
                                    _Previous,
                                    decltype(__shape),
                                    decltype(__fn),
                                    __parallelize>{__sched_,
                                                   static_cast<_Previous&&>(__previous),
                                                   __shape,
                                                   std::move(__fn)};
    }

    parallel_scheduler __sched_;
  };

  template <__bulk_chunked_or_unchunked _Sender, class _Env>
  constexpr auto __parallel_scheduler_domain::transform_sender(set_value_t,
                                                               _Sender&&    __sndr,
                                                               _Env const & __env) const noexcept
  {
    if constexpr (__completes_on<_Sender, parallel_scheduler, _Env>)
    {
      auto __sched = get_completion_scheduler<set_value_t>(get_env(__sndr), __env);
      return __apply(__transform_parallel_bulk_sender{__sched}, static_cast<_Sender&&>(__sndr));
    }
    else
    {
      return __not_a_sender<
        _WHAT_(CANNOT_DISPATCH_THE_BULK_ALGORITHM_TO_THE_PARALLEL_SCHEDULER),
        _WHY_(BECAUSE_THERE_IS_NO_PARALLEL_SCHEDULER_IN_THE_ENVIRONMENT),
        _WHERE_(_IN_ALGORITHM_, tag_of_t<_Sender>),
        _TO_FIX_THIS_ERROR_(
          ADD_A_CONTINUES_ON_TRANSITION_TO_THE_PARALLEL_SCHEDULER_BEFORE_THE_BULK_ALGORITHM),
        _WITH_SENDER_(_Sender),
        _WITH_ENVIRONMENT_(_Env)>();
    }
  }
}  // namespace STDEXEC

#  include "__epilogue.hpp"

#  if defined(STDEXEC_PARALLEL_SCHEDULER_HEADER_ONLY) || STDEXEC_USE_MODULES()
#    define STDEXEC_PARALLEL_SCHEDULER_INLINE inline
#    include "__parallel_scheduler_default_impl_entry.hpp"
#  elif defined(STDEXEC_SYSTEM_CONTEXT_HEADER_ONLY)
#    if STDEXEC_MSVC()
#      pragma message("WARNING: STDEXEC_SYSTEM_CONTEXT_HEADER_ONLY has been renamed to "           \
                      "STDEXEC_PARALLEL_SCHEDULER_HEADER_ONLY.")
#    else
#      warning "STDEXEC_SYSTEM_CONTEXT_HEADER_ONLY has been renamed to "                           \
             "STDEXEC_PARALLEL_SCHEDULER_HEADER_ONLY."
#    endif
#    define STDEXEC_PARALLEL_SCHEDULER_HEADER_ONLY
#    define STDEXEC_PARALLEL_SCHEDULER_INLINE inline
#    include "__parallel_scheduler_default_impl_entry.hpp"
#  endif
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
