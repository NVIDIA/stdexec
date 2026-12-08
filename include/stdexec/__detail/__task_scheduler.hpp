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
#  include "__any.hpp"
#  include "__bulk.hpp"
#  include "__concepts.hpp"
#  include "__diagnostics.hpp"
#  include "__domain.hpp"
#  include "__env.hpp"
#  include "__just.hpp"
#  include "__memory.hpp"
#  include "__meta.hpp"
#  include "__parallel_scheduler_backend.hpp"
#  include "__schedulers.hpp"
#  include "__scope.hpp"
#  include "__transform_completion_signatures.hpp"
#  include "__typeinfo.hpp"
#  include "__variant.hpp"  // IWYU pragma: keep for __variant

#  if !STDEXEC_USE_MODULES()
#    include <cstddef>
#    include <cstdint>

#    include <exception>
#    include <span>
#    include <utility>
#  endif

#  ifndef STDEXEC_TASK_SCHEDULE_OPSTATE_SIZE
#    define STDEXEC_TASK_SCHEDULE_OPSTATE_SIZE 72
#  endif
#  ifndef STDEXEC_TASK_SCHEDULE_OPSTATE_ALIGN
#    define STDEXEC_TASK_SCHEDULE_OPSTATE_ALIGN 8
#  endif
#  ifndef STDEXEC_TASK_BULK_SCHEDULE_OPSTATE_SIZE
#    define STDEXEC_TASK_BULK_SCHEDULE_OPSTATE_SIZE 152
#  endif
#  ifndef STDEXEC_TASK_BULK_SCHEDULE_OPSTATE_ALIGN
#    define STDEXEC_TASK_BULK_SCHEDULE_OPSTATE_ALIGN 8
#  endif

#  include "__prologue.hpp"

STDEXEC_PRAGMA_IGNORE_GNU("-Warray-bounds")

// NOLINTBEGIN(bugprone-derived-method-shadowing-base-method)

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  namespace __task
  {
    using namespace parallel_scheduler_replacement;

    // Makes a type dependent so that naming it does not require completeness.
    template <class _Ty, class...>
    struct __defer
    {
      using __t = _Ty;
    };

    // The concrete type-erased sender returned by task_scheduler::schedule()
    template <class _TaskSched = task_scheduler>
    struct __sender_;
    template <class _Sndr, class _TaskSched = task_scheduler>
    struct __bulk_sender;

    template <class _BulkTag, class _Policy, class _Fn, class _Rcvr, class _Values>
    struct __bulk_state;

    template <class _BulkTag, class _Policy, class _Fn, class _Rcvr, class _Values>
    struct __bulk_receiver;

    class __opstate_handle
    {
      using __start_fn_t_  = void (*)(void*) noexcept;
      using __delete_fn_t_ = void (*)(void*) noexcept;

     public:
      constexpr __opstate_handle(void*          __ptr,
                                 __start_fn_t_  __start,
                                 __delete_fn_t_ __delete) noexcept
        : __ptr_(__ptr)
        , __start_(__start)
        , __delete_(__delete)
      {}

      __opstate_handle(__opstate_handle const &) = delete;

      __opstate_handle& operator=(__opstate_handle const &) = delete;

      constexpr void start() & noexcept
      {
        STDEXEC_ASSERT(__ptr_ && __start_ && __delete_);
        auto __ptr   = std::exchange(__ptr_, nullptr);
        auto __start = std::exchange(__start_, nullptr);
        __delete_    = nullptr;
        __start(__ptr);
      }

      constexpr void destroy() & noexcept
      {
        if (__ptr_ == nullptr)
        {
          return;
        }
        STDEXEC_ASSERT(__ptr_ && __start_ && __delete_);
        auto __ptr    = std::exchange(__ptr_, nullptr);
        __start_      = nullptr;
        auto __delete = std::exchange(__delete_, nullptr);
        __delete(__ptr);
      }

     private:
      void*          __ptr_;
      __start_fn_t_  __start_;
      __delete_fn_t_ __delete_;
    };

    template <class _Base>
    struct __itask_scheduler_backend;

    template <class _Base>
    using __itask_scheduler_base_t =
      __any::__interface_base<__itask_scheduler_backend,
                              _Base,
                              __any::__extends<__iparallel_scheduler_backend,
                                               __any::__icopyable,
                                               __any::__iequality_comparable>>;

    template <class _Base>
    struct __itask_scheduler_backend : __itask_scheduler_base_t<_Base>
    {
      using __itask_scheduler_base_t<_Base>::__itask_scheduler_base_t;

      // NOLINTBEGIN(modernize-use-override)
      [[nodiscard]]
      virtual constexpr auto query(get_forward_progress_guarantee_t) const noexcept  //
        -> forward_progress_guarantee
      {
        return get_forward_progress_guarantee(__any::__value(*this));
      }

      [[nodiscard]]
      virtual constexpr auto __connect(parallel_scheduler_replacement::receiver_proxy& __rcvr_proxy,
                                       std::span<std::byte> __storage) -> __opstate_handle
      {
        return __any::__value(*this).__connect(__rcvr_proxy, __storage);
      }
      // NOLINTEND(modernize-use-override)
    };

    template <class _Dep = void>
    struct __any_task_scheduler
    {
      using __base_t =
        typename __detail::__deferred_any<_Dep, __task::__itask_scheduler_backend>::__t;

      struct __backend final : __base_t
      {
        using __base_t::__base_t;
      };
    };

    ////////////////////////////////////////////////////////////////////////////
    // __env
    struct __unstoppable_env : __detail::__proxy_env
    {
      using __detail::__proxy_env::query;

      [[nodiscard]]
      constexpr auto query(get_stop_token_t) const noexcept -> never_stop_token
      {
        return never_stop_token{};
      }
    };

    ////////////////////////////////////////////////////////////////////////////
    // __just_with_scheduler
    template <class _Sch>
    struct __just_with_scheduler
    {
     private:
      struct __env
      {
        template <class... _Env>
          requires __callable<get_completion_scheduler_t<set_value_t>, _Sch const &, _Env...>
        [[nodiscard]]
        constexpr auto
        query(get_completion_scheduler_t<set_value_t>, _Env const &... __envs) const noexcept
        {
          return get_completion_scheduler<set_value_t>(__sch_,
                                                       static_cast<_Env const &>(__envs)...);
        }

        _Sch const & __sch_;
      };

     public:
      using sender_concept = sender_tag;

      template <class _Rcvr>
      [[nodiscard]]
      constexpr auto connect(_Rcvr __rcvr) const noexcept
      {
        return STDEXEC::connect(just(), static_cast<_Rcvr&&>(__rcvr));
      }

      template <class>
      static consteval auto get_completion_signatures() noexcept
      {
        return completion_signatures<set_value_t()>{};
      }

      [[nodiscard]]
      constexpr auto get_env() const noexcept -> __env
      {
        return {__sch_};
      }

      _Sch const & __sch_;
    };

    template <class _Sch>
    STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE __just_with_scheduler(_Sch) -> __just_with_scheduler<_Sch>;

    template <bool _Unstoppable>
    using __env_t = __if_c<_Unstoppable, __unstoppable_env, __detail::__proxy_env>;
  }  // namespace __task

  struct _CANNOT_DISPATCH_BULK_ALGORITHM_TO_TASK_SCHEDULER_BECAUSE_THERE_IS_NO_TASK_SCHEDULER_IN_THE_ENVIRONMENT;
  struct _ADD_A_CONTINUES_ON_TRANSITION_TO_THE_TASK_SCHEDULER_BEFORE_THE_BULK_ALGORITHM;

  struct task_scheduler_domain : default_domain
  {
    template <__sender_for _Sndr, class _Env, class _BulkTag = tag_of_t<_Sndr>>
      requires __one_of<_BulkTag, bulk_chunked_t, bulk_unchunked_t>
    [[nodiscard]]
    static constexpr auto transform_sender(set_value_t, _Sndr&& __sndr, _Env const & __env)
    {
      using __sched_t = __call_result_or_t<get_completion_scheduler_t<set_value_t>,
                                           __not_a_scheduler<>,
                                           env_of_t<_Sndr>,
                                           _Env const &>;

      if constexpr (!__same_as<__sched_t, task_scheduler>)
      {
        return __not_a_sender<
          _WHERE_(_IN_ALGORITHM_, _BulkTag),
          _WHAT_(
            _CANNOT_DISPATCH_BULK_ALGORITHM_TO_TASK_SCHEDULER_BECAUSE_THERE_IS_NO_TASK_SCHEDULER_IN_THE_ENVIRONMENT),
          _TO_FIX_THIS_ERROR_(
            _ADD_A_CONTINUES_ON_TRANSITION_TO_THE_TASK_SCHEDULER_BEFORE_THE_BULK_ALGORITHM),
          _WITH_SENDER_(_Sndr),
          _WITH_ENVIRONMENT_(_Env)>{};
      }
      else
      {
        auto __sch = get_completion_scheduler<set_value_t>(get_env(__sndr), __env);
        return __task::__bulk_sender<_Sndr, task_scheduler>{static_cast<_Sndr&&>(__sndr),
                                                            std::move(__sch)};
      }
    }
  };

  //! @brief A type-erased scheduler.
  //!
  //! The `task_scheduler` struct is implemented in terms of a backend type
  //! derived from @c parallel_scheduler_backend, providing a type-erased
  //! interface for scheduling tasks. It exposes query functions to retrieve the
  //! completion scheduler and domain.
  //!
  //! @see parallel_scheduler_backend
  template <class _Dep>
  class __task_scheduler_<_Dep>::type
  {
    using __backend_t = typename __task::__any_task_scheduler<_Dep>::__backend;

    template <class _Sch, class _Alloc>
    class __backend_for;

   public:
    using scheduler_concept = scheduler_tag;

    template <__not_same_as<task_scheduler> _Sch, class _Alloc = std::allocator<_Sch>>
      requires __infallible_scheduler<_Sch, __task::__env_t<true>>
    constexpr explicit type(_Sch __sch, _Alloc const & __alloc = {})
      : __backend_(
          __backend_for<_Sch, typename std::allocator_traits<_Alloc>::template rebind_alloc<_Sch>>{
            std::move(__sch),
            STDEXEC::__rebind_allocator<_Sch>(__alloc)},
          STDEXEC::__rebind_allocator<__backend_for<_Sch, _Alloc>>(__alloc))
    {}

    [[nodiscard]]
    constexpr auto schedule() const noexcept -> __task::__sender_<type>;

    [[nodiscard]]
    bool operator==(type const & __rhs) const noexcept = default;

    [[nodiscard]]
    constexpr auto query(get_forward_progress_guarantee_t) const noexcept  //
      -> forward_progress_guarantee
    {
      return __backend_.query(get_forward_progress_guarantee);
    }

    [[nodiscard]]
    constexpr auto query(get_completion_scheduler_t<set_value_t>) const noexcept  //
      -> task_scheduler const &
    {
      return *this;
    }

    [[nodiscard]]
    constexpr auto query(get_completion_domain_t<set_value_t>) const noexcept
    {
      return task_scheduler_domain{};
    }

   private:
    template <class, class>
    friend struct __task::__bulk_sender;
    template <class>
    friend struct __task::__sender_;

    __backend_t __backend_;
  };

  namespace __task
  {
    //! @brief A type-erased opstate returned when connecting the result of
    //! task_scheduler::schedule() to a receiver.
    template <class _Rcvr>
    class __any_opstate
    {
      using __backend_t = typename __defer<__any_task_scheduler<>::__backend, _Rcvr>::__t;

     public:
      using operation_state_concept = operation_state_tag;

      constexpr explicit __any_opstate(__backend_t& __backend, _Rcvr __rcvr)
        : __rcvr_proxy_(std::move(__rcvr))
        , __handle_(__backend.__connect(__rcvr_proxy_, std::span{__storage_}))
      {}

      __any_opstate(__any_opstate&&) = delete;

      constexpr ~__any_opstate()
      {
        __handle_.destroy();
      }

      constexpr void start() noexcept
      {
        if (__rcvr_proxy_.__register_stop_callback())
        {
          __handle_.destroy();
          __rcvr_proxy_.set_stopped();
          return;
        }
        __handle_.start();
      }

     private:
      __detail::__receiver_proxy<_Rcvr, true> __rcvr_proxy_;
      alignas(STDEXEC_TASK_SCHEDULE_OPSTATE_ALIGN) std::byte
        __storage_[STDEXEC_TASK_SCHEDULE_OPSTATE_SIZE];
      __opstate_handle __handle_;
    };

    //! @brief A type-erased sender returned by task_scheduler::schedule().
    template <class _TaskSched>
    struct __sender_
    {
      using sender_concept = sender_tag;

      constexpr explicit __sender_(_TaskSched __sch) noexcept
        : __attrs_{std::move(__sch)}
      {}

      template <class _Rcvr>
      [[nodiscard]]
      constexpr auto connect(_Rcvr __rcvr) && -> __any_opstate<_Rcvr>
      {
        return __any_opstate<_Rcvr>(__attrs_.__sched_.__backend_, std::move(__rcvr));
      }

      template <class _Self, class _Env>
      [[nodiscard]]
      static consteval auto get_completion_signatures() noexcept
      {
        if constexpr (unstoppable_token<stop_token_of_t<_Env>>)
        {
          return completion_signatures<set_value_t()>{};
        }
        else
        {
          return completion_signatures<set_value_t(), set_stopped_t()>{};
        }
      }

      [[nodiscard]]
      constexpr auto get_env() const & noexcept -> __sched_attrs<_TaskSched> const &
      {
        return __attrs_;
      }

      // the environment refers back to this object
      constexpr auto get_env() const && = delete;

     private:
      __sched_attrs<_TaskSched> __attrs_;
    };

    //! @brief A receiver used to connect the predecessor of a bulk operation
    //! launched by a task_scheduler. Its set_value member stores the
    //! predecessor's values in the bulk operation state and then starts the
    //! bulk operation.
    template <class _BulkTag, class _Policy, class _Fn, class _Rcvr, class _Values>
    struct __bulk_receiver
    {
      using receiver_concept = receiver_tag;

      template <class... _As>
      constexpr void set_value(_As&&... __as) noexcept
      {
        STDEXEC_TRY
        {
          // Store the predecessor's values in the bulk operation state.
          using __values_t = __decayed_tuple<_As...>;
          __state_->__values_.template emplace<__values_t>(static_cast<_As&&>(__as)...);

          // Start the bulk operation.
          if constexpr (__same_as<_BulkTag, bulk_chunked_t>)
          {
            __state_->__backend_.schedule_bulk_chunked(__state_->__shape_,
                                                       *__state_,
                                                       std::span{__state_->__storage_});
          }
          else
          {
            __state_->__backend_.schedule_bulk_unchunked(__state_->__shape_,
                                                         *__state_,
                                                         std::span{__state_->__storage_});
          }
        }
        STDEXEC_CATCH_ALL
        {
          STDEXEC::set_error(std::move(__state_->__rcvr_), std::current_exception());
        }
      }

      template <class _Error>
      constexpr void set_error(_Error&& __err) noexcept
      {
        STDEXEC::set_error(std::move(__state_->__rcvr_), static_cast<_Error&&>(__err));
      }

      constexpr void set_stopped() noexcept
      {
        STDEXEC::set_stopped(std::move(__state_->__rcvr_));
      }

      [[nodiscard]]
      constexpr auto get_env() const noexcept -> env_of_t<_Rcvr>
      {
        return STDEXEC::get_env(__state_->__rcvr_);
      }

      __bulk_state<_BulkTag, _Policy, _Fn, _Rcvr, _Values>* __state_;
    };

    //! Returns a visitor (callable) used to invoke the bulk (unchunked)
    //! function with the predecessor's values, which are stored in a variant in
    //! the bulk operation state.
    template <bool _Parallelize, class _Fn>
    [[nodiscard]]
    constexpr auto __get_execute_bulk_fn(bulk_unchunked_t,
                                         _Fn&   __fn,
                                         size_t __shape,
                                         size_t __begin,
                                         size_t) noexcept
    {
      return [=, &__fn](auto& __args)
      {
        // If we are not parallelizing, we need to run all the iterations
        // sequentially.
        size_t const __increments = _Parallelize ? 1 : __shape;
        // Precompose the function with the arguments so we don't have to do it
        // every iteration.
        auto __precomposed_fn = __apply(
          [&](auto&... __as)
          {
            return [&](size_t __i) -> void
            {
              __fn(__i, __as...);
            };
          },
          __args);
        for (size_t __i = __begin; __i < __begin + __increments; ++__i)
        {
          __precomposed_fn(__i);
        }
      };
    }

    template <bool _Parallelize, class _Fn>
    struct __apply_bulk_execute
    {
      template <class... _As>
      constexpr void operator()(_As&... __as) const  //
        noexcept(__nothrow_callable<_Fn&, size_t, size_t, _As&...>)
      {
        if constexpr (_Parallelize)
        {
          __fn_(__begin_, __end_, __as...);
        }
        else
        {
          // If we are not parallelizing, we need to pass the entire range to
          // the functor.
          __fn_(size_t(0), __shape_, __as...);
        }
      }

      size_t __begin_, __end_, __shape_;
      _Fn&   __fn_;
    };

    //! Returns a visitor (callable) used to invoke the bulk (chunked) function
    //! with the predecessor's values, which are stored in a variant in the bulk
    //! operation state.
    template <bool _Parallelize, class _Fn>
    [[nodiscard]]
    constexpr auto __get_execute_bulk_fn(bulk_chunked_t,
                                         _Fn&   __fn,
                                         size_t __shape,
                                         size_t __begin,
                                         size_t __end) noexcept
    {
      return [=, &__fn](auto& __args)
      {
        __apply(__apply_bulk_execute<_Parallelize, _Fn>{__begin, __end, __shape, __fn}, __args);
      };
    }

    //! Stores the state for a bulk operation launched by a task_scheduler. A
    //! type-erased reference to this object is passed to either the
    //! task_scheduler's schedule_bulk_chunked or schedule_bulk_unchunked
    //! methods, which is expected to call execute(begin, end) on it to run the
    //! bulk operation. After the bulk operation is complete, set_value is
    //! called, which forwards the predecessor's values to the downstream
    //! receiver.
    template <class _BulkTag, class _Policy, class _Fn, class _Rcvr, class _Values>
    struct __bulk_state final
      : __detail::__receiver_proxy_base<_Rcvr, bulk_item_receiver_proxy, false, true>
    {
      using __backend_t = typename __defer<__any_task_scheduler<>::__backend, _Rcvr>::__t;

      constexpr explicit __bulk_state(_Rcvr __rcvr, size_t __shape, _Fn __fn, __backend_t __backend)
        : __bulk_state::__receiver_proxy_base(std::move(__rcvr))
        , __fn_(std::move(__fn))
        , __shape_(__shape)
        , __backend_(std::move(__backend))
      {}

      void set_value() noexcept final
      {
        // Send the stored values to the downstream receiver.
        __visit([](auto& __rcvr, auto& __tupl)
                { __apply(STDEXEC::set_value, std::move(__tupl), std::move(__rcvr)); },
                __values_,
                this->__rcvr_);
      }

      //! Actually runs the bulk operation over the specified range.
      void execute(size_t __begin, size_t __end) noexcept final
      {
        STDEXEC_TRY
        {
          using __policy_t = std::remove_cvref_t<decltype(__declval<_Policy>().__get())>;
          constexpr bool __parallelize =
            __same_as<__policy_t, STDEXEC::parallel_policy>
            || __same_as<__policy_t, STDEXEC::parallel_unsequenced_policy>;
          __visit(__task::__get_execute_bulk_fn<__parallelize>(_BulkTag(),
                                                               __fn_,
                                                               __shape_,
                                                               __begin,
                                                               __end),
                  __values_);
        }
        STDEXEC_CATCH_ALL
        {
          STDEXEC::set_error(std::move(this->__rcvr_), std::current_exception());
        }
      }

     private:
      template <class, class, class, class, class>
      friend struct __bulk_receiver;

      _Fn         __fn_;
      size_t      __shape_;
      _Values     __values_{__no_init};
      __backend_t __backend_;
      alignas(STDEXEC_TASK_BULK_SCHEDULE_OPSTATE_ALIGN) std::byte
        __storage_[STDEXEC_TASK_BULK_SCHEDULE_OPSTATE_SIZE];
    };

    ////////////////////////////////////////////////////////////////////////////
    // Operation state for task scheduler bulk operations
    template <class _BulkTag, class _Policy, class _Sndr, class _Fn, class _Rcvr>
    struct __bulk_opstate
    {
      using __backend_t = typename __defer<__any_task_scheduler<>::__backend, _Rcvr>::__t;

      using operation_state_concept = operation_state_tag;

      constexpr explicit __bulk_opstate(_Sndr&&     __sndr,
                                        size_t      __shape,
                                        _Fn         __fn,
                                        _Rcvr       __rcvr,
                                        __backend_t __backend)
        : __state_{std::move(__rcvr), __shape, std::move(__fn), std::move(__backend)}
        , __opstate1_(STDEXEC::connect(static_cast<_Sndr&&>(__sndr), __rcvr_t{&__state_}))
      {}

      constexpr void start() noexcept
      {
        STDEXEC::start(__opstate1_);
      }

     private:
      using __values_t =
        value_types_of_t<_Sndr, __fwd_env_t<env_of_t<_Rcvr>>, __decayed_tuple, __uniqued_variant>;
      using __rcvr_t     = __bulk_receiver<_BulkTag, _Policy, _Fn, _Rcvr, __values_t>;
      using __opstate1_t = connect_result_t<_Sndr, __rcvr_t>;

      __bulk_state<_BulkTag, _Policy, _Fn, _Rcvr, __values_t> __state_;
      __opstate1_t                                            __opstate1_;
    };

    template <class _Sndr, class _TaskSched>
    struct __bulk_sender
    {
      using sender_concept = sender_tag;

      constexpr explicit __bulk_sender(_Sndr __sndr, _TaskSched __sch)
        : __sndr_(std::move(__sndr))
        , __attrs_{std::move(__sch)}
      {}

      // The type of the operation state that connect returns. (Its return type is not
      // deduced: deducing it would build the body, and so, in Clang, the bodies of the
      // constexpr functions it calls, such as the receiver's get_env, which can use types
      // that are incomplete then.)
      template <class _Rcvr>
      static constexpr auto __opstate_type(_Sndr& __sndr) noexcept
      {
        auto& [__tag, __data, __child] = __sndr;
        auto& [__pol, __shape, __fn]   = __data;
        return __mtype<__bulk_opstate<decltype(__tag),
                                      decltype(__pol),
                                      decltype(__child),
                                      decltype(__fn),
                                      _Rcvr>>{};
      }

      template <class _Rcvr>
      constexpr auto connect(
        _Rcvr __rcvr) && -> __t<decltype(__bulk_sender::__opstate_type<_Rcvr>(__declval<_Sndr&>()))>
      {
        auto& [__tag, __data, __child] = __sndr_;
        auto& [__pol, __shape, __fn]   = __data;
        return __bulk_opstate<decltype(__tag),
                              decltype(__pol),
                              decltype(__child),
                              decltype(__fn),
                              _Rcvr>{std::move(__child),
                                     static_cast<size_t>(__shape),
                                     std::move(__fn),
                                     std::move(__rcvr),
                                     std::move(__attrs_.__sched_.__backend_)};
      }

      template <__same_as<__bulk_sender> _Self, class _Env>  // accept only rvalues
      [[nodiscard]]
      static consteval auto get_completion_signatures()
      {
        auto __completions = STDEXEC::get_completion_signatures<__child_of<_Sndr>, _Env>();
        return STDEXEC::__transform_completion_signatures(__completions,
                                                          __decay_arguments<set_value_t>(),
                                                          {},
                                                          {},
                                                          __eptr_completion_t());
      }

      [[nodiscard]]
      constexpr auto get_env() const & noexcept -> __sched_attrs<_TaskSched> const &
      {
        return __attrs_;
      }

      // the environment refers back to this object
      constexpr auto get_env() const && = delete;

     private:
      _Sndr                     __sndr_;
      __sched_attrs<_TaskSched> __attrs_;
    };

    //! Function called by the `bulk_chunked` operation; calls `execute` on the
    //! bulk_item_receiver_proxy.
    struct __bulk_chunked_fn
    {
      constexpr void operator()(size_t __begin, size_t __end) noexcept
      {
        __rcvr_.execute(__begin, __end);
      }

      bulk_item_receiver_proxy& __rcvr_;
    };

    //! Function called by the `bulk_unchunked` operation; calls `execute` on
    //! the bulk_item_receiver_proxy.
    struct __bulk_unchunked_fn
    {
      constexpr void operator()(size_t __idx) noexcept
      {
        __rcvr_.execute(__idx, __idx + 1);
      }

      bulk_item_receiver_proxy& __rcvr_;
    };

    ////////////////////////////////////////////////////////////////////////////
    // __opstate
    template <class _Sndr, class _Env>
    class __opstate
    {
     private:
      using __delete_fn_t     = void(void*) noexcept;
      using __receiver_t      = __detail::__proxy_receiver<receiver_proxy, _Env>;
      using __child_opstate_t = connect_result_t<_Sndr, __receiver_t>;
     public:
      constexpr explicit __opstate(_Sndr __sndr, receiver_proxy& __rcvr, __delete_fn_t __delete)
        : __child_op_(STDEXEC::connect(std::move(__sndr), __receiver_t{__rcvr, this, __delete}))
      {}

      constexpr explicit __opstate(_Sndr __sndr, receiver_proxy& __rcvr)
        : __opstate(std::move(__sndr), __rcvr, __default_delete_)
      {}

      __opstate(__opstate const &) = delete;

      static constexpr void __start_(void* __ptr) noexcept
      {
        STDEXEC::start(static_cast<__opstate*>(__ptr)->__child_op_);
      }

      static constexpr void __default_delete_(void* __ptr) noexcept
      {
        std::destroy_at(static_cast<__opstate*>(__ptr));
      }

     private:
      __child_opstate_t __child_op_;
    };

    template <class _Alloc, class _Sndr, class _Env>
    class __alloc_opstate : public __opstate<_Sndr, _Env>
    {
     private:
      using __base = __opstate<_Sndr, _Env>;

     public:
      constexpr explicit __alloc_opstate(_Alloc __alloc, _Sndr __sndr, receiver_proxy& __rcvr)
        : __base(std::move(__sndr), __rcvr, __delete_)
        , __alloc_(std::move(__alloc))
      {}

      static constexpr void __delete_(void* __ptr) noexcept
      {
        using __traits_t   = std::allocator_traits<_Alloc>::template rebind_traits<__alloc_opstate>;
        auto* __self       = static_cast<__alloc_opstate*>(__ptr);
        auto  __alloc_copy = STDEXEC::__rebind_allocator<__alloc_opstate>(__self->__alloc_);

        __traits_t::destroy(__alloc_copy, __self);
        __traits_t::deallocate(__alloc_copy, __self, 1);
      }

     private:
      STDEXEC_ATTRIBUTE(no_unique_address) _Alloc __alloc_;
    };

    template <class _Env, size_t _StorageSize, size_t _StorageAlign, class _Alloc, class _Sndr>
    constexpr __opstate_handle __make_opstate(std::span<std::byte> __storage,
                                              _Alloc const &       __alloc,
                                              _Sndr                __sndr,
                                              receiver_proxy&      __rcvr)
    {
      using __inlined_state   = __opstate<_Sndr, _Env>;
      using __allocated_state = __alloc_opstate<_Alloc, _Sndr, _Env>;

      if constexpr (sizeof(__inlined_state) <= _StorageSize
                    && alignof(__inlined_state) <= _StorageAlign)
      {
        STDEXEC_ASSERT(__storage.size() >= sizeof(__inlined_state));
        auto* __ptr = ::new (static_cast<void*>(__storage.data()))
          __inlined_state(std::move(__sndr), __rcvr);
        return {__ptr, __inlined_state::__start_, __inlined_state::__default_delete_};
      }
      else
      {
        auto __alloc_copy = STDEXEC::__rebind_allocator<__allocated_state>(__alloc);
        using __traits_t = std::allocator_traits<_Alloc>::template rebind_traits<__allocated_state>;
        auto*         __ptr = __traits_t::allocate(__alloc_copy, 1);
        __scope_guard __guard{[&]() noexcept { __traits_t::deallocate(__alloc_copy, __ptr, 1); }};
        __traits_t::construct(__alloc_copy, __ptr, __alloc, std::move(__sndr), __rcvr);
        __guard.__dismiss();
        return {__ptr, __allocated_state::__start_, __allocated_state::__delete_};
      }
    }
  }  // namespace __task

  template <class _Dep>
  [[nodiscard]]
  constexpr auto __task_scheduler_<_Dep>::type::schedule() const noexcept -> __task::__sender_<type>
  {
    return __task::__sender_<type>{*this};
  }

  template <class _Dep>
  template <class _Sch, class _Alloc>
  class __task_scheduler_<_Dep>::type::__backend_for : _Alloc
  {
    template <class _RcvrProxy, class _Env>
    friend struct __detail::__proxy_receiver;

    template <class _Env, class _RcvrProxy, class _Sndr>
    constexpr void
    __schedule(_RcvrProxy& __rcvr_proxy, _Sndr&& __sndr, std::span<std::byte> __storage) noexcept
    {
      STDEXEC_TRY
      {
        _Alloc const & __alloc = *this;
        auto           __state = __task::__make_opstate<_Env,
                                                        STDEXEC_TASK_BULK_SCHEDULE_OPSTATE_SIZE,
                                                        STDEXEC_TASK_BULK_SCHEDULE_OPSTATE_ALIGN>(
          __storage,
          __alloc,
          static_cast<_Sndr&&>(__sndr),
          __rcvr_proxy);
        __state.start();
      }
      STDEXEC_CATCH_ALL
      {
        __rcvr_proxy.set_error(std::current_exception());
      }
    }

    template <class _Env>
    [[nodiscard]]
    constexpr auto __connect_with(parallel_scheduler_replacement::receiver_proxy& __rcvr_proxy,
                                  std::span<std::byte> __storage) -> __task::__opstate_handle
    {
      _Alloc const & __alloc = *this;
      return __task::__make_opstate<_Env,
                                    STDEXEC_TASK_SCHEDULE_OPSTATE_SIZE,
                                    STDEXEC_TASK_SCHEDULE_OPSTATE_ALIGN>(__storage,
                                                                         __alloc,
                                                                         STDEXEC::schedule(__sch_),
                                                                         __rcvr_proxy);
    }

   public:
    constexpr explicit __backend_for(_Sch __sch, _Alloc __alloc) noexcept
      : _Alloc(std::move(__alloc))
      , __sch_(std::move(__sch))
    {}

    [[nodiscard]]
    constexpr auto __connect(parallel_scheduler_replacement::receiver_proxy& __rcvr_proxy,
                             std::span<std::byte> __storage) -> __task::__opstate_handle
    {
      // Check whether the receiver's stop token is unstoppable. If so, we can
      // connect the schedule sender with a receiver that doesn't propagate stop
      // requests, which may prevent stopped signals from being sent.
      auto const __token = __rcvr_proxy.template try_query<inplace_stop_token>(get_stop_token);
      bool const __unstoppable = (!__token.has_value() || !(*__token).stop_possible());
      if (__unstoppable)
      {
        return __connect_with<__task::__env_t<true>>(__rcvr_proxy, __storage);
      }
      return __connect_with<__task::__env_t<false>>(__rcvr_proxy, __storage);
    }

    constexpr void
    schedule(parallel_scheduler_replacement::receiver_proxy&, std::span<std::byte>) noexcept
    {
      // task_scheduler connects its schedule sender eagerly via __connect.
      __std::unreachable();
    }

    constexpr void
    schedule_bulk_chunked(size_t                                                    __count,
                          parallel_scheduler_replacement::bulk_item_receiver_proxy& __rcvr_proxy,
                          std::span<std::byte> __storage) noexcept
    {
      auto __sndr = STDEXEC::bulk_chunked(__task::__just_with_scheduler{__sch_},
                                          par,
                                          __count,
                                          __task::__bulk_chunked_fn{__rcvr_proxy});
      __schedule<__task::__env_t<true>>(__rcvr_proxy, std::move(__sndr), __storage);
    }

    constexpr void
    schedule_bulk_unchunked(size_t                                                    __count,
                            parallel_scheduler_replacement::bulk_item_receiver_proxy& __rcvr_proxy,
                            std::span<std::byte> __storage) noexcept
    {
      auto __sndr = STDEXEC::bulk_unchunked(__task::__just_with_scheduler{__sch_},
                                            par,
                                            __count,
                                            __task::__bulk_unchunked_fn{__rcvr_proxy});
      __schedule<__task::__env_t<true>>(__rcvr_proxy, std::move(__sndr), __storage);
    }

    [[nodiscard]]
    constexpr auto query(get_forward_progress_guarantee_t) const noexcept  //
      -> forward_progress_guarantee
    {
      return get_forward_progress_guarantee(__sch_);
    }

    friend bool operator==(__backend_for const &, __backend_for const &) noexcept = default;

   private:
    _Sch __sch_;
  };

  namespace __detail
  {
    // Implementation of the get_start_scheduler_t query for
    // __receiver_proxy_base and __proxy_env from
    // __parallel_scheduler_backend.hpp.
    template <class _Rcvr, class _Proxy, bool _Infallible, bool _Unstoppable>
    constexpr void __receiver_proxy_base<_Rcvr, _Proxy, _Infallible, _Unstoppable>::__query(
      get_start_scheduler_t,
      __type_index __value_type,
      void*        __dest) const noexcept
    {
      // dependent on _Rcvr so that task_scheduler is not instantiated until used
      using __task_sched_t = typename __task::__defer<task_scheduler, _Rcvr>::__t;
      if (__value_type == __mtypeid<__task_sched_t>)
      {
        if constexpr (__callable<get_start_scheduler_t, env_of_t<_Rcvr>>)
        {
          using __sched_t = __call_result_t<get_start_scheduler_t, env_of_t<_Rcvr>>;
          if constexpr (__std::constructible_from<__task_sched_t, __sched_t>)
          {
            auto& __val = *static_cast<std::optional<__task_sched_t>*>(__dest);
            __val.emplace(get_start_scheduler(get_env(__rcvr_)));
          }
        }
      }
    }
  }  // namespace __detail
}  // namespace STDEXEC

// NOLINTEND(bugprone-derived-method-shadowing-base-method)

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
