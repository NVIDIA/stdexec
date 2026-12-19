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

// clang-format Language: Cpp

#pragma once

#include "../../stdexec/execution.hpp"

#include <cuda/std/tuple>
#include <cuda/std/type_traits>

#include <functional>
#include <memory_resource>
#include <optional>
#include <stack>
#include <type_traits>
#include <vector>

#include "../../exec/sender_for.hpp"  // IWYU pragma: keep for sender_for
#include "../detail/config.cuh"
#include "../detail/cuda_atomic.cuh"  // IWYU pragma: keep
#include "../detail/queue.cuh"
#include "../detail/throw_on_cuda_error.cuh"
#include "../detail/variant.cuh"

#include "../../stdexec/__detail/__prologue.hpp"

namespace nv::execution
{
  enum class stream_priority
  {
    high,
    normal,
    low
  };

  enum class device_type
  {
    host,
    device
  };

#if defined(__clang__) && defined(__CUDA__) && !defined(STDEXEC_CLANG_TIDY_INVOKED)
  inline __host__ auto get_device_type() noexcept -> device_type
  {
    return device_type::host;
  }

  inline __device__ auto get_device_type() noexcept -> device_type
  {
    return device_type::device;
  }
#else
  inline __host__ __device__ auto get_device_type() noexcept -> device_type
  {
    NV_IF_TARGET(NV_IS_HOST, (return device_type::host;), (return device_type::device;));
  }
#endif

  inline STDEXEC_ATTRIBUTE(host, device) auto is_on_gpu() noexcept -> bool
  {
    return get_device_type() == device_type::device;
  }

  struct stream_context;
  struct stream_domain;

  struct CANNOT_DISPATCH_THIS_ALGORITHM_TO_THE_CUDA_STREAM_SCHEDULER;
  struct BECAUSE_THERE_IS_NO_CUDA_STREAM_SCHEDULER_IN_THE_ENVIRONMENT;

  namespace _strm
  {
    // Used by stream_domain to late-customize senders for execution
    // on the stream_scheduler.
    template <class Tag>
    struct transform_sender_for;

    template <class Tag>
    struct apply_sender_for;

    struct context;

    template <class Scheduler, class Env>
    concept gpu_stream_scheduler =
      scheduler<Scheduler>
      && __std::derived_from<__result_of<get_completion_domain<set_value_t>, Scheduler, Env>,
                             stream_domain>
      && requires(Scheduler sched) {
           { sched.ctx_ } -> __decays_to<context>;
         };

    // A sender completes on a stream scheduler if, as its domain customizes it for the
    // environment, it reports a stream scheduler as its value completion scheduler. (The
    // sender itself may not: some senders type-check, and so have completion attributes, only
    // once the stream_domain has customized them. For example, starts_on(sch, get_stream())
    // needs the stream that the stream_domain's starts_on gives get_stream().)
    template <class Sender, class Env>
    concept stream_completing_sender =
      sender_in<Sender, Env>
      && gpu_stream_scheduler<__result_of<get_completion_scheduler<set_value_t>,
                                          env_of_t<transform_sender_result_t<Sender, Env>>,
                                          Env>,
                              Env>;

    template <class Sender, class Env>
    concept has_stream_transform =
      STDEXEC::__callable<STDEXEC::__structured_apply_t,
                          transform_sender_for<STDEXEC::tag_of_t<Sender>>,
                          Sender,
                          Env const &>;

    template <class Sender, class Env>
    concept has_nothrow_stream_transform =
      STDEXEC::__nothrow_callable<STDEXEC::__structured_apply_t,
                                  transform_sender_for<STDEXEC::tag_of_t<Sender>>,
                                  Sender,
                                  Env const &>;

    template <class Tag, class Sender, class Env>
    auto _no_stream_scheduler_in_env() noexcept
    {
      using namespace STDEXEC;
      return __not_a_sender<_WHAT_(CANNOT_DISPATCH_THIS_ALGORITHM_TO_THE_CUDA_STREAM_SCHEDULER),
                            _WHY_(BECAUSE_THERE_IS_NO_CUDA_STREAM_SCHEDULER_IN_THE_ENVIRONMENT),
                            _WHERE_(_IN_ALGORITHM_, Tag),
                            _WITH_SENDER_(Sender),
                            _WITH_ENVIRONMENT_(Env)>{};
    }
  }  // namespace _strm
}  // namespace nv::execution

namespace nvexec = nv::execution;

namespace nv::execution
{
  // The stream_domain is how the stream scheduler customizes the sender algorithms. All of the
  // algorithms use the current scheduler's domain to transform senders before starting them.
  struct stream_domain
  {
    // The stream domain customizes the facade algorithms by re-tagging their senders, so
    // the facade gives the senders it customizes the customized senders' attributes. (See
    // __facade::__retagging_domain.)
    static constexpr bool __retags_facade_senders = true;

    template <::exec::sender_for Sender, class Tag = STDEXEC::tag_of_t<Sender>, class Env>
      requires _strm::has_stream_transform<Sender, Env>
    static auto transform_sender(STDEXEC::set_value_t, Sender&& sndr, Env const & env)
      noexcept(_strm::has_nothrow_stream_transform<Sender, Env>)
    {
      return STDEXEC::__structured_apply(_strm::transform_sender_for<Tag>{},
                                         static_cast<Sender&&>(sndr),
                                         env);
    }

    template <class Tag, STDEXEC::sender Sender, class... Args>
      requires STDEXEC::__callable<_strm::apply_sender_for<Tag>, Sender, Args...>
    static auto apply_sender(Tag, Sender&& sndr, Args&&... args)
    {
      return _strm::apply_sender_for<Tag>{}(static_cast<Sender&&>(sndr),
                                            static_cast<Args&&>(args)...);
    }
  };

  namespace _strm
  {
    // In host code, nvcc gives a __host__ __device__ lambda a wrapper type that is not
    // trivially copyable, although the lambda's closure type is.
#if STDEXEC_NVCC()
#  define STDEXEC_NVCC_HOST_DEVICE_LAMBDA(_Ty) __nv_is_extended_host_device_lambda_closure_type(_Ty)
#else
#  define STDEXEC_NVCC_HOST_DEVICE_LAMBDA(_Ty) false
#endif

#if STDEXEC_HAS_BUILTIN(__is_reference)
    template <class... Ts>
    concept trivially_copyable = ((STDEXEC_IS_TRIVIALLY_COPYABLE(Ts) || __is_reference(Ts)
                                   || STDEXEC_NVCC_HOST_DEVICE_LAMBDA(Ts))
                                  && ...);
#else
    template <class... Ts>
    concept trivially_copyable = ((STDEXEC_IS_TRIVIALLY_COPYABLE(Ts) || std::is_reference_v<Ts>
                                   || STDEXEC_NVCC_HOST_DEVICE_LAMBDA(Ts))
                                  && ...);
#endif

    // The type of a kernel parameter that receives an argument of type `Ty`. nvcc rejects
    // kernels with rvalue reference parameters, so a kernel receives a `T&&` argument as a
    // `T&` parameter and casts it back to `T&&`. The kernel is launched with the argument
    // types as explicit template arguments, and with the arguments as lvalues.
    //
    // nvcc also requires the template parameter pack of a variadic kernel to be its last
    // template parameter, so callers must give the other template arguments explicitly
    // too.
    template <class Ty>
    using _kernel_param_t =
      STDEXEC::__if_c<std::is_rvalue_reference_v<Ty>, std::remove_reference_t<Ty>&, Ty>;

    inline auto get_stream_priority(stream_priority priority) -> std::pair<int, cudaError_t>
    {
      int least{};
      int greatest{};

      if (cudaError_t status = STDEXEC_LOG_CUDA_API(
            cudaDeviceGetStreamPriorityRange(&least, &greatest));
          status != cudaSuccess)
      {
        return std::make_pair(0, status);
      }

      if (priority == stream_priority::low)
      {
        return std::make_pair(least, cudaSuccess);
      }
      else if (priority == stream_priority::high)
      {
        return std::make_pair(greatest, cudaSuccess);
      }

      return std::make_pair(0, cudaSuccess);
    }

    class stream_pool_t
    {
      std::stack<cudaStream_t> streams_;
      std::mutex               mtx_;

     public:
      stream_pool_t()                                         = default;
      stream_pool_t(stream_pool_t const &)                    = delete;
      auto operator=(stream_pool_t const &) -> stream_pool_t& = delete;

      auto borrow_stream(stream_priority priority) -> std::pair<cudaStream_t, cudaError_t>
      {
        std::lock_guard<std::mutex> lock(mtx_);

        if (streams_.empty())
        {
          cudaStream_t stream{};
          cudaError_t  status{cudaSuccess};

          if (priority == stream_priority::normal)
          {
            status = STDEXEC_LOG_CUDA_API(cudaStreamCreate(&stream));
          }
          else
          {
            int cuda_priority{};
            std::tie(cuda_priority, status) = get_stream_priority(priority);

            if (status != cudaSuccess)
            {
              return std::make_pair(cudaStream_t{}, status);
            }

            status = STDEXEC_LOG_CUDA_API(
              cudaStreamCreateWithPriority(&stream, cudaStreamDefault, cuda_priority));
          }

          return std::make_pair(stream, status);
        }

        cudaStream_t stream = streams_.top();
        streams_.pop();
        return std::make_pair(stream, cudaSuccess);
      }

      void return_stream(cudaStream_t stream)
      {
        std::lock_guard<std::mutex> lock(mtx_);
        streams_.push(stream);
      }

      ~stream_pool_t()
      {
        while (!streams_.empty())
        {
          cudaStream_t stream = streams_.top();
          streams_.pop();
          cudaStreamDestroy(stream);
        }
      }
    };

    class stream_pools_t
    {
      std::array<stream_pool_t, 3> pools_;

      auto get(stream_priority priority) -> stream_pool_t&
      {
        return pools_[static_cast<int>(priority)];
      }

     public:
      auto borrow_stream(stream_priority priority) -> std::pair<cudaStream_t, cudaError_t>
      {
        return get(priority).borrow_stream(priority);
      }

      void return_stream(cudaStream_t stream, stream_priority priority)
      {
        get(priority).return_stream(stream);
      }
    };

    struct context
    {
      std::pmr::memory_resource* pinned_resource_{nullptr};
      std::pmr::memory_resource* managed_resource_{nullptr};
      stream_pools_t*            stream_pools_;
      queue::task_hub*           hub_{nullptr};
      stream_priority            priority_;

      context(std::pmr::memory_resource* pinned_resource,
              std::pmr::memory_resource* managed_resource,
              stream_pools_t*            stream_pools,
              queue::task_hub*           hub,
              stream_priority            priority = stream_priority::normal) noexcept
        : pinned_resource_(pinned_resource)
        , managed_resource_(managed_resource)
        , stream_pools_(stream_pools)
        , hub_(hub)
        , priority_(priority)
      {}

      auto borrow_stream() -> std::pair<cudaStream_t, cudaError_t>
      {
        return stream_pools_->borrow_stream(priority_);
      }

      void return_stream(cudaStream_t stream)
      {
        stream_pools_->return_stream(stream, priority_);
      }
    };

    struct stream_scheduler;
    struct multi_gpu_stream_scheduler;

    template <class Sender, class Shape, class Fn>
    struct multi_gpu_bulk_sender;

    struct stream_sender_base
    {
      using sender_concept = STDEXEC::sender_tag;
    };

    struct stream_receiver_base
    {
      using receiver_concept = STDEXEC::receiver_tag;
      static constexpr std::size_t memory_allocation_size() noexcept
      {
        return 0;
      }
    };

    // The base of the tags of the stream algorithms that are facade algorithms. The
    // stream_domain customizes a facade sender by re-tagging it: it gives the sender's data
    // and children to the stream algorithm. (So the facade computes the attributes of the
    // customized sender from the uncustomized one; see
    // __facade::__query_nested_attrs_of.)
    struct stream_tag_base
    {};

    // Is the sender a facade sender of a stream algorithm? (It is asked of the facade sender
    // that a sender is: the senders of the stream algorithms may derive from one.)
    template <class Sender>
    inline constexpr bool _is_stream_facade_sender_v = false;

    template <class Tag, class Data, class... Child>
    inline constexpr bool
      _is_stream_facade_sender_v<STDEXEC::__facade::__sender<Tag, Data, Child...>> =
        STDEXEC_IS_BASE_OF(stream_tag_base, Tag);

    struct stream_env_base
    {
      cudaStream_t stream_;
    };

    template <class Type>
    STDEXEC_ATTRIBUTE(launch_bounds(1))
    __global__ void destructor_kernel(Type* obj)
    {
      obj->~Type();
    }

    struct stream_provider
    {
      cudaError_t                 status_{cudaSuccess};
      std::optional<cudaStream_t> own_stream_{};
      context                     context_;

      std::mutex                         custodian_;
      std::vector<std::function<void()>> cemetery_;

      stream_provider(bool borrows_stream, context context)
        : context_(context)
      {
        if (!borrows_stream)
        {
          cudaStream_t stream{};
          std::tie(stream, status_) = context_.borrow_stream();

          if (status_ == cudaSuccess)
          {
            own_stream_ = stream;
          }
        }
      }

      stream_provider(context context)
        : stream_provider(false, context)
      {}

      void bury(std::function<void()> rite)
      {
        std::lock_guard lock(custodian_);
        cemetery_.emplace_back(rite);
      }

      ~stream_provider()
      {
        if (own_stream_)
        {
          cudaStream_t stream = *own_stream_;

          if (!cemetery_.empty())
          {
            for (auto& f: cemetery_)
            {
              f();
            }
            cemetery_.clear();
          }

          context_.return_stream(stream);
          own_stream_.reset();
        }

        STDEXEC_ASSERT(cemetery_.empty());
      }
    };

    struct get_stream_provider_t : STDEXEC::__query<get_stream_provider_t>
    {
      STDEXEC_ATTRIBUTE(host, device)
      static constexpr auto query(STDEXEC::forwarding_query_t) noexcept -> bool
      {
        return true;
      }
    };

    struct set_noop
    {
      template <class... Ts>
      STDEXEC_ATTRIBUTE(host, device)
      void operator()(Ts&&...) const noexcept
      {
        // TODO TRAP
        std::printf("ERROR: use of empty variant.");
      }
    };

    template <class... Ts>
    // using _nullable_variant_t = STDEXEC::__variant<::cuda::std::tuple<set_noop>, Ts...>;
    using _nullable_variant_t = variant_t<::cuda::std::tuple<set_noop>, Ts...>;

    template <class... Ts>
    using decayed_tuple_t = ::cuda::std::tuple<__decay_t<Ts>...>;

    template <class Sender, class Env>
    using variant_storage_t = __for_each_completion_signature_t<
      // The variant must always be able to hold a `cudaError_t` error, since that is how
      // stream receivers report `std::exception_ptr` errors. Adding it to the completion
      // signatures *before* uniquing avoids duplicate alternatives.
      __concat_completion_signatures_t<__completion_signatures_of_t<Sender, Env>,
                                       completion_signatures<set_error_t(cudaError_t)>>,
      decayed_tuple_t,
      __munique<__q<_nullable_variant_t>>::__f>;

    STDEXEC_GLOBAL_CONSTANT get_stream_provider_t get_stream_provider{};

    struct get_stream_t
    {
      template <class Env>
        requires __callable<get_stream_provider_t, Env const &>
      auto operator()(Env const & env) const noexcept -> cudaStream_t
      {
        return get_stream_provider(env)->own_stream_.value();
      }

      STDEXEC_ATTRIBUTE(host, device) auto operator()() const noexcept
      {
        return STDEXEC::read_env(*this);
      }

      STDEXEC_ATTRIBUTE(host, device)
      static constexpr auto query(STDEXEC::forwarding_query_t) noexcept -> bool
      {
        return true;
      }
    };

    // The attributes of a stream sender are those of its child. Queries are forwarded with
    // their arguments, because a child's completion attributes can depend on the environment
    // (as with an environment-dependent child of continues_on).
    template <class Sender>
    struct stream_sender_attrs
    {
      template <class _Env2 = env_of_t<Sender>, __forwarding_query Query, class... Args>
        requires __queryable_with<_Env2, Query, Args...>
      STDEXEC_ATTRIBUTE(nodiscard)
      constexpr auto query(Query, Args&&... args) const
        noexcept(__nothrow_queryable_with<_Env2, Query, Args...>)
          -> __query_result_t<_Env2, Query, Args...>
      {
        return STDEXEC::get_env(*child_).query(Query(), static_cast<Args&&>(args)...);
      }

      Sender const * child_{};
    };

    template <class BaseEnv>
    auto make_stream_env(BaseEnv&& base_env, stream_provider* stream_provider) noexcept
    {
      return STDEXEC::__env::__join(STDEXEC::prop{get_stream_provider, stream_provider},
                                    static_cast<BaseEnv&&>(base_env));
    }

    template <class BaseEnv>
      requires __callable<get_stream_provider_t, BaseEnv const &>
    auto make_stream_env(BaseEnv&& base_env, stream_provider*) noexcept -> __decay_t<BaseEnv>
    {
      return static_cast<BaseEnv&&>(base_env);
    }

    template <class BaseEnv>
    using stream_env_t = decltype(_strm::make_stream_env(__declval<BaseEnv>(),
                                                         static_cast<stream_provider*>(nullptr)));

    template <class BaseEnv>
    using terminal_stream_env_t =
      STDEXEC::__join_env_t<STDEXEC::prop<get_stream_provider_t, stream_provider*>, BaseEnv>;

    template <class BaseEnv>
    auto make_terminal_stream_env(BaseEnv&& base_env, stream_provider* stream_provider) noexcept
      -> terminal_stream_env_t<BaseEnv>
    {
      return STDEXEC::__env::__join(STDEXEC::prop{get_stream_provider, stream_provider},
                                    static_cast<BaseEnv&&>(base_env));
    }

    template <class BaseEnv>
    using make_stream_env_t = stream_env_t<BaseEnv>;

    template <class BaseEnv>
    using make_terminal_stream_env_t = terminal_stream_env_t<BaseEnv>;

    template <class Sender, class E>
    concept stream_sender =
      sender_in<Sender, E>
      && (STDEXEC_IS_BASE_OF(stream_sender_base,
                             STDEXEC_REMOVE_REFERENCE(
                               STDEXEC::transform_sender_result_t<Sender, E>))
          || _is_stream_facade_sender_v<
            STDEXEC::__facade::__facade_sender_t<STDEXEC::transform_sender_result_t<Sender, E>>>);

    template <class Receiver>
    concept stream_receiver = receiver<Receiver>
                           && STDEXEC_IS_BASE_OF(stream_receiver_base,
                                                 STDEXEC_REMOVE_REFERENCE(Receiver));

    struct stream_opstate_base
    {};

    template <class Env, class Variant>
    struct stream_enqueue_receiver
    {
      using receiver_concept = STDEXEC::receiver_tag;

      explicit stream_enqueue_receiver(Env const *       env,
                                       Variant*          variant,
                                       queue::task_base* task,
                                       queue::producer   producer)
        : env_(env)
        , variant_(variant)
        , task_(task)
        , producer_(producer)
      {}

      template <class... Args>
      STDEXEC_ATTRIBUTE(device)
      void set_value(Args&&... args) noexcept
      {
        using tuple_t = decayed_tuple_t<set_value_t, Args...>;
        variant_->template emplace<tuple_t>(set_value_t(), static_cast<Args&&>(args)...);
        producer_(task_);
      }

      template <class Error>
      STDEXEC_ATTRIBUTE(device)
      void set_error(Error&& err) noexcept
      {
        if constexpr (__decays_to<Error, std::exception_ptr>)
        {
          // What is `exception_ptr` but death pending?
          using tuple_t = decayed_tuple_t<set_error_t, cudaError_t>;
          variant_->template emplace<tuple_t>(STDEXEC::set_error, cudaErrorUnknown);
        }
        else
        {
          using tuple_t = decayed_tuple_t<set_error_t, Error>;
          variant_->template emplace<tuple_t>(set_error_t(), static_cast<Error&&>(err));
        }
        producer_(task_);
      }

      STDEXEC_ATTRIBUTE(device)
      void set_stopped() noexcept
      {
        using tuple_t = decayed_tuple_t<set_stopped_t>;
        variant_->template emplace<tuple_t>(set_stopped_t());
        producer_(task_);
      }

      inline void complete_launch_error(cudaError_t status) noexcept
      {
        // No device thread enqueued the task, so the poller cannot run or free it.
        auto* task    = task_;
        using tuple_t = decayed_tuple_t<set_error_t, cudaError_t>;
        variant_->template emplace<tuple_t>(set_error_t(), status);
        task->execute_(task);
        task->free_(task);
      }

      [[nodiscard]]
      auto get_env() const noexcept -> Env const &
      {
        return *env_;
      }

     private:
      Env const *       env_;
      Variant*          variant_;
      queue::task_base* task_;
      queue::producer   producer_;
    };

    template <class Receiver, class Tag, class... Args>
    STDEXEC_ATTRIBUTE(launch_bounds(1))
    __global__ void continuation_kernel(Receiver rcvr, Tag, _kernel_param_t<Args>... args)
    {
      static_assert(trivially_copyable<Receiver, Tag, Args...>);
      Tag()(::cuda::std::move(rcvr), static_cast<Args&&>(args)...);
    }

    template <class Receiver, class Tag, class... Args>
    inline void
    launch_continuation(cudaStream_t stream, Receiver& rcvr, _kernel_param_t<Args>... args) noexcept
    {
      constexpr bool enqueues = __is_instance_of<Receiver, stream_enqueue_receiver>;
      // A failed launch outside nvexec can leave a stale error even if this kernel runs.
      if constexpr (enqueues)
        (void) cudaGetLastError();

      continuation_kernel<Receiver, Tag, Args...>
        <<<1, 1, 0, stream>>>(static_cast<Receiver&&>(rcvr), Tag(), args...);

      if constexpr (enqueues)
      {
        if (cudaError_t status = cudaGetLastError(); status != cudaSuccess)
          rcvr.complete_launch_error(status);
      }
      else
      {
        // A device-only receiver cannot be completed on the host.
        STDEXEC_ASSERT_CUDA_API(cudaGetLastError());
      }
    }

    template <class Receiver, class Variant>
    struct continuation_task : queue::task_base
    {
      explicit continuation_task(Receiver                   rcvr,
                                 Variant*                   variant,
                                 cudaStream_t               stream,
                                 std::pmr::memory_resource* pinned_resource) noexcept
        : rcvr_{rcvr}
        , variant_{variant}
        , stream_{stream}
        , pinned_resource_(pinned_resource)
      {
        this->execute_ = [](task_base* task) noexcept
        {
          continuation_task& self = *static_cast<continuation_task*>(task);

          nvexec::visit(
            [&self](auto& tpl) noexcept
            {
              ::cuda::std::apply([&self]<class Tag, class... Args>(Tag, Args&... args) noexcept
                                 { Tag()(std::move(self.rcvr_), std::move(args)...); },
                                 tpl);
            },
            *self.variant_);
        };

        this->free_ = [](task_base* task) noexcept
        {
          continuation_task& self = *static_cast<continuation_task*>(task);
          STDEXEC_ASSERT_CUDA_API(cudaFreeAsync(self.atom_next_, self.stream_));
          self.pinned_resource_->deallocate(task,
                                            sizeof(continuation_task),
                                            std::alignment_of_v<continuation_task>);
        };

        this->next_ = nullptr;

        constexpr std::size_t ptr_size = sizeof(this->atom_next_);
        status_ = STDEXEC_LOG_CUDA_API(cudaMallocAsync(&this->atom_next_, ptr_size, stream_));

        if (status_ == cudaSuccess)
        {
          status_ = STDEXEC_LOG_CUDA_API(cudaMemsetAsync(this->atom_next_, 0, ptr_size, stream_));
        }
      }

      cudaError_t status() const noexcept
      {
        return status_;
      }

     private:
      Receiver                   rcvr_;
      Variant*                   variant_;
      cudaStream_t               stream_{};
      std::pmr::memory_resource* pinned_resource_{};
      cudaError_t                status_{cudaSuccess};
    };

    template <class Env>
    constexpr auto borrows_stream_h() -> bool
    {
      return __callable<get_stream_provider_t, Env const &>;
    }

    // The scheduler on which the I-th child of a stream algorithm's sender
    // completes, in the environment that the algorithm gives the child. (An
    // operation runs on the stream of that scheduler's context.)
    template <std::size_t I = 0, class Sender, class Receiver>
    auto child_scheduler_of(Sender const & sndr, Receiver const & rcvr) noexcept
    {
      using algo_t = STDEXEC::__facade::__algorithm<typename Sender::__tag_t>;
      return STDEXEC::__facade::__query_nested_attrs_of<algo_t>(
        STDEXEC::get_completion_scheduler<set_value_t>,
        STDEXEC::__facade::__child<I>(),
        sndr,
        STDEXEC::get_env(rcvr));
    }

    template <class OuterReceiver>
    struct opstate_base : stream_opstate_base
    {
      // Stream operation states complete their receiver from a kernel. Connecting one directly
      // to the host sync_wait receiver is a mistake: it means the default sync_wait was selected
      // instead of the stream scheduler's. That happens when the sender passed to sync_wait does
      // not report a stream completion scheduler.
      static_assert(stream_receiver<OuterReceiver>
                      || !__is_instance_of<OuterReceiver, __sync_wait::__receiver>,
                    "A stream sender was passed to sync_wait, but the sender does not report that "
                    "it completes "
                    "on a stream scheduler, so the default sync_wait was selected. This happens, "
                    "for example, "
                    "after let_value, let_error and let_stopped, whose completion scheduler "
                    "depends on the "
                    "sender their function returns. Pipe the sender through a write_attrs adaptor "
                    "that "
                    "proclaims its completion scheduler and domain before passing it to "
                    "sync_wait.");

      using operation_state_concept = STDEXEC::operation_state_tag;
      using outer_env_t             = env_of_t<OuterReceiver>;
      using env_t                   = make_stream_env_t<outer_env_t>;

      static constexpr bool borrows_stream = borrows_stream_h<outer_env_t>();

      opstate_base(OuterReceiver rcvr, context ctx)
        : ctx_(ctx)
        , rcvr_(static_cast<OuterReceiver&&>(rcvr))
        , stream_provider_(borrows_stream, ctx)
      {}

      [[nodiscard]]
      auto get_stream_provider() const -> stream_provider*
      {
        stream_provider* provider{};

        if constexpr (borrows_stream)
        {
          outer_env_t const & env = get_env(rcvr_);
          provider                = ::nvexec::_strm::get_stream_provider(env);
        }
        else
        {
          provider = &const_cast<stream_provider&>(stream_provider_);
        }

        return provider;
      }

      [[nodiscard]]
      auto get_stream() const -> cudaStream_t
      {
        return get_stream_provider()->own_stream_.value();
      }

      // Owner of get_stream(); tasks using that stream must be queued on its hub.
      [[nodiscard]]
      auto get_stream_context() const -> context
      {
        return get_stream_provider()->context_;
      }

      template <class Type>
      void defer_temp_storage_destruction(Type* ptr)
      {
        STDEXEC_ASSERT(ptr == this->temp_storage_);

        if constexpr (!std::is_trivially_destructible_v<Type>)
        {
          temp_storage_ = nullptr;  // defer deallocation to the stream provider
          stream_provider*           stream_provider  = get_stream_provider();
          std::pmr::memory_resource* managed_resource = ctx_.managed_resource_;

          // Stream is destroyed when the last object is buried, so it's safe to use it here
          cudaStream_t stream = stream_provider->own_stream_.value();
          stream_provider->bury(
            [ptr, stream, managed_resource]
            {
              std::int32_t device_id = cudaInvalidDeviceId;

              cudaMemRangeGetAttribute(&device_id,
                                       4,
                                       cudaMemRangeAttributeLastPrefetchLocation,
                                       ptr,
                                       sizeof(Type));

              if (cudaCpuDeviceId == device_id)
              {
                ptr->~Type();
              }
              else
              {
                destructor_kernel<<<1, 1, 0, stream>>>(ptr);
                STDEXEC_ASSERT_CUDA_API(cudaGetLastError());

                // TODO Bury all the memory associated with the stream provider and then
                //      deallocate the memory
                cudaStreamSynchronize(stream);
              }

              managed_resource->deallocate(ptr, sizeof(Type));
            });
        }
      }

      [[nodiscard]]
      auto make_env() const noexcept -> env_t
      {
        return make_stream_env(get_env(rcvr_), get_stream_provider());
      }

      template <__decays_to<cudaError_t> Error>
      void propagate_completion_signal(set_error_t, Error&& status) noexcept
      {
        if constexpr (stream_receiver<OuterReceiver>)
        {
          STDEXEC::set_error(static_cast<OuterReceiver&&>(rcvr_), cudaError_t(status));
        }
        else
        {
          launch_continuation<OuterReceiver, set_error_t, cudaError_t>(get_stream(), rcvr_, status);
        }
      }

      template <class Tag, class... Args>
      void propagate_completion_signal(Tag, Args&&... args) noexcept
      {
        if constexpr (stream_receiver<OuterReceiver>)
        {
          Tag()(static_cast<OuterReceiver&&>(rcvr_), static_cast<Args&&>(args)...);
        }
        else
        {
          launch_continuation<OuterReceiver, Tag, Args&&...>(get_stream(), rcvr_, args...);
        }
      }

      context         ctx_;
      void*           temp_storage_{nullptr};
      OuterReceiver   rcvr_;
      stream_provider stream_provider_;
    };

    // For a stream algorithm that is a facade algorithm: completes the receiver of the
    // algorithm's state (an opstate_base) the way stream operations do, and returns the
    // facade's token for the completion.
    template <class State, class Tag, class... Args>
    auto _propagate(State& state, Tag, Args&&... args) noexcept
      -> STDEXEC::__facade::__effects<Tag(Args...)>
    {
      state.propagate_completion_signal(Tag(), static_cast<Args&&>(args)...);
      return {};
    }

    template <class State, __decays_to<cudaError_t> Error>
    auto _propagate(State& state, set_error_t, Error&& status) noexcept
      -> STDEXEC::__facade::__effects<set_error_t(cudaError_t)>
    {
      state.propagate_completion_signal(set_error_t(), cudaError_t(status));
      return {};
    }

    // The operation of a sender that would complete a stream receiver from a kernel. (A
    // stream operation completes a receiver that is not a stream receiver from a kernel,
    // and a sender that is not a stream sender can wrap one; a_sender in the tests is
    // such a sender.) The sender is connected to a receiver that stores its result in pinned
    // memory, on the device, and enqueues a task. The task completes the stream receiver,
    // on the host, from a thread that services the queue.
    template <class CvSender, class Receiver>
    struct enqueue_opstate
    {
      using operation_state_concept = STDEXEC::operation_state_tag;
      using env_t                   = env_of_t<Receiver>;
      using variant_t               = variant_storage_t<CvSender, env_t>;
      using task_t                  = continuation_task<Receiver, variant_t>;
      using enqueue_receiver_t      = stream_enqueue_receiver<env_t, variant_t>;
      using inner_opstate_t         = connect_result_t<CvSender, enqueue_receiver_t>;

      // state is the opstate_base of the algorithm whose child or nested operation this is.
      template <class State>
      explicit enqueue_opstate(CvSender&& sndr, Receiver rcvr, State& state)
        : rcvr_(rcvr)
        , storage_(host_allocate<variant_t>(status_, state.ctx_.pinned_resource_))
        , task_(host_allocate<task_t>(status_,
                                      state.get_stream_context().pinned_resource_,
                                      rcvr,
                                      storage_.get(),
                                      state.get_stream(),
                                      state.get_stream_context().pinned_resource_)
                  .release())
        , env_(host_allocate<env_t>(status_, state.ctx_.pinned_resource_, STDEXEC::get_env(rcvr)))
        , inner_op_{
            STDEXEC::connect(static_cast<CvSender&&>(sndr),
                             enqueue_receiver_t{env_.get(),
                                                storage_.get(),
                                                task_,
                                                state.get_stream_context().hub_->producer()})}
      {
        if (status_ == cudaSuccess)
        {
          status_ = task_->status();
        }
      }

      ~enqueue_opstate()
      {
        if (!started_ && task_)
        {
          task_->free_(task_);
        }
      }

      STDEXEC_IMMOVABLE(enqueue_opstate);

      void start() & noexcept
      {
        if (status_ != cudaSuccess)
        {
          // The task is freed with the operation state, since it was never enqueued.
          STDEXEC::set_error(static_cast<Receiver&&>(rcvr_), cudaError_t(status_));
          return;
        }
        started_ = true;
        STDEXEC::start(inner_op_);
      }

     private:
      Receiver                     rcvr_;
      cudaError_t                  status_{cudaSuccess};
      host_ptr_t<variant_t>        storage_;
      task_t*                      task_{};
      host_ptr_t<__decay_t<env_t>> env_;
      inner_opstate_t              inner_op_;
      bool                         started_{false};
    };

    // Does the sender report a stream scheduler as its value completion scheduler?
    template <class Sender, class Env>
    concept _completes_on_stream = gpu_stream_scheduler<
      __result_of<get_completion_scheduler<set_value_t>, env_of_t<Sender>, Env>,
      Env>;

    // Does connecting the sender to the stream receiver need enqueue_opstate? A stream sender
    // completes a stream receiver on the host, and so does a sender that completes inline
    // (as read_env does, in start), and one that does not complete on a stream scheduler (a
    // CPU scheduler's sender, say, or just_error). A sender that is none of those completes
    // on a stream scheduler without being a stream sender, which means it wraps one with a
    // receiver of its own, and that receiver is completed from a kernel.
    template <class Sender, class Receiver>
    concept _needs_enqueue =
      stream_receiver<Receiver> && !stream_sender<Sender, env_of_t<Receiver>>
      && !STDEXEC::__completes_inline<set_value_t, env_of_t<Sender>, env_of_t<Receiver>>
      && _completes_on_stream<Sender, env_of_t<Receiver>>;

    template <class Sender, class Receiver>
    using stream_child_op_t = __if_c<_needs_enqueue<Sender, Receiver>,
                                     enqueue_opstate<Sender, Receiver>,
                                     connect_result_t<Sender, Receiver>>;

    // Connects a child or nested operation of a stream algorithm whose state is an
    // opstate_base. (A function object, so that it can be passed to __emplace_from.)
    struct connect_stream_child_t
    {
      template <class State, class Sender, class Receiver>
      auto operator()(State& state, Sender&& sndr, Receiver rcvr) const
        -> stream_child_op_t<Sender, Receiver>
      {
        if constexpr (_needs_enqueue<Sender, Receiver>)
        {
          return enqueue_opstate<Sender, Receiver>(static_cast<Sender&&>(sndr),
                                                   static_cast<Receiver&&>(rcvr),
                                                   state);
        }
        else
        {
          return STDEXEC::connect(static_cast<Sender&&>(sndr), static_cast<Receiver&&>(rcvr));
        }
      }
    };

    STDEXEC_GLOBAL_CONSTANT connect_stream_child_t connect_stream_child{};

    // The key of the operation through which a stream algorithm reports a CUDA error. It is
    // only known by its type: it sends set_error_t(cudaError_t), on the stream. (Reporting
    // such errors from the algorithm's own handlers would attribute them to wherever the
    // algorithm started, or to its child.)
    struct stream_error
    {};

    // The attributes of a stream operation's completions that are known only to happen on
    // the stream
    struct _stream_attrs
    {
      template <class Tag, class... Env>
      constexpr auto
      query(get_completion_domain_t<Tag>, Env const &...) const noexcept -> stream_domain
      {
        return {};
      }
    };

    struct _stream_error_sender
    {
      using sender_concept        = STDEXEC::sender_tag;
      using completion_signatures = STDEXEC::completion_signatures<set_error_t(cudaError_t)>;

      auto get_env() const noexcept -> _stream_attrs
      {
        return {};
      }
    };

    // The key of the operation through which a stream algorithm reports that it stopped,
    // when it does so other than by passing on a completion (because its receiver asked it
    // to stop, say). It is only known by its type: it sends set_stopped_t(), on the stream.
    struct stream_stopped
    {};

    struct _stream_stopped_sender
    {
      using sender_concept        = STDEXEC::sender_tag;
      using completion_signatures = STDEXEC::completion_signatures<set_stopped_t()>;

      auto get_env() const noexcept -> _stream_attrs
      {
        return {};
      }
    };

    // Reports a CUDA error, on the stream
    template <class State>
    auto _report_error(State& state, cudaError_t status) noexcept
      -> STDEXEC::__facade::__effects<STDEXEC::__facade::__starts<stream_error>>
    {
      state.propagate_completion_signal(set_error_t(), status);
      return {};
    }

    // Reports that the operation stopped, on the stream (see stream_stopped)
    template <class State>
    auto _report_stopped(State& state) noexcept
      -> STDEXEC::__facade::__effects<STDEXEC::__facade::__starts<stream_stopped>>
    {
      state.propagate_completion_signal(set_stopped_t());
      return {};
    }

    // The base of the stream algorithms that are facade algorithms. Their children and
    // nested operations are connected to stream receivers, which stream operations complete
    // on the host, with the work enqueued on the stream. A child that could complete its
    // receiver from a kernel is connected through enqueue_opstate. (States that connect
    // operations themselves use connect_stream_child.)
    struct stream_algorithm : STDEXEC::__facade::__defaults
    {
      using __receiver_base = stream_receiver_base;

      template <class Sender, class... Env>
      static auto __nested_sender(stream_error, Sender const &, Env const &...) noexcept
        -> __mtype<_stream_error_sender>
      {
        return {};
      }

      template <class Sender, class... Env>
      static auto __nested_sender(stream_stopped, Sender const &, Env const &...) noexcept
        -> __mtype<_stream_stopped_sender>
      {
        return {};
      }

      template <class Key, class State, class Sender, class Receiver>
      static auto __connect(Key, State& state, Sender&& sndr, Receiver rcvr)
        -> stream_child_op_t<Sender, Receiver>
      {
        return _strm::connect_stream_child(state,
                                           static_cast<Sender&&>(sndr),
                                           static_cast<Receiver&&>(rcvr));
      }
    };

    template <class OpState, class Env = decltype(__declval<OpState&>().make_env())>
    struct propagate_receiver : stream_receiver_base
    {
      explicit propagate_receiver(OpState& opstate) noexcept
        : opstate_(opstate)
      {}

      template <class... Args>
      void set_value(Args&&... args) noexcept
      {
        opstate_.propagate_completion_signal(set_value_t(), static_cast<Args&&>(args)...);
      }

      template <class Error>
      void set_error(Error&& __err) noexcept
      {
        opstate_.propagate_completion_signal(set_error_t(), static_cast<Error&&>(__err));
      }

      void set_stopped() noexcept
      {
        opstate_.propagate_completion_signal(set_stopped_t());
      }

      [[nodiscard]]
      auto get_env() const noexcept -> Env
      {
        return opstate_.make_env();
      }

     private:
      OpState& opstate_;
    };

    template <class CvSender, class InnerReceiver, class OuterReceiver>
    struct opstate : opstate_base<OuterReceiver>
    {
      using typename opstate_base<OuterReceiver>::env_t;
      using variant_t = variant_storage_t<CvSender, env_t>;

      using base_t = opstate_base<OuterReceiver>;

      using task_t                    = continuation_task<InnerReceiver, variant_t>;
      using stream_enqueue_receiver_t = stream_enqueue_receiver<env_t, variant_t>;
      using intermediate_receiver_t =
        __if_c<stream_sender<CvSender, env_t>, InnerReceiver, stream_enqueue_receiver_t>;
      using inner_opstate_t = connect_result_t<CvSender, intermediate_receiver_t>;

      template <class ReceiverProvider>
        requires stream_sender<CvSender, env_t>
      opstate(CvSender&&       sender,
              OuterReceiver    out_receiver,
              ReceiverProvider receiver_provider,
              context          ctx)
        : base_t(static_cast<OuterReceiver&&>(out_receiver), ctx)
        , inner_op_{connect(static_cast<CvSender&&>(sender),
                            receiver_provider(static_cast<base_t&>(*this)))}
      {}

      template <class ReceiverProvider>
      opstate(CvSender&&       sender,
              OuterReceiver    out_receiver,
              ReceiverProvider receiver_provider,
              context          ctx)
        : base_t(static_cast<OuterReceiver&&>(out_receiver), ctx)
        , storage_(host_allocate<variant_t>(this->stream_provider_.status_, ctx.pinned_resource_))
        , task_(host_allocate<task_t>(this->stream_provider_.status_,
                                      this->get_stream_context().pinned_resource_,
                                      receiver_provider(*this),
                                      storage_.get(),
                                      this->get_stream(),
                                      this->get_stream_context().pinned_resource_)
                  .release())
        , env_(host_allocate<env_t>(this->stream_provider_.status_,
                                    ctx.pinned_resource_,
                                    this->make_env()))
        , inner_op_{connect(static_cast<CvSender&&>(sender),
                            stream_enqueue_receiver_t{env_.get(),
                                                      storage_.get(),
                                                      task_,
                                                      this->get_stream_context().hub_->producer()})}
      {
        if (this->stream_provider_.status_ == cudaSuccess)
        {
          this->stream_provider_.status_ = task_->status();
        }
      }

      ~opstate()
      {
        if (!started_.test(::cuda::memory_order_relaxed))
        {
          if (task_)
          {
            task_->free_(task_);
          }
        }

        if (this->temp_storage_)
        {
          this->ctx_.managed_resource_->deallocate(this->temp_storage_,
                                                   InnerReceiver::memory_allocation_size());
          this->temp_storage_ = nullptr;
        }
      }

      STDEXEC_IMMOVABLE(opstate);

      void start() & noexcept
      {
        started_.test_and_set(::cuda::std::memory_order::relaxed);

        if (this->stream_provider_.status_ != cudaSuccess)
        {
          // Couldn't allocate memory for opstate state, complete with error
          this->propagate_completion_signal(STDEXEC::set_error,
                                            std::move(this->stream_provider_.status_));
          return;
        }

        if constexpr (stream_receiver<InnerReceiver>)
        {
          if (InnerReceiver::memory_allocation_size())
          {
            STDEXEC_TRY
            {
              this->temp_storage_ = this->ctx_.managed_resource_->allocate(
                InnerReceiver::memory_allocation_size());
            }
            STDEXEC_CATCH_ALL
            {
              this->propagate_completion_signal(STDEXEC::set_error, cudaErrorMemoryAllocation);
              return;
            }
          }
        }

        STDEXEC::start(inner_op_);
      }

     private:
      host_ptr_t<variant_t>        storage_;
      task_t*                      task_{};
      ::cuda::std::atomic_flag     started_{};
      host_ptr_t<__decay_t<env_t>> env_{};
      inner_opstate_t              inner_op_;
    };

    template <class CvSender, class OuterReceiver>
      requires stream_receiver<OuterReceiver>
    using exit_opstate_t =
      _strm::opstate<CvSender, propagate_receiver<opstate_base<OuterReceiver>>, OuterReceiver>;

    template <class CvSender, class OuterReceiver>
    auto exit_opstate(CvSender&& sndr, OuterReceiver rcvr, context ctx) noexcept
      -> exit_opstate_t<CvSender, OuterReceiver>
    {
      return exit_opstate_t<CvSender, OuterReceiver>(
        static_cast<CvSender&&>(sndr),
        static_cast<OuterReceiver&&>(rcvr),
        [](opstate_base<OuterReceiver>& op) noexcept
        { return propagate_receiver<opstate_base<OuterReceiver>>(op); },
        ctx);
    }
  }  // namespace _strm

  STDEXEC_GLOBAL_CONSTANT _strm::get_stream_t get_stream{};

#if CUDART_VERSION >= 13000
  inline __host__ cudaError_t cudaMemPrefetchAsync(void const * dev_ptr,
                                                   size_t       count,
                                                   int          dst_device,
                                                   cudaStream_t stream = 0)
  {
    return ::cudaMemPrefetchAsync(dev_ptr,
                                  count,
                                  {.type = cudaMemLocationTypeDevice, .id = dst_device},
                                  0,
                                  stream);
  }
#endif
  // How a callable's result is kept in temporary storage: a reference result is
  // kept as a pointer to the referenced object, anything else as a decayed value.
  template <class Ty>
  using _stored_result_t =
    STDEXEC::__if_c<std::is_reference_v<Ty>, std::add_pointer_t<Ty>, STDEXEC::__decay_t<Ty>>;

  template <class ResultT, class Fun, class... Args>
  STDEXEC_ATTRIBUTE(host, device)
  void _store_result(_stored_result_t<ResultT>* storage, Fun&& fun, Args&&... args)
  {
    if constexpr (std::is_reference_v<ResultT>)
    {
      new (storage) _stored_result_t<ResultT>(
        __builtin_addressof(static_cast<Fun&&>(fun)(static_cast<Args&&>(args)...)));
    }
    else
    {
      new (storage)
        _stored_result_t<ResultT>(static_cast<Fun&&>(fun)(static_cast<Args&&>(args)...));
    }
  }

  // A referenced object's address is only known once the kernel has run, so a
  // reference result needs the stream to finish before it can be passed on.
  template <class ResultT>
  auto _wait_for_result(cudaStream_t stream) noexcept -> cudaError_t
  {
    if constexpr (std::is_reference_v<ResultT>)
    {
      return STDEXEC_LOG_CUDA_API(cudaStreamSynchronize(stream));
    }
    else
    {
      return cudaSuccess;
    }
  }

  // The stored result as it is passed to the next receiver.
  template <class ResultT>
  auto _load_result(_stored_result_t<ResultT>* storage) noexcept -> decltype(auto)
  {
    if constexpr (std::is_reference_v<ResultT>)
    {
      return static_cast<ResultT>(**storage);
    }
    else
    {
      return std::move(*storage);
    }
  }
}  // namespace nv::execution

namespace nvexec = nv::execution;

#include "../../stdexec/__detail/__epilogue.hpp"
