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

#include "../../include/exec/env.hpp"
#include "../../include/exec/receiver_adaptor.hpp"
#include "../../include/nvexec/detail/throw_on_cuda_error.cuh"
#include "../../include/nvexec/stream/common.cuh"
#include "../../include/stdexec/execution.hpp"

#include <cuda/std/functional>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

STDEXEC_PRAGMA_PUSH()
STDEXEC_PRAGMA_IGNORE_EDG(is_constant_evaluated_in_nonconstexpr_context)

namespace
{
  template <int N = 1>
    requires(N > 0)
  class flags_storage_t
  {
    int* flags_{};

   public:
    class flags_t
    {
      int* flags_{};

      flags_t(int* flags)
        : flags_(flags)
      {}

     public:
      __device__ __host__ void set(int idx = 0) const
      {
        if (idx < N)
        {
          flags_[idx] += 1;
        }
      }

      friend flags_storage_t;
    };

    flags_storage_t(flags_storage_t const &) = delete;
    flags_storage_t(flags_storage_t&&)       = delete;

    void operator()(flags_storage_t const &) = delete;
    void operator()(flags_storage_t&&)       = delete;

    auto get() -> flags_t
    {
      return {flags_};
    }

    flags_storage_t()
    {
      STDEXEC_TRY_CUDA_API(cudaMallocManaged(&flags_, sizeof(int) * N));
      STDEXEC_TRY_CUDA_API(cudaMemset(flags_, 0, sizeof(int) * N));
    }

    ~flags_storage_t()
    {
      STDEXEC_ASSERT_CUDA_API(cudaFree(flags_));
      flags_ = nullptr;
    }

    auto is_set_n_times(int n) -> bool
    {
      int host_flags[N];  // NOLINT
      STDEXEC_TRY_CUDA_API(cudaMemcpy(host_flags, flags_, sizeof(int) * N, cudaMemcpyDeviceToHost));

      return std::count(host_flags, host_flags + N, n) == N;
    }

    auto all_set_once() -> bool
    {
      return is_set_n_times(1);
    }

    auto all_unset() -> bool
    {
      return !all_set_once();
    }
  };

  namespace detail::a_sender
  {
    template <class Sender, class Receiver>
    struct operation_state
    {
      operation_state(Sender&& sender, Receiver&& receiver)
        : inner_op_{
            STDEXEC::connect(static_cast<Sender&&>(sender), static_cast<Receiver&&>(receiver))}
      {}

      using inner_op_state_t = STDEXEC::connect_result_t<Sender, Receiver>;

      inner_op_state_t inner_op_;

      void start() & noexcept
      {
        STDEXEC::start(inner_op_);
      }
    };

    template <class Receiver, class Fun>
    class receiver : public exec::receiver_adaptor<receiver<Receiver, Fun>, Receiver>
    {
      friend exec::receiver_adaptor<receiver<Receiver, Fun>, Receiver>;

      static_assert(nvexec::_strm::trivially_copyable<Receiver>);
      static_assert(nvexec::_strm::trivially_copyable<Fun>);
      Fun fun_;

     public:
      using receiver_concept = STDEXEC::receiver_tag;

      explicit receiver(Receiver rcvr, Fun fun)
        : exec::receiver_adaptor<receiver, Receiver>(static_cast<Receiver&&>(rcvr))
        , fun_(static_cast<Fun&&>(fun))
      {}

      // Receivers must be nothrow movable. In host code, nvcc represents a __host__
      // __device__ lambda with a type whose move constructor doesn't throw but isn't
      // noexcept.
      receiver(receiver&&) noexcept = default;
      receiver(receiver const &)    = default;

      template <class... As>
        requires std::invocable<Fun, As...>
      STDEXEC_ATTRIBUTE(host, device)
      void set_value(As&&... as) && noexcept
      {
        using result_t = std::invoke_result_t<Fun, As...>;

        // cuda::std::invoke rather than std::invoke, which isn't a __device__ function.
        // (nvcc lets device code call std::invoke only when it is constexpr, and it is not
        // when it returns a type that is not a literal type.)
        if constexpr (std::is_same_v<void, result_t>)
        {
          ::cuda::std::invoke(fun_, static_cast<As&&>(as)...);
          STDEXEC::set_value(std::move(this->base()));
        }
        else
        {
          STDEXEC::set_value(std::move(this->base()),
                             ::cuda::std::invoke(fun_, static_cast<As&&>(as)...));
        }
      }
    };

    template <class Sender, class Fun>
    struct sender
    {
      using sender_concept = STDEXEC::sender_tag;

      template <class Self, class Receiver>
      using op_t = operation_state<STDEXEC::__copy_cvref_t<Self, Sender>, receiver<Receiver, Fun>>;

      template <class Self, class... Env>
      using __completions_t = STDEXEC::__transform_completion_signatures_t<
        STDEXEC::__completion_signatures_of_t<STDEXEC::__copy_cvref_t<Self, Sender>, Env...>,
        STDEXEC::completion_signatures<>,
        STDEXEC::__mbind_front_q<STDEXEC::__set_value_from_t, Fun>::template __f>;

      template <STDEXEC::__decays_to<sender> Self, STDEXEC::receiver Receiver>
        requires STDEXEC::receiver_of<Receiver, __completions_t<Self, STDEXEC::env_of_t<Receiver>>>
      auto STDEXEC_EXPLICIT_THIS_BEGIN(connect)(this Self&& self, Receiver&& rcvr)
        -> op_t<Self, Receiver>
      {
        return op_t<Self, Receiver>(static_cast<Self&&>(self).sndr_,
                                    receiver<Receiver, Fun>(static_cast<Receiver&&>(rcvr),
                                                            self.fun_));
      }
      STDEXEC_EXPLICIT_THIS_END(connect)

      template <STDEXEC::__decays_to<sender> Self, class... Env>
      static consteval auto get_completion_signatures() -> __completions_t<Self, Env...>
      {
        return {};
      }

      auto get_env() const noexcept -> STDEXEC::__fwd_env_t<STDEXEC::env_of_t<Sender>>
      {
        return STDEXEC::__fwd_env(STDEXEC::get_env(sndr_));
      }

      Sender sndr_;
      Fun    fun_;
    };

    template <class Sender, class Fun>
    using _sender_t = sender<STDEXEC::__decay_t<Sender>, Fun>;
  }  // namespace detail::a_sender

  namespace detail::a_receiverless_sender
  {
    template <class Sender, class Receiver>
    struct operation_state
    {
      using inner_op_state_t = STDEXEC::connect_result_t<Sender, Receiver>;

      operation_state(Sender&& sender, Receiver&& receiver)
        : inner_op_{
            STDEXEC::connect(static_cast<Sender&&>(sender), static_cast<Receiver&&>(receiver))}
      {}

      void start() & noexcept
      {
        STDEXEC::start(inner_op_);
      }

      inner_op_state_t inner_op_;
    };

    template <class Sender>
    struct sender
    {
      using sender_concept = STDEXEC::sender_tag;

      Sender sndr_;

      template <class Self, class Receiver>
      using op_t = operation_state<STDEXEC::__copy_cvref_t<Self, Sender>, Receiver>;

      template <class Self, class... Env>
      using _completions_t =
        STDEXEC::__completion_signatures_of_t<STDEXEC::__copy_cvref_t<Self, Sender>, Env...>;

      template <STDEXEC::__decays_to<sender> Self, STDEXEC::receiver Receiver>
        requires STDEXEC::receiver_of<Receiver, _completions_t<Self, STDEXEC::env_of_t<Receiver>>>
      auto STDEXEC_EXPLICIT_THIS_BEGIN(connect)(this Self&& self, Receiver&& rcvr)
        -> op_t<Self, Receiver>
      {
        return op_t<Self, Receiver>(static_cast<Self&&>(self).sndr_, static_cast<Receiver&&>(rcvr));
      }
      STDEXEC_EXPLICIT_THIS_END(connect)

      template <STDEXEC::__decays_to<sender> Self, class... Env>
      static consteval auto get_completion_signatures() -> _completions_t<Self, Env...>
      {
        return {};
      }

      auto get_env() const noexcept -> STDEXEC::__fwd_env_t<STDEXEC::env_of_t<Sender>>
      {
        return STDEXEC::__fwd_env(STDEXEC::get_env(sndr_));
      }
    };

    template <class Sender>
    using _sender_t = sender<STDEXEC::__decay_t<Sender>>;
  }  // namespace detail::a_receiverless_sender

  enum class a_sender_kind
  {
    then,
    receiverless
  };

  template <a_sender_kind kind>
  struct a_sender_helper_t;

  template <>
  struct a_sender_helper_t<a_sender_kind::then>
  {
    template <class _Sender, class _Fun>
    using sender_t = detail::a_sender::_sender_t<_Sender, _Fun>;

    template <STDEXEC::sender _Sender, class _Fun>
    auto operator()(_Sender&& __sndr, _Fun __fun) const -> sender_t<_Sender, _Fun>
    {
      return sender_t<_Sender, _Fun>{static_cast<_Sender&&>(__sndr), static_cast<_Fun&&>(__fun)};
    }

    template <class _Fun>
    auto operator()(_Fun __fun) const
    {
      return STDEXEC::__closure(*this, static_cast<_Fun&&>(__fun));
    };
  };

  template <>
  struct a_sender_helper_t<a_sender_kind::receiverless>
  {
    template <class _Sender>
    using receiverless_sender_t = detail::a_receiverless_sender::_sender_t<_Sender>;

    template <STDEXEC::sender _Sender>
    auto operator()(_Sender&& __sndr) const -> receiverless_sender_t<_Sender>
    {
      return receiverless_sender_t<_Sender>{static_cast<_Sender&&>(__sndr)};
    }

    auto operator()() const
    {
      return STDEXEC::__closure(*this);
    }
  };

  struct a_sender_t
    : a_sender_helper_t<a_sender_kind::then>
    , a_sender_helper_t<a_sender_kind::receiverless>
  {
    using a_sender_helper_t<a_sender_kind::then>::operator();
    using a_sender_helper_t<a_sender_kind::receiverless>::operator();
  };

  constexpr a_sender_t a_sender;  // NOLINT (unused-const-variable)

  struct move_only_t
  {
    static constexpr auto invalid() -> int
    {
      return -42;
    }

    move_only_t()                                       = delete;
    move_only_t(move_only_t const &)                    = delete;
    auto operator=(move_only_t&&) -> move_only_t&       = delete;
    auto operator=(move_only_t const &) -> move_only_t& = delete;

    __host__ __device__ move_only_t(int data)
      : data_(data)
      , self_(this)
    {}

    __host__ __device__ move_only_t(move_only_t&& other)
      : data_(std::exchange(other.data_, invalid()))
      , self_(this)
    {}

    __host__ __device__ ~move_only_t()
    {
      if (this != self_)
      {
        // TODO Trap
        std::printf("Error: move_only_t::~move_only_t failed\n");
      }
      data_ = invalid();
    }

    __host__ __device__ auto contains(int val) -> bool
    {
      if (this != self_)
      {
        std::printf("Error: move_only_t::contains failed: %p\n", static_cast<void*>(self_));
        return false;
      }

      return data_ == val;
    }

    int          data_{invalid()};
    move_only_t* self_;
  };

  static_assert(!std::is_trivially_copyable_v<move_only_t>);

  // The completion scheduler of a let_value/let_error/let_stopped sender is not known, since
  // it depends on the sender returned by the user's function. This proclaims that the value
  // (or other `SetTag`) completions of the sender it is piped from will happen on `sch`, which
  // lets the stream scheduler's customizations (e.g. sync_wait) be selected.
  template <class SetTag, class Sch>
  struct _proclaimed_attrs
    : STDEXEC::env<
        STDEXEC::prop<STDEXEC::get_completion_scheduler_t<SetTag>, Sch>,
        STDEXEC::prop<
          STDEXEC::get_completion_domain_t<SetTag>,
          STDEXEC::__call_result_t<STDEXEC::get_completion_domain_t<STDEXEC::set_value_t>, Sch>>>
  {};

  template <class SetTag = STDEXEC::set_value_t, class Sch>
  auto _proclaim_completes_on(Sch sch)
  {
    using domain_t =
      STDEXEC::__call_result_t<STDEXEC::get_completion_domain_t<STDEXEC::set_value_t>, Sch>;
    return exec::write_attrs(_proclaimed_attrs<SetTag, Sch>{
      STDEXEC::env{STDEXEC::prop{STDEXEC::get_completion_scheduler<SetTag>, sch},
                   STDEXEC::prop{STDEXEC::get_completion_domain<SetTag>, domain_t{}}}
    });
  }
}  // namespace

STDEXEC_PRAGMA_POP()
