/*
 * Copyright (c) 2021-2024 NVIDIA Corporation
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
#  include "__get_completion_signatures.hpp"
#  include "__meta.hpp"
#  include "__sender_adaptor_closure.hpp"
#  include "__sender_concepts.hpp"
#  include "__sender_facade.hpp"
#  include "__senders.hpp"
#  include "__transform_completion_signatures.hpp"
#  include "__utility.hpp"

#  if !STDEXEC_USE_MODULES()
#    include <exception>
#    include <tuple>
#    include <variant>  // IWYU pragma: keep
#  endif

#  include "__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  //////////////////////////////////////////////////////////////////////////////
  // [exec.into.variant]
  namespace __into_variant
  {
#  if STDEXEC_NVHPC()
    // A variant of decayed tuples of the child's values, one for each of its value
    // completions
    // (A struct, not an alias template: nvc++ failed to deduce the return type
    // of a function that named the alias.)
    template <class _Completions>
    struct __variant_of
    {
      using __t = __value_types_t<_Completions, __q<__decayed_std_tuple>, __q<__std_variant>>;
    };

    template <class _Completions>
    using __variant_of_t = __variant_of<_Completions>::__t;
#  else
    template <class _Completions>
    using __variant_of_t =
      __value_types_t<_Completions, __q<__decayed_std_tuple>, __q<__std_variant>>;
#  endif

    // The variant that into_variant(sndr) sends, where sndr is a _Child whose
    // completions in the environment at hand are _Completions.
    //
    // If the child is a dependent sender, the variant is made from
    // _Completions. Otherwise it is made from the completions the child reports
    // without an environment, whatever the environment at hand. A sender that
    // is not dependent may report fewer value completions in an environment
    // than it does without one. A variant made from those would be a different
    // type in that environment, and into_variant's value completion there would
    // not be among the completions it reports without an environment, which
    // [exec.getcomplsigs] requires of a sender that is not dependent.
    template <class _Child, class _Completions>
    struct __variant_for
    {
      using __t = __variant_of_t<_Completions>;
    };

    template <class _Child, class _Completions>
      requires(!dependent_sender<_Child>)
    struct __variant_for<_Child, _Completions>
    {
      using __t = __variant_of_t<__completion_signatures_of_t<_Child>>;
    };

    template <class _Child, class _Completions>
    using __variant_for_t = __variant_for<_Child, _Completions>::__t;

    template <class _Receiver, class _Variant>
    struct __state
    {
      using __variant_t = _Variant;

      STDEXEC_ATTRIBUTE(host, device)
      constexpr explicit __state(__ignore, _Receiver &&__rcvr) noexcept
        : __rcvr_(static_cast<_Receiver &&>(__rcvr))
      {}

      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Receiver __rcvr_;
    };

    // into_variant(sndr): the child's values become a variant of tuples of them. Other
    // completions are forwarded.
    struct __algo : __facade::__forwarding_defaults
    {
      template <class _Sender, class _Receiver>
      using __state_type =
        __state<_Receiver,
                __variant_for_t<
                  __child_of<_Sender>,
                  __facade::__completions_of_t<__algo, __facade::__child<0>, _Sender, _Receiver>>>;

      template <class _State, class _Tag, class... _Args>
      STDEXEC_ATTRIBUTE(host, device)
      static constexpr auto __complete(__facade::__child<0>,
                                       _State &__state,
                                       _Tag    __tag,
                                       _Args &&...__args) noexcept
      {
        if constexpr (__same_as<_Tag, set_value_t>)
        {
          using __variant_t = _State::__variant_t;
          return __facade::__set_value_from<into_variant_t>(
            __state.__rcvr_,
            [&]() noexcept(__nothrow_decay_copyable<_Args...>)
            {
              return __variant_t{std::in_place_type<__decayed_std_tuple<_Args...>>,
                                 std::tuple<_Args &&...>{static_cast<_Args &&>(__args)...}};
            });
        }
        else
        {
          return __facade::__send(__state.__rcvr_, __tag, static_cast<_Args &&>(__args)...);
        }
      }

      // The standard says that the sender sends a variant, and an exception_ptr error, even
      // if the child never completes with a value, or if saving its values cannot throw. So
      // the completion signatures are given here, not derived. (The child is asked in the
      // environment that it sees, which is the receiver's forwarded.)
      template <class _Sender, class... _Env>
      static consteval auto __get_completion_signatures()
      {
        static_assert(__sender_for<_Sender, into_variant_t>);
        auto __completions = STDEXEC::get_completion_signatures<
          __child_of<_Sender>,
          __facade::__env_t<__algo, __facade::__child<0>, _Sender, _Env>...>();
        STDEXEC_IF_OK(__completions)
        {
          using __variant_t = __variant_for_t<__child_of<_Sender>, decltype(__completions)>;
          return STDEXEC::__transform_completion_signatures(
            __completions,
            __ignore_completion(),
            {},
            {},
            completion_signatures<set_value_t(__variant_t), set_error_t(std::exception_ptr)>());
        }
      }
    };
  }  // namespace __into_variant

  template <class _Sender>
  struct __into_variant_sender : __facade::__sender<into_variant_t, __, _Sender>
  {};

  template <class _Sender>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE
    __into_variant_sender(into_variant_t, __, _Sender) -> __into_variant_sender<_Sender>;

  //! @brief A pipeable sender adaptor that collapses a sender's multiple
  //!        value-completion signatures into a single
  //!        @c std::variant-of-tuples value completion.
  //!
  //! @c into_variant takes a sender whose @c set_value_t completion can be
  //! one of several shapes — e.g. `set_value_t(int)` *or*
  //! `set_value_t(std::string)` — and produces a sender that always
  //! value-completes with exactly one shape: a single
  //! `std::variant<std::tuple<Vs1...>, std::tuple<Vs2...>, ...>` datum
  //! whose alternatives match the input's possible value completions.
  //!
  //! This is the building block behind @c when_all_with_variant: it lifts
  //! any sender into the *single-value-completion* category that
  //! @c when_all and @c sync_wait require.
  //!
  //! Since it takes only one argument, @c into_variant is a sender adaptor
  //! closure object ([exec.adapt.obj]/4), so it can be piped directly:
  //!
  //! @code{.cpp}
  //! auto s1 = stdexec::into_variant(sndr);    // direct invocation
  //! auto s2 = sndr | stdexec::into_variant;   // pipe syntax
  //! auto s3 = sndr | stdexec::into_variant(); // also accepted
  //! @endcode
  //!
  //! **Completion signatures.**
  //!
  //! Given a predecessor sender @c sndr with value-completion signatures
  //!
  //! @code{.cpp}
  //! set_value_t(Vs1...)              // possibly several
  //! set_value_t(Vs2...)
  //! set_error_t(Es)...               // forwarded unchanged
  //! set_stopped_t()                  // forwarded unchanged
  //! @endcode
  //!
  //! the sender produced by `into_variant(sndr)` has completion
  //! signatures
  //!
  //! @code{.cpp}
  //! set_value_t(std::variant<std::tuple<Vs1...>, std::tuple<Vs2...>, ...>)
  //! set_error_t(Es)...               // unchanged
  //! set_error_t(std::exception_ptr)  // added if variant construction may
  //!                                  // throw
  //! set_stopped_t()                  // unchanged
  //! @endcode
  //!
  //! When @c sndr value-completes with arguments matching @c Vsi... the
  //! resulting sender value-completes with a variant engaged on the
  //! corresponding alternative.
  //!
  //! **Exception behavior.**
  //!
  //! If constructing the variant alternative (which involves decay-copying
  //! the original value arguments) throws, the exception is delivered
  //! through @c set_error_t(std::exception_ptr).
  //!
  //! **Cancellation.**
  //!
  //! @c into_variant does not interact with the stop token; it only
  //! reshapes the value channel.
  //!
  //! **Example.**
  //!
  //! @code{.cpp}
  //! #include <stdexec/execution.hpp>
  //!
  //! // Suppose sndr can value-complete with either int or std::string.
  //! auto wrapped = stdexec::into_variant(sndr);
  //! auto [v]     = stdexec::sync_wait(std::move(wrapped)).value();
  //! //  v: std::variant<std::tuple<int>, std::tuple<std::string>>
  //! std::visit([](auto&& tup) { use(tup); }, v);
  //! @endcode
  //!
  //! @see stdexec::when_all_with_variant  — applies @c into_variant to each
  //!                                        input internally
  //! @see stdexec::sync_wait_with_variant — variant-aware top-level wait
  //! @see stdexec::sync_wait              — requires a single value-completion
  //!                                        shape
  struct into_variant_t : sender_adaptor_closure<into_variant_t>
  {
    //! @brief Construct a sender that value-completes with a
    //!        @c std::variant of the possible value-completion tuples of
    //!        @c __sndr.
    //!
    //! @tparam _Sender A type satisfying @c stdexec::sender.
    //! @param __sndr   The predecessor sender. Forwarded into the result.
    //!
    //! @returns A sender with a single @c set_value_t completion whose
    //!          argument is a @c std::variant of `std::tuple<Vs...>`
    //!          alternatives.
    template <sender _Sender>
    constexpr auto operator()(_Sender &&__sndr) const -> __well_formed_sender auto
    {
      return __into_variant_sender{into_variant_t(), __(), static_cast<_Sender &&>(__sndr)};
    }

    //! @brief Returns @c *this, so that the older spelling
    //!        `sndr | into_variant()` keeps working.
    //!
    //! @returns A copy of this sender adaptor closure object.
    STDEXEC_ATTRIBUTE(always_inline)
    constexpr auto operator()() const noexcept -> into_variant_t
    {
      return *this;
    }
  };

  //! @brief The customization point object for the @c into_variant sender
  //! adaptor.
  //!
  //! @c into_variant is an instance of @c into_variant_t. See
  //! @ref into_variant_t for the full description and a usage example.
  //!
  //! @hideinitializer
  STDEXEC_GLOBAL_CONSTANT into_variant_t into_variant{};

  template <>
  struct __facade::__algorithm<into_variant_t> : __into_variant::__algo
  {};
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
