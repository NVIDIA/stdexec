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

#  include "__completion_behavior.hpp"
#  include "__concepts.hpp"
#  include "__env.hpp"
#  include "__meta.hpp"
#  include "__sender_introspection.hpp"
#  include "__utility.hpp"

#  if !STDEXEC_USE_MODULES()
#    include <type_traits>
#  endif

#  include "__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  namespace __detail
  {
    template <class _DomainOrTag, class _OpTag, class _Sender, class... _Env>
    concept __has_transform_sender = requires(_DomainOrTag __tag,
                                              _Sender    &&__sender,
                                              _Env const &...__env) {
      __tag.transform_sender(_OpTag(), static_cast<_Sender &&>(__sender), __env...);
    };

    template <class _DomainOrTag, class _OpTag, class _Sender, class... _Env>
    concept __has_nothrow_transform_sender = requires(_DomainOrTag __tag,
                                                      _Sender    &&__sender,
                                                      _Env const &...__env) {
      { __tag.transform_sender(_OpTag(), static_cast<_Sender &&>(__sender), __env...) } noexcept;
    };

    template <class _DomainOrTag, class _OpTag, class _Sender, class... _Env>
    using __transform_sender_result_t =
      decltype(_DomainOrTag{}.transform_sender(_OpTag(),
                                               __declval<_Sender>(),
                                               __declval<_Env const &>()...));

    template <class _DomainOrTag, class... _Args>
    concept __has_apply_sender = requires(_DomainOrTag __tag, _Args &&...__args) {
      __tag.apply_sender(static_cast<_Args &&>(__args)...);
    };

    template <class _Tag, class... _Args>
    using __apply_sender_result_t = decltype(_Tag{}.apply_sender(__declval<_Args>()...));
  }  // namespace __detail

  //////////////////////////////////////////////////////////////////////////////
  struct default_domain
  {
    template <class _OpTag, class _Sender, class _Env>
      requires __detail::__has_transform_sender<tag_of_t<_Sender>, _OpTag, _Sender, _Env>
    STDEXEC_ATTRIBUTE(always_inline)
    constexpr auto transform_sender(_OpTag, _Sender &&__sndr, _Env const &__env) const
      noexcept(__detail::__has_nothrow_transform_sender<tag_of_t<_Sender>, _OpTag, _Sender, _Env>)
        -> __detail::__transform_sender_result_t<tag_of_t<_Sender>, _OpTag, _Sender, _Env>
    {
      // The tag is named rather than a temporary, and cast rather than passed
      // to std::move, because GCC before 14 moves the result of a static
      // member function called through either of those
      // (https://gcc.gnu.org/bugzilla/show_bug.cgi?id=110441).
      tag_of_t<_Sender> __tag{};
      return static_cast<tag_of_t<_Sender> &&>(__tag)
        .transform_sender(_OpTag(), static_cast<_Sender &&>(__sndr), __env);
    }

    template <class _OpTag, class _Sender, class _Env>
    STDEXEC_ATTRIBUTE(always_inline)
    constexpr auto transform_sender(_OpTag, _Sender &&__sndr, _Env const &) const noexcept
      -> _Sender &&
    {
      return static_cast<_Sender &&>(__sndr);
    }

    template <class _Tag, class... _Args>
      requires __detail::__has_apply_sender<_Tag, _Args...>
    STDEXEC_ATTRIBUTE(always_inline)
    constexpr auto apply_sender(_Tag, _Args &&...__args) const
      -> __detail::__apply_sender_result_t<_Tag, _Args...>
    {
      // Named and cast, not a temporary, for GCC before 14, as in
      // transform_sender above.
      _Tag __tag{};
      return static_cast<_Tag &&>(__tag).apply_sender(static_cast<_Args &&>(__args)...);
    }
  };

  //! @brief Concept that checks whether a domain's sender transform behaves
  //! like that of @c default_domain when passed the same arguments. The concept
  //! is modeled when either of the following is
  template <class _Domain, class _OpTag, class _Sndr, class _Env>
  concept __default_domain_like =
    (!__detail::__has_transform_sender<_Domain, _OpTag, _Sndr, _Env>)
    || __same_as<
      __decay_t<__detail::__transform_sender_result_t<_Domain, _OpTag, _Sndr, _Env>>,
      __decay_t<__detail::__transform_sender_result_t<default_domain, _OpTag, _Sndr, _Env>>>;

  template <class... _Domains>
  struct indeterminate_domain
  {
    constexpr indeterminate_domain() = default;

    STDEXEC_ATTRIBUTE(host, device)
    constexpr indeterminate_domain(__ignore) noexcept {}

    //! @brief Transforms a sender with an optional environment.
    //!
    //! @tparam _OpTag Either start_t or set_value_t.
    //! @tparam _Sndr The type of the sender.
    //! @tparam _Env The type of the environment.
    //! @param __sndr The sender to be transformed.
    //! @param __env The environment used for the transformation.
    //! @return `default_domain{}.transform_sender(_OpTag{}, std::forward<_Sndr>(__sndr), __env)`
    //! @pre Every type in @c _Domains... must behave like @c default_domain
    //! when passed the same arguments. If this check fails, the
    //! @c static_assert triggers with: "ERROR: indeterminate domains: cannot
    //! pick an algorithm customization"
    template <class _OpTag, class _Sndr, class _Env>
    [[nodiscard]]
    static constexpr auto transform_sender(_OpTag, _Sndr &&__sndr, _Env const &__env)
      noexcept(__detail::__has_nothrow_transform_sender<default_domain, _OpTag, _Sndr, _Env>)
        -> __detail::__transform_sender_result_t<default_domain, _OpTag, _Sndr, _Env>
    {
      static_assert((__default_domain_like<_Domains, _OpTag, _Sndr, _Env> && ...),
                    "ERROR: indeterminate domains: cannot pick an algorithm customization");
      return default_domain().transform_sender(_OpTag{}, static_cast<_Sndr &&>(__sndr), __env);
    }
  };

  namespace __detail
  {
    template <class... _Domains>
    using __indeterminate_domain_t = __if_c<sizeof...(_Domains) == 1,
                                            decltype((_Domains(), ...)),
                                            indeterminate_domain<_Domains...>>;

    template <class... _DomainSet>
    using __domain_from_set_t =
      __mcall<__if<__mcall<__mcontains<indeterminate_domain<>>, _DomainSet...>,
                   __mconst<indeterminate_domain<>>,
                   __q<__indeterminate_domain_t>>,
              _DomainSet...>;

    // The domains that _Domain stands for: those of an indeterminate_domain
    // that names some, and otherwise _Domain itself. (indeterminate_domain<>
    // names none. It says that nothing is known, and stays as it is.)
    template <class _Domain>
    struct __domain_leaves
    {
      using __t = __mlist<_Domain>;
    };

    template <class _Domain, class... _Domains>
    struct __domain_leaves<indeterminate_domain<_Domain, _Domains...>>
    {
      using __t = __mcall<__mconcat<>,
                          typename __domain_leaves<_Domain>::__t,
                          typename __domain_leaves<_Domains>::__t...>;
    };

    // The domain that stands for a set of domains: the one domain, or an
    // indeterminate_domain of all of them.
    //
    // The result does not depend on the order of _Domains, or on how they are
    // grouped: indeterminate_domains among them are replaced by the domains
    // they name, duplicates are removed, and the rest is sorted. So senders
    // that complete on the same set of domains report the same type, however
    // their completion domains were combined, and no indeterminate_domain
    // made here has another among its arguments.
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class... _Domains>
    using __make_domain_t =
      __mapply<__munique<__msort<__q<__domain_from_set_t>>>,
               __mcall<__mconcat<>, typename __domain_leaves<_Domains>::__t...>>;

    // Whether two domains are the same for the purpose of comparing what a
    // sender or scheduler claims with what is known. indeterminate_domains
    // that name the same set of domains are, whatever the order of their
    // arguments: they all dispatch to default_domain.
    template <class _Domain1, class _Domain2>
    inline constexpr bool __same_domain_v = __same_as<_Domain1, _Domain2>;

    template <class... _Domains1, class... _Domains2>
    inline constexpr bool
      __same_domain_v<indeterminate_domain<_Domains1...>, indeterminate_domain<_Domains2...>> =
        __same_as<__make_domain_t<_Domains1...>, __make_domain_t<_Domains2...>>;

    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Domain1, class _Domain2>
    concept __same_domain_as = __same_domain_v<_Domain1, _Domain2>;

    // Common domain for a set of domains
    template <class... _Domains>
    constexpr auto __common_domain_fn() noexcept
    {
      if constexpr (__mcallable_q<std::common_type_t, _Domains...>)
      {
        return std::common_type_t<_Domains...>{};
      }
      // NOT TO SPEC: If each domain in Domains... is convertible to
      // default_domain, then the common domain is default_domain.
      else if constexpr (__mcallable_q<std::common_type_t, default_domain, _Domains...>)
      {
        return std::common_type_t<default_domain, _Domains...>{};
      }
      else
      {
        return __make_domain_t<_Domains...>{};
      }
    }
  }  // namespace __detail

  //////////////////////////////////////////////////////////////////////////////
  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Tag, sender _Sender, class... _Env>
    requires __sends<_Tag, _Sender, _Env...>
  using __completion_domain_of_t = __completion_domain_t<_Tag, env_of_t<_Sender>, _Env const &...>;

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class... _Domains>
  using __common_domain_t = decltype(__detail::__common_domain_fn<_Domains...>());

  template <class _Domain>
  using __ensure_valid_domain_t = __unless_one_of_t<_Domain, indeterminate_domain<>>;

  namespace __detail
  {
    // (These name the query calls directly, not through __call_result_t, an alias that
    // would add its own types to each use.)
    template <class _Env>
    using __starting_domain_t = decltype(STDEXEC::get_domain(__declval<_Env const &>()));

    template <class _Tag, class _Sender, class... _Env>
    using __completing_domain_t =
      decltype(__declval<get_completion_domain_t<_Tag> const &>()(__declval<env_of_t<_Sender>>(),
                                                                  __declval<_Env const &>()...));

    template <class _Sch, class... _Env>
    using __scheduler_domain_t =
      decltype(__declval<get_completion_domain_t<set_value_t> const &>()(__declval<_Sch>(),
                                                                         __declval<_Env>()...));

    constexpr auto __find_pos(bool const *const __begin, bool const *const __end) noexcept -> size_t
    {
      for (bool const *__where = __begin; __where != __end; ++__where)
      {
        if (*__where)
        {
          return static_cast<size_t>(__where - __begin);
        }
      }
      return __npos;
    }
  }  // namespace __detail

  //! @brief A wrapper around an environment that hides a set of queries.
  template <class _Env, class... _Queries>
  struct __hide_query
  {
    constexpr explicit __hide_query(_Env __env, _Queries...) noexcept
      : __env_(static_cast<_Env &&>(__env))
    {}

    template <class _Env2 = _Env, __none_of<_Queries...> _Query, class... _As>
      requires __queryable_with<_Env2, _Query, _As...>
    constexpr auto
    query(_Query, _As &&...__as) const noexcept(__nothrow_queryable_with<_Env2, _Query, _As...>)
      -> __query_result_t<_Env2, _Query, _As...>
    {
      return __env_.query(_Query(), static_cast<_As &&>(__as)...);
    }

   private:
    _Env __env_;
  };

  // (The environment is held as __env::__held_t says.)
  template <class _Env, class... _Queries>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE
  __hide_query(_Env &&, _Queries...) -> __hide_query<__env::__held_t<_Env>, _Queries...>;

  //! @brief A wrapper around an environment that hides the get_start_scheduler
  //! and get_domain queries.
  template <class _Env>
  struct __hide_scheduler : __hide_query<_Env, get_start_scheduler_t, get_domain_t>
  {
    constexpr explicit __hide_scheduler(_Env __env) noexcept
      : __hide_query<_Env, get_start_scheduler_t, get_domain_t>{static_cast<_Env &&>(__env), {}, {}}
    {}
  };

  template <class _Env>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE
  __hide_scheduler(_Env &&) -> __hide_scheduler<__env::__held_t<_Env>>;

  //////////////////////////////////////////////////////////////////////////////
  //! @brief A query type for asking a sender's attributes for the domain on
  //! which that sender will complete. As with @c get_domain, it is used in tag
  //! dispatching to find a custom implementation of a sender algorithm.
  //!
  //! @tparam _Tag one of set_value_t, set_error_t, or set_stopped_t
  template <class _Tag>
  struct get_completion_domain_t
  {
    template <class Sig>
    inline static constexpr get_completion_domain_t<_Tag> (*signature)(Sig) = nullptr;

    // This function object reads the completion domain from an attribute object
    // or a scheduler, accounting for the fact that the query member function
    // may or may not accept an environment.
    struct __read_query_t
    {
      template <class _Attrs, class... _Env>
        requires(__queryable_with<_Attrs, get_completion_domain_t, _Env const &> || ...)
             || __queryable_with<_Attrs, get_completion_domain_t>
      constexpr auto operator()(_Attrs const &, _Env const &...) const noexcept
      {
        if constexpr ((__queryable_with<_Attrs, get_completion_domain_t, _Env const &> || ...))
        {
          return (__decay_t<__query_result_t<_Attrs, get_completion_domain_t, _Env const &>>{},
                  ...);
        }
        else
        {
          return __decay_t<__query_result_t<_Attrs, get_completion_domain_t>>{};
        }
      }
    };

   private:
    template <class _Sch, class... _Env, class _Domain>
    static consteval auto __check_domain_(_Domain) noexcept
    {
      static_assert(
        __detail::__same_domain_as<_Domain, __detail::__scheduler_domain_t<_Sch, _Env const &...>>,
        "the sender claims to complete on a domain that is not the domain of its completion "
        "scheduler");
    }

    template <class _Attrs, class... _Env, class _Domain>
    static consteval auto __check_domain(_Domain) noexcept -> _Domain
    {
      // Sanity check: if a completion scheduler can be determined from the
      // attributes (not the environment), then its domain must match the domain
      // returned by the attributes.
      if constexpr (!__same_as<_Tag, void>)
      {
        if constexpr (__callable<get_completion_scheduler_t<_Tag>, _Attrs const &, _Env const &...>)
        {
          using __sch_t =
            __call_result_t<get_completion_scheduler_t<_Tag>, _Attrs const &, _Env const &...>;
          // Skip check if the "scheduler" is the same as the domain or the
          // attributes (this can happen with __prop_like which answers any
          // query with the same type)
          if constexpr (!__same_as<__sch_t, _Attrs>)
          {
            __check_domain_<__sch_t, _Env...>(_Domain{});
          }
        }
      }
      return {};
    }

    template <class _Attrs, class... _Env>
    static constexpr auto __get_domain() noexcept
    {
      // If __attrs has a completion domain, then return it:
      if constexpr (__callable<__read_query_t, _Attrs const &, _Env const &...>)
      {
        using __domain_t = __call_result_t<__read_query_t, _Attrs const &, _Env const &...>;
        return __check_domain<_Attrs, _Env...>(__domain_t{});
      }
      // Otherwise, if _Tag is void, fall back to querying for the set_value_t
      // completion domain:
      else if constexpr (__same_as<_Tag, void>)
      {
        if constexpr (__callable<get_completion_domain_t<set_value_t>,
                                 _Attrs const &,
                                 _Env const &...>)
        {
          using __domain_t =
            __call_result_t<get_completion_domain_t<set_value_t>, _Attrs const &, _Env const &...>;
          return __check_domain<_Attrs, _Env...>(__domain_t{});
        }
        else
        {
          return void();
        }
      }
      // Otherwise, if __attrs has a completion scheduler, we can ask that
      // scheduler for its completion domain.
      else if constexpr (__callable<get_completion_scheduler_t<_Tag>,
                                    _Attrs const &,
                                    _Env const &...>)
      {
        using __sch_t =
          __call_result_t<get_completion_scheduler_t<_Tag>, _Attrs const &, _Env const &...>;
        using __read_query_t = typename get_completion_domain_t<set_value_t>::__read_query_t;

        if constexpr (__callable<__read_query_t, __sch_t, _Env const &...>)
        {
          using __domain_t = __call_result_t<__read_query_t, __sch_t, _Env const &...>;
          return __domain_t{};
        }
        // Otherwise, if the scheduler's sender indicates that it completes
        // where it starts, we can ask the environment for its domain.
        else if constexpr (__completes_where_it_starts<
                             _Tag,
                             env_of_t<__call_result_t<schedule_t, __sch_t>>,
                             _Env...>
                           && __callable<get_domain_t, _Env const &...>)
        {
          return __call_result_t<get_domain_t, _Env const &...>{};
        }
        // Otherwise, if we are asking "late" (with an environment), return the
        // default_domain
        else if constexpr (sizeof...(_Env) != 0)
        {
          return default_domain{};
        }
      }
      // Otherwise, if the attributes indicates that the sender completes where
      // it starts, we can ask the environment for its domain.
      else if constexpr (__completes_where_it_starts<_Tag, _Attrs, _Env...>
                         && __callable<get_domain_t, _Env const &...>)
      {
        return __call_result_t<get_domain_t, _Env const &...>{};
      }
      // Otherwise, if we are asking "late" (with an environment), return the
      // default_domain
      else if constexpr (sizeof...(_Env) != 0)
      {
        return default_domain{};
      }
      // Otherwise, no completion domain can be determined. Return void.
    }

    template <class _Attrs, class... _Env>
    using __result_t = __unless_one_of_t<decltype(__get_domain<_Attrs, _Env...>()), void>;

   public:
    template <class _Attrs, class... _Env>
    constexpr auto
    operator()(_Attrs const &, _Env const &...) const noexcept -> __result_t<_Attrs, _Env...>
    {
      return {};
    }

    static constexpr auto query(forwarding_query_t) noexcept -> bool
    {
      return true;
    }
  };

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Tag, class _Sender, class... _Env>
  concept __has_completion_domain_for =
    __sends<_Tag, _Sender, _Env...>
    && __callable<get_completion_domain_t<_Tag>, env_of_t<_Sender>, _Env const &...>;

  struct get_domain_t
  {
    template <class _Sig>
    inline static constexpr get_domain_t (*signature)(_Sig) = nullptr;

   private:
    // The domain of the environment's start scheduler: the completion domain
    // of the scheduler that its schedule sender completes on. (The scheduler
    // is asked in an environment that does not name it, or its domain.)
    template <class _Env>
    using __start_scheduler_env_t = __hide_scheduler<__env::__held_t<_Env const &>>;

    template <class _Env>
    using __start_scheduler_domain_t = __detail::__scheduler_domain_t<
      __call_result_t<get_completion_scheduler_t<set_value_t>,
                      __call_result_t<get_start_scheduler_t, _Env const &>,
                      __start_scheduler_env_t<_Env>>,
      __start_scheduler_env_t<_Env>>;

   public:
    // Query with a .query member function:
    template <class _Env>
    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    constexpr auto operator()(_Env const &) const noexcept -> auto
    {
      if constexpr (__queryable_with<_Env const &, get_domain_t>)
      {
        using __domain_t = __decay_t<__query_result_t<_Env, get_domain_t>>;
        // Sanity check: an environment that names both a domain and a start
        // scheduler says twice where the operation is started. The domain
        // must be the start scheduler's, or code that has only the domain and
        // code that has the scheduler would find different customizations.
        if constexpr (requires { typename __start_scheduler_domain_t<_Env>; })
        {
          static_assert(__same_as<__domain_t, __start_scheduler_domain_t<_Env>>,
                        "the environment's domain is not the domain of its start scheduler");
        }
        return __domain_t{};
      }
      else if constexpr (__callable<get_start_scheduler_t, _Env const &>)
      {
        return __start_scheduler_domain_t<_Env>{};
      }
      else
      {
        return default_domain{};
      }
    }

    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    static consteval auto query(forwarding_query_t) noexcept -> bool
    {
      return true;
    }
  };

#  if STDEXEC_NVCC() && STDEXEC_MSVC()
  STDEXEC_MODULE_EXPORT
  template <class _Tag = void>
  STDEXEC_GLOBAL_CONSTANT_TEMPLATE get_completion_domain_t<_Tag> get_completion_domain{};
#  elif !STDEXEC_GCC() || defined(__OPTIMIZE_SIZE__)
  template <class _Tag>
  STDEXEC_GLOBAL_CONSTANT_TEMPLATE get_completion_domain_t<_Tag> get_completion_domain{};
#  else
  template <>
  STDEXEC_GLOBAL_CONSTANT get_completion_domain_t<> get_completion_domain<>{};
  template <>
  STDEXEC_GLOBAL_CONSTANT get_completion_domain_t<set_value_t> get_completion_domain<set_value_t>{};
  template <>
  STDEXEC_GLOBAL_CONSTANT get_completion_domain_t<set_error_t> get_completion_domain<set_error_t>{};
  template <>
  STDEXEC_GLOBAL_CONSTANT get_completion_domain_t<set_stopped_t>
                          get_completion_domain<set_stopped_t>{};
#  endif

  STDEXEC_GLOBAL_CONSTANT get_domain_t get_domain{};
}  // namespace STDEXEC

// Specializations of std::common_type for STDEXEC::indeterminate_domain
namespace std
{

  template <class... _Ds, class _Domain>
  struct common_type<::STDEXEC::indeterminate_domain<_Ds...>, _Domain>
  {
    using type = ::STDEXEC::__detail::__make_domain_t<_Ds..., _Domain>;
  };

  template <class _Domain, class... _Ds>
  struct common_type<_Domain, ::STDEXEC::indeterminate_domain<_Ds...>>
  {
    using type = ::STDEXEC::__detail::__make_domain_t<_Ds..., _Domain>;
  };

  template <class... _As, class... _Bs>
  struct common_type<::STDEXEC::indeterminate_domain<_As...>,
                     ::STDEXEC::indeterminate_domain<_Bs...>>
  {
    using type = ::STDEXEC::__detail::__make_domain_t<_As..., _Bs...>;
  };

}  // namespace std

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
