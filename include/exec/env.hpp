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

#include "../stdexec/__detail/__config.hpp"

#if STDEXEC_USE_MODULES()
import stdexec;
#else
#  include "../stdexec/execution.hpp"
#endif

#include "../stdexec/__detail/__prologue.hpp"

STDEXEC_PRAGMA_PUSH()
STDEXEC_PRAGMA_IGNORE_EDG(1302)

namespace experimental::execution
{
  template <class _Tag, class _Value>
  using with_t = STDEXEC::prop<_Tag, _Value>;

  namespace __envs
  {
    struct __with_t
    {
      template <class _Tag, class _Value>
      constexpr auto operator()(_Tag, _Value&& __val) const
      {
        return STDEXEC::prop{_Tag(), static_cast<_Value&&>(__val)};
      }
    };

    template <class _Env, class _Query>
    struct __without
    {
      template <STDEXEC::__not_same_as<_Query> _OtherQuery, class... _Args>
        requires STDEXEC::__queryable_with<_Env, _OtherQuery, _Args...>
      constexpr auto query(_OtherQuery, _Args&&... __args) const
        noexcept(STDEXEC::__nothrow_queryable_with<_Env, _OtherQuery, _Args...>)
          -> STDEXEC::__query_result_t<_Env, _OtherQuery, _Args...>
      {
        return __env_.query(_OtherQuery(), static_cast<_Args&&>(__args)...);
      }

      STDEXEC_ATTRIBUTE(no_unique_address)
      _Env __env_;
    };

    struct __without_t
    {
      template <class _Env, class _Query>
        requires STDEXEC::__queryable_with<_Env, _Query>
      constexpr auto operator()(_Env&& __env, _Query) const
        noexcept(STDEXEC::__nothrow_constructible_from<__without<_Env, _Query>, _Env>)
          -> __without<_Env, _Query>
      {
        return __without<_Env, _Query>{static_cast<_Env&&>(__env)};
      }

      template <class _Env, class _Query>
      constexpr auto operator()(_Env&& __env, _Query) const
        noexcept(STDEXEC::__nothrow_move_constructible<_Env>) -> _Env
      {
        return static_cast<_Env&&>(__env);
      }
    };

    // For making an environment from key/value pairs and optionally
    // another environment.
    struct __make_env_t
    {
      template <STDEXEC::__nothrow_move_constructible _Base,
                STDEXEC::__nothrow_move_constructible _Env>
      constexpr auto
      operator()(_Base&& __base, _Env&& __env) const noexcept -> STDEXEC::__join_env_t<_Env, _Base>
      {
        return STDEXEC::__env::__join(static_cast<_Env&&>(__env), static_cast<_Base&&>(__base));
      }

      template <STDEXEC::__nothrow_move_constructible _Env>
      constexpr auto operator()(_Env&& __env) const noexcept -> _Env
      {
        return static_cast<_Env&&>(__env);
      }
    };
  }  // namespace __envs

  inline constexpr __envs::__with_t     with{};
  inline constexpr __envs::__without_t  without{};
  inline constexpr __envs::__make_env_t make_env{};

  template <class... _Ts>
  using make_env_t = STDEXEC::__result_of<make_env, _Ts...>;

  template <class _Fun>
  struct env_from
  {
    static_assert(STDEXEC::__nothrow_move_constructible<_Fun>);

    template <class _Query, class... _Args>
      requires STDEXEC::__callable<_Fun const &, _Query, _Args...>
    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    auto query(_Query, _Args&&... __args) const
      noexcept(STDEXEC::__nothrow_callable<_Fun const &, _Query, _Args...>)
        -> STDEXEC::__call_result_t<_Fun const &, _Query, _Args...>
    {
      return __fun_(_Query(), static_cast<_Args&&>(__args)...);
    }

    STDEXEC_ATTRIBUTE(no_unique_address) _Fun __fun_;
  };

  template <class _Fun>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE env_from(_Fun) -> env_from<_Fun>;

  namespace __read_with_default
  {
    using namespace STDEXEC;

    struct __read_with_default_t;

    // The data of the sender: the default, and the query that it is the default of
    template <class _Query, class _Default>
    struct __data
    {
      using __query_t   = _Query;
      using __default_t = _Default;

      STDEXEC_ATTRIBUTE(no_unique_address)
      _Default __default_;
    };

    // The state holds the default only if the receiver's environment cannot answer the
    // query. (Otherwise the default is not moved, and _Stored is __ignore.)
    template <class _Receiver, class _Query, class _Stored>
    struct __state
    {
      using __query_t = _Query;

      template <class _CvDefault>
      constexpr explicit __state(_Receiver&& __rcvr, _CvDefault&& __default)
        noexcept(__nothrow_constructible_from<_Stored, _CvDefault>)
        : __rcvr_(static_cast<_Receiver&&>(__rcvr))
        , __default_(static_cast<_CvDefault&&>(__default))
      {}

      STDEXEC_IMMOVABLE(__state);

      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Receiver __rcvr_;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Stored   __default_;
    };

    template <class _Sender, class _Receiver>
    using __state_for_t = __state<
      _Receiver,
      typename __decay_t<_Sender>::__data_t::__query_t,
      __if_c<__callable<typename __decay_t<_Sender>::__data_t::__query_t, env_of_t<_Receiver>>,
             __ignore,
             typename __decay_t<_Sender>::__data_t::__default_t>>;

    // read_with_default(query, default) completes inline with the result of the query on the
    // receiver's environment, or with the default if the environment has no answer. Its
    // completions depend on that environment.
    struct __algo : __facade::__defaults
    {
      template <class _Sender>
      static constexpr bool __depends_on_env = true;

      template <class _Sender, class _Receiver>
      static constexpr auto __get_state(_Sender&& __sndr, _Receiver __rcvr)
        noexcept(__nothrow_constructible_from<
                 __state_for_t<_Sender, _Receiver>,
                 _Receiver,
                 __copy_cvref_t<_Sender, typename __decay_t<_Sender>::__data_t::__default_t>>)
          -> __state_for_t<_Sender, _Receiver>
      {
        return __state_for_t<_Sender, _Receiver>(
          static_cast<_Receiver&&>(__rcvr),
          __facade::__get_data(static_cast<_Sender&&>(__sndr)).__default_);
      }

      template <class _State, class _Children>
      static constexpr auto __start(_State& __state, _Children&) noexcept
      {
        using __query_t = _State::__query_t;
        using __env_t   = decltype(STDEXEC::get_env(__state.__rcvr_));
        if constexpr (__callable<__query_t, __env_t>)
        {
          return __facade::__set_value_from<__read_with_default_t>(__state.__rcvr_,
                                                                   __query_t(),
                                                                   STDEXEC::get_env(
                                                                     __state.__rcvr_));
        }
        else
        {
          using __default_t = decltype(__state.__default_);
          return __facade::__send(__state.__rcvr_,
                                  set_value,
                                  static_cast<__default_t&&>(__state.__default_));
        }
      }
    };

    struct __read_with_default_t;

    template <class _Data>
    struct read_with_default_sender : STDEXEC::__facade::__sender<__read_with_default_t, _Data>
    {};

    template <class _Data>
    STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE
      read_with_default_sender(__read_with_default_t, _Data) -> read_with_default_sender<_Data>;

    struct __read_with_default_t
    {
      template <class _Query, class _Default>
      constexpr auto operator()(_Query, _Default&& __default) const  //
        noexcept(__nothrow_decay_copyable<_Default>)
      {
        return read_with_default_sender{__read_with_default_t(),
                                        __data<_Query, __decay_t<_Default>>{
                                          static_cast<_Default&&>(__default)}};
      }
    };
  }  // namespace __read_with_default

  inline constexpr __read_with_default::__read_with_default_t read_with_default{};

  [[deprecated("exec::write has been renamed to " STDEXEC_PP_STRINGIZE(STDEXEC) "::write_env")]]
  inline constexpr STDEXEC::__write_env_t write{};
  [[deprecated("exec::write_env has been moved to the " STDEXEC_PP_STRINGIZE(STDEXEC) ":: "
                                                                                      "namespace")]]
  inline constexpr STDEXEC::__write_env_t write_env{};

  namespace __write_attrs
  {
    using namespace STDEXEC;

    struct __write_attrs_t;

    // write_attrs(sndr, attrs): the child's completions, and its attributes, except that the
    // ones in attrs override the others. A query that attrs answers gets its answer, and any
    // other query gets the attributes that the facade derives from the child.
    struct __algo : __facade::__defaults
    {
      template <class _Sender>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      static constexpr auto __get_attrs(_Sender const & __sndr) noexcept
      {
        using __attrs_t   = __decay_t<decltype(__facade::__get_data(__sndr))>;
        using __derived_t = __facade::__attrs<__algo, _Sender>;
        return env<__attrs_t const &, __derived_t>{__facade::__get_data(__sndr),
                                                   __derived_t{__sndr}};
      }
    };

    struct __write_attrs_t;

    template <class _Attrs, class _Sender>
    struct write_attrs_sender : STDEXEC::__facade::__sender<__write_attrs_t, _Attrs, _Sender>
    {};

    template <class _Attrs, class _Sender>
    STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE
      write_attrs_sender(__write_attrs_t, _Attrs, _Sender) -> write_attrs_sender<_Attrs, _Sender>;

    struct __write_attrs_t
    {
      template <class _Sender, class _Attrs>
      STDEXEC_ATTRIBUTE(host, device)
      constexpr auto operator()(_Sender snd, _Attrs __attrs_) const
      {
        return write_attrs_sender{__write_attrs_t(),
                                  static_cast<_Attrs&&>(__attrs_),
                                  static_cast<_Sender&&>(snd)};
      }

      template <class _Attrs>
      STDEXEC_ATTRIBUTE(host, device)
      constexpr auto operator()(_Attrs __attrs_) const
      {
        return STDEXEC::__closure(*this, static_cast<_Attrs&&>(__attrs_));
      }
    };
  }  // namespace __write_attrs

  inline constexpr __write_attrs::__write_attrs_t write_attrs{};

}  // namespace experimental::execution

namespace exec = experimental::execution;

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  template <>
  struct __facade::__algorithm<exec::__read_with_default::__read_with_default_t>
    : exec::__read_with_default::__algo
  {};

  template <>
  struct __facade::__algorithm<exec::__write_attrs::__write_attrs_t> : exec::__write_attrs::__algo
  {};
}  // namespace STDEXEC

STDEXEC_PRAGMA_POP()

#include "../stdexec/__detail/__epilogue.hpp"
