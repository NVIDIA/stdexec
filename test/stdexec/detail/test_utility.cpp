/*
 * Copyright (c) 2022 Lucian Radu Teodorescu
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
#include <catch2/catch_all.hpp>

#include <stdexec/__detail/__config.hpp>

#if STDEXEC_USE_MODULES()
import std;
import stdexec;
#else
#  include <stdexec/__detail/__meta.hpp>

#  include <optional>
#endif

using namespace std;
using namespace STDEXEC;

namespace
{

  TEST_CASE("transform identity will return the given types (wrapped in __mlist)",
            "[detail][transform]")
  {
    using tr  = __mtransform<__q1<__midentity>>;
    using res = __mcall<tr, int, char>;
    static_assert(is_same_v<res, __mlist<int, char>>);
  }

  TEST_CASE("transform can avoid the __mlist wrapping with __q1<__midentity>",
            "[detail][transform]")
  {
    using tr  = __mtransform<__q1<__midentity>, __qi<__midentity>>;
    using res = __mcall<tr, int>;
    static_assert(is_same_v<res, int>);
  }

  template <typename T>
  using as_optional = std::optional<T>;

  TEST_CASE("transform can wrap input types", "[detail][transform]")
  {
    using tr  = __mtransform<__q1<as_optional>>;
    using res = __mcall<tr, int, char>;
    static_assert(is_same_v<res, __mlist<optional<int>, optional<char>>>);
  }

  TEST_CASE("transform continuation can be used to wrap the result in another template",
            "[detail][transform]")
  {
    using tr  = __mtransform<__q1<as_optional>, __q<tuple>>;
    using res = __mcall<tr, int, char>;
    static_assert(is_same_v<res, tuple<optional<int>, optional<char>>>);
  }
  TEST_CASE("sort orders a type list independently of the input order", "[detail][sort]")
  {
    using sort = __msort<>;
    static_assert(is_same_v<__mcall<sort, int, char, double>, __mcall<sort, double, int, char>>);
    static_assert(is_same_v<__mcall<sort, int>, __mlist<int>>);
  }

  TEST_CASE("sort accepts an empty type list", "[detail][sort]")
  {
    static_assert(is_same_v<__mcall<__msort<>>, __mlist<>>);
    static_assert(is_same_v<__mcall<__munique<__msort<>>>, __mlist<>>);
  }

  // How many of _Us are _Ty
  template <class _Ty, class... _Us>
  inline constexpr size_t count_of = (size_t(is_same_v<_Ty, _Us>) + ... + 0);

  // Is the list a permutation of _Ts (which are distinct)?
  template <class _List, class... _Ts>
  inline constexpr bool is_permutation_of = false;

  template <class... _Us, class... _Ts>
  inline constexpr bool is_permutation_of<__mlist<_Us...>, _Ts...> =
    sizeof...(_Us) == sizeof...(_Ts) && ((count_of<_Ts, _Us...> == 1) && ...);

  template <class>
  struct sort_test_wrapper
  {};

  TEST_CASE("sort keeps every type of the list", "[detail][sort]")
  {
    using sorted = __mcall<__msort<>,
                           tuple<int>,
                           int,
                           sort_test_wrapper<char>,
                           int const,
                           char,
                           int &,
                           sort_test_wrapper<int>,
                           int *>;
    // (Types that differ only in a qualifier, or whose names begin with the
    // name of another, are different types.)
    static_assert(is_permutation_of<sorted,
                                    int,
                                    int const,
                                    int &,
                                    int *,
                                    char,
                                    tuple<int>,
                                    sort_test_wrapper<int>,
                                    sort_test_wrapper<char>>);
    // every order of the same types sorts to the same list
    static_assert(is_same_v<sorted,
                            __mcall<__msort<>,
                                    int *,
                                    sort_test_wrapper<int>,
                                    int &,
                                    char,
                                    int const,
                                    sort_test_wrapper<char>,
                                    int,
                                    tuple<int>>>);
    static_assert(is_same_v<sorted,
                            __mcall<__msort<>,
                                    int,
                                    int const,
                                    int &,
                                    int *,
                                    char,
                                    tuple<int>,
                                    sort_test_wrapper<int>,
                                    sort_test_wrapper<char>>>);
  }

  TEST_CASE("sort keeps the duplicates of a type", "[detail][sort]")
  {
    using sorted = __mcall<__msort<>, int, char, int, double, char, int>;
    static_assert(is_same_v<sorted, __mcall<__msort<>, char, int, int, int, double, char>>);
    static_assert(is_same_v<__mapply<__msize, sorted>, __msize_t<6>>);
    static_assert(is_permutation_of<__mapply<__munique<>, sorted>, int, char, double>);
  }

  TEST_CASE("sort passes the sorted types to its continuation", "[detail][sort]")
  {
    using sort = __msort<__q<tuple>>;
    static_assert(is_same_v<__mcall<sort, int>, tuple<int>>);
    static_assert(is_same_v<__mcall<sort, int, char, double>, __mcall<sort, char, double, int>>);
    static_assert(is_same_v<__mcall<sort, int, char, double>,
                            __mapply<__q<tuple>, __mcall<__msort<>, double, char, int>>>);
  }

  // A sorted list can be named in the signature of a function template.
  template <class... _Ts>
  auto sorted_in_signature(_Ts...) -> __mcall<__msort<>, _Ts...>;

  TEST_CASE("sort can be used in a function template's signature", "[detail][sort]")
  {
    static_assert(is_same_v<decltype(sorted_in_signature(1, 'a', 2.0)),
                            decltype(sorted_in_signature(2.0, 1, 'a'))>);
  }

  TEST_CASE("__mtry propagates the first error argument", "[detail][mtry]")
  {
    struct _FIRST_;
    struct _SECOND_;
    using first  = __mexception<_FIRST_>;
    using second = __mexception<_SECOND_>;
    using err1   = __mfind_error<first>;
    using err2   = __mfind_error<second>;

    using fn = __mtry<__q<__mlist>>;
    static_assert(is_same_v<__mcall<fn, int, char>, __mlist<int, char>>);
    static_assert(is_same_v<__mcall<fn>, __mlist<>>);
    static_assert(is_same_v<__mcall<fn, int, first, second>, err1>);
    static_assert(is_same_v<__mcall<fn, second, int, first>, err2>);
    static_assert(__merror<__mcall<fn, int, first>>);
  }

}  // namespace
