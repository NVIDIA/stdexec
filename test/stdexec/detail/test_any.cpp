/*
 * Copyright (c) 2025 NVIDIA Corporation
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
#include <catch2/catch_all.hpp>  // IWYU pragma: keep

#include <stdexec/__detail/__config.hpp>

// Before the includes, so that it also covers the stdexec headers. Clang 16
// warns about their `if consteval` when test_consteval() below uses them.
STDEXEC_PRAGMA_PUSH()
STDEXEC_PRAGMA_IGNORE_GNU("-Wredundant-consteval-if")

#if STDEXEC_USE_MODULES()
import std;
import stdexec;
#else
#  include <stdexec/__detail/__any.hpp>

#  include <cstdio>
#endif

// NOLINTBEGIN(modernize-use-override)

namespace any = STDEXEC::__any;

namespace
{
  template <class _Value>
  struct test_allocator
  {
    using value_type = _Value;

    constexpr explicit test_allocator(std::size_t &bytes)
      : bytes_(bytes)
    {}

    template <class _Other>
    constexpr test_allocator(test_allocator<_Other> const &other) noexcept
      : bytes_(other.bytes_)
    {}

    [[nodiscard]]
    constexpr _Value *allocate(std::size_t n)
    {
      bytes_ += n * sizeof(_Value);
      return static_cast<_Value *>(::operator new(n * sizeof(_Value)));
    }

    constexpr void deallocate(_Value *ptr, std::size_t n) noexcept
    {
      bytes_ -= n * sizeof(_Value);
      ::operator delete(ptr);
    }

    bool operator==(test_allocator const &other) const noexcept
    {
      return &bytes_ == &other.bytes_;
    }

   private:
    template <class>
    friend struct test_allocator;

    std::size_t &bytes_;
  };

  static_assert(STDEXEC::__simple_allocator<test_allocator<int>>);

  template <class Base>
  struct ifoo : any::__interface_base<ifoo, Base>
  {
    using ifoo::__interface_base::__interface_base;

    constexpr virtual void foo()
    {
      any::__value(*this).foo();
    }

    constexpr virtual void cfoo() const
    {
      any::__value(*this).cfoo();
    }
  };

  template <class Base>
  struct ibar : any::__interface_base<ibar, Base, any::__extends<ifoo, any::__icopyable>>
  {
    using ibar::__interface_base::__interface_base;

    constexpr virtual void bar()
    {
      any::__value(*this).bar();
    }
  };

  template <class Base>
  struct ibaz : any::__interface_base<ibaz, Base, any::__extends<ibar>, 5 * sizeof(void *)>
  {
    using ibaz::__interface_base::__interface_base;

    constexpr ~ibaz() = default;

    constexpr virtual void baz()
    {
      any::__value(*this).baz();
    }
  };

  using Small = char;
  using Big   = char[sizeof(any::__any<ibaz>) + 1];

  template <class State>
  struct foobar
  {
    constexpr void foo()
    {
      STDEXEC_IF_NOT_CONSTEVAL
      {
        std::printf("foo override, __value = %d\n", __value);
      }
    }

    constexpr void cfoo() const
    {
      STDEXEC_IF_NOT_CONSTEVAL
      {
        std::printf("cfoo override, __value = %d\n", __value);
      }
    }

    constexpr void bar()
    {
      STDEXEC_IF_NOT_CONSTEVAL
      {
        std::printf("bar override, __value = %d\n", __value);
      }
    }

    constexpr void baz()
    {
      STDEXEC_IF_NOT_CONSTEVAL
      {
        std::printf("baz override, __value = %d\n", __value);
      }
    }

    bool operator==(foobar const &other) const noexcept = default;

    int   __value = 42;
    State state;
  };

  static_assert(
    std::derived_from<any::__iabstract<any::__icopyable>, any::__iabstract<any::__imovable>>);
  static_assert(std::derived_from<any::__iabstract<ibar>, any::__iabstract<ifoo>>);
  static_assert(!std::derived_from<any::__iabstract<ibar>, any::__iabstract<any::__icopyable>>);
  static_assert(any::__extension_of<any::__iabstract<ibar>, any::__icopyable>);

  // Test the Diamond of Death inheritance problem:
  template <class Base>
  struct IFoo : any::__interface_base<IFoo, Base, any::__extends<any::__icopyable>>
  {
    using IFoo::__interface_base::__interface_base;

    constexpr virtual void foo()
    {
      any::__value(*this).foo();
    }
  };

  template <class Base>
  struct IBar : any::__interface_base<IBar, Base, any::__extends<any::__icopyable>>
  {
    using IBar::__interface_base::__interface_base;

    constexpr virtual void bar()
    {
      any::__value(*this).bar();
    }
  };

  template <class Base>
  struct IBaz : any::__interface_base<IBaz, Base, any::__extends<IFoo, IBar>>  // inherits twice
                                                                               // from __icopyable
  {
    using IBaz::__interface_base::__interface_base;

    constexpr virtual void baz()
    {
      any::__value(*this).baz();
    }
  };

  static_assert(std::derived_from<any::__iabstract<IBaz>, any::__iabstract<IFoo>>);
  static_assert(std::derived_from<any::__iabstract<IBaz>, any::__iabstract<any::__icopyable>>);

  template <class T>
  void test_deadly_diamond_of_death()
  {
    any::__any<IBaz> m(foobar<T>{});

    m.foo();
    m.bar();
    m.baz();
  }

  static_assert(any::__iabstract<ifoo>::__buffer_size < any::__iabstract<ibaz>::__buffer_size);

  // An __any (or __any_ptr) of an interface is not made from one of an
  // interface that extends it, and does not compare equal to one of another
  // interface.
  static_assert(!std::constructible_from<any::__any<ifoo>, any::__any<ibaz>>);
  static_assert(!std::convertible_to<any::__any_ptr<ibaz>, any::__any_ptr<ifoo>>);
  static_assert(!std::equality_comparable_with<any::__any<any::__iequality_comparable>,
                                               any::__any<any::__isemiregular>>);

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
  // test constant evaluation works
  template <class T>
  consteval void test_consteval()
  {
    any::__any<ibaz> m(foobar<T>{});
    [[maybe_unused]]
    auto x = any::__any_static_cast<foobar<T>>(m);
    x      = any::__any_cast<foobar<T>>(m);
    m.foo();
    [[maybe_unused]]
    auto n = m;
    [[maybe_unused]]
    auto p = any::__caddressof(m);

    any::__any<any::__iequality_comparable> a = 42;
    if (a != a)
      STDEXEC_THROW("error");
    any::__any<any::__iequality_comparable> b = 42;
    if (a != b || !(*any::__caddressof(a) == b) || !(b == *any::__caddressof(a)))
      STDEXEC_THROW("error");

    any::__any_ptr<ibaz> pifoo = any::__addressof(m);
    [[maybe_unused]]
    auto y = any::__any_cast<foobar<T>>(pifoo);
  }
#endif

  template <class Base>
  struct iempty : any::__interface_base<iempty, Base, any::__extends<>, 0>
  {
    using any::__interface_base<iempty, Base, any::__extends<>, 0>::__interface_base;
  };

  TEST_CASE("size of any::__any", "[detail][any]")
  {
    // apart from the buffer, an empty any should only contain a pointer to the
    // vtable and a room for the _tagged_ptr to the proxy object.
    STATIC_REQUIRE(sizeof(any::__any<iempty>) == 2 * sizeof(void *));
  }

  TEMPLATE_TEST_CASE("basic usage of any::__any", "[detail][any]", foobar<Small>, foobar<Big>)
  {
    static constexpr bool is_small = std::same_as<TestType, foobar<Small>>;

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()                                                                \
  && (STDEXEC_CLANG() || (STDEXEC_GCC() && STDEXEC_GCC_VERSION >= 1403))
    test_consteval<TestType>();  // NOLINT(invalid_consteval_call)
#endif

    any::__any<ibaz> m(foobar<TestType>{});
    REQUIRE(m.__in_situ_() == (sizeof(TestType) <= any::__iabstract<ibaz>::__buffer_size));
    REQUIRE(any::__type(m) == STDEXEC::__mtypeid<foobar<TestType>>);

    m.foo();
    m.bar();
    m.baz();

    any::__any<ibaz> n = std::move(m);
    n.foo();

    m = foobar<TestType>{};

    auto ptr = any::__caddressof(m);
    STDEXEC::__unconst(*ptr).foo();
    // ptr->foo(); // does not compile because it is a const-correctness violation
    ptr->cfoo();
    auto const ptr2 = any::__addressof(m);
    ptr2->foo();

    any::__any<any::__isemiregular> a = 42;
    any::__any<any::__isemiregular> b = 42;
    any::__any<any::__isemiregular> c = 43;
    REQUIRE(a == b);
    REQUIRE(!(a != b));
    REQUIRE(!(a == c));
    REQUIRE(a != c);

    any::__reset(b);
    REQUIRE(!(a == b));
    REQUIRE(a != b);
    REQUIRE(!(b == a));
    REQUIRE(b != a);

    any::__any<any::__isemiregular> x = a;
    REQUIRE(x == x);
    REQUIRE(x == a);
    REQUIRE(a == x);
    REQUIRE(*any::__caddressof(x) == a);
    REQUIRE(a == *any::__caddressof(x));
    a = 43;
    REQUIRE(x != a);
    REQUIRE(a != x);
    REQUIRE(*any::__caddressof(x) != a);

    any::__reset(a);
    REQUIRE(b == a);

    auto z = any::__caddressof(c);
    [[maybe_unused]]
    int const *p = &any::__any_cast<int>(c);
    [[maybe_unused]]
    int const *q = any::__any_cast<int>(z);

    REQUIRE(any::__any_cast<int>(z) == &any::__any_cast<int>(c));

    auto y = any::__addressof(c);
    int *r = any::__any_cast<int>(std::move(y));
    REQUIRE(r == &any::__any_cast<int>(c));

    z = y;  // assign non-const ptr to const ptr
    z = &*y;

    REQUIRE(y == z);

    // test allocator support
    SECTION("allocator support")
    {
      std::size_t bytes = 0;
      {
        [[maybe_unused]]
        any::__any<any::__icopyable> a1(TestType{}, test_allocator<TestType>{bytes});
        if (is_small)
        {
          REQUIRE(bytes == 0);  // small objects should not use the allocator
        }
        else
        {
          REQUIRE(bytes > 0);
        }
      }
      REQUIRE(bytes == 0);  // memory should be deallocated
    }

    test_deadly_diamond_of_death<TestType>();
  }

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
  TEST_CASE("an any is empty after in-situ construction throws", "[detail][any]")
  {
    struct failure
    {};
    auto fail = []() -> int
    {
      throw failure{};
    };

    any::__any<any::__icopyable> a = 1;
    REQUIRE(a.__in_situ_());

    REQUIRE_THROWS_AS(a.emplace<int>(STDEXEC::__in_place_from, fail), failure);
    REQUIRE(any::__empty(a));

    a.emplace<int>(42);
    CHECK(any::__any_cast<int>(a) == 42);
  }
#endif

  TEST_CASE("can swap an in-situ any with an on-heap any", "[detail][any]")
  {
    any::__any<ibaz> a(foobar<Small>{});
    any::__any<ibaz> b(foobar<Big>{});

    REQUIRE(a.__in_situ_());
    REQUIRE_FALSE(b.__in_situ_());

    using std::swap;
    swap(a, b);

    REQUIRE_FALSE(a.__in_situ_());
    REQUIRE(b.__in_situ_());
  }
}  // namespace

STDEXEC_PRAGMA_POP()
// NOLINTEND(modernize-use-override)
