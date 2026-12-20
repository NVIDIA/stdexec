/*
 * Copyright (c) 2026 Ian Petersen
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

#include <exec/function.hpp>

#include <test_common/catch2.hpp>
#include <test_common/receivers.hpp>
#include <test_common/schedulers.hpp>

#include <stdexec/execution.hpp>

#include <array>
#include <cstddef>
#include <exception>
#include <memory>
#include <memory_resource>
#include <stdexcept>
#include <string>
#include <utility>

namespace ex = STDEXEC;

namespace
{
  template <class Channel, class Domain>
  struct domain_sender_t
  {
    template <class... Values>
    class sender
    {
      struct attrs
      {
        template <class... Env>
        [[nodiscard]]
        constexpr Domain query(ex::get_completion_domain_t<Channel>, Env const &...) const noexcept
        {
          return {};
        }
      };

      template <class Receiver>
      struct opstate
      {
        using operation_state_concept = ex::operation_state_tag;

        void start() & noexcept
        {
          ex::__apply(Channel(), std::move(values), std::move(rcvr));
        }

        Receiver               rcvr;
        ex::__tuple<Values...> values;
      };

      ex::__tuple<Values...> values_;

     public:
      using sender_concept = ex::sender_tag;

      template <class S>
      static consteval auto get_completion_signatures() noexcept  //
        -> ex::completion_signatures<Channel(Values...)>
      {
        return {};
      }

      [[nodiscard]]
      constexpr attrs get_env() const noexcept
      {
        return {};
      }

      constexpr explicit sender(Values... values) noexcept
        : values_(values...)
      {}

      template <class Receiver>
      opstate<Receiver> connect(Receiver rcvr) && noexcept
      {
        return opstate<Receiver>(std::move(rcvr), std::move(values_));
      }
    };

    template <class... Values>
    constexpr sender<Values...> operator()(Values... values) const noexcept
    {
      return sender<Values...>(std::move(values)...);
    }
  };

  template <auto Channel, class Domain>
  inline constexpr domain_sender_t<std::remove_cvref_t<decltype(Channel)>, Domain> domain_sender{};

  TEST_CASE("exec::function is constructible", "[types][function]")
  {
    SECTION("void()")
    {
      exec::function<void()> sndr([]() noexcept { return ex::just(); });
      STATIC_REQUIRE(STDEXEC::sender<decltype(sndr)>);
    }

    SECTION("int()")
    {
      exec::function<int()> sndr([]() noexcept { return ex::just(42); });
      STATIC_REQUIRE(STDEXEC::sender<decltype(sndr)>);
    }

    SECTION("void(int, double&)")
    {
      double                              d = 4.;
      exec::function<void(int, double &)> sndr(5,
                                               d,
                                               [](int, double &) noexcept { return ex::just(); });
      STATIC_REQUIRE(STDEXEC::sender<decltype(sndr)>);
    }

    SECTION("void() noexcept")
    {
      exec::function<void() noexcept> sndr([]() noexcept { return ex::just(); });
      STATIC_REQUIRE(STDEXEC::sender<decltype(sndr)>);
    }

    SECTION("int() noexcept")
    {
      exec::function<int() noexcept> sndr([]() noexcept { return ex::just(42); });
      STATIC_REQUIRE(STDEXEC::sender<decltype(sndr)>);
    }

    SECTION("sender_tag() with only set_value_t(int)")
    {
      exec::function<ex::sender_tag(), ex::completion_signatures<ex::set_value_t(int)>> sndr(
        []() noexcept { return ex::just(42); });
      STATIC_REQUIRE(STDEXEC::sender<decltype(sndr)>);
    }

    SECTION("sender_tag() with only set_stopped_t()")
    {
      exec::function<ex::sender_tag(), ex::completion_signatures<ex::set_stopped_t()>> sndr(
        []() noexcept { return ex::just_stopped(); });
      STATIC_REQUIRE(STDEXEC::sender<decltype(sndr)>);
    }

    SECTION("void() with trivial custom environment")
    {
      exec::function<void(), exec::queries<>> sndr([]() noexcept { return ex::just(); });
      STATIC_REQUIRE(STDEXEC::sender<decltype(sndr)>);
    }

    SECTION("sender_tag(int) with only set_value_t() and trivial environment")
    {
      exec::function<ex::sender_tag(int),
                     ex::completion_signatures<ex::set_value_t()>,
                     exec::queries<>>
        sndr(5, [](int) noexcept { return ex::just(); });
      STATIC_REQUIRE(STDEXEC::sender<decltype(sndr)>);
    }

    struct domain
    {};

    SECTION("void() with attrs but no queries")
    {
      exec::function<void(), exec::attrs<domain(ex::get_completion_domain_t<ex::set_value_t>)>>
        sndr(domain_sender<ex::set_value, domain>);

      STATIC_REQUIRE(ex::sender<decltype(sndr)>);
    }

    SECTION("void() noexcept with attrs but no queries")
    {
      exec::function<void() noexcept,
                     exec::attrs<domain(ex::get_completion_domain_t<ex::set_value_t>)>>
        sndr(domain_sender<ex::set_value, domain>);

      STATIC_REQUIRE(ex::sender<decltype(sndr)>);
    }

    SECTION("sender_tag(int) with set_value_t(int) and attrs but no queries")
    {
      exec::function<ex::sender_tag(int),
                     ex::completion_signatures<ex::set_value_t(int)>,
                     exec::attrs<domain(ex::get_completion_domain_t<ex::set_value_t>)>>
        sndr(42, domain_sender<ex::set_value, domain>);

      STATIC_REQUIRE(ex::sender<decltype(sndr)>);
    }

    SECTION("sender_tag(int) with set_error_t(int), attrs, and trivial queries")
    {
      exec::function<ex::sender_tag(int),
                     ex::completion_signatures<ex::set_error_t(int)>,
                     exec::queries<>,
                     exec::attrs<domain(ex::get_completion_domain_t<ex::set_error_t>)>>
        sndr(42, domain_sender<ex::set_error, domain>);

      STATIC_REQUIRE(ex::sender<decltype(sndr)>);
    }
  }

  struct constant_object
  {
    int i;
  };

  inline constexpr constant_object the_constant_object{42};

  inline constexpr exec::function<int(int) noexcept>
    constant_function(41, [](int i) noexcept { return ex::just(i + 1); });

  inline constexpr exec::function<int() const &>
    constant_member_function(the_constant_object,
                             [](constant_object const &self) noexcept { return ex::just(self.i); });

  inline constexpr exec::function<int(void const *) noexcept>
    constant_void_pointer_function(&the_constant_object,
                                   [](void const *p) noexcept
                                   {
                                     return ex::just(static_cast<constant_object const *>(p)->i);
                                   });

  TEST_CASE("exec::function can be constructed in constant evaluation from an empty callable",
            "[types][function]")
  {
    SECTION("a function constructed at compile time runs at run time")
    {
      auto [ret] = ex::sync_wait(constant_function).value();
      REQUIRE(ret == 42);
    }

    SECTION("so does a member function")
    {
      auto [ret] = ex::sync_wait(constant_member_function).value();
      REQUIRE(ret == 42);
    }

    SECTION("so does a function with a curried void pointer")
    {
      auto [ret] = ex::sync_wait(constant_void_pointer_function).value();
      REQUIRE(ret == 42);
    }

    SECTION("construction, copy and move can all be constant-evaluated")
    {
      constexpr bool ok = []
      {
        exec::function<void(int)> fn(5, [](int) noexcept { return ex::just(); });
        auto                      copy  = fn;
        auto                      moved = std::move(copy);
        fn                              = moved;
        return true;
      }();
      STATIC_REQUIRE(ok);
    }
  }

  TEST_CASE("exec::function is connectable", "[types][function]")
  {
    SECTION("int() noexcept from just(42)")
    {
      exec::function<int() noexcept> sndr([]() noexcept { return ex::just(42); });

      auto [fortytwo] = ex::sync_wait(std::move(sndr)).value();

      REQUIRE(fortytwo == 42);
    }

    SECTION("void() from just_stopped()")
    {
      exec::function<void()> sndr([]() noexcept { return ex::just_stopped(); });

      auto ret = ex::sync_wait(std::move(sndr));

      REQUIRE_FALSE(ret.has_value());
    }

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
    SECTION("void() from throwing factory")
    {
      exec::function<void()> sndr([]() -> decltype(ex::just()) { throw "oops"; });

      REQUIRE_THROWS(ex::sync_wait(std::move(sndr)));
    }

    SECTION("void() from throwing then")
    {
      exec::function<void()> sndr([]() noexcept
                                  { return ex::just() | ex::then([] { throw "oops"; }); });

      REQUIRE_THROWS(ex::sync_wait(std::move(sndr)));
    }

    SECTION("custom completions from just_error(42)")
    {
      exec::function<ex::sender_tag(),
                     ex::completion_signatures<ex::set_value_t(), ex::set_error_t(int)>>
        sndr([]() noexcept { return ex::just_error(42); });

      REQUIRE_THROWS_AS(ex::sync_wait(std::move(sndr)), int);
    }
#endif  // !STDEXEC_NO_STDCPP_EXCEPTIONS()
  }

  struct counting_resource : std::pmr::memory_resource
  {
    std::size_t count = 0;

    void *do_allocate(std::size_t bytes, std::size_t alignment) override
    {
      ++count;
      return std::pmr::get_default_resource()->allocate(bytes, alignment);
    }

    void do_deallocate(void *p, std::size_t bytes, std::size_t alignment) override
    {
      std::pmr::get_default_resource()->deallocate(p, bytes, alignment);
    }

    [[nodiscard]]
    bool do_is_equal(std::pmr::memory_resource const &other) const noexcept override
    {
      return &other == this;
    }
  };

  TEST_CASE("exec::function forwards get_frame_allocator", "[types][function]")
  {
    counting_resource                                      res;
    exec::function<bool(counting_resource & res) noexcept> sndr(
      res,
      [](auto &res) noexcept
      {
        return ex::read_env(exec::get_frame_allocator)
             | ex::then(
                 [&res](auto alloc) noexcept
                 {
                   auto count = res.count;
                   alloc.deallocate(alloc.allocate(16), 16);
                   return res.count > count;
                 });
      });

    std::pmr::polymorphic_allocator<std::byte> alloc{&res};

    auto [ret] = ex::sync_wait(std::move(sndr)
                               | ex::write_env(ex::prop(exec::get_frame_allocator, alloc)))
                   .value();

    REQUIRE(ret);
  }

  TEST_CASE("exec::function accepts a pointer to a derived memory_resource as frame allocator",
            "[types][function]")
  {
    counting_resource res;
    exec::function<int() noexcept,
                   exec::queries<counting_resource *(exec::get_frame_allocator_t) noexcept>>
      sndr([]() noexcept { return ex::just(42); });

    auto [ret] = ex::sync_wait(std::move(sndr)
                               | ex::write_env(ex::prop(exec::get_frame_allocator, &res)))
                   .value();

    REQUIRE(ret == 42);
  }

  TEST_CASE("exec::function allocates a large operation state with the frame allocator",
            "[types][function]")
  {
    // big enough that the erased operation state can't be stored inline
    using big = std::array<char, 256>;

    counting_resource                          res;
    std::pmr::polymorphic_allocator<std::byte> alloc{&res};

    exec::function<big() noexcept> sndr([]() noexcept { return ex::just(big{}); });

    auto [ret] = ex::sync_wait(std::move(sndr)
                               | ex::write_env(ex::prop(exec::get_frame_allocator, alloc)))
                   .value();

    REQUIRE(ret == big{});
    REQUIRE(res.count == 1);
  }

  //! Counts calls to its own construct and destroy, which a frame allocator
  //! may declare but which function must not call
  struct allocator_counts
  {
    int allocate  = 0;
    int construct = 0;
    int destroy   = 0;
  };

  template <class T>
  struct constructing_allocator
  {
    using value_type = T;

    allocator_counts *counts_;

    explicit constructing_allocator(allocator_counts *c) noexcept
      : counts_(c)
    {}

    template <class U>
    constructing_allocator(constructing_allocator<U> const &other) noexcept
      : counts_(other.counts_)
    {}

    T *allocate(std::size_t n)
    {
      ++counts_->allocate;
      return std::allocator<T>().allocate(n);
    }

    void deallocate(T *p, std::size_t n) noexcept
    {
      std::allocator<T>().deallocate(p, n);
    }

    template <class U, class... Args>
    void construct(U *p, Args &&...args)
    {
      ++counts_->construct;
      std::construct_at(p, static_cast<Args &&>(args)...);
    }

    template <class U>
    void destroy(U *p) noexcept
    {
      ++counts_->destroy;
      std::destroy_at(p);
    }

    template <class U>
    bool operator==(constructing_allocator<U> const &other) const noexcept
    {
      return counts_ == other.counts_;
    }
  };

  TEST_CASE("function allocates from a declared frame allocator but constructs the operation "
            "state itself",
            "[types][function]")
  {
    // big enough that the erased operation state can't be stored inline
    using big   = std::array<char, 256>;
    using alloc = constructing_allocator<std::byte>;

    allocator_counts                                                                  counts;
    exec::function<big(), exec::queries<alloc(exec::get_frame_allocator_t) noexcept>> sndr(
      [] { return ex::just(big{}); });

    auto [ret] = ex::sync_wait(std::move(sndr)
                               | ex::write_env(ex::prop(exec::get_frame_allocator, alloc(&counts))))
                   .value();

    REQUIRE(ret == big{});
    REQUIRE(counts.allocate == 1);
    REQUIRE(counts.construct == 0);
    REQUIRE(counts.destroy == 0);
  }

  //! An allocator whose allocate is declared noexcept, counting allocations
  template <class T>
  struct nothrow_allocator
  {
    using value_type = T;

    int *count_ = nullptr;

    nothrow_allocator() = default;

    explicit nothrow_allocator(int *count) noexcept
      : count_(count)
    {}

    template <class U>
    nothrow_allocator(nothrow_allocator<U> const &other) noexcept
      : count_(other.count_)
    {}

    T *allocate(std::size_t n) noexcept
    {
      if (count_)
        ++*count_;
      // a real nothrow frame allocator would draw on a pre-sized arena and
      // terminate on exhaustion; std::allocator terminates here instead
      return std::allocator<T>().allocate(n);
    }

    void deallocate(T *p, std::size_t n) noexcept
    {
      std::allocator<T>().deallocate(p, n);
    }

    template <class U>
    bool operator==(nothrow_allocator<U> const &other) const noexcept
    {
      return count_ == other.count_;
    }
  };

  //! A frame allocator whose allocate isn't declared noexcept
  template <class T>
  struct throwing_allocator : std::allocator<T>
  {
    template <class U>
    struct rebind
    {
      using other = throwing_allocator<U>;
    };

    throwing_allocator() = default;

    template <class U>
    throwing_allocator(throwing_allocator<U> const &) noexcept
    {}
  };

  template <class Env>
  struct env_receiver
  {
    using receiver_concept = ex::receiver_tag;

    Env env_{};

    [[nodiscard]]
    auto get_env() const noexcept -> Env
    {
      return env_;
    }

    void set_value(auto &&...) noexcept {}

    void set_error(auto &&) noexcept {}

    void set_stopped() noexcept {}
  };

  template <class Sndr, class Rcvr>
  inline constexpr bool nothrow_rvalue_connect = noexcept(
    std::declval<Sndr>().connect(std::declval<Rcvr>()));

  template <class Sndr, class Rcvr>
  inline constexpr bool nothrow_lvalue_connect = noexcept(
    std::declval<Sndr const &>().connect(std::declval<Rcvr>()));

  template <class Sndr, class Rcvr>
  concept rvalue_connectable = requires { std::declval<Sndr>().connect(std::declval<Rcvr>()); };

  template <class Sndr, class Rcvr>
  concept lvalue_connectable = requires {
    std::declval<Sndr const &>().connect(std::declval<Rcvr>());
  };

  TEST_CASE("function's connect accepts only receivers", "[types][function]")
  {
    using fn = exec::function<int() noexcept>;

    STATIC_REQUIRE(ex::receiver<env_receiver<ex::env<>>>);
    STATIC_REQUIRE(rvalue_connectable<fn, env_receiver<ex::env<>>>);
    STATIC_REQUIRE(lvalue_connectable<fn, env_receiver<ex::env<>>>);

    STATIC_REQUIRE(!rvalue_connectable<fn, int>);
    STATIC_REQUIRE(!lvalue_connectable<fn, int>);
  }

  TEST_CASE("function's connect is noexcept exactly when nothing on the path can throw",
            "[types][function]")
  {
    using nothrow_fn  = exec::function<int() noexcept>;
    using throwing_fn = exec::function<int()>;

    using nothrow_env  = ex::prop<exec::get_frame_allocator_t, nothrow_allocator<std::byte>>;
    using nothrow_rcvr = env_receiver<nothrow_env>;

    SECTION("noexcept function type and nothrow frame allocator")
    {
      STATIC_REQUIRE(nothrow_rvalue_connect<nothrow_fn, nothrow_rcvr>);
      STATIC_REQUIRE(nothrow_lvalue_connect<nothrow_fn, nothrow_rcvr>);
      STATIC_REQUIRE(
        noexcept(ex::connect(std::declval<nothrow_fn>(), std::declval<nothrow_rcvr>())));
    }

    SECTION("a function type without noexcept")
    {
      STATIC_REQUIRE(!nothrow_rvalue_connect<throwing_fn, nothrow_rcvr>);
      STATIC_REQUIRE(!nothrow_lvalue_connect<throwing_fn, nothrow_rcvr>);
    }

    SECTION("a frame allocator whose allocate can throw")
    {
      // no frame allocator in the environment: the default, std::allocator
      STATIC_REQUIRE(!nothrow_rvalue_connect<nothrow_fn, env_receiver<ex::env<>>>);

      using std_env = ex::prop<exec::get_frame_allocator_t, std::allocator<std::byte>>;
      STATIC_REQUIRE(!nothrow_rvalue_connect<nothrow_fn, env_receiver<std_env>>);

      using pmr_env = ex::prop<exec::get_frame_allocator_t, std::pmr::polymorphic_allocator<>>;
      STATIC_REQUIRE(!nothrow_rvalue_connect<nothrow_fn, env_receiver<pmr_env>>);
    }

    SECTION("a declared frame allocator query is checked as declared")
    {
      using nothrow_decl_fn = exec::function<
        int() noexcept,
        exec::queries<nothrow_allocator<std::byte>(exec::get_frame_allocator_t) noexcept>>;
      STATIC_REQUIRE(nothrow_rvalue_connect<nothrow_decl_fn, nothrow_rcvr>);

      using pmr_decl_fn = exec::function<
        int() noexcept,
        exec::queries<std::pmr::polymorphic_allocator<>(exec::get_frame_allocator_t) noexcept>>;
      using pmr_env = ex::prop<exec::get_frame_allocator_t, std::pmr::polymorphic_allocator<>>;
      STATIC_REQUIRE(!nothrow_rvalue_connect<pmr_decl_fn, env_receiver<pmr_env>>);
    }

    SECTION("connect() const & also copies the curried arguments")
    {
      using fn = exec::function<int(std::string) noexcept>;
      STATIC_REQUIRE(nothrow_rvalue_connect<fn, nothrow_rcvr>);
      STATIC_REQUIRE(!nothrow_lvalue_connect<fn, nothrow_rcvr>);
    }
  }

  TEST_CASE("a noexcept function allocates its frame with a nothrow frame allocator",
            "[types][function]")
  {
    // big enough that the erased operation state can't be stored inline
    using big = std::array<char, 256>;

    int                          count = 0;
    nothrow_allocator<std::byte> alloc{&count};

    exec::function<big() noexcept> sndr([]() noexcept { return ex::just(big{}); });

    auto [ret] = ex::sync_wait(std::move(sndr)
                               | ex::write_env(ex::prop(exec::get_frame_allocator, alloc)))
                   .value();

    REQUIRE(ret == big{});
    REQUIRE(count == 1);
  }

  //! A sender completing with set_value(Value) whose connect is
  //! noexcept(NothrowConnect)
  template <bool NothrowConnect, int Value>
  struct connect_sender
  {
    using sender_concept = ex::sender_tag;

    template <class Receiver>
    struct opstate
    {
      using operation_state_concept = ex::operation_state_tag;

      Receiver rcvr;

      void start() & noexcept
      {
        ex::set_value(std::move(rcvr), Value);
      }
    };

    template <class Self, class... Env>
    static consteval auto get_completion_signatures() noexcept  //
      -> ex::completion_signatures<ex::set_value_t(int)>
    {
      return {};
    }

    template <class Receiver>
    auto connect(Receiver rcvr) && noexcept(NothrowConnect) -> opstate<Receiver>
    {
      return {std::move(rcvr)};
    }
  };

  using nothrow_connect_sender       = connect_sender<true, 1>;
  using throwing_connect_sender      = connect_sender<false, 2>;
  using other_nothrow_connect_sender = connect_sender<true, 3>;

  //! A domain that rewrites a nothrow_connect_sender into a Result, with a
  //! transformation that is noexcept(NothrowTransform)
  template <bool NothrowTransform, class Result>
  struct rewriting_domain
  {
    template <class OpTag, class Env>
    auto transform_sender(OpTag, nothrow_connect_sender &&, Env const &) const
      noexcept(NothrowTransform) -> Result
    {
      return {};
    }
  };

  //! A scheduler in Domain that completes where it is started. An environment
  //! that names a domain and a start scheduler has to name the scheduler's
  //! domain, so the test below writes one of these next to the domain.
  template <class Domain>
  struct inline_scheduler_in
  {
    using scheduler_concept = ex::scheduler_tag;

    struct attrs
    {
      [[nodiscard]]
      constexpr auto
      query(ex::get_completion_scheduler_t<ex::set_value_t>) const noexcept -> inline_scheduler_in
      {
        return {};
      }
    };

    template <class Receiver>
    struct opstate
    {
      using operation_state_concept = ex::operation_state_tag;

      void start() & noexcept
      {
        ex::set_value(std::move(rcvr_));
      }

      Receiver rcvr_;
    };

    struct sender
    {
      using sender_concept        = ex::sender_tag;
      using completion_signatures = ex::completion_signatures<ex::set_value_t()>;

      template <class Receiver>
      [[nodiscard]]
      constexpr auto connect(Receiver rcvr) const -> opstate<Receiver>
      {
        return {std::move(rcvr)};
      }

      [[nodiscard]]
      constexpr auto get_env() const noexcept -> attrs
      {
        return {};
      }
    };

    [[nodiscard]]
    constexpr auto schedule() const noexcept -> sender
    {
      return {};
    }

    [[nodiscard]]
    constexpr auto query(ex::get_completion_domain_t<ex::set_value_t>) const noexcept -> Domain
    {
      return {};
    }

    auto operator==(inline_scheduler_in const &) const noexcept -> bool = default;
  };

  //! A noexcept function type whose implementation's environment answers
  //! get_domain with a Domain
  template <class Domain>
  using nothrow_function_in =
    exec::function<int() noexcept, exec::queries<Domain(ex::get_domain_t) noexcept>>;

  TEST_CASE("a noexcept function type constrains its sender factory", "[types][function]")
  {
    auto returns_throwing_connect_sender = []() noexcept
    {
      return throwing_connect_sender();
    };
    auto throwing_factory = []()
    {
      return ex::just(42);
    };

    SECTION("the factory must be nothrow-invocable")
    {
      STATIC_REQUIRE(
        !std::constructible_from<exec::function<int() noexcept>, decltype(throwing_factory)>);
      STATIC_REQUIRE(std::constructible_from<exec::function<int()>, decltype(throwing_factory)>);
    }

    SECTION("the factory must be nothrow-invocable as a const lvalue")
    {
      // only the overload that function actually calls can throw
      struct throws_as_const_lvalue
      {
        auto operator()() const &
        {
          return ex::just(42);
        }

        auto operator()() && noexcept
        {
          return ex::just(42);
        }
      };

      STATIC_REQUIRE(
        !std::constructible_from<exec::function<int() noexcept>, throws_as_const_lvalue>);
      STATIC_REQUIRE(std::constructible_from<exec::function<int()>, throws_as_const_lvalue>);
    }

    SECTION("the factory must be nothrow-invocable with the curried arguments")
    {
      using fn = exec::function<int(std::string const &) noexcept>;

      // copying the referenced std::string into the by-value parameter may
      // allocate
      auto takes_by_value = [](std::string) noexcept
      {
        return ex::just(42);
      };
      auto takes_by_ref = [](std::string const &) noexcept
      {
        return ex::just(42);
      };

      STATIC_REQUIRE(!std::constructible_from<fn, std::string &, decltype(takes_by_value)>);
      STATIC_REQUIRE(std::constructible_from<fn, std::string &, decltype(takes_by_ref)>);
    }

    SECTION("the factory's sender must connect without throwing")
    {
      STATIC_REQUIRE(!std::constructible_from<exec::function<int() noexcept>,
                                              decltype(returns_throwing_connect_sender)>);
      STATIC_REQUIRE(
        std::constructible_from<exec::function<int()>, decltype(returns_throwing_connect_sender)>);
    }

    SECTION("the member-function form is checked too")
    {
      struct example
      {
        [[nodiscard]]
        auto nothrow_get() const noexcept
        {
          return ex::just(42);
        }

        [[nodiscard]]
        auto throwing_get() const
        {
          return ex::just(42);
        }
      };

      using nothrow_fn  = exec::function<int() const & noexcept>;
      using throwing_fn = exec::function<int() const &>;

      STATIC_REQUIRE(
        std::constructible_from<nothrow_fn, example const &, decltype(&example::nothrow_get)>);
      STATIC_REQUIRE(
        !std::constructible_from<nothrow_fn, example const &, decltype(&example::throwing_get)>);
      STATIC_REQUIRE(
        std::constructible_from<throwing_fn, example const &, decltype(&example::throwing_get)>);
    }

    SECTION("a noexcept function may return another noexcept function")
    {
      // the inner function's connect allocates its frame through the outer
      // function's type-erased frame allocator, which can throw; that is the
      // caller's concern, not a breach of the outer function's noexcept
      using fn = exec::function<int() noexcept>;

      fn sndr([]() noexcept { return fn([]() noexcept { return ex::just(42); }); });

      auto [ret] = ex::sync_wait(std::move(sndr)).value();

      REQUIRE(ret == 42);
    }

    SECTION("a noexcept function declaring a nothrow frame allocator may return another of its "
            "type")
    {
      using fn = exec::function<
        int() noexcept,
        exec::queries<nothrow_allocator<std::byte>(exec::get_frame_allocator_t) noexcept>>;

      fn sndr([]() noexcept { return fn([]() noexcept { return ex::just(42); }); });

      auto [ret] = ex::sync_wait(std::move(sndr)
                                 | ex::write_env(ex::prop(exec::get_frame_allocator,
                                                          nothrow_allocator<std::byte>())))
                     .value();

      REQUIRE(ret == 42);
    }

    SECTION("a noexcept function with curried arguments may return another of its type")
    {
      using fn = exec::function<int(int) noexcept>;

      auto returns_fn = [](int i) noexcept
      {
        return fn(i, [](int j) noexcept { return ex::just(j); });
      };

      fn sndr(42, returns_fn);

      auto [ret] = ex::sync_wait(std::move(sndr)).value();

      REQUIRE(ret == 42);
    }

    SECTION("a declared frame allocator is checked as declared with curried arguments")
    {
      using fn = exec::function<
        int(int) noexcept,
        exec::queries<throwing_allocator<std::byte>(exec::get_frame_allocator_t) noexcept>>;

      auto returns_fn = [](int i) noexcept
      {
        return fn(i, [](int j) noexcept { return ex::just(j); });
      };

      STATIC_REQUIRE(!std::constructible_from<fn, int, decltype(returns_fn)>);
    }

    SECTION("a declared frame allocator is checked as declared")
    {
      // the inner function's connect allocates its frame with the declared
      // allocator, which can throw
      using fn = exec::function<
        int() noexcept,
        exec::queries<throwing_allocator<std::byte>(exec::get_frame_allocator_t) noexcept>>;
      using throwing_fn = exec::function<
        int(),
        exec::queries<throwing_allocator<std::byte>(exec::get_frame_allocator_t) noexcept>>;

      auto returns_fn = []() noexcept
      {
        return fn([]() noexcept { return ex::just(42); });
      };

      STATIC_REQUIRE(!std::constructible_from<fn, decltype(returns_fn)>);
      STATIC_REQUIRE(std::constructible_from<throwing_fn, decltype(returns_fn)>);
    }

    SECTION("a domain's transformation and the transformed sender's connect are checked")
    {
      using nothrow_transform  = rewriting_domain<true, other_nothrow_connect_sender>;
      using throwing_transform = rewriting_domain<false, other_nothrow_connect_sender>;
      using to_throwing_sender = rewriting_domain<true, throwing_connect_sender>;

      auto returns_nothrow_connect_sender = []() noexcept
      {
        return nothrow_connect_sender();
      };

      using factory_t = decltype(returns_nothrow_connect_sender);

      STATIC_REQUIRE(std::constructible_from<nothrow_function_in<nothrow_transform>, factory_t>);

      // the transformation may throw, even though the sender it returns
      // connects without throwing
      STATIC_REQUIRE(!std::constructible_from<nothrow_function_in<throwing_transform>, factory_t>);

      // the transformation doesn't throw, but the sender it returns may throw
      // when connected
      STATIC_REQUIRE(!std::constructible_from<nothrow_function_in<to_throwing_sender>, factory_t>);

      nothrow_function_in<nothrow_transform> sndr(returns_nothrow_connect_sender);

      // the environment's start scheduler has to be in the domain it names
      auto in_domain = ex::env{ex::prop(ex::get_start_scheduler,
                                        inline_scheduler_in<nothrow_transform>()),
                               ex::prop(ex::get_domain, nothrow_transform())};

      auto [ret] = ex::sync_wait(std::move(sndr) | ex::write_env(in_domain)).value();

      // the other_nothrow_connect_sender ran, so the domain did rewrite the
      // sender
      REQUIRE(ret == 3);
    }
  }

  TEST_CASE("function's constructor rejects a sender that is broken only in the receiver's "
            "environment",
            "[types][function]")
  {
    // read_env(get_stop_token) | then(f) is a sender whatever f is; whether f
    // can take the stop token is only discovered when the completions are
    // computed against the receiver's environment
    using fn =
      exec::function<int(), exec::queries<ex::inplace_stop_token(ex::get_stop_token_t) noexcept>>;

    auto takes_token = []() noexcept
    {
      return ex::read_env(ex::get_stop_token)
           | ex::then([](ex::inplace_stop_token) noexcept { return 42; });
    };
    auto takes_string = []() noexcept
    {
      return ex::read_env(ex::get_stop_token)
           | ex::then([](std::string const &) noexcept { return 42; });
    };

    STATIC_REQUIRE(std::constructible_from<fn, decltype(takes_token)>);
    STATIC_REQUIRE(!std::constructible_from<fn, decltype(takes_string)>);
  }

  TEST_CASE("function's declared query accepts an environment for which the query has a default "
            "answer",
            "[types][function]")
  {
    // ex::env<> has no get_domain member, but ex::get_domain answers
    // ex::default_domain for it
    using fn = exec::function<int(), exec::queries<ex::default_domain(ex::get_domain_t) noexcept>>;
    STATIC_REQUIRE(ex::sender_in<fn, ex::env<>>);
  }

  TEST_CASE("function forwards the receiver's stop token through a declared stop-token query",
            "[types][function]")
  {
    using fn = exec::function<ex::sender_tag(impulse_scheduler),
                              ex::completion_signatures<ex::set_value_t(), ex::set_stopped_t()>,
                              exec::queries<ex::inplace_stop_token(ex::get_stop_token_t) noexcept>>;

    auto factory = [](impulse_scheduler sched) noexcept
    {
      return ex::schedule(sched);
    };

    impulse_scheduler       sched;
    ex::inplace_stop_source source;
    auto                    env = ex::prop{ex::get_stop_token, source.get_token()};

    SECTION("a stop request made after start reaches the implementation")
    {
      auto op = ex::connect(fn(impulse_scheduler(sched), factory), expect_stopped_receiver{env});
      ex::start(op);
      source.request_stop();
      sched.start_next();
    }

    SECTION("without a stop request, the implementation completes normally")
    {
      auto op = ex::connect(fn(impulse_scheduler(sched), factory), expect_void_receiver{env});
      ex::start(op);
      sched.start_next();
    }
  }

  TEST_CASE("function rejects a receiver whose stop token doesn't convert to the declared one",
            "[types][function]")
  {
    using inplace_env = ex::prop<ex::get_stop_token_t, ex::inplace_stop_token>;
    using never_env   = ex::prop<ex::get_stop_token_t, ex::never_stop_token>;

    SECTION("a declared inplace_stop_token requires one from the receiver")
    {
      using fn =
        exec::function<int(), exec::queries<ex::inplace_stop_token(ex::get_stop_token_t) noexcept>>;
      STATIC_REQUIRE(ex::sender_in<fn, inplace_env>);
      STATIC_REQUIRE(!ex::sender_in<fn, never_env>);
      // ex::get_stop_token answers ex::never_stop_token for ex::env<>
      STATIC_REQUIRE(!ex::sender_in<fn, ex::env<>>);
    }

    SECTION("a declared never_stop_token accepts an environment without a stop token")
    {
      using fn =
        exec::function<int(), exec::queries<ex::never_stop_token(ex::get_stop_token_t) noexcept>>;
      STATIC_REQUIRE(ex::sender_in<fn, never_env>);
      STATIC_REQUIRE(ex::sender_in<fn, ex::env<>>);
      STATIC_REQUIRE(!ex::sender_in<fn, inplace_env>);
    }
  }

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
  TEST_CASE("an exception thrown by the sender factory propagates out of connect",
            "[types][function]")
  {
    exec::function<int()> sndr([]() -> decltype(ex::just(0))
                               { throw std::runtime_error("factory failed"); });

    REQUIRE_THROWS_AS(ex::sync_wait(std::move(sndr)), std::runtime_error);
  }
#endif

  TEST_CASE("exec::function is conditionally lvalue connectable", "[types][function]")
  {
    exec::function<int()> sndr([]() noexcept { return ex::just(42); });

    auto [ret] = ex::sync_wait(sndr).value();

    REQUIRE(ret == 42);
  }

  TEST_CASE("exec::function accepts lvalue callables", "[types][function]")
  {
    exec::function<int(int) noexcept> sndr(42, ex::just);

    auto [ret] = ex::sync_wait(sndr).value();

    REQUIRE(ret == 42);
  }

  struct iface
  {
    [[nodiscard]]
    virtual exec::function<int() const & noexcept> get_i_virtually() const noexcept = 0;
  };

  struct iface2
  {
    [[nodiscard]]
    exec::function<int() const & noexcept> get_i_from_base() const noexcept
    {
      return exec::function<int() const & noexcept>(*this, &iface2::get_i_virtually);
    }

    [[nodiscard]]
    virtual exec::function<int() const & noexcept> get_i_virtually() const noexcept = 0;
  };

  struct impl
    : iface
    , iface2
  {
    explicit impl(int i) noexcept
      : i_(i)
    {}

    [[nodiscard]]
    auto just_i() const noexcept
    {
      return ex::just(i_);
    }

    static auto static_just_i(impl const *self) noexcept
    {
      return self->just_i();
    }

    [[nodiscard]]
    exec::function<int(impl const *) noexcept> get_i_with_pmfn() const noexcept
    {
      return exec::function<int(impl const *) noexcept>(this, &impl::just_i);
    }

    [[nodiscard]]
    exec::function<int() const & noexcept> get_i_virtually() const noexcept override
    {
      return exec::function<int() const & noexcept>(*this, &impl::just_i);
    }

   private:
    int i_;
  };

  struct sender_holder
  {
    decltype(ex::just(42)) sndr = ex::just(42);
  };

  struct move_only_sender_holder
  {
    decltype(ex::just(std::unique_ptr<int>{})) sndr = ex::just(std::unique_ptr<int>{});
  };

  TEST_CASE("exec::function accepts only stateless sender factories", "[types][function]")
  {
    SECTION("function<int(sender_holder const *) noexcept> accepts a pointer to member data")
    {
      sender_holder h;
      auto [ret] = ex::sync_wait(
                     exec::function<int(sender_holder const *) noexcept>(&h, &sender_holder::sndr))
                     .value();

      REQUIRE(ret == 42);
    }

    SECTION("a pointer to member data yields an lvalue, so the sender must be copyable")
    {
      using function =
        exec::function<std::unique_ptr<int>(move_only_sender_holder const *) noexcept>;
      using factory = decltype(&move_only_sender_holder::sndr);

      STATIC_REQUIRE(!std::constructible_from<function, move_only_sender_holder const *, factory>);
    }

    SECTION("a callable with state is rejected, however small")
    {
      using function = exec::function<int() noexcept>;

      int  i        = 42;
      auto stateful = [i]() noexcept
      {
        return ex::just(i);
      };
      auto stateless = []() noexcept
      {
        return ex::just(42);
      };

      STATIC_REQUIRE(!std::constructible_from<function, decltype(stateful)>);
      STATIC_REQUIRE(std::constructible_from<function, decltype(stateless)>);
    }

    SECTION("the factory must be invocable as a const lvalue")
    {
      using function = exec::function<int()>;

      struct non_const_call
      {
        auto operator()() noexcept
        {
          return ex::just(42);
        }
      };

      struct rvalue_call
      {
        auto operator()() && noexcept
        {
          return ex::just(42);
        }
      };

      STATIC_REQUIRE(!std::constructible_from<function, non_const_call>);
      STATIC_REQUIRE(!std::constructible_from<function, rvalue_call>);
    }
  }

  TEST_CASE("exec::function accepts small trivially-copyable callables", "[types][function]")
  {
    SECTION("function<int(impl const *) noexcept> accepts a pointer-to-member function")
    {
      auto [ret] = ex::sync_wait(impl{42}.get_i_with_pmfn()).value();

      REQUIRE(ret == 42);
    }

    SECTION("function<int(impl const *) noexcept> accepts a pointer-to-function")
    {
      impl imp{42};
      auto [ret] = ex::sync_wait(
                     exec::function<int(impl const *) noexcept>(&imp, &impl::static_just_i))
                     .value();

      REQUIRE(ret == 42);
    }

    SECTION("function<int() const & noexcept> can be the return type of a virtual member function")
    {
      auto [ret] = ex::sync_wait(impl{42}.get_i_virtually()).value();

      REQUIRE(ret == 42);
    }

    SECTION("function<int(iface const *)> accepts a pointer-to-member function")
    {
      impl imp{42};
      auto [ret] =
        ex::sync_wait(exec::function<int(iface const *)>(&imp, &iface::get_i_virtually)).value();

      REQUIRE(ret == 42);
    }

    SECTION("function<int() const & noexcept> works on the base class")
    {
      auto [ret] = ex::sync_wait(impl{42}.get_i_from_base()).value();

      REQUIRE(ret == 42);
    }
  }

  TEST_CASE("noexcept is part of a function's type, separately from its completions",
            "[types][function]")
  {
    using sigs =
      ex::completion_signatures<ex::set_value_t(int), ex::set_error_t(std::exception_ptr)>;

    using throwing_t = exec::function<ex::sender_tag(), sigs>;
    using nothrow_t  = exec::function<ex::sender_tag() noexcept, sigs>;

    STATIC_REQUIRE(!std::same_as<throwing_t, nothrow_t>);
    // the sender_tag form's completions are exactly as declared, noexcept or not
    STATIC_REQUIRE(std::same_as<ex::completion_signatures_of_t<throwing_t>,
                                ex::completion_signatures_of_t<nothrow_t>>);

    // the noexcept convenience form drops set_error(exception_ptr) but is
    // still a distinct type from the equivalent sender_tag form without noexcept
    STATIC_REQUIRE(
      !std::same_as<
        exec::function<int() noexcept>,
        exec::function<ex::sender_tag(),
                       ex::completion_signatures<ex::set_value_t(int), ex::set_stopped_t()>>>);
    STATIC_REQUIRE(
      std::same_as<
        exec::function<int() noexcept>,
        exec::function<ex::sender_tag() noexcept,
                       ex::completion_signatures<ex::set_value_t(int), ex::set_stopped_t()>>>);
  }

  TEST_CASE("completion_signature specification is order-independent", "[types][function]")
  {
    // by specifying the completions with a function signature, it's up to the
    // library what order the completion signatures are specified in
    using func1_t = exec::function<int(int) noexcept>;
    // this declaration chooses value before stopped
    using func2_t =
      exec::function<ex::sender_tag(int) noexcept,
                     ex::completion_signatures<ex::set_value_t(int), ex::set_stopped_t()>>;
    // this declaration chooses stopped before value
    using func3_t =
      exec::function<ex::sender_tag(int) noexcept,
                     ex::completion_signatures<ex::set_stopped_t(), ex::set_value_t(int)>>;

    SECTION("the function types are the same as each other")
    {
      STATIC_REQUIRE(std::same_as<func1_t, func2_t>);
      STATIC_REQUIRE(std::same_as<func1_t, func3_t>);
      STATIC_REQUIRE(std::same_as<func2_t, func3_t>);
    }

    SECTION("move-construction works in every direction between all three types")
    {
      STATIC_REQUIRE(std::constructible_from<func1_t, func1_t>);
      STATIC_REQUIRE(std::constructible_from<func1_t, func2_t>);
      STATIC_REQUIRE(std::constructible_from<func1_t, func3_t>);
      STATIC_REQUIRE(std::constructible_from<func2_t, func1_t>);
      STATIC_REQUIRE(std::constructible_from<func2_t, func2_t>);
      STATIC_REQUIRE(std::constructible_from<func2_t, func3_t>);
      STATIC_REQUIRE(std::constructible_from<func3_t, func1_t>);
      STATIC_REQUIRE(std::constructible_from<func3_t, func2_t>);
      STATIC_REQUIRE(std::constructible_from<func3_t, func3_t>);
    }

    SECTION("copy-construction works in every direction between all three types")
    {
      STATIC_REQUIRE(std::constructible_from<func1_t, func1_t const &>);
      STATIC_REQUIRE(std::constructible_from<func1_t, func2_t const &>);
      STATIC_REQUIRE(std::constructible_from<func1_t, func3_t const &>);
      STATIC_REQUIRE(std::constructible_from<func2_t, func1_t const &>);
      STATIC_REQUIRE(std::constructible_from<func2_t, func2_t const &>);
      STATIC_REQUIRE(std::constructible_from<func2_t, func3_t const &>);
      STATIC_REQUIRE(std::constructible_from<func3_t, func1_t const &>);
      STATIC_REQUIRE(std::constructible_from<func3_t, func2_t const &>);
      STATIC_REQUIRE(std::constructible_from<func3_t, func3_t const &>);
    }

    SECTION("move-assignment works in every direction between all three types")
    {
      STATIC_REQUIRE(std::assignable_from<func1_t &, func1_t>);
      STATIC_REQUIRE(std::assignable_from<func1_t &, func2_t>);
      STATIC_REQUIRE(std::assignable_from<func1_t &, func3_t>);
      STATIC_REQUIRE(std::assignable_from<func2_t &, func1_t>);
      STATIC_REQUIRE(std::assignable_from<func2_t &, func2_t>);
      STATIC_REQUIRE(std::assignable_from<func2_t &, func3_t>);
      STATIC_REQUIRE(std::assignable_from<func3_t &, func1_t>);
      STATIC_REQUIRE(std::assignable_from<func3_t &, func2_t>);
      STATIC_REQUIRE(std::assignable_from<func3_t &, func3_t>);
    }

    SECTION("copy-assignment works in every direction between all three types")
    {
      STATIC_REQUIRE(std::assignable_from<func1_t &, func1_t const &>);
      STATIC_REQUIRE(std::assignable_from<func1_t &, func2_t const &>);
      STATIC_REQUIRE(std::assignable_from<func1_t &, func3_t const &>);
      STATIC_REQUIRE(std::assignable_from<func2_t &, func1_t const &>);
      STATIC_REQUIRE(std::assignable_from<func2_t &, func2_t const &>);
      STATIC_REQUIRE(std::assignable_from<func2_t &, func3_t const &>);
      STATIC_REQUIRE(std::assignable_from<func3_t &, func1_t const &>);
      STATIC_REQUIRE(std::assignable_from<func3_t &, func2_t const &>);
      STATIC_REQUIRE(std::assignable_from<func3_t &, func3_t const &>);
    }
  }

  TEST_CASE("specifications are deduplicated, and attrs are order-independent", "[types][function]")
  {
    SECTION("duplicate completion signatures collapse")
    {
      using func1_t =
        exec::function<ex::sender_tag(),
                       ex::completion_signatures<ex::set_value_t(), ex::set_stopped_t()>>;
      using func2_t = exec::function<
        ex::sender_tag(),
        ex::completion_signatures<ex::set_stopped_t(), ex::set_value_t(), ex::set_value_t()>>;

      STATIC_REQUIRE(std::same_as<func1_t, func2_t>);
    }

    SECTION("attrs order doesn't matter")
    {
      struct my_domain : ex::default_domain
      {};

      using sigs  = ex::completion_signatures<ex::set_value_t(), ex::set_stopped_t()>;
      using value = my_domain(ex::get_completion_domain_t<ex::set_value_t>) noexcept;
      using stop  = my_domain(ex::get_completion_domain_t<ex::set_stopped_t>) noexcept;

      using func1_t =
        exec::function<ex::sender_tag(), sigs, exec::queries<>, exec::attrs<value, stop>>;
      using func2_t =
        exec::function<ex::sender_tag(), sigs, exec::queries<>, exec::attrs<stop, value>>;

      STATIC_REQUIRE(std::same_as<func1_t, func2_t>);
    }
  }

  TEST_CASE("queries specification is order-independent", "[types][function]")
  {
    constexpr auto query1 = [](auto const &) noexcept
    {
      return 0;
    };

    constexpr auto query2 = [](auto const &, int i)
    {
      return static_cast<double>(i);
    };

    using query1_t = decltype(query1);
    using query2_t = decltype(query2);

    using func1_t =
      exec::function<int(int), exec::queries<int(query1_t) noexcept, double(query2_t, int)>>;

    using func2_t =
      exec::function<int(int), exec::queries<double(query2_t, int), int(query1_t) noexcept>>;

    SECTION("the function types are the same as each other")
    {
      STATIC_REQUIRE(std::same_as<func1_t, func2_t>);
    }

    SECTION("move construction works in all directions with both types")
    {
      STATIC_REQUIRE(std::constructible_from<func1_t, func1_t>);
      STATIC_REQUIRE(std::constructible_from<func1_t, func2_t>);
      STATIC_REQUIRE(std::constructible_from<func2_t, func1_t>);
      STATIC_REQUIRE(std::constructible_from<func2_t, func2_t>);
    }

    SECTION("copy construction works in all directions with both types")
    {
      STATIC_REQUIRE(std::constructible_from<func1_t, func1_t const &>);
      STATIC_REQUIRE(std::constructible_from<func1_t, func2_t const &>);
      STATIC_REQUIRE(std::constructible_from<func2_t, func1_t const &>);
      STATIC_REQUIRE(std::constructible_from<func2_t, func2_t const &>);
    }

    SECTION("move-assignment works in every direction with both types")
    {
      STATIC_REQUIRE(std::assignable_from<func1_t &, func1_t>);
      STATIC_REQUIRE(std::assignable_from<func1_t &, func2_t>);
      STATIC_REQUIRE(std::assignable_from<func2_t &, func1_t>);
      STATIC_REQUIRE(std::assignable_from<func2_t &, func2_t>);
    }

    SECTION("copy-assignment works in every direction with both types")
    {
      STATIC_REQUIRE(std::assignable_from<func1_t &, func1_t const &>);
      STATIC_REQUIRE(std::assignable_from<func1_t &, func2_t const &>);
      STATIC_REQUIRE(std::assignable_from<func2_t &, func1_t const &>);
      STATIC_REQUIRE(std::assignable_from<func2_t &, func2_t const &>);
    }
  }

  struct answer_query_t
  {
    template <class Env>
    [[maybe_unused]]
    constexpr auto operator()(Env const &env) const noexcept -> decltype(env.query(*this))
    {
      return env.query(*this);
    }
  };

  struct nothrow_answer
  {
    constexpr operator int() const noexcept
    {
      return 42;
    }
  };

  struct throwing_answer
  {
    constexpr operator int() const
    {
      return 42;
    }
  };

  TEST_CASE("a noexcept query requires an answer that converts without throwing",
            "[types][function]")
  {
    using nothrow_env  = ex::prop<answer_query_t, nothrow_answer>;
    using throwing_env = ex::prop<answer_query_t, throwing_answer>;

    SECTION("a noexcept query rejects an answer whose conversion can throw")
    {
      using fn = exec::function<int(), exec::queries<int(answer_query_t) noexcept>>;

      STATIC_REQUIRE(ex::sender_in<fn, nothrow_env>);
      STATIC_REQUIRE(!ex::sender_in<fn, throwing_env>);
    }

    SECTION("a query that isn't noexcept accepts both answers")
    {
      using fn = exec::function<int(), exec::queries<int(answer_query_t)>>;

      STATIC_REQUIRE(ex::sender_in<fn, nothrow_env>);
      STATIC_REQUIRE(ex::sender_in<fn, throwing_env>);
    }
  }

  struct none_such
  {};

  template <class Completion>
  inline constexpr auto get_completion_domain =
    ex::__first_callable{ex::get_completion_domain<Completion>, ex::__always{none_such()}};

  template <class Tag>
  using default_domain_for = exec::attrs<ex::default_domain(ex::get_completion_domain_t<Tag>)>;

  template <class Completion, class Function>
  using completion_domain_of_t = std::remove_cvref_t<decltype(get_completion_domain<Completion>(
    ex::get_env(std::declval<Function const &>())))>;

  template <class Function>
  inline constexpr bool reports_no_completion_domain =
    std::same_as<none_such, completion_domain_of_t<ex::set_value_t, Function>>
    && std::same_as<none_such, completion_domain_of_t<ex::set_error_t, Function>>
    && std::same_as<none_such, completion_domain_of_t<ex::set_stopped_t, Function>>;

  TEST_CASE("function reports no completion domain it doesn't declare", "[types][function]")
  {
    STATIC_REQUIRE(reports_no_completion_domain<exec::function<void()>>);
    STATIC_REQUIRE(reports_no_completion_domain<exec::function<void() noexcept>>);
    STATIC_REQUIRE(reports_no_completion_domain<
                   exec::function<ex::sender_tag(), ex::completion_signatures<ex::set_value_t()>>>);
    STATIC_REQUIRE(reports_no_completion_domain<
                   exec::function<ex::sender_tag(),
                                  ex::completion_signatures<ex::set_value_t(), ex::set_stopped_t()>,
                                  exec::queries<>,
                                  exec::attrs<>>>);

    using declares_value = exec::function<void(), default_domain_for<ex::set_value_t>>;

    STATIC_REQUIRE(
      std::same_as<ex::default_domain, completion_domain_of_t<ex::set_value_t, declares_value>>);
    STATIC_REQUIRE(
      std::same_as<none_such, completion_domain_of_t<ex::set_error_t, declares_value>>);
    STATIC_REQUIRE(
      std::same_as<none_such, completion_domain_of_t<ex::set_stopped_t, declares_value>>);
  }

  struct domain : ex::default_domain
  {};

  TEST_CASE("function's constructor is constrained based on the common domain", "[types][function]")
  {
    using queries = exec::queries<domain(ex::get_domain_t) noexcept>;

    SECTION("the constraint applies to set_value")
    {
      using function = exec::function<ex::sender_tag(),
                                      ex::completion_signatures<ex::set_value_t()>,
                                      queries,
                                      default_domain_for<ex::set_value_t>>;

      STATIC_REQUIRE(std::constructible_from<function, ex::just_t>);

      function fn(ex::just);
      auto     attrs        = ex::get_env(fn);
      auto     value_domain = get_completion_domain<ex::set_value_t>(attrs);
      auto     error_domain = get_completion_domain<ex::set_error_t>(attrs);
      auto     stop_domain  = get_completion_domain<ex::set_stopped_t>(attrs);

      STATIC_REQUIRE(std::same_as<ex::default_domain, decltype(value_domain)>);
      STATIC_REQUIRE(std::same_as<none_such, decltype(error_domain)>);
      STATIC_REQUIRE(std::same_as<none_such, decltype(stop_domain)>);
    }

    SECTION("the constraint applies to set_error")
    {
      using function = exec::function<ex::sender_tag(int),
                                      ex::completion_signatures<ex::set_error_t(int)>,
                                      queries,
                                      default_domain_for<ex::set_error_t>>;

      STATIC_REQUIRE(std::constructible_from<function, int, ex::just_error_t>);

      function fn(42, ex::just_error);
      auto     attrs        = ex::get_env(fn);
      auto     value_domain = get_completion_domain<ex::set_value_t>(attrs);
      auto     error_domain = get_completion_domain<ex::set_error_t>(attrs);
      auto     stop_domain  = get_completion_domain<ex::set_stopped_t>(attrs);

      STATIC_REQUIRE(std::same_as<none_such, decltype(value_domain)>);
      STATIC_REQUIRE(std::same_as<ex::default_domain, decltype(error_domain)>);
      STATIC_REQUIRE(std::same_as<none_such, decltype(stop_domain)>);
    }

    SECTION("the constraint applies to set_stopped")
    {
      using function = exec::function<ex::sender_tag(),
                                      ex::completion_signatures<ex::set_stopped_t()>,
                                      queries,
                                      default_domain_for<ex::set_stopped_t>>;

      STATIC_REQUIRE(std::constructible_from<function, ex::just_stopped_t>);

      function fn(ex::just_stopped);
      auto     attrs        = ex::get_env(fn);
      auto     value_domain = get_completion_domain<ex::set_value_t>(attrs);
      auto     error_domain = get_completion_domain<ex::set_error_t>(attrs);
      auto     stop_domain  = get_completion_domain<ex::set_stopped_t>(attrs);

      STATIC_REQUIRE(std::same_as<none_such, decltype(value_domain)>);
      STATIC_REQUIRE(std::same_as<none_such, decltype(error_domain)>);
      STATIC_REQUIRE(std::same_as<ex::default_domain, decltype(stop_domain)>);
    }
  }

  TEST_CASE("function reports its declared completion domain wherever it's started",
            "[types][function]")
  {
    // A function's completion domain comes from its type, not from the
    // environment it's connected in, even when its implementation completes
    // inline and so actually completes wherever the caller started it.
    auto caller_env = ex::prop(ex::get_domain, domain());

    SECTION("an inline-completing implementation doesn't report the caller's domain")
    {
      exec::function<void()> fn(ex::just);

      auto just_domain = get_completion_domain<ex::set_value_t>(ex::get_env(ex::just()),
                                                                caller_env);
      auto fn_domain   = get_completion_domain<ex::set_value_t>(ex::get_env(fn), caller_env);

      STATIC_REQUIRE(std::same_as<domain, decltype(just_domain)>);
      STATIC_REQUIRE(std::same_as<ex::default_domain, decltype(fn_domain)>);
    }

    SECTION("forwarding the caller's domain doesn't change what's reported")
    {
      using function = exec::function<void(), exec::queries<domain(ex::get_domain_t) noexcept>>;

      function fn(ex::just);
      auto     fn_domain = get_completion_domain<ex::set_value_t>(ex::get_env(fn), caller_env);

      STATIC_REQUIRE(std::same_as<ex::default_domain, decltype(fn_domain)>);
    }

    SECTION("a function that declares no completion domain doesn't check one")
    {
      struct unrelated_domain
      {};

      using derived = exec::function<void(), exec::queries<domain(ex::get_domain_t) noexcept>>;
      using unrelated =
        exec::function<void(), exec::queries<unrelated_domain(ex::get_domain_t) noexcept>>;

      STATIC_REQUIRE(std::constructible_from<derived, ex::just_t>);
      STATIC_REQUIRE(std::constructible_from<unrelated, ex::just_t>);
    }

    SECTION("a function checks only the completion domains it declares")
    {
      struct unrelated_domain
      {};

      using function =
        exec::function<ex::sender_tag(),
                       ex::completion_signatures<ex::set_value_t(), ex::set_stopped_t()>,
                       exec::queries<>,
                       default_domain_for<ex::set_value_t>>;

      STATIC_REQUIRE(
        std::constructible_from<function, domain_sender_t<ex::set_stopped_t, unrelated_domain>>);
      STATIC_REQUIRE(
        !std::constructible_from<function, domain_sender_t<ex::set_value_t, unrelated_domain>>);
    }

    SECTION("declaring the forwarded domain reports it")
    {
      using function =
        exec::function<void(),
                       exec::queries<domain(ex::get_domain_t) noexcept>,
                       exec::attrs<domain(ex::get_completion_domain_t<ex::set_value_t>)>>;

      function fn(ex::just);
      auto     fn_domain = get_completion_domain<ex::set_value_t>(ex::get_env(fn), caller_env);

      STATIC_REQUIRE(std::same_as<domain, decltype(fn_domain)>);
    }
  }

  template <auto Tag>
  using custom_domain_for =
    exec::attrs<domain(ex::get_completion_domain_t<std::remove_cvref_t<decltype(Tag)>>)>;

  TEST_CASE("function can't be constructed with a sender that completes in the wrong domain",
            "[types][function]")
  {
    SECTION("the constraint applies to set_value")
    {
      using function = exec::function<ex::sender_tag(),
                                      ex::completion_signatures<ex::set_value_t()>,
                                      exec::queries<>,
                                      custom_domain_for<ex::set_value>>;

      STATIC_REQUIRE(!std::constructible_from<function, ex::just_t>);

      // double check that it *would* work if the sender reported a custom
      // domain
      STATIC_REQUIRE(std::constructible_from<function, domain_sender_t<ex::set_value_t, domain>>);
    }

    SECTION("the constraint applies to set_error")
    {
      using function = exec::function<ex::sender_tag(int),
                                      ex::completion_signatures<ex::set_error_t(int)>,
                                      exec::queries<>,
                                      custom_domain_for<ex::set_error>>;

      STATIC_REQUIRE(!std::constructible_from<function, int, ex::just_error_t>);

      // double check that it *would* work if the sender reported a custom
      // domain
      STATIC_REQUIRE(
        std::constructible_from<function, int, domain_sender_t<ex::set_error_t, domain>>);
    }

    SECTION("the constraint applies to set_stopped")
    {
      using function = exec::function<ex::sender_tag(),
                                      ex::completion_signatures<ex::set_stopped_t()>,
                                      exec::queries<>,
                                      custom_domain_for<ex::set_stopped>>;

      STATIC_REQUIRE(!std::constructible_from<function, ex::just_stopped_t>);

      // double check that it *would* work if the sender reported a custom
      // domain
      STATIC_REQUIRE(std::constructible_from<function, domain_sender_t<ex::set_stopped_t, domain>>);
    }
  }

  template <class Sigs, class Attrs>
  concept function_exists = requires { typename exec::function<ex::sender_tag(), Sigs, Attrs>; };

  TEST_CASE("get_completion_domain_t<> in attrs<...> means the set_value domain",
            "[types][function]")
  {
    using function = exec::function<ex::sender_tag(),
                                    ex::completion_signatures<ex::set_value_t()>,
                                    exec::queries<>,
                                    exec::attrs<domain(ex::get_completion_domain_t<>)>>;

    // the declared domain constrains the erased sender's set_value domain
    STATIC_REQUIRE(!std::constructible_from<function, ex::just_t>);
    STATIC_REQUIRE(std::constructible_from<function, domain_sender_t<ex::set_value_t, domain>>);

    // and the function reports it for both spellings of the value-channel query
    function fn(domain_sender<ex::set_value, domain>);
    auto     attrs = ex::get_env(fn);

    STATIC_REQUIRE(std::same_as<domain, decltype(get_completion_domain<ex::set_value_t>(attrs))>);
    STATIC_REQUIRE(std::same_as<domain, decltype(get_completion_domain<void>(attrs))>);
  }

  TEST_CASE("function can't be specialized with invalid completion specifications")
  {
    SECTION("specifying a completion signature with no corresponding completion domain is fine")
    {
      STATIC_REQUIRE(function_exists<ex::completion_signatures<ex::set_value_t()>, exec::attrs<>>);
      STATIC_REQUIRE(
        function_exists<ex::completion_signatures<ex::set_error_t(int)>, exec::attrs<>>);
      STATIC_REQUIRE(
        function_exists<ex::completion_signatures<ex::set_stopped_t()>, exec::attrs<>>);
    }

    SECTION("specifying a completion domain is fine if you also specify a corresponding signature")
    {
      STATIC_REQUIRE(
        function_exists<ex::completion_signatures<ex::set_value_t()>,
                        exec::attrs<domain(ex::get_completion_domain_t<ex::set_value_t>)>>);
      STATIC_REQUIRE(
        function_exists<ex::completion_signatures<ex::set_error_t(int)>,
                        exec::attrs<domain(ex::get_completion_domain_t<ex::set_error_t>)>>);
      STATIC_REQUIRE(
        function_exists<ex::completion_signatures<ex::set_stopped_t()>,
                        exec::attrs<domain(ex::get_completion_domain_t<ex::set_stopped_t>)>>);
    }

    SECTION("you may not specify a completion domain if there's no corresponding signature")
    {
      STATIC_REQUIRE(
        !function_exists<ex::completion_signatures<ex::set_error_t(int)>,
                         exec::attrs<domain(ex::get_completion_domain_t<ex::set_value_t>)>>);
      STATIC_REQUIRE(
        !function_exists<ex::completion_signatures<ex::set_value_t(int)>,
                         exec::attrs<domain(ex::get_completion_domain_t<ex::set_error_t>)>>);
      STATIC_REQUIRE(
        !function_exists<ex::completion_signatures<ex::set_error_t(int)>,
                         exec::attrs<domain(ex::get_completion_domain_t<ex::set_stopped_t>)>>);
    }

    SECTION("you may specify only some completion domains")
    {
      STATIC_REQUIRE(
        function_exists<
          ex::completion_signatures<ex::set_value_t(), ex::set_error_t(int), ex::set_stopped_t()>,
          exec::attrs<domain(ex::get_completion_domain_t<ex::set_value_t>)>>);
      STATIC_REQUIRE(
        function_exists<
          ex::completion_signatures<ex::set_value_t(), ex::set_error_t(int), ex::set_stopped_t()>,
          exec::attrs<domain(ex::get_completion_domain_t<ex::set_error_t>)>>);
      STATIC_REQUIRE(
        function_exists<
          ex::completion_signatures<ex::set_value_t(), ex::set_error_t(int), ex::set_stopped_t()>,
          exec::attrs<domain(ex::get_completion_domain_t<ex::set_stopped_t>)>>);
    }
  }

  template <class... Attrs>
  concept attrs_exists = requires { typename exec::attrs<Attrs...>; };

  struct not_a_domain_query_t
  {};

  struct not_default_initializable_domain
  {
    explicit not_default_initializable_domain(int) {}
  };

  TEST_CASE("attrs accepts only completion-domain attributes", "[types][function]")
  {
    SECTION("each completion tag, and void for the value channel, with or without noexcept")
    {
      STATIC_REQUIRE(attrs_exists<>);
      STATIC_REQUIRE(attrs_exists<domain(ex::get_completion_domain_t<>)>);
      STATIC_REQUIRE(attrs_exists<domain(ex::get_completion_domain_t<ex::set_value_t>)>);
      STATIC_REQUIRE(attrs_exists<domain(ex::get_completion_domain_t<ex::set_error_t>)>);
      STATIC_REQUIRE(attrs_exists<domain(ex::get_completion_domain_t<ex::set_stopped_t>) noexcept>);
      STATIC_REQUIRE(attrs_exists<domain(ex::get_completion_domain_t<ex::set_value_t>),
                                  domain(ex::get_completion_domain_t<ex::set_error_t>) noexcept>);
    }

    SECTION("anything else is rejected")
    {
      STATIC_REQUIRE(!attrs_exists<int>);
      STATIC_REQUIRE(!attrs_exists<int(not_a_domain_query_t)>);
      STATIC_REQUIRE(!attrs_exists<domain(not_a_domain_query_t) noexcept>);
      STATIC_REQUIRE(!attrs_exists<int(ex::get_completion_domain_t<ex::set_value_t>)>);
      STATIC_REQUIRE(!attrs_exists<not_default_initializable_domain(
                       ex::get_completion_domain_t<ex::set_value_t>)>);
      STATIC_REQUIRE(!attrs_exists<domain(ex::get_completion_domain_t<int>)>);
      STATIC_REQUIRE(!attrs_exists<domain(ex::get_completion_domain_t<ex::set_value_t>, int)>);
      STATIC_REQUIRE(!attrs_exists<domain(ex::get_completion_domain_t<ex::set_value_t>),
                                   int(not_a_domain_query_t)>);
    }
  }

  struct pointer_factories
  {
    int i;

    static auto just_i(pointer_factories const &self) noexcept
    {
      return ex::just(self.i);
    }

    [[nodiscard]]
    auto just_i_memfn() const noexcept
    {
      return ex::just(i);
    }
  };

  TEST_CASE("member-function functions built from pointer factories are nothrow constructible",
            "[types][function]")
  {
    using function = exec::function<int() const & noexcept>;
    using self     = pointer_factories const &;

    SECTION("pointer-to-function factory")
    {
      using factory = decltype(&pointer_factories::just_i);
      STATIC_REQUIRE(std::is_nothrow_constructible_v<function, self, factory>);

      pointer_factories pf{42};
      auto [ret] = ex::sync_wait(function(std::as_const(pf), &pointer_factories::just_i)).value();
      REQUIRE(ret == 42);
    }

    SECTION("pointer-to-member-function factory")
    {
      using factory = decltype(&pointer_factories::just_i_memfn);
      STATIC_REQUIRE(std::is_nothrow_constructible_v<function, self, factory>);

      pointer_factories pf{42};
      auto [ret] =
        ex::sync_wait(function(std::as_const(pf), &pointer_factories::just_i_memfn)).value();
      REQUIRE(ret == 42);
    }

    SECTION("pointer-to-member-data factory")
    {
      using factory = decltype(&sender_holder::sndr);
      STATIC_REQUIRE(std::is_nothrow_constructible_v<function, sender_holder const &, factory>);

      sender_holder h;
      auto [ret] = ex::sync_wait(function(std::as_const(h), &sender_holder::sndr)).value();
      REQUIRE(ret == 42);
    }
  }

  TEST_CASE("member-function functions require factories invocable as const lvalues",
            "[types][function]")
  {
    using function = exec::function<int() const &>;

    struct non_const_call
    {
      auto operator()(pointer_factories const &self) noexcept
      {
        return ex::just(self.i);
      }
    };

    struct const_call
    {
      auto operator()(pointer_factories const &self) const noexcept
      {
        return ex::just(self.i);
      }
    };

    STATIC_REQUIRE(!std::constructible_from<function, pointer_factories const &, non_const_call>);
    STATIC_REQUIRE(std::constructible_from<function, pointer_factories const &, const_call>);

    pointer_factories pf{42};
    auto [ret] = ex::sync_wait(function(pf, const_call{})).value();
    REQUIRE(ret == 42);
  }

  TEST_CASE("member-function functions are unrelated to the void-pointer form", "[types][function]")
  {
    using member   = exec::function<int() const &>;
    using void_ptr = exec::function<int(void const *)>;

    STATIC_REQUIRE(!std::is_convertible_v<member, void_ptr>);
    STATIC_REQUIRE(!std::constructible_from<void_ptr, member>);
    STATIC_REQUIRE(!std::is_convertible_v<member &, void_ptr &>);
    STATIC_REQUIRE(!std::is_convertible_v<member *, void_ptr *>);
  }

  TEST_CASE("member-function functions accept the self arguments a synchronous member function "
            "would, lvalues for lvalue qualifiers and rvalues for rvalue qualifiers",
            "[types][function]")
  {
    using factory = decltype(&pointer_factories::just_i);

    SECTION("const & accepts const and non-const lvalues")
    {
      using fn = exec::function<int() const &>;
      STATIC_REQUIRE(std::constructible_from<fn, pointer_factories const &, factory>);
      STATIC_REQUIRE(std::constructible_from<fn, pointer_factories &, factory>);
      STATIC_REQUIRE(!std::constructible_from<fn, pointer_factories const &&, factory>);
      STATIC_REQUIRE(!std::constructible_from<fn, pointer_factories &&, factory>);
      STATIC_REQUIRE(!std::constructible_from<fn, pointer_factories volatile &, factory>);
      STATIC_REQUIRE(!std::constructible_from<fn, pointer_factories const volatile &, factory>);
    }

    SECTION("& accepts only non-const lvalues")
    {
      using fn       = exec::function<int() &>;
      using mfactory = decltype(ex::just(0)) (*)(pointer_factories &) noexcept;
      STATIC_REQUIRE(std::constructible_from<fn, pointer_factories &, mfactory>);
      STATIC_REQUIRE(!std::constructible_from<fn, pointer_factories const &, mfactory>);
      STATIC_REQUIRE(!std::constructible_from<fn, pointer_factories &&, mfactory>);
      STATIC_REQUIRE(!std::constructible_from<fn, pointer_factories volatile &, mfactory>);
    }

    SECTION("const && accepts const and non-const rvalues")
    {
      using fn       = exec::function<int() const &&>;
      using mfactory = decltype(ex::just(0)) (*)(pointer_factories const &&) noexcept;
      STATIC_REQUIRE(std::constructible_from<fn, pointer_factories const &&, mfactory>);
      STATIC_REQUIRE(std::constructible_from<fn, pointer_factories &&, mfactory>);
      STATIC_REQUIRE(!std::constructible_from<fn, pointer_factories const &, mfactory>);
      STATIC_REQUIRE(!std::constructible_from<fn, pointer_factories &, mfactory>);
      STATIC_REQUIRE(!std::constructible_from<fn, pointer_factories volatile &&, mfactory>);
    }

    SECTION("&& accepts only non-const rvalues")
    {
      using fn       = exec::function<int() &&>;
      using mfactory = decltype(ex::just(0)) (*)(pointer_factories &&) noexcept;
      STATIC_REQUIRE(std::constructible_from<fn, pointer_factories &&, mfactory>);
      STATIC_REQUIRE(!std::constructible_from<fn, pointer_factories const &&, mfactory>);
      STATIC_REQUIRE(!std::constructible_from<fn, pointer_factories &, mfactory>);
      STATIC_REQUIRE(!std::constructible_from<fn, pointer_factories volatile &&, mfactory>);
    }

    SECTION("a non-const lvalue reaches a const & function's factory as a const reference")
    {
      pointer_factories pf{42};
      auto [ret] = ex::sync_wait(exec::function<int() const &>(
                                   pf,
                                   [](auto &self) noexcept
                                   {
                                     static_assert(
                                       std::is_const_v<std::remove_reference_t<decltype(self)>>);
                                     return ex::just(self.i);
                                   }))
                     .value();
      REQUIRE(ret == 42);
    }
  }

  struct movable_name
  {
    std::string name;

    auto take() && noexcept
    {
      return ex::just(std::move(name));
    }
  };

  TEST_CASE("rvalue-qualified member-function functions pass the object to the factory as an "
            "rvalue",
            "[types][function]")
  {
    using sigs = ex::completion_signatures<ex::set_value_t(std::string)>;

    SECTION("&& lets the factory move from the object")
    {
      movable_name object{"moved"};
      auto [name] = ex::sync_wait(exec::function<ex::sender_tag() &&, sigs>(
                                    std::move(object),
                                    [](movable_name &&self) noexcept
                                    { return ex::just(std::move(self.name)); }))
                      .value();
      REQUIRE(name == "moved");
      REQUIRE(object.name.empty());
    }

    SECTION("&& works with a pointer to an rvalue-qualified member function")
    {
      movable_name object{"moved"};
      auto [name] = ex::sync_wait(exec::function < ex::sender_tag() && noexcept,
                                  sigs > (std::move(object), &movable_name::take))
                      .value();
      REQUIRE(name == "moved");
      REQUIRE(object.name.empty());
    }

    SECTION("const && passes the object as a const rvalue")
    {
      movable_name object{"kept"};
      auto [name] = ex::sync_wait(exec::function<ex::sender_tag() const &&, sigs>(
                                    std::move(object),
                                    [](auto &&self) noexcept
                                    {
                                      using self_t = decltype(self);
                                      static_assert(std::is_rvalue_reference_v<self_t>);
                                      static_assert(
                                        std::is_const_v<std::remove_reference_t<self_t>>);
                                      return ex::just(std::string(self.name));
                                    }))
                      .value();
      REQUIRE(name == "kept");
      REQUIRE(object.name == "kept");
    }
  }

  struct trivial_move_only
  {
    trivial_move_only()                                     = default;
    trivial_move_only(trivial_move_only const &)            = delete;
    trivial_move_only(trivial_move_only &&)                 = default;
    trivial_move_only &operator=(trivial_move_only const &) = delete;
    trivial_move_only &operator=(trivial_move_only &&)      = default;
    ~trivial_move_only()                                    = default;
  };

  //! Trivially copy- and move-constructible, but not trivially copyable,
  //! because its assignment operators are user-provided.
  struct trivial_construction_only
  {
    trivial_construction_only()                                                      = default;
    trivial_construction_only(trivial_construction_only const &)                     = default;
    trivial_construction_only(trivial_construction_only &&)                          = default;
    trivial_construction_only &operator=(trivial_construction_only const &) noexcept = default;
    trivial_construction_only &operator=(trivial_construction_only &&) noexcept
    {
      return *this;
    }
    ~trivial_construction_only() = default;
  };

  TEST_CASE("function takes trivially copy- and move-constructible curried arguments by const "
            "reference and all others by rvalue reference",
            "[types][function]")
  {
    using just_int_t = decltype(ex::just(0));

    SECTION("an int may be an lvalue or an rvalue")
    {
      using fn      = exec::function<int(int)>;
      using factory = just_int_t (*)(int);
      STATIC_REQUIRE(std::constructible_from<fn, int &, factory>);
      STATIC_REQUIRE(std::constructible_from<fn, int const &, factory>);
      STATIC_REQUIRE(std::constructible_from<fn, int, factory>);

      int i      = 42;
      auto [ret] = ex::sync_wait(fn(i, ex::just)).value();
      REQUIRE(ret == 42);
    }

    SECTION("a class with trivial copy and move constructors may be an lvalue, whatever its "
            "assignment operators")
    {
      // function only constructs its curried arguments, so their assignment
      // operators don't matter
      using type = trivial_construction_only;
      STATIC_REQUIRE(!std::is_trivially_copyable_v<type>);
      using fn      = exec::function<int(type)>;
      using factory = just_int_t (*)(type);
      STATIC_REQUIRE(std::constructible_from<fn, type &, factory>);
      STATIC_REQUIRE(std::constructible_from<fn, type, factory>);
    }

    SECTION("a type with a non-trivial copy or move must be an rvalue")
    {
      using fn      = exec::function<int(std::string)>;
      using factory = just_int_t (*)(std::string);
      STATIC_REQUIRE(!std::constructible_from<fn, std::string &, factory>);
      STATIC_REQUIRE(!std::constructible_from<fn, std::string const &, factory>);
      STATIC_REQUIRE(std::constructible_from<fn, std::string, factory>);
    }

    SECTION("a trivially copyable type whose copy constructor is deleted must be an rvalue")
    {
      STATIC_REQUIRE(std::is_trivially_copyable_v<trivial_move_only>);
      using fn      = exec::function<int(trivial_move_only)>;
      using factory = just_int_t (*)(trivial_move_only);
      STATIC_REQUIRE(!std::constructible_from<fn, trivial_move_only &, factory>);
      STATIC_REQUIRE(std::constructible_from<fn, trivial_move_only, factory>);
    }

    SECTION("reference-typed parameters are unchanged")
    {
      using lref_fn      = exec::function<int(int &)>;
      using lref_factory = just_int_t (*)(int &);
      STATIC_REQUIRE(std::constructible_from<lref_fn, int &, lref_factory>);
      STATIC_REQUIRE(!std::constructible_from<lref_fn, int const &, lref_factory>);
      STATIC_REQUIRE(!std::constructible_from<lref_fn, int, lref_factory>);

      using rref_fn      = exec::function<int(int &&)>;
      using rref_factory = just_int_t (*)(int &&);
      STATIC_REQUIRE(!std::constructible_from<rref_fn, int &, rref_factory>);
      STATIC_REQUIRE(std::constructible_from<rref_fn, int, rref_factory>);
    }

    SECTION("the rule applies to member functions' explicit arguments too")
    {
      struct example;
      using fn      = exec::function<int(int) const &>;
      using factory = just_int_t (*)(example const &, int);
      STATIC_REQUIRE(std::constructible_from<fn, example const &, int &, factory>);
      STATIC_REQUIRE(!std::constructible_from<exec::function<int(std::string) const &>,
                                              example const &,
                                              std::string &,
                                              just_int_t (*)(example const &, std::string)>);
    }
  }

  struct string_appender
  {
    std::string suffix;
  };

  TEST_CASE("function passes curried arguments to the factory as their declared types",
            "[types][function]")
  {
    SECTION("an rvalue reference stays an rvalue, so the factory can move from it")
    {
      using fn = exec::function<std::string(std::string &&)>;
      // a curried rvalue reference must not be passed twice, so there is no
      // lvalue connect
      STATIC_REQUIRE(!std::copy_constructible<fn>);

      std::string str = "a string too long for the small-string optimization";
      fn          sndr(std::move(str), [](std::string &&s) { return ex::just(std::move(s)); });
      auto [ret] = ex::sync_wait(std::move(sndr)).value();
      REQUIRE(ret == "a string too long for the small-string optimization");
      REQUIRE(str.empty());
    }

    SECTION("an lvalue reference refers to the caller's object")
    {
      using fn = exec::function<int(int &)>;

      int i = 0;
      fn  sndr(i, [](int &j) { return ex::just(++j); });
      auto [ret] = ex::sync_wait(std::move(sndr)).value();
      REQUIRE(ret == 1);
      REQUIRE(i == 1);
    }

    SECTION("member functions' explicit arguments are forwarded the same way")
    {
      using fn = exec::function<std::string(std::string &&) const &>;

      string_appender const appender{"!"};
      std::string           str = "a string too long for the small-string optimization";
      fn                    sndr(appender,
              std::move(str),
              [](string_appender const &self, std::string &&s)
              { return ex::just(std::move(s) + self.suffix); });
      auto [ret] = ex::sync_wait(std::move(sndr)).value();
      REQUIRE(ret == "a string too long for the small-string optimization!");
      REQUIRE(str.empty());
    }
  }

  template <class Sig, class... Ts>
  concept valid_function_type = requires { typename exec::function<Sig, Ts...>; };

  TEST_CASE("function rejects unqualified const and volatile function types", "[types][function]")
  {
    using sigs = ex::completion_signatures<ex::set_value_t(int)>;

    STATIC_REQUIRE(valid_function_type<int()>);
    STATIC_REQUIRE(valid_function_type<int() &>);
    STATIC_REQUIRE(valid_function_type<int() const &>);
    STATIC_REQUIRE(valid_function_type<int() const & noexcept>);
    STATIC_REQUIRE(valid_function_type<ex::sender_tag() const &, sigs>);

    STATIC_REQUIRE(valid_function_type<int() &&>);
    STATIC_REQUIRE(valid_function_type<int() const &&>);
    STATIC_REQUIRE(valid_function_type < int() && noexcept >);
    STATIC_REQUIRE(valid_function_type < int() const && noexcept >);
    STATIC_REQUIRE(valid_function_type<ex::sender_tag() &&, sigs>);

    STATIC_REQUIRE(!valid_function_type<int() const>);
    STATIC_REQUIRE(!valid_function_type<int() const noexcept>);
    STATIC_REQUIRE(!valid_function_type<ex::sender_tag() const, sigs>);

    STATIC_REQUIRE(!valid_function_type<int() volatile>);
    STATIC_REQUIRE(!valid_function_type<int() volatile &>);
    STATIC_REQUIRE(!valid_function_type<int() const volatile &>);
  }

  // Pointer-to-member factories whose representation can be larger than two
  // pointers under the Microsoft ABI, where the size of a pointer to member
  // depends on the class's inheritance model. Under the Itanium ABI every
  // pointer to member function is two pointers, so these only exercise
  // function's factory-storage sizing on Microsoft-ABI targets.
  struct mi_base1
  {
    int i = 1;
  };

  struct mi_base2
  {
    int j = 2;
  };

  struct multiple_inheritance
    : mi_base1
    , mi_base2
  {
    [[nodiscard]]
    auto get() const noexcept
    {
      return ex::just(i + j);
    }
  };

  struct vi_base
  {
    int i = 3;
  };

  struct virtual_inheritance : virtual vi_base
  {
    [[nodiscard]]
    auto get() const noexcept
    {
      return ex::just(i);
    }
  };

  struct late;
  // Formed while late is incomplete, so the Microsoft ABI must use its most
  // general pointer-to-member representation for this type.
  using late_getter = decltype(ex::just(0)) (late::*)() const noexcept;

  struct late
  {
    int i = 4;

    [[nodiscard]]
    auto get() const noexcept
    {
      return ex::just(i);
    }
  };

  // A class can name a function that curries an object of the class while the
  // class is still incomplete, e.g. in a member function's declaration.
  struct curries_itself
  {
    std::string name;

    using sigs = ex::completion_signatures<ex::set_value_t(std::string)>;

    [[nodiscard]]
    auto copied() const -> exec::function<ex::sender_tag(curries_itself), sigs>
    {
      return exec::function<ex::sender_tag(curries_itself), sigs>(
        curries_itself(*this),
        [](curries_itself self) noexcept { return ex::just(std::move(self.name)); });
    }

    [[nodiscard]]
    auto borrowed_with(curries_itself other) const
      -> exec::function<ex::sender_tag(curries_itself) const &, sigs>
    {
      return exec::function<ex::sender_tag(curries_itself) const &, sigs>(
        *this,
        std::move(other),
        [](curries_itself const &self, curries_itself other) noexcept
        { return ex::just(self.name + other.name); });
    }
  };

  TEST_CASE("function can be named while a curried parameter's type is incomplete",
            "[types][function]")
  {
    curries_itself const object{"one"};

    auto [copied] = ex::sync_wait(object.copied()).value();
    REQUIRE(copied == "one");

    auto [both] = ex::sync_wait(object.borrowed_with(curries_itself{"two"})).value();
    REQUIRE(both == "onetwo");
  }

#if !STDEXEC_MSVC() && !STDEXEC_CLANG_CL()
  template <class Function>
  struct function_then_char
  {
    STDEXEC_ATTRIBUTE(no_unique_address) Function fn;
    char c;
  };

  // Under the Itanium C++ ABI, a following member can reuse the tail padding of
  // a [[no_unique_address]] member whose type isn't POD for the purpose of
  // layout, so a function whose padding is all at its end leaves room for c.
  // The curried arguments are smaller than a pointer, so each function has
  // tail padding on every target; an int would leave none where pointers are
  // four bytes wide.
  TEST_CASE("function's padding is at its end, where an enclosing object can reuse it",
            "[types][function]")
  {
    using takes_char  = exec::function<int(char)>;
    using takes_short = exec::function<int(short)>;

    STATIC_REQUIRE(sizeof(function_then_char<takes_char>) == sizeof(takes_char));
    STATIC_REQUIRE(sizeof(function_then_char<takes_short>) == sizeof(takes_short));
  }
#endif

  TEST_CASE("function stores pointer-to-member factories of any representation",
            "[types][function]")
  {
    SECTION("multiple inheritance")
    {
      multiple_inheritance obj;
      auto [ret] = ex::sync_wait(exec::function<int(multiple_inheritance const *) noexcept>(
                                   &obj,
                                   &multiple_inheritance::get))
                     .value();
      REQUIRE(ret == 3);
    }

    SECTION("virtual inheritance")
    {
      virtual_inheritance obj;
      auto [ret] = ex::sync_wait(exec::function<int(virtual_inheritance const *) noexcept>(
                                   &obj,
                                   &virtual_inheritance::get))
                     .value();
      REQUIRE(ret == 3);
    }

    SECTION("pointer to member formed before the class was complete")
    {
      late        obj;
      late_getter getter = &late::get;
      auto [ret] = ex::sync_wait(exec::function<int(late const *) noexcept>(&obj, getter)).value();
      REQUIRE(ret == 4);
    }
  }

  TEST_CASE("support for member functions works as expected", "[types][function]")
  {
    struct example
    {
      [[nodiscard]]
      exec::function<int() const &> get_int() const &
      {
        return exec::function<int() const &>(*this,
                                             [](example const &self) { return ex::just(self.i_); });
      }

      exec::function<example &(int) &> set_int(int i) &
      {
        return exec::function<example &(int) &>(*this,
                                                i,
                                                [](auto &self, int i)
                                                {
                                                  return ex::just(i)
                                                       | ex::then(
                                                           [&self](int i) -> decltype(auto)
                                                           {
                                                             self.i_ = i;
                                                             return self;
                                                           });
                                                });
      }

     private:
      int i_{42};
    };

    {
      example e;

      auto [result] =
        ex::sync_wait(e.set_int(34) | ex::let_value([](auto &e) { return e.get_int(); })).value();

      REQUIRE(result == 34);
    }
  }

  template <class T>
  using async_getter =
    exec::function<ex::sender_tag() const &, ex::completion_signatures<ex::set_value_t(T)>>;

  template <class O, class T>
  using async_setter =
    exec::function<ex::sender_tag(T) &, ex::completion_signatures<ex::set_value_t(O &)>>;

  TEST_CASE("specifying more parameters of a function hiding a member function works",
            "[types][function]")
  {
    struct example
    {
      [[nodiscard]]
      async_getter<int> get() const & noexcept
      {
        return async_getter<int>(*this, [](auto &self) noexcept { return ex::just(self.i_); });
      }

      async_setter<example, int> set(int i) & noexcept
      {
        return async_setter<example, int>(*this,
                                          i,
                                          [](auto &self, int i) noexcept
                                          {
                                            return ex::just(i)
                                                 | ex::then(
                                                     [&self](int i) noexcept -> example &
                                                     {
                                                       self.i_ = i;
                                                       return self;
                                                     });
                                          });
      }

     private:
      int i_{};
    };

    example e;

    auto [result] =
      ex::sync_wait(e.set(42) | ex::let_value([](auto &e) noexcept { return e.get(); })).value();

    REQUIRE(result == 42);
  }
}  // namespace
