#include <exec/materialize.hpp>
#include <exec/sender_for.hpp>

#include <test_common/schedulers.hpp>
#include <test_common/senders.hpp>
#include <test_common/type_helpers.hpp>

#include <test_common/catch2.hpp>

using namespace STDEXEC;
using namespace exec;

namespace
{

  struct noncopyable_error
  {
    noncopyable_error()                                     = default;
    noncopyable_error(noncopyable_error const &)            = delete;
    noncopyable_error& operator=(noncopyable_error const &) = delete;
  };

  struct error_sender
  {
    using sender_concept        = ex::sender_tag;
    using completion_signatures = ex::completion_signatures<ex::set_error_t(noncopyable_error&)>;

    template <class Receiver>
    struct operation
    {
      noncopyable_error* error_;
      Receiver           receiver_;

      void start() & noexcept
      {
        ex::set_error(static_cast<Receiver&&>(receiver_), *error_);
      }
    };

    template <class Receiver>
    [[nodiscard]]
    auto connect(Receiver receiver) const noexcept -> operation<Receiver>
    {
      return {error_, static_cast<Receiver&&>(receiver)};
    }

    noncopyable_error* error_;
  };

  struct error_receiver
  {
    using receiver_concept = ex::receiver_tag;

    void set_value(ex::set_error_t, noncopyable_error& error) && noexcept
    {
      *called_ = &error == expected_;
    }

    void set_stopped() && noexcept
    {
      *called_ = false;
    }

    noncopyable_error* expected_;
    bool*              called_;
  };

  template <class _Tag, class... _Args>
    requires __completion_tag<std::decay_t<_Tag>>
  using __dematerialize_value = completion_signatures<std::decay_t<_Tag>(_Args...)>;

  TEST_CASE("materialize completion signatures", "[adaptors][materialize]")
  {
    auto just_ = materialize(just());
    static_assert(sender<decltype(just_)>);
    static_assert(set_equivalent<completion_signatures_of_t<decltype(just_)>,
                                 completion_signatures<set_value_t(set_value_t)>>);
    auto demat_just = dematerialize(just_);
    static_assert(set_equivalent<completion_signatures_of_t<decltype(demat_just)>,
                                 completion_signatures<set_value_t()>>);

    auto just_string = materialize(just(std::string("foo")));
    static_assert(sender<decltype(just_string)>);
    static_assert(set_equivalent<completion_signatures_of_t<decltype(just_string)>,
                                 completion_signatures<set_value_t(set_value_t, std::string)>>);

    auto demat_just_string = dematerialize(just_string);
    static_assert(std::same_as<completion_signatures_of_t<decltype(demat_just_string)>,
                               completion_signatures<set_value_t(std::string)>>);

    auto just_stopped_ = materialize(just_stopped());
    static_assert(sender<decltype(just_stopped_)>);
    static_assert(set_equivalent<completion_signatures_of_t<decltype(just_stopped_)>,
                                 completion_signatures<set_value_t(set_stopped_t)>>);
    auto demat_just_stopped = dematerialize(just_stopped_);
    static_assert(set_equivalent<completion_signatures_of_t<decltype(demat_just_stopped)>,
                                 completion_signatures<set_stopped_t()>>);
    // wait_for_value(std::move(snd), movable(42));
  }

  TEST_CASE("materialize value", "[adaptors][materialize]")
  {
    auto just_42  = materialize(just(42));
    auto [tag, i] = *sync_wait(just_42);
    static_assert(std::same_as<decltype(tag), set_value_t>);
    static_assert(std::same_as<decltype(i), int>);
    CHECK(i == 42);
    auto [tag2, i2] = *sync_wait(std::move(just_42));
    CHECK(i2 == 42);
  }

  TEST_CASE("materialize stop", "[adaptors][materialize]")
  {
    auto just_stop = materialize(just_stopped());
    auto [tag]     = *sync_wait(just_stop);
    static_assert(std::same_as<decltype(tag), set_stopped_t>);
  }

  TEST_CASE("materialize preserves error references", "[adaptors][materialize]")
  {
    noncopyable_error error;
    bool              called = false;
    auto              sndr   = materialize(error_sender{&error});

    static_assert(
      set_equivalent<completion_signatures_of_t<decltype(sndr)>,
                     completion_signatures<set_value_t(set_error_t, noncopyable_error&)>>);

    auto op = ex::connect(std::move(sndr), error_receiver{&error, &called});
    start(op);
    CHECK(called);
  }

  TEST_CASE("dematerialize value", "[adaptors][materialize]")
  {
    auto just_42 = dematerialize(materialize(just(42)));
    auto [i]     = *sync_wait(just_42);
    CHECK(i == 42);
  }
  TEST_CASE("dematerialize rejects completions that are not materialized",
            "[adaptors][materialize]")
  {
    // a value completion with no values, or whose first value is not a completion tag
    static_assert(!sender_in<decltype(dematerialize(just())), env<>>);
    static_assert(!sender_in<decltype(dematerialize(just(42))), env<>>);
    // an error completion takes exactly one argument; a stopped completion, none
    static_assert(!sender_in<decltype(dematerialize(just(set_error, 1, 2))), env<>>);
    static_assert(!sender_in<decltype(dematerialize(just(set_stopped, 1))), env<>>);
    static_assert(sender_in<decltype(dematerialize(just(set_error, 1))), env<>>);
  }

  struct plain_domain
  {};

  TEST_CASE("materialize completes where its child does", "[adaptors][materialize]")
  {
    // every completion of materialize is a value completion, so the child's other channels
    // say nothing about where it completes
    using scheduler = basic_inline_scheduler<plain_domain>;
    auto sndr       = materialize(just_error(42) | continues_on(scheduler()));
    auto attrs      = get_env(sndr);

    static_assert(
      std::same_as<decltype(get_completion_domain<set_value_t>(attrs, env<>{})), plain_domain>);
    static_assert(!__callable<get_completion_scheduler_t<set_error_t>, decltype(attrs), env<>>);
    static_assert(!__callable<get_completion_scheduler_t<set_stopped_t>, decltype(attrs), env<>>);
    CHECK(get_completion_scheduler<set_value_t>(attrs, env<>{}) == scheduler());
  }

  struct materialize_domain
  {
    template <sender_for<materialize_t> Sender, class Env>
    auto transform_sender(set_value_t, Sender&&, Env&&) const
    {
      return just(std::string{"hello world"});
    }
  };

  TEST_CASE("materialize and dematerialize can be customized by a domain",
            "[adaptors][materialize]")
  {
    auto sndr = starts_on(basic_inline_scheduler<materialize_domain>(), materialize(just(42)));
    auto [s]  = *sync_wait(std::move(sndr));
    CHECK(s == "hello world");
  }
}  // namespace
