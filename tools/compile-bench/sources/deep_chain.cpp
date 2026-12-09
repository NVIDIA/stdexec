// Stress test: a long chain of adaptors and a wide when_all, to expose
// super-linear growth in template instantiation cost.
#include <stdexec/execution.hpp>

namespace ex = STDEXEC;

template <int N, class Sndr>
auto chain(Sndr sndr)
{
  if constexpr (N == 0)
    return sndr;
  else
    return chain<N - 1>(std::move(sndr) | ex::then([](int i) { return i + N; }));
}

int main()
{
  auto one = [](int i)
  {
    return ex::just(i) | ex::then([](int j) { return j + 1; });
  };
  auto all = ex::when_all(one(0), one(1), one(2), one(3), one(4), one(5), one(6), one(7));
  auto snd = chain<10>(std::move(all)
                       | ex::then([](int a, int, int, int, int, int, int, int) { return a; }));
  auto [r] = ex::sync_wait(std::move(snd)).value();
  return r > 0 ? 0 : 1;
}
