// Stress test: a long chain of adaptors and a wide when_all, to expose
// super-linear growth in template instantiation cost.
//
// The function objects are deliberately not lambdas defined inside `chain`.
// A closure type defined in a function template names the template's
// arguments, here the whole sender built so far, so each stage would contain
// two copies of the previous one and the spelled type would triple per level.
// GCC's cost follows that (depth 12 took 66 s and 7.5 GB), and the benchmark
// would measure that artifact instead of the library.
#include <stdexec/execution.hpp>

namespace ex = STDEXEC;

template <int N>
struct add
{
  auto operator()(int i) const -> int
  {
    return i + N;
  }
};

template <int N, class Sndr>
auto chain(Sndr sndr)
{
  if constexpr (N == 0)
    return sndr;
  else
    return chain<N - 1>(std::move(sndr) | ex::then(add<N>()));
}

int main()
{
  auto one = [](int i)
  {
    return ex::just(i) | ex::then([](int j) { return j + 1; });
  };
  auto all = ex::when_all(one(0), one(1), one(2), one(3), one(4), one(5), one(6), one(7));
  auto snd = chain<32>(std::move(all)
                       | ex::then([](int a, int, int, int, int, int, int, int) { return a; }));
  auto [r] = ex::sync_wait(std::move(snd)).value();
  return r > 0 ? 0 : 1;
}
