// Coroutines: ex::task awaiting senders.
#include <stdexec/execution.hpp>

namespace ex = STDEXEC;

ex::task<int> inner(int i)
{
  co_return co_await ex::just(i);
}

ex::task<int> outer()
{
  int sum = 0;
  for (int i = 0; i < 4; ++i)
    sum += co_await inner(i);
  auto [a, b] = co_await ex::when_all(inner(1), inner(2));
  co_return sum + a + b;
}

int main()
{
  auto [r] = ex::sync_wait(outer()).value();
  return r == 9 ? 0 : 1;
}
