// Coroutines: exec::task awaiting senders.
#include <exec/task.hpp>
#include <stdexec/execution.hpp>

namespace ex = STDEXEC;

exec::task<int> inner(int i)
{
  co_return co_await ex::just(i);
}

exec::task<int> outer()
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
