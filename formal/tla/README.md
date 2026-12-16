# TLA+ models of `std::execution`'s concurrent protocols

The Lean project in `../lean` covers the static parts of the specification:
signatures, queries, domains and the theorems that compose. The parts that
are about threads racing are modeled here in TLA+, where the model checker
(TLC) explores every interleaving of a small instance and prints a trace when
a property fails.

## Running

You need Java and `tla2tools.jar` from the TLA+ project's releases.

```sh
java -cp tla2tools.jar tlc2.TLC -config StopToken.cfg StopToken.tla
java -cp tla2tools.jar tlc2.TLC -config WhenAll.cfg WhenAll.tla
```

The TLA+ extension for VS Code runs the same checks from the editor.

When a property fails, TLC writes `*_TTrace_*` files next to the module. Pass
`-noGenerateSpecTE` to turn that off.

`WhenAll.tla` is written in PlusCal. After changing the algorithm, regenerate
the TLA+ between the `BEGIN TRANSLATION` and `END TRANSLATION` lines:

```sh
java -cp tla2tools.jar pcal.trans -nocfg WhenAll.tla
```

All results below are from TLC version 2026.12.15 and cover the invariants
and the temporal properties.

## `StopToken.tla`: the stop-state protocol

The protocol of `[stoptoken.concepts]`: stop requests, callback registration
and callback deregistration, including callbacks that deregister themselves or
others and callbacks registered while a stop request is in progress.

| Property | Says |
|---|---|
| `AtMostOnce` | a callback is invoked at most once |
| `InvokedOnlyAfterStop` | a callback is invoked only if stop was requested |
| `OneWinner` | at most one call to `request_stop` returns `true` |
| `ReturnedMeansRequested` | after any `request_stop` returns, stop has been requested |
| `ConstructedAfterStopWasInvoked` | a callback registered after the request was invoked by its constructor |
| `NoLostCallback` | once the winning `request_stop` has returned, every registered callback was invoked or deregistered first |
| `QuietAfterDestroy` | once the destructor has returned, the callback is not running, except on the thread that destroyed it |
| `NoCallAfterDestroy` | a callback is never invoked after its destructor has returned |
| `StopIsPermanent` | a stop request is never withdrawn |
| `Termination` | every operation returns; no destructor waits forever |

| Configuration | What it is | Distinct states | Result |
|---|---|---|---|
| `StopToken.cfg` | the protocol as specified | 6,553 | no error |
| `StopTokenNonAtomic.cfg` | registration split into "see that stop was not requested" and "add to the list" | stops at the first error | `NoLostCallback` violated, in 5 steps |
| `StopTokenNonBlocking.cfg` | a destructor that does not wait for a callback running on another thread | stops at the first error | `QuietAfterDestroy` violated, in 5 steps |

The last two exist to show that the properties depend on the requirements
they turn off. The protocol as specified also passes with 3 callbacks, 3
calls to `request_stop` and `MaxDepth = 4` (262,630 distinct states).

Not modeled: disengaged tokens, `stop_possible` and ownership of the stop
state; callbacks that block on something other than the stop state; the
"synchronizes with" requirements (steps interleave, so every thread sees
every earlier step); and any implementation.

## `WhenAll.tla`: exactly-once completion under cancellation

`when_all` as `[exec.when.all]` specifies it, following the exposition-only
code: `count`, `disp`, `stop_src`, `on_stop`, and the `start`, `complete` and
`arrive` members. A child is any conforming operation: it completes exactly
once, in `start`, on its own thread, or in a stop callback. The operation
state may be destroyed as soon as the receiver's completion function has been
called, by the completing thread or by another.

| Property | Says |
|---|---|
| `AtMostOnce` | the receiver is completed at most once |
| `NoUseAfterDestroy` | no member of the operation state is used after the state is destroyed |
| `CompletionMatches` | the receiver is completed after every child, with a value if all sent values and an error if any sent an error |
| `OnStopGone` | `on_stop` is deregistered before the receiver is completed |
| `Completes` | the receiver is completed, and every call returns |

The model reproduces cplusplus/sender-receiver#300. A stop request on the
receiver's token runs `on-stop-request`, which calls `stop_src.request_stop()`,
which runs a child's stop callback, in which the last child completes.
`when_all` completes its receiver, the state is destroyed, and `request_stop`
is still executing on `stop_src`. The constant `Fix` chooses a remedy.

| Configuration | `Fix` | Distinct states | Result |
|---|---|---|---|
| `WhenAll.cfg` | `"none"`: the draft as written | stops at the first error | `NoUseAfterDestroy` violated |
| `WhenAllDestructor.cfg` | `"destructor"`: the destructor of `stop_src` cooperates with a `request_stop` that is still executing | 5,523,908 | no error |
| `WhenAllCount.cfg` | `"count"`: `on-stop-request` adds one to `count`, calls `request_stop`, then arrives | stops at the first error | `NoUseAfterDestroy` violated |
| `WhenAllGuardedCount.cfg` | `"guardedCount"`: the same, but `on-stop-request` returns at once if `count` was zero | 7,256,174 | no error |

All four use two children.

- `"destructor"` is what stdexec's `inplace_stop_source` does. On the thread
  that is executing `request_stop`, the destructor tells `request_stop` not to
  touch the object again. On any other thread it waits for `request_stop` to
  return. The draft says nothing about this destructor.
- `"guardedCount"` is the remedy outlined in #300, whose `request_stop`
  begins `if (count++ == 0) return;`.
- `"count"` is that remedy without the guard, to show the guard is needed.
  The callback can start after the last child has arrived. It then raises
  `count` from zero to one, arrives, and completes the receiver, while the
  child that brought `count` to zero is about to do the same.

Not modeled: the values and errors themselves, more than one stop request on
the receiver's token, and children that misbehave.
