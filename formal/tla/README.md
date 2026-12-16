# TLA+ models of `std::execution`'s concurrent protocols

The Lean project in `../lean` covers the static parts of the specification:
signatures, queries, domains and the theorems that compose. The parts that
are about threads racing are modeled here in TLA+, where the model checker
(TLC) explores every interleaving of a small instance and prints a trace when
a property fails.

## Layout

- `StopToken.tla` — the stop-state protocol of `[stoptoken.concepts]`: stop
  requests, callback registration and callback deregistration, including
  callbacks that deregister themselves or others and callbacks registered
  while a stop request is in progress.
- `StopToken.cfg` — the protocol as specified. Every property should hold.
- `StopTokenNonAtomic.cfg` — registration split into "see that stop was not
  requested" and "add to the list". `NoLostCallback` should fail.
- `StopTokenNonBlocking.cfg` — a destructor that does not wait for a callback
  running on another thread. `QuietAfterDestroy` should fail.

The last two exist to show that the properties depend on the requirements
they turn off.

## Properties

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

## Running

You need Java and `tla2tools.jar` from the TLA+ project's releases.

```sh
java -cp tla2tools.jar tlc2.TLC -config StopToken.cfg StopToken.tla
java -cp tla2tools.jar tlc2.TLC -config StopTokenNonAtomic.cfg StopToken.tla
java -cp tla2tools.jar tlc2.TLC -config StopTokenNonBlocking.cfg StopToken.tla
```

The TLA+ extension for VS Code runs the same checks from the editor.

When a property fails, TLC writes `StopToken_TTrace_*` files next to the
module. Pass `-noGenerateSpecTE` to turn that off.

## Status

Checked with TLC (version 2026.12.15), invariants and temporal properties:

| Configuration | Distinct states | Result |
|---|---|---|
| `StopToken.cfg` | 6,553 | no error |
| `StopTokenNonAtomic.cfg` | stops at the first error | `NoLostCallback` violated, in 5 steps |
| `StopTokenNonBlocking.cfg` | stops at the first error | `QuietAfterDestroy` violated, in 5 steps |

The protocol as specified also passes with 3 callbacks, 3 calls to
`request_stop` and `MaxDepth = 4` (262,630 distinct states).

## Not modeled

- Disengaged tokens, `stop_possible`, and ownership of the stop state.
- Callbacks that block on something other than the stop state.
- The "synchronizes with" requirements. Steps interleave, so every thread
  sees every earlier step.
- Any implementation. A lock-based or lock-free stop source would be a
  separate module that refines `StopToken`.
