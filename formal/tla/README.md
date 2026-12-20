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

`check.sh` runs every configuration and compares each result with the one
recorded in `expected.tsv`, including the configurations that are meant to
fail:

```sh
./check.sh              # all but the slow configurations
./check.sh --tier all   # every configuration
./check.sh StopToken    # the ones named
```

It looks for the jar in `.tools/tla2tools.jar`, or where `TLA2TOOLS_JAR`
says. The `CI (formal models)` workflow runs it, and builds the Lean project,
whenever something under `formal/` changes. A new configuration needs a line
in `expected.tsv`; the script fails if one is missing.

When a property fails, TLC writes `*_TTrace_*` files next to the module. Pass
`-noGenerateSpecTE` to turn that off.

`WhenAll.tla`, `SpawnFuture.tla`, `CountingScope.tla`, `RunLoop.tla`,
`Task.tla`, `Associate.tla`, `ParallelScheduler.tla`, `TaskScheduler.tla`
and `ConnectAwaitable.tla` are written in PlusCal. After changing an
algorithm, regenerate the TLA+ between the `BEGIN TRANSLATION` and
`END TRANSLATION` lines:

```sh
java -cp tla2tools.jar pcal.trans -nocfg WhenAll.tla
```

Unless a section says otherwise, results are from TLC version 2026.12.15. They
cover the invariants and the temporal properties.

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

## `SpawnFuture.tla`: the state shared by a spawned operation and its future

`spawn-future-state` ([exec.spawn.future]) is allocated on the heap. It holds
the spawned operation (the child), a stop source and the child's result. Four
operations on it race: `complete` (the child finished), `consume` (the future
was started), `try-set-stopped` (the future was asked to stop) and `abandon`
(the future was destroyed unused). The draft gives each one's effects by which
of the others happened before it, and has whichever comes last call `destroy`.

The model has one child and four threads: the owner of the future, a worker
that may complete the child, a stopper that may request stop on the future's
receiver, and an environment that destroys the future's operation state once
its receiver is completed. The child completes exactly once: in `start`, on
the worker, or inside a stop callback it registered with the state's stop
source. If the scope refuses the association, the child is never started.

| Property | Says |
|---|---|
| `AtMostOnce` | the future's receiver is completed at most once |
| `NoUseAfterDestroy` | the state is not used after it is destroyed |
| `DestroyedAtMostOnce` | `destroy` takes effect at most once |
| `NoFutureUseAfterDestroy` | the future's operation state is not used after it is destroyed |
| `OutlivesChild` | the state, which holds the child, is destroyed only after the child has completed |
| `AbandonedIsSilent` | an abandoned future's receiver is never completed |
| `ResultMatches` | the receiver gets a value only if the child sent one, and stopped only if the child sent it or the future was asked to stop |
| `Finishes` | the state is destroyed exactly once, a started future's receiver is completed, and every call returns |

### How the draft's wording is read

- **Atomicity.** The draft says the four operations behave as atomic
  operations and appear in a single total order. But one can be called from
  inside another: `abandon` and `try-cancel` call `request_stop` on the
  state's stop source, which can run a stop callback in which the child
  completes and calls `complete`. So the model makes each operation's
  *decision* one atomic step and lets its effects follow. "X happened before"
  means X's decision was taken earlier.
- **The first bullet of `complete`.** It says `complete` has no effects if it
  "happens before an invocation of `consume`, `try-set-stopped`, or
  `abandon`". The model reads this as "none of the three has been invoked
  yet", which is the reading an implementation can evaluate. The other
  reading, "one of the three is invoked later", is not modeled; see below.

### Results

`Fixes` is a set of repairs. Each is what stdexec's implementation does.

| Repair | What it changes |
|---|---|
| `"tssKeepsState"` | `try-set-stopped` completes the receiver with stopped and does not call `destroy` |
| `"completeWaits"` | `complete` has no effects unless `consume` or `abandon` was invoked before it |
| `"cancelKeepsAlive"` | `try-cancel` holds a reference to the state for as long as it runs |
| `"abandonStopsFirst"` | `abandon` requests stop before it gives up the state, not after |

| Configuration | `Fixes` | Distinct states | Result |
|---|---|---|---|
| `SpawnFuture.cfg` | none: the draft as written | stops at the first error | `NoUseAfterDestroy` violated |
| `SpawnFutureFixed.cfg` | all four | 24,884 | no error |
| `SpawnFutureTssDestroys.cfg` | all but `"tssKeepsState"` | stops at the first error | `OutlivesChild` violated |
| `SpawnFutureCompleteEager.cfg` | all but `"completeWaits"` | stops at the first error | `NoUseAfterDestroy` violated |
| `SpawnFutureCancelUnguarded.cfg` | all but `"cancelKeepsAlive"` | stops at the first error | `NoUseAfterDestroy` violated |
| `SpawnFutureAbandonStopsLast.cfg` | all but `"abandonStopsFirst"` | stops at the first error | `NoUseAfterDestroy` violated |

So all four repairs are needed, and together they are enough. The failures
are reported as cplusplus/sender-receiver#372. Each one, with the other three
repairs in place:

- **`try-set-stopped` destroys a state whose child is still running.** The
  future is started and registers its receiver. A stop request reaches
  `try-set-stopped`, which completes the receiver with stopped and then, as
  the draft has it, calls `destroy`. The child has not completed, and the
  state holds its operation state. No two operations overlap in this trace.
- **`complete` destroys the state before `consume` runs.** The future's stop
  callback runs between its registration and the call to `consume`, so
  `try-set-stopped` is invoked first and has no effects. The child then
  completes. `complete` is past its first bullet, because `try-set-stopped`
  was invoked, and past its second, because `consume` was not, so it calls
  `destroy`. `consume` then runs on a destroyed state.
- **`try-cancel` outlives the state.** The future is started, and a stop
  request runs `try-cancel`, which calls `request_stop` on the state's stop
  source. The child completes inside its stop callback. `complete` finds the
  registered receiver, completes it and calls `destroy`. `request_stop` is
  still executing on the destroyed stop source, and `try-cancel` goes on to
  call `try-set-stopped` on the destroyed state. This is the hazard of
  cplusplus/sender-receiver#300 again.
- **`abandon` outlives the state.** `abandon` finds that `complete` has not
  been invoked and calls `request_stop`. The child completes, on another
  thread or inside its stop callback, and `complete` calls `destroy` because
  the future is abandoned. `request_stop` then runs on a destroyed stop
  source. A separate probe confirmed that this happens on one thread, with
  the worker never running, so it does not depend on how atomicity is read.

Under the other reading of `complete`'s first bullet, the second failure
does not occur, but a different one would: `consume`, then `complete`, then a
`try-set-stopped` from a stop callback that was already running. `complete`
would have no effects, and the receiver would never be completed. That is
reasoning from the text. The model does not check it.

Not modeled: the values and errors themselves, the allocator, the scope's
association beyond whether it succeeded, and more than one stop request.

## `CountingScope.tla`: the counting scopes

`simple_counting_scope` and `counting_scope` ([exec.counting.scopes]) count
associations. An operation holds its association for as long as it exists. A
join operation completes when the count is zero, and the scope can then be
destroyed.

The draft says `close`, *`try-associate`*, *`disassociate`* and
*`start-join-sender`* behave as atomic operations, so each is one step in the
model. The exception is the tail of *`disassociate`*: after it moves the scope
to *joined* it calls `complete()` on each registered join operation, and
those calls are separate steps.

The threads are an owner, the associated operations ("works"), a second
joiner and a scheduler. The owner associates works, may close the scope, may
request stop, and starts a join whose continuation may destroy the scope. A
work may associate another work, close the scope, and (for `counting_scope`)
register a stop callback or request stop, before it completes and releases
its association. A join's `complete()` completes its receiver inline or
through the scheduler. Every call is one a correct program can make: the
caller holds an association, or calls before the owner's join has completed.

| Property | Says |
|---|---|
| `CountMatches` | the count is the number of associations held |
| `StateMatches` | only the open, closed and joining states have associations; join operations are registered only while joining |
| `ExpectsHold` | *`disassociate`* is only called with a positive count |
| `AtMostOnce` | a join receiver is completed at most once |
| `JoinMeansDone` | when a join receiver is completed, no association is held, so every associated operation has been destroyed |
| `JoinedIsFinal` | once a join receiver is completed the scope is *joined* and no association is made afterwards |
| `CloseIsFinal` | after `close` returns, *`try-associate`* never makes an association |
| `NoTerminate` | the destructor does not call `terminate` when the scope is destroyed after a join |
| `NoUseAfterDestroy` | the scope is not used after it is destroyed |
| `MatchesMembers` | the scope's state only changes in the ways listed under "The overview paragraph" below |
| `Finishes` | every started join completes, every associated work finishes, and every call returns |

### Results

All use one extra joiner and `max_associations` of two, so with three works
*`try-associate`* is refused at the limit.

| Configuration | What it is | Distinct states | Result |
|---|---|---|---|
| `SimpleCountingScope.cfg` | `simple_counting_scope`, three works | 1,556,790 | no error |
| `CountingScope.cfg` | `counting_scope`, three works; `Finishes` not checked | 43,666,110 | no error |
| `CountingScopeLive.cfg` | `counting_scope`, two works, with `Finishes` | 2,180,848 | no error |
| `CountingScopeOverview.cfg` | checks the state changes against the overview paragraph | stops at the first error | `MatchesOverview` violated |
| `CountingScopeTouchAfterJoined.cfg` | *`disassociate`* uses the scope again after moving it to *joined* | stops at the first error | `NoUseAfterDestroy` violated |
| `CountingScopeOutsideStop.cfg` | `request_stop` from a caller that holds no association, while a join is pending | stops at the first error | `NoNestedUseAfterDestroy` violated |
| `CountingScopeOutsideStopDestructor.cfg` | the same, with a stop source whose destructor cooperates | 64,943,886 | no error |

So the scopes as specified do what they are for. The three failures:

### The overview paragraph

[exec.counting.scopes.general]/1 lists the scope's state changes. The
members' specifications make a different set, because *`start-join-sender`*
moves the scope straight to *joined* whenever the count is zero.

| State change | Overview | Members |
|---|---|---|
| *unused* to *open-and-joining* (join started) | listed | never happens |
| *unused-and-closed* to *closed-and-joining* (join started) | listed | never happens |
| *unused* to *joined* | not listed | happens |
| *open* to *joined* | not listed | happens |
| *closed* to *joined* | not listed | happens |
| *unused-and-closed* to *joined* | not listed | happens |

The other eight changes the overview lists all happen. A separate probe of
each of the fourteen changes, in a smaller instance, gave the "happens" and
"never happens" entries.

### *`disassociate`* must not use the scope after it reaches *joined*

The draft's note says that calling `complete()` can destroy the scope. The
scope can also be destroyed before the first `complete()` call. One join
operation is registered. The last work's *`disassociate`* moves the scope to
*joined*. Before it calls `complete()`, a second join is started on another
thread. It finds the count zero, completes inline, and its continuation
destroys the scope. So the move to *joined* and the taking of the registered
join operations have to be one atomic step. With `TouchAfterJoined` they are
not, and the scope is used after it is destroyed.

stdexec's implementation has this window. `__disassociate` publishes the
*joined* state with a compare-exchange on `__bits_` and then takes the list
with an exchange on `__registered_join_ops_`, a second member of the scope.
A stress test with two join operations on one heap-allocated scope
reproduces it under AddressSanitizer: a heap-use-after-free in
`__dequeue_registered_join_operations`.

### `counting_scope::request_stop` from outside any association

`request_stop` is `s_source.request_stop()`. If the caller holds no
association and a join is pending, the last work can complete inside its
stop callback, the join can complete inline, and its continuation can
destroy the scope while `request_stop` is still executing on the scope's
stop source. This is the hazard of cplusplus/sender-receiver#300 with user
code as the caller. A stop source whose destructor cooperates with an
executing `request_stop` removes it. A caller that holds an association is
safe either way, because the count cannot reach zero during the call.

`NoNestedUseAfterDestroy` only counts a use on the thread that destroyed the
scope. A use that merely races with destruction on another thread is the
program's error, and the `NoRacingUse` constraint leaves those behaviors
out.

Not modeled: `associate`, `spawn` and `spawn_future` themselves, the join
operation's error and stopped completions when its scheduler fails, and
tokens used by code that holds no association.

## `RunLoop.tla`: `run_loop`

A `run_loop` ([exec.run.loop]) has a first-in-first-out queue of work and a
state: *starting*, *running*, *finishing* or *finished*. `run()` executes
work on the calling thread until the queue is empty and `finish()` has been
called.

The draft says *`pop-front`*, *`push-back`* and `finish` execute atomically,
so each is one step. The threads are a runner, which calls `run()` and
destroys the `run_loop` when it returns; three operations, each of which may
be started (*`push-back`*) and is then completed by the runner; and a
finisher. `finish()` is called exactly once, by the finisher thread at any
time or on the runner by the completion of one of the operations. That is
how `sync_wait` uses a `run_loop`.

| Property | Says |
|---|---|
| `AtMostOnce` | an operation is completed at most once |
| `Fifo` | work is executed in the order it was pushed |
| `ExpectsHold` | `run()` and `finish()` are only called in the states their preconditions allow |
| `NoTerminate` | the destructor does not call `terminate` |
| `NoUseAfterDestroy` | the `run_loop` is not used after it is destroyed |
| `StateOrder` | the state only moves forward |
| `Completes` | `run()` returns, and every operation that was started has completed |

These results are from TLC version 2026.12.16.

| Configuration | What it is | Distinct states | Result |
|---|---|---|---|
| `RunLoop.cfg` | `run()` tests and sets the state in one step; no operation is started after `finish()` | 11,724 | no error |
| `RunLoopSplitStart.cfg` | `run()` reads the state, then sets it | stops at the first error | `StateOrder` violated |
| `RunLoopLatePush.cfg` | operations may be started after `finish()` | stops at the first error | `NoTerminate` violated |
| `RunLoopTouchAfterPublish.cfg` | *`push-back`* and `finish` use the `run_loop` after their effect is visible | stops at the first error | `NoUseAfterDestroy` violated |

The three failures:

- **`run()` can lose a `finish()`.** `run()` begins "if the state is
  *starting*, sets the state to *running*". The draft does not list that
  among the operations that execute atomically. If it is not, `run()` can
  read *starting*, `finish()` can then set *finishing*, and `run()` can
  overwrite it with *running*. The call to `finish()` is lost and `run()`
  never returns; without `StateOrder`, the same configuration violates
  `Completes`. `sync_wait` makes exactly these two calls on two threads when
  its sender completes on another thread. Reported as
  cplusplus/sender-receiver#374.
- **Work started after the loop has finished is stranded.** A schedule
  operation started after *`pop-front`* has returned null is never
  completed, and the destructor calls `terminate` because the count is not
  zero. The draft says a scheduler stays valid for the lifetime of the
  `run_loop`, and nothing says when scheduling has to stop.
- **Nothing may use the `run_loop` after publishing to it.** Once an item is
  in the queue or the state is *finishing*, the runner can finish `run()`
  and destroy the `run_loop`. An implementation that then wakes the runner
  through a member of the `run_loop` uses it after it is destroyed. The
  draft's "execute atomically" covers this; the configuration shows why it
  matters.

Not modeled: stop tokens (`execute()` completes with a value or stopped,
which makes no difference here), more than one call to `run()` or
`finish()`, and the scheduler and sender types.

## `Task.tla`: completion and cancellation of `task`

A `task` is connected and started. Its coroutine finishes at once, or awaits
one child sender and then finishes. The model covers how a stop request on
the receiver's token reaches the child, on which thread the coroutine is
resumed (inline, or through the start scheduler as `affine` arranges), and
the order in which the coroutine frame, the stop source and the operation
state are destroyed.

Results are from TLC version 2026.12.16. The configurations turn deadlock
checking off: a child that waits forever for a stop request that never comes
is a legitimate end state.

### How the draft's wording is read

`[task.state]` gives no algorithm for the stop token. When the receiver's
token has another type than the task's, *`get-stop-token`* initializes the
state's `source` member "such that" its `stop_requested()` and
`stop_possible()` return what the receiver's token returns. The model has a
constant for each choice an implementation has to make:

- `Bridge` is `"sameToken"` (no source is needed), `"snapshot"` (the literal
  reading: the source gets the receiver's stop state as it is at that moment)
  or `"callback"` (a stop callback on the receiver's token calls
  `request_stop` on the source).
- `SourceIn` is `"state"`, as in the draft, or `"frame"`, as in stdexec,
  which keeps the source in the promise.
- `ResetFirst` says whether the callback is deregistered before the frame is
  destroyed, as in stdexec, or is destroyed with the state.
- `SyncDestructor` says whether the source's destructor cooperates with a
  `request_stop` that is executing (see `WhenAll.tla`).
- `NullsHandle` says whether a completion clears the state's handle.

### Properties

- `AtMostOnce`: the receiver is completed at most once.
- `FrameOnce`: the coroutine frame is destroyed at most once.
- `NoUseAfterDestroy`: nothing is used after it is destroyed.
- `StoppedMeansStopped`: a child that completes with stopped stops the task.
- `Finishes`, `Completes`: if the child completes by itself or a stop is
  requested, the receiver is completed and every thread returns.

### Results

| Configuration | Design | Result | Distinct states |
|---|---|---|---|
| `Task.cfg` | the draft, same token type | `FrameOnce` violated | stops at first error |
| `TaskSameToken.cfg` | the same, handle cleared | no error | 401,813 |
| `TaskSnapshot.cfg` | literal reading of *`get-stop-token`* | `Finishes`, `Completes` violated | stops at first error |
| `TaskCallback.cfg` | callback, source and callback in the state | `NoUseAfterDestroy` violated | stops at first error |
| `TaskCallbackHop.cfg` | the same, never the inline scheduler | no error | 198,149 |
| `TaskCallbackDestructor.cfg` | the same, cooperating destructor | no error | 408,959 |
| `TaskStdexec.cfg` | stdexec: source in the frame, reset first, cooperating destructor | no error | 345,799 |
| `TaskStdexecPlainSource.cfg` | stdexec with a source that does not cooperate | `NoUseAfterDestroy` violated | stops at first error |
| `TaskResetLate.cfg` | source in the frame, callback not reset first | `NoUseAfterDestroy` violated | stops at first error |

What they show:

- **The frame is destroyed twice.** Every completion in `[task.promise]`
  (`final_suspend`, `yield_value`, `unhandled_stopped`) destroys the
  coroutine "using `st.handle.destroy()`", which leaves `st.handle` set.
  The state's destructor then does `if (handle) handle.destroy()`. This
  needs no concurrency: it happens on every completed task. Reported as
  cplusplus/sender-receiver#375.
- **Read literally, later stop requests never reach the child.** A source
  that only copies the receiver's stop state when it is initialized leaves
  a child that waits for a stop request waiting forever. This and the
  next point are reported as cplusplus/sender-receiver#376.
- **A callback bridge has the #300 hazard.** With the inline scheduler, a
  stop request runs the bridge callback, which calls `request_stop` on the
  source, which runs the child's stop callback, in which the child
  completes, the coroutine is resumed and finishes, and the state and its
  source are destroyed. `request_stop` is still executing on that source.
  Through any other scheduler it is safe: the thread that destroys the
  callback waits for it to return.
- **stdexec depends on its own `inplace_stop_source`.** Its design passes
  because the destructor cooperates. With a `stop_source_type` from the
  task's environment that does not, the same trace fails.
- **The callback has to go before the source.** If the source is in the
  frame and the callback outlives the frame, a later stop request calls
  `request_stop` on a destroyed source.

Not modeled: more than one `co_await`, nested tasks and symmetric transfer,
the allocator, `stop_possible`, and the lazy initialization of `source` in
*`get-stop-token`*, which is an unsynchronized write from a `const` query.

## `Associate.tla`: `associate` and `spawn`

Both tie an operation to an async scope through an association. The model
follows the exposition-only code: *`associate-data`* with its constructors,
destructor and `release`, the `op_state` of `associate`, and *`spawn-state`*
with `run` and `complete`. The scope is reduced to a count of associations;
`CountingScope.tla` has the scope itself.

In `associate` mode the user makes an associate-sender, may copy it, may
connect it as an rvalue or as an lvalue, may start the operation, and
destroys everything. In `spawn` mode the user calls `spawn`. Copying a
sender and connecting one may throw. Meanwhile the scope may be closed, and
its owner joins it and then destroys the resources the scope protects.

Results are from TLC version 2026.12.16. The configurations turn deadlock
checking off.

### Properties

- `CountMatches`: every association that has not been released has exactly
  one owner. With `Balanced`, each is released exactly once on every path.
- `SendersMatch`: every wrapped sender that exists has exactly one owner.
- `AtMostOnce`: the receiver is completed at most once.
- `JoinedMeansIdle`: once the scope is joined, no operation that was started
  still exists.
- `NoUseAfterDestroy`: nothing uses the protected resources, or the
  *`spawn-state`*, after it is destroyed.
- `Balanced`: in the end no association, sender, operation or allocation is
  left.
- `Finishes`: every thread returns; in particular the join completes.

### Results

| Configuration | Result | Distinct states |
|---|---|---|
| `Associate.cfg` | no error | 2,294 |
| `AssociateReleaseFirst.cfg` | `JoinedMeansIdle` violated | stops at first error |
| `AssociateDestroyAfterJoin.cfg` | `Finishes` violated | 1,692 |
| `Spawn.cfg` | no error | 344 |
| `SpawnReleaseFirst.cfg` | `JoinedMeansIdle` violated | stops at first error |

What they show:

- **Both are sound as specified.** Associations and senders are accounted
  for on every path, including a closed scope, copies, and exceptions from
  copying and connecting.
- **The order of destruction is necessary.** `op_state` destroys the child
  operation before its `assoc` member, and *`complete`* moves the
  association into a local that outlives the *`spawn-state`*. With the
  order reversed, the scope is joined while a started operation still
  exists.
- **An associate operation holds its association until it is destroyed,
  not until it completes.** If the operation state is destroyed only after
  the join completes, neither happens. `when_all(associate(sndr, token),
  scope.join())` has that shape, because `when_all` keeps its children's
  operation states until it is destroyed itself.

Not modeled: the allocator of `spawn`, `wrap`, an exception from
`try_associate`, and a sender or an operation that uses the protected
resources without having been started. `spawn` connects the sender before
it calls `try_associate`, so an operation state can exist with no
association; the model takes that to be harmless.

## `ParallelScheduler.tla`: the `bulk` replacement and its backend

*`parallel-scheduler-domain`* replaces `bulk_chunked` with a sender that,
once its child has completed with values, calls
`b.schedule_bulk_chunked(n, r, s)` (`[exec.par.scheduler]`/11). `r` is a
proxy for the receiver and `s` is storage the backend may use. The backend
calls `r.execute(b, e)` on its own threads, and then exactly one of
`r.set_value()`, `r.set_error(e)` and `r.set_stopped()`.

The model has one such operation and a backend that does anything
`[exec.parschedrepl.psb]` allows: a chunk is executed at most once,
`set_value` is called only after every chunk was executed, `set_error` and
`set_stopped` may be called at any time, and every call to `execute`
happens before the completion call. The threads are the backend's workers.

The operation state holds the child's values, the proxy and the storage,
and the receiver destroys it when it is completed. The *Preconditions* of
`schedule_bulk_chunked` allow that: the proxy, the storage and the backend
need only last until the completion call begins. The backend keeps its
record of the chunks in the storage.

### Properties

- `NoUseAfterDestroy`: nothing is used after it is destroyed.
- `AtMostOnce`, `Finishes`: the receiver is completed exactly once.
- `ExecutedAtMostOnce`: `f` is called at most once for each chunk.
- `ValueMeansAll`: a value completion means `f` was called for every chunk
  and did not throw.
- `NoTerminate`: no exception leaves a `noexcept` function.

### Results

Two workers and two chunks. Results are from TLC version 2026.12.16.

| Configuration | Result | Distinct states |
|---|---|---|
| `ParallelScheduler.cfg` | no error | 491 |
| `ParallelSchedulerThrows.cfg` | `NoTerminate` violated | stops at first error |
| `ParallelSchedulerCapture.cfg` | no error | 1,773 |
| `ParallelSchedulerUnordered.cfg` | `NoUseAfterDestroy` violated | stops at first error |
| `ParallelSchedulerDropLastRef.cfg` | `NoUseAfterDestroy` violated | stops at first error |

The two configurations without an error were also run with three workers
and three chunks (9,763 and 84,325 distinct states).

What they show:

- **The contract is enough when `f` does not throw.** With a backend that
  keeps to `[exec.parschedrepl.psb]`, `f` runs only while the operation
  state exists, the receiver is completed once, and a value completion
  means every chunk ran.
- **An exception from `f` leaves a `noexcept` function.** `execute` is
  `noexcept`, and `[exec.par.scheduler]`/11 gives it the effects of
  `f(i, j, args...)`. `[exec.bulk]`/9 says an exception from `f` is
  reported with `set_error`.
- **Catching it in the proxy works** (`Capture`), as stdexec does:
  `execute` keeps the first exception, with an atomic flag to decide which
  is first, and `set_value` on the proxy completes the receiver with
  `set_error`. The plain write and read of the exception do not race,
  because every `execute` happens before the completion call.
- **That ordering is necessary** (`Unordered`). Without it the backend
  touches the storage after the receiver has destroyed it.
- **A backend can be destroyed inside its own completion call**
  (`DropLastRef`). The backend need only last until the completion call
  begins. If the receiver drops the last `shared_ptr` to it there, its
  destructor runs on the worker that made the call, and that worker then
  returns into a destroyed object. A backend that the replacement function
  also keeps alive is not affected.

Not modeled: `schedule` and `schedule_bulk_unchunked`, which have the same
shape; chunks of more than one index; `try_query` and the stop token; how a
real backend would wait for its workers.

## `TaskScheduler.tla`: the operation state of `task_scheduler`'s backend

`task_scheduler` reaches the scheduler it wraps through *`backend-for`*,
which implements the backend interface above. Its `schedule(r, s)`
"constructs an operation state `os` with
`connect(schedule(sched_), WRAP-RCVR(r))` and calls `start(os)`"
(`[exec.task.scheduler]`/10). The draft does not say where `os` lives or
when it is destroyed, and *`WRAP-RCVR`*`(r)` is specified only to forward
completions to `r`. The model has a constant for each choice:

- `OsIn` is `"local"` (a variable of `schedule`, destroyed when it
  returns), `"storage"` (the preallocated storage `s`) or `"heap"`.
- `Destroy` says when *`WRAP-RCVR`*`(r)` destroys `os`: `"never"`,
  `"before"` it calls the completion function of `r`, or `"after"`.
- `MayInline` and `MayQueue` say whether the wrapped scheduler can complete
  inside `start`, as `inline_scheduler` does, or on another thread.

The interface promises that `r` and `s` are valid until a completion
function of `r` is called. That call completes the receiver of the
`task_scheduler`'s own operation, which holds the proxy and the storage and
may then be destroyed.

### Properties

- `NoUseAfterDestroy`: nothing is used after it is destroyed, and `os` is
  not destroyed before its operation completes.
- `AtMostOnce`, `Finishes`: the proxy is completed exactly once.
- `OsDestroyed`: the destructor of `os` runs.

### Results

| Configuration | `os` | Destroyed | Result | Distinct states |
|---|---|---|---|---|
| `TaskScheduler.cfg` | in the storage | before forwarding | no error | 50 |
| `TaskSchedulerLocal.cfg` | local | when `schedule` returns | `NoUseAfterDestroy` violated | stops at first error |
| `TaskSchedulerLocalInline.cfg` | local, scheduler always inline | when `schedule` returns | no error | 28 |
| `TaskSchedulerNever.cfg` | in the storage | never | `OsDestroyed` violated | 50 |
| `TaskSchedulerAfter.cfg` | in the storage | after forwarding | `NoUseAfterDestroy` violated | stops at first error |
| `TaskSchedulerHeap.cfg` | on the heap | before forwarding | no error | 50 |
| `TaskSchedulerHeapAfter.cfg` | on the heap | after forwarding | no error | 50 |

What they show:

- **`os` cannot be a local variable**, unless the wrapped scheduler always
  completes inside `start`. Otherwise `schedule` returns, and destroys
  `os`, before the operation has completed.
- **In the storage, `os` has to be destroyed before the completion is
  forwarded.** The storage stops being valid when the completion function
  of `r` is called. Destroyed afterwards, `os` is in memory that the
  receiver may already have released; never destroyed, its destructor does
  not run.
- **So *`WRAP-RCVR`*`(r)` has to do more than forward.** Its completion
  functions destroy `os`, from inside the completion call that `os` itself
  made, and only then call `r`. That is allowed: an operation state may be
  destroyed once it has called a completion function.

Not checked by the model: whether `os` fits. The interface does not say how
large `s` is, and `os` is the operation state of an arbitrary scheduler, or
of `bulk` over it. The intended design puts `os` in `s` if it fits and
allocates it with the scheduler's allocator otherwise
(`[exec.task.scheduler]`/5): the `"storage"` and `"heap"` rows, each with
`os` destroyed before the completion is forwarded. Reported as
cplusplus/sender-receiver#392.

Not modeled: `schedule_bulk_chunked` and `schedule_bulk_unchunked`, whose
`os` has the same lifetime; the stop token; the proxies that the
`task_scheduler` side creates, which are those of `ParallelScheduler.tla`.

## `StopWhen.tla`: the stop token of *`stop-when`*

The exposition-only *`stop-when`*`(sndr, token)` (`[exec.stop.when]`) gives
`sndr` a stop token that is stopped when `token` or the receiver's token,
`rtoken`, is. `counting_scope`'s `wrap` and `spawn_future` use it. The draft
describes the token, *`stoken-t`*, by what it does: `stop_requested()` is
true if it is for either token, and a callback registered with it is invoked
when a callback registered with `token` or with `rtoken` would be, at most
once. It also has to model `stoppable_token`.

Such a token has no stop state of its own. The model is of the one way to
build it without one: a fused callback object holds the function, one stop
callback for each underlying token, and an atomic state. The two underlying
stop states follow `StopToken.tla`. Threads call `request_stop` on either
state and construct and destroy fused callbacks, from their top level or from
inside a callback's function. This module is written in TLA+ directly, as
`StopToken.tla` is.

| Property | Says |
|---|---|
| `AtMostOnce` | the function of a fused callback is called at most once |
| `InvokedOnlyAfterStop` | it is called only if stop was requested on an underlying state |
| `NoLostCallback` | after a stop request, a fused callback within its lifetime has been called or still has its callback for that state pending |
| `NotDestroyedInConstructor` | a fused callback is not destroyed while its constructor is executing |
| `QuietAfterDestroy` | once the destructor has returned, nothing of the callback is registered or running, except on the thread that destroyed it |
| `Serial` | the functions of two callbacks that were registered before any stop request do not execute at the same time on different threads |
| `NoCallAfterDestroy` | a function is never called after the destructor has returned |
| `Termination` | every operation returns; no destructor waits forever |

These results are from TLC version 2026.12.16.

| Configuration | What it is | Distinct states | Result |
|---|---|---|---|
| `StopWhen.cfg` | two tokens; the constructor calls the function itself if an underlying callback ran first | 570,834 | no error |
| `StopWhenNoFlag.cfg` | each underlying callback calls the function | stops at the first error | `AtMostOnce` violated |
| `StopWhenPair.cfg` | each underlying callback tests and sets a flag, and the one that set it calls the function | stops at the first error | `NotDestroyedInConstructor` violated |
| `StopWhenSerial.cfg` | as `StopWhen.cfg`, with `Serial` | stops at the first error | `Serial` violated |
| `StopWhenCross.cfg` | as `StopWhen.cfg`; a function may destroy another callback | 638,514 | `Termination` violated |
| `StopWhenOne.cfg` | one token: the control. A function may destroy another callback; `Serial` is checked | 7,540 | no error |

What the failures say:

- **A flag is not enough.** With `token` and `rtoken` stopped on two
  threads, both underlying callbacks run, so "at most once" needs an atomic
  test. But the fused constructor registers with `token` and then with
  `rtoken`. A stop request on `token` in between calls the function on
  another thread, and a function may destroy its own callback object: that
  is how an operation that completes with stopped behaves. The constructor
  is then still building the second callback in an object that is gone. With
  one stop state, registration is the constructor's last act, so a careful
  caller is safe; here the window is inside the constructor and no caller
  can close it.
- **Deferring closes it.** In `StopWhen.cfg` an underlying callback that
  runs before the constructor has finished only records that it ran, and the
  constructor then calls the function itself. That is what a single stop
  state does for a callback registered after the stop request.
- **Callbacks of one fused token can run at the same time.** One stop state
  executes its registered callbacks on the thread that made the request. A
  fused token has two such threads. `Serial` holds in the control and fails
  with two tokens.
- **So two functions can wait for each other.** If each destroys the other's
  callback object, each destructor waits for a function that is executing on
  another thread, as `[stoptoken.concepts]` requires, and neither returns.
  With one stop state the two functions execute on one thread and no
  destructor waits. The draft does not say that callbacks of one token are
  not executed concurrently, so this is a difference a user of *`stoken-t`*
  can observe, not a violation of the concept as written.

Not modeled: `stop_possible` and disengaged tokens, more than one call to
`request_stop` on a stop state, and the sender and operation state that
*`stop-when`* produces.

## `ConnectAwaitable.tla`: the operation state of an awaitable

`connect` makes an operation state for an awaitable that is not otherwise a
sender (`[exec.connect]`/3-5). The exposition-only *`operation-state-task`*
owns a coroutine, *`connect-awaitable`*. `start()` resumes it; it awaits the
awaitable and completes the receiver with a value, with an error if awaiting
threw, or, through the promise's `unhandled_stopped`, with stopped. The
destructor of the operation state destroys the coroutine.

The receiver may destroy the operation state inside the completion call or
leave that to its owner. The awaitable is any conforming one: it is ready,
or it throws, or it suspends the coroutine and then either reports stopped
at once or hands the handle to another thread, which resumes the coroutine
or reports stopped while `start()` may still be returning. The operation
state may also be destroyed without being started.

| Property | Says |
|---|---|
| `AtMostOnce` | the receiver is completed at most once |
| `NoCompletionUnlessStarted` | an operation state that was not started does not complete its receiver |
| `NoUseAfterDestroy` | nothing in the coroutine frame is used after the frame is destroyed |
| `DestroyedWhileSuspended` | the coroutine is destroyed only while it is suspended |
| `ResumedWhileSuspended` | it is resumed only while it is suspended |
| `DestroyedOnce` | it is destroyed at most once |
| `Finishes` | the receiver is completed if the operation was started, the coroutine is destroyed, and every call returns |

These results are from TLC version 2026.12.16.

| Configuration | What it is | Distinct states | Result |
|---|---|---|---|
| `ConnectAwaitable.cfg` | the draft: completion functions are called from `await_suspend` of *`suspend-complete`* | 153 | no error |
| `ConnectAwaitableBody.cfg` | completion functions are called from the body of the coroutine | stops at the first error | `DestroyedWhileSuspended` violated |
| `ConnectAwaitableTouches.cfg` | the awaitable's `await_suspend` uses its awaiter after handing the handle to another thread | stops at the first error | `NoUseAfterDestroy` violated |

The draft's code passes. The two failures show what it depends on:

- **Why *`suspend-complete`* exists.** A receiver may destroy the operation
  state, and with it the coroutine, during the completion call. A coroutine
  can only be destroyed while it is suspended, so the completion function is
  called from `await_suspend`, after the coroutine has suspended, and
  `await_resume` is never reached.
- **What it asks of the awaitable.** The awaiter is in the coroutine frame.
  Once `await_suspend` has made the handle available to another thread, the
  coroutine can be resumed, complete the receiver and be destroyed before
  `await_suspend` returns. That is the usual rule for awaitables, and
  `[exec.connect]` adds nothing to it.

Not modeled: allocation of the coroutine frame
(cplusplus/sender-receiver#268), and `await_suspend` returning a `bool` or a
handle, which resume the coroutine on the same thread.
