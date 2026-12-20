# Lean model of `std::execution`

A machine-checked model of the protocols and algebra of C++26
`std::execution` (https://eel.is/c++draft/exec). The definitions paraphrase
the specification; each file cites the stable names (e.g. `[exec.opstate]`) it
models. Core Lean 4 only, no Mathlib.

## Build

    cd formal/lean
    lake build

The `CI (formal models)` workflow runs `lake build --wfail` whenever
something under `formal/` changes, so a warning, including the one for a
`sorry`, fails the build.

## Layout

- `StdExec/OperationState.lean` — the operation-state protocol: no completion
  unless `start` was called; exactly one completion once it was.
- `StdExec/Then.lean` — `then` as a transformation of the child's trace;
  preservation of the protocol; `then` fusion.
- `StdExec/Signatures.lean` — completion signatures as completion shapes; the
  signature *sets* (unique elements) and their algebra up to
  set-equivalence; gather helpers; `Allowed`,
  which ties a signature set to an operation-state behavior.
- `StdExec/Sender.lean` — `get_completion_signatures` and its lookup order;
  `sender_in` and `dependent_sender`; the with/without-environment rule; the
  requirements on senders that the draft states or relies on.
- `StdExec/Env.lean` — environments as partial maps from queries to values;
  `prop`, `env<...>`, `JOIN-ENV` and `FWD-ENV` with their algebra; the three
  shapes of invoking a query object (required, defaulted, fallback);
  environment *types*, their shapes, and equivalence of environment types.
- `StdExec/Domain.lean` — domain types, `common_type` on them (including
  user-defined common types between tags), and `COMMON-DOMAIN`; nothing
  appears from nowhere and nothing is lost; the type it produces depends on
  argument order; what a common type of two domains means (sound dispatch).
- `StdExec/SchedQueries.lean` — `RECURSE-QUERY`, `get_completion_scheduler`,
  `get_completion_domain`, `get_scheduler`, `get_start_scheduler`,
  `get_domain`, `HIDE-SCHED`, the requirements on schedulers, what
  `inline_scheduler` answers, and the rules on where completions happen.
  This module follows the proposed resolutions of
  cplusplus/sender-receiver#365, #366, #367 and #391, not the draft's
  current wording; its docstring lists the six differences.
- `StdExec/Transform.lean` — `transform_sender`: its two passes and
  `transform-recurse`; `default_domain` and `indeterminate_domain`; dispatch
  on a domain that covers the actual one is sound; the start pass is final,
  so `transform_sender` is not idempotent; termination as a stated
  requirement, with a sufficient condition.
- `StdExec/Where.lean` — the vocabulary for where completions happen (sites,
  places) and the tables of `schedule`, `then`, `continues_on` and
  `starts_on`: their completion signatures, the sites of their completions,
  and the completion schedulers and domains they advertise, with the proof
  that what is advertised is true of what happens. The senders themselves
  are in `Let.lean` and later.
- `StdExec/Let.lean` — `let_value`, `let_error` and `let_stopped`: the
  environment (`let-env`) given to the sender the function returns, and
  whether it is true of where that sender is started. It is whenever the
  predecessor has a completion scheduler or a completion domain for the
  tag, so `starts_on` is always sound. When it has neither, the environment
  is true only if `get_domain` of an environment that says nothing is
  ill-formed. The draft's `default_domain` fallback stays, so this is a
  known limitation, recorded in cplusplus/sender-receiver#378.
  Assumes the resolutions of cplusplus/sender-receiver#365, #377, #378 and
  #379.
- `StdExec/Dispatch.lean` — domain dispatch end to end: `transform_sender`
  over the senders of `Let.lean`. Each pass dispatches soundly if the domain
  it dispatches on covers the domain of the resource the work is done on.
  The start pass does when the environment is true. The set-value pass does
  for `then`, the `let` algorithms, `upon_error`, `upon_stopped`,
  `starts_on` and `continues_on`; for all but `then` the domain it uses is
  not the value completion domain. Also assumes the resolutions of
  cplusplus/sender-receiver#368 and #380.
- `StdExec/Transfer.lean` — `continues_on` with the schedule-sender as a
  parameter, so that where a scheduling failure is delivered is not fixed.
  If the schedule-sender says in which domain that is, `continues_on` has a
  true error completion domain. The schedule operation is given an
  environment that says nothing about where it is started, so
  `continues_on(sndr, inline_scheduler())` advertises no completion
  scheduler. Assumes the resolutions of cplusplus/sender-receiver#377 and
  #378, the latter as extended to `continues_on` in a comment there.
- `StdExec/On.lean` — both forms of `on`, as `on.transform_sender` lowers
  them. `on(sch, sndr)` comes back to where it was started if its
  environment is true; with no start scheduler in its environment, as
  inside a `let` whose predecessor has no completion scheduler, it is
  ill-formed. `on(sndr, sch, closure)` comes back to where `sndr` completes
  with a value, also when `sndr` completed with an error somewhere else.
  Customizations of both forms are looked up in `sch`'s domain, where the
  work is done. Also assumes the resolutions of
  cplusplus/sender-receiver#355 and #382.
- `StdExec/WhenAll.lean` — `when_all`, which completes inside the completion
  of whichever child arrives last. Its completion signatures; the sites it
  completes on. Joining the children's completion domains tag by tag is
  right for `set_value` and false for `set_error` and `set_stopped`: an
  error from one child can be delivered where another completed with a
  value. Joining every tag that can occur in a run with that outcome is
  true. The `set_value` completion domain covers where the values are
  combined, so the drafted dispatch key is sound for that work.
- `StdExec/Bulk.lean` — `bulk` over a scheduler whose domain replaces
  `bulk_chunked`, as `parallel_scheduler`'s does. `transform_sender` picks
  the replacement, in two steps, exactly when the child's `set_value`
  completion domain is that domain. The replacement needs a scheduler for
  its backend, and the draft does not say which: with the child's completion
  scheduler it is sound, and
  `when_all(schedule(p1), schedule(p2)) | bulk(...)` has the domain and no
  completion scheduler. Assumes the resolutions of
  cplusplus/sender-receiver#365, #378 and #379.
- `StdExec/Affine.lean` — `affine`, and the scheduler affinity of `task`.
  With an infallible schedule-sender, `affine(sndr)` completes on its start
  scheduler. A task that takes its scheduler from a true environment, and
  awaits through `affine`, never leaves the site it is started on, and what
  it advertises is true. Two things that rests on: the schedule-sender must
  be infallible when it cannot be stopped, which *infallible-scheduler* does
  not test (cplusplus/sender-receiver#385); and a task that constructs its
  own scheduler gives its body a false environment until the first transfer
  (#386). Assumes the resolutions of
  cplusplus/sender-receiver#365 and #378.
- `StdExec/Stop.lean` — stop tokens. Whether stop can be requested is part
  of the environment (`StartEnv.stop`), and every environment an adaptor
  makes is derived from the one it is given, so the token is forwarded
  unless the adaptor replaces it, as `unstoppable`, `task` and `when_all`
  do. States *infallible-scheduler* as drafted and the test proposed in
  cplusplus/sender-receiver#385. With the test, `affine` and `task` keep
  their affinity whatever the stop token. The two agree on schedulers
  specified as `run_loop`'s is, and differ on one that can always stop: the
  concept accepts it and `affine` then leaves its scheduler. In a task the
  concept always accepts it, because the promise's environment can always
  be stopped. Assumes the resolutions of cplusplus/sender-receiver#365,
  #369 and #378.
- `StdExec/Coherent.lean` — schedulers and domains agree. An environment
  that names a start scheduler gives that scheduler's domain as
  `get_domain`, and a sender that has a completion scheduler for a tag has
  that scheduler's domain as its completion domain for the tag. Every
  environment an adaptor makes has the first property, and every sender of
  the model has the second in such an environment. The draft requires
  neither: an environment that answers `get_domain` itself, with a domain
  that covers its start scheduler's without being it, is true and not
  coherent, and `just()` connected there reports a scheduler and a
  different domain.
- `StdExec/Lookup.lean` — the modeled senders and environments, run through
  the query lookups of `SchedQueries.lean`. The queries return the senders'
  tables, and `get_domain(env)` is the model's. A sender has to answer
  `get_completion_domain<Tag>` only for the tags it has no completion
  scheduler for, and `schedule(sch)` has to answer one query. The two
  *Mandates* proposed in cplusplus/sender-receiver#387 are exactly
  coherence, so every sender of the model passes them. No sender of the
  model advertises a completion scheduler or domain for a tag it has no
  signature for, and the queries meet `CompletionLaws` over every sender
  that is sound. With the `default_domain` default going to any object that
  has a completion scheduler (cplusplus/sender-receiver#391), a scheduler
  that relies on it agrees with its schedule-sender.
- `StdExec/Program.lean` — `read_env`, `write_env`, `sync_wait`, and sender
  expressions built from the modeled senders. `sync_wait`'s receiver gives a
  true and coherent environment, so the chain of "true if its environment
  is" has a first link: for a program in which no `write_env` writes a start
  scheduler or a domain, everything it advertises under `sync_wait` is true.
  What `read_env` reads in a true environment is true. `write_env` is
  believed: a written start scheduler or domain can be false, and writing
  one without the other can fail the *Mandates* proposed in
  cplusplus/sender-receiver#387. Every such program is also coherent, so it
  passes those *Mandates*; and if `write_env` dropped the receiver's domain
  when a start scheduler is written alone, every program that writes no
  domain would. `sync_wait` is dispatched on where its result is delivered,
  not on where it waits. Programs include `upon_*`, `affine`, a `task` (with
  a scheduler from its environment or with `inline_scheduler`),
  `on(sndr, sch, closure)`, `stopped_as_optional`, `stopped_as_error` and
  the parallel scheduler's `bulk`. `affine` needs no assumption about its
  scheduler to advertise the truth; a `task` needs every scheduler to be
  infallible, which is the *Mandates* of `[exec.affine]`.
- `StdExec/AlgoSigs.lean` — the completion signatures of the algorithms. The
  draft defines them as the completion operations an algorithm's code
  potentially evaluates, guarded by its `check-types`; the module does that
  for `just`, `read_env`, `then`/`upon_*`, `let_*`, `continues_on` and
  `when_all`. The signatures are not uniquely determined (`set_value_t(T)`
  or `set_value_t(T&&)`), though every `check-types` agrees on the two.
  Without an environment the draft gives the signatures of `env<>`, which is
  not a superset of the others: `then` over a sender that stops only when it
  can, and `let_value` over a function that returns a dependent sender,
  break `[exec.getcomplsigs]`/4. Computing them from the children's
  signatures without an environment restores the superset rule, but not its
  value part, which `upon_stopped` breaks. `when_all` with a child that has
  no value completion has the signature `set_value_t()`, and declares its
  value storage in the wrong environment.
- `StdExec/SigTransform.lean` — joins the signatures to `transform_sender`,
  which `connect` and `get_completion_signatures` both apply first. If each
  step keeps the completion operations, the transformation can be ignored,
  which is the case `AlgoSigs.lean` models. With an environment the
  signatures describe the sender transformed twice, which is the operation
  `connect` makes only where `transform_sender` is idempotent. Without an
  environment a lowered algorithm is asked before it is lowered:
  `on(sch, just())` is not a dependent sender and has no signatures. A
  customization that changes the signatures breaks the superset rule.
- `StdExec/LoweredSigs.lean` — the signatures of the remaining algorithms:
  `write_env`, `into_variant`, `bulk_chunked`, `associate`, and those that
  exist only through their lowering (`starts_on`, `on`, `affine`,
  `stopped_as_error`, `stopped_as_optional`, `bulk`), computed from the
  adaptors of `AlgoSigs.lean`; and what `sync_wait` asks. `affine` has the
  problem of `on`: not a dependent sender, and nothing to lower to in
  `env<>`. `stopped_as_optional` evaluates its value completion with a
  prvalue and with an xvalue, which is one signature only by
  `MATCHING-SIG`. `sync_wait` accepts `when_all` over a child with no value
  completion. `into_variant` requires errors to be decay-copyable and only
  forwards them.
- `StdExec/StatedSigs.lean` — the senders whose signatures the draft states
  and whose operation it describes separately: the schedule-senders of
  `run_loop`, `inline_scheduler`, `parallel_scheduler` and `task_scheduler`,
  and `task`; plus the `join` sender of the counting scopes. `run_loop`'s
  `execute` and `task`'s completion name a completion function behind a
  run-time `if` that the stated signatures may lack. A receiver proxy names
  `set_error(rcvr, exception_ptr)` for every receiver, which the
  `task_scheduler` schedule-sender does not advertise. The signatures of
  the `parallel_scheduler` schedule-sender are not stated; with an error
  signature it is, as intended, not an *`infallible-scheduler`*. `join` has
  the problem of `on`.
- `StdExec/BoundarySigs.lean` — signatures across a boundary: the sender
  `spawn_future` returns, an awaitable used as a sender
  (*`connect-awaitable`*), and a sender used as an awaitable
  (*`sender-awaitable`*). The awaitable's stated signatures and its
  operation agree. `spawn_future`'s sender has an error signature exactly
  when the receiver's stop callback can throw, and is not a dependent
  sender. A reference result does not survive *`sender-awaitable`*:
  `co_await` of a `task<T&>` yields `T`.
- `StdExec/EnvlessSigs.lean` — the fix of #395 applied to `continues_on`,
  `when_all` and `starts_on`: without an environment each reports what it
  does with its children's signatures without one. With the fix all three
  preserve the superset rule. As drafted, `continues_on` and `when_all`
  over a `run_loop` schedule-sender break it once #405 is resolved, with
  either answer #405 offers; with the fix both answers work.
- `StdExec/TokenType.lean` — the environment as the type of its stop
  token: which properties of it each sender's signatures read (whether
  stop can be requested; whether a callback's constructor is `noexcept`),
  and what `unstoppable`, `when_all`, `task` and *`stop-when`* show their
  children. Under a fixed token a sender does not depend on its receiver's.
  `spawn_future` catches an exception that `[stoptoken.concepts]` does not
  allow, and the `set_error` in that `catch` is what ties its signatures
  to the token; they can also depend on the exception specification of
  *`stoken-t`*'s callback, which the draft does not give.
- `StdExec/MoreSigs.lean` — the signature rules that were left:
  `into_variant` without an environment, `when_all_with_variant`,
  `bulk_unchunked`, the `spawn_future` call, and the order of
  `as_awaitable`'s alternatives. With the fix of
  cplusplus/sender-receiver#395, `into_variant` preserves the superset rule
  only if the child's variant type is the same in every environment: its
  value is one type computed from all the child's value signatures, so a
  child with fewer of them in some environment gives a different signature
  there. Computing the variant type from the child's signatures without an
  environment, whenever it has them, restores the rule. An awaitable that is
  also a sender is awaited as itself; only what is not an awaiter goes
  through *`sender-awaitable`*. With an environment the fixed
  `continues_on` and `when_all` are the drafted ones. With
  cplusplus/sender-receiver#400 `sync_wait_with_variant` returns `optional`
  of the variant. A `spawn_future` environment that writes a stop token
  does not cut the spawned sender off from the state's stop source.
- `StdExec/InlineSched.lean` — `inline_scheduler` as a scheduler object in
  the lookups of `Lookup.lean`. It meets the inline laws of
  `SchedQueries.lean`: started on an ordinary scheduler it completes on it,
  and its completion domain is `get_domain(env)`: the two columns of
  `Beh.just`.
- `StdExec/Receiver.lean` — receivers as an environment plus the completions
  they accept; `receiver-of`; the receiver an adaptor gives its child.
- `StdExec/Connect.lean` — `connect`, its mandates and `sender-to`; the
  requirement on senders (`Sound`) and the type-safety theorem.

## Roadmap

1. Operation-state protocol (done).
2. Preservation theorems: `then` (done); `let_value`, `when_all`, ...
3. Completion-signature algebra and `get_completion_signatures` (done); the
   signatures of the algorithms, joined to `transform_sender` (done).
4. Environments and queries, including the scheduler and domain queries;
   receivers and `connect` (done).
5. Stop tokens, cancellation and the other concurrent protocols: in TLA+, in
   `../tla`.
6. Domain dispatch: `transform_sender` (done); where adaptors complete and
   what they advertise (done for six senders, the `let` family and
   `when_all`); dispatch end to end (done for `then`, `upon_error`,
   `upon_stopped`, `continues_on`, `let`, `starts_on`, `on`, `when_all` and
   `bulk`); the senders run through the queries of `SchedQueries.lean`
   (done); whole programs under `sync_wait` (done).

## Status

Builds cleanly with Lean v4.37.0 (`lake build`), no `sorry`.
