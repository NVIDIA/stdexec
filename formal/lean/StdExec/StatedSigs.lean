import StdExec.LoweredSigs

/-!
# The senders whose signatures the draft states

`AlgoSigs.lean` and `LoweredSigs.lean` cover the senders made by
*`make-sender`*, whose completion signatures are read off their code
(`[exec.snd.expos]`/47). A few senders are specified the other way round: the
draft states a `completion_signatures` specialization, and separately says
what the operation does. This module compares the two, for

* the schedule-senders of `run_loop` (`[exec.run.loop.types]`/6, /10),
  `inline_scheduler` (`[exec.inline.scheduler]`/2, /4), `parallel_scheduler`
  (`[exec.par.scheduler]`/5, /7) and `task_scheduler`
  (`[exec.task.scheduler]`/13);
* `task` (`[task.members]`/3, `[task.promise]`/3, /5, /8);

and adds the one sender of this group that is made by *`make-sender`* and
reads the environment, the `join` sender of the counting scopes
(`[exec.counting.scopes.general]`/4).

The rule being checked is `[exec.getcomplsigs]`/5: a completion operation
that the operation state causes to be potentially evaluated has a matching
signature (`Covers`). The superset rule of paragraph 4 (`St.Sup`) is checked
for each choice of what such a sender says without an environment, which the
draft leaves open.

## Baseline

The draft as amended by the resolutions already filed: `MATCHING-SIG` with
one signature per class (#394), `affine` a dependent sender (#398 and its
comment), and *`infallible-scheduler`* tested where `affine` schedules
(#385). #351, which removes `set_error_t(exception_ptr)` from `run_loop`, is
already in the draft.

## Results

* `inline_scheduler`: stated signatures and operation agree
  (`inline_corresponds`).
* `run_loop`: `execute` names `set_stopped` behind a run-time `if`, so it is
  potentially evaluated for an unstoppable token too, where the stated
  signatures have no `set_stopped_t()` (`runLoop_not_covers`). With the call
  behind a compile-time test they agree (`runLoopFix_covers`).
* `run_loop` and `task_scheduler` state their signatures "for an environment
  `E`" and say nothing for no environment. Answering as for `env<>` breaks
  the superset rule (`stoppable_env0_not_sup`); answering with both
  signatures keeps it (`stoppable_full_sup`).
* A receiver proxy (`[exec.par.scheduler]`/5) names all three completion
  functions for every receiver. So the `task_scheduler` schedule-sender
  potentially evaluates `set_error(rcvr, exception_ptr)`, which is in neither
  of its stated signature sets (`ts_not_covers`).
* `parallel_scheduler`: no signatures are stated. Any set that covers the
  proxy has an error signature (`covers_proxy_error`), so the scheduler is
  not an *`infallible-scheduler`* (`not_infallible_of_covers_proxy`). That
  is the intent: a parallel scheduler can fail, so the *Mandates* of
  `task_scheduler`'s constructor rejects it and `affine` over it is
  ill-formed (`exAffinePar_ill`). What is missing is only the statement of
  the signatures that says so.
* `task`: `set_error(rcvr, std::move(error))` sits behind a run-time `if`, so
  it is potentially evaluated whether or not `error_types` has
  `set_error_t(exception_ptr)` (`task_covers_iff`).
* `join`: its *`check-types`* is the default one and it has no children, so
  it is not a dependent sender; without an environment there is no start
  scheduler and so no operation (`join_nd_ill`). This is #398 for a third
  sender. With signatures it adds `set_value_t()` to those of the start
  scheduler's schedule-sender (`exJoin_wd`).

## Limits

`spawn_future`'s sender is not modeled. `task`'s value type is one opaque
type: `task<T&&>`, whose state holds an `optional<T&&>`, is out of reach.
What `WRAP-RCVR(r)` answers for `get_env` is unspecified and not modeled.
-/

namespace StdExec
namespace CS

variable {T E : Type}

/-! ### Stated signatures against the operation -/

/-- **`[exec.getcomplsigs]`/5.** Every completion operation that is
potentially evaluated has a matching signature. -/
abbrev Covers (sigs ops : List (Op T)) : Prop := Sub ops sigs

/-- A sender with stated signatures: `nd` without an environment, `sigs e`
with one. -/
def St.stated (nd : Ans T) (sigs : E → List (Op T)) : St E T :=
  ⟨nd, fun e => some (sigs e)⟩

/-- The stated signatures of the `run_loop` and `task_scheduler`
schedule-senders: `set_value_t()`, and `set_stopped_t()` unless the stop
token is unstoppable. -/
def stoppableSigs (stop : Bool) : List (Op T) :=
  if stop then [.value [], .stopped] else [.value []]

/-- *`infallible-scheduler`*, as a test on the schedule-sender's signatures
in an environment whose stop token can be stopped or not. -/
def infallible [DecidableEq T] (stop : Bool) (sigs : List (Op T)) : Bool :=
  sigs == [.value []] ||
    (stop && (sigs == [.value [], .stopped] || sigs == [.stopped, .value []]))

theorem stoppableSigs_infallible [DecidableEq T] (stop : Bool) :
    infallible stop (stoppableSigs (T := T) stop) = true := by
  cases stop <;> simp [infallible, stoppableSigs]

/-! ### `inline_scheduler` -/

/-- `start` is `set_value(std::move(rcvr))`. -/
def inlineOps : List (Op T) := [.value []]

/-- `completion_signatures<set_value_t()>`. -/
def inlineSigs : List (Op T) := [.value []]

theorem inline_corresponds : Corresponds (T := T) inlineSigs inlineOps :=
  ⟨Sub.refl _, Sub.refl _, by
    intro s hs s' hs' _
    simp only [inlineSigs, List.mem_singleton] at hs hs'
    rw [hs, hs']⟩

/-! ### `run_loop` -/

/-- `execute()` as drafted: both calls, whatever the token. -/
def runLoopOps : List (Op T) := [.stopped, .value []]

/-- `execute()` with the `set_stopped` call behind a compile-time test of
`unstoppable_token`. -/
def runLoopOpsFix (stop : Bool) : List (Op T) :=
  if stop then [.stopped, .value []] else [.value []]

/-- **For an unstoppable token the operation names `set_stopped`, and the
stated signatures do not.** -/
theorem runLoop_not_covers :
    ¬ Covers (T := T) (stoppableSigs false) runLoopOps := by
  intro h
  obtain ⟨o', ho', hm⟩ := h .stopped (by simp [runLoopOps])
  simp only [stoppableSigs, Bool.false_eq_true, ↓reduceIte,
    List.mem_singleton] at ho'
  rw [ho'] at hm
  have := hm.tag
  simp [Op.tag] at this

theorem runLoop_covers_stoppable :
    Covers (T := T) (stoppableSigs true) runLoopOps := by
  intro o ho
  simp only [runLoopOps, List.mem_cons, List.not_mem_nil, or_false] at ho
  rcases ho with rfl | rfl
  · exact ⟨_, by simp [stoppableSigs], Matching.refl _⟩
  · exact ⟨_, by simp [stoppableSigs], Matching.refl _⟩

theorem runLoopFix_covers (stop : Bool) :
    Covers (T := T) (stoppableSigs stop) (runLoopOpsFix stop) := by
  cases stop
  · exact Sub.refl _
  · exact runLoop_covers_stoppable

/-! ### Without an environment

The draft gives the signatures of these two senders for an environment type
`E`. `stopOf` reads whether `E`'s stop token can be stopped. -/

section NoEnv

variable (stopOf : E → Bool)

/-- Without an environment, answer as for `env<>`. -/
def St.stoppableEnv0 : St E T :=
  .stated (.sigs (stoppableSigs false)) (fun e => stoppableSigs (stopOf e))

/-- Without an environment, answer with both signatures. -/
def St.stoppableFull : St E T :=
  .stated (.sigs (stoppableSigs true)) (fun e => stoppableSigs (stopOf e))

/-- **Answering as for `env<>` breaks the superset rule** as soon as some
environment has a stop token that can be stopped. -/
theorem stoppable_env0_not_sup {e : E} (he : stopOf e = true) :
    ¬ (St.stoppableEnv0 (T := T) stopOf).Sup := by
  intro h
  obtain ⟨opsE, hw, hs⟩ := h _ rfl e
  simp only [St.stoppableEnv0, St.stated, he, Option.some.injEq] at hw
  subst hw
  obtain ⟨o', ho', hm⟩ := hs .stopped (by simp [stoppableSigs])
  simp only [stoppableSigs, Bool.false_eq_true, ↓reduceIte,
    List.mem_singleton] at ho'
  rw [ho'] at hm
  have := hm.tag
  simp [Op.tag] at this

theorem stoppable_full_sup : (St.stoppableFull (T := T) stopOf).Sup := by
  intro ops0 h0 e
  simp only [St.stoppableFull, St.stated, Ans.sigs.injEq] at h0
  subst h0
  refine ⟨_, rfl, ?_⟩
  show Sub (stoppableSigs (stopOf e)) (stoppableSigs true)
  cases stopOf e
  · intro o ho
    simp only [stoppableSigs, Bool.false_eq_true, ↓reduceIte,
      List.mem_singleton] at ho
    exact ⟨o, by simp [stoppableSigs, ho], Matching.refl _⟩
  · exact Sub.refl _

end NoEnv

/-! ### The receiver proxy: `parallel_scheduler` and `task_scheduler` -/

/-- **`[exec.par.scheduler]`/5.** A proxy for `rcvr` has `set_value()`,
`set_error(exception_ptr)` and `set_stopped()`, each with the effects of the
completion function on `rcvr`. They are virtual, so all three are potentially
evaluated for every receiver type. -/
def proxyOps (exn : T) : List (Op T) :=
  [.value [], .error ⟨exn, .rref⟩, .stopped]

/-- **The `task_scheduler` schedule-sender's stated signatures never cover
its proxy:** neither set has `set_error_t(exception_ptr)`. -/
theorem ts_not_covers (exn : T) (stop : Bool) :
    ¬ Covers (stoppableSigs stop) (proxyOps exn) := by
  intro h
  obtain ⟨o', ho', hm⟩ := h (.error ⟨exn, .rref⟩) (by simp [proxyOps])
  have ht := hm.tag
  cases stop <;>
    simp only [stoppableSigs, Bool.false_eq_true, ↓reduceIte,
      List.mem_cons, List.not_mem_nil, or_false] at ho'
  · rw [ho'] at ht
    simp [Op.tag] at ht
  · rcases ho' with rfl | rfl <;> simp [Op.tag] at ht

/-- Any signatures that cover a proxy have an error signature. -/
theorem covers_proxy_error {exn : T} {sigs : List (Op T)}
    (h : Covers sigs (proxyOps exn)) : ∃ o, o ∈ sigs ∧ o.tag = .error := by
  obtain ⟨o', ho', hm⟩ := h (.error ⟨exn, .rref⟩) (by simp [proxyOps])
  exact ⟨o', ho', by rw [← hm.tag]; rfl⟩

/-- **So `parallel_scheduler`, whose signatures the draft does not state, is
not an *`infallible-scheduler`*** if its signatures describe its proxy. This
is intended. -/
theorem not_infallible_of_covers_proxy [DecidableEq T] {exn : T}
    {sigs : List (Op T)} (h : Covers sigs (proxyOps exn)) (stop : Bool) :
    infallible stop sigs = false := by
  obtain ⟨o, ho, ht⟩ := covers_proxy_error h
  cases hi : infallible stop sigs with
  | false => rfl
  | true =>
    exfalso
    simp only [infallible, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq]
      at hi
    rcases hi with rfl | ⟨_, rfl | rfl⟩ <;>
      simp only [List.mem_cons, List.not_mem_nil, or_false] at ho
    · rw [ho] at ht; simp [Op.tag] at ht
    · rcases ho with rfl | rfl <;> simp [Op.tag] at ht
    · rcases ho with rfl | rfl <;> simp [Op.tag] at ht

/-! ### `task` -/

section Task

/-- **`[task.members]`/3.** `set_value_t(T)` or `set_value_t()`, the
signatures of `error_types`, and `set_stopped_t()`. -/
def taskSigs (val : Option T) (errs : List T) : List (Op T) :=
  .value (val.toList.map (⟨·, .val⟩)) ::
    (errs.map fun t => .error ⟨t, .val⟩) ++ [.stopped]

/-- **`[task.promise]`/3, /5, /8.** What the operation names:
`set_error(rcvr, std::move(error))`, `set_value(rcvr, *std::move(result))`,
`set_error(rcvr, Cerr(...))` for each error type, and `set_stopped(rcvr)`.
-/
def taskOps (exn : T) (val : Option T) (errs : List T) : List (Op T) :=
  .error ⟨exn, .rref⟩ :: .value (val.toList.map (⟨·, .rref⟩)) ::
    (errs.map fun t => .error ⟨t, .val⟩) ++ [.stopped]

/-- **The stated signatures cover the operation exactly when `error_types`
has `set_error_t(exception_ptr)`.** `unhandled_exception` terminates
otherwise, but the `set_error` call is still named. -/
theorem task_covers_iff (exn : T) (val : Option T) (errs : List T) :
    Covers (taskSigs val errs) (taskOps exn val errs) ↔ exn ∈ errs := by
  constructor
  · intro h
    obtain ⟨o', ho', hm⟩ := h (.error ⟨exn, .rref⟩) (by simp [taskOps])
    simp only [taskSigs, List.mem_cons, List.mem_append, List.mem_map,
      List.not_mem_nil, or_false] at ho'
    rcases ho' with (rfl | ⟨t, ht, rfl⟩) | rfl
    · have := hm.tag; simp [Op.tag] at this
    · have : exn = t := by
        have h2 : Op.norm (Completion.error ⟨exn, .rref⟩ : Op T)
            = Op.norm (Completion.error ⟨t, .val⟩ : Op T) := hm
        simp only [Op.norm, Op.map, QT.norm, Completion.error.injEq,
          QT.mk.injEq] at h2
        exact h2.1
      rw [this]; exact ht
    · have := hm.tag; simp [Op.tag] at this
  · intro hx o ho
    simp only [taskOps, List.mem_cons, List.mem_append, List.mem_map,
      List.not_mem_nil, or_false] at ho
    rcases ho with (rfl | rfl | ⟨t, ht, rfl⟩) | rfl
    · exact ⟨.error ⟨exn, .val⟩, List.mem_append_left _
        (List.mem_cons_of_mem _ (List.mem_map.2 ⟨exn, hx, rfl⟩)), rfl⟩
    · refine ⟨.value (val.toList.map (⟨·, .val⟩)), by simp [taskSigs], ?_⟩
      cases val <;> rfl
    · exact ⟨_, List.mem_append_left _
        (List.mem_cons_of_mem _ (List.mem_map.2 ⟨t, ht, rfl⟩)),
        Matching.refl _⟩
    · exact ⟨_, by simp [taskSigs], Matching.refl _⟩

end Task

/-! ### The `join` sender of a counting scope -/

/-- What the join operation names: `set_value(rcvr)` when it completes
inline, and whatever the start scheduler's schedule-sender does. -/
def joinOps (sch : List (Op T)) : List (Op T) := .value [] :: sch

/-- **`[exec.counting.scopes.general]`/4.** `scope.join()`. Its
*`check-types`* is the default one and it has no children, so it never
throws; its state connects `schedule(get_start_scheduler(get_env(rcvr)))`.
`startSch e` is that sender, `none` if `e` has no start scheduler. -/
def St.join (env0 : E) (startSch : E → Option (St E T)) : St E T where
  nd := ansOf ((startSch env0).bind fun s => (s.wd env0).map joinOps)
  wd e := (startSch e).bind fun s => (s.wd e).map joinOps

/-- **Without an environment it is neither a dependent sender nor a sender
with signatures:** `env<>` has no start scheduler. The *Mandates* of
*`make-sender`* fails. -/
theorem join_nd_ill {env0 : E} {startSch : E → Option (St E T)}
    (h : startSch env0 = none) : (St.join env0 startSch).nd = .ill := by
  simp [St.join, h, ansOf]

/-- With a *`check-types`* that takes exactly one environment, as proposed
for `on` in #398, it is a dependent sender. -/
def St.joinFix (env0 : E) (startSch : E → Option (St E T)) : St E T :=
  { St.join env0 startSch with nd := .dependent }

/-! ### Examples

Environments are a stop bit and whether a start scheduler is named. -/

structure SE where
  stop : Bool
  start : Bool
  deriving DecidableEq

/-- `env<>`. -/
def se0 : SE := ⟨false, false⟩

/-- The `run_loop` schedule-sender, dependent without an environment. -/
def exRunLoop : St SE Ty2 :=
  .stated .dependent (fun e => stoppableSigs e.stop)

/-- The `parallel_scheduler` schedule-sender, with the signatures of its
proxy. -/
def exPar2 : St SE Ty2 :=
  .stated (.sigs (proxyOps .exn)) (fun _ => proxyOps .exn)

/-- An environment's start scheduler is the `run_loop`'s. -/
def exStartRL (e : SE) : Option (St SE Ty2) :=
  if e.start then some exRunLoop else none

/-- An environment's start scheduler is the parallel scheduler. -/
def exStartPar (e : SE) : Option (St SE Ty2) :=
  if e.start then some exPar2 else none

/-- `UNSTOPPABLE-SCHEDULER`'s environment. -/
def exUnst (e : SE) : SE := { e with stop := false }

/-- `scope.join()` under `sync_wait`: the `run_loop` is the start scheduler
and the token cannot be stopped. -/
theorem exJoin_wd :
    (St.join se0 exStartRL).wd ⟨false, true⟩ = some [.value [], .value []] :=
  rfl

theorem exJoin_stoppable :
    (St.join se0 exStartRL).wd ⟨true, true⟩ =
      some [.value [], .value [], .stopped] :=
  rfl

theorem exJoin_nd : (St.join se0 exStartRL).nd = .ill := rfl

theorem exJoinFix_nd : (St.joinFix se0 exStartRL).nd = .dependent := rfl

/-- `affine(just(0))` with a `run_loop` start scheduler: the schedule-sender
is connected unstoppable, so only the value signature is left. -/
def exAffineRL : St SE Ty2 :=
  St.affine exTi2 se0 id exStartRL exUnst (St.just se0 [.int])

theorem exAffineRL_wd :
    exAffineRL.wd ⟨true, true⟩ = some [.value [⟨.int, .rref⟩]] := by
  decide

/-- The `run_loop` scheduler is an *`infallible-scheduler`* in every
environment, tested where `affine` schedules (#385). -/
theorem exRunLoop_infallible (e : SE) :
    infallible false (stoppableSigs (T := Ty2) (exUnst e).stop) = true :=
  rfl

/-- The parallel scheduler is not, in any environment, as intended:
`affine` over it is ill-formed by `[exec.affine]`/7, and
`task_scheduler(sch)` fails its *Mandates*. -/
theorem exPar_not_infallible (stop : Bool) :
    infallible stop (proxyOps Ty2.exn) = false := by
  cases stop <;> rfl

/-- `affine` with its mandate: ill-formed unless the start scheduler is an
*`infallible-scheduler`* where it is scheduled. -/
def affineMandate (startSch : SE → Option (St SE Ty2)) (e : SE) : Bool :=
  match (startSch e).bind fun s => s.wd (exUnst e) with
  | some sigs => infallible false sigs
  | none => false

theorem exAffineRL_ok : affineMandate exStartRL ⟨true, true⟩ = true := rfl

theorem exAffinePar_ill (stop : Bool) :
    affineMandate exStartPar ⟨stop, true⟩ = false := by
  cases stop <;> rfl

/-- `task<int>` with the default `error_types`. -/
theorem exTask_default :
    Covers (taskSigs (some Ty2.int) [Ty2.exn])
      (taskOps Ty2.exn (some .int) [.exn]) :=
  (task_covers_iff _ _ _).2 (by simp)

/-- `task<int, Env>` with `Env::error_types` empty. -/
theorem exTask_noexcept :
    ¬ Covers (taskSigs (some Ty2.int) []) (taskOps Ty2.exn (some .int) []) :=
  fun h => by simpa using (task_covers_iff _ _ _).1 h

end CS
end StdExec
