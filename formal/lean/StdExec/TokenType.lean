import StdExec.EnvlessSigs

/-!
# The type of the stop token

`[stoptoken.concepts]`, `[exec.unstoppable]`, `[exec.when.all]`/5-7, /16,
`[exec.stop.when]`, `[exec.scope.counting]`/7, `[exec.spawn.future]`/15,
`[exec.run.loop.types]`/6, `[task.class]`/2, `[task.state]`/7,
`[task.promise]`/12.

`Stop.lean` records one bit of an environment: whether stop can be
requested. The draft reads more of the stop token's *type* than that. This
module takes the environment to be that type (`Tok`) and asks, for each
sender, which properties of it the completion signatures depend on, and
what each adaptor shows its children.

## Baseline

The draft as amended by the proposed resolutions of the issues already
filed; in particular #395 (signatures without an environment), #396
(`when_all`'s value completion) and #405 (the schedule-senders without an
environment).

## What a sender can read

* `Tok.stoppable`: the type does not model `unstoppable_token`. The
  `run_loop` and `task_scheduler` schedule-senders read it
  (`rlSndr_reads`).
* `Tok.cbNoexcept`: constructing a stop callback for the type is
  `noexcept`. The sender `spawn_future` returns reads it (`futSndr_reads`).
* The identity of the type. `task`'s *`get-stop-token`* tests it with
  `same_as`, but only to choose between forwarding the receiver's token and
  mirroring it in a stop source of its own. The promise's environment has
  a token of `stop_token_type` either way (`tokTask`), so no signature
  depends on the outcome.

## What an adaptor shows its children

* `unstoppable`: `never_stop_token` (`tokUnstoppable`).
* `when_all`: `inplace_stop_token`, from its own stop source (`tokWhenAll`).
* `task`: `stop_token_type`, `inplace_stop_token` by default (`tokTask`).
* *`stop-when`*, and so `associate` with a counting scope's token: the
  receiver's token, the scope's token, or the exposition-only fused token
  *`stoken-t`* (`tokStopWhen`).
* Every other adaptor forwards the receiver's token.

## Results

* **A sender under a constant token does not depend on its receiver's.**
  `St.writeEnv_tokFree`, `St.whenAllFix_tokFree`: under `unstoppable`,
  `when_all` or a `task`, the signatures are the same for every receiver.
  So `when_all(schedule(sch))` over a `run_loop` has a stopped completion
  even with a receiver that cannot be stopped (`exWA_never`), and so does
  a schedule-sender awaited in a task (`exTask_never`).
* **`spawn_future` catches an exception that cannot be thrown.**
  `[stoptoken.concepts]` allows the construction of a stop callback to
  throw only what initializing the callback function throws, and
  *`future-operation`*'s callback function is initialized from a pointer.
  So for every token that meets the concept's requirements the `catch` in
  *`run`* is dead; but the `set_error` it names is potentially evaluated
  whenever the constructor is not declared `noexcept`, and that is what
  makes the signatures depend on the token (`exFut_user`, #406). `when_all`
  registers the same kind of callback in a `noexcept` `start` with no
  `catch`. Doing the same in `spawn_future` makes its sender independent of
  the token and keeps the superset rule (`futNoCatch_tokFree`,
  `futNoCatch_sup`), with no error signature at all.
* **The exception specification of *`stoken-t`*'s callback is not
  specified**, and a signature can depend on it. `exFut_fused`: the sender
  of `spawn_future`, associated with a counting scope and connected to a
  receiver that can be stopped, has `set_error_t(exception_ptr)` or not
  according to something the draft does not say. With the `catch` removed
  the question does not arise (`exFutNoCatch_fused`).
* **Under `when_all` the question does not arise either**
  (`exFut_inWhenAll`): the children see `inplace_stop_token`.

## Not modeled

* The stop source of *`spawn-future-state`* has an unspecified type
  (`[exec.spawn.future]`/5), so the token the spawned sender sees is
  unspecified too. `St.scoped` covers the counting scopes only, whose
  source is an `inplace_stop_source`.
* Whether a callback's constructor actually throws. The claim that it does
  not, for a token that meets `[stoptoken.concepts]`, is from the wording
  and is not a theorem here.
-/

namespace StdExec
namespace CS

variable {T : Type}

/-! ### Stop token types -/

/-- The type of a stop token. -/
inductive Tok where
  /-- `never_stop_token`. -/
  | never
  /-- `inplace_stop_token`. -/
  | inplace
  /-- A user's token type: whether stop can be requested, and whether
  constructing a callback is `noexcept`. -/
  | user (stoppable cbNoexcept : Bool)
  /-- *`stoken-t`* of `[exec.stop.when]`, over an adaptor's token and the
  receiver's. -/
  | fused (t r : Tok)
  deriving DecidableEq

namespace Tok

/-- The type does not model `unstoppable_token`. -/
def stoppable : Tok → Bool
  | never => false
  | inplace => true
  | user s _ => s
  | fused _ _ => true

/-- `is_nothrow_constructible_v<stop_callback_for_t<Tok, Fn>, Tok, Fn>` for
a callback function `Fn` that is itself constructed without throwing. `fz`
is the answer for *`stoken-t`*, which the draft does not give. -/
def cbNoexcept (fz : Bool) : Tok → Bool
  | never => true
  | inplace => true
  | user _ n => n
  | fused _ _ => fz

end Tok

/-! ### What adaptors show their children -/

/-- `unstoppable(sndr)`. -/
def tokUnstoppable : Tok → Tok := fun _ => .never

/-- `when-all-env`. -/
def tokWhenAll : Tok → Tok := fun _ => .inplace

/-- The environment of a `task`'s promise, for a task whose
`stop_token_type` is `tt`. -/
def tokTask (tt : Tok) : Tok → Tok := fun _ => tt

/-- `task::state::get-stop-token`: whether the receiver's token is
returned as it is. -/
def taskForwards (tt r : Tok) : Bool := decide (tt = r)

/-- Either way the promise's token has the type `tt`. -/
theorem tokTask_eq (tt r : Tok) : tokTask tt r = tt := rfl

/-- *`stop-when`*`(sndr, t)` connected to a receiver whose token is `r`. -/
def tokStopWhen (t r : Tok) : Tok :=
  if t.stoppable then (if r.stoppable then .fused t r else t) else r

theorem tokStopWhen_stoppable {t : Tok} (h : t.stoppable = true) (r : Tok) :
    (tokStopWhen t r).stoppable = true := by
  unfold tokStopWhen
  rw [h]
  cases hr : r.stoppable
  · simpa using h
  · rfl

/-! ### Senders that do not depend on the token -/

/-- The sender does the same whatever its receiver's stop token is. -/
def St.TokFree (s : St Tok T) : Prop := ∀ a b, s.wd a = s.wd b

/-- A sender that is shown a fixed token does not depend on its receiver's:
`unstoppable`, and anything awaited in a `task`. -/
theorem St.writeEnv_tokFree (t0 : Tok) (c : St Tok T) :
    (St.writeEnv .never (fun _ => t0) c).TokFree := fun _ _ => rfl

/-- Nor does `when_all`. -/
theorem St.whenAllFix_tokFree [DecidableEq T] (ti : TyInfo T)
    (cs : List (St Tok T)) : (St.whenAllFix ti tokWhenAll cs).TokFree :=
  fun _ _ => rfl

/-! ### Senders that read the token -/

/-- The `run_loop` and `task_scheduler` schedule-senders, with the answer
#405 proposes without an environment. -/
def rlSndr : St Tok T := St.stoppableFull Tok.stoppable

/-- They read whether stop can be requested, and nothing else. -/
theorem rlSndr_reads {a b : Tok} (h : a.stoppable = b.stoppable) :
    (rlSndr (T := T)).wd a = (rlSndr (T := T)).wd b := by
  simp only [rlSndr, St.stoppableFull, St.stated, h]

section Future

variable (ti : TyInfo T) (fz : Bool)

/-- The sender `spawn_future` returns, as drafted. -/
def futSndr (sigs : List (Op T)) : St Tok T :=
  St.spawnFuture ti .never (fun t => !t.cbNoexcept fz) sigs

/-- It reads whether the callback's constructor is `noexcept`, and nothing
else. -/
theorem futSndr_reads {sigs : List (Op T)} {a b : Tok}
    (h : a.cbNoexcept fz = b.cbNoexcept fz) :
    (futSndr ti fz sigs).wd a = (futSndr ti fz sigs).wd b := by
  simp only [futSndr, St.spawnFuture, St.basic, h]

/-- The same sender with the stop callback registered as `when_all`
registers its own: no `catch`, and so no `set_error`. -/
def futNoCatch (sigs : List (Op T)) : St Tok T :=
  St.spawnFuture ti .never (fun _ => false) sigs

theorem futNoCatch_tokFree (sigs : List (Op T)) :
    (futNoCatch ti sigs).TokFree := fun _ _ => rfl

theorem futNoCatch_sup (sigs : List (Op T)) : (futNoCatch ti sigs).Sup :=
  spawnFuture_sup_of_const ti sigs (fun _ => rfl)

end Future

/-- `associate(sndr, tkn)` for a counting scope whose stop source's token
is `inplace_stop_token`: *`stop-when`* over the child. -/
def St.scoped (c : St Tok T) : St Tok T :=
  St.writeEnv .never (tokStopWhen .inplace) c

/-! ### Examples -/

/-- A user's token: stop can be requested, and the callback's constructor
is not declared `noexcept`. -/
def tokUser : Tok := .user true false

/-- `when_all(schedule(sch))` over a `run_loop` scheduler. -/
def exWARL : St Tok Ty2 := St.whenAllFix exTi2 tokWhenAll [rlSndr]

/-- **It has a stopped completion even when its receiver cannot be
stopped**: the child is asked about `when_all`'s own token. -/
theorem exWA_never : exWARL.wd .never = some [.value [], .stopped] := rfl

/-- `co_await schedule(sch)` in a task with the default stop source. -/
def exTaskRL : St Tok Ty2 := St.writeEnv .never (tokTask .inplace) rlSndr

/-- The same in a task: the awaited sender is asked about the task's
token. -/
theorem exTask_never : exTaskRL.wd .never = some [.value [], .stopped] :=
  rfl

/-- `unstoppable(schedule(sch))` has only the value completion, whatever
the receiver. -/
theorem exUnstoppable (t : Tok) :
    (St.writeEnv .never tokUnstoppable (rlSndr (T := Ty2))).wd t =
      some [.value []] := rfl

/-- `spawn_future(just(0), tkn)`. -/
def exFut (fz : Bool) : St Tok Ty2 :=
  futSndr exTi2 fz [.value [⟨.int, .rref⟩]]

/-- **As drafted its signatures depend on the receiver's token type**: an
error signature for the user's token, none for `inplace_stop_token`. -/
theorem exFut_user (fz : Bool) :
    (exFut fz).wd .inplace =
        some [.stopped, .value [⟨.int, .rref⟩]] ∧
      (exFut fz).wd tokUser =
        some [.stopped, .value [⟨.int, .rref⟩], .error ⟨.exn, .val⟩] :=
  ⟨rfl, rfl⟩

/-- **And on something the draft does not specify.** Associated with a
counting scope and connected to a receiver that can be stopped, the sender
is asked about *`stoken-t`*. -/
theorem exFut_fused :
    (St.scoped (exFut true)).wd .inplace ≠
      (St.scoped (exFut false)).wd .inplace := by
  decide

/-- With a receiver that cannot be stopped there is no fused token, and no
dependence. -/
theorem exFut_scoped_never :
    (St.scoped (exFut true)).wd .never =
      (St.scoped (exFut false)).wd .never := rfl

/-- Without the `catch` the question does not arise. -/
theorem exFutNoCatch_fused (t : Tok) :
    (St.scoped (futNoCatch exTi2 [.value [⟨.int, .rref⟩]])).wd t =
      some [.stopped, .value [⟨.int, .rref⟩]] := rfl

/-- **Under `when_all` it does not arise either**: the children see
`inplace_stop_token`, whatever the receiver's token and whatever
*`stoken-t`* does. -/
theorem exFut_inWhenAll (fz : Bool) (t : Tok) :
    (St.whenAllFix exTi2 tokWhenAll [exFut fz]).wd t =
      some [.value [⟨.int, .rref⟩], .stopped] := rfl

/-- `get-stop-token` forwards an `inplace_stop_token` and mirrors any other
token; the awaited sender cannot tell. -/
theorem exTask_forwards :
    taskForwards .inplace .inplace = true ∧
      taskForwards .inplace tokUser = false ∧
      exTaskRL.wd .inplace = exTaskRL.wd tokUser :=
  ⟨rfl, rfl, rfl⟩

end CS
end StdExec
