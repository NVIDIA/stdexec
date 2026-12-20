import StdExec.Env
import StdExec.Sender
import StdExec.Domain

/-!
# Scheduler and domain queries
(models `[exec.get.compl.sched]`, `[exec.get.compl.domain]`,
`[exec.get.scheduler]`, `[exec.get.domain]`, and `[exec.sched]`/5-6)

These queries are unlike the ones in `Env.lean`: their fallbacks chain through
other queries and through schedulers.

`SchedSpec` gives the raw answers of the queryable objects `O` (sender
attributes and schedulers):

* `complSched t o env?` is `TRY-QUERY(o, get_completion_scheduler<t>, envs...)`;
* `complDomain t? o env?` is `TRY-QUERY(o, get_completion_domain<t>, envs...)`,
  with `t? = none` for the tag `void`.

`TRY-QUERY` is folded into those two fields: each is the member taking the
environment if that is well-formed, and the member without it otherwise.

On top of them:

* `Recurse` is `RECURSE-QUERY`: follow a scheduler's value completion
  scheduler until it is absent or is the scheduler itself. It is a relation,
  because the chase need not terminate; `recurse` is the partial function it
  determines.
* `getComplSched`, `getComplDomain` are the two query objects.
* `getScheduler`, `getStartScheduler`, `getDomain` are the environment
  queries. The first and last consult the environment with the scheduler
  queries hidden (`HIDE-SCHED`).
* `InlineLaws` says what `inline_scheduler` answers.
* `CompletionLaws` and `SchedulerLaws` are the requirements that tie the
  completion queries to where completions actually happen.

## Where this departs from the draft

The model follows the proposed resolutions of six defects, not the draft's
current wording:

1. The defaults of `get_completion_scheduler` and `get_completion_domain` for
   a scheduler apply to the value tag only. The draft applies them to every
   tag, which advertises an error and a stopped completion scheduler for
   every scheduler; that contradicts the rules in `CompletionLaws`
   (cplusplus/sender-receiver#366). The draft's version is kept as
   `getComplSchedDraft`, with an instance where the two differ.
2. `inline_scheduler` names `get_start_scheduler(env)` as its value completion
   scheduler, not `get_scheduler(env)` (#365).
3. `get_domain(env)` falls back to the domain of `get_start_scheduler(env)`,
   not of `get_scheduler(env)` (#365).
4. `HIDE-SCHED` hides `get_start_scheduler` as well as `get_scheduler` and
   `get_domain` (#365). Without this, 2 and 3 together make `get_domain`
   recurse without end on an environment started on `inline_scheduler`.
5. An advertised completion domain has to *cover* the domain tag of the
   resource a completion happens on, not equal it (#367). See
   `CompletionLaws`.
6. The `default_domain` default of `get_completion_domain` applies to any
   object that has a completion scheduler for the tag, when an environment
   was supplied, not only to schedulers (#391). A scheduler asked with an
   environment is its own value completion scheduler, so with 1 it keeps the
   default for the value tag and has none for the others.

After 2 and 3 nothing consumes `get_scheduler(env)`: `getDomain_congr` shows
that `get_domain` does not depend on it.

A chase that does not terminate is modeled as an ill-formed query. In C++ it
would be unbounded template recursion, which is a hard error, not something a
later fallback can recover from.
-/

namespace StdExec

/-- The completion tags `set_value_t`, `set_error_t`, `set_stopped_t`. -/
inductive Tag where
  | value
  | error
  | stopped
  deriving DecidableEq

/-- The raw answers of queryable objects to the completion-scheduler and
completion-domain queries, and where an environment keeps its scheduler and
domain. -/
structure SchedSpec (O Q : Type) (β : Q → Type) (D : Type) where
  /-- The object's type satisfies `scheduler`. -/
  isSched : O → Bool
  /-- `TRY-QUERY(o, get_completion_scheduler<t>, envs...)`. -/
  complSched : Tag → O → Option (Env Q β) → Option O
  /-- Mandate: a completion scheduler is a scheduler. -/
  complSched_isSched : ∀ t o e r, complSched t o e = some r → isSched r = true
  /-- `TRY-QUERY(o, get_completion_domain<t>, envs...)`; `none` is `void`. -/
  complDomain : Option Tag → O → Option (Env Q β) → Option (Dom D)
  /-- The query `get_scheduler`. -/
  getSchedulerQ : Q
  /-- The query `get_domain`. -/
  getDomainQ : Q
  /-- The query `get_start_scheduler`. -/
  getStartSchedulerQ : Q
  /-- An environment's answer to `get_scheduler`, as a queryable object. -/
  toSched : β getSchedulerQ → O
  /-- An environment's answer to `get_domain`, as a domain type. -/
  toDomain : β getDomainQ → Dom D
  /-- An environment's answer to `get_start_scheduler`, as a queryable
  object. -/
  toStartSched : β getStartSchedulerQ → O
  /-- Mandate: a start scheduler is a scheduler. -/
  toStartSched_isSched : ∀ v, isSched (toStartSched v) = true
  /-- `default_domain`. -/
  defaultDomain : D

namespace SchedSpec

variable {O Q D : Type} {β : Q → Type} (w : SchedSpec O Q β D)

/-! ### `RECURSE-QUERY` -/

/-- The value completion scheduler an object names for itself (`sch2`). -/
def next (e? : Option (Env Q β)) (o : O) : Option O :=
  w.complSched .value o e?

/-- `RECURSE-QUERY(o, envs...)` is `r`. -/
inductive Recurse (e? : Option (Env Q β)) : O → O → Prop where
  /-- Stop when the object names no value completion scheduler, or names
  itself. -/
  | stop {o : O} (h : w.next e? o = none ∨ w.next e? o = some o) :
      Recurse e? o o
  /-- Otherwise continue from the scheduler it names. -/
  | step {o o' r : O} (h : w.next e? o = some o') (hne : o' ≠ o)
      (hr : Recurse e? o' r) : Recurse e? o r

variable {w}

/-- The chase ends at a scheduler that names itself or names nothing. -/
theorem Recurse.fixed {e? : Option (Env Q β)} {o r : O}
    (h : w.Recurse e? o r) : w.next e? r = none ∨ w.next e? r = some r := by
  induction h with
  | stop h => exact h
  | step _ _ _ ih => exact ih

/-- The chase has at most one result. -/
theorem Recurse.unique {e? : Option (Env Q β)} {o r : O}
    (h : w.Recurse e? o r) : ∀ r', w.Recurse e? o r' → r = r' := by
  induction h with
  | stop h =>
    intro r' h'
    cases h' with
    | stop _ => rfl
    | step h2 hne _ =>
      rcases h with h | h
      · rw [h] at h2; cases h2
      · rw [h] at h2; cases h2; exact absurd rfl hne
  | step h1 hne _ ih =>
    intro r' h'
    cases h' with
    | stop h =>
      rcases h with h | h
      · rw [h] at h1; cases h1
      · rw [h] at h1; cases h1; exact absurd rfl hne
    | step h2 _ hr' =>
      rw [h1] at h2
      cases h2
      exact ih r' hr'

/-- The chase stays among schedulers. -/
theorem Recurse.isSched {e? : Option (Env Q β)} {o r : O}
    (h : w.Recurse e? o r) (ho : w.isSched o = true) :
    w.isSched r = true := by
  induction h with
  | stop _ => exact ho
  | step h _ _ ih => exact ih (w.complSched_isSched _ _ _ _ h)

variable (w)

/-- `RECURSE-QUERY` as a partial function. -/
noncomputable def recurse (e? : Option (Env Q β)) (o : O) : Option O :=
  open Classical in
  if h : ∃ r, w.Recurse e? o r then some (Classical.choose h) else none

variable {w}

theorem recurse_eq_some_iff {e? : Option (Env Q β)} {o r : O} :
    w.recurse e? o = some r ↔ w.Recurse e? o r := by
  unfold recurse
  split
  · rename_i h
    constructor
    · intro heq
      have := Option.some.inj heq
      subst this
      exact Classical.choose_spec h
    · intro hr
      exact congrArg some ((Classical.choose_spec h).unique _ hr)
  · rename_i h
    constructor
    · intro h'
      cases h'
    · intro hr
      exact absurd ⟨r, hr⟩ h

variable (w)

/-! ### `get_completion_scheduler`

A scheduler stands for the place you are after `schedule(sch)` succeeds, which
is what its *value* completion scheduler says. So resolving a scheduler means
chasing value completion schedulers, whichever completion tag the original
question was about. A scheduler is *resolved* when the chase stays put. -/

/-- The scheduler is its own value completion scheduler, or names none. -/
def Resolved (e? : Option (Env Q β)) (r : O) : Prop :=
  w.next e? r = none ∨ w.next e? r = some r

/-- `get_completion_scheduler<t>(o, envs...)`: chase from the object's answer.
If it has none, the result is the object itself, but only for the value tag,
and only when the object is a scheduler and an environment was supplied.

The draft applies that default to every tag; see `getComplSchedDraft`. A
default for the error and stopped tags would advertise a completion scheduler
that nothing vouches for: a scheduler's schedule-sender need not have such
completions, and if it has them they need not happen on the scheduler. -/
noncomputable def getComplSched (t : Tag) (o : O) (e? : Option (Env Q β)) :
    Option O :=
  match w.complSched t o e? with
  | some o₁ => w.recurse e? o₁
  | none =>
    if t = Tag.value ∧ w.isSched o = true ∧ e?.isSome = true then some o
    else none

variable {w}

/-- Mandate: the result is a scheduler. -/
theorem getComplSched_isSched {t : Tag} {o r : O} {e? : Option (Env Q β)}
    (h : w.getComplSched t o e? = some r) : w.isSched r = true := by
  unfold getComplSched at h
  split at h
  · rename_i o₁ h₁
    exact (recurse_eq_some_iff.1 h).isSched (w.complSched_isSched _ _ _ _ h₁)
  · split at h
    · rename_i hc
      cases h
      exact hc.2.1
    · cases h

/-- **The result is always resolved**, whichever tag was asked about. -/
theorem getComplSched_resolved {t : Tag} {o r : O} {e? : Option (Env Q β)}
    (h : w.getComplSched t o e? = some r) : w.Resolved e? r := by
  unfold getComplSched at h
  split at h
  · exact (recurse_eq_some_iff.1 h).fixed
  · rename_i hn
    split at h
    · rename_i hc
      cases h
      obtain ⟨ht, _, _⟩ := hc
      subst ht
      exact Or.inl hn
    · cases h

/-- A resolved scheduler is its own value completion scheduler, when asked
with an environment. -/
theorem getComplSched_value_of_resolved {r : O} {e : Env Q β}
    (hs : w.isSched r = true) (hr : w.Resolved (some e) r) :
    w.getComplSched .value r (some e) = some r := by
  have hrec : w.recurse (some e) r = some r :=
    recurse_eq_some_iff.2 (Recurse.stop hr)
  rcases hr with hf | hf
  · unfold next at hf
    simp [getComplSched, hf, hs]
  · unfold next at hf
    simp [getComplSched, hf, hrec]

/-- **A completion scheduler is its own value completion scheduler**, when
asked with an environment. This holds for every tag. -/
theorem getComplSched_idem {t : Tag} {o r : O} {e : Env Q β}
    (h : w.getComplSched t o (some e) = some r) :
    w.getComplSched .value r (some e) = some r :=
  getComplSched_value_of_resolved (getComplSched_isSched h)
    (getComplSched_resolved h)

/-- **Only the value tag has a default.** An object has an error or stopped
completion scheduler only if it answers the query itself. -/
theorem getComplSched_eq_none {t : Tag} {o : O} {e? : Option (Env Q β)}
    (h : w.complSched t o e? = none) (ht : t ≠ .value) :
    w.getComplSched t o e? = none := by
  simp [getComplSched, h, ht]

variable (w)

/-! ### The draft's default

`[exec.get.compl.sched]`/5 gives every scheduler, asked with an environment,
itself as the completion scheduler for *every* tag it has no answer for. -/

/-- `get_completion_scheduler<t>(o, envs...)` as the draft has it. -/
noncomputable def getComplSchedDraft (t : Tag) (o : O)
    (e? : Option (Env Q β)) : Option O :=
  match w.complSched t o e? with
  | some o₁ => w.recurse e? o₁
  | none => if w.isSched o && e?.isSome then some o else none

variable {w}

/-- For the value tag, the draft's version agrees. -/
theorem getComplSchedDraft_value (o : O) (e? : Option (Env Q β)) :
    w.getComplSchedDraft .value o e? = w.getComplSched .value o e? := by
  cases hn : w.complSched .value o e? with
  | some o₁ => simp only [getComplSchedDraft, getComplSched, hn]
  | none => simp [getComplSchedDraft, getComplSched, hn]

/-- When the object answers the query, the draft's version agrees. -/
theorem getComplSchedDraft_of_answer {t : Tag} {o o₁ : O}
    {e? : Option (Env Q β)} (ha : w.complSched t o e? = some o₁) :
    w.getComplSchedDraft t o e? = w.getComplSched t o e? := by
  simp only [getComplSchedDraft, getComplSched, ha]

/-- **In the draft, every scheduler asked with an environment has a completion
scheduler for every tag**, whatever its schedule-sender can complete with. -/
theorem getComplSchedDraft_of_sched (t : Tag) {o : O} (e : Env Q β)
    (hs : w.isSched o = true) (hn : w.complSched t o (some e) = none) :
    w.getComplSchedDraft t o (some e) = some o := by
  simp [getComplSchedDraft, hn, hs]

variable (w)

/-! ### `get_completion_domain` -/

/-- `get_completion_domain<t>(o, envs...)` for a completion tag `t`: the
object's answer; else its `t` completion scheduler's answer about value
completions; else `default_domain`, when the object has a `t` completion
scheduler and an environment was supplied.

The draft gives that default to schedulers only, and for every tag
(cplusplus/sender-receiver#366, #391). -/
noncomputable def complDomainOf (t : Tag) (o : O) (e? : Option (Env Q β)) :
    Option (Dom D) :=
  match w.complDomain (some t) o e? with
  | some d => some d
  | none =>
    match (w.getComplSched t o e?).bind
        (fun s => w.complDomain (some .value) s e?) with
    | some d => some d
    | none =>
      if (w.getComplSched t o e?).isSome = true ∧ e?.isSome = true then
        some (.tag w.defaultDomain)
      else none

/-- `get_completion_domain<t>(o, envs...)`, where `t? = none` is the tag
`void`: the object's answer for `void`, else as for `set_value_t`. -/
noncomputable def getComplDomain :
    Option Tag → O → Option (Env Q β) → Option (Dom D)
  | some t, o, e? => w.complDomainOf t o e?
  | none, o, e? =>
    match w.complDomain none o e? with
    | some d => some d
    | none => w.complDomainOf .value o e?

variable {w}

/-- **An object with a completion scheduler for a tag, asked with an
environment, has a completion domain for it.** -/
theorem complDomainOf_of_sched {t : Tag} {o : O} (e : Env Q β)
    (hk : (w.getComplSched t o (some e)).isSome = true) :
    ∃ d, w.complDomainOf t o (some e) = some d := by
  unfold complDomainOf
  split
  · exact ⟨_, rfl⟩
  · split
    · exact ⟨_, rfl⟩
    · exact ⟨.tag w.defaultDomain, by simp [hk]⟩

/-- A scheduler asked with an environment has a value completion domain, if
the chase from it ends. -/
theorem complDomainOf_sched {o : O} (e : Env Q β)
    (hk : (w.getComplSched .value o (some e)).isSome = true) :
    ∃ d, w.complDomainOf .value o (some e) = some d :=
  complDomainOf_of_sched e hk

/-- An object has a completion domain for a tag only if it answers the
query itself, or has a completion scheduler for that tag. -/
theorem complDomainOf_eq_none {t : Tag} {o : O} {e? : Option (Env Q β)}
    (h : w.complDomain (some t) o e? = none)
    (hs : w.getComplSched t o e? = none) :
    w.complDomainOf t o e? = none := by
  simp [complDomainOf, h, hs]

/-- Without its own answer for `void`, an object's `void` completion domain is
its value completion domain. -/
theorem getComplDomain_void {o : O} {e? : Option (Env Q β)}
    (h : w.complDomain none o e? = none) :
    w.getComplDomain none o e? = w.getComplDomain (some .value) o e? := by
  simp only [getComplDomain, h]

variable (w)

/-! ### `get_scheduler`, `get_start_scheduler` and `get_domain` -/

/-- `get_start_scheduler(env)`: the environment's own answer. There is no
fallback. -/
def getStartScheduler (e : Env Q β) : Option O :=
  (e w.getStartSchedulerQ).map w.toStartSched

variable [DecidableEq Q]

/-- `HIDE-SCHED(env)`: the environment without `get_scheduler`, `get_domain`
and `get_start_scheduler`. The draft hides only the first two. -/
def hideSched (e : Env Q β) : Env Q β :=
  Env.fwd
    (fun q => !(decide (q = w.getSchedulerQ) || decide (q = w.getDomainQ)
      || decide (q = w.getStartSchedulerQ))) e

/-- `get_scheduler(env)`: the value completion scheduler of the scheduler the
environment holds, asked with `HIDE-SCHED(env)`. -/
noncomputable def getScheduler (e : Env Q β) : Option O :=
  (e w.getSchedulerQ).bind fun v =>
    w.getComplSched .value (w.toSched v) (some (w.hideSched e))

/-- `get_domain(env)`: the environment's own answer; else the value completion
domain of `get_start_scheduler(env)`, asked with `HIDE-SCHED(env)`; else
`default_domain`. The draft goes through `get_scheduler(env)` instead. -/
noncomputable def getDomain (e : Env Q β) : Dom D :=
  match e w.getDomainQ with
  | some v => w.toDomain v
  | none =>
    match (w.getStartScheduler e).bind fun s =>
        w.getComplDomain (some .value) s (some (w.hideSched e)) with
    | some d => d
    | none => .tag w.defaultDomain

variable {w}

@[simp] theorem hideSched_getSchedulerQ (e : Env Q β) :
    w.hideSched e w.getSchedulerQ = none := by
  simp [hideSched, Env.fwd]

@[simp] theorem hideSched_getDomainQ (e : Env Q β) :
    w.hideSched e w.getDomainQ = none := by
  simp [hideSched, Env.fwd]

@[simp] theorem hideSched_getStartSchedulerQ (e : Env Q β) :
    w.hideSched e w.getStartSchedulerQ = none := by
  simp [hideSched, Env.fwd]

/-- Every other query passes through `HIDE-SCHED`. -/
theorem hideSched_of_ne (e : Env Q β) {q : Q} (h₁ : q ≠ w.getSchedulerQ)
    (h₂ : q ≠ w.getDomainQ) (h₃ : q ≠ w.getStartSchedulerQ) :
    w.hideSched e q = e q := by
  simp [hideSched, Env.fwd, h₁, h₂, h₃]

/-- The result of `get_scheduler` is a scheduler. -/
theorem getScheduler_isSched {e : Env Q β} {s : O}
    (h : w.getScheduler e = some s) : w.isSched s = true := by
  unfold getScheduler at h
  cases hv : e w.getSchedulerQ with
  | none => rw [hv] at h; cases h
  | some v =>
    rw [hv] at h
    exact getComplSched_isSched h

/-- An environment with no scheduler has no `get_scheduler`. -/
theorem getScheduler_of_none {e : Env Q β} (h : e w.getSchedulerQ = none) :
    w.getScheduler e = none := by
  simp [getScheduler, h]

/-- The environment's own domain wins. -/
theorem getDomain_of_member {e : Env Q β} {v : β w.getDomainQ}
    (h : e w.getDomainQ = some v) : w.getDomain e = w.toDomain v := by
  simp [getDomain, h]

/-- An environment with neither a domain nor a start scheduler is in the
default domain. -/
theorem getDomain_default {e : Env Q β} (hd : e w.getDomainQ = none)
    (hs : e w.getStartSchedulerQ = none) :
    w.getDomain e = .tag w.defaultDomain := by
  simp [getDomain, hd, getStartScheduler, hs]

/-- So `HIDE-SCHED(env)` is always in the default domain, and has neither
scheduler. -/
theorem getDomain_hideSched (e : Env Q β) :
    w.getDomain (w.hideSched e) = .tag w.defaultDomain :=
  getDomain_default (hideSched_getDomainQ e) (hideSched_getStartSchedulerQ e)

theorem getScheduler_hideSched (e : Env Q β) :
    w.getScheduler (w.hideSched e) = none :=
  getScheduler_of_none (hideSched_getSchedulerQ e)

theorem getStartScheduler_hideSched (e : Env Q β) :
    w.getStartScheduler (w.hideSched e) = none := by
  simp [getStartScheduler]

/-- An environment with a start scheduler but no domain of its own is in that
scheduler's value completion domain, which exists if the chase from the
scheduler ends. -/
theorem getDomain_of_start {e : Env Q β} {v : β w.getStartSchedulerQ}
    (hd : e w.getDomainQ = none) (hs : e w.getStartSchedulerQ = some v)
    (hk : (w.getComplSched .value (w.toStartSched v)
      (some (w.hideSched e))).isSome = true) :
    w.complDomainOf .value (w.toStartSched v) (some (w.hideSched e))
      = some (w.getDomain e) := by
  obtain ⟨d, hdom⟩ := complDomainOf_sched (w := w) (w.hideSched e) hk
  simp [getDomain, hd, getStartScheduler, hs, getComplDomain, hdom]

/-- **`get_domain` does not depend on `get_scheduler`.** Two environments that
differ only in their answer to `get_scheduler` are in the same domain. -/
theorem getDomain_congr {e e' : Env Q β}
    (h : ∀ q, q ≠ w.getSchedulerQ → e q = e' q)
    (h₁ : w.getDomainQ ≠ w.getSchedulerQ)
    (h₂ : w.getStartSchedulerQ ≠ w.getSchedulerQ) :
    w.getDomain e = w.getDomain e' := by
  have hh : w.hideSched e = w.hideSched e' := by
    funext q
    rcases Classical.em (q = w.getSchedulerQ) with hq | hq
    · subst hq
      simp
    · simp only [hideSched, Env.fwd]
      rw [h q hq]
  unfold getDomain getStartScheduler
  rw [hh, h _ h₁, h _ h₂]

/-! ### `inline_scheduler`  (`[exec.inline.scheduler]`, *`inline-attrs`*)

`inline_scheduler` completes wherever its operation was started. Given an
environment, it names the environment's start scheduler as its value
completion scheduler and the environment's domain as its value completion
domain, and it answers nothing else. (The draft has `get_scheduler(env)` where
this has the start scheduler.) -/

variable (w)

/-- What the scheduler `i` answers, if it is `inline_scheduler`. -/
structure InlineLaws (i : O) : Prop where
  isSched : w.isSched i = true
  /-- Given an environment, its value completion scheduler is
  `get_start_scheduler(env)`. -/
  complSched_env : ∀ e, w.complSched .value i (some e) = w.getStartScheduler e
  /-- Without an environment it names none. -/
  complSched_none : w.complSched .value i none = none
  /-- It has no answer for the error and stopped tags. -/
  complSched_error : ∀ e?, w.complSched .error i e? = none
  complSched_stopped : ∀ e?, w.complSched .stopped i e? = none
  /-- Given an environment, its value completion domain is
  `get_domain(env)`. -/
  complDomain_env : ∀ e,
    w.complDomain (some .value) i (some e) = some (w.getDomain e)

variable {w}

/-- In an environment with no start scheduler, the inline scheduler's value
completion scheduler is itself. -/
theorem InlineLaws.complSched_of_no_start {i : O} (h : w.InlineLaws i)
    {e : Env Q β} (hs : e w.getStartSchedulerQ = none) :
    w.getComplSched .value i (some e) = some i := by
  have hv : w.complSched .value i (some e) = none := by
    rw [h.complSched_env]
    simp [SchedSpec.getStartScheduler, hs]
  simp [SchedSpec.getComplSched, hv, h.isSched]

/-- **In an environment with a start scheduler, the inline scheduler's value
completion scheduler is the start scheduler, resolved.** The environment's
answer to `get_scheduler` plays no part. -/
theorem InlineLaws.complSched_of_start {i : O} (h : w.InlineLaws i)
    {e : Env Q β} {v : β w.getStartSchedulerQ}
    (hs : e w.getStartSchedulerQ = some v) :
    w.getComplSched .value i (some e)
      = w.recurse (some e) (w.toStartSched v) := by
  have hv : w.complSched .value i (some e) = some (w.toStartSched v) := by
    rw [h.complSched_env]
    simp [SchedSpec.getStartScheduler, hs]
  simp only [SchedSpec.getComplSched, hv]

/-- **The inline scheduler has no error or stopped completion scheduler.** Its
schedule-sender completes only with `set_value_t()`, so it must not advertise
one, and it has no default. -/
theorem InlineLaws.no_error_sched {i : O} (h : w.InlineLaws i)
    (e? : Option (Env Q β)) : w.getComplSched .error i e? = none :=
  getComplSched_eq_none (h.complSched_error e?) (by decide)

theorem InlineLaws.no_stopped_sched {i : O} (h : w.InlineLaws i)
    (e? : Option (Env Q β)) : w.getComplSched .stopped i e? = none :=
  getComplSched_eq_none (h.complSched_stopped e?) (by decide)

/-- **`get_scheduler(env)` is the inline scheduler when that is the
environment's scheduler.** It is not mapped to the start scheduler, because
`HIDE-SCHED` hides `get_start_scheduler`. -/
theorem InlineLaws.scheduler_self {i : O} (h : w.InlineLaws i) {e : Env Q β}
    {v : β w.getSchedulerQ} (hv : e w.getSchedulerQ = some v)
    (hi : w.toSched v = i) : w.getScheduler e = some i := by
  unfold SchedSpec.getScheduler
  rw [hv]
  show w.getComplSched .value (w.toSched v) (some (w.hideSched e)) = some i
  rw [hi]
  exact h.complSched_of_no_start (hideSched_getStartSchedulerQ e)

/-- **An environment started on the inline scheduler, with no domain of its
own, is in the default domain.** The inline scheduler defers to
`get_domain(HIDE-SCHED(env))`, and that is where the question ends. -/
theorem InlineLaws.domain_of_start {i : O} (h : w.InlineLaws i) {e : Env Q β}
    {v : β w.getStartSchedulerQ} (hd : e w.getDomainQ = none)
    (hs : e w.getStartSchedulerQ = some v) (hi : w.toStartSched v = i) :
    w.getDomain e = .tag w.defaultDomain := by
  have hk : (w.getComplSched .value (w.toStartSched v)
      (some (w.hideSched e))).isSome = true := by
    rw [hi, h.complSched_of_no_start (hideSched_getStartSchedulerQ e)]
    rfl
  have h1 := SchedSpec.getDomain_of_start hd hs hk
  rw [hi] at h1
  have h2 : w.complDomainOf .value i (some (w.hideSched e))
      = some (.tag w.defaultDomain) := by
    simp [SchedSpec.complDomainOf, h.complDomain_env, getDomain_hideSched]
  rw [h2] at h1
  exact (Option.some.inj h1).symm

/-! ### Requirements on schedulers  (`[exec.sched]`/5-6) -/

variable (w)

/-- `schedAttrs s` is `get_env(schedule(s))`, the attributes of the
scheduler's schedule-sender. -/
structure SchedulerLaws (schedAttrs : O → O) : Prop where
  /-- If the schedule-sender names a value completion scheduler without an
  environment, it is the scheduler itself. -/
  self : ∀ s r, w.isSched s = true →
    w.getComplSched .value (schedAttrs s) none = some r → r = s
  /-- A scheduler and its schedule-sender agree on completion schedulers. -/
  sched_eq : ∀ s t e?, w.isSched s = true →
    w.getComplSched t s e? = w.getComplSched t (schedAttrs s) e?
  /-- A scheduler and its schedule-sender agree on completion domains. The
  draft says "the same type"; this asks for interchangeable types
  (`Dom.Equiv`), since the form of an indeterminate domain is not
  canonical. -/
  domain_eq : ∀ s t? e?, w.isSched s = true →
    Dom.OptEquiv (w.getComplDomain t? s e?)
      (w.getComplDomain t? (schedAttrs s) e?)

variable {w}

omit [DecidableEq Q] in
/-- **Without an environment, a scheduler cannot name another scheduler as its
value completion scheduler.** If it names one, and the chase from it ends,
the two requirements together force it to be the scheduler itself. -/
theorem SchedulerLaws.next_self {schedAttrs : O → O}
    (h : w.SchedulerLaws schedAttrs) {s s₂ r : O} (hs : w.isSched s = true)
    (h2 : w.complSched .value s none = some s₂)
    (hr : w.Recurse none s₂ r) : s₂ = s := by
  have h1 : w.getComplSched .value s none = some r := by
    simp only [getComplSched, h2]
    exact recurse_eq_some_iff.2 hr
  rw [h.sched_eq s .value none hs] at h1
  have hrs := h.self s r hs h1
  subst hrs
  rcases hr.fixed with hf | hf
  · unfold next at hf
    rw [h2] at hf
    cases hf
  · unfold next at hf
    rw [h2] at hf
    exact Option.some.inj hf

end SchedSpec

/-! ### Where completions happen
(`[exec.get.compl.sched]`/6-7, `[exec.get.compl.domain]`/3-4, `[exec.sched]`/6)

The completion queries are promises about where a sender's completions
happen. The draft has three rules about them, and they are requirements on
senders and schedulers:

1. A sender advertises no completion scheduler, and no completion domain, for
   a tag it has no completion signature for.
2. If it advertises a completion scheduler for a tag, every completion with
   that tag happens on that scheduler's execution resource. If it advertises a
   completion domain, every such completion happens on a resource in that
   domain.
3. A scheduler and its schedule-sender agree on the completion queries
   (`SchedulerLaws`).

`Completions` holds the facts the rules are about. -/

/-- The completion tag of a completion, or of a completion signature. -/
def Completion.tag {V E : Type} : Completion V E → Tag
  | .value _ => .value
  | .error _ => .error
  | .stopped => .stopped

/-- The signature set has a signature for the tag
(`count-of(Tag()) != 0`). -/
def Sigs.hasTag {T : Type} (a : Sigs T) (t : Tag) : Prop :=
  ∃ c, c ∈ a.list ∧ c.tag = t

/-- Senders, what they can complete with, and where. -/
structure Completions (S O Q : Type) (β : Q → Type) (D R E T : Type) where
  /-- `get_env(sndr)`. -/
  attrs : S → O
  /-- How the sender types answer `get_completion_signatures`. -/
  senders : SenderSpec S E T
  /-- The type of an environment. -/
  envType : Env Q β → E
  /-- Connected to a receiver with this environment, the sender's operation
  can send a completion with this tag on an execution agent of this
  resource. -/
  completes : S → Env Q β → Tag → R → Prop
  /-- A scheduler's associated execution resource. -/
  resource : O → R
  /-- An execution resource's associated domain tag. -/
  domainOf : R → D

/-- The sender's completion signatures for `envs...`, if they are well-formed,
have a signature for the tag. As in the draft, a sender whose signatures are
not well-formed for `envs...` does not break rule 1. -/
def Completions.hasSig {S O Q D R E T : Type} {β : Q → Type}
    (k : Completions S O Q β D R E T) (s : S) (e? : Option (Env Q β))
    (t : Tag) : Prop :=
  ∀ a, k.senders.getSigs s (e?.map k.envType) = .sigs a → a.hasTag t

namespace SchedSpec

variable {S O Q D R E T : Type} {β : Q → Type} (w : SchedSpec O Q β D)

/-- Rules 1 and 2. In each, `e?` is the pack `envs...` the query was asked
with, and `e` is the environment of the receiver the sender is connected to:
either no environment was supplied, or it was that one.

For a domain, the draft says the resource's domain tag *is* the advertised
one. That cannot be met when the advertised domain is a `COMMON-DOMAIN` of
several tags: no resource has an `indeterminate_domain`, or a common type of
related tags, as its tag (cplusplus/sender-receiver#367). This asks that the
advertised domain cover the resource's tag. `ct` is the `common_type` of
`Domain.lean`. -/
structure CompletionLaws (ct : D → D → Option D)
    (k : Completions S O Q β D R E T) : Prop where
  sched_sig : ∀ s e? t r,
    w.getComplSched t (k.attrs s) e? = some r → k.hasSig s e? t
  sched_where : ∀ s e? e t r c, (e? = none ∨ e? = some e) →
    w.getComplSched t (k.attrs s) e? = some r → k.completes s e t c →
    c = k.resource r
  domain_sig : ∀ s e? t d,
    w.getComplDomain (some t) (k.attrs s) e? = some d → k.hasSig s e? t
  domain_where : ∀ s e? e t d c, (e? = none ∨ e? = some e) →
    w.getComplDomain (some t) (k.attrs s) e? = some d → k.completes s e t c →
    d.Covers ct (k.domainOf c)

variable {w} {ct : D → D → Option D}

/-- If a sender advertises both a completion scheduler and a completion domain
for a tag, and can complete with that tag, the domain covers the scheduler's
resource. -/
theorem CompletionLaws.resource_in_domain {k : Completions S O Q β D R E T}
    (hk : w.CompletionLaws ct k) {s : S} {e? : Option (Env Q β)}
    {e : Env Q β} {t : Tag} {r : O} {d : Dom D} {c : R}
    (he : e? = none ∨ e? = some e)
    (hr : w.getComplSched t (k.attrs s) e? = some r)
    (hd : w.getComplDomain (some t) (k.attrs s) e? = some d)
    (hc : k.completes s e t c) :
    d.Covers ct (k.domainOf (k.resource r)) := by
  have h1 := hk.sched_where s e? e t r c he hr hc
  have h2 := hk.domain_where s e? e t d c he hd hc
  rw [h1] at h2
  exact h2

/-- **A scheduler advertises a completion scheduler for a tag only if its
schedule-sender can complete with that tag, and then every such completion
happens there.** This is rules 1 and 2 carried from the schedule-sender to the
scheduler by rule 3. -/
theorem CompletionLaws.of_scheduler [DecidableEq Q]
    {k : Completions S O Q β D R E T} (hk : w.CompletionLaws ct k)
    {schedule : O → S}
    (hl : w.SchedulerLaws (fun s => k.attrs (schedule s)))
    {s r : O} {t : Tag} {e? : Option (Env Q β)} (hs : w.isSched s = true)
    (h : w.getComplSched t s e? = some r) :
    k.hasSig (schedule s) e? t ∧
      ∀ e c, (e? = none ∨ e? = some e) → k.completes (schedule s) e t c →
        c = k.resource r := by
  rw [hl.sched_eq s t e? hs] at h
  exact ⟨hk.sched_sig _ _ _ _ h,
    fun e c he hc => hk.sched_where _ _ _ _ _ _ he h hc⟩

/-- **A scheduler whose schedule-sender has no signature for a tag has no
completion scheduler for it.**

The draft's default cannot meet this: by `getComplSchedDraft_of_sched` it
gives every scheduler, asked with an environment, a completion scheduler for
every tag. So with the draft's default, the three rules can hold only if every
schedule-sender can complete with `set_error_t` and `set_stopped_t`. -/
theorem CompletionLaws.scheduler_none [DecidableEq Q]
    {k : Completions S O Q β D R E T} (hk : w.CompletionLaws ct k)
    {schedule : O → S}
    (hl : w.SchedulerLaws (fun s => k.attrs (schedule s)))
    {s : O} {t : Tag} {e? : Option (Env Q β)} (hs : w.isSched s = true)
    (hn : ¬ k.hasSig (schedule s) e? t) : w.getComplSched t s e? = none := by
  cases h : w.getComplSched t s e? with
  | none => rfl
  | some r => exact absurd (hk.of_scheduler hl hs h).1 hn

end SchedSpec

/-! ### The default of `get_completion_scheduler`

The instance below has two schedulers, `true` and `false`; given an
environment, `true` names `false` as its value completion scheduler and says
nothing else. As the draft has it, its error and stopped completion schedulers
are itself: an answer that is not resolved, and that nothing vouches for. With
the default limited to the value tag, it has none. -/

/-- Two schedulers, the first of which names the second as its value
completion scheduler when given an environment. -/
def twoScheds : SchedSpec Bool Unit (fun _ => Unit) Unit where
  isSched := fun _ => true
  complSched := fun t o e =>
    match t, o, e with
    | .value, true, some _ => some false
    | _, _, _ => none
  complSched_isSched := by intros; rfl
  complDomain := fun _ _ _ => none
  getSchedulerQ := ()
  getDomainQ := ()
  getStartSchedulerQ := ()
  toSched := fun _ => true
  toDomain := fun _ => .tag ()
  toStartSched := fun _ => true
  toStartSched_isSched := by intros; rfl
  defaultDomain := ()

/-- Its value completion scheduler is the second scheduler. -/
theorem twoScheds_value (e : Env Unit (fun _ => Unit)) :
    twoScheds.getComplSched .value true (some e) = some false := by
  show twoScheds.recurse (some e) false = some false
  exact SchedSpec.recurse_eq_some_iff.2 (SchedSpec.Recurse.stop (Or.inl rfl))

/-- As the draft has it, its error and stopped completion schedulers are
itself... -/
theorem twoScheds_error_draft (e : Env Unit (fun _ => Unit)) :
    twoScheds.getComplSchedDraft .error true (some e) = some true := by
  simp [SchedSpec.getComplSchedDraft, twoScheds]

theorem twoScheds_stopped_draft (e : Env Unit (fun _ => Unit)) :
    twoScheds.getComplSchedDraft .stopped true (some e) = some true := by
  simp [SchedSpec.getComplSchedDraft, twoScheds]

/-- ...and that answer is not resolved: chasing from it leads to the second
scheduler. -/
theorem twoScheds_draft_not_resolved (e : Env Unit (fun _ => Unit)) :
    ¬ twoScheds.Resolved (some e) true := by
  intro h
  rcases h with h | h <;> cases h

/-- With the default limited to the value tag, it has no error or stopped
completion scheduler. -/
theorem twoScheds_error (e : Env Unit (fun _ => Unit)) :
    twoScheds.getComplSched .error true (some e) = none :=
  SchedSpec.getComplSched_eq_none rfl (by decide)

theorem twoScheds_stopped (e : Env Unit (fun _ => Unit)) :
    twoScheds.getComplSched .stopped true (some e) = none :=
  SchedSpec.getComplSched_eq_none rfl (by decide)

/-! ### The inline laws can be met

`InlineLaws` relates a scheduler's raw answers to `get_domain`, which is
itself defined from the raw answers. The instance below shows the laws are not
vacuous: `true` is the inline scheduler and `false` is an ordinary one. -/

/-- The three scheduler-related environment queries. -/
inductive SchedQuery where
  | scheduler
  | domain
  | startScheduler
  deriving DecidableEq

/-- What each of them yields: a scheduler, or a domain. -/
abbrev SchedQuery.Ans : SchedQuery → Type
  | .scheduler => Bool
  | .domain => Unit
  | .startScheduler => Bool

/-- An inline scheduler (`true`) and an ordinary scheduler (`false`), with a
single domain. -/
def inlineSpec : SchedSpec Bool SchedQuery SchedQuery.Ans Unit where
  isSched := fun _ => true
  complSched := fun t o e? =>
    match t, o, e? with
    | .value, true, some e => e .startScheduler
    | _, _, _ => none
  complSched_isSched := by intros; rfl
  complDomain := fun t? o e? =>
    match t?, o, e? with
    | some .value, true, some _ => some (.tag ())
    | _, _, _ => none
  getSchedulerQ := .scheduler
  getDomainQ := .domain
  getStartSchedulerQ := .startScheduler
  toSched := fun v => v
  toDomain := fun _ => .tag ()
  toStartSched := fun v => v
  toStartSched_isSched := by intros; rfl
  defaultDomain := ()

/-- Every raw completion-domain answer in the instance is the one domain. -/
theorem inlineSpec_complDomain {t? : Option Tag} {o : Bool}
    {e? : Option (Env SchedQuery SchedQuery.Ans)} {d : Dom Unit}
    (h : inlineSpec.complDomain t? o e? = some d) : d = .tag () := by
  cases t? with
  | none => cases h
  | some t =>
    cases t <;> cases o <;> cases e? <;>
      first
      | exact (Option.some.inj h).symm
      | cases h

/-- So is every completion domain. -/
theorem inlineSpec_complDomainOf {t : Tag} {o : Bool}
    {e? : Option (Env SchedQuery SchedQuery.Ans)} {d : Dom Unit}
    (h : inlineSpec.complDomainOf t o e? = some d) : d = .tag () := by
  unfold SchedSpec.complDomainOf at h
  split at h
  · rename_i d' h'
    cases h
    exact inlineSpec_complDomain h'
  · split at h
    · rename_i d' h'
      cases h
      cases hg : inlineSpec.getComplSched t o e? with
      | none => rw [hg] at h'; cases h'
      | some s => rw [hg] at h'; exact inlineSpec_complDomain h'
    · split at h
      · cases h; rfl
      · cases h

/-- So every environment is in the one domain. -/
theorem inlineSpec_getDomain (e : Env SchedQuery SchedQuery.Ans) :
    inlineSpec.getDomain e = .tag () := by
  unfold SchedSpec.getDomain
  split
  · rfl
  · split
    · rename_i d h
      cases hs : inlineSpec.getStartScheduler e with
      | none => rw [hs] at h; cases h
      | some s => rw [hs] at h; exact inlineSpec_complDomainOf h
    · rfl

/-- The instance's first scheduler meets the inline laws. -/
theorem inlineSpec_laws : inlineSpec.InlineLaws true where
  isSched := rfl
  complSched_env := by
    intro e
    show e .startScheduler = (e .startScheduler).map (fun v => v)
    cases e .startScheduler <;> rfl
  complSched_none := rfl
  complSched_error := fun _ => rfl
  complSched_stopped := fun _ => rfl
  complDomain_env := by
    intro e
    rw [inlineSpec_getDomain]
    rfl

end StdExec
