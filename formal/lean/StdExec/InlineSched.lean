import StdExec.Lookup

/-!
# `inline_scheduler` as a scheduler object

`[exec.inline.scheduler]`/1, *`inline-attrs`* (`[exec.snd.expos]`).

`SchedQueries.lean` says what `inline_scheduler` answers (`InlineLaws`) and
shows the laws can be met by a toy instance with one domain. `Lookup.lean`
builds the queryable objects of the sender model, with ordinary schedulers
only. This module adds `inline_scheduler` to those objects: the schedulers
are `Option Sch`, where `none` is `inline_scheduler`.

* `lookupInline`: the raw answers. An ordinary scheduler answers as in
  `lookupSpec`. `inline_scheduler` answers
  `get_completion_scheduler<set_value_t>` with the environment's start
  scheduler and `get_completion_domain<set_value_t>` with `inlineDomain`,
  and nothing without an environment.
* `getDomain_inline`: `inlineDomain` is `get_domain(env)`. So the raw
  answer is the one *`inline-attrs`* is specified to give, and
  `inlineLaws`: **the object meets `InlineLaws`**.
* `inline_complSched`: started on an ordinary scheduler, its value
  completion scheduler is that scheduler. `inline_complDomain`: its value
  completion domain is `get_domain(env)`.
* `inline_sched_just`, `inline_dom_just`: **these are the two columns of
  `Beh.just`**, which is how the sender modules treat its schedule-sender.
* `inline_complSched_self`: in an environment whose start scheduler is
  `inline_scheduler` itself the lookup ends there, and
  `inline_domain_self`: such an environment, with no domain of its own, is
  in `default_domain`.

## Baseline

As `Lookup.lean`: the draft as amended by cplusplus/sender-receiver#365,
#366, #367, #377, #378, #379, #380 and #391. In particular *`inline-attrs`*
reads `get_start_scheduler(env)`, not `get_scheduler(env)`.
-/

namespace StdExec

section Inline

variable {Sch D : Type}

/-- `get_domain(env)` in closed form, when schedulers are `Option Sch` and
`none` is `inline_scheduler`. -/
def inlineDomain (sd : Sch → Option D) (dflt : D)
    (v : LEnv (Option Sch) D) : Dom D :=
  match v .domain, v .startScheduler with
  | some d, _ => d
  | none, some (some s) => .tag ((sd s).getD dflt)
  | none, _ => .tag dflt

/-- The raw answers, with `inline_scheduler` as the scheduler `none`. -/
def lookupInline (sd : Sch → Option D) (dflt : D) :
    SchedSpec (Obj (Option Sch) D) LQ (LQ.Ans (Option Sch) D) D where
  isSched o :=
    match o with
    | .sch _ => true
    | .attrs _ => false
  complSched t o e? :=
    match o with
    | .sch (some s) => if t = Tag.value then some (.sch (some s)) else none
    | .sch none =>
      if t = Tag.value then e?.bind fun v => (v .startScheduler).map .sch
      else none
    | .attrs a => (a.sched (e?.map StartEnv.ofEnv) t).map .sch
  complSched_isSched := by
    intro t o e r h
    cases o with
    | sch s =>
      cases s with
      | some s =>
        simp only at h
        split at h
        · cases h
          rfl
        · cases h
      | none =>
        simp only at h
        split at h
        · cases e with
          | none => cases h
          | some v =>
            obtain ⟨s, _, rfl⟩ := Option.map_eq_some_iff.1 h
            rfl
        · cases h
    | attrs a =>
      obtain ⟨s, _, rfl⟩ := Option.map_eq_some_iff.1 h
      rfl
  complDomain t? o e? :=
    match o with
    | .sch (some s) => if t? = some Tag.value then (sd s).map .tag else none
    | .sch none =>
      if t? = some Tag.value then e?.map (inlineDomain sd dflt) else none
    | .attrs a => a.dom (e?.map StartEnv.ofEnv) t?
  getSchedulerQ := .scheduler
  getDomainQ := .domain
  getStartSchedulerQ := .startScheduler
  toSched := .sch
  toDomain := fun d => d
  toStartSched := .sch
  toStartSched_isSched := fun _ => rfl
  defaultDomain := dflt

variable {sd : Sch → Option D} {dflt : D}

/-- An ordinary scheduler names itself. -/
theorem recurse_ord (e? : Option (LEnv (Option Sch) D)) (s : Sch) :
    (lookupInline sd dflt).recurse e? (.sch (some s)) = some (.sch (some s))
    :=
  SchedSpec.recurse_eq_some_iff.2 (.stop (.inr (by simp [SchedSpec.next,
    lookupInline])))

/-- Its value completion domain is its own answer, else `default_domain`,
as in `lookupSpec`. -/
theorem getComplDomain_ord (s : Sch) (v : LEnv (Option Sch) D) :
    (lookupInline sd dflt).getComplDomain (some .value) (.sch (some s))
      (some v) = some (.tag ((sd s).getD dflt)) := by
  show (lookupInline sd dflt).complDomainOf .value (.sch (some s)) (some v)
    = _
  have hraw : ∀ e?, (lookupInline sd dflt).complDomain (some .value)
      (.sch (some s)) e? = (sd s).map .tag := fun _ => by simp [lookupInline]
  have hk : (lookupInline sd dflt).getComplSched .value (.sch (some s))
      (some v) = some (.sch (some s)) := by
    have h : (lookupInline sd dflt).complSched .value (.sch (some s))
        (some v) = some (.sch (some s)) := by simp [lookupInline]
    simp only [SchedSpec.getComplSched, h]
    exact recurse_ord _ s
  unfold SchedSpec.complDomainOf
  rw [hraw, hk]
  cases h : sd s with
  | some d => rfl
  | none =>
    simp [hraw, h]
    rfl

/-- **`inlineDomain` is `get_domain(env)`.** -/
theorem getDomain_inline (v : LEnv (Option Sch) D) :
    (lookupInline sd dflt).getDomain v = inlineDomain sd dflt v := by
  have hq : v (lookupInline sd dflt).getDomainQ = v .domain := rfl
  have hst : (lookupInline sd dflt).getStartScheduler v
      = (v .startScheduler).map .sch := rfl
  unfold SchedSpec.getDomain inlineDomain
  rw [hq, hst]
  cases hd : v .domain with
  | some d => rfl
  | none =>
    cases hs : v .startScheduler with
    | none => rfl
    | some o =>
      cases o with
      | some s =>
        simp only [Option.map_some, Option.bind_some, getComplDomain_ord]
      | none =>
        have hin : (lookupInline sd dflt).getComplDomain (some .value)
            (.sch none) (some ((lookupInline sd dflt).hideSched v))
            = some (.tag dflt) := by
          show (lookupInline sd dflt).complDomainOf .value (.sch none)
            (some ((lookupInline sd dflt).hideSched v)) = some (.tag dflt)
          have hraw : (lookupInline sd dflt).complDomain (some .value)
              (.sch none) (some ((lookupInline sd dflt).hideSched v))
              = some (.tag dflt) := by
            simp [lookupInline, inlineDomain, SchedSpec.hideSched, Env.fwd]
          unfold SchedSpec.complDomainOf
          rw [hraw]
        simp only [Option.map_some, Option.bind_some, hin]

/-- **The object meets the inline laws.** -/
theorem inlineLaws : (lookupInline sd dflt).InlineLaws (.sch none) where
  isSched := rfl
  complSched_env := by
    intro e
    simp [lookupInline, SchedSpec.getStartScheduler]
  complSched_none := by simp [lookupInline]
  complSched_error := fun _ => by simp [lookupInline]
  complSched_stopped := fun _ => by simp [lookupInline]
  complDomain_env := by
    intro e
    rw [getDomain_inline]
    simp [lookupInline]

/-- **Started on an ordinary scheduler, `inline_scheduler` completes on
it.** -/
theorem inline_complSched {v : LEnv (Option Sch) D} {s : Sch}
    (h : v .startScheduler = some (some s)) :
    (lookupInline sd dflt).getComplSched .value (.sch none) (some v)
      = some (.sch (some s)) := by
  rw [(inlineLaws (sd := sd) (dflt := dflt)).complSched_of_start h]
  exact recurse_ord _ s

/-- **Its value completion domain is `get_domain(env)`.** -/
theorem inline_complDomain (v : LEnv (Option Sch) D) :
    (lookupInline sd dflt).getComplDomain (some .value) (.sch none) (some v)
      = some ((lookupInline sd dflt).getDomain v) := by
  show (lookupInline sd dflt).complDomainOf .value (.sch none) (some v) = _
  unfold SchedSpec.complDomainOf
  rw [(inlineLaws (sd := sd) (dflt := dflt)).complDomain_env]

/-- In an environment whose start scheduler is `inline_scheduler`, the
lookup ends at `inline_scheduler`: it names itself. -/
theorem inline_complSched_self {v : LEnv (Option Sch) D}
    (h : v .startScheduler = some none) :
    (lookupInline sd dflt).getComplSched .value (.sch none) (some v)
      = some (.sch none) := by
  rw [(inlineLaws (sd := sd) (dflt := dflt)).complSched_of_start h]
  exact SchedSpec.recurse_eq_some_iff.2 (.stop (.inr (by
    simp [SchedSpec.next, lookupInline, h])))

/-- Such an environment, with no domain of its own, is in
`default_domain`. -/
theorem inline_domain_self {v : LEnv (Option Sch) D}
    (hd : v .domain = none) (h : v .startScheduler = some none) :
    (lookupInline sd dflt).getDomain v = .tag dflt := by
  rw [getDomain_inline]
  simp [inlineDomain, hd, h]

/-! ### Its schedule-sender is `Beh.just` -/

/-- An environment of the sender model, with its schedulers among the
ordinary ones. -/
def StartEnv.lift (e : StartEnv Sch D) : LEnv (Option Sch) D := fun q =>
  match q with
  | .scheduler => none
  | .domain => e.dom
  | .startScheduler => e.start.map some
  | .stopToken => some e.stop

variable {R : Type}

/-- **`inline_scheduler` names the completion scheduler that `Beh.just`
advertises**: the start scheduler, when the environment has one. -/
theorem inline_sched_just (p : Places Sch R D) (dfl : Option D)
    (e : StartEnv Sch D) {s : Sch} (h : e.start = some s) :
    (lookupInline sd dflt).getComplSched .value (.sch none) (some e.lift)
      = ((Beh.just p dfl .value).sched e .value).map
          (fun s => .sch (some s)) := by
  have hl : e.lift .startScheduler = some (some s) := by
    simp [StartEnv.lift, h]
  rw [inline_complSched hl]
  simp [Beh.just, h]

/-- **And the completion domain that `Beh.just` advertises**, when every
scheduler answers with the domain of its resource. -/
theorem inline_dom_just (p : Places Sch R D) (e : StartEnv Sch D) :
    (lookupInline (fun s => some (p.dom s)) dflt).getComplDomain
        (some .value) (.sch none) (some e.lift)
      = (Beh.just p (some dflt) .value).dom e .value := by
  rw [inline_complDomain, getDomain_inline]
  cases hd : e.dom <;> cases hs : e.start <;>
    simp [Beh.just, StartEnv.getDomain, inlineDomain, StartEnv.lift, hd, hs]

end Inline

end StdExec
