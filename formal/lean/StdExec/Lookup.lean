import StdExec.Coherent

/-!
# The modeled senders, through the queries
(`[exec.get.compl.sched]`, `[exec.get.compl.domain]`, `[exec.get.domain]`,
`[exec.sched]`/6, `[exec.snd.general]`/3-4)

`SchedQueries.lean` models how the completion queries find an answer: the
queryable object's own answer first, then the fallbacks. The sender modules
(`Let.lean` onward) state what each sender advertises as a finished table,
`Beh.sched` and `Beh.dom`, and what an environment says as `StartEnv`. This
module joins the two: it builds the raw answers of the queryable objects
from those tables, and proves what the queries then return.

## The objects

* `Obj.sch s`: a scheduler. It names itself as its value completion
  scheduler, and answers `get_completion_domain<set_value_t>` with `sd s`,
  if that is given. In `lookup p dflt` every scheduler answers with the
  domain of its resource.
* `Obj.attrs a`: the attributes of a sender, with raw answers `a : Raw`.
  `Raw.full b` answers everything in the tables of `b`. `Raw.min b` answers
  `get_completion_domain` only for the tags that have no completion
  scheduler. `Raw.ofAlgo` adds the answer for the tag `void`
  (`Dispatch.lean`). `Raw.schedOnly s` answers one query: its value
  completion scheduler is `s`.

`StartEnv.toEnv` is the environment as the queries see it.

## Results

* `getDomain_toEnv`: `get_domain(env)` is `StartEnv.getDomain`.
* `getComplSched_full`, `getComplDomain_full`: the queries return the
  tables. For the domain this needs the table to be coherent
  (`Coherent.lean`), because the queries cannot return "a completion
  scheduler and no completion domain".
* `getComplSched_min`, `getComplDomain_min`: **a coherent sender has to
  answer `get_completion_domain<Tag>` only for the tags it has no completion
  scheduler for.** The rest comes from the completion scheduler.
* `schedOnly_sched`, `schedOnly_dom`: `schedule(sch)` needs to answer one
  query. `schedulerLaws_schedOnly`: then every scheduler and its
  schedule-sender agree on every completion query (`[exec.sched]`/6).
* `getComplDomain_void`: the lookup for `void` is `Algo.completionDomain`.
* `envMandate_iff`, `attrsMandate_iff`: **the two *Mandates* proposed in
  cplusplus/sender-receiver#387 are exactly coherence** of what the queries
  return. `attrsMandate_full`, `attrsMandate_of_coherent`: every coherent
  table passes, so every sender of the model does in an environment that
  passes. `attrsMandate_min`: a sender that never answers both queries for
  one tag passes whatever it is. `exGeneral_envMandate`: the environment of
  `Coherent.lean` that is true and not coherent does not pass.
* `Beh.Static` and the `*_static` theorems: **no sender of the model
  advertises a completion scheduler or domain for a tag it has no
  completion signature for**, whatever the environment. For the senders
  built from a join (`let`, `upon_*`, `continues_on` over any
  schedule-sender, `affine`, `when_all`) this needs nothing of the children.
* `completionLaws`: the queries, over the tables of any sender that is
  `Lawful`, meet `CompletionLaws`. `Lawful` is `Sound` and `Static`; the
  `*_lawful` theorems give it for each sender that has a soundness theorem.

## A scheduler that does not answer the domain query

As drafted, `[exec.get.compl.domain]`/2 gives `default_domain` to a
scheduler only. A sender that named such a scheduler as a completion
scheduler, and did not answer the domain query itself, had no completion
domain, and so disagreed with the scheduler, which `[exec.sched]`/6
forbids. With the resolution proposed in cplusplus/sender-receiver#391 the
default goes to any object with a completion scheduler for the tag:

* `getComplDomain_sch`: the scheduler's own value completion domain is
  still its answer, else `default_domain`;
* `schedOnly_dom_default`: the sender's is now `default_domain` too;
* `schedulerLaws_schedOnly` needs no assumption about what schedulers
  answer.

## Baseline

The draft as amended by the proposed resolutions of
cplusplus/sender-receiver#365, #366, #367, #377, #378, #379, #380 and
#391. #387 is not assumed: its *Mandates* are what is checked.

## Not modeled

A sender's answers without an environment: `Beh` describes a sender
connected to a receiver. Only `Raw.schedOnly` answers without one.
`inline_scheduler` as a scheduler object is in `InlineSched.lean`; its
schedule-sender is `Beh.just`.
-/

namespace StdExec

/-- The environment queries the lookups read. -/
inductive LQ where
  | scheduler
  | domain
  | startScheduler
  | stopToken
  deriving DecidableEq

/-- What each of them yields. -/
abbrev LQ.Ans (Sch D : Type) : LQ → Type
  | .scheduler => Sch
  | .domain => Dom D
  | .startScheduler => Sch
  | .stopToken => Bool

/-- An environment, as the queries see it. -/
abbrev LEnv (Sch D : Type) := Env LQ (LQ.Ans Sch D)

/-- The raw answers of a sender's attributes: `get_completion_scheduler<t>`
and `get_completion_domain<t>` (`none` for `void`), with or without an
environment. -/
structure Raw (Sch D : Type) where
  sched : Option (StartEnv Sch D) → Tag → Option Sch
  dom : Option (StartEnv Sch D) → Option Tag → Option (Dom D)

/-- A queryable object: a scheduler, or the attributes of a sender. -/
inductive Obj (Sch D : Type) where
  | sch (s : Sch)
  | attrs (a : Raw Sch D)

section Lookup

variable {Sch R D : Type}

/-- The environment with these answers. It has no `get_scheduler`. -/
def StartEnv.toEnv (e : StartEnv Sch D) : LEnv Sch D := fun q =>
  match q with
  | .scheduler => none
  | .domain => e.dom
  | .startScheduler => e.start
  | .stopToken => some e.stop

/-- What an environment says about where its operation is started. Without
a stop token of its own, `get_stop_token` yields `never_stop_token`. -/
def StartEnv.ofEnv (v : LEnv Sch D) : StartEnv Sch D :=
  ⟨v .startScheduler, v .domain, (v .stopToken).getD false⟩

@[simp] theorem StartEnv.ofEnv_toEnv (e : StartEnv Sch D) :
    StartEnv.ofEnv e.toEnv = e := by
  cases e
  rfl

/-- The raw answers. `sd s` is what the scheduler `s` answers to
`get_completion_domain<set_value_t>`, if it answers. -/
def lookupSpec (sd : Sch → Option D) (dflt : D) :
    SchedSpec (Obj Sch D) LQ (LQ.Ans Sch D) D where
  isSched o :=
    match o with
    | .sch _ => true
    | .attrs _ => false
  complSched t o e? :=
    match o with
    | .sch s => if t = Tag.value then some (.sch s) else none
    | .attrs a => (a.sched (e?.map StartEnv.ofEnv) t).map .sch
  complSched_isSched := by
    intro t o e r h
    cases o with
    | sch s =>
      simp only at h
      split at h
      · cases h
        rfl
      · cases h
    | attrs a =>
      obtain ⟨s, _, rfl⟩ := Option.map_eq_some_iff.1 h
      rfl
  complDomain t? o e? :=
    match o with
    | .sch s => if t? = some Tag.value then (sd s).map .tag else none
    | .attrs a => a.dom (e?.map StartEnv.ofEnv) t?
  getSchedulerQ := .scheduler
  getDomainQ := .domain
  getStartSchedulerQ := .startScheduler
  toSched := .sch
  toDomain := fun d => d
  toStartSched := .sch
  toStartSched_isSched := fun _ => rfl
  defaultDomain := dflt

/-- Every scheduler answers with the domain of its resource
(cplusplus/sender-receiver#379). -/
def lookup (p : Places Sch R D) (dflt : D) :
    SchedSpec (Obj Sch D) LQ (LQ.Ans Sch D) D :=
  lookupSpec (fun s => some (p.dom s)) dflt

variable {sd : Sch → Option D} {dflt : D}

@[simp] theorem lookupSpec_default :
    (lookupSpec sd dflt).defaultDomain = dflt := rfl

/-- What an object gets from a completion scheduler: the scheduler's answer
to `get_completion_domain<set_value_t>`, else `default_domain` if an
environment was supplied. -/
def schedDomain (sd : Sch → Option D) (dflt : D) (hasEnv : Bool) (s : Sch) :
    Option (Dom D) :=
  match sd s with
  | some d => some (.tag d)
  | none => if hasEnv then some (.tag dflt) else none

@[simp] theorem schedDomain_some (f : Sch → D) (dflt : D) (b : Bool)
    (s : Sch) : schedDomain (fun s => some (f s)) dflt b s = some (.tag (f s))
    := rfl

/-! ### Schedulers -/

theorem recurse_sch (e? : Option (LEnv Sch D)) (s : Sch) :
    (lookupSpec sd dflt).recurse e? (.sch s) = some (.sch s) :=
  SchedSpec.recurse_eq_some_iff.2 (.stop (.inr (by simp [SchedSpec.next,
    lookupSpec])))

/-- A scheduler is its own value completion scheduler, and has no other. -/
theorem getComplSched_sch (t : Tag) (s : Sch) (e? : Option (LEnv Sch D)) :
    (lookupSpec sd dflt).getComplSched t (.sch s) e?
      = if t = .value then some (.sch s) else none := by
  by_cases ht : t = .value
  · subst ht
    have h : (lookupSpec sd dflt).complSched .value (.sch s) e?
        = some (.sch s) := by simp [lookupSpec]
    simp only [SchedSpec.getComplSched, h, ite_true]
    exact recurse_sch e? s
  · have h : (lookupSpec sd dflt).complSched t (.sch s) e? = none := by
      simp [lookupSpec, ht]
    simp [SchedSpec.getComplSched, h, ht]

/-- **A scheduler's value completion domain, asked with an environment, is
its own answer, else `default_domain`.** -/
theorem getComplDomain_sch (s : Sch) (v : LEnv Sch D) :
    (lookupSpec sd dflt).getComplDomain (some .value) (.sch s) (some v)
      = some (.tag ((sd s).getD dflt)) := by
  show (lookupSpec sd dflt).complDomainOf .value (.sch s) (some v) = _
  have hraw : ∀ e?, (lookupSpec sd dflt).complDomain (some .value) (.sch s) e?
      = (sd s).map .tag := fun _ => by simp [lookupSpec]
  unfold SchedSpec.complDomainOf
  rw [hraw, getComplSched_sch]
  cases h : sd s with
  | some d => rfl
  | none =>
    simp [hraw, h]

/-! ### Attributes -/

/-- The completion scheduler of a sender is the one its attributes name. -/
theorem getComplSched_attrs (t : Tag) (a : Raw Sch D)
    (e? : Option (LEnv Sch D)) :
    (lookupSpec sd dflt).getComplSched t (.attrs a) e?
      = (a.sched (e?.map StartEnv.ofEnv) t).map .sch := by
  have hraw : (lookupSpec sd dflt).complSched t (.attrs a) e?
      = (a.sched (e?.map StartEnv.ofEnv) t).map .sch := rfl
  have hi : (lookupSpec sd dflt).isSched (.attrs a) = false := rfl
  unfold SchedSpec.getComplSched
  rw [hraw]
  cases h : a.sched (e?.map StartEnv.ofEnv) t with
  | none => simp [hi]
  | some s => exact recurse_sch e? s

/-- **The completion domain of a sender for a tag: its own answer, else
what its completion scheduler for that tag answers, else `default_domain`
if it has such a scheduler and an environment was supplied.** -/
theorem getComplDomain_attrs (t : Tag) (a : Raw Sch D)
    (e? : Option (LEnv Sch D)) :
    (lookupSpec sd dflt).getComplDomain (some t) (.attrs a) e?
      = match a.dom (e?.map StartEnv.ofEnv) (some t) with
        | some d => some d
        | none =>
          (a.sched (e?.map StartEnv.ofEnv) t).bind
            (schedDomain sd dflt e?.isSome) := by
  show (lookupSpec sd dflt).complDomainOf t (.attrs a) e? = _
  have hraw : (lookupSpec sd dflt).complDomain (some t) (.attrs a) e?
      = a.dom (e?.map StartEnv.ofEnv) (some t) := rfl
  have hs : ∀ s, (lookupSpec sd dflt).complDomain (some .value) (.sch s) e?
      = (sd s).map .tag := fun _ => by simp [lookupSpec]
  unfold SchedSpec.complDomainOf
  rw [hraw, getComplSched_attrs]
  cases hd : a.dom (e?.map StartEnv.ofEnv) (some t) with
  | some d => rfl
  | none =>
    cases hk : a.sched (e?.map StartEnv.ofEnv) t with
    | none => simp
    | some s =>
      cases hsd : sd s with
      | none => cases e? <;> simp [hs, hsd, schedDomain]
      | some d => simp [hs, hsd, schedDomain]

/-! ### Environments -/

/-- `get_domain(env)`: the environment's own answer, else what its start
scheduler answers, else `default_domain`. -/
theorem getDomain_spec (e : StartEnv Sch D) :
    (lookupSpec sd dflt).getDomain e.toEnv
      = match e.dom, e.start with
        | some d, _ => d
        | none, some s => .tag ((sd s).getD dflt)
        | none, none => .tag dflt := by
  have hq : e.toEnv (lookupSpec sd dflt).getDomainQ = e.dom := rfl
  have hst : (lookupSpec sd dflt).getStartScheduler e.toEnv
      = e.start.map .sch := rfl
  unfold SchedSpec.getDomain
  rw [hq, hst]
  cases hd : e.dom with
  | some d => rfl
  | none =>
    cases hs : e.start with
    | none => rfl
    | some s =>
      simp only [Option.map_some, Option.bind_some, getComplDomain_sch]

/-- **`get_domain(env)` is `StartEnv.getDomain`.** -/
theorem getDomain_toEnv (p : Places Sch R D) (dflt : D)
    (e : StartEnv Sch D) :
    e.getDomain p (some dflt) = some ((lookup p dflt).getDomain e.toEnv) := by
  unfold lookup
  rw [getDomain_spec]
  cases hd : e.dom <;> cases hs : e.start <;>
    simp [StartEnv.getDomain, hd, hs]

/-! ### The tables, as raw answers -/

/-- Attributes that answer everything in the sender's tables. -/
def Raw.full (b : Beh Sch R D) : Raw Sch D where
  sched e? t := e?.bind fun e => b.sched e t
  dom e? t? :=
    match e?, t? with
    | some e, some t => b.dom e t
    | _, _ => none

/-- Attributes that answer `get_completion_domain` only for the tags the
sender has no completion scheduler for. -/
def Raw.min (b : Beh Sch R D) : Raw Sch D where
  sched e? t := e?.bind fun e => b.sched e t
  dom e? t? :=
    match e?, t? with
    | some e, some t => if (b.sched e t).isSome then none else b.dom e t
    | _, _ => none

/-- The attributes of an algorithm: its tables, and its answer for the tag
`void`. -/
def Raw.ofAlgo (a : Algo Sch R D) : Raw Sch D where
  sched e? t := e?.bind fun e => a.beh.sched e t
  dom e? t? :=
    match e?, t? with
    | some e, some t => a.beh.dom e t
    | some e, none => a.key e
    | none, _ => none

/-- Attributes that answer one query: the value completion scheduler is
`s`. -/
def Raw.schedOnly (s : Sch) : Raw Sch D where
  sched _ t := if t = .value then some s else none
  dom _ _ := none

variable (p : Places Sch R D) (dflt)

/-- **The queries return the table of completion schedulers.** -/
theorem getComplSched_full (b : Beh Sch R D) (e : StartEnv Sch D) (t : Tag) :
    (lookup p dflt).getComplSched t (.attrs (.full b)) (some e.toEnv)
      = (b.sched e t).map .sch := by
  unfold lookup
  rw [getComplSched_attrs]
  simp [Raw.full]

/-- **And the table of completion domains, if the tables are coherent.** -/
theorem getComplDomain_full {b : Beh Sch R D} {e : StartEnv Sch D}
    (h : b.CoherentAt p e) (t : Tag) :
    (lookup p dflt).getComplDomain (some t) (.attrs (.full b))
      (some e.toEnv) = b.dom e t := by
  unfold lookup
  rw [getComplDomain_attrs]
  simp only [Raw.full, Option.map_some, StartEnv.ofEnv_toEnv,
    Option.bind_some]
  cases hd : b.dom e t with
  | some d => rfl
  | none =>
    cases hs : b.sched e t with
    | none => rfl
    | some s =>
      rw [h t s hs] at hd
      cases hd

theorem getComplSched_min (b : Beh Sch R D) (e : StartEnv Sch D) (t : Tag) :
    (lookup p dflt).getComplSched t (.attrs (.min b)) (some e.toEnv)
      = (b.sched e t).map .sch := by
  unfold lookup
  rw [getComplSched_attrs]
  simp [Raw.min]

/-- **A coherent sender has to answer `get_completion_domain<Tag>` only for
the tags it has no completion scheduler for.** With the other answers left
out, the queries still return its table. -/
theorem getComplDomain_min {b : Beh Sch R D} {e : StartEnv Sch D}
    (h : b.CoherentAt p e) (t : Tag) :
    (lookup p dflt).getComplDomain (some t) (.attrs (.min b))
      (some e.toEnv) = b.dom e t := by
  unfold lookup
  rw [getComplDomain_attrs]
  simp only [Raw.min, Option.map_some, StartEnv.ofEnv_toEnv,
    Option.bind_some]
  cases hs : b.sched e t with
  | none => cases hd : b.dom e t <;> simp
  | some s => simp [h t s hs]

/-- Without an environment, these attributes answer nothing. -/
theorem getComplSched_full_none (b : Beh Sch R D) (t : Tag) :
    (lookup p dflt).getComplSched t (.attrs (.full b)) none = none := by
  unfold lookup
  rw [getComplSched_attrs]
  rfl

/-- **The lookup for the tag `void` is `Algo.completionDomain`**: the
algorithm's own answer, else its value completion domain. -/
theorem getComplDomain_void {a : Algo Sch R D} {e : StartEnv Sch D}
    (h : a.beh.CoherentAt p e) :
    (lookup p dflt).getComplDomain none (.attrs (.ofAlgo a)) (some e.toEnv)
      = a.completionDomain e := by
  have hraw : (lookup p dflt).complDomain none (.attrs (.ofAlgo a))
      (some e.toEnv) = a.key e := by
    simp [lookup, lookupSpec, Raw.ofAlgo]
  have hv : (lookup p dflt).complDomainOf .value (.attrs (.ofAlgo a))
      (some e.toEnv) = a.beh.dom e .value := by
    show (lookup p dflt).getComplDomain (some .value) _ _ = _
    unfold lookup
    rw [getComplDomain_attrs]
    simp only [Raw.ofAlgo, Option.map_some, StartEnv.ofEnv_toEnv,
      Option.bind_some]
    cases hd : a.beh.dom e .value with
    | some d => rfl
    | none =>
      cases hs : a.beh.sched e .value with
      | none => rfl
      | some s =>
        rw [h .value s hs] at hd
        cases hd
  simp only [SchedSpec.getComplDomain, Algo.completionDomain, hraw, hv]
  cases a.key e <;> rfl

/-! ### `schedule(sch)` -/

/-- **`schedule(sch)` has to answer one query.** Its completion
schedulers... -/
theorem schedOnly_sched (s : Sch) (e : StartEnv Sch D) (t : Tag) :
    (lookup p dflt).getComplSched t (.attrs (.schedOnly s)) (some e.toEnv)
      = ((Beh.schedule p s).sched e t).map .sch := by
  unfold lookup
  rw [getComplSched_attrs]
  cases t <;> simp [Raw.schedOnly, Beh.schedule, schedOfSched]

/-- ...and its completion domains are then those of its table. -/
theorem schedOnly_dom (s : Sch) (e : StartEnv Sch D) (t : Tag) :
    (lookup p dflt).getComplDomain (some t) (.attrs (.schedOnly s))
      (some e.toEnv) = (Beh.schedule p s).dom e t := by
  unfold lookup
  rw [getComplDomain_attrs]
  cases t <;> simp [Raw.schedOnly, Beh.schedule, domOfSched]

variable {p} {dflt}

/-- `get_env(schedule(sch))`, answering one query. -/
def schedAttrs (o : Obj Sch D) : Obj Sch D :=
  match o with
  | .sch s => .attrs (.schedOnly s)
  | .attrs a => .attrs a

/-- **Every scheduler and its schedule-sender agree on every completion
query** (`[exec.sched]`/6), whether or not the scheduler answers
`get_completion_domain<set_value_t>`. -/
theorem schedulerLaws_schedOnly :
    (lookupSpec sd dflt).SchedulerLaws schedAttrs where
  self := by
    intro o r ho hr
    cases o with
    | attrs a => cases ho
    | sch s =>
      simp only [schedAttrs, getComplSched_attrs, Raw.schedOnly] at hr
      cases hr
      rfl
  sched_eq := by
    intro o t e? ho
    cases o with
    | attrs a => cases ho
    | sch s =>
      simp only [schedAttrs, getComplSched_attrs, getComplSched_sch,
        Raw.schedOnly]
      cases t <;> simp
  domain_eq := by
    intro o t? e? ho
    cases o with
    | attrs a => cases ho
    | sch s =>
      have hraw : ∀ t?, (lookupSpec sd dflt).complDomain t? (.sch s) e?
          = if t? = some Tag.value then (sd s).map .tag else none :=
        fun _ => rfl
      have hof : ∀ t, (lookupSpec sd dflt).complDomainOf t (.sch s) e?
          = if t = .value then schedDomain sd dflt e?.isSome s else none := by
        intro t
        unfold SchedSpec.complDomainOf
        rw [hraw, getComplSched_sch]
        cases t <;> cases hd : sd s <;> simp [hraw, hd, schedDomain]
      have hat : ∀ t, (lookupSpec sd dflt).getComplDomain (some t)
          (.attrs (.schedOnly s)) e?
          = if t = .value then schedDomain sd dflt e?.isSome s else none := by
        intro t
        rw [getComplDomain_attrs]
        cases t <;> simp [Raw.schedOnly]
      have key : (lookupSpec sd dflt).getComplDomain t? (.sch s) e?
          = (lookupSpec sd dflt).getComplDomain t? (schedAttrs (.sch s)) e?
          := by
        cases t? with
        | some t =>
          show (lookupSpec sd dflt).complDomainOf t (.sch s) e? = _
          rw [hof]
          exact (hat t).symm
        | none =>
          have h1 : (lookupSpec sd dflt).complDomain none (.sch s) e?
              = none := rfl
          have h2 : (lookupSpec sd dflt).complDomain none
              (.attrs (.schedOnly s)) e? = none := rfl
          simp only [SchedSpec.getComplDomain, schedAttrs, h1, h2, hof]
          exact (hat .value).symm
      rw [key]
      exact Dom.OptEquiv.refl _

/-- **A sender that names, as its value completion scheduler, a scheduler
that does not answer the domain query is in `default_domain`**, as the
scheduler is (`getComplDomain_sch`). -/
theorem schedOnly_dom_default {s : Sch} (h : sd s = none) (v : LEnv Sch D) :
    (lookupSpec sd dflt).getComplDomain (some .value)
      (.attrs (.schedOnly s)) (some v) = some (.tag dflt) := by
  rw [getComplDomain_attrs]
  simp [Raw.schedOnly, schedDomain, h]

end Lookup

/-! ### The *Mandates* of cplusplus/sender-receiver#387 -/

namespace SchedSpec

variable {O Q D : Type} {β : Q → Type} [DecidableEq Q]
  (w : SchedSpec O Q β D)

/-- In `[exec.get.domain]`/2: the environment's own answer and what its
start scheduler answers are the same, when both are well-formed. -/
def EnvMandate (v : Env Q β) : Prop :=
  ∀ d s d', v w.getDomainQ = some d → v w.getStartSchedulerQ = some s →
    w.getComplDomain (some .value) (w.toStartSched s) (some (w.hideSched v))
      = some d' →
    w.toDomain d = d'

omit [DecidableEq Q] in
/-- In `[exec.get.compl.domain]`/2: the object's own answer for a completion
tag and what its completion scheduler for that tag answers are the same,
when both are well-formed. -/
def AttrsMandate (o : O) (e? : Option (Env Q β)) : Prop :=
  ∀ t d s d', w.complDomain (some t) o e? = some d →
    w.getComplSched t o e? = some s →
    w.complDomain (some .value) s e? = some d' → d = d'

end SchedSpec

section Mandates

variable {Sch R D : Type} (p : Places Sch R D) (dflt : D)

/-- **An environment passes the first *Mandates* exactly when it is
coherent.** -/
theorem envMandate_iff (e : StartEnv Sch D) :
    (lookup p dflt).EnvMandate e.toEnv ↔ e.Coherent p := by
  have hsch : ∀ s v, (lookup p dflt).getComplDomain (some .value) (.sch s)
      (some v) = some (.tag (p.dom s)) := fun s v => getComplDomain_sch s v
  constructor
  · intro h s hs
    cases hd : e.dom with
    | none => exact .inl rfl
    | some d =>
      refine .inr (congrArg some ?_)
      exact h d s _ hd hs (hsch s _)
  · intro h d s d' hd hs hd'
    have hd1 : e.dom = some d := hd
    have hs1 : e.start = some s := hs
    have h2 : some (Dom.tag (p.dom s)) = some d' := (hsch s _).symm.trans hd'
    cases h2
    rcases h s hs1 with h0 | h0
    · rw [h0] at hd1
      cases hd1
    · rw [h0] at hd1
      exact (Option.some.inj hd1).symm

/-- **A sender's attributes pass the second *Mandates* exactly when what the
queries return is coherent**: whenever they return a completion scheduler
for a tag, they return its domain as the completion domain. -/
theorem attrsMandate_iff (a : Raw Sch D) (v : LEnv Sch D) :
    (lookup p dflt).AttrsMandate (.attrs a) (some v) ↔
      ∀ t s, (lookup p dflt).getComplSched t (.attrs a) (some v)
          = some (.sch s) →
        (lookup p dflt).getComplDomain (some t) (.attrs a) (some v)
          = some (.tag (p.dom s)) := by
  have hraw : ∀ t, (lookup p dflt).complDomain (some t) (.attrs a) (some v)
      = a.dom (some (StartEnv.ofEnv v)) (some t) := fun _ => rfl
  have hs : ∀ s, (lookup p dflt).complDomain (some .value) (.sch s) (some v)
      = some (.tag (p.dom s)) := fun _ => by simp [lookup, lookupSpec]
  constructor
  · intro h t s hk
    have hk' := hk
    unfold lookup at hk' ⊢
    rw [getComplSched_attrs] at hk'
    rw [getComplDomain_attrs]
    cases hd : a.dom (Option.map StartEnv.ofEnv (some v)) (some t) with
    | some d =>
      exact congrArg some (h t d _ _ (by rw [hraw]; exact hd) hk (hs s))
    | none =>
      obtain ⟨s', hs', heq⟩ := Option.map_eq_some_iff.1 hk'
      cases heq
      rw [hs']
      rfl
  · intro h t d s d' hd hk hd'
    cases s with
    | attrs a' =>
      have := SchedSpec.getComplSched_isSched hk
      cases this
    | sch s =>
      rw [hs] at hd'
      cases hd'
      have := h t s hk
      unfold lookup at this
      rw [getComplDomain_attrs] at this
      rw [hraw] at hd
      simp only [Option.map_some] at this
      rw [hd] at this
      exact Option.some.inj this

/-- **Every coherent table passes.** -/
theorem attrsMandate_full {b : Beh Sch R D} {e : StartEnv Sch D}
    (h : b.CoherentAt p e) :
    (lookup p dflt).AttrsMandate (.attrs (.full b)) (some e.toEnv) := by
  rw [attrsMandate_iff]
  intro t s hk
  rw [getComplSched_full] at hk
  obtain ⟨s', hs', heq⟩ := Option.map_eq_some_iff.1 hk
  cases heq
  rw [getComplDomain_full (p := p) (dflt := dflt) h]
  exact h t s hs'

/-- **Attributes that never answer both queries for one tag pass**, whatever
the sender is. -/
theorem attrsMandate_min (b : Beh Sch R D) (e : StartEnv Sch D) :
    (lookup p dflt).AttrsMandate (.attrs (.min b)) (some e.toEnv) := by
  intro t d s d' hd hk _
  have hd1 : (if (b.sched e t).isSome then none else b.dom e t) = some d := by
    have : (lookup p dflt).complDomain (some t) (.attrs (.min b))
        (some e.toEnv)
        = if (b.sched e t).isSome then none else b.dom e t := by
      simp [lookup, lookupSpec, Raw.min]
    rw [← this]
    exact hd
  rw [getComplSched_min] at hk
  obtain ⟨s', hs', _⟩ := Option.map_eq_some_iff.1 hk
  simp [hs'] at hd1

/-- **Every sender that is coherent in coherent environments passes there**:
that is every sender of the model (`Coherent.lean`). -/
theorem attrsMandate_of_coherent {b : Beh Sch R D} (hb : b.Coherent p)
    {e : StartEnv Sch D} (he : e.Coherent p) :
    (lookup p dflt).AttrsMandate (.attrs (.full b)) (some e.toEnv) :=
  attrsMandate_full p dflt (hb e he)

/-- The environment of `Coherent.lean` that answers `get_domain` itself,
with a domain that covers its start scheduler's without being it, does not
pass the first *Mandates*. -/
theorem exGeneral_envMandate (dflt : Bool) :
    ¬ (lookup domPlaces dflt).EnvMandate exGeneral.toEnv := fun h =>
  exGeneral_incoherent ((envMandate_iff domPlaces dflt exGeneral).1 h)

/-- A scheduler passes: it answers for itself. -/
theorem attrsMandate_sch (s : Sch) (e? : Option (LEnv Sch D)) :
    (lookup p dflt).AttrsMandate (.sch s) e? := by
  intro t d s' d' hd hk hd'
  unfold lookup at hk
  rw [getComplSched_sch] at hk
  have hd1 : (if some t = some Tag.value then some (Dom.tag (p.dom s))
      else none) = some d := hd
  cases t with
  | value =>
    simp only [ite_true] at hk hd1
    cases hk
    have hd2 : (if some Tag.value = some Tag.value
        then some (Dom.tag (p.dom s)) else none) = some d' := hd'
    simp only [ite_true] at hd2
    rw [hd1] at hd2
    exact Option.some.inj hd2
  | error => simp at hk
  | stopped => simp at hk

end Mandates

/-! ### The completion laws

`CompletionLaws` of `SchedQueries.lean` are stated over an abstract record
of senders. Here the senders are the modeled ones. -/

section Laws

variable {Sch R D : Type}

/-- The completion signatures a table of tags stands for. -/
def sigsOf (h : Has) : Sigs Unit :=
  ⟨(if h .value then [.value []] else [])
      ++ (if h .error then [.error ()] else [])
      ++ (if h .stopped then [.stopped] else []),
    by cases h .value <;> cases h .error <;> cases h .stopped <;> simp⟩

theorem sigsOf_hasTag {h : Has} {t : Tag} (ht : h t = true) :
    (sigsOf h).hasTag t := by
  cases t
  · exact ⟨.value [], by simp [sigsOf, ht], rfl⟩
  · exact ⟨.error (), by simp [sigsOf, ht], rfl⟩
  · exact ⟨.stopped, by simp [sigsOf, ht], rfl⟩

/-! #### Nothing is advertised for a tag without a signature -/

/-- `[exec.get.compl.sched]`/6 and `[exec.get.compl.domain]`/3: the sender
advertises no completion scheduler and no completion domain for a tag it
has no completion signature for, whatever the environment. -/
def Beh.Static (b : Beh Sch R D) : Prop :=
  ∀ e t, ((b.sched e t).isSome = true → b.has e t = true) ∧
    ((b.dom e t).isSome = true → b.has e t = true)

/-- A join that names a completion scheduler has a live source. -/
theorem joinSched_has {l : List (Src Sch R D)}
    (h : (joinSched l).isSome = true) : joinHas l = true := by
  unfold joinSched at h
  split at h
  · rename_i s heq
    have hs : s ∈ l.filter (·.live) := by
      rw [heq]
      exact List.mem_singleton.2 rfl
    have hs' := List.mem_filter.1 hs
    exact List.any_eq_true.2 ⟨s, hs'.1, hs'.2⟩
  · cases h

/-- So has one that names a completion domain. -/
theorem joinDom_has [DecidableEq D] {ct : D → D → Option D}
    {l : List (Src Sch R D)} (h : (joinDom ct l).isSome = true) :
    joinHas l = true := by
  unfold joinDom at h
  simp only at h
  split at h
  · cases h
  · rename_i hcond
    cases hf : l.filter (·.live) with
    | nil => exact absurd (by simp [hf]) hcond
    | cons s _ =>
      have hs : s ∈ l.filter (·.live) := by
        rw [hf]
        exact List.mem_cons_self
      have hs' := List.mem_filter.1 hs
      exact List.any_eq_true.2 ⟨s, hs'.1, hs'.2⟩

theorem Beh.just_static (p : Places Sch R D) (dfl : Option D) (t' : Tag) :
    (Beh.just p dfl t').Static := by
  intro e t
  by_cases ht : t = t' <;> simp [Beh.just, ht]

theorem Beh.schedule_static (p : Places Sch R D) (s : Sch) :
    (Beh.schedule p s).Static := by
  intro e t
  cases t <;> simp [Beh.schedule, schedOfSched, domOfSched, hasSched]

theorem Beh.scheduleAt_static (p : Places Sch R D) (s : Sch) (u : Site R)
    (du : Option (Dom D)) : (Beh.scheduleAt p s u du).Static := by
  intro e t
  cases t <;> cases hf : p.fails s <;> cases hs : p.stops s <;>
    simp [Beh.scheduleAt, schedOfSched, hasSched, hf, hs]

theorem Beh.schedStop_static (p : Places Sch R D) (s : Sch)
    (stp : Bool → Bool) (u : Site R) : (Beh.schedStop p s stp u).Static := by
  intro e t
  cases t <;> simp [Beh.schedStop, schedOfSched, domOfSched]

theorem Beh.continuesOn_static (p : Places Sch R D) (c : Beh Sch R D)
    (s : Sch) : (Beh.continuesOn p c s).Static := by
  intro e t
  cases h1 : c.has e .value <;> cases h2 : c.has e .error <;>
    cases h3 : c.has e .stopped <;> cases hf : p.fails s <;>
    cases hs : p.stops s <;> cases t <;>
    simp [Beh.continuesOn, schedCO, domCO, hasCO, Has.any, h1, h2, h3, hf, hs]

theorem Beh.then_static [DecidableEq D] (ct : D → D → Option D) (thr : Bool)
    {c : Beh Sch R D} (hc : c.Static) : (Beh.then_ ct thr c).Static := by
  intro e t
  have hv := hc e .value
  have he := hc e .error
  cases t
  · exact hv
  · cases thr <;> cases h1 : c.has e .error <;> cases h2 : c.has e .value <;>
      simp_all [Beh.then_, schedThen, domThen, hasThen]
  · exact hc e .stopped

theorem Beh.let_static [DecidableEq D] (ct : D → D → Option D) (t₀ : Tag)
    (thr : Bool) (c n : Beh Sch R D) : (Beh.let_ ct t₀ thr c n).Static :=
  fun _ _ => ⟨joinSched_has, joinDom_has⟩

theorem Beh.startsOn_static [DecidableEq D] (p : Places Sch R D)
    (ct : D → D → Option D) (dfl : Option D) (thr : Bool) (s : Sch)
    (c : Beh Sch R D) : (Beh.startsOn p ct dfl thr s c).Static :=
  Beh.let_static ct _ thr _ c

theorem Beh.upon_static [DecidableEq D] (ct : D → D → Option D) (t₀ : Tag)
    (thr : Bool) (c : Beh Sch R D) : (Beh.upon ct t₀ thr c).Static :=
  fun _ _ => ⟨joinSched_has, joinDom_has⟩

theorem Beh.transfer_static [DecidableEq D] (ct : D → D → Option D)
    (c ss : Beh Sch R D) : (Beh.transfer ct c ss).Static :=
  fun _ _ => ⟨joinSched_has, joinDom_has⟩

theorem Beh.unstoppable_static {c : Beh Sch R D} (hc : c.Static) :
    c.unstoppable.Static :=
  fun e t => hc e.unstoppable t

theorem Beh.stoppable_static {c : Beh Sch R D} (hc : c.Static) :
    c.stoppable.Static :=
  fun e t => hc e.stoppable t

theorem Beh.affine_static [DecidableEq D] (ct : D → D → Option D)
    (c : Beh Sch R D) (ss : Sch → Beh Sch R D) :
    (Beh.affine ct c ss).Static := by
  intro e t
  cases h : e.start with
  | none => simp [Beh.affine, h]
  | some s =>
    simp only [Beh.affine, h]
    exact Beh.transfer_static ct c (ss s).unstoppable e t

theorem Beh.whenAll_static [DecidableEq D] (ct : D → D → Option D)
    (f : Feeds) (thr : Bool) (cs : List (Beh Sch R D)) :
    (Beh.whenAll ct f thr cs).Static := by
  intro e t
  simp only [Beh.whenAll]
  constructor <;> split <;> simp_all

theorem Beh.parBulk_static (p : Places Sch R D) {c : Beh Sch R D}
    (hc : c.Static) (s : Sch) : (Beh.parBulk p c s).Static :=
  fun e t => hc e t

theorem Beh.task_static (p : Places Sch R D) (dfl : Option D)
    (own : Option Sch) (awaits : List (Beh Sch R D)) :
    (Beh.task p dfl own awaits).Static := by
  intro e t
  cases own <;> cases h : e.start <;> simp [Beh.task, taskSched, h]

theorem Beh.withSched_static {o : StartEnv Sch D → Option Sch}
    {f : Sch → Beh Sch R D} (hf : ∀ s, (f s).Static) :
    (Beh.withSched o f).Static := by
  intro e t
  cases h : o e with
  | none => simp [Beh.withSched, Beh.pick, h, Beh.nothing]
  | some s =>
    simp only [Beh.withSched, Beh.pick, h]
    exact hf s e t

theorem Beh.on1_static [DecidableEq D] (p : Places Sch R D)
    (ct : D → D → Option D) (dfl : Option D) (thr : Bool) (s : Sch)
    (c : Beh Sch R D) : (Beh.on1 p ct dfl thr s c).Static :=
  Beh.withSched_static fun o => Beh.continuesOn_static p _ o

theorem Beh.on2_static (p : Places Sch R D) (c : Beh Sch R D) (s : Sch)
    (k : Beh Sch R D → Beh Sch R D) : (Beh.on2 p c s k).Static :=
  Beh.withSched_static fun o => Beh.continuesOn_static p _ o

/-! #### Lawful senders -/

/-- What the completion laws ask of a sender: what it advertises is true
wherever it is started with a true environment, and it advertises nothing
for a tag it has no completion signature for. `dfl` is `get_domain` of an
environment that says nothing (`none`: ill-formed), as in `Let.lean`. -/
structure Beh.Lawful (p : Places Sch R D) (ct : D → D → Option D)
    (dfl : Option D) (b : Beh Sch R D) : Prop where
  sound : b.Sound p ct dfl
  static : b.Static

section Lawful

variable [DecidableEq D] {p : Places Sch R D} {ct : D → D → Option D}
  {dfl : Option D}

omit [DecidableEq D] in
theorem Beh.just_lawful (p : Places Sch R D) (ct : D → D → Option D)
    (dfl : Option D) (t' : Tag) : (Beh.just p dfl t').Lawful p ct dfl :=
  ⟨Beh.just_sound p ct dfl t', Beh.just_static p dfl t'⟩

omit [DecidableEq D] in
theorem Beh.schedule_lawful (p : Places Sch R D) (ct : D → D → Option D)
    (dfl : Option D) (s : Sch) : (Beh.schedule p s).Lawful p ct dfl :=
  ⟨Beh.schedule_sound p ct dfl s, Beh.schedule_static p s⟩

omit [DecidableEq D] in
theorem Beh.continuesOn_lawful (p : Places Sch R D) (ct : D → D → Option D)
    (dfl : Option D) (c : Beh Sch R D) (s : Sch) :
    (Beh.continuesOn p c s).Lawful p ct dfl :=
  ⟨Beh.continuesOn_sound p ct dfl c s, Beh.continuesOn_static p c s⟩

theorem Beh.then_lawful (thr : Bool) {c : Beh Sch R D}
    (hc : c.Lawful p ct dfl) : (Beh.then_ ct thr c).Lawful p ct dfl :=
  ⟨Beh.then_sound thr hc.sound, Beh.then_static ct thr hc.static⟩

/-- `let` is lawful if `get_domain` of an environment that says nothing is
ill-formed. With the `default_domain` fallback it need not be sound (the
known limitation recorded in cplusplus/sender-receiver#378). -/
theorem Beh.let_lawful (t₀ : Tag) (thr : Bool) {c n : Beh Sch R D}
    (hc : c.Lawful p ct none) (hn : n.Lawful p ct none) :
    (Beh.let_ ct t₀ thr c n).Lawful p ct none :=
  ⟨Beh.let_sound t₀ thr hc.sound hn.sound, Beh.let_static ct t₀ thr c n⟩

theorem Beh.startsOn_lawful (thr : Bool) (s : Sch) {c : Beh Sch R D}
    (hc : c.Lawful p ct dfl) :
    (Beh.startsOn p ct dfl thr s c).Lawful p ct dfl :=
  ⟨Beh.startsOn_sound thr s hc.sound, Beh.startsOn_static p ct dfl thr s c⟩

theorem Beh.on1_lawful (thr : Bool) (s : Sch) (c : Beh Sch R D) :
    (Beh.on1 p ct dfl thr s c).Lawful p ct dfl :=
  ⟨Beh.on1_sound, Beh.on1_static p ct dfl thr s c⟩

omit [DecidableEq D] in
theorem Beh.on2_lawful (c : Beh Sch R D) (s : Sch)
    (k : Beh Sch R D → Beh Sch R D) : (Beh.on2 p c s k).Lawful p ct dfl :=
  ⟨Beh.on2_sound dfl, Beh.on2_static p c s k⟩

theorem Beh.whenAll_lawful (thr : Bool) {cs : List (Beh Sch R D)}
    (hc : ∀ c, c ∈ cs → c.Lawful p ct dfl) :
    (Beh.whenAll ct feeds thr cs).Lawful p ct dfl :=
  ⟨Beh.whenAll_sound thr fun c hm => (hc c hm).sound,
    Beh.whenAll_static ct feeds thr cs⟩

omit [DecidableEq D] in
theorem Beh.task_lawful {awaits : List (Beh Sch R D)}
    (ha : ∀ s, ∀ c, c ∈ awaits →
      c.AffineAt (.ofSched s) (.on (p.resource s))) :
    (Beh.task p dfl none awaits).Lawful p ct dfl :=
  ⟨Beh.task_sound p ct dfl ha, Beh.task_static p dfl none awaits⟩

omit [DecidableEq D] in
theorem Beh.unstoppable_lawful {c : Beh Sch R D} (hc : c.Lawful p ct dfl) :
    c.unstoppable.Lawful p ct dfl :=
  ⟨Beh.unstoppable_sound hc.sound, Beh.unstoppable_static hc.static⟩

omit [DecidableEq D] in
theorem Beh.stoppable_lawful {c : Beh Sch R D} (hc : c.Lawful p ct dfl) :
    c.stoppable.Lawful p ct dfl :=
  ⟨Beh.stoppable_sound hc.sound, Beh.stoppable_static hc.static⟩

end Lawful

variable (p : Places Sch R D) (ct : D → D → Option D) (dfl : Option D)
  (dflt : D)

/-- The lawful senders, what they can complete with, and where. An
operation is started on a site its environment is true of. The execution
"resources" are sites, so that a completion on an unspecified agent is
accounted for. -/
def behCompletions :
    Completions {b : Beh Sch R D // b.Lawful p ct dfl} (Obj Sch D) LQ
      (LQ.Ans Sch D) D (Site R) (StartEnv Sch D) Unit where
  attrs b := .attrs (.full b.1)
  senders :=
    { transform := fun b _ => b
      member := fun b e? => e?.map fun e => .sigs (sigsOf (b.1.has e))
      awaitResult := fun _ _ => none
      exceptionPtr := () }
  envType := StartEnv.ofEnv
  completes b v t x :=
    ∃ x₀, (StartEnv.ofEnv v).TrueAt p ct dfl x₀ ∧
      b.1.sites (StartEnv.ofEnv v) x₀ t x
  resource o :=
    match o with
    | .sch s => .on (p.resource s)
    | .attrs _ => .unspecified
  domainOf x :=
    match x with
    | .on r => p.domainOf r
    | .unspecified => dflt

/-- **The queries, over the tables of lawful senders, meet the completion
laws**: no completion scheduler or domain for a tag without a signature,
and every completion where the advertised scheduler and domain say. -/
theorem completionLaws [DecidableEq D] :
    (lookup p dflt).CompletionLaws ct (behCompletions p ct dfl dflt) := by
  have hsig : ∀ (b : {b : Beh Sch R D // b.Lawful p ct dfl})
      (e? : Option (LEnv Sch D)) (t : Tag),
      (∀ v, e? = some v → b.1.has (StartEnv.ofEnv v) t = true) →
      (behCompletions p ct dfl dflt).hasSig b e? t := by
    intro b e? t h a ha
    cases e? with
    | none =>
      simp [behCompletions, SenderSpec.getSigs, SenderSpec.fallback] at ha
    | some v =>
      simp only [behCompletions, SenderSpec.getSigs, Option.map_some,
        Outcome.strict, Outcome.sigs.injEq] at ha
      subst ha
      exact sigsOf_hasTag (h v rfl)
  have hk : ∀ (b : {b : Beh Sch R D // b.Lawful p ct dfl})
      (e? : Option (LEnv Sch D)) (t : Tag) (r : Obj Sch D),
      (lookup p dflt).getComplSched t (.attrs (.full b.1)) e? = some r →
      ∃ v s, e? = some v ∧ r = .sch s ∧
        b.1.sched (StartEnv.ofEnv v) t = some s := by
    intro b e? t r h
    unfold lookup at h
    rw [getComplSched_attrs] at h
    obtain ⟨s, hs, rfl⟩ := Option.map_eq_some_iff.1 h
    cases e? with
    | none => cases hs
    | some v => exact ⟨v, s, rfl, rfl, hs⟩
  have hd : ∀ (b : {b : Beh Sch R D // b.Lawful p ct dfl})
      (e? : Option (LEnv Sch D)) (t : Tag) (d : Dom D),
      (lookup p dflt).getComplDomain (some t) (.attrs (.full b.1)) e?
        = some d →
      ∃ v, e? = some v ∧
        (b.1.dom (StartEnv.ofEnv v) t = some d ∨
          ∃ s, b.1.sched (StartEnv.ofEnv v) t = some s ∧
            d = .tag (p.dom s)) := by
    intro b e? t d h
    unfold lookup at h
    rw [getComplDomain_attrs] at h
    cases e? with
    | none => simp [Raw.full] at h
    | some v =>
      refine ⟨v, rfl, ?_⟩
      simp only [Raw.full, Option.map_some, Option.bind_some] at h
      cases hdd : b.1.dom (StartEnv.ofEnv v) t with
      | some d' =>
        rw [hdd] at h
        exact .inl h
      | none =>
        rw [hdd] at h
        cases hs : b.1.sched (StartEnv.ofEnv v) t with
        | none => rw [hs] at h; cases h
        | some s =>
          rw [hs] at h
          exact .inr ⟨s, rfl, (Option.some.inj h).symm⟩
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro b e? t r h
    obtain ⟨v, s, rfl, rfl, hs⟩ := hk b _ t r h
    exact hsig b _ t fun v' hv' => by
      cases hv'
      exact (b.2.static _ t).1 (by rw [hs]; rfl)
  · intro b e? e t r c he h hc
    obtain ⟨v, s, rfl, rfl, hs⟩ := hk b _ t r h
    rcases he with he | he
    · cases he
    · cases he
      obtain ⟨x₀, htrue, hx⟩ := hc
      exact ((b.2.sound.2 _ x₀ htrue).1 t s hs).2 c hx
  · intro b e? t d h
    obtain ⟨v, rfl, hcase⟩ := hd b _ t d h
    exact hsig b _ t fun v' hv' => by
      cases hv'
      rcases hcase with hdd | ⟨s, hs, _⟩
      · exact (b.2.static _ t).2 (by rw [hdd]; rfl)
      · exact (b.2.static _ t).1 (by rw [hs]; rfl)
  · intro b e? e t d c he h hc
    obtain ⟨v, rfl, hcase⟩ := hd b _ t d h
    rcases he with he | he
    · cases he
    · cases he
      obtain ⟨x₀, htrue, hx⟩ := hc
      have ok := b.2.sound.2 _ x₀ htrue
      rcases hcase with hdd | ⟨s, hs, rfl⟩
      · obtain ⟨r, hr, hcov⟩ := (ok.2 t d hdd).2 c hx
        subst hr
        exact hcov
      · have := (ok.1 t s hs).2 c hx
        subst this
        exact Dom.Covers.tag_self ct _

end Laws

end StdExec
