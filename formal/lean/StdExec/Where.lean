import StdExec.SchedQueries

/-!
# Where the completions of adaptors happen
(`[exec.snd.general]`/3-4, `[exec.then]`, `[exec.continues.on]`,
`[exec.starts.on]`, `[exec.on]`)

`SchedQueries.lean` states what an advertised completion scheduler or
completion domain promises (`CompletionLaws`), over an abstract record of
where senders complete. This module gives that record content for a small
algebra of senders, and proves that what they advertise is true of what they
do.

## The senders

* `just t`: `just`, `just_error` or `just_stopped`. It completes where it is
  started.
* `schedule s`: completes with a value on `s`'s execution resource. It may
  also have an error or a stopped completion.
* `then_ throws c`: `then(c, fn)`. If `fn` can throw, an exception becomes an
  error completion where `c`'s value completion happened.
* `continuesOn c s`: every completion of `c` is delivered on `s`'s resource.
* `startsOn s c`: `c` is started on `s`'s resource.
* `on s c`: `continues_on(starts_on(s, c), orig)`, where `orig` is the start
  scheduler of the receiver's environment.

## Where a completion happens

A completion is evaluated on an execution resource, or on what the draft
calls "an unspecified execution agent". That is where `continues_on`,
`starts_on` and `on` put the error completion "if scheduling onto `sch`
fails". The draft does not say where a schedule-sender's own error and
stopped completions happen, so those are unspecified here too.

`Sndr.completesAt` is the set of sites for each completion tag, given the
scheduler the operation is started on. The draft requires that to be the
start scheduler of the receiver's environment, so the same scheduler is what
an environment tells the queries.

## What is advertised

`[exec.snd.general]`/4: a sender has a completion scheduler for a tag if it
"can determine" that all its completions with that tag happen on one
scheduler. `Sndr.complSched` computes that from the children, as an
implementation has to.

`[exec.snd.general]`/3: the completion domain for a tag is the
`COMMON-DOMAIN` of the domains of the agents that can evaluate such a
completion, and is ill-formed only if there is no such completion.
`Sndr.complDomain` computes it from the children.

## Results

* `Sndr.has_iff`: a sender has a completion signature for a tag exactly when
  it can complete with that tag somewhere.
* `Sndr.complSched_sound`: an advertised completion scheduler is true. The
  sender can complete with that tag, and every such completion happens on
  that scheduler's resource.
* `Sndr.complDomain_sound`: an advertised completion domain is true. Every
  such completion happens on a resource whose domain tag it covers.
* `Sndr.complDomain_of_complSched`: a sender with a completion scheduler for
  a tag has a completion domain for it that covers the scheduler's resource.
  This is what the fallback of `get_completion_domain` relies on.
* `Sndr.complDomain_none_of_unspecified`, `no_sound_domain`: a tag with a
  completion on an unspecified agent has no completion domain, and no domain
  could be right for it. `[exec.snd.general]`/3 requires one whenever the
  sender can complete with the tag. `continues_on(just(), sch)` with a
  scheduler that can fail is an example (`ex_has_error`, `ex_no_domain`).
  Reported as cplusplus/sender-receiver#377.
* `schedule_default_unsound`: a schedule-sender's error completion does not
  happen on its scheduler, which is what the draft's default for
  `get_completion_scheduler<set_error_t>` says (cplusplus/sender-receiver#366).
* `on_complSched`: when the start scheduler cannot fail or stop, `on` has
  that scheduler as its completion scheduler for every tag it can complete
  with, whatever the scheduler it runs its child on can do.

## Not modeled

Environments other than their start scheduler, `transform_sender`, and the
exception that `continues_on` can raise while it stores its child's result
(it is delivered on the target scheduler, like the child's own errors).
-/

namespace StdExec

/-- Where a completion is evaluated: on an execution resource, or on "an
unspecified execution agent". -/
inductive Site (R : Type) where
  | on (r : R)
  | unspecified

/-- Schedulers, their execution resources, and what their schedule-senders
can complete with besides a value. -/
structure Places (Sch R D : Type) where
  /-- A scheduler's associated execution resource. -/
  resource : Sch → R
  /-- An execution resource's associated domain tag. -/
  domainOf : R → D
  /-- `schedule(sch)` has an error completion. -/
  fails : Sch → Bool
  /-- `schedule(sch)` has a stopped completion. -/
  stops : Sch → Bool

/-- The domain tag of a scheduler's resource. -/
def Places.dom {Sch R D : Type} (p : Places Sch R D) (s : Sch) : D :=
  p.domainOf (p.resource s)

/-- A small algebra of senders. -/
inductive Sndr (Sch : Type) where
  | just (t : Tag)
  | schedule (s : Sch)
  | then_ (thr : Bool) (c : Sndr Sch)
  | continuesOn (c : Sndr Sch) (s : Sch)
  | startsOn (s : Sch) (c : Sndr Sch)
  | on (s : Sch) (c : Sndr Sch)

/-- For each completion tag, whether there is a completion signature. -/
abbrev Has := Tag → Bool

/-- For each completion tag, the sites a completion can be evaluated on. -/
abbrev At (R : Type) := Tag → Site R → Prop

/-- For each completion tag, the advertised completion scheduler. -/
abbrev Scheds (Sch : Type) := Tag → Option Sch

/-- For each completion tag, the advertised completion domain. -/
abbrev Doms (D : Type) := Tag → Option (Dom D)

/-- The sender can complete at all. -/
def Has.any (h : Has) : Bool := h .value || h .error || h .stopped

section Tables

variable {Sch R D : Type}

/-! ### Completion signatures -/

/-- `schedule(sch)`. -/
def hasSched (f st : Bool) : Has
  | .value => true
  | .error => f
  | .stopped => st

/-- `then(c, fn)`: an error also when `fn` can throw. -/
def hasThen (thr : Bool) (h : Has) : Has
  | .value => h .value
  | .error => h .error || (thr && h .value)
  | .stopped => h .stopped

/-- `continues_on(c, sch)`: also what `schedule(sch)` can fail with, if `c`
completes at all. -/
def hasCO (f st : Bool) (h : Has) : Has
  | .value => h .value
  | .error => h .error || (f && h.any)
  | .stopped => h .stopped || (st && h.any)

/-- `starts_on(sch, c)`: also what `schedule(sch)` can fail with. -/
def hasSO (f st : Bool) (h : Has) : Has
  | .value => h .value
  | .error => h .error || f
  | .stopped => h .stopped || st

/-! ### Sites -/

/-- `schedule(sch)`: a value on the scheduler's resource. Where its other
completions happen is not specified. -/
def atSched (r : R) (f st : Bool) : At R := fun t x =>
  (t = .value ∧ x = .on r)
    ∨ (t = .error ∧ f = true ∧ x = .unspecified)
    ∨ (t = .stopped ∧ st = true ∧ x = .unspecified)

/-- `then(c, fn)`: an exception from `fn` is delivered where `c`'s value
completion happened. -/
def atThen (thr : Bool) (a : At R) : At R
  | .value, x => a .value x
  | .error, x => a .error x ∨ (thr = true ∧ a .value x)
  | .stopped, x => a .stopped x

/-- `continues_on(c, sch)`: every completion of `c` is delivered on `sch`'s
resource. If scheduling fails, the completion is on an unspecified agent. -/
def atCO (r : R) (f st : Bool) (h : Has) : At R := fun t x =>
  (h t = true ∧ x = .on r)
    ∨ (t = .error ∧ f = true ∧ h.any = true ∧ x = .unspecified)
    ∨ (t = .stopped ∧ st = true ∧ h.any = true ∧ x = .unspecified)

/-- `starts_on(sch, c)`: `a` is where `c` completes when started on `sch`. If
scheduling fails, the completion is on an unspecified agent. -/
def atSO (f st : Bool) (a : At R) : At R := fun t x =>
  a t x
    ∨ (t = .error ∧ f = true ∧ x = .unspecified)
    ∨ (t = .stopped ∧ st = true ∧ x = .unspecified)

/-! ### Completion schedulers -/

/-- `schedule(sch)`: `sch` for values. Nothing vouches for the other tags. -/
def schedOfSched (s : Sch) : Scheds Sch
  | .value => some s
  | .error => none
  | .stopped => none

/-- `then(c, fn)`. For errors: `c`'s, if `fn` cannot throw; `c`'s value
completion scheduler, if `fn` can throw and `c` has no error completions;
otherwise none (the example in `[exec.snd.general]`/4). -/
def schedThen (thr : Bool) (h : Has) (k : Scheds Sch) : Scheds Sch
  | .value => k .value
  | .error =>
    match thr, h .error with
    | false, _ => k .error
    | true, false => k .value
    | true, true => none
  | .stopped => k .stopped

/-- `continues_on(c, sch)`: `sch`, for a tag `c` can complete with, unless
`schedule(sch)` can complete with that tag itself. -/
def schedCO (s : Sch) (f st : Bool) (h : Has) : Scheds Sch
  | .value => if h .value then some s else none
  | .error => if h .error && !f then some s else none
  | .stopped => if h .stopped && !st then some s else none

/-- `starts_on(sch, c)`: `c`'s, unless `schedule(sch)` can complete with that
tag itself. -/
def schedSO (f st : Bool) (k : Scheds Sch) : Scheds Sch
  | .value => k .value
  | .error => if f then none else k .error
  | .stopped => if st then none else k .stopped

/-! ### Completion domains -/

/-- `schedule(sch)`. -/
def domOfSched (d : D) : Doms D
  | .value => some (.tag d)
  | .error => none
  | .stopped => none

/-- `then(c, fn)`. For errors, when `fn` can throw: the `COMMON-DOMAIN` of
`c`'s error and value completion domains, leaving out a tag `c` cannot
complete with (the example in `[exec.snd.general]`/3). -/
def domThen [DecidableEq D] (ct : D → D → Option D) (thr : Bool) (h : Has)
    (k : Doms D) : Doms D
  | .value => k .value
  | .error =>
    match thr, h .error, h .value with
    | false, _, _ => k .error
    | true, false, _ => k .value
    | true, true, false => k .error
    | true, true, true =>
      match k .error, k .value with
      | some a, some b => some (commonDomainFlat ct [a, b])
      | _, _ => none
  | .stopped => k .stopped

/-- `continues_on(c, sch)`. -/
def domCO (d : D) (f st : Bool) (h : Has) : Doms D
  | .value => if h .value then some (.tag d) else none
  | .error => if h .error && !f then some (.tag d) else none
  | .stopped => if h .stopped && !st then some (.tag d) else none

/-- `starts_on(sch, c)`. -/
def domSO (f st : Bool) (k : Doms D) : Doms D
  | .value => k .value
  | .error => if f then none else k .error
  | .stopped => if st then none else k .stopped

end Tables

namespace Sndr

variable {Sch R D : Type} (p : Places Sch R D)

/-- The sender has a completion signature for the tag, when connected to a
receiver whose environment's start scheduler is the given one. Only `on`
depends on it. -/
def has : Sndr Sch → Sch → Has
  | .just t', _ => fun t => decide (t = t')
  | .schedule s, _ => hasSched (p.fails s) (p.stops s)
  | .then_ th c, s₀ => hasThen th (c.has s₀)
  | .continuesOn c s, s₀ => hasCO (p.fails s) (p.stops s) (c.has s₀)
  | .startsOn s c, _ => hasSO (p.fails s) (p.stops s) (c.has s)
  | .on s c, s₀ =>
    hasCO (p.fails s₀) (p.stops s₀) (hasSO (p.fails s) (p.stops s) (c.has s))

/-- Started on the given scheduler's resource, the sender's operation can
evaluate a completion with this tag at this site. -/
def completesAt : Sndr Sch → Sch → At R
  | .just t', s₀ => fun t x => t = t' ∧ x = .on (p.resource s₀)
  | .schedule s, _ => atSched (p.resource s) (p.fails s) (p.stops s)
  | .then_ th c, s₀ => atThen th (c.completesAt s₀)
  | .continuesOn c s, s₀ =>
    atCO (p.resource s) (p.fails s) (p.stops s) (c.has p s₀)
  | .startsOn s c, _ => atSO (p.fails s) (p.stops s) (c.completesAt s)
  | .on s c, s₀ =>
    atCO (p.resource s₀) (p.fails s₀) (p.stops s₀)
      (hasSO (p.fails s) (p.stops s) (c.has p s))

/-- `get_completion_scheduler<t>(get_env(sndr), env)`, where the start
scheduler of `env` is the given one. -/
def complSched : Sndr Sch → Sch → Scheds Sch
  | .just t', s₀ => fun t => if t = t' then some s₀ else none
  | .schedule s, _ => schedOfSched s
  | .then_ th c, s₀ => schedThen th (c.has p s₀) (c.complSched s₀)
  | .continuesOn c s, s₀ => schedCO s (p.fails s) (p.stops s) (c.has p s₀)
  | .startsOn s c, _ => schedSO (p.fails s) (p.stops s) (c.complSched s)
  | .on s c, s₀ =>
    schedCO s₀ (p.fails s₀) (p.stops s₀)
      (hasSO (p.fails s) (p.stops s) (c.has p s))

/-- `get_completion_domain<t>(get_env(sndr), env)`, where the start scheduler
of `env` is the given one. -/
def complDomain [DecidableEq D] (ct : D → D → Option D) :
    Sndr Sch → Sch → Doms D
  | .just t', s₀ => fun t => if t = t' then some (.tag (p.dom s₀)) else none
  | .schedule s, _ => domOfSched (p.dom s)
  | .then_ th c, s₀ => domThen ct th (c.has p s₀) (c.complDomain ct s₀)
  | .continuesOn c s, s₀ =>
    domCO (p.dom s) (p.fails s) (p.stops s) (c.has p s₀)
  | .startsOn s c, _ => domSO (p.fails s) (p.stops s) (c.complDomain ct s)
  | .on s c, s₀ =>
    domCO (p.dom s₀) (p.fails s₀) (p.stops s₀)
      (hasSO (p.fails s) (p.stops s) (c.has p s))

end Sndr

/-! ### Signatures and sites agree -/

section HasIff

variable {R : Type}

theorem hasSched_iff (r : R) (f st : Bool) (t : Tag) :
    hasSched f st t = true ↔ ∃ x, atSched r f st t x := by
  cases t <;> simp [hasSched, atSched]

theorem hasThen_iff {h : Has} {a : At R} (th : Bool)
    (ih : ∀ t, h t = true ↔ ∃ x, a t x) (t : Tag) :
    hasThen th h t = true ↔ ∃ x, atThen th a t x := by
  cases t with
  | value => exact ih .value
  | stopped => exact ih .stopped
  | error =>
    simp only [hasThen, atThen, Bool.or_eq_true, Bool.and_eq_true, ih]
    constructor
    · rintro (⟨x, hx⟩ | ⟨ht, x, hx⟩)
      · exact ⟨x, Or.inl hx⟩
      · exact ⟨x, Or.inr ⟨ht, hx⟩⟩
    · rintro ⟨x, hx | ⟨ht, hx⟩⟩
      · exact Or.inl ⟨x, hx⟩
      · exact Or.inr ⟨ht, x, hx⟩

theorem hasCO_iff (r : R) (f st : Bool) (h : Has) (t : Tag) :
    hasCO f st h t = true ↔ ∃ x, atCO r f st h t x := by
  cases t <;> simp [hasCO, atCO, exists_or]

theorem hasSO_iff {h : Has} {a : At R} (f st : Bool)
    (ih : ∀ t, h t = true ↔ ∃ x, a t x) (t : Tag) :
    hasSO f st h t = true ↔ ∃ x, atSO f st a t x := by
  cases t <;> simp [hasSO, atSO, exists_or, ih]

end HasIff

/-- **A sender has a completion signature for a tag exactly when it can
complete with that tag somewhere.** -/
theorem Sndr.has_iff {Sch R D : Type} (p : Places Sch R D) (c : Sndr Sch)
    (s₀ : Sch) (t : Tag) :
    c.has p s₀ t = true ↔ ∃ x, c.completesAt p s₀ t x := by
  induction c generalizing s₀ t with
  | just t' =>
    simp only [Sndr.has, Sndr.completesAt, decide_eq_true_eq]
    exact ⟨fun h => ⟨_, h, rfl⟩, fun ⟨_, h, _⟩ => h⟩
  | schedule s => exact hasSched_iff _ _ _ t
  | then_ th c ih => exact hasThen_iff th (ih s₀) t
  | continuesOn c s _ => exact hasCO_iff _ _ _ _ t
  | startsOn s c ih => exact hasSO_iff _ _ (ih s) t
  | on s c _ => exact hasCO_iff _ _ _ _ t

/-! ### An advertised completion scheduler is true -/

/-- Rules 1 and 2 for completion schedulers: an advertised scheduler is for a
tag the sender can complete with, and every such completion happens on that
scheduler's resource. -/
def SchedOK {Sch R : Type} (res : Sch → R) (h : Has) (a : At R)
    (k : Scheds Sch) : Prop :=
  ∀ t s, k t = some s → h t = true ∧ ∀ x, a t x → x = Site.on (res s)

section SchedOK

variable {Sch R : Type} {res : Sch → R}

theorem schedOK_sched (res : Sch → R) (s : Sch) (f st : Bool) :
    SchedOK res (hasSched f st) (atSched (res s) f st) (schedOfSched s) := by
  intro t s' hk
  cases t <;> simp [schedOfSched] at hk
  subst hk
  exact ⟨rfl, fun x hx => by simpa [atSched] using hx⟩

theorem schedOK_then {h : Has} {a : At R} {k : Scheds Sch} (th : Bool)
    (hha : ∀ t x, a t x → h t = true) (ok : SchedOK res h a k) :
    SchedOK res (hasThen th h) (atThen th a) (schedThen th h k) := by
  intro t s hk
  cases t with
  | value => exact ok .value s hk
  | stopped => exact ok .stopped s hk
  | error =>
    cases th with
    | false =>
      have hc := ok .error s hk
      refine ⟨by simp [hasThen, hc.1], fun x hx => hc.2 x ?_⟩
      simpa [atThen] using hx
    | true =>
      cases he : h .error with
      | true => simp [schedThen, he] at hk
      | false =>
        have hc := ok .value s (by simpa [schedThen, he] using hk)
        refine ⟨by simp [hasThen, hc.1], fun x hx => hc.2 x ?_⟩
        have hx' : a .error x ∨ (true = true ∧ a .value x) := hx
        rcases hx' with hx' | ⟨_, hx'⟩
        · have := hha .error x hx'
          simp [he] at this
        · exact hx'

theorem schedOK_CO (res : Sch → R) (s : Sch) (f st : Bool) (h : Has) :
    SchedOK res (hasCO f st h) (atCO (res s) f st h) (schedCO s f st h) := by
  intro t s' hk
  cases t with
  | value =>
    cases hv : h .value <;> simp [schedCO, hv] at hk
    subst hk
    exact ⟨by simp [hasCO, hv], fun x hx => by simpa [atCO, hv] using hx⟩
  | error =>
    cases he : h .error <;> cases f <;> simp [schedCO, he] at hk
    subst hk
    exact ⟨by simp [hasCO, he], fun x hx => by simpa [atCO, he] using hx⟩
  | stopped =>
    cases hs : h .stopped <;> cases st <;> simp [schedCO, hs] at hk
    subst hk
    exact ⟨by simp [hasCO, hs], fun x hx => by simpa [atCO, hs] using hx⟩

theorem schedOK_SO {h : Has} {a : At R} {k : Scheds Sch} (f st : Bool)
    (ok : SchedOK res h a k) :
    SchedOK res (hasSO f st h) (atSO f st a) (schedSO f st k) := by
  intro t s hk
  cases t with
  | value =>
    have hc := ok .value s hk
    exact ⟨hc.1, fun x hx => hc.2 x (by simpa [atSO] using hx)⟩
  | error =>
    cases f with
    | true => simp [schedSO] at hk
    | false =>
      have hc := ok .error s (by simpa [schedSO] using hk)
      exact ⟨by simp [hasSO, hc.1],
        fun x hx => hc.2 x (by simpa [atSO] using hx)⟩
  | stopped =>
    cases st with
    | true => simp [schedSO] at hk
    | false =>
      have hc := ok .stopped s (by simpa [schedSO] using hk)
      exact ⟨by simp [hasSO, hc.1],
        fun x hx => hc.2 x (by simpa [atSO] using hx)⟩

end SchedOK

/-- **An advertised completion scheduler is true.** -/
theorem Sndr.complSched_sound {Sch R D : Type} (p : Places Sch R D)
    (c : Sndr Sch) (s₀ : Sch) :
    SchedOK p.resource (c.has p s₀) (c.completesAt p s₀)
      (c.complSched p s₀) := by
  induction c generalizing s₀ with
  | just t' =>
    intro t s hk
    simp only [Sndr.complSched] at hk
    split at hk
    · rename_i ht
      cases hk
      subst ht
      exact ⟨by simp [Sndr.has], fun x hx => hx.2⟩
    · cases hk
  | schedule s => exact schedOK_sched _ _ _ _
  | then_ th c ih =>
    exact schedOK_then th (fun t x hx => (c.has_iff p s₀ t).2 ⟨x, hx⟩) (ih s₀)
  | continuesOn c s _ => exact schedOK_CO _ _ _ _ _
  | startsOn s c ih => exact schedOK_SO _ _ (ih s)
  | on s c _ => exact schedOK_CO _ _ _ _ _

/-! ### An advertised completion domain is true -/

/-- `COMMON-DOMAIN` covers what each of its arguments covers. -/
theorem covers_commonDomainFlat {D : Type} [DecidableEq D]
    {ct : D → D → Option D} {ds : List (Dom D)} {d : Dom D} {x : D}
    (hd : d ∈ ds) (h : d.Covers ct x) : (commonDomainFlat ct ds).Covers ct x := by
  obtain ⟨y, hy, ha⟩ := h
  obtain ⟨z, hz, hb⟩ := absorbs_commonDomain (ct := ct) ds hd hy
  exact ⟨z, (mem_tags_commonDomainFlat ds z).2 hz, ha.trans hb⟩

/-- Rules 1 and 2 for completion domains: an advertised domain is for a tag
the sender can complete with, and every such completion happens on a resource
whose domain tag the advertised domain covers. -/
def DomOK {R D : Type} (ct : D → D → Option D) (dom : R → D) (h : Has)
    (a : At R) (k : Doms D) : Prop :=
  ∀ t d, k t = some d →
    h t = true ∧ ∀ x, a t x → ∃ r, x = Site.on r ∧ d.Covers ct (dom r)

section DomOK

variable {R D : Type} [DecidableEq D] {ct : D → D → Option D} {dom : R → D}

omit [DecidableEq D] in
theorem domOK_sched (ct : D → D → Option D) (dom : R → D) (r : R)
    (f st : Bool) :
    DomOK ct dom (hasSched f st) (atSched r f st) (domOfSched (dom r)) := by
  intro t d hk
  cases t <;> simp [domOfSched] at hk
  subst hk
  refine ⟨rfl, fun x hx => ⟨r, ?_, Dom.Covers.tag_self ct _⟩⟩
  simpa [atSched] using hx

theorem domOK_then {h : Has} {a : At R} {k : Doms D} (th : Bool)
    (hha : ∀ t x, a t x → h t = true) (ok : DomOK ct dom h a k) :
    DomOK ct dom (hasThen th h) (atThen th a) (domThen ct th h k) := by
  intro t d hk
  cases t with
  | value => exact ok .value d hk
  | stopped => exact ok .stopped d hk
  | error =>
    cases th with
    | false =>
      have hc := ok .error d hk
      refine ⟨by simp [hasThen, hc.1], fun x hx => hc.2 x ?_⟩
      simpa [atThen] using hx
    | true =>
      cases he : h .error with
      | false =>
        have hc := ok .value d (by simpa [domThen, he] using hk)
        refine ⟨by simp [hasThen, hc.1], fun x hx => hc.2 x ?_⟩
        have hx' : a .error x ∨ (true = true ∧ a .value x) := hx
        rcases hx' with hx' | ⟨_, hx'⟩
        · have := hha .error x hx'
          simp [he] at this
        · exact hx'
      | true =>
        cases hv : h .value with
        | false =>
          have hc := ok .error d (by simpa [domThen, he, hv] using hk)
          refine ⟨by simp [hasThen, he], fun x hx => hc.2 x ?_⟩
          have hx' : a .error x ∨ (true = true ∧ a .value x) := hx
          rcases hx' with hx' | ⟨_, hx'⟩
          · exact hx'
          · have := hha .value x hx'
            simp [hv] at this
        | true =>
          cases hke : k .error with
          | none => simp [domThen, he, hv, hke] at hk
          | some d₁ =>
            cases hkv : k .value with
            | none => simp [domThen, he, hv, hke, hkv] at hk
            | some d₂ =>
              simp [domThen, he, hv, hke, hkv] at hk
              subst hk
              refine ⟨by simp [hasThen, he], fun x hx => ?_⟩
              have hx' : a .error x ∨ (true = true ∧ a .value x) := hx
              rcases hx' with hx' | ⟨_, hx'⟩
              · obtain ⟨r, hr, hc⟩ := (ok .error d₁ hke).2 x hx'
                exact ⟨r, hr, covers_commonDomainFlat (by simp) hc⟩
              · obtain ⟨r, hr, hc⟩ := (ok .value d₂ hkv).2 x hx'
                exact ⟨r, hr, covers_commonDomainFlat (by simp) hc⟩

omit [DecidableEq D] in
theorem domOK_CO (ct : D → D → Option D) (dom : R → D) (r : R) (f st : Bool)
    (h : Has) :
    DomOK ct dom (hasCO f st h) (atCO r f st h) (domCO (dom r) f st h) := by
  intro t d hk
  cases t with
  | value =>
    cases hv : h .value <;> simp [domCO, hv] at hk
    subst hk
    refine ⟨by simp [hasCO, hv], fun x hx => ⟨r, ?_, Dom.Covers.tag_self ct _⟩⟩
    simpa [atCO, hv] using hx
  | error =>
    cases he : h .error <;> cases f <;> simp [domCO, he] at hk
    subst hk
    refine ⟨by simp [hasCO, he], fun x hx => ⟨r, ?_, Dom.Covers.tag_self ct _⟩⟩
    simpa [atCO, he] using hx
  | stopped =>
    cases hs : h .stopped <;> cases st <;> simp [domCO, hs] at hk
    subst hk
    refine ⟨by simp [hasCO, hs], fun x hx => ⟨r, ?_, Dom.Covers.tag_self ct _⟩⟩
    simpa [atCO, hs] using hx

omit [DecidableEq D] in
theorem domOK_SO {h : Has} {a : At R} {k : Doms D} (f st : Bool)
    (ok : DomOK ct dom h a k) :
    DomOK ct dom (hasSO f st h) (atSO f st a) (domSO f st k) := by
  intro t d hk
  cases t with
  | value =>
    have hc := ok .value d hk
    exact ⟨hc.1, fun x hx => hc.2 x (by simpa [atSO] using hx)⟩
  | error =>
    cases f with
    | true => simp [domSO] at hk
    | false =>
      have hc := ok .error d (by simpa [domSO] using hk)
      exact ⟨by simp [hasSO, hc.1],
        fun x hx => hc.2 x (by simpa [atSO] using hx)⟩
  | stopped =>
    cases st with
    | true => simp [domSO] at hk
    | false =>
      have hc := ok .stopped d (by simpa [domSO] using hk)
      exact ⟨by simp [hasSO, hc.1],
        fun x hx => hc.2 x (by simpa [atSO] using hx)⟩

end DomOK

/-- **An advertised completion domain is true.** -/
theorem Sndr.complDomain_sound {Sch R D : Type} [DecidableEq D]
    (p : Places Sch R D) (ct : D → D → Option D) (c : Sndr Sch) (s₀ : Sch) :
    DomOK ct p.domainOf (c.has p s₀) (c.completesAt p s₀)
      (c.complDomain p ct s₀) := by
  induction c generalizing s₀ with
  | just t' =>
    intro t d hk
    simp only [Sndr.complDomain] at hk
    split at hk
    · rename_i ht
      cases hk
      subst ht
      exact ⟨by simp [Sndr.has],
        fun x hx => ⟨_, hx.2, Dom.Covers.tag_self ct _⟩⟩
    · cases hk
  | schedule s => exact domOK_sched ct _ _ _ _
  | then_ th c ih =>
    exact domOK_then th (fun t x hx => (c.has_iff p s₀ t).2 ⟨x, hx⟩) (ih s₀)
  | continuesOn c s _ => exact domOK_CO ct _ _ _ _ _
  | startsOn s c ih => exact domOK_SO _ _ (ih s)
  | on s c _ => exact domOK_CO ct _ _ _ _ _

/-! ### A completion scheduler comes with a completion domain -/

/-- Whenever a completion scheduler is advertised, so is a completion domain,
and it covers the scheduler's resource. -/
def SchedDom {Sch D : Type} (ct : D → D → Option D) (dom : Sch → D)
    (ks : Scheds Sch) (kd : Doms D) : Prop :=
  ∀ t s, ks t = some s → ∃ d, kd t = some d ∧ d.Covers ct (dom s)

/-- **A sender with a completion scheduler for a tag has a completion domain
for it, which covers the scheduler's resource.** `get_completion_domain`
falls back to the completion scheduler's domain when the sender does not
answer; this says the fallback agrees with what the sender would have
answered. -/
theorem Sndr.complDomain_of_complSched {Sch R D : Type} [DecidableEq D]
    (p : Places Sch R D) (ct : D → D → Option D) (c : Sndr Sch) (s₀ : Sch) :
    SchedDom ct p.dom (c.complSched p s₀) (c.complDomain p ct s₀) := by
  induction c generalizing s₀ with
  | just t' =>
    intro t s hk
    simp only [Sndr.complSched] at hk
    split at hk
    · rename_i ht
      cases hk
      exact ⟨_, by simp [Sndr.complDomain, ht], Dom.Covers.tag_self ct _⟩
    · cases hk
  | schedule s =>
    intro t s' hk
    cases t <;> simp [Sndr.complSched, schedOfSched] at hk
    subst hk
    exact ⟨_, rfl, Dom.Covers.tag_self ct _⟩
  | then_ th c ih =>
    intro t s hk
    cases t with
    | value => exact ih s₀ .value s hk
    | stopped => exact ih s₀ .stopped s hk
    | error =>
      cases th with
      | false => exact ih s₀ .error s hk
      | true =>
        cases he : c.has p s₀ .error with
        | true => simp [Sndr.complSched, schedThen, he] at hk
        | false =>
          obtain ⟨d, hd, hc⟩ :=
            ih s₀ .value s (by simpa [Sndr.complSched, schedThen, he] using hk)
          exact ⟨d, by simp [Sndr.complDomain, domThen, he, hd], hc⟩
  | continuesOn c s _ =>
    intro t s' hk
    cases t with
    | value =>
      cases hv : c.has p s₀ .value <;>
        simp [Sndr.complSched, schedCO, hv] at hk
      subst hk
      exact ⟨_, by simp [Sndr.complDomain, domCO, hv],
        Dom.Covers.tag_self ct _⟩
    | error =>
      cases he : c.has p s₀ .error <;> cases hf : p.fails s <;>
        simp [Sndr.complSched, schedCO, he, hf] at hk
      subst hk
      exact ⟨_, by simp [Sndr.complDomain, domCO, he, hf],
        Dom.Covers.tag_self ct _⟩
    | stopped =>
      cases hs : c.has p s₀ .stopped <;> cases hf : p.stops s <;>
        simp [Sndr.complSched, schedCO, hs, hf] at hk
      subst hk
      exact ⟨_, by simp [Sndr.complDomain, domCO, hs, hf],
        Dom.Covers.tag_self ct _⟩
  | startsOn s c ih =>
    intro t s' hk
    cases t with
    | value => exact ih s .value s' hk
    | error =>
      cases hf : p.fails s with
      | true => simp [Sndr.complSched, schedSO, hf] at hk
      | false =>
        obtain ⟨d, hd, hc⟩ :=
          ih s .error s' (by simpa [Sndr.complSched, schedSO, hf] using hk)
        exact ⟨d, by simp [Sndr.complDomain, domSO, hf, hd], hc⟩
    | stopped =>
      cases hf : p.stops s with
      | true => simp [Sndr.complSched, schedSO, hf] at hk
      | false =>
        obtain ⟨d, hd, hc⟩ :=
          ih s .stopped s' (by simpa [Sndr.complSched, schedSO, hf] using hk)
        exact ⟨d, by simp [Sndr.complDomain, domSO, hf, hd], hc⟩
  | on s c _ =>
    intro t s' hk
    simp only [Sndr.complSched] at hk
    simp only [Sndr.complDomain]
    generalize hasSO (p.fails s) (p.stops s) (c.has p s) = h at hk ⊢
    cases t with
    | value =>
      cases hv : h .value <;> simp [schedCO, hv] at hk
      subst hk
      exact ⟨_, by simp [domCO, hv], Dom.Covers.tag_self ct _⟩
    | error =>
      cases he : h .error <;> cases hf : p.fails s₀ <;>
        simp [schedCO, he, hf] at hk
      subst hk
      exact ⟨_, by simp [domCO, he], Dom.Covers.tag_self ct _⟩
    | stopped =>
      cases hs : h .stopped <;> cases hf : p.stops s₀ <;>
        simp [schedCO, hs, hf] at hk
      subst hk
      exact ⟨_, by simp [domCO, hs], Dom.Covers.tag_self ct _⟩

/-! ### Completions on an unspecified agent -/

section Unspecified

variable {Sch R D : Type} {p : Places Sch R D}

/-- A tag with a completion on an unspecified agent has no completion
scheduler. -/
theorem Sndr.complSched_none_of_unspecified {c : Sndr Sch} {s₀ : Sch}
    {t : Tag} (h : c.completesAt p s₀ t .unspecified) :
    c.complSched p s₀ t = none := by
  cases hs : c.complSched p s₀ t with
  | none => rfl
  | some s => cases (c.complSched_sound p s₀ t s hs).2 _ h

/-- A tag with a completion on an unspecified agent has no completion
domain. -/
theorem Sndr.complDomain_none_of_unspecified [DecidableEq D]
    (ct : D → D → Option D) {c : Sndr Sch} {s₀ : Sch} {t : Tag}
    (h : c.completesAt p s₀ t .unspecified) :
    c.complDomain p ct s₀ t = none := by
  cases hd : c.complDomain p ct s₀ t with
  | none => rfl
  | some d =>
    obtain ⟨r, hr, _⟩ := (c.complDomain_sound p ct s₀ t d hd).2 _ h
    cases hr

/-- **No completion domain is right for a tag with a completion on an
unspecified agent.** `[exec.snd.general]`/3 nevertheless requires
`get_completion_domain` to be well-formed for every tag the sender can
complete with: its pack of domain tags cannot be formed for such an agent. -/
theorem no_sound_domain (ct : D → D → Option D) {c : Sndr Sch} {s₀ : Sch}
    {t : Tag} (h : c.completesAt p s₀ t .unspecified) :
    ¬ ∃ d : Dom D, ∀ x, c.completesAt p s₀ t x →
        ∃ r, x = Site.on r ∧ d.Covers ct (p.domainOf r) := by
  rintro ⟨d, hd⟩
  obtain ⟨r, hr, _⟩ := hd _ h
  cases hr

/-- `continues_on(c, sch)`: if `schedule(sch)` can fail and `c` completes at
all, an error completion can happen on an unspecified agent. -/
theorem continuesOn_error_unspecified {c : Sndr Sch} {s s₀ : Sch}
    (hf : p.fails s = true) (hc : (c.has p s₀).any = true) :
    (Sndr.continuesOn c s).completesAt p s₀ .error .unspecified :=
  Or.inr (Or.inl ⟨rfl, hf, hc, rfl⟩)

/-- `starts_on(sch, c)`: if `schedule(sch)` can fail, an error completion can
happen on an unspecified agent. -/
theorem startsOn_error_unspecified (c : Sndr Sch) {s : Sch} (s₀ : Sch)
    (hf : p.fails s = true) :
    (Sndr.startsOn s c).completesAt p s₀ .error .unspecified :=
  Or.inr (Or.inl ⟨rfl, hf, rfl⟩)

/-- A schedule-sender's error completion happens on an unspecified agent. -/
theorem schedule_error_unspecified {s : Sch} (s₀ : Sch)
    (hf : p.fails s = true) :
    (Sndr.schedule s).completesAt p s₀ .error .unspecified :=
  Or.inr (Or.inl ⟨rfl, hf, rfl⟩)

/-- **The draft's default is not true of a schedule-sender.** By
`[exec.get.compl.sched]`/5, a scheduler that does not answer
`get_completion_scheduler<set_error_t>` is its own answer, and `[exec.sched]`/6
makes that the schedule-sender's answer too. But the schedule-sender's error
completion need not happen on the scheduler
(cplusplus/sender-receiver#366). -/
theorem schedule_default_unsound {s : Sch} (s₀ : Sch)
    (hf : p.fails s = true) :
    ¬ ∀ x, (Sndr.schedule s).completesAt p s₀ .error x →
        x = Site.on (p.resource s) := by
  intro h
  cases h _ (schedule_error_unspecified s₀ hf)

end Unspecified

/-! ### `on` comes back -/

/-- **`on` completes where it was started.** If the start scheduler can
neither fail nor stop, it is the completion scheduler of `on(sch, c)` for
every tag `on(sch, c)` can complete with, whatever `sch` can do. A failure to
reach `sch` is itself delivered on the start scheduler. -/
theorem on_complSched {Sch R D : Type} (p : Places Sch R D) (s : Sch)
    (c : Sndr Sch) {s₀ : Sch} {t : Tag} (hf : p.fails s₀ = false)
    (hs : p.stops s₀ = false) (h : (Sndr.on s c).has p s₀ t = true) :
    (Sndr.on s c).complSched p s₀ t = some s₀ := by
  simp only [Sndr.has] at h
  simp only [Sndr.complSched]
  generalize hasSO (p.fails s) (p.stops s) (c.has p s) = g at h ⊢
  cases t <;> simp_all [hasCO, schedCO]

/-- `starts_on(sch, just())` completes with a value on `sch`. -/
theorem startsOn_just {Sch R D : Type} (p : Places Sch R D) (s s₀ : Sch) :
    (Sndr.startsOn s (.just .value)).complSched p s₀ .value = some s := by
  simp [Sndr.complSched, schedSO]

/-! ### Example: `continues_on(just(), sch)` with a scheduler that can fail -/

/-- Two schedulers on two resources in one domain. Scheduling can fail. -/
def failingPlaces : Places Bool Bool Unit where
  resource := id
  domainOf := fun _ => ()
  fails := fun _ => true
  stops := fun _ => false

/-- The sender has an error completion. -/
theorem ex_has_error :
    (Sndr.continuesOn (.just .value) true).has failingPlaces false .error
      = true := by
  simp [Sndr.has, hasCO, Has.any, failingPlaces]

/-- It has no error completion domain. -/
theorem ex_no_domain (ct : Unit → Unit → Option Unit) :
    (Sndr.continuesOn (.just .value) true).complDomain failingPlaces ct false
      .error = none := by
  simp [Sndr.complDomain, domCO, Sndr.has]

/-- Its value completions are on the target scheduler. -/
theorem ex_value_sched :
    (Sndr.continuesOn (.just .value) true).complSched failingPlaces false
      .value = some true := by
  simp [Sndr.complSched, schedCO, Sndr.has]

end StdExec
