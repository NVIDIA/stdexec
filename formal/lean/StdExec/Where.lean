import StdExec.SchedQueries

/-!
# Sites, places and the tables of the first adaptors
(`[exec.snd.general]`/3-4, `[exec.then]`, `[exec.continues.on]`,
`[exec.starts.on]`)

`SchedQueries.lean` states what an advertised completion scheduler or
completion domain promises (`CompletionLaws`). This module has the
vocabulary the sender modules use to say where completions happen, and the
tables for `schedule`, `then`, `continues_on` and `starts_on`. The senders
themselves are in `Let.lean` and later modules (`Beh`), and `Lookup.lean`
runs them through the queries of `SchedQueries.lean`.

## Where a completion happens

A completion is evaluated on an execution resource (`Site.on`), or on what
the draft calls "an unspecified execution agent" (`Site.unspecified`). The
draft does not say where a schedule-sender's own error and stopped
completions happen, so in the tables here those are unspecified, and so is
the completion "if scheduling onto `sch` fails". `Transfer.lean` has the
schedule-sender as a parameter instead, following the resolution proposed
in cplusplus/sender-receiver#377.

`Places` gives each scheduler its execution resource, each resource its
domain tag, and says whether `schedule(sch)` has an error or a stopped
completion.

## The tables

For each of the four senders: its completion signatures (`has*`), the sites
of its completions (`at*`), and the completion schedulers (`sched*`) and
completion domains (`dom*`) it advertises.

`[exec.snd.general]`/4: a sender has a completion scheduler for a tag if it
"can determine" that all its completions with that tag happen on one
scheduler. `[exec.snd.general]`/3: the completion domain for a tag is the
`COMMON-DOMAIN` of the domains of the agents that can evaluate such a
completion.

## What is proved of them

* `has*_iff`: there is a completion signature for a tag exactly when there
  is a site for it.
* `SchedOK` and `schedOK_*`: an advertised completion scheduler is true. The
  sender can complete with that tag, and every such completion happens on
  that scheduler's resource.
* `DomOK` and `domOK_*`: an advertised completion domain is true. Every
  such completion happens on a resource whose domain tag it covers.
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

/-! ### Places for the examples -/

/-- Two schedulers on two resources in one domain. Scheduling can fail. -/
def failingPlaces : Places Bool Bool Unit where
  resource := id
  domainOf := fun _ => ()
  fails := fun _ => true
  stops := fun _ => false

end StdExec
