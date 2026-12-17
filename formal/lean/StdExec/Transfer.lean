/-
Copyright (c) 2026 NVIDIA Corporation
Licensed under the Apache License Version 2.0 with LLVM Exceptions
(the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

  https://llvm.org/LICENSE.txt

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-/
import StdExec.Let

/-!
# `continues_on` over any schedule-sender

`Beh.continuesOn` fixes what `schedule(sch)` does when it fails: the
completion is on an agent that nothing names. Here the schedule-sender is a
parameter. `Beh.transfer c ss` is `continues_on(c, sch)` where `ss` is
`schedule(sch)`: `c`'s results are delivered where `ss` completes with a
value, and if `ss` completes with an error or with stopped, that completion
is delivered where `ss` evaluated it.

The schedule operation is started where `c` completes, which can be any of
several places. It is connected to the exposition-only *receiver-type*,
whose environment says nothing about where the operation is started
(`StartEnv.hide`). The rest of the outer environment is forwarded.

## Baseline

The draft is read with the resolutions proposed in these issues of
cplusplus/sender-receiver, besides those `Let.lean` assumes:

* #377, second part: a scheduling failure is delivered where the schedule
  operation completed, so `continues_on` forwards the schedule-sender's
  error and stopped completions and attributes.
* #378, as extended to `continues_on`: *`receiver-type`*`::get_env` returns
  `HIDE-SCHED` of the outer receiver's environment.

The draft does not say how `continues_on` computes its attributes. Here
they are computed from the schedule-sender's.

## What is proved

* `Beh.transfer_okAt`: what `continues_on` advertises is true if what the
  schedule-sender advertises is true wherever `c` completes. Nothing is
  assumed about what `c` advertises.
* `Beh.transfer_sites_schedule`: with `Beh.schedule` it completes where
  `Beh.continuesOn` does.
* `exVia_dom`, `exVia_okAt`: if the schedule-sender says in which domain a
  failure is delivered, `continues_on` has an error completion domain, and
  it is true. `exVia_none`: if the schedule-sender does not say,
  `continues_on` has none.
* `exInline_sched`, `exInline_okAt`: a schedule-sender that reads its
  environment, as `inline_scheduler`'s does.
  `continues_on(schedule(a), inline_scheduler())` completes on `a`,
  advertises no value completion scheduler, and what it advertises is true
  if `get_domain` of an environment that says nothing is ill-formed. With
  the draft's `default_domain` fallback it need not be (the known
  limitation recorded in cplusplus/sender-receiver#378).
-/

namespace StdExec

section Transfer

variable {Sch R D : Type}

theorem Has.any_iff (h : Has) : h.any = true ↔ ∃ t, h t = true := by
  simp only [Has.any, Bool.or_eq_true]
  constructor
  · rintro ((h | h) | h)
    · exact ⟨_, h⟩
    · exact ⟨_, h⟩
    · exact ⟨_, h⟩
  · rintro ⟨t, h⟩
    cases t
    · exact .inl (.inl h)
    · exact .inl (.inr h)
    · exact .inr h

/-- The two places a completion of `continues_on(c, sch)` with tag `t` comes
from, for `ss` the sender `schedule(sch)`: a result of `c` with that tag,
delivered where `ss` completes with a value; and, for an error or stopped,
`ss`'s own completion with that tag, after any completion of `c`. `ss` is
given an environment that says nothing about where it is started. -/
def transferSrcs (c ss : Beh Sch R D) (e : StartEnv Sch D) (t : Tag) :
    List (Src Sch R D) :=
  [ { live := c.has e t && ss.has e.hide .value
      sites := fun x₀ x => ∃ y, c.sites e x₀ t y ∧ ss.sites e.hide y .value x
      sched := ss.sched e.hide .value
      dom := ss.dom e.hide .value },
    { live := decide (t ≠ .value) && (c.has e).any && ss.has e.hide t
      sites := fun x₀ x =>
        t ≠ .value ∧ ∃ t' y, c.sites e x₀ t' y ∧ ss.sites e.hide y t x
      sched := ss.sched e.hide t
      dom := ss.dom e.hide t } ]

/-- `continues_on(c, sch)`, for `ss` the sender `schedule(sch)`. -/
def Beh.transfer [DecidableEq D] (ct : D → D → Option D)
    (c ss : Beh Sch R D) : Beh Sch R D where
  has e t := joinHas (transferSrcs c ss e t)
  sites e x₀ t x := joinSites (transferSrcs c ss e t) x₀ x
  sched e t := joinSched (transferSrcs c ss e t)
  dom e t := joinDom ct (transferSrcs c ss e t)

theorem Beh.transfer_hasIff [DecidableEq D] (ct : D → D → Option D)
    {c ss : Beh Sch R D} (hc : c.HasIff) (hs : ss.HasIff) :
    (Beh.transfer ct c ss).HasIff := by
  intro e x₀ t
  refine joinHas_iff fun s hsrc => ?_
  simp only [transferSrcs, List.mem_cons, List.not_mem_nil, or_false] at hsrc
  rcases hsrc with rfl | rfl
  · simp only [Bool.and_eq_true]
    constructor
    · rintro ⟨h1, h2⟩
      obtain ⟨y, hy⟩ := (hc e x₀ t).1 h1
      obtain ⟨x, hx⟩ := (hs _ y .value).1 h2
      exact ⟨x, y, hy, hx⟩
    · rintro ⟨x, y, hy, hx⟩
      exact ⟨(hc e x₀ t).2 ⟨y, hy⟩, (hs _ y .value).2 ⟨x, hx⟩⟩
  · simp only [Bool.and_eq_true, decide_eq_true_eq, Has.any_iff]
    constructor
    · rintro ⟨⟨hne, t', ht'⟩, h2⟩
      obtain ⟨y, hy⟩ := (hc e x₀ t').1 ht'
      obtain ⟨x, hx⟩ := (hs _ y t).1 h2
      exact ⟨x, hne, t', y, hy, hx⟩
    · rintro ⟨x, hne, t', y, hy, hx⟩
      exact ⟨⟨hne, t', (hc e x₀ t').2 ⟨y, hy⟩⟩, (hs _ y t).2 ⟨x, hx⟩⟩

/-- What is known about each source is true, if what the schedule-sender
advertises is true wherever `c` completes. -/
theorem transferSrcs_ok {p : Places Sch R D} {ct : D → D → Option D}
    {c ss : Beh Sch R D} {e : StartEnv Sch D} {x₀ : Site R} (hc : c.HasIff)
    (hs : ss.HasIff)
    (oks : ∀ t y, c.sites e x₀ t y → ss.OKAt p ct e.hide y) (t : Tag) :
    ∀ s, s ∈ transferSrcs c ss e t → s.OK p.resource ct p.domainOf x₀ := by
  intro s hsrc
  simp only [transferSrcs, List.mem_cons, List.not_mem_nil, or_false] at hsrc
  rcases hsrc with rfl | rfl
  · refine ⟨?_, ?_, ?_⟩
    · rintro x ⟨y, hy, hx⟩
      simp [(hc e x₀ t).2 ⟨y, hy⟩, (hs _ y .value).2 ⟨x, hx⟩]
    · rintro sc h x ⟨y, hy, hx⟩
      exact ((oks t y hy).1 .value sc h).2 x hx
    · rintro d h x ⟨y, hy, hx⟩
      exact ((oks t y hy).2 .value d h).2 x hx
  · refine ⟨?_, ?_, ?_⟩
    · rintro x ⟨hne, t', y, hy, hx⟩
      have hany : (c.has e).any = true :=
        (Has.any_iff _).2 ⟨t', (hc e x₀ t').2 ⟨y, hy⟩⟩
      simp [hne, hany, (hs _ y t).2 ⟨x, hx⟩]
    · rintro sc h x ⟨_, t', y, hy, hx⟩
      exact ((oks t' y hy).1 t sc h).2 x hx
    · rintro d h x ⟨_, t', y, hy, hx⟩
      exact ((oks t' y hy).2 t d h).2 x hx

/-- **What `continues_on` advertises is true, if what the schedule-sender
advertises is true wherever `c` completes.** -/
theorem Beh.transfer_okAt [DecidableEq D] {p : Places Sch R D}
    {ct : D → D → Option D} {c ss : Beh Sch R D} {e : StartEnv Sch D}
    {x₀ : Site R} (hc : c.HasIff) (hs : ss.HasIff)
    (oks : ∀ t y, c.sites e x₀ t y → ss.OKAt p ct e.hide y) :
    (Beh.transfer ct c ss).OKAt p ct e x₀ :=
  ⟨fun t _ hk => joinSched_ok (transferSrcs_ok hc hs oks t) hk,
    fun t _ hk => joinDom_ok (transferSrcs_ok hc hs oks t) hk⟩

/-! ### Schedule-senders -/

/-- What `schedule(sch)` advertises is true wherever it is started and
whatever its environment says. -/
theorem Beh.schedule_okAt [DecidableEq D] (p : Places Sch R D)
    (ct : D → D → Option D) (s : Sch) (e : StartEnv Sch D) (x₀ : Site R) :
    (Beh.schedule p s).OKAt p ct e x₀ :=
  ⟨schedOK_sched _ _ _ _, domOK_sched ct _ _ _ _⟩

/-- **With `Beh.schedule`, it completes where `Beh.continuesOn` does.** -/
theorem Beh.transfer_sites_schedule [DecidableEq D] (p : Places Sch R D)
    (ct : D → D → Option D) {c : Beh Sch R D} (hc : c.HasIff) (s : Sch)
    (e : StartEnv Sch D) (x₀ x : Site R) (t : Tag) :
    (Beh.transfer ct c (Beh.schedule p s)).sites e x₀ t x ↔
      (Beh.continuesOn p c s).sites e x₀ t x := by
  simp only [Beh.transfer, joinSites, transferSrcs, List.mem_cons,
    List.not_mem_nil, or_false, Beh.schedule, Beh.continuesOn, atCO, atSched]
  constructor
  · rintro ⟨src, rfl | rfl, h⟩
    · obtain ⟨y, hy, hx⟩ := h
      rcases hx with ⟨_, hx⟩ | ⟨hv, _⟩ | ⟨hv, _⟩
      · exact .inl ⟨(hc e x₀ t).2 ⟨y, hy⟩, hx⟩
      · cases hv
      · cases hv
    · obtain ⟨hne, t', y, hy, hx⟩ := h
      have hany : (c.has e).any = true :=
        (Has.any_iff _).2 ⟨t', (hc e x₀ t').2 ⟨y, hy⟩⟩
      rcases hx with ⟨hv, _⟩ | ⟨ht, hf, hx⟩ | ⟨ht, hst, hx⟩
      · exact absurd hv hne
      · exact .inr (.inl ⟨ht, hf, hany, hx⟩)
      · exact .inr (.inr ⟨ht, hst, hany, hx⟩)
  · rintro (⟨ht, hx⟩ | ⟨ht, hf, hany, hx⟩ | ⟨ht, hst, hany, hx⟩)
    · obtain ⟨y, hy⟩ := (hc e x₀ t).1 ht
      exact ⟨_, .inl rfl, y, hy, .inl ⟨trivial, hx⟩⟩
    · obtain ⟨t', ht'⟩ := (Has.any_iff _).1 hany
      obtain ⟨y, hy⟩ := (hc e x₀ t').1 ht'
      exact ⟨_, .inr rfl, by simp [ht], t', y, hy, .inr (.inl ⟨ht, hf, hx⟩)⟩
    · obtain ⟨t', ht'⟩ := (Has.any_iff _).1 hany
      obtain ⟨y, hy⟩ := (hc e x₀ t').1 ht'
      exact ⟨_, .inr rfl, by simp [ht], t', y, hy, .inr (.inr ⟨ht, hst, hx⟩)⟩

/-- `schedule(sch)` for a scheduler whose scheduling failures are delivered
on the site `u`, and whose schedule-sender answers
`get_completion_domain<set_error_t>` and `<set_stopped_t>` with `du`. -/
def Beh.scheduleAt (p : Places Sch R D) (s : Sch) (u : Site R)
    (du : Option (Dom D)) : Beh Sch R D where
  has _ := hasSched (p.fails s) (p.stops s)
  sites _ _ t x :=
    match t with
    | .value => x = .on (p.resource s)
    | .error => p.fails s = true ∧ x = u
    | .stopped => p.stops s = true ∧ x = u
  sched _ := schedOfSched s
  dom _ t :=
    match t with
    | .value => some (.tag (p.dom s))
    | .error => if p.fails s then du else none
    | .stopped => if p.stops s then du else none

theorem Beh.scheduleAt_hasIff (p : Places Sch R D) (s : Sch) (u : Site R)
    (du : Option (Dom D)) : (Beh.scheduleAt p s u du).HasIff := by
  intro e x₀ t
  cases t <;> simp [Beh.scheduleAt, hasSched]

/-- What it advertises is true if `du`, when given, covers the domain of the
resource the failures are delivered on. -/
theorem Beh.scheduleAt_okAt [DecidableEq D] (p : Places Sch R D)
    (ct : D → D → Option D) (s : Sch) {u : Site R} {du : Option (Dom D)}
    (h : ∀ d, du = some d → ∃ r, u = .on r ∧ d.Covers ct (p.domainOf r))
    (e : StartEnv Sch D) (x₀ : Site R) :
    (Beh.scheduleAt p s u du).OKAt p ct e x₀ := by
  refine ⟨fun t sc hk => ?_, fun t d hk => ?_⟩
  · cases t <;> simp only [Beh.scheduleAt, schedOfSched] at hk
    · cases hk
      exact ⟨rfl, fun x hx => hx⟩
    · cases hk
    · cases hk
  · cases t <;> simp only [Beh.scheduleAt] at hk ⊢
    · cases hk
      exact ⟨rfl, fun x hx => ⟨_, hx, Dom.Covers.tag_self ct _⟩⟩
    · split at hk
      · rename_i hf
        obtain ⟨r, hr, hcov⟩ := h d hk
        exact ⟨by simp [hasSched, hf],
          fun x hx => ⟨r, hx.2.trans hr, hcov⟩⟩
      · cases hk
    · split at hk
      · rename_i hst
        obtain ⟨r, hr, hcov⟩ := h d hk
        exact ⟨by simp [hasSched, hst],
          fun x hx => ⟨r, hx.2.trans hr, hcov⟩⟩
      · cases hk

end Transfer

/-! ### Example: a scheduling failure delivered on a known resource

The places of `Where.lean`'s example: two schedulers `o` (`false`) and `a`
(`true`) whose schedule-senders can fail. A failure to schedule onto `a` is
delivered on `o`'s resource. -/

section ExVia

variable (ct : Unit → Unit → Option Unit) (dfl : Option Unit)

/-- `continues_on(just(), a)`. `du` is what `schedule(a)` answers for its
error completion domain. -/
def exVia (du : Option (Dom Unit)) : Beh Bool Bool Unit :=
  Beh.transfer ct (Beh.just failingPlaces dfl .value)
    (Beh.scheduleAt failingPlaces true (.on false) du)

/-- **If the schedule-sender says in which domain a failure is delivered,
`continues_on` has an error completion domain.** -/
theorem exVia_dom :
    ((exVia ct dfl (some (.tag ()))).dom ex2Env .error).isSome = true :=
  rfl

/-- **And what it advertises is true.** -/
theorem exVia_okAt (x₀ : Site Bool) :
    (exVia ct dfl (some (.tag ()))).OKAt failingPlaces ct ex2Env x₀ :=
  Beh.transfer_okAt (Beh.just_sound failingPlaces ct dfl .value).1
    (Beh.scheduleAt_hasIff _ _ _ _) fun _ y _ =>
      Beh.scheduleAt_okAt failingPlaces ct true
        (fun d hd => by
          cases hd
          exact ⟨false, rfl, Dom.Covers.tag_self ct _⟩)
        _ y

/-- If the schedule-sender does not say, `continues_on` has no error
completion domain. -/
theorem exVia_none : (exVia ct dfl none).dom ex2Env .error = none :=
  rfl

end ExVia

/-! ### Example: `continues_on(schedule(a), inline_scheduler())`

`schedule(inline_scheduler())` completes where it is started, and reports
the start scheduler of its environment: the same sender, to this model, as
`just()`. Inside `continues_on` it is started where `schedule(a)` completes,
on `a`, and its environment names no start scheduler. -/

section ExInline

variable (ct : Unit → Unit → Option Unit) (dfl : Option Unit)

/-- `continues_on(schedule(a), inline_scheduler())`. -/
def exInline : Beh Bool Bool Unit :=
  Beh.transfer ct (Beh.schedule twoPlaces true)
    (Beh.just twoPlaces dfl .value)

/-- It completes with a value on `a`. -/
theorem exInline_site :
    (exInline ct dfl).sites ex2Env (.on false) .value (.on true) :=
  ⟨_, .head _, .on true, .inl ⟨rfl, rfl⟩, rfl, rfl⟩

/-- It advertises no value completion scheduler. -/
theorem exInline_sched : (exInline ct dfl).sched ex2Env .value = none :=
  rfl

/-- **What it advertises is true**, if `get_domain` of an environment that
says nothing is ill-formed. -/
theorem exInline_okAt (x₀ : Site Bool) :
    (exInline ct none).OKAt twoPlaces ct ex2Env x₀ :=
  Beh.transfer_okAt (Beh.schedule_sound twoPlaces ct none true).1
    (Beh.just_sound twoPlaces ct none .value).1 fun _ y _ =>
      (Beh.just_sound twoPlaces ct none .value).2 _ y
        (StartEnv.trueAt_hide twoPlaces ct _ y)

end ExInline

end StdExec
