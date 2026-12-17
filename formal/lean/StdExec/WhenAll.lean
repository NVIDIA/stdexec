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
import StdExec.Dispatch
import StdExec.Transfer

/-!
# `when_all`: where it completes, and what it can advertise
(`[exec.when.all]`, `[exec.snd.general]`/3-4)

`when_all(sndrs...)` starts every child where it is started, with the
environment of its receiver (apart from the stop token), and waits for all of
them. The stop token the children see is that of `when_all`'s own stop
source, which can be stopped whatever the outer receiver says: a child `c`
is `c.stoppable` here (`Stop.lean`). It completes its receiver inside the
completion of **whichever child arrives last** (`[exec.when.all]`/11,
`arrive`). What it completes with is decided by all the children together
(/15, /17):

* a value, if every child completed with a value;
* an error, if some child completed with an error, or decay-copying some
  child's values threw;
* stopped, if some child completed with stopped and there was no error.

So the result one child decides can be delivered on the execution agent of
another child's completion, with a different tag. Every other sender in this
model delivers a result where the child that produced it completed.

`[exec.when.all]` says nothing about completion schedulers or completion
domains, so `[exec.snd.general]`/3-4 decide them: the completion domain for a
tag is the common domain of every execution agent that could evaluate a
completion with that tag. This module works out what that asks of `when_all`.

## The model

A `Run` gives each child one completion, a tag and a site, that the child can
produce when started on the start site. `Joint` is the rule above.
`whenAllSites` says `when_all` completes with tag `t` on site `x` when some
run has outcome `t` and some child's completion in it is on `x`.

`Beh.whenAll` takes the rule for the attributes as a parameter: for each tag
of `when_all`, the tags of the children whose completion schedulers and
domains are joined (with `joinSched` and `joinDom` of `Let.lean`, that is,
`COMMON-DOMAIN` with the flattening fallback of
cplusplus/sender-receiver#363).

* `perTag`: a tag is joined from the children's answers for the same tag.
* `feeds`: `set_value` from the children's `set_value`; `set_stopped` from
  their `set_value` and `set_stopped`; `set_error` from all three.

## Results

* `Beh.whenAll_hasIff`: the completion signatures. `when_all` can complete
  with a value iff every child can; with an error iff every child can
  complete and some child has an error (or values whose copy can throw);
  with stopped iff every child has a value or stopped completion and some
  child has a stopped one.
* `whenAllSites_feeds`: a completion of `when_all` with tag `t` is evaluated
  where some child completes with one of the tags `feeds t`.
* `Beh.whenAll_okAt`, `Beh.whenAll_sound`: **with `feeds`, what `when_all`
  advertises is true** whenever what its children advertise is.
* `Beh.whenAll_perTag_value`: for `set_value` the two rules agree.
* `exPerTag_unsound`: **the per-tag rule is false for `set_error`.** For
  `when_all(just_error(e), schedule(a))` started on `b`, it gives `b`'s
  domain as the `set_error` completion domain, and `set_error` is evaluated
  on `a`.
* `exStopped_perTag_unsound`: the same for `set_stopped`, with
  `just_stopped()` in place of `just_error(e)`.
* `exOne_*`: the `feeds` rule is true but not exact. For one child that
  completes with a value on `b` and an error on `a`, every `set_error` of
  `when_all` is on `a`; the rule gives the indeterminate domain over both
  and no completion scheduler.
* `Algo.whenAll_keyOK`: the set-value pass of `transform_sender` dispatches
  on the `set_value` completion domain, which covers every site where the
  values are combined and sent. `exKey_start`: it need not cover the site
  where the children are started.

## Not modeled

`when_all_with_variant`, which lowers to `when_all(into_variant(sndrs)...)`.
The effect of a stop request on what a child completes with: a child may
complete with any tag it has. The order of arrival: any child may be last,
although a child that completes inside its own `start` is never last when a
later child exists. That only adds completion sites, so the soundness
results still hold; the examples use orders that can happen.

The signatures here are exactly what `when_all` can complete with. The
draft's can be more: `set_stopped_t()` is there whenever some child has it
(/15, *sends-stopped*), also when another child can only complete with an
error, so that `when_all` never completes with stopped.
-/

namespace StdExec

section WhenAll

variable {Sch R D : Type}

/-! ### Runs -/

/-- Each child, started on `x₀` with environment `e`, completes once: with
this tag, on this site. -/
inductive Run (e : StartEnv Sch D) (x₀ : Site R) :
    List (Beh Sch R D) → List (Tag × Site R) → Prop where
  | nil : Run e x₀ [] []
  | cons {c : Beh Sch R D} {a : Tag × Site R} {cs : List (Beh Sch R D)}
      {r : List (Tag × Site R)} (h : c.sites e x₀ a.1 a.2)
      (hr : Run e x₀ cs r) : Run e x₀ (c :: cs) (a :: r)

/-- `[exec.when.all]`/15, /17: what `when_all` completes with, given what
its children completed with. `thr`: decay-copying a child's values can
throw. -/
def Joint (thr : Bool) (r : List (Tag × Site R)) : Tag → Prop
  | .value => ∀ a, a ∈ r → a.1 = .value
  | .error =>
    (∃ a, a ∈ r ∧ a.1 = .error) ∨ (thr = true ∧ ∃ a, a ∈ r ∧ a.1 = .value)
  | .stopped => (∀ a, a ∈ r → a.1 ≠ .error) ∧ ∃ a, a ∈ r ∧ a.1 = .stopped

/-- `[exec.when.all]`/11: the receiver is completed inside the completion of
the child that arrives last, which can be any of them. -/
def whenAllSites (thr : Bool) (cs : List (Beh Sch R D)) (e : StartEnv Sch D)
    (x₀ : Site R) : At R :=
  fun t x => ∃ r, Run e x₀ cs r ∧ Joint thr r t ∧ ∃ a, a ∈ r ∧ a.2 = x

theorem Run.mem_right {e : StartEnv Sch D} {x₀ : Site R}
    {cs : List (Beh Sch R D)} {r : List (Tag × Site R)} (h : Run e x₀ cs r)
    {a : Tag × Site R} (ha : a ∈ r) : ∃ c, c ∈ cs ∧ c.sites e x₀ a.1 a.2 := by
  induction h with
  | nil => cases ha
  | cons h _ ih =>
    rcases List.mem_cons.1 ha with rfl | ha'
    · exact ⟨_, List.mem_cons_self, h⟩
    · obtain ⟨c, hc, hs⟩ := ih ha'
      exact ⟨c, List.mem_cons_of_mem _ hc, hs⟩

theorem Run.mem_left {e : StartEnv Sch D} {x₀ : Site R}
    {cs : List (Beh Sch R D)} {r : List (Tag × Site R)} (h : Run e x₀ cs r)
    {c : Beh Sch R D} (hc : c ∈ cs) : ∃ a, a ∈ r ∧ c.sites e x₀ a.1 a.2 := by
  induction h with
  | nil => cases hc
  | cons h _ ih =>
    rcases List.mem_cons.1 hc with rfl | hc'
    · exact ⟨_, List.mem_cons_self, h⟩
    · obtain ⟨a, ha, hs⟩ := ih hc'
      exact ⟨a, List.mem_cons_of_mem _ ha, hs⟩

/-- If each child has a completion with some property, there is a run in
which every child's completion has it. -/
theorem Run.exists_of {e : StartEnv Sch D} {x₀ : Site R}
    (P : Beh Sch R D → Tag × Site R → Prop) :
    ∀ cs : List (Beh Sch R D),
      (∀ c, c ∈ cs → ∃ a, c.sites e x₀ a.1 a.2 ∧ P c a) →
      ∃ r, Run e x₀ cs r ∧ (∀ a, a ∈ r → ∃ c, c ∈ cs ∧ P c a) ∧
        ∀ c, c ∈ cs → ∃ a, a ∈ r ∧ P c a
  | [], _ => ⟨[], .nil, fun _ h => (by cases h), fun _ h => (by cases h)⟩
  | c :: cs, h => by
    obtain ⟨a, hs, hp⟩ := h c List.mem_cons_self
    obtain ⟨r, hr, h₁, h₂⟩ :=
      Run.exists_of P cs fun c' hc' => h c' (List.mem_cons_of_mem _ hc')
    refine ⟨a :: r, .cons hs hr, fun a' ha' => ?_, fun c' hc' => ?_⟩
    · rcases List.mem_cons.1 ha' with rfl | ha''
      · exact ⟨c, List.mem_cons_self, hp⟩
      · obtain ⟨c', hc', hp'⟩ := h₁ a' ha''
        exact ⟨c', List.mem_cons_of_mem _ hc', hp'⟩
    · rcases List.mem_cons.1 hc' with rfl | hc''
      · exact ⟨a, List.mem_cons_self, hp⟩
      · obtain ⟨a', ha', hp'⟩ := h₂ c' hc''
        exact ⟨a', List.mem_cons_of_mem _ ha', hp'⟩

/-! ### Completion signatures -/

/-- The completion signatures of `when_all`, from those of its children. -/
def whenAllHas (thr : Bool) (hs : List Has) : Has
  | .value => !hs.isEmpty && hs.all (· .value)
  | .error =>
    hs.all Has.any && (hs.any (· .error) || (thr && hs.any (· .value)))
  | .stopped => hs.all (fun h => h .value || h .stopped) && hs.any (· .stopped)

/-- **`when_all` has a completion signature for a tag exactly when it can
complete with it.** -/
theorem whenAllHas_iff (thr : Bool) {cs : List (Beh Sch R D)}
    (hc : ∀ c, c ∈ cs → c.HasIff) (e : StartEnv Sch D) (x₀ : Site R)
    (t : Tag) :
    whenAllHas thr (cs.map (·.has e)) t = true ↔
      ∃ x, whenAllSites thr cs e x₀ t x := by
  have site {c : Beh Sch R D} (hm : c ∈ cs) {t' : Tag}
      (h : c.has e t' = true) : ∃ x, c.sites e x₀ t' x :=
    (hc c hm e x₀ t').1 h
  have sig {c : Beh Sch R D} (hm : c ∈ cs) {a : Tag × Site R}
      (h : c.sites e x₀ a.1 a.2) : c.has e a.1 = true :=
    (hc c hm e x₀ a.1).2 ⟨a.2, h⟩
  have all_iff (q : Has → Bool) :
      (cs.map (·.has e)).all q = true ↔ ∀ c, c ∈ cs → q (c.has e) = true := by
    simp [List.all_eq_true]
  have any_iff (q : Has → Bool) :
      (cs.map (·.has e)).any q = true ↔ ∃ c, c ∈ cs ∧ q (c.has e) = true := by
    simp [List.any_eq_true]
  have ne_iff : (!(cs.map (·.has e)).isEmpty) = true ↔ cs ≠ [] := by
    cases cs <;> simp
  cases t with
  | value =>
    simp only [whenAllHas, Bool.and_eq_true, all_iff, ne_iff]
    constructor
    · rintro ⟨hne, hall⟩
      obtain ⟨r, hr, h₁, h₂⟩ :=
        Run.exists_of (e := e) (x₀ := x₀) (fun _ a => a.1 = .value) cs
          fun c hm => by
            obtain ⟨x, hx⟩ := site hm (hall c hm)
            exact ⟨(.value, x), hx, rfl⟩
      obtain ⟨c₀, hc₀⟩ := List.exists_mem_of_ne_nil cs hne
      obtain ⟨a, ha, _⟩ := h₂ c₀ hc₀
      refine ⟨a.2, r, hr, fun a' ha' => ?_, a, ha, rfl⟩
      obtain ⟨_, _, hp⟩ := h₁ a' ha'
      exact hp
    · rintro ⟨x, r, hr, ho, a, ha, _⟩
      obtain ⟨c₀, hc₀, _⟩ := hr.mem_right ha
      refine ⟨List.ne_nil_of_mem hc₀, fun c hm => ?_⟩
      obtain ⟨a', ha', hs⟩ := hr.mem_left hm
      have := sig hm hs
      rwa [ho a' ha'] at this
  | error =>
    simp only [whenAllHas, Bool.and_eq_true, Bool.or_eq_true, all_iff,
      any_iff]
    constructor
    · rintro ⟨hall, hsome⟩
      have pick (c₀ : Beh Sch R D) (t₀ : Tag) (hm₀ : c₀ ∈ cs)
          (h₀ : c₀.has e t₀ = true) :
          ∃ r, Run e x₀ cs r ∧ ∃ a, a ∈ r ∧ a.1 = t₀ := by
        obtain ⟨r, hr, _, h₂⟩ :=
          Run.exists_of (e := e) (x₀ := x₀) (fun c a => c = c₀ → a.1 = t₀) cs
            fun c hm => by
              rcases Classical.em (c = c₀) with rfl | hne
              · obtain ⟨x, hx⟩ := site hm h₀
                exact ⟨(t₀, x), hx, fun _ => rfl⟩
              · obtain ⟨t', ht'⟩ := (Has.any_iff _).1 (hall c hm)
                obtain ⟨x, hx⟩ := site hm ht'
                exact ⟨(t', x), hx, fun h => absurd h hne⟩
        obtain ⟨a, ha, hp⟩ := h₂ c₀ hm₀
        exact ⟨r, hr, a, ha, hp rfl⟩
      rcases hsome with ⟨c₀, hm₀, h₀⟩ | ⟨hthr, c₀, hm₀, h₀⟩
      · obtain ⟨r, hr, a, ha, hat⟩ := pick c₀ .error hm₀ h₀
        exact ⟨a.2, r, hr, .inl ⟨a, ha, hat⟩, a, ha, rfl⟩
      · obtain ⟨r, hr, a, ha, hat⟩ := pick c₀ .value hm₀ h₀
        exact ⟨a.2, r, hr, .inr ⟨hthr, a, ha, hat⟩, a, ha, rfl⟩
    · rintro ⟨x, r, hr, ho, _⟩
      refine ⟨fun c hm => ?_, ?_⟩
      · obtain ⟨a, _, hs⟩ := hr.mem_left hm
        exact (Has.any_iff _).2 ⟨a.1, sig hm hs⟩
      · rcases ho with ⟨a, ha, hat⟩ | ⟨hthr, a, ha, hat⟩
        · obtain ⟨c, hm, hs⟩ := hr.mem_right ha
          have := sig hm hs
          rw [hat] at this
          exact .inl ⟨c, hm, this⟩
        · obtain ⟨c, hm, hs⟩ := hr.mem_right ha
          have := sig hm hs
          rw [hat] at this
          exact .inr ⟨hthr, c, hm, this⟩
  | stopped =>
    simp only [whenAllHas, Bool.and_eq_true, Bool.or_eq_true, all_iff,
      any_iff]
    constructor
    · rintro ⟨hall, c₀, hm₀, h₀⟩
      obtain ⟨r, hr, h₁, h₂⟩ :=
        Run.exists_of (e := e) (x₀ := x₀)
          (fun c a => a.1 ≠ .error ∧ (c = c₀ → a.1 = .stopped)) cs
          fun c hm => by
            rcases Classical.em (c = c₀) with rfl | hne
            · obtain ⟨x, hx⟩ := site hm h₀
              exact ⟨(.stopped, x), hx, by simp, fun _ => rfl⟩
            · rcases hall c hm with hv | hst
              · obtain ⟨x, hx⟩ := site hm hv
                exact ⟨(.value, x), hx, by simp, fun h => absurd h hne⟩
              · obtain ⟨x, hx⟩ := site hm hst
                exact ⟨(.stopped, x), hx, by simp, fun h => absurd h hne⟩
      obtain ⟨a, ha, hp⟩ := h₂ c₀ hm₀
      refine ⟨a.2, r, hr, ⟨fun a' ha' => ?_, a, ha, hp.2 rfl⟩, a, ha, rfl⟩
      obtain ⟨_, _, hp'⟩ := h₁ a' ha'
      exact hp'.1
    · rintro ⟨x, r, hr, ⟨hne, a, ha, hat⟩, _⟩
      refine ⟨fun c hm => ?_, ?_⟩
      · obtain ⟨a', ha', hs⟩ := hr.mem_left hm
        have := sig hm hs
        have hne' := hne a' ha'
        revert this hne'
        cases a'.1 with
        | value => exact fun h _ => .inl h
        | error => exact fun _ h => absurd rfl h
        | stopped => exact fun h _ => .inr h
      · obtain ⟨c, hm, hs⟩ := hr.mem_right ha
        have := sig hm hs
        rw [hat] at this
        exact ⟨c, hm, this⟩

/-! ### Attributes -/

/-- A rule for `when_all`'s attributes: for each of its completion tags, the
tags of its children whose completion schedulers and domains are joined. -/
abbrev Feeds := Tag → List Tag

/-- Join the children's answers for the same tag. -/
def perTag : Feeds := fun t => [t]

/-- Join the children's answers for every tag they can complete with in a
run whose outcome is the tag. -/
def feeds : Feeds
  | .value => [.value]
  | .error => [.value, .error, .stopped]
  | .stopped => [.value, .stopped]

/-- A child's completions with one tag, as a source of `when_all`'s. -/
def childSrc (e : StartEnv Sch D) (c : Beh Sch R D) (t' : Tag) :
    Src Sch R D where
  live := c.has e t'
  sites x₀ x := c.sites e x₀ t' x
  sched := c.sched e t'
  dom := c.dom e t'

/-- The sources a rule joins for a tag. -/
def whenAllSrcs (f : Feeds) (cs : List (Beh Sch R D)) (e : StartEnv Sch D)
    (t : Tag) : List (Src Sch R D) :=
  cs.flatMap fun c => (f t).map (childSrc e c)

/-- `when_all(cs...)`, with a rule for its attributes. -/
def Beh.whenAll [DecidableEq D] (ct : D → D → Option D) (f : Feeds)
    (thr : Bool) (cs : List (Beh Sch R D)) : Beh Sch R D where
  has e := whenAllHas thr (cs.map (·.has e))
  sites e x₀ := whenAllSites thr cs e x₀
  sched e t :=
    if whenAllHas thr (cs.map (·.has e)) t then
      joinSched (whenAllSrcs f cs e t)
    else none
  dom e t :=
    if whenAllHas thr (cs.map (·.has e)) t then
      joinDom ct (whenAllSrcs f cs e t)
    else none

theorem Beh.whenAll_hasIff [DecidableEq D] (ct : D → D → Option D)
    (f : Feeds) (thr : Bool) {cs : List (Beh Sch R D)}
    (hc : ∀ c, c ∈ cs → c.HasIff) : (Beh.whenAll ct f thr cs).HasIff :=
  fun e x₀ t => whenAllHas_iff thr hc e x₀ t

/-- In a run with a given outcome, each child completed with one of the
tags `feeds` lists for it. -/
theorem Joint.mem_feeds {thr : Bool} {r : List (Tag × Site R)} {t : Tag}
    (ho : Joint thr r t) {a : Tag × Site R} (ha : a ∈ r) :
    a.1 ∈ feeds t := by
  cases t with
  | value => simp [feeds, ho a ha]
  | error => cases a.1 <;> simp [feeds]
  | stopped =>
    have := ho.1 a ha
    revert this
    cases a.1 <;> simp [feeds]

/-- **A completion of `when_all` with tag `t` is evaluated where some child
completes with one of the tags `feeds t`.** -/
theorem whenAllSites_feeds {thr : Bool} {cs : List (Beh Sch R D)}
    {e : StartEnv Sch D} {x₀ : Site R} {t : Tag} {x : Site R}
    (h : whenAllSites thr cs e x₀ t x) :
    joinSites (whenAllSrcs feeds cs e t) x₀ x := by
  obtain ⟨r, hr, ho, a, ha, rfl⟩ := h
  obtain ⟨c, hc, hs⟩ := hr.mem_right ha
  exact ⟨childSrc e c a.1,
    List.mem_flatMap.2 ⟨c, hc, List.mem_map.2 ⟨a.1, ho.mem_feeds ha, rfl⟩⟩,
    hs⟩

/-- What a child advertises for a tag is true of it as a source. -/
theorem childSrc_ok {p : Places Sch R D} {ct : D → D → Option D}
    {e : StartEnv Sch D} {x₀ : Site R} {c : Beh Sch R D} (hc : c.HasIff)
    (ok : c.OKAt p ct e x₀) (t' : Tag) :
    (childSrc e c t').OK p.resource ct p.domainOf x₀ :=
  ⟨fun x hx => (hc e x₀ t').2 ⟨x, hx⟩,
    fun sc hsc => (ok.1 t' sc hsc).2,
    fun d hd => (ok.2 t' d hd).2⟩

theorem whenAllSrcs_ok {p : Places Sch R D} {ct : D → D → Option D}
    {e : StartEnv Sch D} {x₀ : Site R} {cs : List (Beh Sch R D)}
    (hc : ∀ c, c ∈ cs → c.HasIff) (ok : ∀ c, c ∈ cs → c.OKAt p ct e x₀)
    (f : Feeds) (t : Tag) :
    ∀ s, s ∈ whenAllSrcs f cs e t → s.OK p.resource ct p.domainOf x₀ := by
  intro s hs
  obtain ⟨c, hm, hs'⟩ := List.mem_flatMap.1 hs
  obtain ⟨t', _, rfl⟩ := List.mem_map.1 hs'
  exact childSrc_ok (hc c hm) (ok c hm) t'

/-- **With `feeds`, what `when_all` advertises is true whenever what its
children advertise is.** The children are started where `when_all` is, with
its receiver's environment. -/
theorem Beh.whenAll_okAt [DecidableEq D] {p : Places Sch R D}
    {ct : D → D → Option D} (thr : Bool) {cs : List (Beh Sch R D)}
    {e : StartEnv Sch D} {x₀ : Site R} (hc : ∀ c, c ∈ cs → c.HasIff)
    (ok : ∀ c, c ∈ cs → c.OKAt p ct e x₀) :
    (Beh.whenAll ct feeds thr cs).OKAt p ct e x₀ := by
  refine ⟨fun t s hk => ?_, fun t d hk => ?_⟩
  · simp only [Beh.whenAll] at hk ⊢
    split at hk
    · rename_i hh
      exact ⟨hh, fun x hx =>
        (joinSched_ok (whenAllSrcs_ok hc ok feeds t) hk).2 x
          (whenAllSites_feeds hx)⟩
    · cases hk
  · simp only [Beh.whenAll] at hk ⊢
    split at hk
    · rename_i hh
      exact ⟨hh, fun x hx =>
        (joinDom_ok (whenAllSrcs_ok hc ok feeds t) hk).2 x
          (whenAllSites_feeds hx)⟩
    · cases hk

theorem Beh.whenAll_sound [DecidableEq D] {p : Places Sch R D}
    {ct : D → D → Option D} {dfl : Option D} (thr : Bool)
    {cs : List (Beh Sch R D)} (hc : ∀ c, c ∈ cs → c.Sound p ct dfl) :
    (Beh.whenAll ct feeds thr cs).Sound p ct dfl :=
  ⟨Beh.whenAll_hasIff ct feeds thr fun c hm => (hc c hm).1,
    fun e x₀ he =>
      Beh.whenAll_okAt thr (fun c hm => (hc c hm).1)
        fun c hm => (hc c hm).2 e x₀ he⟩

/-- For `set_value` the per-tag rule and `feeds` are the same rule. -/
theorem Beh.whenAll_perTag_value [DecidableEq D] (ct : D → D → Option D)
    (thr : Bool) (cs : List (Beh Sch R D)) (e : StartEnv Sch D) :
    (Beh.whenAll ct perTag thr cs).dom e .value =
        (Beh.whenAll ct feeds thr cs).dom e .value ∧
      (Beh.whenAll ct perTag thr cs).sched e .value =
        (Beh.whenAll ct feeds thr cs).sched e .value :=
  ⟨rfl, rfl⟩

/-! ### Dispatch -/

/-- `when_all` as `transform_sender` sees it. The work a `set_value`
transformation replaces is taken to be combining the children's values and
sending them, which happens where `when_all` completes with a value. -/
def Algo.whenAll [DecidableEq D] (ct : D → D → Option D) (thr : Bool)
    (cs : List (Beh Sch R D)) : Algo Sch R D where
  beh := Beh.whenAll ct feeds thr cs
  work e x₀ x := whenAllSites thr cs e x₀ .value x
  key _ := none

/-- **The `set_value` completion domain covers every site where `when_all`
combines and sends its values.** -/
theorem Algo.whenAll_keyOK [DecidableEq D] {p : Places Sch R D}
    {ct : D → D → Option D} (thr : Bool) {cs : List (Beh Sch R D)}
    {e : StartEnv Sch D} {x₀ : Site R}
    (ok : (Beh.whenAll ct feeds thr cs).OKAt p ct e x₀) :
    (Algo.whenAll ct thr cs).KeyOK p ct e x₀ :=
  fun d hd x hx => (ok.2 .value d hd).2 x hx

end WhenAll

/-! ### Examples

Two schedulers with unrelated domains, as in `Dispatch.lean`: `b` (`false`)
and `a` (`true`). The receiver's start scheduler is `b`. -/

section Examples

variable (dfl : Option Bool)

/-- `just_error(e)` and `schedule(a)`. -/
def exChildren : List (Beh Bool Bool Bool) :=
  [Beh.just domPlaces dfl .error, Beh.schedule domPlaces true]

/-- `when_all(just_error(e), schedule(a))`, with a rule for its
attributes. -/
def exWhenAll (f : Feeds) : Beh Bool Bool Bool :=
  Beh.whenAll discreteCt f false (exChildren dfl)

/-- `just_error` completes inline on `b`, then `schedule(a)` completes on
`a`, and `set_error` is evaluated there. -/
theorem exWhenAll_site (f : Feeds) :
    (exWhenAll dfl f).sites domEnv (.on false) .error (.on true) :=
  ⟨[(.error, .on false), (.value, .on true)],
    .cons ⟨rfl, rfl⟩ (.cons (.inl ⟨rfl, rfl⟩) .nil),
    .inl ⟨_, List.mem_cons_self, rfl⟩,
    _, List.mem_cons_of_mem _ List.mem_cons_self, rfl⟩

/-- The per-tag rule gives `b`'s domain, where `just_error` completes. -/
theorem exPerTag_dom :
    (exWhenAll dfl perTag).dom domEnv .error = some (.tag false) :=
  rfl

/-- **The per-tag rule is false for `set_error`.** -/
theorem exPerTag_unsound :
    ¬ (exWhenAll dfl perTag).OKAt domPlaces discreteCt domEnv (.on false) := by
  intro h
  obtain ⟨r, hr, hcov⟩ :=
    (h.2 .error _ (exPerTag_dom dfl)).2 _ (exWhenAll_site dfl perTag)
  cases hr
  exact not_covers_tag (x := false) (y := true) (by decide) hcov

/-- `when_all(just_stopped(), schedule(a))`, with a rule for its
attributes. -/
def exStopped (f : Feeds) : Beh Bool Bool Bool :=
  Beh.whenAll discreteCt f false
    [Beh.just domPlaces dfl .stopped, Beh.schedule domPlaces true]

/-- **The per-tag rule is false for `set_stopped` too**: it gives `b`'s
domain, and `set_stopped` is evaluated on `a`. -/
theorem exStopped_perTag_unsound :
    ¬ (exStopped dfl perTag).OKAt domPlaces discreteCt domEnv (.on false) := by
  intro h
  have hs : (exStopped dfl perTag).sites domEnv (.on false) .stopped
      (.on true) :=
    ⟨[(.stopped, .on false), (.value, .on true)],
      .cons ⟨rfl, rfl⟩ (.cons (.inl ⟨rfl, rfl⟩) .nil),
      ⟨fun a ha => (by
          simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
          rcases ha with rfl | rfl <;> simp),
        _, List.mem_cons_self, rfl⟩,
      _, List.mem_cons_of_mem _ List.mem_cons_self, rfl⟩
  obtain ⟨r, hr, hcov⟩ := (h.2 .stopped (.tag false) rfl).2 _ hs
  cases hr
  exact not_covers_tag (x := false) (y := true) (by decide) hcov

/-- `feeds` gives the indeterminate domain over both. -/
theorem exFeeds_dom :
    (exWhenAll dfl feeds).dom domEnv .error = some (.indet [false, true]) :=
  rfl

/-- And that is true. -/
theorem exFeeds_okAt :
    (exWhenAll dfl feeds).OKAt domPlaces discreteCt domEnv (.on false) := by
  have he : domEnv.TrueAt domPlaces discreteCt dfl (.on false) :=
    StartEnv.trueAt_ofSched domPlaces discreteCt dfl false
  refine Beh.whenAll_okAt false (fun c hm => ?_) fun c hm => ?_
  · simp only [exChildren, List.mem_cons, List.not_mem_nil, or_false] at hm
    rcases hm with rfl | rfl
    · exact (Beh.just_sound domPlaces discreteCt dfl .error).1
    · exact (Beh.schedule_sound domPlaces discreteCt dfl true).1
  · simp only [exChildren, List.mem_cons, List.not_mem_nil, or_false] at hm
    rcases hm with rfl | rfl
    · exact (Beh.just_sound domPlaces discreteCt dfl .error).2 _ _ he
    · exact (Beh.schedule_sound domPlaces discreteCt dfl true).2 _ _ he

/-- `when_all(c)` for one child that completes with a value on `b` and with
an error on `a`, whose values copy without throwing. -/
def exOne : Beh Bool Bool Bool :=
  Beh.whenAll discreteCt feeds false [perChannel]

/-- Every `set_error` of it is evaluated on `a`. -/
theorem exOne_site {x₀ x : Site Bool}
    (h : exOne.sites domEnv x₀ .error x) : x = .on true := by
  obtain ⟨r, hr, ho, a, ha, rfl⟩ := h
  cases hr with
  | cons hs hr' =>
    cases hr'
    rename_i a₀
    have ha₀ : a = a₀ := List.mem_singleton.1 ha
    subst ha₀
    rcases ho with ⟨a', ha', hat⟩ | ⟨hthr, _⟩
    · have : a' = a := List.mem_singleton.1 ha'
      subst this
      rw [hat] at hs
      exact hs
    · cases hthr

/-- `feeds` gives the indeterminate domain over `b`'s and `a`'s. -/
theorem exOne_dom : exOne.dom domEnv .error = some (.indet [false, true]) :=
  rfl

/-- And no completion scheduler, although `a` would be true. -/
theorem exOne_sched : exOne.sched domEnv .error = none :=
  rfl

/-- `when_all(schedule(a))`, started on `b`. -/
def exKey : Algo Bool Bool Bool :=
  Algo.whenAll discreteCt false [Beh.schedule domPlaces true]

/-- The set-value pass dispatches on `a`'s domain. -/
theorem exKey_key : exKey.completionDomain domEnv = some (.tag true) :=
  rfl

/-- The child is started on `b`, whose domain that does not cover. -/
theorem exKey_start :
    ¬ Dom.Covers discreteCt (.tag true) (domPlaces.domainOf false) :=
  not_covers_tag (by decide)

end Examples

end StdExec
