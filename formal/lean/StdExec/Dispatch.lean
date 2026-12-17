import StdExec.Transform
import StdExec.Let

/-!
# Domain dispatch, end to end
(`[exec.snd.transform]`, `[exec.get.compl.domain]`, `[exec.snd.general]`/3)

`Transform.lean` proves that dispatching on a domain that *covers* the domain
the work is in is as good as dispatching on that domain
(`transformed_of_covers`). `Where.lean` and `Let.lean` prove that the
completion domain a sender advertises covers the domains of the resources it
completes on, and that a true environment's domain covers the domain of the
resource the operation is started on. This module joins them, and asks
whether the domain each pass of `transform_sender` dispatches on is the
domain of the execution agent that does the work.

## The two passes

* The *start pass* dispatches on `get_domain(env)`. It customizes work done
  in `start`, which runs where the operation is started.
* The *set-value pass* dispatches on
  `get_completion_domain<>(get_env(sndr), env)`. It customizes work done in
  the completion functions of the receivers an algorithm gives its children,
  which runs where those children complete.

The tag-less query is `get_completion_domain<void>`
(`[exec.get.compl.domain]`/2): the sender's own answer for `void`, else its
`set_value` completion domain. `[exec.snd.general]`/3 speaks only of
completion tags, so no sender of the draft answers for `void`, and the
set-value pass always dispatches on the sender's value completion domain.

## The model

An `Algo` is a `Beh` together with the sites on which the algorithm does the
work a `set_value` transformation replaces (`work`), and its own answer to
`get_completion_domain<void>`, if it gives one (`key`).

`Algo.KeyOK` says the domain the set-value pass dispatches on covers the
domain of every resource that work is done on. `dispatchSpec` makes a
`TransformSpec` out of a family of `Algo`s, with environments as in
`Let.lean`.

## Results

* `setValue_step_of_keyOK`: if `KeyOK` holds, the first step of the set-value
  pass gives a sender equivalent to the one the domain of the agent doing the
  work would give. This needs the two requirements the draft does not state,
  `SoundCt` and `DispatchSound` (cplusplus/sender-receiver#368), and the
  mandate of `indeterminate_domain`.
* `start_step_of_trueAt`: the same for the start pass, if the environment is
  true of where the operation is started. `let-env` as drafted need not be
  (cplusplus/sender-receiver#378).
* `Algo.then_keyOK`, `then_dispatch`: for `then(c, f)` the value completion
  domain is the right key. The work is done where `c` completes with a value,
  which is where `then` completes with a value.
* `Algo.continuesOn_keyOK`: for `continues_on(c, sch)` it is the right key
  when there is one. `ex_co_no_key`: there is none when `c` has no value
  completions, so `continues_on(just_error(e), sch)` is dispatched on
  `default_domain`.
* `ex_let_key_wrong`: for `let_value(schedule(a), f)` where `f` returns a
  sender that completes on `b`, the function is called on `a` and the
  set-value pass dispatches on `b`'s domain.
* `Algo.let_keyOK_own`: if `let` answers `get_completion_domain<void>` with
  its child's completion domain for *set-cpo*, the key is right.
* `ex_startsOn_key_wrong`: for `starts_on(a, c)` where `c` completes on `b`,
  the set-value pass dispatches on `b`'s domain. `Algo.startsOn_keyOK_own`:
  answering with `a`'s domain is right.
  The three wrong or missing keys are reported as
  cplusplus/sender-receiver#380; #355 reports the same for `on`.
* `Algo.upon_keyOK`: for `upon_error(c, f)` and `upon_stopped(c, f)` the key
  is never wrong. As drafted it is the common domain of where `c`'s values
  are passed through and where `f` is called. `exUpon_missed`: when those
  are unrelated domains the key is indeterminate, so a customization in the
  domain where `f` is called is not selected. `Algo.upon_key_own`,
  `exUpon_selected`: answering with `c`'s completion domain for *set-cpo*,
  it is. Also in cplusplus/sender-receiver#380.
* `scheduleVia_not_okAt`, `ex379_selected`, `ex379_missed`: a scheduler on a
  resource in domain `g` whose completion domain is `default_domain`. Its
  schedule-sender advertises a domain it does not complete in, and a
  customization in `g` of an algorithm that follows it is not selected. This
  is `parallel_scheduler` as drafted (cplusplus/sender-receiver#379).

## Not modeled

`transform-recurse` after its first step: each later step dispatches on the
completion domain of the transformed sender, which is a statement about that
sender's work. Where `continues_on` and `starts_on` do the work a
customization replaces is taken to be the resource of their scheduler.
-/

namespace StdExec

/-- A sender, with what `transform_sender` needs to know about it. -/
structure Algo (Sch R D : Type) where
  /-- Its completions and what it advertises. -/
  beh : Beh Sch R D
  /-- Started on the given site, the sites on which the algorithm does the
  work that a `set_value` transformation replaces. -/
  work : StartEnv Sch D → Site R → Site R → Prop
  /-- The sender's own answer to `get_completion_domain<void>`, if any. -/
  key : StartEnv Sch D → Option (Dom D)

section Algo

variable {Sch R D : Type}

/-- `get_completion_domain<>(get_env(sndr), env)`: the sender's own answer
for `void`, else its `set_value` completion domain. -/
def Algo.completionDomain (a : Algo Sch R D) (e : StartEnv Sch D) :
    Option (Dom D) :=
  match a.key e with
  | some d => some d
  | none => a.beh.dom e .value

/-- The domain the set-value pass dispatches on covers the domain of every
resource the algorithm's work is done on. -/
def Algo.KeyOK (p : Places Sch R D) (ct : D → D → Option D)
    (a : Algo Sch R D) (e : StartEnv Sch D) (x₀ : Site R) : Prop :=
  ∀ d, a.completionDomain e = some d →
    ∀ x, a.work e x₀ x → ∃ r, x = .on r ∧ d.Covers ct (p.domainOf r)

/-! ### `then` -/

/-- `then(c, f)`: `f` is called where `c` completes with a value. -/
def Algo.then_ [DecidableEq D] (ct : D → D → Option D) (thr : Bool)
    (c : Beh Sch R D) : Algo Sch R D where
  beh := Beh.then_ ct thr c
  work e x₀ x := c.sites e x₀ .value x
  key _ := none

/-- **For `then`, the value completion domain is the right key.** -/
theorem Algo.then_keyOK [DecidableEq D] {p : Places Sch R D}
    {ct : D → D → Option D} (thr : Bool) {c : Beh Sch R D}
    {e : StartEnv Sch D} {x₀ : Site R} (okc : c.OKAt p ct e x₀) :
    (Algo.then_ ct thr c).KeyOK p ct e x₀ :=
  fun d hd x hx => (okc.2 .value d hd).2 x hx

/-! ### `continues_on` -/

/-- `continues_on(c, sch)`: the results of `c` are forwarded on `sch`'s
resource. -/
def Algo.continuesOn (p : Places Sch R D) (c : Beh Sch R D) (s : Sch) :
    Algo Sch R D where
  beh := Beh.continuesOn p c s
  work e _ x := (c.has e).any = true ∧ x = .on (p.resource s)
  key _ := none

/-- For `continues_on`, the value completion domain is the right key, when
there is one. -/
theorem Algo.continuesOn_keyOK (p : Places Sch R D) (ct : D → D → Option D)
    (c : Beh Sch R D) (s : Sch) (e : StartEnv Sch D) (x₀ : Site R) :
    (Algo.continuesOn p c s).KeyOK p ct e x₀ := by
  intro d hd x hx
  simp only [Algo.completionDomain, Algo.continuesOn, Beh.continuesOn,
    domCO] at hd
  split at hd
  · cases hd
    exact ⟨_, hx.2, Dom.Covers.tag_self ct _⟩
  · cases hd

/-! ### `let_value`, `let_error`, `let_stopped` -/

/-- `let-cpo(c, f)`: `f` is called, and the sender it returns is connected
and started, where `c` completes with *set-cpo*. `own` says the sender
answers `get_completion_domain<void>` with `c`'s completion domain for
*set-cpo*; the draft's does not. -/
def Algo.let_ [DecidableEq D] (ct : D → D → Option D) (le : LetEnv Sch D)
    (t₀ : Tag) (thr : Bool) (own : Bool) (c n : Beh Sch R D) :
    Algo Sch R D where
  beh := Beh.let_ ct le t₀ thr c n
  work e x₀ x := c.sites e x₀ t₀ x
  key e := if own then c.dom e t₀ else none

/-- **If `let` answers with its child's completion domain for *set-cpo*, the
key is right**, whenever the child has such a domain. -/
theorem Algo.let_keyOK_own [DecidableEq D] {p : Places Sch R D}
    {ct : D → D → Option D} (le : LetEnv Sch D) (t₀ : Tag) (thr : Bool)
    {c : Beh Sch R D} (n : Beh Sch R D) {e : StartEnv Sch D} {x₀ : Site R}
    (okc : c.OKAt p ct e x₀) (h : (c.dom e t₀).isSome = true) :
    (Algo.let_ ct le t₀ thr true c n).KeyOK p ct e x₀ := by
  obtain ⟨d', hd'⟩ := Option.isSome_iff_exists.1 h
  intro d hd x hx
  simp only [Algo.completionDomain, Algo.let_, ite_true, hd'] at hd
  cases hd
  exact (okc.2 t₀ d' hd').2 x hx

/-! ### `starts_on` -/

/-- `starts_on(sch, c)`: `c` is started on `sch`'s resource. `own` says the
sender answers `get_completion_domain<void>` with `sch`'s domain; the draft's
does not. -/
def Algo.startsOn [DecidableEq D] (p : Places Sch R D)
    (ct : D → D → Option D) (dfl : Option D) (thr : Bool) (own : Bool)
    (s : Sch) (c : Beh Sch R D) : Algo Sch R D where
  beh := Beh.startsOn p ct dfl letEnvDraft thr s c
  work _ _ x := x = .on (p.resource s)
  key _ := if own then some (.tag (p.dom s)) else none

/-- If `starts_on` answers with its scheduler's domain, the key is right. -/
theorem Algo.startsOn_keyOK_own [DecidableEq D] (p : Places Sch R D)
    (ct : D → D → Option D) (dfl : Option D) (thr : Bool) (s : Sch)
    (c : Beh Sch R D) (e : StartEnv Sch D) (x₀ : Site R) :
    (Algo.startsOn p ct dfl thr true s c).KeyOK p ct e x₀ := by
  intro d hd x hx
  simp only [Algo.completionDomain, Algo.startsOn, ite_true] at hd
  cases hd
  exact ⟨_, hx, Dom.Covers.tag_self ct _⟩

/-! ### `upon_error`, `upon_stopped` -/

/-- The three places a completion of *then-cpo*`(c, f)` with tag `t` comes
from: `c`'s other completions, passed through; the result of `f`, sent as a
value where `c` completes with *set-cpo* (`t₀`); and what `f` throws, if it
can (`thr`), sent as an error from the same place. -/
def uponSrcs (t₀ : Tag) (thr : Bool) (c : Beh Sch R D) (e : StartEnv Sch D)
    (t : Tag) : List (Src Sch R D) :=
  [ { live := decide (t ≠ t₀) && c.has e t
      sites := fun x₀ x => t ≠ t₀ ∧ c.sites e x₀ t x
      sched := c.sched e t
      dom := c.dom e t },
    { live := decide (t = .value) && c.has e t₀
      sites := fun x₀ x => t = .value ∧ c.sites e x₀ t₀ x
      sched := c.sched e t₀
      dom := c.dom e t₀ },
    { live := decide (t = .error) && thr && c.has e t₀
      sites := fun x₀ x => t = .error ∧ thr = true ∧ c.sites e x₀ t₀ x
      sched := c.sched e t₀
      dom := c.dom e t₀ } ]

/-- `then(c, f)`, `upon_error(c, f)` or `upon_stopped(c, f)`, for `t₀` the
value, error or stopped tag. -/
def Beh.upon [DecidableEq D] (ct : D → D → Option D) (t₀ : Tag) (thr : Bool)
    (c : Beh Sch R D) : Beh Sch R D where
  has e t := joinHas (uponSrcs t₀ thr c e t)
  sites e x₀ t x := joinSites (uponSrcs t₀ thr c e t) x₀ x
  sched e t := joinSched (uponSrcs t₀ thr c e t)
  dom e t := joinDom ct (uponSrcs t₀ thr c e t)

/-- It has a completion signature for a tag exactly when it can complete with
that tag somewhere. -/
theorem Beh.upon_hasIff [DecidableEq D] (ct : D → D → Option D) (t₀ : Tag)
    (thr : Bool) {c : Beh Sch R D} (hc : c.HasIff) :
    (Beh.upon ct t₀ thr c).HasIff := by
  intro e x₀ t
  refine joinHas_iff fun s hs => ?_
  simp only [uponSrcs, List.mem_cons, List.not_mem_nil, or_false] at hs
  rcases hs with rfl | rfl | rfl
  · simp only [Bool.and_eq_true, decide_eq_true_eq, hc e x₀ t]
    exact ⟨fun ⟨h, x, hx⟩ => ⟨x, h, hx⟩, fun ⟨x, h, hx⟩ => ⟨h, x, hx⟩⟩
  · simp only [Bool.and_eq_true, decide_eq_true_eq, hc e x₀ t₀]
    exact ⟨fun ⟨h, x, hx⟩ => ⟨x, h, hx⟩, fun ⟨x, h, hx⟩ => ⟨h, x, hx⟩⟩
  · simp only [Bool.and_eq_true, decide_eq_true_eq, hc e x₀ t₀]
    exact ⟨fun ⟨⟨h, ht⟩, x, hx⟩ => ⟨x, h, ht, hx⟩,
      fun ⟨x, h, ht, hx⟩ => ⟨⟨h, ht⟩, x, hx⟩⟩

/-- What is known about each of the three sources is true, if it is true of
the child. -/
theorem uponSrcs_ok {p : Places Sch R D} {ct : D → D → Option D} (t₀ : Tag)
    (thr : Bool) {c : Beh Sch R D} {e : StartEnv Sch D} {x₀ : Site R}
    (hc : c.HasIff) (okc : c.OKAt p ct e x₀) (t : Tag) :
    ∀ s, s ∈ uponSrcs t₀ thr c e t → s.OK p.resource ct p.domainOf x₀ := by
  intro s hs
  simp only [uponSrcs, List.mem_cons, List.not_mem_nil, or_false] at hs
  rcases hs with rfl | rfl | rfl
  · refine ⟨?_, ?_, ?_⟩
    · rintro x ⟨hne, hx⟩
      simp [hne, (hc e x₀ t).2 ⟨x, hx⟩]
    · rintro sc h x ⟨_, hx⟩
      exact (okc.1 t sc h).2 x hx
    · rintro d h x ⟨_, hx⟩
      exact (okc.2 t d h).2 x hx
  · refine ⟨?_, ?_, ?_⟩
    · rintro x ⟨ht, hx⟩
      simp [ht, (hc e x₀ t₀).2 ⟨x, hx⟩]
    · rintro sc h x ⟨_, hx⟩
      exact (okc.1 t₀ sc h).2 x hx
    · rintro d h x ⟨_, hx⟩
      exact (okc.2 t₀ d h).2 x hx
  · refine ⟨?_, ?_, ?_⟩
    · rintro x ⟨ht, hthr, hx⟩
      simp [ht, hthr, (hc e x₀ t₀).2 ⟨x, hx⟩]
    · rintro sc h x ⟨_, _, hx⟩
      exact (okc.1 t₀ sc h).2 x hx
    · rintro d h x ⟨_, _, hx⟩
      exact (okc.2 t₀ d h).2 x hx

/-- What it advertises is true, if what its child advertises is. -/
theorem Beh.upon_okAt [DecidableEq D] {p : Places Sch R D}
    {ct : D → D → Option D} (t₀ : Tag) (thr : Bool) {c : Beh Sch R D}
    {e : StartEnv Sch D} {x₀ : Site R} (hc : c.HasIff)
    (okc : c.OKAt p ct e x₀) : (Beh.upon ct t₀ thr c).OKAt p ct e x₀ :=
  ⟨fun t _ hk => joinSched_ok (uponSrcs_ok t₀ thr hc okc t) hk,
    fun t _ hk => joinDom_ok (uponSrcs_ok t₀ thr hc okc t) hk⟩

/-- *then-cpo*`(c, f)`: `f` is called where `c` completes with *set-cpo*.
`own` says the sender answers `get_completion_domain<void>` with `c`'s
completion domain for *set-cpo*; the draft's does not. -/
def Algo.upon [DecidableEq D] (ct : D → D → Option D) (t₀ : Tag)
    (thr : Bool) (own : Bool) (c : Beh Sch R D) : Algo Sch R D where
  beh := Beh.upon ct t₀ thr c
  work e x₀ x := c.sites e x₀ t₀ x
  key e := if own then c.dom e t₀ else none

/-- **The key is never wrong.** As drafted, the set-value pass dispatches on
the common domain of where `c`'s values are passed through and where `f` is
called, which covers where `f` is called. -/
theorem Algo.upon_keyOK [DecidableEq D] {p : Places Sch R D}
    {ct : D → D → Option D} (t₀ : Tag) (thr : Bool) (own : Bool)
    {c : Beh Sch R D} {e : StartEnv Sch D} {x₀ : Site R} (hc : c.HasIff)
    (okc : c.OKAt p ct e x₀) :
    (Algo.upon ct t₀ thr own c).KeyOK p ct e x₀ := by
  intro d hd x hx
  have hmem : joinSites (uponSrcs t₀ thr c e .value) x₀ x :=
    ⟨_, List.mem_cons_of_mem _ List.mem_cons_self, rfl, hx⟩
  have hval : ∀ d', (Beh.upon ct t₀ thr c).dom e .value = some d' →
      ∃ r, x = .on r ∧ d'.Covers ct (p.domainOf r) :=
    fun d' h => (joinDom_ok (uponSrcs_ok t₀ thr hc okc .value) h).2 x hmem
  unfold Algo.completionDomain at hd
  split at hd
  · rename_i d' hk
    cases hd
    cases own with
    | false => simp [Algo.upon] at hk
    | true =>
      simp only [Algo.upon, ite_true] at hk
      exact (okc.2 t₀ d hk).2 x hx
  · exact hval d hd

/-- **If it answers with its child's completion domain for *set-cpo*, that
domain is the key**: the domain where `f` is called, and not a common domain
with where `c`'s values are passed through. -/
theorem Algo.upon_key_own [DecidableEq D] (ct : D → D → Option D) (t₀ : Tag)
    (thr : Bool) {c : Beh Sch R D} {e : StartEnv Sch D} {d : Dom D}
    (h : c.dom e t₀ = some d) :
    (Algo.upon ct t₀ thr true c).completionDomain e = some d := by
  simp [Algo.completionDomain, Algo.upon, h]

end Algo

/-! ### `transform_sender` over these senders -/

section Spec

variable {Sch R D S : Type} [DecidableEq D]

/-- The `TransformSpec` of a family of senders. `deflt` is `default_domain`;
`domT` and `algT` are the transformations that domains and algorithms
supply. -/
def dispatchSpec (p : Places Sch R D) (dfl : Option D) (deflt : D)
    (algo : S → Algo Sch R D)
    (domT : D → Pass → S → StartEnv Sch D → Option S)
    (algT : Pass → S → StartEnv Sch D → Option S) :
    TransformSpec S D (StartEnv Sch D) where
  domTransform := domT
  algTransform := algT
  complDomain s e := (algo s).completionDomain e
  startDomain e := (e.getDomain p dfl).getD (.tag deflt)
  defaultDomain := deflt

variable {p : Places Sch R D} {dfl : Option D} {deflt : D}
  {algo : S → Algo Sch R D}
  {domT : D → Pass → S → StartEnv Sch D → Option S}
  {algT : Pass → S → StartEnv Sch D → Option S}
  {le : D → D → Prop} {equiv : S → S → Prop} {ct : D → D → Option D}

/-- **The set-value pass dispatches soundly.** If the key covers the domain
of the resources the algorithm's work is done on, the first step of the
set-value pass gives a sender equivalent to the one that the domain of such a
resource would give. -/
theorem setValue_step_of_keyOK (hct : SoundCt le ct)
    (hd : (dispatchSpec p dfl deflt algo domT algT).DispatchSound le equiv)
    {s : S} {e : StartEnv Sch D} {x₀ x : Site R} {d : Dom D}
    (hk : (algo s).KeyOK p ct e x₀)
    (hdom : (algo s).completionDomain e = some d)
    (hi : ∀ ds, d = .indet ds →
      (dispatchSpec p dfl deflt algo domT algT).IndetOK ds .setValue s e)
    (hx : (algo s).work e x₀ x) :
    ∃ r, x = .on r ∧
      equiv
        ((dispatchSpec p dfl deflt algo domT algT).transformed
          (.tag (p.domainOf r)) .setValue s e)
        ((dispatchSpec p dfl deflt algo domT algT).step .setValue s e) := by
  obtain ⟨r, hr, hc⟩ := hk d hdom x hx
  refine ⟨r, hr, ?_⟩
  have hstep : (dispatchSpec p dfl deflt algo domT algT).step .setValue s e
      = (dispatchSpec p dfl deflt algo domT algT).transformed d .setValue s e
      := by
    simp [TransformSpec.step, TransformSpec.domOf,
      TransformSpec.completionDomain, dispatchSpec, hdom]
  rw [hstep]
  exact TransformSpec.transformed_of_covers hct hd hc hi

/-- **The start pass dispatches soundly, if the environment is true.** The
first step of the start pass gives a sender equivalent to the one that the
domain of the resource the operation is started on would give. -/
theorem start_step_of_trueAt (hct : SoundCt le ct)
    (hd : (dispatchSpec p dfl deflt algo domT algT).DispatchSound le equiv)
    {s : S} {e : StartEnv Sch D} {x₀ : Site R} {d : Dom D}
    (he : e.TrueAt p ct dfl x₀) (hdom : e.getDomain p dfl = some d)
    (hi : ∀ ds, d = .indet ds →
      (dispatchSpec p dfl deflt algo domT algT).IndetOK ds .start s e) :
    ∃ r, x₀ = .on r ∧
      equiv
        ((dispatchSpec p dfl deflt algo domT algT).transformed
          (.tag (p.domainOf r)) .start s e)
        ((dispatchSpec p dfl deflt algo domT algT).step .start s e) := by
  obtain ⟨r, hr, hc⟩ := he.2 d hdom
  refine ⟨r, hr, ?_⟩
  have hstep : (dispatchSpec p dfl deflt algo domT algT).step .start s e
      = (dispatchSpec p dfl deflt algo domT algT).transformed d .start s e := by
    simp [TransformSpec.step, TransformSpec.domOf, dispatchSpec, hdom]
  rw [hstep]
  exact TransformSpec.transformed_of_covers hct hd hc hi

/-- **`then`, end to end.** For `then(c, f)` over a sound `c`, started with a
true environment: wherever `c` completes with a value, the set-value pass
gives a sender equivalent to the one the domain of that resource would
give. -/
theorem then_dispatch (hct : SoundCt le ct) {thr : Bool} {c : Beh Sch R D}
    {s : S} (hs : algo s = Algo.then_ ct thr c)
    (hd : (dispatchSpec p dfl deflt algo domT algT).DispatchSound le equiv)
    (hc : c.Sound p ct dfl) {e : StartEnv Sch D} {x₀ x : Site R} {d : Dom D}
    (he : e.TrueAt p ct dfl x₀) (hdom : c.dom e .value = some d)
    (hi : ∀ ds, d = .indet ds →
      (dispatchSpec p dfl deflt algo domT algT).IndetOK ds .setValue s e)
    (hx : c.sites e x₀ .value x) :
    ∃ r, x = .on r ∧
      equiv
        ((dispatchSpec p dfl deflt algo domT algT).transformed
          (.tag (p.domainOf r)) .setValue s e)
        ((dispatchSpec p dfl deflt algo domT algT).step .setValue s e) := by
  refine setValue_step_of_keyOK hct hd (x₀ := x₀) ?_ ?_ hi ?_
  · rw [hs]
    exact Algo.then_keyOK thr (hc.2 e x₀ he)
  · rw [hs]
    exact hdom
  · rw [hs]
    exact hx

end Spec

/-! ### Examples: the key and the work in different domains

Two schedulers, `b` (`false`) and `a` (`true`), each on its own resource in
its own domain. The two domains are unrelated. -/

/-- Two schedulers on two resources in two domains. -/
def domPlaces : Places Bool Bool Bool where
  resource := id
  domainOf := id
  fails := fun _ => false
  stops := fun _ => false

/-- The receiver's environment: the start scheduler is `b`. -/
def domEnv : StartEnv Bool Bool := .ofSched false

section Examples

variable (dfl : Option Bool)

/-- With unrelated tags, a tag covers only itself. -/
theorem not_covers_tag {x y : Bool} (h : x ≠ y) :
    ¬ Dom.Covers discreteCt (.tag x) y := by
  intro hc
  have := hc.mem_of_discrete discrete_discreteCt
  simp only [Dom.tags, List.mem_singleton] at this
  exact h this.symm

/-- A sender that completes with a value on `b`: `continues_on(just(), b)`. -/
def onB : Beh Bool Bool Bool :=
  Beh.continuesOn domPlaces (Beh.just domPlaces dfl .value) false

/-- `let_value(schedule(a), f)` as drafted, where `f` returns `onB`. -/
def exLet : Algo Bool Bool Bool :=
  Algo.let_ discreteCt letEnvDraft .value false false
    (Beh.schedule domPlaces true) (onB dfl)

/-- The set-value pass dispatches on `b`'s domain. -/
theorem exLet_key :
    (exLet dfl).completionDomain domEnv = some (.tag false) :=
  rfl

/-- The function is called on `a`. -/
theorem exLet_work : (exLet dfl).work domEnv (.on false) (.on true) := by
  simp [exLet, Algo.let_, Beh.schedule, atSched, domPlaces]

/-- **For `let_value` as drafted, the key is wrong.** The function is called
in `a`'s domain, and the set-value pass dispatches on `b`'s. -/
theorem ex_let_key_wrong :
    ¬ (exLet dfl).KeyOK domPlaces discreteCt domEnv (.on false) := by
  intro h
  obtain ⟨r, hr, hc⟩ := h _ (exLet_key dfl) _ (exLet_work dfl)
  cases hr
  exact not_covers_tag (by decide) hc

/-- `starts_on(a, c)` as drafted, where `c` is `onB`. -/
def exStartsOn : Algo Bool Bool Bool :=
  Algo.startsOn domPlaces discreteCt dfl false false true (onB dfl)

/-- The set-value pass dispatches on `b`'s domain. -/
theorem exStartsOn_key :
    (exStartsOn dfl).completionDomain domEnv = some (.tag false) :=
  rfl

/-- **For `starts_on` as drafted, the key is wrong** when its child completes
somewhere else. -/
theorem ex_startsOn_key_wrong :
    ¬ (exStartsOn dfl).KeyOK domPlaces discreteCt domEnv (.on false) := by
  intro h
  obtain ⟨r, hr, hc⟩ := h _ (exStartsOn_key dfl) (.on true) rfl
  cases hr
  exact not_covers_tag (by decide) hc

/-- `continues_on(just_error(e), a)`. -/
def exCO : Algo Bool Bool Bool :=
  Algo.continuesOn domPlaces (Beh.just domPlaces dfl .error) true

/-- It forwards the error on `a`. -/
theorem exCO_work : (exCO dfl).work domEnv (.on false) (.on true) := by
  simp [exCO, Algo.continuesOn, Beh.just, Has.any, domPlaces]

/-- **It has no key**: there are no value completions, so there is no value
completion domain, and the set-value pass dispatches on `default_domain`. -/
theorem ex_co_no_key : (exCO dfl).completionDomain domEnv = none :=
  rfl

end Examples

/-! ### Example: `upon_error` over a child whose channels complete in
different domains -/

/-- A sender that completes with a value on `b` and with an error on `a`, and
says so. -/
def perChannel : Beh Bool Bool Bool where
  has _ t :=
    match t with
    | .stopped => false
    | _ => true
  sites _ _ t x :=
    match t with
    | .value => x = .on false
    | .error => x = .on true
    | .stopped => False
  sched _ t :=
    match t with
    | .value => some false
    | .error => some true
    | .stopped => none
  dom _ t :=
    match t with
    | .value => some (.tag false)
    | .error => some (.tag true)
    | .stopped => none

/-- `upon_error(c, f)` for that child. -/
def exUpon (own : Bool) : Algo Bool Bool Bool :=
  Algo.upon discreteCt .error false own perChannel

/-- `f` is called on `a`. -/
theorem exUpon_work (own : Bool) :
    (exUpon own).work domEnv (.on false) (.on true) :=
  rfl

/-- As drafted, the set-value pass dispatches on an indeterminate domain. -/
theorem exUpon_draft_key :
    (exUpon false).completionDomain domEnv = some (.indet [false, true]) :=
  rfl

/-- Answering for the child's error completion domain, it dispatches on
`a`'s domain. -/
theorem exUpon_own_key :
    (exUpon true).completionDomain domEnv = some (.tag true) :=
  rfl

/-- Two sender types: `upon_error(c, f)` (`false`), and the sender that `a`'s
domain replaces it with (`true`). `b`'s domain is `default_domain`. -/
def exUponSpec (own : Bool) : TransformSpec Bool Bool (StartEnv Bool Bool) :=
  dispatchSpec domPlaces none false (fun _ => exUpon own)
    (fun d pass s _ =>
      match d, pass, s with
      | true, .setValue, false => some true
      | _, _, _ => none)
    (fun _ _ _ => none)

/-- **As drafted, the customization in the domain where `f` is called is not
selected.** -/
theorem exUpon_missed :
    (exUponSpec false).step .setValue false domEnv = false := by
  decide

/-- Answering for the child's error completion domain, it is selected. -/
theorem exUpon_selected :
    (exUponSpec true).step .setValue false domEnv = true := by
  decide

/-! ### Example: a scheduler whose completion domain is not its resource's

`parallel_scheduler` as drafted names its domain with `get_domain(sch)`,
which `get_completion_domain` does not consult. If it answers nothing else,
its completion domain is `default_domain`
(cplusplus/sender-receiver#379). -/

section Via

variable {Sch R D : Type}

/-- `schedule(sch)` for a scheduler whose `set_value` completion domain is
`d`, whatever the domain of its resource. -/
def Beh.scheduleVia (p : Places Sch R D) (s : Sch) (d : D) : Beh Sch R D where
  has _ := hasSched (p.fails s) (p.stops s)
  sites _ _ := atSched (p.resource s) (p.fails s) (p.stops s)
  sched _ := schedOfSched s
  dom _ := domOfSched d

/-- **What that schedule-sender advertises is false**, unless `d` covers the
domain of the resource. -/
theorem scheduleVia_not_okAt (p : Places Sch R D) (ct : D → D → Option D)
    (s : Sch) (d : D) (e : StartEnv Sch D) (x₀ : Site R)
    (h : ¬ Dom.Covers ct (.tag d) (p.dom s)) :
    ¬ (Beh.scheduleVia p s d).OKAt p ct e x₀ := by
  intro ok
  obtain ⟨r, hr, hc⟩ :=
    (ok.2 .value (.tag d) rfl).2 (.on (p.resource s)) (Or.inl ⟨rfl, rfl⟩)
  cases hr
  exact h hc

end Via

/-- Two sender types: `then(schedule(a), f)` (`false`), and the sender that
`a`'s domain replaces it with (`true`). `via` says the scheduler's completion
domain is `default_domain` (`false`) and not the domain of its resource. -/
def ex379 (via : Bool) : TransformSpec Bool Bool (StartEnv Bool Bool) :=
  dispatchSpec domPlaces none false
    (fun _ =>
      Algo.then_ discreteCt false
        (if via then Beh.scheduleVia domPlaces true false
          else Beh.schedule domPlaces true))
    (fun d pass s _ =>
      match d, pass, s with
      | true, .setValue, false => some true
      | _, _, _ => none)
    (fun _ _ _ => none)

/-- When the scheduler's completion domain is its resource's, the
customization is selected. -/
theorem ex379_selected : (ex379 false).step .setValue false domEnv = true := by
  decide

/-- **When it is `default_domain`, the customization is not selected.** -/
theorem ex379_missed : (ex379 true).step .setValue false domEnv = false := by
  decide

end StdExec
