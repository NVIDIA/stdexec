import StdExec.Transform
import StdExec.Let

/-!
# Domain dispatch, end to end
(`[exec.snd.transform]`, `[exec.get.compl.domain]`, `[exec.snd.general]`/3)

`Transform.lean` proves that dispatching on a domain that *covers* the domain
the work is in is as good as dispatching on that domain
(`transformed_of_covers`). `Let.lean` and the modules after it prove that the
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
`set_value` completion domain. `then` and `when_all` give no answer for
`void`. The `let` algorithms, `upon_error`, `upon_stopped`, `starts_on` and
`continues_on` do.

## Baseline

The draft is read with the resolutions proposed in these issues of
cplusplus/sender-receiver, besides those `Let.lean` assumes:

* #368: a common type of two domain tags is sound to dispatch on (`SoundCt`,
  `DispatchSound`).
* #380: `get_completion_domain<>` is, for the `let` algorithms,
  `upon_error` and `upon_stopped`, the child's completion domain for
  *set-cpo* when that is well-formed; for `starts_on` and `continues_on`,
  the scheduler's `set_value` completion domain.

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
  work would give, given the mandate of `indeterminate_domain`.
* `start_step_of_trueAt`: the same for the start pass, if the environment is
  true of where the operation is started.
* `Algo.then_keyOK`, `then_dispatch`: for `then(c, f)` the value completion
  domain is the right key. The work is done where `c` completes with a value,
  which is where `then` completes with a value.
* `Algo.continuesOn_keyOK`, `Algo.startsOn_keyOK`: the scheduler's domain is
  the right key. `exCO_*`: `continues_on(just_error(e), a)` has no value
  completion domain and is looked up in `a`'s domain. `exStartsOn_*`:
  `starts_on(a, c)` where `c` completes on `b` is looked up in `a`'s domain,
  and its value completion domain is `b`'s.
* `Algo.let_keyOK`: for the `let` algorithms the key is right whenever the
  child has a completion domain for *set-cpo*. `exLet_*`: for
  `let_value(schedule(a), f)` where `f` returns a sender that completes on
  `b`, the function is called on `a`, the key is `a`'s domain, and the value
  completion domain is `b`'s.
* `Algo.upon_keyOK`, `Algo.upon_key`: for `upon_error(c, f)` and
  `upon_stopped(c, f)` the key is right, and it is the domain where `f` is
  called. `exUpon_*`: when `c`'s values and errors complete in unrelated
  domains, the value completion domain is indeterminate over both, the key
  is the error domain, and a customization there is selected.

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
resource. It answers `get_completion_domain<void>` with `sch`'s domain. -/
def Algo.continuesOn (p : Places Sch R D) (c : Beh Sch R D) (s : Sch) :
    Algo Sch R D where
  beh := Beh.continuesOn p c s
  work e _ x := (c.has e).any = true ∧ x = .on (p.resource s)
  key _ := some (.tag (p.dom s))

/-- **For `continues_on`, the key is right.** -/
theorem Algo.continuesOn_keyOK (p : Places Sch R D) (ct : D → D → Option D)
    (c : Beh Sch R D) (s : Sch) (e : StartEnv Sch D) (x₀ : Site R) :
    (Algo.continuesOn p c s).KeyOK p ct e x₀ := by
  intro d hd x hx
  simp only [Algo.completionDomain, Algo.continuesOn] at hd
  cases hd
  exact ⟨_, hx.2, Dom.Covers.tag_self ct _⟩

/-! ### `let_value`, `let_error`, `let_stopped` -/

/-- `let-cpo(c, f)`: `f` is called, and the sender it returns is connected
and started, where `c` completes with *set-cpo*. It answers
`get_completion_domain<void>` with `c`'s completion domain for *set-cpo*, if
`c` has one. -/
def Algo.let_ [DecidableEq D] (ct : D → D → Option D) (t₀ : Tag)
    (thr : Bool) (c n : Beh Sch R D) : Algo Sch R D where
  beh := Beh.let_ ct t₀ thr c n
  work e x₀ x := c.sites e x₀ t₀ x
  key e := c.dom e t₀

/-- **For `let`, the key is right**, whenever the child has a completion
domain for *set-cpo*. -/
theorem Algo.let_keyOK [DecidableEq D] {p : Places Sch R D}
    {ct : D → D → Option D} (t₀ : Tag) (thr : Bool) {c : Beh Sch R D}
    (n : Beh Sch R D) {e : StartEnv Sch D} {x₀ : Site R}
    (okc : c.OKAt p ct e x₀) (h : (c.dom e t₀).isSome = true) :
    (Algo.let_ ct t₀ thr c n).KeyOK p ct e x₀ := by
  obtain ⟨d', hd'⟩ := Option.isSome_iff_exists.1 h
  intro d hd x hx
  simp only [Algo.completionDomain, Algo.let_, hd'] at hd
  cases hd
  exact (okc.2 t₀ d' hd').2 x hx

/-! ### `starts_on` -/

/-- `starts_on(sch, c)`: `c` is started on `sch`'s resource. It answers
`get_completion_domain<void>` with `sch`'s domain. -/
def Algo.startsOn [DecidableEq D] (p : Places Sch R D)
    (ct : D → D → Option D) (dfl : Option D) (thr : Bool) (s : Sch)
    (c : Beh Sch R D) : Algo Sch R D where
  beh := Beh.startsOn p ct dfl thr s c
  work _ _ x := x = .on (p.resource s)
  key _ := some (.tag (p.dom s))

/-- **For `starts_on`, the key is right.** -/
theorem Algo.startsOn_keyOK [DecidableEq D] (p : Places Sch R D)
    (ct : D → D → Option D) (dfl : Option D) (thr : Bool) (s : Sch)
    (c : Beh Sch R D) (e : StartEnv Sch D) (x₀ : Site R) :
    (Algo.startsOn p ct dfl thr s c).KeyOK p ct e x₀ := by
  intro d hd x hx
  simp only [Algo.completionDomain, Algo.startsOn] at hd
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

/-- *then-cpo*`(c, f)`: `f` is called where `c` completes with *set-cpo*. It
answers `get_completion_domain<void>` with `c`'s completion domain for
*set-cpo*, if `c` has one. (For `then` that is the value completion domain,
as in `Algo.then_`.) -/
def Algo.upon [DecidableEq D] (ct : D → D → Option D) (t₀ : Tag)
    (thr : Bool) (c : Beh Sch R D) : Algo Sch R D where
  beh := Beh.upon ct t₀ thr c
  work e x₀ x := c.sites e x₀ t₀ x
  key e := c.dom e t₀

/-- **The key is right.** When `c` has no completion domain for *set-cpo*,
the set-value pass falls back to the value completion domain, which is a
common domain of where `c`'s values are passed through and where `f` is
called. -/
theorem Algo.upon_keyOK [DecidableEq D] {p : Places Sch R D}
    {ct : D → D → Option D} (t₀ : Tag) (thr : Bool) {c : Beh Sch R D}
    {e : StartEnv Sch D} {x₀ : Site R} (hc : c.HasIff)
    (okc : c.OKAt p ct e x₀) : (Algo.upon ct t₀ thr c).KeyOK p ct e x₀ := by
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
    exact (okc.2 t₀ d hk).2 x hx
  · exact hval d hd

/-- **The key is the domain where `f` is called**, and not a common domain
with where `c`'s values are passed through. -/
theorem Algo.upon_key [DecidableEq D] (ct : D → D → Option D) (t₀ : Tag)
    (thr : Bool) {c : Beh Sch R D} {e : StartEnv Sch D} {d : Dom D}
    (h : c.dom e t₀ = some d) :
    (Algo.upon ct t₀ thr c).completionDomain e = some d := by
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

/-! ### Examples: the key and the value completion domain differ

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

/-- `let_value(schedule(a), f)`, where `f` returns `onB`. -/
def exLet : Algo Bool Bool Bool :=
  Algo.let_ discreteCt .value false (Beh.schedule domPlaces true) (onB dfl)

/-- The function is called on `a`. -/
theorem exLet_work : (exLet dfl).work domEnv (.on false) (.on true) := by
  simp [exLet, Algo.let_, Beh.schedule, atSched, domPlaces]

/-- The set-value pass dispatches on `a`'s domain. -/
theorem exLet_key :
    (exLet dfl).completionDomain domEnv = some (.tag true) :=
  rfl

/-- Its value completion domain is `b`'s, which does not cover `a`'s. -/
theorem exLet_value_dom :
    (exLet dfl).beh.dom domEnv .value = some (.tag false) :=
  rfl

/-- `starts_on(a, c)`, where `c` is `onB`. -/
def exStartsOn : Algo Bool Bool Bool :=
  Algo.startsOn domPlaces discreteCt dfl false true (onB dfl)

/-- The set-value pass dispatches on `a`'s domain. -/
theorem exStartsOn_key :
    (exStartsOn dfl).completionDomain domEnv = some (.tag true) :=
  rfl

/-- Its value completion domain is `b`'s. -/
theorem exStartsOn_value_dom :
    (exStartsOn dfl).beh.dom domEnv .value = some (.tag false) :=
  rfl

/-- `continues_on(just_error(e), a)`. -/
def exCO : Algo Bool Bool Bool :=
  Algo.continuesOn domPlaces (Beh.just domPlaces dfl .error) true

/-- It forwards the error on `a`. -/
theorem exCO_work : (exCO dfl).work domEnv (.on false) (.on true) := by
  simp [exCO, Algo.continuesOn, Beh.just, Has.any, domPlaces]

/-- The set-value pass dispatches on `a`'s domain. -/
theorem exCO_key : (exCO dfl).completionDomain domEnv = some (.tag true) :=
  rfl

/-- It has no value completions, so no value completion domain. -/
theorem exCO_value_dom : (exCO dfl).beh.dom domEnv .value = none :=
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
def exUpon : Algo Bool Bool Bool :=
  Algo.upon discreteCt .error false perChannel

/-- `f` is called on `a`. -/
theorem exUpon_work : exUpon.work domEnv (.on false) (.on true) :=
  rfl

/-- The set-value pass dispatches on `a`'s domain. -/
theorem exUpon_key : exUpon.completionDomain domEnv = some (.tag true) :=
  rfl

/-- Its value completion domain is indeterminate over both domains. -/
theorem exUpon_value_dom :
    exUpon.beh.dom domEnv .value = some (.indet [false, true]) :=
  rfl

/-- Two sender types: `upon_error(c, f)` (`false`), and the sender that `a`'s
domain replaces it with (`true`). `b`'s domain is `default_domain`. -/
def exUponSpec : TransformSpec Bool Bool (StartEnv Bool Bool) :=
  dispatchSpec domPlaces none false (fun _ => exUpon)
    (fun d pass s _ =>
      match d, pass, s with
      | true, .setValue, false => some true
      | _, _, _ => none)
    (fun _ _ _ => none)

/-- **The customization in the domain where `f` is called is selected.** -/
theorem exUpon_selected : exUponSpec.step .setValue false domEnv = true := by
  decide

end StdExec
