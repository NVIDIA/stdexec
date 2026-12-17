import StdExec.Where

/-!
# `let_value`, `let_error` and `let_stopped`
(`[exec.let]`, `[exec.get.start.scheduler]`, `[exec.snd.general]`/3-4)

`let-cpo(sndr, f)` starts a second operation when `sndr` completes with
*set-cpo*: the sender that `f` returns, connected and started inline, on the
execution agent that evaluated `sndr`'s completion. That sender is told where
it is started through its receiver's environment, which `[exec.let]`/2 calls
`let-env`, joined with the environment of the outer receiver. This module
asks whether what that environment says is true.

## Environments

`StartEnv` is what an environment says about where an operation is started:
`get_start_scheduler(env)` and the environment's own `get_domain`, each of
which may be ill-formed. `StartEnv.getDomain` is `get_domain(env)`: the
environment's own answer, else the domain of its start scheduler, else a
default. (The draft's second case goes through `get_scheduler`; this follows
the resolution proposed in cplusplus/sender-receiver#365.) The default is a
parameter, `dfl`: `some default_domain` is the draft's rule, and `none` means
that `get_domain(env)` is ill-formed for an environment that says nothing.

`StartEnv.TrueAt` says an environment is true of the site an operation is
started on. Its first half is the requirement of
`[exec.get.start.scheduler]`/4.

## Senders

`Where.lean` identifies the scheduler an operation is started on with the
start scheduler of its environment. Here they are separate, because the
question is whether they agree. A `Beh` gives, for an environment and a start
site, a sender's completion signatures, where it completes, and the
completion schedulers and domains it advertises. `Beh.Sound` says that what
it advertises is true whenever it is started with a true environment.

`just`, `schedule`, `then` and `continues_on` are rebuilt on `Beh` from the
tables of `Where.lean`. `Beh.let_` is the `let` family.

## `let`

For a completion tag, the completions of `let-cpo(sndr, f)` come from three
places (`letSrcs`):

* `sndr`'s own completions, for a tag other than *set-cpo*;
* the completions of the sender `f` returns, started where `sndr` completed
  with *set-cpo*, in the environment `let-env`;
* an exception from calling `f` or connecting its result, delivered where
  `sndr` completed with *set-cpo*.

Following `[exec.snd.general]`/3-4, the `let` sender advertises a completion
scheduler for a tag when exactly one of these can produce it and has one, and
a completion domain when each that can produce it has one (`joinSched`,
`joinDom`).

`letEnvDraft` is `let-env` as drafted, joined with the outer environment:

1. `sndr` has a completion scheduler for *set-cpo*: `SCHED-ENV` of it.
2. Otherwise it has a completion domain: that domain, and **the outer
   receiver's start scheduler**.
3. Otherwise: **the outer receiver's environment**, unchanged.

`letEnvHide` hides the outer receiver's start scheduler and domain in cases 2
and 3.

## Results

* `Beh.let_hasIff`, `Beh.let_okAt`: `let` composes. If `sndr` is sound where
  it is started, and the sender `f` returns is sound wherever `sndr` completes
  with *set-cpo*, in the environment `let` gives it, then what `let`
  advertises is true.
* `letEnv_trueAt_of_sched`: in case 1 the environment is true.
* `Beh.let_draft_okAt_of_sched`: so `let` as drafted is sound when `sndr` has
  a completion scheduler for *set-cpo*.
* `Beh.startsOn_sound`: `starts_on(sch, sndr)`, which the draft defines as
  `let_value(continues_on(just(), sch), ...)`, is always in case 1. `sndr` is
  started with a true environment.
* `ex2_*`: case 2 as drafted. For `sndr = then(then(schedule(a), f1), f2)`
  with `f1`, `f2` throwing, `let_error(sndr, [](auto) { return
  just_stopped(); })` connected to a receiver whose start scheduler is `o`
  gives `just_stopped()` an environment that says it is started on `o`. It is
  started on `a`. The `let` sender advertises `o` as its `set_stopped`
  completion scheduler and completes on `a`.
* `ex3_*`: case 3 as drafted. With `sndr = continues_on(just(), a)` for a
  scheduler that can fail, the sender `f` returns is started on an unspecified
  agent and told it is on `o`, in `o`'s domain.
  Cases 2 and 3 are reported as cplusplus/sender-receiver#378.
* `letEnvHide_trueAt`, `Beh.let_hide_sound`: with the outer start scheduler
  and domain hidden, the environment is true in cases 1 and 2. In case 3 it
  is true if `get_domain` of an environment that says nothing is ill-formed
  (`dfl = none`); then `let` is sound for all sound `sndr` and `f`.
* `ex3_hide_default_unsound`: with the draft's `default_domain` fallback,
  case 3 still goes wrong after hiding: `just_stopped()` advertises
  `default_domain` for a completion on an unspecified agent.

## Not modeled

One sender stands for everything `f` can return; `f` returning senders of
different types for different result datums is a further join of the same
kind. `SCHED-ENV(sch)` is given the domain of `sch`, which is what the draft
means; its wording asks `sch.query(get_domain)`, and nothing else in the
draft gives a scheduler that query except `parallel_scheduler`.
-/

namespace StdExec

/-- What the environment of a receiver says about where its operation is
started. -/
structure StartEnv (Sch D : Type) where
  /-- `get_start_scheduler(env)`, if it is well-formed. -/
  start : Option Sch
  /-- `env.query(get_domain)`, if it is well-formed. -/
  dom : Option (Dom D)

section Envs

variable {Sch R D : Type}

/-- `get_domain(env)`: the environment's own answer, else the domain of its
start scheduler, else the default (`none`: ill-formed). -/
def StartEnv.getDomain (p : Places Sch R D) (dfl : Option D)
    (e : StartEnv Sch D) : Option (Dom D) :=
  match e.dom, e.start with
  | some d, _ => some d
  | none, some s => some (.tag (p.dom s))
  | none, none => dfl.map .tag

/-- The environment is true of an operation started at this site: the site
is on the resource of the start scheduler it names
(`[exec.get.start.scheduler]`/4), and in the domain it gives. -/
def StartEnv.TrueAt (p : Places Sch R D) (ct : D → D → Option D)
    (dfl : Option D) (e : StartEnv Sch D) (x : Site R) : Prop :=
  (∀ s, e.start = some s → x = .on (p.resource s)) ∧
    (∀ d, e.getDomain p dfl = some d →
      ∃ r, x = .on r ∧ d.Covers ct (p.domainOf r))

/-- `SCHED-ENV(sch)`: the start scheduler is `sch`, and the domain is
`sch`'s. It shadows both in an environment it is joined with. -/
def StartEnv.ofSched (s : Sch) : StartEnv Sch D := ⟨some s, none⟩

/-- `SCHED-ENV(sch)` is true of an operation started on `sch`'s resource. -/
theorem StartEnv.trueAt_ofSched (p : Places Sch R D) (ct : D → D → Option D)
    (dfl : Option D) (s : Sch) :
    (StartEnv.ofSched s : StartEnv Sch D).TrueAt p ct dfl
      (.on (p.resource s)) := by
  refine ⟨fun s' h => ?_, fun d h => ?_⟩
  · cases h
    rfl
  · simp only [StartEnv.ofSched, StartEnv.getDomain] at h
    cases h
    exact ⟨_, rfl, Dom.Covers.tag_self ct _⟩

end Envs

/-! ### Senders, with the start site apart from the environment -/

/-- A sender, as far as this module is concerned. Given the environment of
the receiver it is connected to: its completion signatures, the sites its
operation can complete on when started on a given site, and the completion
schedulers and completion domains it advertises. -/
structure Beh (Sch R D : Type) where
  /-- Whether there is a completion signature for the tag. -/
  has : StartEnv Sch D → Has
  /-- Started on the given site, the sites a completion can be evaluated on. -/
  sites : StartEnv Sch D → Site R → At R
  /-- `get_completion_scheduler<t>(get_env(sndr), env)`. -/
  sched : StartEnv Sch D → Scheds Sch
  /-- `get_completion_domain<t>(get_env(sndr), env)`. -/
  dom : StartEnv Sch D → Doms D

section Beh

variable {Sch R D : Type}

/-- The sender has a completion signature for a tag exactly when it can
complete with that tag somewhere. -/
def Beh.HasIff (b : Beh Sch R D) : Prop :=
  ∀ e x₀ t, b.has e t = true ↔ ∃ x, b.sites e x₀ t x

/-- Started on this site with this environment, what the sender advertises
is true. -/
def Beh.OKAt (p : Places Sch R D) (ct : D → D → Option D) (b : Beh Sch R D)
    (e : StartEnv Sch D) (x₀ : Site R) : Prop :=
  SchedOK p.resource (b.has e) (b.sites e x₀) (b.sched e) ∧
    DomOK ct p.domainOf (b.has e) (b.sites e x₀) (b.dom e)

/-- What the sender advertises is true whenever it is started with a true
environment. -/
def Beh.Sound (p : Places Sch R D) (ct : D → D → Option D) (dfl : Option D)
    (b : Beh Sch R D) : Prop :=
  b.HasIff ∧ ∀ e x₀, e.TrueAt p ct dfl x₀ → b.OKAt p ct e x₀

/-- `just`, `just_error` or `just_stopped`: completes where it is started.
`[exec.just]` gives it no attributes of its own, so `[exec.snd.general]`/3-4
decide them: the scheduler it is started on, which its environment names as
the start scheduler, and the domain of the agent that starts it, which its
environment gives as `get_domain(env)`. (The schedule-sender of
`inline_scheduler` completes the same way; its attributes are
*`inline-attrs`*, which as drafted name `get_scheduler(env)`.) -/
def Beh.just (p : Places Sch R D) (dfl : Option D) (t' : Tag) :
    Beh Sch R D where
  has _ t := decide (t = t')
  sites _ x₀ t x := t = t' ∧ x = x₀
  sched e t := if t = t' then e.start else none
  dom e t := if t = t' then e.getDomain p dfl else none

theorem Beh.just_sound (p : Places Sch R D) (ct : D → D → Option D)
    (dfl : Option D) (t' : Tag) : (Beh.just p dfl t').Sound p ct dfl := by
  refine ⟨fun e x₀ t => ?_, fun e x₀ he => ⟨?_, ?_⟩⟩
  · simp only [Beh.just, decide_eq_true_eq]
    exact ⟨fun h => ⟨x₀, h, rfl⟩, fun ⟨_, h, _⟩ => h⟩
  · intro t s hk
    simp only [Beh.just] at hk ⊢
    split at hk
    · rename_i ht
      exact ⟨by simp [ht], fun x hx => hx.2.trans (he.1 s hk)⟩
    · cases hk
  · intro t d hk
    simp only [Beh.just] at hk ⊢
    split at hk
    · rename_i ht
      refine ⟨by simp [ht], fun x hx => ?_⟩
      obtain ⟨r, hr, hc⟩ := he.2 d hk
      exact ⟨r, hx.2.trans hr, hc⟩
    · cases hk

/-- `schedule(sch)`. -/
def Beh.schedule (p : Places Sch R D) (s : Sch) : Beh Sch R D where
  has _ := hasSched (p.fails s) (p.stops s)
  sites _ _ := atSched (p.resource s) (p.fails s) (p.stops s)
  sched _ := schedOfSched s
  dom _ := domOfSched (p.dom s)

theorem Beh.schedule_sound (p : Places Sch R D) (ct : D → D → Option D)
    (dfl : Option D) (s : Sch) : (Beh.schedule p s).Sound p ct dfl :=
  ⟨fun _ _ t => hasSched_iff _ _ _ t,
    fun _ _ _ => ⟨schedOK_sched _ _ _ _, domOK_sched ct _ _ _ _⟩⟩

/-- `then(c, fn)`. -/
def Beh.then_ [DecidableEq D] (ct : D → D → Option D) (thr : Bool)
    (c : Beh Sch R D) : Beh Sch R D where
  has e := hasThen thr (c.has e)
  sites e x₀ := atThen thr (c.sites e x₀)
  sched e := schedThen thr (c.has e) (c.sched e)
  dom e := domThen ct thr (c.has e) (c.dom e)

theorem Beh.then_sound [DecidableEq D] {p : Places Sch R D}
    {ct : D → D → Option D} {dfl : Option D} (thr : Bool) {c : Beh Sch R D}
    (hc : c.Sound p ct dfl) : (Beh.then_ ct thr c).Sound p ct dfl :=
  ⟨fun e x₀ t => hasThen_iff thr (hc.1 e x₀) t,
    fun e x₀ he =>
      ⟨schedOK_then thr (fun t x hx => (hc.1 e x₀ t).2 ⟨x, hx⟩)
          (hc.2 e x₀ he).1,
        domOK_then thr (fun t x hx => (hc.1 e x₀ t).2 ⟨x, hx⟩)
          (hc.2 e x₀ he).2⟩⟩

/-- `continues_on(c, sch)`. -/
def Beh.continuesOn (p : Places Sch R D) (c : Beh Sch R D) (s : Sch) :
    Beh Sch R D where
  has e := hasCO (p.fails s) (p.stops s) (c.has e)
  sites e _ := atCO (p.resource s) (p.fails s) (p.stops s) (c.has e)
  sched e := schedCO s (p.fails s) (p.stops s) (c.has e)
  dom e := domCO (p.dom s) (p.fails s) (p.stops s) (c.has e)

/-- What `continues_on` advertises is true whatever its environment says:
it does not complete where it is started. -/
theorem Beh.continuesOn_okAt (p : Places Sch R D) (ct : D → D → Option D)
    (c : Beh Sch R D) (s : Sch) (e : StartEnv Sch D) (x₀ : Site R) :
    (Beh.continuesOn p c s).OKAt p ct e x₀ :=
  ⟨schedOK_CO _ _ _ _ _, domOK_CO ct _ _ _ _ _⟩

theorem Beh.continuesOn_sound (p : Places Sch R D) (ct : D → D → Option D)
    (dfl : Option D) (c : Beh Sch R D) (s : Sch) :
    (Beh.continuesOn p c s).Sound p ct dfl :=
  ⟨fun _ _ t => hasCO_iff _ _ _ _ t,
    fun e x₀ _ => Beh.continuesOn_okAt p ct c s e x₀⟩

end Beh

/-! ### Completions that come from several places -/

/-- One of the places a sender's completions with some tag can come from:
whether it can produce one, on which sites (given the start site), and the
completion scheduler and domain known for it. -/
structure Src (Sch R D : Type) where
  live : Bool
  sites : Site R → Site R → Prop
  sched : Option Sch
  dom : Option (Dom D)

section Join

variable {Sch R D : Type}

/-- What is known about a source is true. -/
def Src.OK (res : Sch → R) (ct : D → D → Option D) (dom : R → D)
    (x₀ : Site R) (s : Src Sch R D) : Prop :=
  (∀ x, s.sites x₀ x → s.live = true) ∧
    (∀ sc, s.sched = some sc → ∀ x, s.sites x₀ x → x = .on (res sc)) ∧
    (∀ d, s.dom = some d → ∀ x, s.sites x₀ x →
      ∃ r, x = .on r ∧ d.Covers ct (dom r))

/-- There is a completion signature if some source can produce one. -/
def joinHas (l : List (Src Sch R D)) : Bool := l.any (·.live)

/-- A completion happens where some source puts it. -/
def joinSites (l : List (Src Sch R D)) (x₀ x : Site R) : Prop :=
  ∃ s, s ∈ l ∧ s.sites x₀ x

/-- `[exec.snd.general]`/4: a completion scheduler, if exactly one source can
produce the completion and it has one. (With several sources the sender
cannot tell that their schedulers are the same.) -/
def joinSched (l : List (Src Sch R D)) : Option Sch :=
  match l.filter (·.live) with
  | [s] => s.sched
  | _ => none

/-- `[exec.snd.general]`/3: the `COMMON-DOMAIN` of the domains of the sources
that can produce the completion, if each has one. -/
def joinDom [DecidableEq D] (ct : D → D → Option D)
    (l : List (Src Sch R D)) : Option (Dom D) :=
  let ls := l.filter (·.live)
  if ls.isEmpty || !ls.all (·.dom.isSome) then none
  else some (commonDomainFlat ct (ls.filterMap (·.dom)))

theorem joinHas_iff {l : List (Src Sch R D)} {x₀ : Site R}
    (h : ∀ s, s ∈ l → (s.live = true ↔ ∃ x, s.sites x₀ x)) :
    joinHas l = true ↔ ∃ x, joinSites l x₀ x := by
  simp only [joinHas, List.any_eq_true, joinSites]
  constructor
  · rintro ⟨s, hs, hl⟩
    obtain ⟨x, hx⟩ := (h s hs).1 hl
    exact ⟨x, s, hs, hx⟩
  · rintro ⟨x, s, hs, hx⟩
    exact ⟨s, hs, (h s hs).2 ⟨x, hx⟩⟩

theorem joinSched_ok {res : Sch → R} {ct : D → D → Option D} {dom : R → D}
    {l : List (Src Sch R D)} {x₀ : Site R}
    (hl : ∀ s, s ∈ l → s.OK res ct dom x₀) {sc : Sch}
    (h : joinSched l = some sc) :
    joinHas l = true ∧ ∀ x, joinSites l x₀ x → x = .on (res sc) := by
  unfold joinSched at h
  split at h
  · rename_i s heq
    have hs : s ∈ l.filter (·.live) := by
      rw [heq]
      exact List.mem_singleton.2 rfl
    have hs' := List.mem_filter.1 hs
    refine ⟨List.any_eq_true.2 ⟨s, hs'.1, hs'.2⟩, ?_⟩
    rintro x ⟨s', hs'l, hx⟩
    have hm : s' ∈ l.filter (·.live) :=
      List.mem_filter.2 ⟨hs'l, (hl s' hs'l).1 x hx⟩
    rw [heq] at hm
    cases List.mem_singleton.1 hm
    exact (hl s hs'.1).2.1 sc h x hx
  · cases h

theorem joinDom_ok [DecidableEq D] {res : Sch → R} {ct : D → D → Option D}
    {dom : R → D} {l : List (Src Sch R D)} {x₀ : Site R}
    (hl : ∀ s, s ∈ l → s.OK res ct dom x₀) {d : Dom D}
    (h : joinDom ct l = some d) :
    joinHas l = true ∧
      ∀ x, joinSites l x₀ x → ∃ r, x = .on r ∧ d.Covers ct (dom r) := by
  unfold joinDom at h
  simp only at h
  split at h
  · cases h
  · rename_i hcond
    cases h
    have hne : (l.filter (·.live)).isEmpty = false := by
      cases hh : (l.filter (·.live)).isEmpty with
      | false => rfl
      | true => exact absurd (by simp [hh]) hcond
    have hall : (l.filter (·.live)).all (·.dom.isSome) = true := by
      cases hh : (l.filter (·.live)).all (·.dom.isSome) with
      | true => rfl
      | false => exact absurd (by simp [hh]) hcond
    constructor
    · cases hf : l.filter (·.live) with
      | nil => simp [hf] at hne
      | cons s _ =>
        have hs : s ∈ l.filter (·.live) := by rw [hf]; exact List.mem_cons_self
        have hs' := List.mem_filter.1 hs
        exact List.any_eq_true.2 ⟨s, hs'.1, hs'.2⟩
    · rintro x ⟨s, hsl, hx⟩
      have hm : s ∈ l.filter (·.live) :=
        List.mem_filter.2 ⟨hsl, (hl s hsl).1 x hx⟩
      have hsome : s.dom.isSome = true := List.all_eq_true.1 hall s hm
      obtain ⟨d', hd'⟩ := Option.isSome_iff_exists.1 hsome
      obtain ⟨r, hr, hc⟩ := (hl s hsl).2.2 d' hd' x hx
      exact ⟨r, hr,
        covers_commonDomainFlat (List.mem_filterMap.2 ⟨s, hm, hd'⟩) hc⟩

end Join

/-! ### `let_value`, `let_error`, `let_stopped` -/

/-- A choice of `let-env`: from the completion scheduler and the completion
domain of the predecessor for *set-cpo* (each of which may be ill-formed) and
the environment of the outer receiver, the environment of the receiver that
the second sender is connected to. -/
abbrev LetEnv (Sch D : Type) :=
  Option Sch → Option (Dom D) → StartEnv Sch D → StartEnv Sch D

section Let

variable {Sch R D : Type}

/-- `[exec.let]`/2 as drafted, joined with the outer receiver's environment
as `receiver2::get_env` does. -/
def letEnvDraft : LetEnv Sch D
  | some s, _, _ => .ofSched s
  | none, some d, e => ⟨e.start, some d⟩
  | none, none, e => e

/-- The same, but the outer receiver's start scheduler and domain are hidden
when the predecessor does not say on which scheduler it completes. -/
def letEnvHide : LetEnv Sch D
  | some s, _, _ => .ofSched s
  | none, some d, _ => ⟨none, some d⟩
  | none, none, _ => ⟨none, none⟩

/-- The three places a completion of `let-cpo(c, f)` with tag `t` comes from.
`t₀` is *set-cpo*, `n` is the sender `f` returns, `ne` is the environment it
is given, and `thr` says that calling `f` or connecting its result can
throw. -/
def letSrcs (t₀ : Tag) (thr : Bool) (c n : Beh Sch R D)
    (e ne : StartEnv Sch D) (t : Tag) : List (Src Sch R D) :=
  [ { live := decide (t ≠ t₀) && c.has e t
      sites := fun x₀ x => t ≠ t₀ ∧ c.sites e x₀ t x
      sched := c.sched e t
      dom := c.dom e t },
    { live := c.has e t₀ && n.has ne t
      sites := fun x₀ x => ∃ y, c.sites e x₀ t₀ y ∧ n.sites ne y t x
      sched := n.sched ne t
      dom := n.dom ne t },
    { live := decide (t = .error) && thr && c.has e t₀
      sites := fun x₀ x => t = .error ∧ thr = true ∧ c.sites e x₀ t₀ x
      sched := c.sched e t₀
      dom := c.dom e t₀ } ]

/-- `let_value(c, f)`, `let_error(c, f)` or `let_stopped(c, f)`, for `t₀` the
value, error or stopped tag. -/
def Beh.let_ [DecidableEq D] (ct : D → D → Option D) (le : LetEnv Sch D)
    (t₀ : Tag) (thr : Bool) (c n : Beh Sch R D) : Beh Sch R D where
  has e t :=
    joinHas (letSrcs t₀ thr c n e (le (c.sched e t₀) (c.dom e t₀) e) t)
  sites e x₀ t x :=
    joinSites (letSrcs t₀ thr c n e (le (c.sched e t₀) (c.dom e t₀) e) t) x₀ x
  sched e t :=
    joinSched (letSrcs t₀ thr c n e (le (c.sched e t₀) (c.dom e t₀) e) t)
  dom e t :=
    joinDom ct (letSrcs t₀ thr c n e (le (c.sched e t₀) (c.dom e t₀) e) t)

variable [DecidableEq D] {p : Places Sch R D} {ct : D → D → Option D}

/-- **`let` has a completion signature for a tag exactly when it can complete
with that tag somewhere.** -/
theorem Beh.let_hasIff (le : LetEnv Sch D) (t₀ : Tag) (thr : Bool)
    {c n : Beh Sch R D} (hc : c.HasIff) (hn : n.HasIff) :
    (Beh.let_ ct le t₀ thr c n).HasIff := by
  intro e x₀ t
  refine joinHas_iff fun s hs => ?_
  simp only [letSrcs, List.mem_cons, List.not_mem_nil, or_false] at hs
  rcases hs with rfl | rfl | rfl
  · simp only [Bool.and_eq_true, decide_eq_true_eq, hc e x₀ t]
    exact ⟨fun ⟨h, x, hx⟩ => ⟨x, h, hx⟩, fun ⟨x, h, hx⟩ => ⟨h, x, hx⟩⟩
  · simp only [Bool.and_eq_true, hc e x₀ t₀]
    constructor
    · rintro ⟨⟨y, hy⟩, hnt⟩
      obtain ⟨x, hx⟩ := (hn _ y t).1 hnt
      exact ⟨x, y, hy, hx⟩
    · rintro ⟨x, y, hy, hx⟩
      exact ⟨⟨y, hy⟩, (hn _ y t).2 ⟨x, hx⟩⟩
  · simp only [Bool.and_eq_true, decide_eq_true_eq, hc e x₀ t₀]
    exact ⟨fun ⟨⟨h, ht⟩, x, hx⟩ => ⟨x, h, ht, hx⟩,
      fun ⟨x, h, ht, hx⟩ => ⟨⟨h, ht⟩, x, hx⟩⟩

omit [DecidableEq D] in
/-- What is known about each of the three sources is true, if it is true of
the predecessor, and of the second sender wherever it is started. -/
theorem letSrcs_ok (t₀ : Tag) (thr : Bool) {c n : Beh Sch R D}
    {e ne : StartEnv Sch D} {x₀ : Site R} (hc : c.HasIff) (hn : n.HasIff)
    (okc : c.OKAt p ct e x₀)
    (okn : ∀ y, c.sites e x₀ t₀ y → n.OKAt p ct ne y) (t : Tag) :
    ∀ s, s ∈ letSrcs t₀ thr c n e ne t →
      s.OK p.resource ct p.domainOf x₀ := by
  intro s hs
  simp only [letSrcs, List.mem_cons, List.not_mem_nil, or_false] at hs
  rcases hs with rfl | rfl | rfl
  · refine ⟨?_, ?_, ?_⟩
    · rintro x ⟨hne, hx⟩
      simp [hne, (hc e x₀ t).2 ⟨x, hx⟩]
    · rintro sc h x ⟨_, hx⟩
      exact (okc.1 t sc h).2 x hx
    · rintro d h x ⟨_, hx⟩
      exact (okc.2 t d h).2 x hx
  · refine ⟨?_, ?_, ?_⟩
    · rintro x ⟨y, hy, hx⟩
      simp [(hc e x₀ t₀).2 ⟨y, hy⟩, (hn ne y t).2 ⟨x, hx⟩]
    · rintro sc h x ⟨y, hy, hx⟩
      exact ((okn y hy).1 t sc h).2 x hx
    · rintro d h x ⟨y, hy, hx⟩
      exact ((okn y hy).2 t d h).2 x hx
  · refine ⟨?_, ?_, ?_⟩
    · rintro x ⟨ht, hthr, hx⟩
      simp [ht, hthr, (hc e x₀ t₀).2 ⟨x, hx⟩]
    · rintro sc h x ⟨_, _, hx⟩
      exact (okc.1 t₀ sc h).2 x hx
    · rintro d h x ⟨_, _, hx⟩
      exact (okc.2 t₀ d h).2 x hx

/-- **`let` composes.** If what the predecessor advertises is true where it
is started, and what the second sender advertises is true wherever the
predecessor completes with *set-cpo*, in the environment `let` gives it, then
what `let` advertises is true. -/
theorem Beh.let_okAt (le : LetEnv Sch D) (t₀ : Tag) (thr : Bool)
    {c n : Beh Sch R D} {e : StartEnv Sch D} {x₀ : Site R} (hc : c.HasIff)
    (hn : n.HasIff) (okc : c.OKAt p ct e x₀)
    (okn : ∀ y, c.sites e x₀ t₀ y →
      n.OKAt p ct (le (c.sched e t₀) (c.dom e t₀) e) y) :
    (Beh.let_ ct le t₀ thr c n).OKAt p ct e x₀ :=
  ⟨fun t _ hk => joinSched_ok (letSrcs_ok t₀ thr hc hn okc okn t) hk,
    fun t _ hk => joinDom_ok (letSrcs_ok t₀ thr hc hn okc okn t) hk⟩

/-! ### Is `let-env` true? -/

omit [DecidableEq D] in
/-- **Case 1: the environment is true.** If the predecessor has a completion
scheduler for *set-cpo*, the second sender is started on that scheduler's
resource, which is what `SCHED-ENV` says. -/
theorem letEnv_trueAt_of_sched (dfl : Option D) {c : Beh Sch R D}
    {e : StartEnv Sch D} {x₀ y : Site R} {t₀ : Tag} {s : Sch}
    (okc : c.OKAt p ct e x₀) (hs : c.sched e t₀ = some s)
    (hy : c.sites e x₀ t₀ y) :
    (StartEnv.ofSched s : StartEnv Sch D).TrueAt p ct dfl y := by
  rw [(okc.1 t₀ s hs).2 y hy]
  exact StartEnv.trueAt_ofSched p ct dfl s

/-- **`let` as drafted is sound when the predecessor has a completion
scheduler for *set-cpo*.** -/
theorem Beh.let_draft_okAt_of_sched {dfl : Option D} (t₀ : Tag) (thr : Bool)
    {c n : Beh Sch R D} {e : StartEnv Sch D} {x₀ : Site R} {s : Sch}
    (hc : c.Sound p ct dfl) (hn : n.Sound p ct dfl)
    (he : e.TrueAt p ct dfl x₀) (hs : c.sched e t₀ = some s) :
    (Beh.let_ ct letEnvDraft t₀ thr c n).OKAt p ct e x₀ := by
  refine Beh.let_okAt _ t₀ thr hc.1 hn.1 (hc.2 e x₀ he) fun y hy => ?_
  rw [hs]
  exact hn.2 _ y (letEnv_trueAt_of_sched dfl (hc.2 e x₀ he) hs hy)

omit [DecidableEq D] in
/-- **With the outer start scheduler and domain hidden, the environment is
true**: always in cases 1 and 2, and in case 3 if `get_domain` of an
environment that says nothing is ill-formed. -/
theorem letEnvHide_trueAt {dfl : Option D} {c : Beh Sch R D}
    {e : StartEnv Sch D} {x₀ y : Site R} {t₀ : Tag}
    (okc : c.OKAt p ct e x₀) (hy : c.sites e x₀ t₀ y)
    (h : c.sched e t₀ = none → c.dom e t₀ = none → dfl = none) :
    (letEnvHide (c.sched e t₀) (c.dom e t₀) e).TrueAt p ct dfl y := by
  cases hs : c.sched e t₀ with
  | some s => exact letEnv_trueAt_of_sched dfl okc hs hy
  | none =>
    cases hd : c.dom e t₀ with
    | some d =>
      refine ⟨fun s h' => (by cases h'), fun d' h' => ?_⟩
      simp only [letEnvHide, StartEnv.getDomain] at h'
      cases h'
      exact (okc.2 t₀ d hd).2 y hy
    | none =>
      refine ⟨fun s h' => (by cases h'), fun d' h' => ?_⟩
      simp [letEnvHide, StartEnv.getDomain, h hs hd] at h'

/-- **`let` is sound with the outer start scheduler and domain hidden**, if
`get_domain` of an environment that says nothing is ill-formed. -/
theorem Beh.let_hide_sound (t₀ : Tag) (thr : Bool) {c n : Beh Sch R D}
    (hc : c.Sound p ct none) (hn : n.Sound p ct none) :
    (Beh.let_ ct letEnvHide t₀ thr c n).Sound p ct none :=
  ⟨Beh.let_hasIff _ t₀ thr hc.1 hn.1, fun e x₀ he =>
    Beh.let_okAt _ t₀ thr hc.1 hn.1 (hc.2 e x₀ he) fun y hy =>
      hn.2 _ y (letEnvHide_trueAt (hc.2 e x₀ he) hy fun _ _ => rfl)⟩

/-! ### `starts_on` -/

/-- `starts_on(sch, c)`, as `[exec.starts.on]` defines it:
`let_value(continues_on(just(), sch), [c] { return c; })`. -/
def Beh.startsOn (p : Places Sch R D) (ct : D → D → Option D)
    (dfl : Option D) (le : LetEnv Sch D) (thr : Bool) (s : Sch)
    (c : Beh Sch R D) : Beh Sch R D :=
  Beh.let_ ct le .value thr (Beh.continuesOn p (Beh.just p dfl .value) s) c

/-- **`starts_on` as drafted is sound.** Its predecessor always has a value
completion scheduler, so `let-env` is `SCHED-ENV(sch)`, which is true of
where the child is started. -/
theorem Beh.startsOn_sound {dfl : Option D} (thr : Bool) (s : Sch)
    {c : Beh Sch R D} (hc : c.Sound p ct dfl) :
    (Beh.startsOn p ct dfl letEnvDraft thr s c).Sound p ct dfl := by
  have hp := Beh.continuesOn_sound p ct dfl (Beh.just p dfl .value) s
  refine ⟨Beh.let_hasIff _ _ thr hp.1 hc.1, fun e x₀ he => ?_⟩
  exact Beh.let_draft_okAt_of_sched (s := s) .value thr hp hc he
    (by simp [Beh.continuesOn, schedCO, Beh.just])

end Let

/-! ### Example: case 2 as drafted

Two schedulers, `o` (`false`) and `a` (`true`), on two resources in one
domain. Scheduling cannot fail. -/

/-- Two schedulers on two resources in one domain. -/
def twoPlaces : Places Bool Bool Unit where
  resource := id
  domainOf := fun _ => ()
  fails := fun _ => false
  stops := fun _ => false

section Ex2

variable (ct : Unit → Unit → Option Unit) (dfl : Option Unit)

/-- `then(then(schedule(a), f1), f2)`, where `f1` and `f2` can throw. Its
error completions are on `a`. It has an error completion domain, and by the
rule of `[exec.snd.general]`/4 no error completion scheduler. -/
def ex2Pred : Beh Bool Bool Unit :=
  Beh.then_ ct true (Beh.then_ ct true (Beh.schedule twoPlaces true))

/-- `let_error(ex2Pred, [](auto) { return just_stopped(); })`. -/
def ex2 (le : LetEnv Bool Unit) : Beh Bool Bool Unit :=
  Beh.let_ ct le .error false (ex2Pred ct) (Beh.just twoPlaces dfl .stopped)

/-- The outer receiver's environment: the start scheduler is `o`. -/
def ex2Env : StartEnv Bool Unit := .ofSched false

/-- The predecessor has no error completion scheduler. -/
theorem ex2_pred_sched : (ex2Pred ct).sched ex2Env .error = none := rfl

/-- The predecessor has an error completion domain. -/
theorem ex2_pred_dom : ((ex2Pred ct).dom ex2Env .error).isSome = true := rfl

/-- Started on `o`, the predecessor completes with an error on `a`. -/
theorem ex2_pred_site :
    (ex2Pred ct).sites ex2Env (.on false) .error (.on true) := by
  simp [ex2Pred, Beh.then_, Beh.schedule, atThen, atSched, twoPlaces]

/-- **As drafted, `just_stopped()` is told it is started on `o`.** It is
started on `a`, where the predecessor completed, so
`[exec.get.start.scheduler]`/4 does not hold for it. -/
theorem ex2_env_false :
    ¬ (letEnvDraft ((ex2Pred ct).sched ex2Env .error)
        ((ex2Pred ct).dom ex2Env .error) ex2Env).TrueAt twoPlaces ct dfl
        (.on true) := by
  intro h
  have := h.1 false rfl
  simp [twoPlaces] at this

/-- **As drafted, the `let` sender advertises `o` as its stopped completion
scheduler.** -/
theorem ex2_sched :
    (ex2 ct dfl letEnvDraft).sched ex2Env .stopped = some false := rfl

/-- **It completes with stopped on `a`.** -/
theorem ex2_site :
    (ex2 ct dfl letEnvDraft).sites ex2Env (.on false) .stopped (.on true) :=
  ⟨_, .tail _ (.head _), .on true, ex2_pred_site ct, rfl, rfl⟩

/-- So what it advertises is false, though the outer environment is true. -/
theorem ex2_unsound :
    ¬ (ex2 ct dfl letEnvDraft).OKAt twoPlaces ct ex2Env (.on false) := by
  intro h
  have := (h.1 .stopped false (ex2_sched ct dfl)).2 _ (ex2_site ct dfl)
  simp [twoPlaces] at this

/-- With the outer start scheduler hidden, it advertises no stopped
completion scheduler. -/
theorem ex2_hide_sched :
    (ex2 ct dfl letEnvHide).sched ex2Env .stopped = none := rfl

end Ex2

/-! ### Example: case 3 as drafted

`continues_on(just(), a)` with a scheduler that can fail: the error
completion is on an unspecified agent, and the sender has neither a
completion scheduler nor a completion domain for it. -/

section Ex3

variable (ct : Unit → Unit → Option Unit) (dfl : Option Unit)

/-- `continues_on(just(), a)`. -/
def ex3Pred : Beh Bool Bool Unit :=
  Beh.continuesOn failingPlaces (Beh.just failingPlaces dfl .value) true

/-- `let_error(ex3Pred, [](auto) { return just_stopped(); })`. -/
def ex3 (le : LetEnv Bool Unit) : Beh Bool Bool Unit :=
  Beh.let_ ct le .error false (ex3Pred dfl)
    (Beh.just failingPlaces dfl .stopped)

/-- Its error completion is on an unspecified agent. -/
theorem ex3_pred_site :
    (ex3Pred dfl).sites ex2Env (.on false) .error .unspecified := by
  simp [ex3Pred, Beh.continuesOn, Beh.just, atCO, Has.any, failingPlaces]

/-- **As drafted, the `let` sender advertises `o` as its stopped completion
scheduler.** -/
theorem ex3_sched :
    (ex3 ct dfl letEnvDraft).sched ex2Env .stopped = some false := rfl

/-- **As drafted, it advertises `o`'s domain as its stopped completion
domain.** -/
theorem ex3_dom :
    ((ex3 ct dfl letEnvDraft).dom ex2Env .stopped).isSome = true := rfl

/-- **It completes with stopped on an unspecified agent.** -/
theorem ex3_site (le : LetEnv Bool Unit) :
    (ex3 ct dfl le).sites ex2Env (.on false) .stopped .unspecified :=
  ⟨_, .tail _ (.head _), .unspecified, ex3_pred_site dfl, rfl, rfl⟩

/-- So what it advertises is false. -/
theorem ex3_unsound :
    ¬ (ex3 ct dfl letEnvDraft).OKAt failingPlaces ct ex2Env (.on false) := by
  intro h
  have := (h.1 .stopped false (ex3_sched ct dfl)).2 _ (ex3_site ct dfl _)
  cases this

/-- **Hiding is not enough when `get_domain` falls back to
`default_domain`.** `just_stopped()` then advertises `default_domain` for a
completion on an unspecified agent. -/
theorem ex3_hide_default_unsound :
    ¬ (ex3 ct (some ()) letEnvHide).OKAt failingPlaces ct ex2Env
        (.on false) := by
  intro h
  obtain ⟨d, hd⟩ := Option.isSome_iff_exists.1
    (show ((ex3 ct (some ()) letEnvHide).dom ex2Env .stopped).isSome = true
      from rfl)
  obtain ⟨r, hr, _⟩ := (h.2 .stopped d hd).2 _ (ex3_site ct _ _)
  cases hr

end Ex3

end StdExec
