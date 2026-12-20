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
which may be ill-formed. It also says whether stop can be requested. An
adaptor makes the environment of a child from the one it is given
(`withSched`, `hide`, `letEnv`, `unstoppable`, `stoppable`), so what it does
not replace is forwarded. `StartEnv.getDomain` is `get_domain(env)`: the
environment's own answer, else the domain of its start scheduler, else a
default. The default is a parameter, `dfl`: `some default_domain` is the
draft's rule, and `none` means that `get_domain(env)` is ill-formed for an
environment that says nothing. The draft's rule stays: making the query
ill-formed would reject too many programs. The `dfl = none` results below
say what that rule gives up.

`StartEnv.TrueAt` says an environment is true of the site an operation is
started on. Its first half is the requirement of
`[exec.get.start.scheduler]`/4.

## Senders

The site an operation is started on is kept apart from the start scheduler
of its environment, because the question is whether they agree. A `Beh`
gives, for an environment and a start site, a sender's completion
signatures, where it completes, and the completion schedulers and domains
it advertises. `Beh.Sound` says that what it advertises is true whenever it
is started with a true environment.

`just`, `schedule`, `then` and `continues_on` are built from the tables of
`Where.lean`. `Beh.let_` is the `let` family.

A completion on "an unspecified execution agent" has no completion
scheduler, and no completion domain could be right for it
(`Beh.sched_none_of_unspecified`, `Beh.dom_none_of_unspecified`,
`Beh.no_sound_domain`).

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

`letEnv` is `let-env`. The outer receiver's start scheduler and domain are
not visible in it:

1. `sndr` has a completion scheduler for *set-cpo*: `SCHED-ENV` of it.
2. Otherwise it has a completion domain: that domain, and no start
   scheduler.
3. Otherwise: nothing about where the operation is started.

## Baseline

The draft is read with the resolutions proposed in these issues of
cplusplus/sender-receiver:

* #365: `get_domain(env)` falls back to the start scheduler's domain.
* #377: a completion domain is ill-formed when it cannot be determined. A
  `Site.unspecified` is an agent that nothing names.
* #378: `let-env` is the whole environment of the second sender, as above.
* #379: `SCHED-ENV(sch)` has `sch`'s own completion domain.

## Results

* `Beh.let_hasIff`, `Beh.let_okAt`: `let` composes. If `sndr` is sound where
  it is started, and the sender `f` returns is sound wherever `sndr` completes
  with *set-cpo*, in the environment `let` gives it, then what `let`
  advertises is true.
* `letEnv_trueAt`: the environment is true in cases 1 and 2. In case 3 it is
  true if `get_domain` of an environment that says nothing is ill-formed
  (`dfl = none`).
* `Beh.let_sound`: then `let` is sound for all sound `sndr` and `f`.
* `Beh.let_okAt_of_sched`, `Beh.startsOn_sound`: when `sndr` has a completion
  scheduler for *set-cpo*, `let` is sound whatever `dfl` is.
  `starts_on(sch, sndr)`, which the draft defines as
  `let_value(continues_on(just(), sch), ...)`, always is.
* `ex2_*`: case 2. For `sndr = then(then(schedule(a), f1), f2)` with `f1`,
  `f2` throwing, `let_error(sndr, [](auto) { return just_stopped(); })`
  completes with stopped on `a`, advertises no stopped completion scheduler,
  and what it advertises is true.
* `ex3_default_unsound`: case 3 with the draft's `default_domain` fallback
  of `get_domain`. With `sndr = continues_on(just(), a)` for a scheduler
  that does not say where its failures are delivered, `just_stopped()`
  advertises `default_domain` for a completion on an agent whose domain is
  not known. This is a known limitation, recorded in
  cplusplus/sender-receiver#378: the design makes the domain a static
  property, and it is not always one. The cost is a customization that is
  not selected.

## Not modeled

One sender stands for everything `f` can return; `f` returning senders of
different types for different result datums is a further join of the same
kind.
-/

namespace StdExec

/-- What the environment of a receiver says about where its operation is
started. -/
structure StartEnv (Sch D : Type) where
  /-- `get_start_scheduler(env)`, if it is well-formed. -/
  start : Option Sch
  /-- `env.query(get_domain)`, if it is well-formed. -/
  dom : Option (Dom D)
  /-- Stop can be requested: the type of `get_stop_token(env)` does not
  model `unstoppable_token`. -/
  stop : Bool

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

/-- An environment whose start scheduler is `sch`, whose domain is `sch`'s,
and whose stop token can be stopped unless `st` says otherwise. -/
def StartEnv.ofSched (s : Sch) (st : Bool := true) : StartEnv Sch D :=
  ⟨some s, none, st⟩

/-- `JOIN-ENV(SCHED-ENV(sch), FWD-ENV(env))`: the start scheduler is `sch`,
and the domain is `sch`'s. The rest of `env` is forwarded. -/
def StartEnv.withSched (e : StartEnv Sch D) (s : Sch) : StartEnv Sch D :=
  ⟨some s, none, e.stop⟩

/-- `HIDE-SCHED(FWD-ENV(env))`: `env` without what it says about where its
operation is started. The rest is forwarded. -/
def StartEnv.hide (e : StartEnv Sch D) : StartEnv Sch D :=
  ⟨none, none, e.stop⟩

/-- `env` with `never_stop_token` as its stop token, as `unstoppable` gives
its child. -/
def StartEnv.unstoppable (e : StartEnv Sch D) : StartEnv Sch D :=
  ⟨e.start, e.dom, false⟩

/-- `env` with a stop token that can be stopped, as an adaptor with its own
stop source gives its children. -/
def StartEnv.stoppable (e : StartEnv Sch D) : StartEnv Sch D :=
  ⟨e.start, e.dom, true⟩

/-- It is true of an operation started on `sch`'s resource. -/
theorem StartEnv.trueAt_ofSched (p : Places Sch R D) (ct : D → D → Option D)
    (dfl : Option D) (s : Sch) (st : Bool := true) :
    (StartEnv.ofSched s st : StartEnv Sch D).TrueAt p ct dfl
      (.on (p.resource s)) := by
  refine ⟨fun s' h => ?_, fun d h => ?_⟩
  · cases h
    rfl
  · simp only [StartEnv.ofSched, StartEnv.getDomain] at h
    cases h
    exact ⟨_, rfl, Dom.Covers.tag_self ct _⟩

/-- `SCHED-ENV(sch)`, joined with any environment, is true of an operation
started on `sch`'s resource. -/
theorem StartEnv.trueAt_withSched (p : Places Sch R D)
    (ct : D → D → Option D) (dfl : Option D) (e : StartEnv Sch D) (s : Sch) :
    (e.withSched s).TrueAt p ct dfl (.on (p.resource s)) :=
  StartEnv.trueAt_ofSched p ct dfl s e.stop

/-- An environment with its start scheduler and domain hidden is true of any
site, if `get_domain` of such an environment is ill-formed. -/
theorem StartEnv.trueAt_hide (p : Places Sch R D) (ct : D → D → Option D)
    (e : StartEnv Sch D) (x : Site R) : e.hide.TrueAt p ct none x :=
  ⟨fun _ h => (by cases h), fun _ h => (by cases h)⟩

/-- Whether an environment is true does not depend on its stop token. -/
theorem StartEnv.trueAt_unstoppable {p : Places Sch R D}
    {ct : D → D → Option D} {dfl : Option D} {e : StartEnv Sch D}
    {x : Site R} (h : e.TrueAt p ct dfl x) : e.unstoppable.TrueAt p ct dfl x :=
  h

/-- Likewise. -/
theorem StartEnv.trueAt_stoppable {p : Places Sch R D}
    {ct : D → D → Option D} {dfl : Option D} {e : StartEnv Sch D}
    {x : Site R} (h : e.TrueAt p ct dfl x) : e.stoppable.TrueAt p ct dfl x :=
  h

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
environment gives as `get_domain(env)`. The schedule-sender of
`inline_scheduler` is the same sender to this model. -/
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

/-! ### Completions on an unspecified agent -/

/-- A tag with a completion on an unspecified agent has no completion
scheduler, if what the sender advertises is true. -/
theorem Beh.sched_none_of_unspecified {p : Places Sch R D}
    {ct : D → D → Option D} {b : Beh Sch R D} {e : StartEnv Sch D}
    {x₀ : Site R} {t : Tag} (ok : b.OKAt p ct e x₀)
    (h : b.sites e x₀ t .unspecified) : b.sched e t = none := by
  cases hs : b.sched e t with
  | none => rfl
  | some s => cases (ok.1 t s hs).2 _ h

/-- Nor a completion domain. -/
theorem Beh.dom_none_of_unspecified {p : Places Sch R D}
    {ct : D → D → Option D} {b : Beh Sch R D} {e : StartEnv Sch D}
    {x₀ : Site R} {t : Tag} (ok : b.OKAt p ct e x₀)
    (h : b.sites e x₀ t .unspecified) : b.dom e t = none := by
  cases hd : b.dom e t with
  | none => rfl
  | some d =>
    obtain ⟨r, hr, _⟩ := (ok.2 t d hd).2 _ h
    cases hr

/-- **No completion domain is right for a tag with a completion on an
unspecified agent**: the pack of domain tags of `[exec.snd.general]`/3
cannot be formed for such an agent. -/
theorem Beh.no_sound_domain (p : Places Sch R D) (ct : D → D → Option D)
    {b : Beh Sch R D} {e : StartEnv Sch D} {x₀ : Site R} {t : Tag}
    (h : b.sites e x₀ t .unspecified) :
    ¬ ∃ d : Dom D, ∀ x, b.sites e x₀ t x →
        ∃ r, x = Site.on r ∧ d.Covers ct (p.domainOf r) := by
  rintro ⟨d, hd⟩
  obtain ⟨r, hr, _⟩ := hd _ h
  cases hr

/-- **A default that made a scheduler its own error completion scheduler
would not be true of its schedule-sender**, when that sender does not say
where its failures are delivered. The draft has such a default; the model
takes it for the value tag only (cplusplus/sender-receiver#366). -/
theorem Beh.schedule_default_unsound (p : Places Sch R D) {s : Sch}
    (e : StartEnv Sch D) (x₀ : Site R) (hf : p.fails s = true) :
    ¬ ∀ x, (Beh.schedule p s).sites e x₀ .error x →
        x = Site.on (p.resource s) := by
  intro h
  cases h .unspecified (Or.inr (Or.inl ⟨rfl, hf, rfl⟩))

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

section Let

variable {Sch R D : Type}

/-- `let-env`: from the completion scheduler and the completion domain of
the predecessor for *set-cpo*, each of which may be ill-formed, the
environment of the receiver that the second sender is connected to. The
outer receiver's start scheduler and domain are not visible in it; the
rest of its environment, here the stop token, is forwarded. -/
def letEnv (e : StartEnv Sch D) : Option Sch → Option (Dom D) →
    StartEnv Sch D
  | some s, _ => e.withSched s
  | none, d => ⟨none, d, e.stop⟩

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
def Beh.let_ [DecidableEq D] (ct : D → D → Option D) (t₀ : Tag)
    (thr : Bool) (c n : Beh Sch R D) : Beh Sch R D where
  has e t :=
    joinHas (letSrcs t₀ thr c n e (letEnv e (c.sched e t₀) (c.dom e t₀)) t)
  sites e x₀ t x :=
    joinSites (letSrcs t₀ thr c n e (letEnv e (c.sched e t₀) (c.dom e t₀)) t)
      x₀ x
  sched e t :=
    joinSched (letSrcs t₀ thr c n e (letEnv e (c.sched e t₀) (c.dom e t₀)) t)
  dom e t :=
    joinDom ct (letSrcs t₀ thr c n e (letEnv e (c.sched e t₀) (c.dom e t₀)) t)

variable [DecidableEq D] {p : Places Sch R D} {ct : D → D → Option D}

/-- **`let` has a completion signature for a tag exactly when it can complete
with that tag somewhere.** -/
theorem Beh.let_hasIff (t₀ : Tag) (thr : Bool) {c n : Beh Sch R D}
    (hc : c.HasIff) (hn : n.HasIff) : (Beh.let_ ct t₀ thr c n).HasIff := by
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
theorem Beh.let_okAt (t₀ : Tag) (thr : Bool) {c n : Beh Sch R D}
    {e : StartEnv Sch D} {x₀ : Site R} (hc : c.HasIff) (hn : n.HasIff)
    (okc : c.OKAt p ct e x₀)
    (okn : ∀ y, c.sites e x₀ t₀ y →
      n.OKAt p ct (letEnv e (c.sched e t₀) (c.dom e t₀)) y) :
    (Beh.let_ ct t₀ thr c n).OKAt p ct e x₀ :=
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
    (e.withSched s).TrueAt p ct dfl y := by
  rw [(okc.1 t₀ s hs).2 y hy]
  exact StartEnv.trueAt_withSched p ct dfl e s

/-- **`let` is sound when the predecessor has a completion scheduler for
*set-cpo*.** -/
theorem Beh.let_okAt_of_sched {dfl : Option D} (t₀ : Tag) (thr : Bool)
    {c n : Beh Sch R D} {e : StartEnv Sch D} {x₀ : Site R} {s : Sch}
    (hc : c.Sound p ct dfl) (hn : n.Sound p ct dfl)
    (he : e.TrueAt p ct dfl x₀) (hs : c.sched e t₀ = some s) :
    (Beh.let_ ct t₀ thr c n).OKAt p ct e x₀ := by
  refine Beh.let_okAt t₀ thr hc.1 hn.1 (hc.2 e x₀ he) fun y hy => ?_
  rw [hs]
  exact hn.2 _ y (letEnv_trueAt_of_sched dfl (hc.2 e x₀ he) hs hy)

omit [DecidableEq D] in
/-- **The environment is true**: always in cases 1 and 2, and in case 3 if
`get_domain` of an environment that says nothing is ill-formed. -/
theorem letEnv_trueAt {dfl : Option D} {c : Beh Sch R D}
    {e : StartEnv Sch D} {x₀ y : Site R} {t₀ : Tag}
    (okc : c.OKAt p ct e x₀) (hy : c.sites e x₀ t₀ y)
    (h : c.sched e t₀ = none → c.dom e t₀ = none → dfl = none) :
    (letEnv e (c.sched e t₀) (c.dom e t₀)).TrueAt p ct dfl y := by
  cases hs : c.sched e t₀ with
  | some s => exact letEnv_trueAt_of_sched dfl okc hs hy
  | none =>
    cases hd : c.dom e t₀ with
    | some d =>
      refine ⟨fun s h' => (by cases h'), fun d' h' => ?_⟩
      simp only [letEnv, StartEnv.getDomain] at h'
      cases h'
      exact (okc.2 t₀ d hd).2 y hy
    | none =>
      refine ⟨fun s h' => (by cases h'), fun d' h' => ?_⟩
      simp [letEnv, StartEnv.getDomain, h hs hd] at h'

/-- **`let` is sound**, if `get_domain` of an environment that says nothing
is ill-formed. -/
theorem Beh.let_sound (t₀ : Tag) (thr : Bool) {c n : Beh Sch R D}
    (hc : c.Sound p ct none) (hn : n.Sound p ct none) :
    (Beh.let_ ct t₀ thr c n).Sound p ct none :=
  ⟨Beh.let_hasIff t₀ thr hc.1 hn.1, fun e x₀ he =>
    Beh.let_okAt t₀ thr hc.1 hn.1 (hc.2 e x₀ he) fun y hy =>
      hn.2 _ y (letEnv_trueAt (hc.2 e x₀ he) hy fun _ _ => rfl)⟩

/-! ### `starts_on` -/

/-- `starts_on(sch, c)`, as `[exec.starts.on]` defines it:
`let_value(continues_on(just(), sch), [c] { return c; })`. -/
def Beh.startsOn (p : Places Sch R D) (ct : D → D → Option D)
    (dfl : Option D) (thr : Bool) (s : Sch) (c : Beh Sch R D) :
    Beh Sch R D :=
  Beh.let_ ct .value thr (Beh.continuesOn p (Beh.just p dfl .value) s) c

/-- **`starts_on` is sound.** Its predecessor always has a value completion
scheduler, so `let-env` is `SCHED-ENV(sch)`, which is true of where the
child is started. -/
theorem Beh.startsOn_sound {dfl : Option D} (thr : Bool) (s : Sch)
    {c : Beh Sch R D} (hc : c.Sound p ct dfl) :
    (Beh.startsOn p ct dfl thr s c).Sound p ct dfl := by
  have hp := Beh.continuesOn_sound p ct dfl (Beh.just p dfl .value) s
  refine ⟨Beh.let_hasIff _ thr hp.1 hc.1, fun e x₀ he => ?_⟩
  exact Beh.let_okAt_of_sched (s := s) .value thr hp hc he
    (by simp [Beh.continuesOn, schedCO, Beh.just])

end Let

/-! ### Example: case 2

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
def ex2 : Beh Bool Bool Unit :=
  Beh.let_ ct .error false (ex2Pred ct) (Beh.just twoPlaces dfl .stopped)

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

/-- `just_stopped()` is started on `a`, where the predecessor completed, and
the `let` sender completes with stopped there. -/
theorem ex2_site :
    (ex2 ct dfl).sites ex2Env (.on false) .stopped (.on true) :=
  ⟨_, .tail _ (.head _), .on true, ex2_pred_site ct, rfl, rfl⟩

/-- `just_stopped()` is not told on which scheduler it is started, so the
`let` sender advertises no stopped completion scheduler. -/
theorem ex2_sched : (ex2 ct dfl).sched ex2Env .stopped = none := rfl

/-- **What it advertises is true.** -/
theorem ex2_okAt : (ex2 ct dfl).OKAt twoPlaces ct ex2Env (.on false) := by
  have hp : (ex2Pred ct).Sound twoPlaces ct dfl :=
    Beh.then_sound true
      (Beh.then_sound true (Beh.schedule_sound twoPlaces ct dfl true))
  have hn := Beh.just_sound twoPlaces ct dfl .stopped
  have he : ex2Env.TrueAt twoPlaces ct dfl (.on false) :=
    StartEnv.trueAt_ofSched twoPlaces ct dfl false
  refine Beh.let_okAt .error false hp.1 hn.1 (hp.2 _ _ he) fun y hy => ?_
  refine hn.2 _ y (letEnv_trueAt (hp.2 _ _ he) hy fun _ h => ?_)
  have := ex2_pred_dom ct
  rw [h] at this
  cases this

end Ex2

/-! ### Example: case 3

`continues_on(just(), a)` with a scheduler that can fail and does not say
where its failures are delivered: the sender has neither a completion
scheduler nor a completion domain for its error completion. -/

section Ex3

variable (ct : Unit → Unit → Option Unit) (dfl : Option Unit)

/-- `continues_on(just(), a)`. -/
def ex3Pred : Beh Bool Bool Unit :=
  Beh.continuesOn failingPlaces (Beh.just failingPlaces dfl .value) true

/-- `let_error(ex3Pred, [](auto) { return just_stopped(); })`. -/
def ex3 : Beh Bool Bool Unit :=
  Beh.let_ ct .error false (ex3Pred dfl)
    (Beh.just failingPlaces dfl .stopped)

/-- Its error completion is on an agent that nothing names. -/
theorem ex3_pred_site :
    (ex3Pred dfl).sites ex2Env (.on false) .error .unspecified := by
  simp [ex3Pred, Beh.continuesOn, Beh.just, atCO, Has.any, failingPlaces]

/-- The `let` sender completes with stopped there. -/
theorem ex3_site :
    (ex3 ct dfl).sites ex2Env (.on false) .stopped .unspecified :=
  ⟨_, .tail _ (.head _), .unspecified, ex3_pred_site dfl, rfl, rfl⟩

/-- **When `get_domain` falls back to `default_domain`, what it advertises
is false.** `just_stopped()` is given an environment that says nothing, and
advertises `default_domain` for a completion on an agent whose domain is not
known. -/
theorem ex3_default_unsound :
    ¬ (ex3 ct (some ())).OKAt failingPlaces ct ex2Env (.on false) := by
  intro h
  obtain ⟨d, hd⟩ := Option.isSome_iff_exists.1
    (show ((ex3 ct (some ())).dom ex2Env .stopped).isSome = true from rfl)
  obtain ⟨r, hr, _⟩ := (h.2 .stopped d hd).2 _ (ex3_site ct _)
  cases hr

/-- With `get_domain` of such an environment ill-formed, it advertises no
stopped completion domain. -/
theorem ex3_dom : (ex3 ct none).dom ex2Env .stopped = none := rfl

end Ex3

end StdExec
