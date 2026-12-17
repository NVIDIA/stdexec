import StdExec.Bulk
import StdExec.Dispatch
import StdExec.On
import StdExec.Stop

/-!
# Schedulers and domains agree

`[exec.get.domain]`, `[exec.get.compl.domain]`, `[exec.snd.general]`/3-4.

Two properties, one of environments and one of sender attributes:

* **Environments.** If `get_start_scheduler(env)` is well-formed, so is
  `get_domain(env)`, and it is the domain of that scheduler
  (`StartEnv.Coherent`).
* **Attributes.** If `get_completion_scheduler<T>(get_env(sndr), env)` is
  well-formed, so is `get_completion_domain<T>(get_env(sndr), env)`, and it
  is the domain of that scheduler (`Beh.CoherentAt`).

"The domain of a scheduler" is the tag of its execution resource, exactly:
not a domain that merely covers it.

## Baseline

The draft as amended by the resolutions proposed in
cplusplus/sender-receiver#365, #377, #378, #379 and #380.

## Results

Every environment an adaptor makes is coherent:

* `StartEnv.coherent_ofSched`, `coherent_withSched`, `coherent_hide`,
  `coherent_letEnv`: `SCHED-ENV`, `HIDE-SCHED` and `let-env`, whatever
  environment they are made from.
* `coherent_unstoppable`, `coherent_stoppable`: replacing the stop token
  keeps it.

Every sender of the model has coherent attributes, in a coherent
environment and given that its children do:

* `Beh.just_coherentAt`, `Beh.task_coherentAt`: senders that complete where
  they are started report what their environment says, so they are coherent
  exactly because it is.
* `Beh.schedule_coherentAt`, `Beh.scheduleAt_coherentAt`,
  `Beh.schedStop_coherentAt`, `Beh.continuesOn_coherentAt`: unconditionally.
* `Beh.then_coherentAt`, `Beh.parBulk_coherentAt`: they report what their
  child does.
* `joinCoherent`: the rule of `[exec.snd.general]`/3-4, as the model joins
  several sources of one completion. A completion scheduler comes from
  exactly one source, and then the completion domain is that source's.
* `Beh.let_coherentAt`, `Beh.upon_coherentAt`, `Beh.transfer_coherentAt`,
  `Beh.affine_coherentAt`, `Beh.whenAll_coherentAt`: by that rule.
* `Beh.startsOn_coherent`, `Beh.on1_coherent`, `Beh.on2_coherent`: `Coherent`
  for every coherent environment.

## What the draft leaves open

* `exGeneral_true`, `exGeneral_incoherent`: an environment can be true and
  not coherent. `get_domain(env)` asks `env` first and falls back to the
  start scheduler only if it does not answer (`[exec.get.domain]`/2), so an
  environment that answers both, with a domain that covers the scheduler's
  without being it, meets `[exec.get.start.scheduler]`/4. `write_env` with
  a `get_domain` property over an environment that has a start scheduler
  makes one.
* `exGeneral_just`: a sender that completes where it is started then has
  attributes that are true and not coherent.

Nothing in the draft requires either property. The standard environments
and senders have them because each is built to.
-/

namespace StdExec

section Coherent

variable {Sch R D : Type}

/-- If the environment names a start scheduler, `get_domain(env)` is that
scheduler's domain. -/
def StartEnv.Coherent (p : Places Sch R D) (e : StartEnv Sch D) : Prop :=
  ∀ s, e.start = some s → e.dom = none ∨ e.dom = some (.tag (p.dom s))

/-- That is what it says about `get_domain(env)`, whatever the default. -/
theorem StartEnv.Coherent.getDomain {p : Places Sch R D}
    {e : StartEnv Sch D} (h : e.Coherent p) (dfl : Option D) {s : Sch}
    (hs : e.start = some s) : e.getDomain p dfl = some (.tag (p.dom s)) := by
  rcases h s hs with hd | hd <;> simp [StartEnv.getDomain, hd, hs]

theorem StartEnv.coherent_ofSched (p : Places Sch R D) (s : Sch)
    (st : Bool) : (StartEnv.ofSched s st : StartEnv Sch D).Coherent p :=
  fun _ _ => .inl rfl

theorem StartEnv.coherent_withSched (p : Places Sch R D)
    (e : StartEnv Sch D) (s : Sch) : (e.withSched s).Coherent p :=
  fun _ _ => .inl rfl

theorem StartEnv.coherent_hide (p : Places Sch R D) (e : StartEnv Sch D) :
    e.hide.Coherent p :=
  fun _ h => (by cases h)

/-- **`let-env` is coherent**, whatever it is made from. -/
theorem StartEnv.coherent_letEnv (p : Places Sch R D) (e : StartEnv Sch D)
    (cs : Option Sch) (cd : Option (Dom D)) : (letEnv e cs cd).Coherent p := by
  cases cs with
  | some s => exact StartEnv.coherent_withSched p e s
  | none => exact fun _ h => (by cases h)

theorem StartEnv.coherent_unstoppable {p : Places Sch R D}
    {e : StartEnv Sch D} (h : e.Coherent p) : e.unstoppable.Coherent p :=
  h

theorem StartEnv.coherent_stoppable {p : Places Sch R D}
    {e : StartEnv Sch D} (h : e.Coherent p) : e.stoppable.Coherent p :=
  h

/-- Connected in this environment, the sender's completion domain for a tag
is the domain of its completion scheduler for that tag, if it has one. -/
def Beh.CoherentAt (p : Places Sch R D) (b : Beh Sch R D)
    (e : StartEnv Sch D) : Prop :=
  ∀ t s, b.sched e t = some s → b.dom e t = some (.tag (p.dom s))

/-- In every coherent environment. -/
def Beh.Coherent (p : Places Sch R D) (b : Beh Sch R D) : Prop :=
  ∀ e, e.Coherent p → b.CoherentAt p e

/-! ### Senders -/

/-- `just` reports what its environment says. -/
theorem Beh.just_coherentAt (p : Places Sch R D) (dfl : Option D) (t' : Tag)
    {e : StartEnv Sch D} (he : e.Coherent p) :
    (Beh.just p dfl t').CoherentAt p e := by
  intro t s hk
  simp only [Beh.just] at hk ⊢
  split at hk
  · rename_i ht
    simp only [ht, ite_true]
    exact he.getDomain dfl hk
  · cases hk

theorem Beh.schedule_coherentAt (p : Places Sch R D) (s : Sch)
    (e : StartEnv Sch D) : (Beh.schedule p s).CoherentAt p e := by
  intro t s' hk
  cases t <;> simp only [Beh.schedule, schedOfSched] at hk
  · cases hk
    rfl
  · cases hk
  · cases hk

theorem Beh.scheduleAt_coherentAt (p : Places Sch R D) (s : Sch)
    (u : Site R) (du : Option (Dom D)) (e : StartEnv Sch D) :
    (Beh.scheduleAt p s u du).CoherentAt p e := by
  intro t s' hk
  cases t <;> simp only [Beh.scheduleAt, schedOfSched] at hk
  · cases hk
    rfl
  · cases hk
  · cases hk

theorem Beh.schedStop_coherentAt (p : Places Sch R D) (s : Sch)
    (stp : Bool → Bool) (u : Site R) (e : StartEnv Sch D) :
    (Beh.schedStop p s stp u).CoherentAt p e := by
  intro t s' hk
  cases t <;> simp only [Beh.schedStop, schedOfSched] at hk
  · cases hk
    rfl
  · cases hk
  · cases hk

theorem Beh.continuesOn_coherentAt (p : Places Sch R D) (c : Beh Sch R D)
    (s : Sch) (e : StartEnv Sch D) :
    (Beh.continuesOn p c s).CoherentAt p e := by
  intro t s' hk
  cases t <;> simp only [Beh.continuesOn, schedCO, domCO] at hk ⊢ <;>
    split at hk <;> first
      | (rename_i hh; cases hk; simp only [hh, ite_true])
      | cases hk

theorem Beh.then_coherentAt [DecidableEq D] (p : Places Sch R D)
    (ct : D → D → Option D) (thr : Bool) {c : Beh Sch R D}
    {e : StartEnv Sch D} (hc : c.CoherentAt p e) :
    (Beh.then_ ct thr c).CoherentAt p e := by
  intro t s hk
  cases t
  · exact hc .value s hk
  · simp only [Beh.then_, schedThen, domThen] at hk ⊢
    cases thr <;> cases he : c.has e .error <;> simp only [he] at hk ⊢
    · exact hc .error s hk
    · exact hc .error s hk
    · exact hc .value s hk
    · cases hk
  · exact hc .stopped s hk

/-- The replacement for `bulk_chunked` reports what its child does. -/
theorem Beh.parBulk_coherentAt (p : Places Sch R D) {c : Beh Sch R D}
    (s : Sch) {e : StartEnv Sch D} (hc : c.CoherentAt p e) :
    (Beh.parBulk p c s).CoherentAt p e :=
  hc

theorem Beh.unstoppable_coherent {p : Places Sch R D} {c : Beh Sch R D}
    (hc : c.Coherent p) : c.unstoppable.Coherent p :=
  fun e he => hc e.unstoppable (StartEnv.coherent_unstoppable he)

theorem Beh.stoppable_coherent {p : Places Sch R D} {c : Beh Sch R D}
    (hc : c.Coherent p) : c.stoppable.Coherent p :=
  fun e he => hc e.stoppable (StartEnv.coherent_stoppable he)

/-! ### The join of several sources -/

/-- A source's domain is the domain of its scheduler, if it has one. -/
def Src.Coherent (p : Places Sch R D) (s : Src Sch R D) : Prop :=
  ∀ sc, s.sched = some sc → s.dom = some (.tag (p.dom sc))

/-- **A completion scheduler comes from exactly one source, and then the
completion domain is that source's.** -/
theorem joinCoherent [DecidableEq D] {p : Places Sch R D}
    (ct : D → D → Option D) {l : List (Src Sch R D)}
    (h : ∀ s, s ∈ l → s.Coherent p) {sc : Sch} (hk : joinSched l = some sc) :
    joinDom ct l = some (.tag (p.dom sc)) := by
  simp only [joinSched] at hk
  split at hk
  · rename_i src heq
    have hm : src ∈ l := by
      have : src ∈ l.filter (·.live) := by simp [heq]
      exact (List.mem_filter.1 this).1
    have hd := h src hm sc hk
    simp [joinDom, heq, hd, commonDomainFlat, Dom.commonType]
  · cases hk

theorem Beh.let_coherentAt [DecidableEq D] (p : Places Sch R D)
    (ct : D → D → Option D) (t₀ : Tag) (thr : Bool) {c n : Beh Sch R D}
    {e : StartEnv Sch D} (hc : c.CoherentAt p e) (hn : n.Coherent p) :
    (Beh.let_ ct t₀ thr c n).CoherentAt p e := by
  intro t s hk
  refine joinCoherent ct (fun src hsrc => ?_) hk
  simp only [letSrcs, List.mem_cons, List.not_mem_nil, or_false] at hsrc
  rcases hsrc with rfl | rfl | rfl
  · exact hc t
  · exact hn _ (StartEnv.coherent_letEnv p e _ _) t
  · exact hc t₀

theorem Beh.upon_coherentAt [DecidableEq D] (p : Places Sch R D)
    (ct : D → D → Option D) (t₀ : Tag) (thr : Bool) {c : Beh Sch R D}
    {e : StartEnv Sch D} (hc : c.CoherentAt p e) :
    (Beh.upon ct t₀ thr c).CoherentAt p e := by
  intro t s hk
  refine joinCoherent ct (fun src hsrc => ?_) hk
  simp only [uponSrcs, List.mem_cons, List.not_mem_nil, or_false] at hsrc
  rcases hsrc with rfl | rfl | rfl
  · exact hc t
  · exact hc t₀
  · exact hc t₀

theorem Beh.transfer_coherentAt [DecidableEq D] (p : Places Sch R D)
    (ct : D → D → Option D) {c ss : Beh Sch R D} {e : StartEnv Sch D}
    (hs : ss.Coherent p) : (Beh.transfer ct c ss).CoherentAt p e := by
  intro t s hk
  refine joinCoherent ct (fun src hsrc => ?_) hk
  simp only [transferSrcs, List.mem_cons, List.not_mem_nil, or_false] at hsrc
  rcases hsrc with rfl | rfl
  · exact hs _ (StartEnv.coherent_hide p e) .value
  · exact hs _ (StartEnv.coherent_hide p e) t

theorem Beh.affine_coherentAt [DecidableEq D] (p : Places Sch R D)
    (ct : D → D → Option D) {c : Beh Sch R D} {ss : Sch → Beh Sch R D}
    {e : StartEnv Sch D} (hs : ∀ s, (ss s).Coherent p) :
    (Beh.affine ct c ss).CoherentAt p e := by
  intro t s hk
  cases he : e.start with
  | none => simp [Beh.affine, he] at hk
  | some s' =>
    simp only [Beh.affine, he] at hk ⊢
    exact Beh.transfer_coherentAt p ct (Beh.unstoppable_coherent (hs s')) t s hk

theorem Beh.whenAll_coherentAt [DecidableEq D] (p : Places Sch R D)
    (ct : D → D → Option D) (f : Feeds) (thr : Bool)
    {cs : List (Beh Sch R D)} {e : StartEnv Sch D}
    (hc : ∀ c, c ∈ cs → c.CoherentAt p e) :
    (Beh.whenAll ct f thr cs).CoherentAt p e := by
  intro t s hk
  simp only [Beh.whenAll] at hk ⊢
  split at hk
  · rename_i hh
    simp only [hh, ite_true]
    refine joinCoherent ct (fun src hsrc => ?_) hk
    simp only [whenAllSrcs, List.mem_flatMap, List.mem_map] at hsrc
    obtain ⟨c, hcm, t', _, rfl⟩ := hsrc
    exact hc c hcm t'
  · cases hk

/-- A task reports what its environment says. -/
theorem Beh.task_coherentAt (p : Places Sch R D) (dfl : Option D)
    (own : Option Sch) (awaits : List (Beh Sch R D)) {e : StartEnv Sch D}
    (he : e.Coherent p) : (Beh.task p dfl own awaits).CoherentAt p e := by
  intro t s hk
  cases own with
  | some _ => simp [Beh.task] at hk
  | none =>
    cases hst : e.start with
    | none => simp [Beh.task, hst] at hk
    | some s' =>
      simp only [Beh.task, hst, Option.some.injEq] at hk ⊢
      subst hk
      exact he.getDomain dfl hst

/-! ### `starts_on` and `on` -/

theorem Beh.just_coherent (p : Places Sch R D) (dfl : Option D) (t' : Tag) :
    (Beh.just p dfl t').Coherent p :=
  fun _ he => Beh.just_coherentAt p dfl t' he

theorem Beh.startsOn_coherent [DecidableEq D] (p : Places Sch R D)
    (ct : D → D → Option D) (dfl : Option D) (thr : Bool) (s : Sch)
    {c : Beh Sch R D} (hc : c.Coherent p) :
    (Beh.startsOn p ct dfl thr s c).Coherent p :=
  fun e _ => Beh.let_coherentAt p ct .value thr
    (Beh.continuesOn_coherentAt p _ s e) hc

theorem Beh.withSched_coherentAt (p : Places Sch R D)
    {o : StartEnv Sch D → Option Sch} {f : Sch → Beh Sch R D}
    {e : StartEnv Sch D} (h : ∀ s, (f s).CoherentAt p e) :
    (Beh.withSched o f).CoherentAt p e := by
  intro t s hk
  show (Beh.pick o f e).dom e t = _
  have hk' : (Beh.pick o f e).sched e t = some s := hk
  rcases ho : o e with _ | s'
  · simp [Beh.pick, ho, Beh.nothing] at hk'
  · simp only [Beh.pick, ho] at hk' ⊢
    exact h s' t s hk'

theorem Beh.on1_coherent [DecidableEq D] (p : Places Sch R D)
    (ct : D → D → Option D) (dfl : Option D) (thr : Bool) (s : Sch)
    (c : Beh Sch R D) : (Beh.on1 p ct dfl thr s c).Coherent p :=
  fun e _ => Beh.withSched_coherentAt p fun o =>
    Beh.continuesOn_coherentAt p _ o e

theorem Beh.on2_coherent (p : Places Sch R D) (c : Beh Sch R D) (s : Sch)
    (k : Beh Sch R D → Beh Sch R D) : (Beh.on2 p c s k).Coherent p :=
  fun e _ => Beh.withSched_coherentAt p fun o =>
    Beh.continuesOn_coherentAt p _ o e

end Coherent

/-! ### Example: an environment that is true and not coherent

The places of `Dispatch.lean`'s examples: two schedulers `false` and `true`,
each with its own resource and its own domain tag, and no conversions
between the tags. -/

section Examples

variable (dfl : Option Bool)

/-- An environment that names the scheduler `false` as its start scheduler
and answers `get_domain` itself, with an indeterminate domain over both
tags. -/
def exGeneral : StartEnv Bool Bool :=
  ⟨some false, some (.indet [false, true]), true⟩

/-- **It is true of an operation started on that scheduler.** -/
theorem exGeneral_true :
    exGeneral.TrueAt domPlaces discreteCt dfl (.on false) := by
  refine ⟨fun s h => ?_, fun d h => ?_⟩
  · cases h
    rfl
  · simp only [exGeneral, StartEnv.getDomain] at h
    cases h
    exact ⟨false, rfl, Dom.Covers.of_mem discreteCt (by simp [domPlaces])⟩

/-- **It is not coherent.** -/
theorem exGeneral_incoherent : ¬ exGeneral.Coherent domPlaces := by
  intro h
  rcases h false rfl with h | h <;> cases h

/-- **`just()`, connected there, has attributes that are true and not
coherent.** -/
theorem exGeneral_just :
    (Beh.just domPlaces dfl .value).OKAt domPlaces discreteCt exGeneral
        (.on false) ∧
      ¬ (Beh.just domPlaces dfl .value).CoherentAt domPlaces exGeneral := by
  refine ⟨(Beh.just_sound domPlaces discreteCt dfl .value).2 _ _
    (exGeneral_true dfl), fun h => ?_⟩
  have := h .value false rfl
  simp [Beh.just, exGeneral, StartEnv.getDomain] at this

end Examples

end StdExec
