import StdExec.Affine
import StdExec.WhenAll

/-!
# Stop tokens, *infallible-scheduler*, and `affine`

`[exec.sched]`/8, `[exec.unstoppable]`, `[exec.affine]`, `[task.state]`/7,
`[task.promise]`/12.

An environment says whether stop can be requested: whether the type of
`get_stop_token(env)` models `unstoppable_token` (`StartEnv.stop`). A sender
does not choose that; an adaptor chooses it for its children, through the
environment of the receiver it connects them to. Every environment an
adaptor makes is derived from the one it is given (`StartEnv.withSched`,
`StartEnv.hide`, `letEnv`, `StartEnv.unstoppable`), so the stop token is
forwarded unless the adaptor replaces it.

This module uses that to state *infallible-scheduler* as the draft writes
it and to compare it with what `affine` needs.

The concurrent side of stop tokens, the stop source and its callbacks, is
in `formal/tla/`.

## Baseline

The draft as amended by the resolutions proposed in
cplusplus/sender-receiver#365, #369 and #378. The results marked *proposed*
take the test of #385 in place of *infallible-scheduler* in
`[exec.affine]`/7.

## The model

`Beh.schedStop` is a schedule-sender that completes with a value on its
scheduler's resource and, if it has a stopped completion, with stopped on a
given site. Whether it has one may depend on the stop token. Two schedulers
are built from it:

* `runLoopLike`: a stopped completion only when stop can be requested,
  delivered on the scheduler's own resource. `run_loop` and
  `task_scheduler` are specified this way.
* `alwaysStops`: a stopped completion whatever the stop token, delivered on
  an agent that nothing names. A scheduler whose context can shut down is
  the example.

`InfallibleScheduler ss st` is *infallible-scheduler*`<Sch, Env>` for the
environments in which stop can (`st = true`) or cannot be requested: no
error completion, and a stopped completion only if stop can be requested.
`OnlyValue` is the proposed test, applied to `unstoppable(schedule(sch))`:
no completion but a value.

## Results

* `infallible_of_onlyValue`: *proposed.* A schedule-sender that passes the
  test is infallible in the sense `affine` needs.
* `Beh.affine_home_of_test`, `Beh.task_home_of_test`: *proposed.* With the
  test, `affine` completes on its start scheduler and a task never leaves
  the site it is started on, whatever the stop token.
* `concept_of_test`: the test implies the concept for an environment that
  cannot be stopped.
* `test_of_concept_drops`: for a scheduler that drops its stopped
  completion when stop cannot be requested, the concept implies the test.
  So the two agree on `run_loop` and `task_scheduler`
  (`runLoopLike_concept`, `runLoopLike_test`).
* `alwaysStops_concept`, `alwaysStops_not_test`: they differ on a scheduler
  that can always stop. The concept accepts it for an environment that can
  be stopped; the test rejects it.
* `exAffineStop_away`: and accepting it is wrong: `affine` then completes
  with stopped away from the start scheduler.
* `exTaskStop_away`: **in a task the concept always accepts it.** The
  promise's environment can always be stopped: its `get_stop_token` returns
  a token of `stop_source_type` (`[task.state]`/7), `inplace_stop_token` by
  default, whatever the task's receiver has. So even a task whose own
  receiver cannot be stopped completes with stopped away from its
  scheduler.
* `exTransfer_stopped`: the stop token reaches the schedule operation of
  `continues_on`. `continues_on(just(), sch)` over a `run_loop`-like
  scheduler has a stopped completion exactly when its receiver can be
  stopped.
* `Beh.stoppable`, `Beh.stoppable_sound`: a child of an adaptor that has
  its own stop source, as `when_all` does, sees a stop token that can be
  stopped. What a sound sender advertises stays true.
* `exWhenAll_stopped`: so `when_all(schedule(sch))` over a `run_loop`-like
  scheduler has a stopped completion even when its own receiver cannot be
  stopped.

## Not modeled

Whether stop *is* requested; `stop_possible()` at run time; the type of the
stop token beyond whether it can be stopped; a `stop_source_type` whose
token models `unstoppable_token`.
-/

namespace StdExec

section Stop

variable {Sch R D : Type}

/-- `c`, connected to a receiver whose stop token can be stopped whatever
the outer one says: a child of an adaptor that has its own stop source. -/
def Beh.stoppable (c : Beh Sch R D) : Beh Sch R D where
  has e := c.has e.stoppable
  sites e := c.sites e.stoppable
  sched e := c.sched e.stoppable
  dom e := c.dom e.stoppable

/-- **What a sound sender advertises stays true.** -/
theorem Beh.stoppable_sound {p : Places Sch R D} {ct : D → D → Option D}
    {dfl : Option D} {c : Beh Sch R D} (h : c.Sound p ct dfl) :
    c.stoppable.Sound p ct dfl :=
  ⟨fun e x₀ t => h.1 e.stoppable x₀ t,
    fun e x₀ he => h.2 e.stoppable x₀ (StartEnv.trueAt_stoppable he)⟩

/-- Likewise for `unstoppable(c)`. -/
theorem Beh.unstoppable_sound {p : Places Sch R D} {ct : D → D → Option D}
    {dfl : Option D} {c : Beh Sch R D} (h : c.Sound p ct dfl) :
    c.unstoppable.Sound p ct dfl :=
  ⟨fun e x₀ t => h.1 e.unstoppable x₀ t,
    fun e x₀ he => h.2 e.unstoppable x₀ (StartEnv.trueAt_unstoppable he)⟩

/-- A schedule-sender for `s`: a value on `s`'s resource and, if `stp` of
whether stop can be requested, stopped on the site `u`. -/
def Beh.schedStop (p : Places Sch R D) (s : Sch) (stp : Bool → Bool)
    (u : Site R) : Beh Sch R D where
  has e t :=
    match t with
    | .value => true
    | .error => false
    | .stopped => stp e.stop
  sites e _ t x :=
    match t with
    | .value => x = .on (p.resource s)
    | .error => False
    | .stopped => stp e.stop = true ∧ x = u
  sched _ := schedOfSched s
  dom _ := domOfSched (p.dom s)

theorem Beh.schedStop_hasIff (p : Places Sch R D) (s : Sch)
    (stp : Bool → Bool) (u : Site R) : (Beh.schedStop p s stp u).HasIff := by
  intro e x₀ t
  cases t <;> simp [Beh.schedStop]

/-- *infallible-scheduler*`<Sch, Env>` (`[exec.sched]`/8), for `ss` the
sender `schedule(sch)` and every `Env` in which stop can (`st`) or cannot be
requested. -/
def InfallibleScheduler (ss : Beh Sch R D) (st : Bool) : Prop :=
  ∀ e, e.stop = st →
    ss.has e .value = true ∧ ss.has e .error = false ∧
      (ss.has e .stopped = true → st = true)

/-- The sender has no completion signature but `set_value_t()`. The test
proposed in cplusplus/sender-receiver#385 is this, of
`unstoppable(schedule(sch))`. -/
def OnlyValue (b : Beh Sch R D) : Prop :=
  ∀ e, b.has e .value = true ∧ b.has e .error = false ∧
    b.has e .stopped = false

/-- **A schedule-sender that passes the test completes only with a value,
on its scheduler's resource.** -/
theorem infallible_of_onlyValue {p : Places Sch R D} {b : Beh Sch R D}
    {s : Sch} (hi : b.HasIff)
    (hv : ∀ e y x, b.sites e y .value x → x = .on (p.resource s))
    (ho : OnlyValue b) : Infallible p b s := by
  intro e y t x h
  have ht : b.has e t = true := (hi e y t).2 ⟨x, h⟩
  cases t with
  | value => exact ⟨rfl, hv e y x h⟩
  | error =>
    rw [(ho e).2.1] at ht
    cases ht
  | stopped =>
    rw [(ho e).2.2] at ht
    cases ht

/-- The test implies the concept for an environment that cannot be
stopped. -/
theorem concept_of_test {ss : Beh Sch R D} (ho : OnlyValue ss.unstoppable) :
    InfallibleScheduler ss false := by
  intro e he
  obtain ⟨start, dom, stop⟩ := e
  cases he
  have h3 : ss.has ⟨start, dom, false⟩ .stopped = false :=
    (ho ⟨start, dom, false⟩).2.2
  exact ⟨(ho ⟨start, dom, false⟩).1, (ho ⟨start, dom, false⟩).2.1, fun h => by
    rw [h3] at h
    cases h⟩

/-- The schedule-sender drops its stopped completion when stop cannot be
requested, and nothing else about its signatures depends on the token. -/
def Drops (ss : Beh Sch R D) : Prop :=
  ∀ e, ss.has e.unstoppable .stopped = false ∧
    ss.has e .value = ss.has e.unstoppable .value ∧
    ss.has e .error = ss.has e.unstoppable .error

/-- **For such a scheduler the concept implies the test.** -/
theorem test_of_concept_drops {ss : Beh Sch R D} {st : Bool}
    (hd : Drops ss) (hc : InfallibleScheduler ss st) :
    OnlyValue ss.unstoppable := by
  intro e
  have hd' := hd ⟨e.start, e.dom, st⟩
  have hc' := hc ⟨e.start, e.dom, st⟩ rfl
  refine ⟨?_, ?_, (hd e).1⟩
  · exact hd'.2.1 ▸ hc'.1
  · exact hd'.2.2 ▸ hc'.2.1

/-- **With the proposed test, `affine` completes on its start scheduler,
whatever the stop token.** -/
theorem Beh.affine_home_of_test [DecidableEq D] {p : Places Sch R D}
    {ct : D → D → Option D} {c : Beh Sch R D} {ss : Sch → Beh Sch R D}
    {e : StartEnv Sch D} {s : Sch} (he : e.start = some s)
    (hi : (ss s).HasIff)
    (hv : ∀ e y x, (ss s).sites e y .value x → x = .on (p.resource s))
    (ho : OnlyValue (ss s).unstoppable) {x₀ x : Site R} {t : Tag}
    (h : (Beh.affine ct c ss).sites e x₀ t x) : x = .on (p.resource s) :=
  Beh.affine_home he
    (infallible_of_onlyValue (Beh.unstoppable_hasIff hi)
      (fun e y x h => hv e.unstoppable y x h) ho) h

/-- **With the proposed test, a task that awaits through `affine` completes
on the site it is started on, whatever the stop token.** -/
theorem Beh.task_home_of_test [DecidableEq D] {p : Places Sch R D}
    {ct : D → D → Option D} {dfl : Option D} {cs : List (Beh Sch R D)}
    {ss : Sch → Beh Sch R D} {e : StartEnv Sch D} {x₀ x : Site R} {t : Tag}
    (hi : ∀ s, (ss s).HasIff)
    (hv : ∀ s e y x, (ss s).sites e y .value x → x = .on (p.resource s))
    (ho : ∀ s, OnlyValue (ss s).unstoppable) (he : e.TrueAt p ct dfl x₀)
    (h : (Beh.task p dfl none
      (cs.map fun c => Beh.affine ct c ss)).sites e x₀ t x) : x = x₀ := by
  refine Beh.task_home (ct := ct) (dfl := dfl) (fun s c hc => ?_) he h
  simp only [List.mem_map] at hc
  obtain ⟨c', _, rfl⟩ := hc
  exact Beh.affine_affineAt rfl
    (infallible_of_onlyValue (Beh.unstoppable_hasIff (hi s))
      (fun e y x h => hv s e.unstoppable y x h) (ho s))

end Stop

/-! ### Examples

Two schedulers, `o` (`false`) and `a` (`true`), each with its own resource.
-/

section Examples

variable (ct : Unit → Unit → Option Unit) (dfl : Option Unit)

/-- A scheduler specified as `run_loop`'s and `task_scheduler` are. -/
def runLoopLike (s : Bool) : Beh Bool Bool Unit :=
  Beh.schedStop twoPlaces s id (.on s)

/-- A scheduler whose schedule-sender can complete with stopped whatever
the stop token, on an agent that nothing names. -/
def alwaysStops (s : Bool) : Beh Bool Bool Unit :=
  Beh.schedStop twoPlaces s (fun _ => true) .unspecified

/-- The concept accepts the first, in either kind of environment. -/
theorem runLoopLike_concept (s st : Bool) :
    InfallibleScheduler (runLoopLike s) st :=
  fun _ he => ⟨rfl, rfl, fun h => he ▸ h⟩

/-- So does the test. -/
theorem runLoopLike_test (s : Bool) : OnlyValue (runLoopLike s).unstoppable :=
  fun _ => ⟨rfl, rfl, rfl⟩

/-- **The concept accepts the second for an environment that can be
stopped.** -/
theorem alwaysStops_concept (s : Bool) :
    InfallibleScheduler (alwaysStops s) true :=
  fun _ _ => ⟨rfl, rfl, fun _ => rfl⟩

/-- **The test rejects it.** -/
theorem alwaysStops_not_test (s : Bool) :
    ¬ OnlyValue (alwaysStops s).unstoppable := by
  intro h
  have := (h (.ofSched false)).2.2
  simp [alwaysStops, Beh.unstoppable, Beh.schedStop] at this

/-- `affine(just())` over that scheduler. -/
def exAffineStop : Beh Bool Bool Unit :=
  Beh.affine ct (Beh.just twoPlaces dfl .value) alwaysStops

/-- **Accepted, it completes with stopped away from the start scheduler.** -/
theorem exAffineStop_away :
    (exAffineStop ct dfl).sites (.ofSched false) (.on false) .stopped
      .unspecified := by
  simp only [exAffineStop, Beh.affine, Beh.unstoppable, StartEnv.ofSched,
    Beh.transfer, joinSites, transferSrcs, List.mem_cons, List.not_mem_nil,
    or_false]
  exact ⟨_, .inr rfl, by decide, .value, .on false, ⟨rfl, rfl⟩, rfl, rfl⟩

/-- A task that awaits it. -/
def exTaskStop : Beh Bool Bool Unit :=
  Beh.task twoPlaces dfl none [exAffineStop ct dfl]

/-- **A task whose own receiver cannot be stopped still completes with
stopped away from its scheduler.** -/
theorem exTaskStop_away :
    (exTaskStop ct dfl).sites (.ofSched false false) (.on false) .stopped
      .unspecified :=
  ⟨false, rfl, .step .start (List.Mem.head _) (exAffineStop_away ct dfl)⟩

/-- **The stop token reaches the schedule operation of `continues_on`.**
`continues_on(just(), a)` over a `run_loop`-like scheduler has a stopped
completion exactly when its receiver can be stopped. -/
theorem exTransfer_stopped (e : StartEnv Bool Unit) :
    (Beh.transfer ct (Beh.just twoPlaces dfl .value)
      (runLoopLike true)).has e .stopped = e.stop := by
  simp [Beh.transfer, joinHas, transferSrcs, Beh.just, runLoopLike,
    Beh.schedStop, StartEnv.hide, Has.any]

/-- **`when_all` over a `run_loop`-like scheduler has a stopped completion
even when its own receiver cannot be stopped.** -/
theorem exWhenAll_stopped (e : StartEnv Bool Unit) :
    (Beh.whenAll ct feeds false [(runLoopLike true).stoppable]).has e
      .stopped = true := by
  simp [Beh.whenAll, whenAllHas, Beh.stoppable, runLoopLike, Beh.schedStop,
    StartEnv.stoppable]

end Examples

end StdExec
