import StdExec.Transfer

/-!
# `affine`, and the scheduler affinity of `task`

`[exec.affine]`, `[task.state]`, `[task.promise]`.

`affine(sndr)` completes on the scheduler its operation is started on. A
`task` passes every sender it awaits through `affine`, so that the coroutine
body always resumes on the task's scheduler. This module states that claim
and says what it rests on.

## Baseline

The draft as amended by the resolutions proposed in
cplusplus/sender-receiver#365 and #378: a sender that completes where it is
started reports its start scheduler, and the environment a sender is given is
true of where it is started.

## `affine`

`[exec.affine]`/5 lowers `affine(sndr)` to one of two senders:

* `sndr.affine()`, if `sndr` has that member. The result must meet the
  requirements of `affine` (`[exec.snd.expos]`). `just` is the example: it
  is its own result.
* `continues_on(sndr, UNSTOPPABLE-SCHEDULER(get_start_scheduler(env)))`.
  `Beh.affine` is this sender, for `ss s` the sender `schedule(s)`, which
  it connects through `unstoppable` (`Beh.unstoppable`). Without a start
  scheduler it is ill-formed.

`Infallible` says a schedule-sender completes only with a value, on its
scheduler's resource. `affine` needs it of `unstoppable(schedule(s))`.
`[exec.affine]`/7 asks for it through *infallible-scheduler*, which
`Stop.lean` states and compares with this.

## `task`

`Beh.task own awaits` is a task whose body awaits the senders in `awaits`,
any number of times and in any order. `SCHED` (`[task.state]`/4) is the
start scheduler of the receiver's environment (`own = none`), or a scheduler
that the task constructs without it (`own = some s`), which the draft allows
when `start_scheduler_type` cannot be made from the environment's.

`Reach` is the set of sites the body can be running on: the site the task is
started on, and every site an awaited sender completes on. Each awaited
sender is given the promise's environment, which names `SCHED` as the start
scheduler and has a stop token that can be stopped (`[task.promise]`/12,
`[task.state]`/7). The task completes its receiver from the
body, so it completes on a site in `Reach`.

## Results

* `Beh.affine_home`: with an infallible schedule-sender, every completion of
  `affine(sndr)` is on the resource of the start scheduler its environment
  names. This does not need the environment to be true.
* `Beh.affine_affineAt`, `Beh.just_affineAt`: started on that resource, both
  forms complete where they are started. For `just` that is all there is:
  `just().affine()` meets the requirements of `affine` only when its
  environment is true.
* `Beh.affine_okAt`: what `affine(sndr)` advertises is true.
* `Reach.home`, `Beh.task_home`: **affinity.** If the task takes `SCHED`
  from a true environment and every awaited sender completes where it is
  started, the body never leaves the site the task is started on, and the
  task completes there.
* `Beh.task_sound`: such a task completes where it is started, so by
  `[exec.snd.general]`/3-4 it reports its start scheduler and `get_domain` of
  its environment, and that is true.
* `exTask_home`: `co_await schedule(a)` in a task started on `o`.

## What it rests on

* `exStop_away`: the schedule-sender of the start scheduler must be
  infallible when it is connected to a receiver that cannot be stopped,
  which is how `affine` uses it. *infallible-scheduler*`<Sch, Env>` tests
  `schedule(sch)` in `Env`. A scheduler whose schedule-sender has a stopped
  completion whatever the stop token satisfies the concept for an `Env`
  that can be stopped, and then `affine` can complete away from the start
  scheduler. Filed as cplusplus/sender-receiver#385.
* `exOwn_env_false`, `exOwn_unsound`: when the task constructs `SCHED`
  without the receiver's start scheduler, the body starts on the site the
  task is started on, and the promise's environment names `SCHED`. Until
  the first sender that completes elsewhere, the awaited senders are given
  an environment that is false, and `just()` reports a completion scheduler
  it does not complete on. Filed as cplusplus/sender-receiver#386.

## Not modeled

A task whose `start_scheduler_type` is `inline_scheduler`, which awaits
without `affine`;
allocators; the dispatch of `affine`.
-/

namespace StdExec

section Affine

variable {Sch R D : Type}

/-- A schedule-sender for `s` that completes only with a value, on `s`'s
resource. -/
def Infallible (p : Places Sch R D) (ss : Beh Sch R D) (s : Sch) : Prop :=
  ∀ e y t x, ss.sites e y t x → t = .value ∧ x = .on (p.resource s)

/-- The sender completes where it is started. -/
def Beh.AffineAt (c : Beh Sch R D) (e : StartEnv Sch D) (y : Site R) : Prop :=
  ∀ t x, c.sites e y t x → x = y

/-- `unstoppable(c)`: `c`, connected to a receiver whose environment is the
outer one with `never_stop_token`. -/
def Beh.unstoppable (c : Beh Sch R D) : Beh Sch R D where
  has e := c.has e.unstoppable
  sites e := c.sites e.unstoppable
  sched e := c.sched e.unstoppable
  dom e := c.dom e.unstoppable

theorem Beh.unstoppable_hasIff {c : Beh Sch R D} (hc : c.HasIff) :
    c.unstoppable.HasIff :=
  fun e x₀ t => hc e.unstoppable x₀ t

/-- `affine(c)`, lowered to
`continues_on(c, UNSTOPPABLE-SCHEDULER(get_start_scheduler(env)))`. `ss s`
is `schedule(s)`. -/
def Beh.affine [DecidableEq D] (ct : D → D → Option D) (c : Beh Sch R D)
    (ss : Sch → Beh Sch R D) : Beh Sch R D where
  has e :=
    match e.start with
    | some s => (Beh.transfer ct c (ss s).unstoppable).has e
    | none => fun _ => false
  sites e :=
    match e.start with
    | some s => (Beh.transfer ct c (ss s).unstoppable).sites e
    | none => fun _ _ _ => False
  sched e :=
    match e.start with
    | some s => (Beh.transfer ct c (ss s).unstoppable).sched e
    | none => fun _ => none
  dom e :=
    match e.start with
    | some s => (Beh.transfer ct c (ss s).unstoppable).dom e
    | none => fun _ => none

/-- **`affine(c)` completes on the resource of the start scheduler its
environment names.** -/
theorem Beh.affine_home [DecidableEq D] {p : Places Sch R D}
    {ct : D → D → Option D} {c : Beh Sch R D} {ss : Sch → Beh Sch R D}
    {e : StartEnv Sch D} {s : Sch} (he : e.start = some s)
    (hinf : Infallible p (ss s).unstoppable s) {x₀ x : Site R} {t : Tag}
    (h : (Beh.affine ct c ss).sites e x₀ t x) : x = .on (p.resource s) := by
  simp only [Beh.affine, he, Beh.transfer, joinSites, transferSrcs,
    List.mem_cons, List.not_mem_nil, or_false] at h
  obtain ⟨src, rfl | rfl, h⟩ := h
  · obtain ⟨y, _, hx⟩ := h
    exact (hinf _ _ _ _ hx).2
  · obtain ⟨hne, _, y, _, hx⟩ := h
    exact absurd (hinf _ _ _ _ hx).1 hne

/-- Started on that resource, it completes where it is started. -/
theorem Beh.affine_affineAt [DecidableEq D] {p : Places Sch R D}
    {ct : D → D → Option D} {c : Beh Sch R D} {ss : Sch → Beh Sch R D}
    {e : StartEnv Sch D} {s : Sch} (he : e.start = some s)
    (hinf : Infallible p (ss s).unstoppable s) :
    (Beh.affine ct c ss).AffineAt e (.on (p.resource s)) :=
  fun _ _ h => Beh.affine_home he hinf h

/-- `just` completes where it is started, whatever its environment. -/
theorem Beh.just_affineAt (p : Places Sch R D) (dfl : Option D) (t' : Tag)
    (e : StartEnv Sch D) (y : Site R) : (Beh.just p dfl t').AffineAt e y :=
  fun _ _ h => h.2

/-- **What `affine(c)` advertises is true**, if what the schedule-sender
advertises is true wherever `c` completes. -/
theorem Beh.affine_okAt [DecidableEq D] {p : Places Sch R D}
    {ct : D → D → Option D} {c : Beh Sch R D} {ss : Sch → Beh Sch R D}
    {e : StartEnv Sch D} {x₀ : Site R} (hc : c.HasIff)
    (hs : ∀ s, (ss s).HasIff)
    (oks : ∀ s t y, c.sites e x₀ t y →
      (ss s).OKAt p ct e.hide.unstoppable y) :
    (Beh.affine ct c ss).OKAt p ct e x₀ := by
  cases he : e.start with
  | none =>
    refine ⟨fun t s hk => ?_, fun t d hk => ?_⟩
    · simp [Beh.affine, he] at hk
    · simp [Beh.affine, he] at hk
  | some s =>
    have h := Beh.transfer_okAt (x₀ := x₀) hc
      (Beh.unstoppable_hasIff (hs s)) (oks s)
    simp only [Beh.OKAt, Beh.affine, he]
    exact h

/-! ### `task` -/

/-- The sites the body of a task can be running on: the site the task is
started on, and every site a sender it awaits completes on. `pe` is the
promise's environment. -/
inductive Reach (awaits : List (Beh Sch R D)) (pe : StartEnv Sch D)
    (x₀ : Site R) : Site R → Prop
  | start : Reach awaits pe x₀ x₀
  | step {y x : Site R} {c : Beh Sch R D} {t : Tag} :
      Reach awaits pe x₀ y → c ∈ awaits → c.sites pe y t x →
      Reach awaits pe x₀ x

/-- **If every awaited sender completes where it is started, the body never
leaves the site the task is started on.** -/
theorem Reach.home {awaits : List (Beh Sch R D)} {pe : StartEnv Sch D}
    {x₀ x : Site R} (ha : ∀ c, c ∈ awaits → c.AffineAt pe x₀)
    (h : Reach awaits pe x₀ x) : x = x₀ := by
  induction h with
  | start => rfl
  | step _ hc hx ih =>
    subst ih
    exact ha _ hc _ _ hx

/-- `SCHED` (`[task.state]`/4): the task's own scheduler, else the start
scheduler of the receiver's environment. -/
def taskSched (own : Option Sch) (e : StartEnv Sch D) : Option Sch :=
  match own with
  | some s => some s
  | none => e.start

/-- A task whose body awaits the senders in `awaits`. It has all three kinds
of completion (`[task.members]`/3), from wherever the body is running.
Without a scheduler it is ill-formed. When it takes `SCHED` from its
environment it reports its start scheduler and `get_domain(env)`, as a
sender that completes where it is started does. -/
def Beh.task (p : Places Sch R D) (dfl : Option D) (own : Option Sch)
    (awaits : List (Beh Sch R D)) : Beh Sch R D where
  has e _ := (taskSched own e).isSome
  sites e x₀ _ x :=
    ∃ s, taskSched own e = some s ∧ Reach awaits (.ofSched s) x₀ x
  sched e _ :=
    match own, e.start with
    | none, some s => some s
    | _, _ => none
  dom e _ :=
    match own, e.start with
    | none, some _ => e.getDomain p dfl
    | _, _ => none

theorem Beh.task_hasIff (p : Places Sch R D) (dfl : Option D)
    (own : Option Sch) (awaits : List (Beh Sch R D)) :
    (Beh.task p dfl own awaits).HasIff := by
  intro e x₀ t
  simp only [Beh.task, Option.isSome_iff_exists]
  exact ⟨fun ⟨s, hs⟩ => ⟨x₀, s, hs, .start⟩, fun ⟨_, s, hs, _⟩ => ⟨s, hs⟩⟩

/-- **Affinity.** A task that takes `SCHED` from a true environment, and
whose awaited senders complete where they are started, completes on the site
it is started on. -/
theorem Beh.task_home {p : Places Sch R D} {ct : D → D → Option D}
    {dfl : Option D} {awaits : List (Beh Sch R D)} {e : StartEnv Sch D}
    {x₀ x : Site R} {t : Tag}
    (ha : ∀ s, ∀ c, c ∈ awaits →
      c.AffineAt (.ofSched s) (.on (p.resource s)))
    (he : e.TrueAt p ct dfl x₀)
    (h : (Beh.task p dfl none awaits).sites e x₀ t x) : x = x₀ := by
  obtain ⟨s, hs, hr⟩ := h
  have hx₀ := he.1 s hs
  subst hx₀
  exact hr.home (ha s)

/-- **Such a task advertises the truth.** -/
theorem Beh.task_sound (p : Places Sch R D) (ct : D → D → Option D)
    (dfl : Option D) {awaits : List (Beh Sch R D)}
    (ha : ∀ s, ∀ c, c ∈ awaits →
      c.AffineAt (.ofSched s) (.on (p.resource s))) :
    (Beh.task p dfl none awaits).Sound p ct dfl := by
  refine ⟨Beh.task_hasIff p dfl none awaits, fun e x₀ he => ⟨?_, ?_⟩⟩
  · intro t s hk
    cases hst : e.start with
    | none => simp [Beh.task, hst] at hk
    | some s' =>
      simp only [Beh.task, hst, Option.some.injEq] at hk
      subst hk
      refine ⟨by simp [Beh.task, taskSched, hst], fun x hx => ?_⟩
      exact (Beh.task_home ha he hx).trans (he.1 s' hst)
  · intro t d hk
    cases hst : e.start with
    | none => simp [Beh.task, hst] at hk
    | some s' =>
      simp only [Beh.task, hst] at hk
      refine ⟨by simp [Beh.task, taskSched, hst], fun x hx => ?_⟩
      obtain ⟨r, hr, hcov⟩ := he.2 d hk
      exact ⟨r, (Beh.task_home ha he hx).trans hr, hcov⟩

end Affine

/-! ### Examples

Two schedulers, `o` (`false`) and `a` (`true`), each with its own resource.
-/

section Examples

variable (ct : Unit → Unit → Option Unit) (dfl : Option Unit)

/-- The schedule-senders of `twoPlaces` complete only with a value. -/
theorem twoPlaces_infallible (s : Bool) :
    Infallible twoPlaces (Beh.schedule twoPlaces s).unstoppable s := by
  intro e y t x h
  simp only [Beh.unstoppable, Beh.schedule, atSched, twoPlaces] at h
  rcases h with h | ⟨_, h, _⟩ | ⟨_, h, _⟩
  · exact h
  · cases h
  · cases h

/-- A task whose body awaits `schedule(a)`. -/
def exTask : Beh Bool Bool Unit :=
  Beh.task twoPlaces dfl none
    [Beh.affine ct (Beh.schedule twoPlaces true) (Beh.schedule twoPlaces)]

/-- **Started on `o`, it completes on `o`.** -/
theorem exTask_home {t : Tag} {x : Site Bool}
    (h : (exTask ct dfl).sites (.ofSched false) (.on false) t x) :
    x = .on false := by
  refine Beh.task_home (p := twoPlaces) (ct := ct) (dfl := dfl) ?_
    (StartEnv.trueAt_ofSched twoPlaces ct dfl false) h
  intro s c hc
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hc
  subst hc
  exact Beh.affine_affineAt rfl (twoPlaces_infallible s)

/-- Schedulers whose schedule-senders have a stopped completion. -/
def stoppingPlaces : Places Bool Bool Unit where
  resource := id
  domainOf := fun _ => ()
  fails := fun _ => false
  stops := fun _ => true

/-- `affine(just())`, lowered to `continues_on`, over schedule-senders that
can complete with stopped on an agent that nothing names. -/
def exStop : Beh Bool Bool Unit :=
  Beh.affine ct (Beh.just stoppingPlaces dfl .value)
    (fun s => Beh.scheduleAt stoppingPlaces s .unspecified none)

/-- **If the schedule-sender can still be stopped, `affine` can complete
away from the start scheduler.** -/
theorem exStop_away :
    (exStop ct dfl).sites (.ofSched false) (.on false) .stopped
      .unspecified := by
  simp only [exStop, Beh.affine, Beh.unstoppable, StartEnv.ofSched,
    Beh.transfer, joinSites,
    transferSrcs, List.mem_cons, List.not_mem_nil, or_false]
  exact ⟨_, .inr rfl, by decide, .value, .on false, ⟨rfl, rfl⟩, rfl, rfl⟩

/-- **A task that constructs its own scheduler `a` gives its body a false
environment.** Started on `o`, the body runs on `o`, and the promise's
environment names `a`. -/
theorem exOwn_env_false :
    ¬ (StartEnv.ofSched true : StartEnv Bool Unit).TrueAt twoPlaces ct dfl
      (.on false) := by
  intro h
  have := h.1 true rfl
  simp [twoPlaces] at this

/-- The body of such a task is running on `o`. -/
theorem exOwn_site :
    (Beh.task twoPlaces dfl (some true)
      [Beh.just twoPlaces dfl .value]).sites (.ofSched false) (.on false)
        .value (.on false) :=
  ⟨true, rfl, .start⟩

/-- **And `just()`, awaited there, reports a completion scheduler it does
not complete on.** -/
theorem exOwn_unsound :
    ¬ (Beh.just twoPlaces dfl .value).OKAt twoPlaces ct (.ofSched true)
      (.on false) := by
  intro h
  have := (h.1 .value true rfl).2 (.on false) ⟨rfl, rfl⟩
  simp [twoPlaces] at this

end Examples

end StdExec
