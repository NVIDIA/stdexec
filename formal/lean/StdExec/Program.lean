import StdExec.Lookup

/-!
# Whole programs: `read_env`, `write_env` and `sync_wait`

Every result about a sender so far has the form "if the environment it is
connected in is true, what it advertises is true". This module supplies the
two ends of that chain, and the one standard sender that can break it.

* `read_env(q)` (`[exec.read.env]`) completes where it is started, with what
  its receiver's environment answers for `q`. It is the smallest sender that
  shows a child what its parent told it.
* `write_env(sndr, env)` (`[exec.write.env]`) connects `sndr` with the
  receiver's environment joined with `env`, whose answers win. It lets a
  program say anything about where `sndr` is started.
* `sync_wait(sndr)` (`[exec.sync.wait]`) is where the first environment comes
  from. Its receiver names the scheduler of a `run_loop` as the start
  scheduler, and `sync_wait` starts the operation on the thread that then
  drives that loop.

## Baseline

The draft as amended by the resolutions of cplusplus/sender-receiver#365,
#366, #377, #378, #379, #380 and #391, as the modules this one imports. #387
is not assumed: its requirement is the coherence that is checked here.

## Environments

* `Write`, `StartEnv.join`: what `write_env` writes about where its child is
  started and about its stop token, and the joined environment.
* `StartEnv.join_trueAt`: the joined environment is true if the receiver's
  is and each thing written is true of the site.
* `StartEnv.join_trueAt_of_harmless`, `StartEnv.join_coherent`: writing
  neither a start scheduler nor a domain keeps a true environment true and a
  coherent one coherent.
* `StartEnv.joinHiding`, `StartEnv.joinHiding_coherent`: a join that drops
  the receiver's answer to `get_domain` when a start scheduler is written
  alone. It is not the draft's. With it an environment stays coherent
  whenever no domain is written.
* `syncWaitEnv`, `syncWaitEnv_trueAt`, `syncWaitEnv_coherent`: the
  environment of `sync_wait`'s receiver is true of an operation started on
  the `run_loop`'s resource, and coherent. That site is this module's
  reading of "the thread that calls `sync_wait`": it is the thread that
  calls `run()`.

## Senders

* `Beh.readEnv`, `Beh.readEnv_sound`, `Beh.readEnv_lawful`: `read_env`
  completes where it is started, like `just`, with an error completion too
  if the query can throw.
* `StartEnv.TrueAt.read_start`, `StartEnv.TrueAt.read_domain`: **what
  `read_env` reads in a true environment is true**: the start scheduler it
  reads is the one whose resource it runs on, and the domain it reads covers
  the domain it runs in.
* `Beh.writeEnv`, `Beh.writeEnv_okAt`: `write_env` is true where the joined
  environment is.
* `Beh.writeEnv_lawful`: **`write_env` of anything but a start scheduler
  or a domain is lawful.**

## `sync_wait`

* `Beh.syncWait_okAt`: **under `sync_wait`, what a sound sender advertises
  is true.**
* `syncWaitDomain`, `Beh.syncWaitDomain_delivers`: the domain `sync_wait`
  is dispatched on, `get_completion_domain<set_value_t>(get_env(sndr),
  sync-wait-env)` (`[exec.sync.wait]`/4), covers every site where the value
  that `sync_wait` returns is delivered.
* `Beh.syncWaitDomain_none`: for a sender with no value completion it is
  ill-formed, as `[exec.sync.wait]`/1 requires.

## Programs

* `Prog`, `Prog.beh`: sender expressions built from `just`, `read_env`,
  `schedule`, `then`, `upon_error`, `upon_stopped`, `continues_on`, the
  `let` algorithms, `starts_on`, `on(sch, sndr)`, `when_all` of two senders,
  `unstoppable`, `write_env`, `affine`, a `task` that awaits a sender, and
  the parallel scheduler's `bulk`, `on(sndr, sch, closure)` for a closure
  made of `Step`s, and a task with `inline_scheduler`.
* `Prog.stoppedAsError`, `Prog.stoppedAsOptional`: these two are programs
  already: `let_stopped` over `just_error` and over `just`.
* `Beh.taskInline`, `Beh.taskInline_lawful`: a task whose scheduler type is
  `inline_scheduler` awaits senders as they are. It is lawful because it
  advertises nothing, and it is not affine (`exTaskInline_away`).
* `Beh.upon_lawful`, `Beh.affine_lawful`, `Beh.taskOf_lawful`,
  `Beh.parBulkOn_lawful`: the closed forms the last four need.
  - `affine(c)` is lawful whatever `c` advertises and whatever the
    scheduler: it reports where the schedule-sender completes.
  - A task is lawful if every scheduler is infallible, which is the
    *Mandates* of `[exec.affine]` as cplusplus/sender-receiver#385 words
    it. Nothing is assumed about what it awaits. Without that the task can
    complete away from its scheduler (`exTaskStop_away` in `Stop.lean`).
  - The parallel `bulk` is lawful over a child that completes on the
    scheduler whose backend it calls, here `continues_on(c, sch)`.
* `Places.TasksOK`: that condition, asked only of a program with a task in
  it.
* `Prog.Clean`: no `write_env` in the expression writes a start scheduler
  or a domain.
* `Prog.lawful`: **every clean program is lawful**, given
  `Places.TasksOK`: what it advertises is true whenever it is started with
  a true environment, and it advertises nothing for a tag it has no
  signature for.
* `Prog.coherent`: **every clean program is coherent**: its completion
  domain for a tag is the domain of its completion scheduler for that tag.
  `Prog.syncWait_attrsMandate`: so under `sync_wait` it passes the second
  *Mandates* proposed in cplusplus/sender-receiver#387.
* `Prog.NoDomain`, `Prog.coherent_hiding`: **with the hiding join, a
  program is coherent whenever no `write_env` in it writes a domain**,
  whatever start schedulers it writes. With the draft's join it need not
  be (`exProg_start`).
* `Prog.syncWait_okAt`: **for a clean program `P`, everything `P`
  advertises under `sync_wait(P)` is true**, with no assumption left about
  the environment. Each subexpression of a clean program is clean, so the
  same holds of every sender in it wherever it is started with a true
  environment.

## Examples

The places of `Dispatch.lean`'s examples: schedulers `false` and `true`,
each with its own resource and domain tag.

* `exWrite_start_false`: `write_env(just(), prop(get_start_scheduler,
  b))`, started on `a`, reports `b` as its completion scheduler and
  completes on `a`.
* `exWrite_start_incoherent`: over an environment that answers
  `get_domain` itself, writing a start scheduler alone gives an environment
  whose domain is not its start scheduler's, which the *Mandates* proposed
  in cplusplus/sender-receiver#387 rejects.
* `exWrite_dom_incoherent`: writing a domain alone does the same over an
  environment that names a start scheduler.
* `exProg_start`: the program `write_env(just(), prop(get_start_scheduler,
  b))` is not coherent with the draft's join and is with the hiding one.
* `exWrite_start_true`: writing the scheduler the operation really is
  started on is true.
* `exTaskProg_ok`: `sync_wait` of a task that awaits
  `upon_error(continues_on(just(), b), f)`: everything it advertises is
  true, by `Prog.syncWait_okAt`.
* `exSyncWait_key_elsewhere`: for `sync_wait(schedule(b))` the dispatch
  domain is `b`'s, while the thread that blocks is in the `run_loop`'s
  domain. `sync_wait` is dispatched on where its result is delivered, not
  on where it waits.

## Not modeled

The closure of `on(sndr, sch, closure)` is a list of adaptors that take no
sender argument (`then`, `upon_*`, `continues_on`, `unstoppable`). A `task`
awaits one sender, and either takes its scheduler from its environment and
awaits through `affine`, or has `inline_scheduler`. The parallel `bulk` is
over `continues_on(c, sch)` only. The
`let` algorithms are sound only where `get_domain` of an environment that
says nothing is ill-formed (the limitation recorded in
cplusplus/sender-receiver#378), so programs are too. Queries other than the
start scheduler, the domain and the stop token; `sync_wait_with_variant`;
and the result `sync_wait` returns.
-/

namespace StdExec

/-- What the queryable object given to `write_env` answers, of the queries
this model has: `get_start_scheduler`, `get_domain`, and whether its
`get_stop_token` can be stopped. `none`: it does not answer. -/
structure Write (Sch D : Type) where
  start : Option Sch
  dom : Option (Dom D)
  stop : Option Bool

/-- The first answer, if there is one, else the second. -/
def orOpt {α : Type} : Option α → Option α → Option α
  | some a, _ => some a
  | none, b => b

section Program

variable {Sch R D : Type}

/-- *`join-env`*`(state, FWD-ENV(env))` of `[exec.write.env]`/4: what was
written wins, and the rest of `env` is forwarded. -/
def StartEnv.join (e : StartEnv Sch D) (w : Write Sch D) : StartEnv Sch D :=
  ⟨orOpt w.start e.start, orOpt w.dom e.dom, w.stop.getD e.stop⟩

/-- Neither a start scheduler nor a domain is written. -/
def Write.Harmless (w : Write Sch D) : Prop :=
  w.start = none ∧ w.dom = none

/-- The joined environment is true of a site if the receiver's is, and each
thing written is true of it. -/
theorem StartEnv.join_trueAt {p : Places Sch R D} {ct : D → D → Option D}
    {dfl : Option D} {e : StartEnv Sch D} {x : Site R} (w : Write Sch D)
    (he : e.TrueAt p ct dfl x)
    (hs : ∀ s, w.start = some s → x = .on (p.resource s))
    (hd : ∀ d, w.dom = some d →
      ∃ r, x = .on r ∧ d.Covers ct (p.domainOf r)) :
    (e.join w).TrueAt p ct dfl x := by
  obtain ⟨ws, wd, wst⟩ := w
  obtain ⟨es, ed, est⟩ := e
  refine ⟨fun s h => ?_, fun d h => ?_⟩
  · cases ws with
    | none => exact he.1 s h
    | some s' =>
      cases h
      exact hs _ rfl
  · cases wd with
    | some d' =>
      simp only [StartEnv.join, orOpt, StartEnv.getDomain] at h
      cases h
      exact hd _ rfl
    | none =>
      cases ed with
      | some d' =>
        simp only [StartEnv.join, orOpt, StartEnv.getDomain] at h
        cases h
        exact he.2 _ rfl
      | none =>
        cases ws with
        | some s' =>
          simp only [StartEnv.join, orOpt, StartEnv.getDomain] at h
          cases h
          exact ⟨_, hs _ rfl, Dom.Covers.tag_self ct _⟩
        | none => exact he.2 d h

/-- Writing neither a start scheduler nor a domain keeps a true environment
true. -/
theorem StartEnv.join_trueAt_of_harmless {p : Places Sch R D}
    {ct : D → D → Option D} {dfl : Option D} {e : StartEnv Sch D}
    {x : Site R} {w : Write Sch D} (hw : w.Harmless)
    (he : e.TrueAt p ct dfl x) : (e.join w).TrueAt p ct dfl x :=
  StartEnv.join_trueAt w he (fun _ h => by rw [hw.1] at h; cases h)
    (fun _ h => by rw [hw.2] at h; cases h)

/-- ... and a coherent one coherent. -/
theorem StartEnv.join_coherent {p : Places Sch R D} {e : StartEnv Sch D}
    {w : Write Sch D} (hw : w.Harmless) (he : e.Coherent p) :
    (e.join w).Coherent p := by
  obtain ⟨ws, wd, wst⟩ := w
  obtain ⟨h1, h2⟩ := hw
  simp only at h1 h2
  subst h1 h2
  exact he

/-- A *`join-env`* that also drops the receiver's answer to `get_domain`
when a start scheduler is written and a domain is not, so that the domain
of the joined environment is the written scheduler's. This is not the
draft's; it is the second option of the comment on
cplusplus/sender-receiver#387. -/
def StartEnv.joinHiding (e : StartEnv Sch D) (w : Write Sch D) :
    StartEnv Sch D :=
  match w.start, w.dom with
  | some s, none => ⟨some s, none, w.stop.getD e.stop⟩
  | _, _ => e.join w

/-- It is the draft's when neither is written. -/
theorem StartEnv.joinHiding_of_harmless {e : StartEnv Sch D}
    {w : Write Sch D} (hw : w.Harmless) : e.joinHiding w = e.join w := by
  obtain ⟨ws, wd, wst⟩ := w
  obtain ⟨h1, h2⟩ := hw
  simp only at h1 h2
  subst h1 h2
  rfl

/-- **With it, an environment stays coherent whenever no domain is
written.** -/
theorem StartEnv.joinHiding_coherent {p : Places Sch R D}
    {e : StartEnv Sch D} {w : Write Sch D} (hw : w.dom = none)
    (he : e.Coherent p) : (e.joinHiding w).Coherent p := by
  obtain ⟨ws, wd, wst⟩ := w
  simp only at hw
  subst hw
  cases ws with
  | none => exact StartEnv.join_coherent ⟨rfl, rfl⟩ he
  | some s => exact fun _ _ => .inl rfl

/-- The environment of `sync_wait`'s receiver (`[exec.sync.wait]`/2): the
start scheduler is the `run_loop`'s, it does not answer `get_domain`, and
its stop token cannot be stopped. -/
def syncWaitEnv (loop : Sch) : StartEnv Sch D := .ofSched loop false

/-- It is true of an operation started on the `run_loop`'s resource, which
is the thread that calls `sync_wait` and then `run()`. -/
theorem syncWaitEnv_trueAt (p : Places Sch R D) (ct : D → D → Option D)
    (dfl : Option D) (loop : Sch) :
    (syncWaitEnv loop : StartEnv Sch D).TrueAt p ct dfl
      (.on (p.resource loop)) :=
  StartEnv.trueAt_ofSched p ct dfl loop false

/-- It is coherent. -/
theorem syncWaitEnv_coherent (p : Places Sch R D) (loop : Sch) :
    (syncWaitEnv loop : StartEnv Sch D).Coherent p :=
  fun _ _ => Or.inl rfl

/-! ### `read_env` -/

/-- The completion signatures of a sender that completes in `start` with a
value, and with an error if `thr`. -/
def inlineHas (thr : Bool) : Has := fun t =>
  decide (t = .value) || (thr && decide (t = .error))

/-- `read_env(q)`: completes where it is started with `q(get_env(rcvr))`,
or with an error if evaluating that throws (`thr`). Like `just`, it has no
attributes of its own, so `[exec.snd.general]`/3-4 decide them. -/
def Beh.readEnv (p : Places Sch R D) (dfl : Option D) (thr : Bool) :
    Beh Sch R D where
  has _ := inlineHas thr
  sites _ x₀ t x := inlineHas thr t = true ∧ x = x₀
  sched e t := if inlineHas thr t = true then e.start else none
  dom e t := if inlineHas thr t = true then e.getDomain p dfl else none

theorem Beh.readEnv_sound (p : Places Sch R D) (ct : D → D → Option D)
    (dfl : Option D) (thr : Bool) : (Beh.readEnv p dfl thr).Sound p ct dfl := by
  refine ⟨fun e x₀ t => ⟨fun h => ⟨x₀, h, rfl⟩, fun ⟨_, h, _⟩ => h⟩,
    fun e x₀ he => ⟨?_, ?_⟩⟩
  · intro t s hk
    simp only [Beh.readEnv] at hk ⊢
    split at hk
    · rename_i ht
      exact ⟨ht, fun x hx => hx.2.trans (he.1 s hk)⟩
    · cases hk
  · intro t d hk
    simp only [Beh.readEnv] at hk ⊢
    split at hk
    · rename_i ht
      refine ⟨ht, fun x hx => ?_⟩
      obtain ⟨r, hr, hc⟩ := he.2 d hk
      exact ⟨r, hx.2.trans hr, hc⟩
    · cases hk

theorem Beh.readEnv_static (p : Places Sch R D) (dfl : Option D)
    (thr : Bool) : (Beh.readEnv p dfl thr).Static := by
  intro e t
  simp only [Beh.readEnv]
  constructor <;> intro h <;> split at h <;> first | assumption | cases h

theorem Beh.readEnv_lawful (p : Places Sch R D) (ct : D → D → Option D)
    (dfl : Option D) (thr : Bool) :
    (Beh.readEnv p dfl thr).Lawful p ct dfl :=
  ⟨Beh.readEnv_sound p ct dfl thr, Beh.readEnv_static p dfl thr⟩

/-- `read_env` reports what its environment says. -/
theorem Beh.readEnv_coherentAt (p : Places Sch R D) (dfl : Option D)
    (thr : Bool) {e : StartEnv Sch D} (he : e.Coherent p) :
    (Beh.readEnv p dfl thr).CoherentAt p e := by
  intro t s hk
  simp only [Beh.readEnv] at hk ⊢
  split at hk
  · rename_i ht
    simp only [ht, ite_true]
    exact he.getDomain dfl hk
  · cases hk

/-- **The start scheduler that `read_env(get_start_scheduler)` reads in a
true environment is the one whose resource it runs on.** -/
theorem StartEnv.TrueAt.read_start {p : Places Sch R D}
    {ct : D → D → Option D} {dfl : Option D} {e : StartEnv Sch D}
    {x : Site R} (he : e.TrueAt p ct dfl x) {s : Sch}
    (h : e.start = some s) : x = .on (p.resource s) :=
  he.1 s h

/-- **The domain that `read_env(get_domain)` reads in a true environment
covers the domain it runs in.** -/
theorem StartEnv.TrueAt.read_domain {p : Places Sch R D}
    {ct : D → D → Option D} {dfl : Option D} {e : StartEnv Sch D}
    {x : Site R} (he : e.TrueAt p ct dfl x) {d : Dom D}
    (h : e.getDomain p dfl = some d) :
    ∃ r, x = .on r ∧ d.Covers ct (p.domainOf r) :=
  he.2 d h

/-! ### `write_env` -/

/-- `write_env(sndr, env)`: `sndr` connected with the joined environment
and started where `write_env` is. Its attributes and completion signatures
are `sndr`'s in that environment (`[exec.write.env]`/3-5). -/
def Beh.writeEnv (w : Write Sch D) (c : Beh Sch R D) : Beh Sch R D where
  has e := c.has (e.join w)
  sites e := c.sites (e.join w)
  sched e := c.sched (e.join w)
  dom e := c.dom (e.join w)

/-- What `write_env` advertises is true wherever the joined environment
is. -/
theorem Beh.writeEnv_okAt {p : Places Sch R D} {ct : D → D → Option D}
    {dfl : Option D} {c : Beh Sch R D} (hc : c.Sound p ct dfl)
    (w : Write Sch D) {e : StartEnv Sch D} {x₀ : Site R}
    (h : (e.join w).TrueAt p ct dfl x₀) :
    (Beh.writeEnv w c).OKAt p ct e x₀ :=
  hc.2 _ _ h

theorem Beh.writeEnv_sound {p : Places Sch R D} {ct : D → D → Option D}
    {dfl : Option D} {c : Beh Sch R D} {w : Write Sch D} (hw : w.Harmless)
    (hc : c.Sound p ct dfl) : (Beh.writeEnv w c).Sound p ct dfl :=
  ⟨fun e x₀ t => hc.1 (e.join w) x₀ t,
    fun _ _ he =>
      Beh.writeEnv_okAt hc w (StartEnv.join_trueAt_of_harmless hw he)⟩

theorem Beh.writeEnv_static {c : Beh Sch R D} (w : Write Sch D)
    (hc : c.Static) : (Beh.writeEnv w c).Static :=
  fun e t => hc (e.join w) t

/-- **`write_env` of anything but a start scheduler or a domain is
lawful.** -/
theorem Beh.writeEnv_lawful {p : Places Sch R D} {ct : D → D → Option D}
    {dfl : Option D} {c : Beh Sch R D} {w : Write Sch D} (hw : w.Harmless)
    (hc : c.Lawful p ct dfl) : (Beh.writeEnv w c).Lawful p ct dfl :=
  ⟨Beh.writeEnv_sound hw hc.sound, Beh.writeEnv_static w hc.static⟩

/-- `write_env` of anything but a start scheduler or a domain is coherent
if its child is. -/
theorem Beh.writeEnv_coherent {p : Places Sch R D} {c : Beh Sch R D}
    {w : Write Sch D} (hw : w.Harmless) (hc : c.Coherent p) :
    (Beh.writeEnv w c).Coherent p :=
  fun e he => hc (e.join w) (StartEnv.join_coherent hw he)

/-- `write_env` with the *`join-env`* that hides the receiver's domain when
a start scheduler is written alone. -/
def Beh.writeEnvHiding (w : Write Sch D) (c : Beh Sch R D) : Beh Sch R D where
  has e := c.has (e.joinHiding w)
  sites e := c.sites (e.joinHiding w)
  sched e := c.sched (e.joinHiding w)
  dom e := c.dom (e.joinHiding w)

/-- It is the draft's `write_env` when neither is written. -/
theorem Beh.writeEnvHiding_of_harmless {w : Write Sch D} (hw : w.Harmless)
    (c : Beh Sch R D) : Beh.writeEnvHiding w c = Beh.writeEnv w c := by
  simp only [Beh.writeEnvHiding, Beh.writeEnv,
    StartEnv.joinHiding_of_harmless hw]

/-- **It is coherent whenever no domain is written**, if its child is. -/
theorem Beh.writeEnvHiding_coherent {p : Places Sch R D} {c : Beh Sch R D}
    {w : Write Sch D} (hw : w.dom = none) (hc : c.Coherent p) :
    (Beh.writeEnvHiding w c).Coherent p :=
  fun e he => hc (e.joinHiding w) (StartEnv.joinHiding_coherent hw he)

/-! ### `sync_wait` -/

/-- **Under `sync_wait`, what a sound sender advertises is true.** -/
theorem Beh.syncWait_okAt {p : Places Sch R D} {ct : D → D → Option D}
    {dfl : Option D} {b : Beh Sch R D} (hb : b.Sound p ct dfl) (loop : Sch) :
    b.OKAt p ct (syncWaitEnv loop) (.on (p.resource loop)) :=
  hb.2 _ _ (syncWaitEnv_trueAt p ct dfl loop)

/-- The domain `sync_wait(sndr)` is dispatched on (`[exec.sync.wait]`/4):
`get_completion_domain<set_value_t>(get_env(sndr), `*`sync-wait-env`*`{})`.
`none`: ill-formed. -/
def syncWaitDomain (b : Beh Sch R D) (loop : Sch) : Option (Dom D) :=
  b.dom (syncWaitEnv loop) .value

/-- It covers every site where the value that `sync_wait` returns is
delivered to its receiver. -/
theorem Beh.syncWaitDomain_delivers {p : Places Sch R D}
    {ct : D → D → Option D} {dfl : Option D} {b : Beh Sch R D}
    (hb : b.Sound p ct dfl) {loop : Sch} {d : Dom D}
    (h : syncWaitDomain b loop = some d) {x : Site R}
    (hx : b.sites (syncWaitEnv loop) (.on (p.resource loop)) .value x) :
    ∃ r, x = .on r ∧ d.Covers ct (p.domainOf r) :=
  ((Beh.syncWait_okAt hb loop).2 .value d h).2 x hx

/-- For a sender with no value completion it is ill-formed. -/
theorem Beh.syncWaitDomain_none {b : Beh Sch R D} (hb : b.Static)
    {loop : Sch} (h : b.has (syncWaitEnv loop) .value = false) :
    syncWaitDomain b loop = none := by
  cases hd : syncWaitDomain b loop with
  | none => rfl
  | some d =>
    have := (hb (syncWaitEnv loop) .value).2 (by
      simp only [syncWaitDomain] at hd
      simp [hd])
    rw [h] at this
    cases this

/-! ### `upon`, `affine`, `task` and the parallel `bulk`, closed -/

section Closed

variable [DecidableEq D] {p : Places Sch R D} {ct : D → D → Option D}
  {dfl : Option D}

/-- `then`, `upon_error` and `upon_stopped` advertise the truth if their
child does. -/
theorem Beh.upon_sound (t₀ : Tag) (thr : Bool) {c : Beh Sch R D}
    (hc : c.Sound p ct dfl) : (Beh.upon ct t₀ thr c).Sound p ct dfl :=
  ⟨Beh.upon_hasIff ct t₀ thr hc.1,
    fun e x₀ he => Beh.upon_okAt t₀ thr hc.1 (hc.2 e x₀ he)⟩

theorem Beh.upon_lawful (t₀ : Tag) (thr : Bool) {c : Beh Sch R D}
    (hc : c.Lawful p ct dfl) : (Beh.upon ct t₀ thr c).Lawful p ct dfl :=
  ⟨Beh.upon_sound t₀ thr hc.sound, Beh.upon_static ct t₀ thr c⟩

theorem Beh.affine_hasIff (ct : D → D → Option D) {c : Beh Sch R D}
    {ss : Sch → Beh Sch R D} (hc : c.HasIff) (hs : ∀ s, (ss s).HasIff) :
    (Beh.affine ct c ss).HasIff := by
  intro e x₀ t
  cases he : e.start with
  | none => simp [Beh.affine, he]
  | some s =>
    simp only [Beh.affine, he]
    exact Beh.transfer_hasIff ct hc (Beh.unstoppable_hasIff (hs s)) e x₀ t

/-- **`affine(c)` over the schedule-senders of `p` advertises the truth**,
whatever `c` advertises: like `continues_on`, it reports where the
schedule-sender completes. It needs no assumption about the scheduler; a
scheduler that can fail only makes it report less. -/
theorem Beh.affine_sound {c : Beh Sch R D} (hc : c.HasIff) :
    (Beh.affine ct c (Beh.schedule p)).Sound p ct dfl :=
  ⟨Beh.affine_hasIff ct hc (fun s => (Beh.schedule_sound p ct dfl s).1),
    fun e _ _ =>
      Beh.affine_okAt hc (fun s => (Beh.schedule_sound p ct dfl s).1)
        (fun s _ y _ => (Beh.schedule_sound p ct none s).2 _ y
          (StartEnv.trueAt_unstoppable (StartEnv.trueAt_hide p ct e y)))⟩

theorem Beh.affine_lawful {c : Beh Sch R D} (hc : c.HasIff) :
    (Beh.affine ct c (Beh.schedule p)).Lawful p ct dfl :=
  ⟨Beh.affine_sound hc, Beh.affine_static ct c _⟩

/-- **A task whose body awaits `c` is lawful if every scheduler is
infallible.** `[task.promise]`/6 awaits `affine(c)`, and `[exec.affine]`
mandates that the scheduler is infallible; this is that mandate, as the
test of cplusplus/sender-receiver#385. Nothing is assumed about `c`. -/
theorem Beh.taskOf_lawful (c : Beh Sch R D)
    (hinf : ∀ s, Infallible p (Beh.schedule p s).unstoppable s) :
    (Beh.task p dfl none
      [Beh.affine ct c (Beh.schedule p)]).Lawful p ct dfl :=
  Beh.task_lawful fun s c' hm => by
    rw [List.mem_singleton.1 hm]
    exact Beh.affine_affineAt rfl (hinf s)

omit [DecidableEq D] in
/-- A scheduler whose schedule-sender has neither an error nor a stopped
completion is infallible. -/
theorem infallible_schedule {s : Sch} (hf : p.fails s = false)
    (hst : p.stops s = false) :
    Infallible p (Beh.schedule p s).unstoppable s := by
  intro e y t x h
  simp only [Beh.unstoppable, Beh.schedule, atSched, hf, hst] at h
  rcases h with h | ⟨_, h, _⟩ | ⟨_, h, _⟩
  · exact h
  · cases h
  · cases h

omit [DecidableEq D] in
/-- **The parallel scheduler's replacement for `bulk`, over a child that
completes on that scheduler, advertises the truth.** The child is
`continues_on(c, s)`, so its value completion scheduler is `s`, whose
backend the replacement calls (`[exec.par.scheduler]`/11). -/
theorem Beh.parBulkOn_sound (c : Beh Sch R D) (s : Sch) :
    (Beh.parBulk p (Beh.continuesOn p c s) s).Sound p ct dfl := by
  refine ⟨Beh.parBulk_hasIff p (Beh.continuesOn_sound p ct dfl c s).1 s,
    fun e x₀ _ => Beh.parBulk_okAt (Beh.continuesOn_okAt p ct c s e x₀)
      (fun s' h => ?_) (fun d h _ => ?_)⟩
  · simp only [Beh.continuesOn, schedCO] at h
    split at h
    · cases h
      rfl
    · cases h
  · simp only [Beh.continuesOn, domCO] at h
    split at h
    · cases h
      exact Dom.Covers.tag_self ct _
    · cases h

omit [DecidableEq D] in
theorem Beh.parBulkOn_lawful (c : Beh Sch R D) (s : Sch) :
    (Beh.parBulk p (Beh.continuesOn p c s) s).Lawful p ct dfl :=
  ⟨Beh.parBulkOn_sound c s,
    Beh.parBulk_static p (Beh.continuesOn_static p c s) s⟩

/-- A task whose scheduler type is `inline_scheduler`, whose body awaits
the senders in `awaits`. `[task.promise]`/6 awaits them as they are, with
no `affine`, and the promise's environment names the inline scheduler as
the start scheduler: to this model, an environment that names none. The
task completes wherever its body is running, and advertises no completion
scheduler. -/
def Beh.taskInline (awaits : List (Beh Sch R D)) : Beh Sch R D where
  has _ _ := true
  sites _ x₀ _ x := Reach awaits ⟨none, none, true⟩ x₀ x
  sched _ _ := none
  dom _ _ := none

omit [DecidableEq D] in
/-- **It is lawful, because it claims nothing.** -/
theorem Beh.taskInline_lawful (awaits : List (Beh Sch R D)) :
    (Beh.taskInline awaits).Lawful p ct dfl := by
  refine ⟨⟨fun _ x₀ _ => ⟨fun _ => ⟨x₀, .start⟩, fun _ => rfl⟩,
    fun _ _ _ => ⟨fun _ _ hk => ?_, fun _ _ hk => ?_⟩⟩,
    fun _ _ => ⟨fun h => ?_, fun h => ?_⟩⟩
  · cases hk
  · cases hk
  · simp [Beh.taskInline] at h
  · simp [Beh.taskInline] at h

omit [DecidableEq D] in
theorem Beh.taskInline_coherentAt (p : Places Sch R D)
    (awaits : List (Beh Sch R D)) (e : StartEnv Sch D) :
    (Beh.taskInline awaits).CoherentAt p e :=
  fun _ _ hk => by cases hk

end Closed

end Program

/-- One step of a pipeable closure: an adaptor with no sender argument. -/
inductive Step (Sch : Type) where
  | then_ (thr : Bool)
  | upon (t₀ : Tag) (thr : Bool)
  | continuesOn (s : Sch)
  | unstoppable

/-- The adaptor a step applies. -/
def Step.beh {Sch R D : Type} [DecidableEq D] (p : Places Sch R D)
    (ct : D → D → Option D) : Step Sch → Beh Sch R D → Beh Sch R D
  | .then_ thr, b => Beh.then_ ct thr b
  | .upon t₀ thr, b => Beh.upon ct t₀ thr b
  | .continuesOn s, b => Beh.continuesOn p b s
  | .unstoppable, b => b.unstoppable

/-- A closure: its steps, applied left to right. -/
def closureBeh {Sch R D : Type} [DecidableEq D] (p : Places Sch R D)
    (ct : D → D → Option D) (k : List (Step Sch)) (b : Beh Sch R D) :
    Beh Sch R D :=
  k.foldl (fun b st => st.beh p ct b) b

/-! ### Programs -/

/-- Sender expressions. -/
inductive Prog (Sch D : Type) where
  /-- `just`, `just_error` or `just_stopped`. -/
  | just (t : Tag)
  /-- `read_env(q)`; `thr`: evaluating the query can throw. -/
  | readEnv (thr : Bool)
  /-- `schedule(sch)`. -/
  | schedule (s : Sch)
  /-- `then(sndr, f)`; `thr`: `f` can throw. -/
  | then_ (thr : Bool) (c : Prog Sch D)
  /-- `continues_on(sndr, sch)`. -/
  | continuesOn (c : Prog Sch D) (s : Sch)
  /-- `let_value`, `let_error` or `let_stopped` of `c`, where the function
  returns `n`. -/
  | let_ (t₀ : Tag) (thr : Bool) (c n : Prog Sch D)
  /-- `starts_on(sch, sndr)`. -/
  | startsOn (thr : Bool) (s : Sch) (c : Prog Sch D)
  /-- `on(sch, sndr)`. -/
  | on1 (thr : Bool) (s : Sch) (c : Prog Sch D)
  /-- `when_all(c₁, c₂)`. -/
  | whenAll (thr : Bool) (c₁ c₂ : Prog Sch D)
  /-- `unstoppable(sndr)`. -/
  | unstoppable (c : Prog Sch D)
  /-- `write_env(sndr, env)`. -/
  | writeEnv (w : Write Sch D) (c : Prog Sch D)
  /-- `then`, `upon_error` or `upon_stopped` of `c`; `thr`: the function
  can throw. -/
  | upon (t₀ : Tag) (thr : Bool) (c : Prog Sch D)
  /-- `affine(sndr)`. -/
  | affine (c : Prog Sch D)
  /-- A `task` whose body awaits `c`, and whose scheduler is the start
  scheduler of its environment. -/
  | task (c : Prog Sch D)
  /-- `bulk(continues_on(sndr, sch), par, ...)` for a parallel scheduler
  `sch`, after its domain has replaced it. -/
  | parBulk (c : Prog Sch D) (s : Sch)
  /-- `on(sndr, sch, closure)`. -/
  | on2 (c : Prog Sch D) (s : Sch) (k : List (Step Sch))
  /-- A `task` whose scheduler type is `inline_scheduler` and whose body
  awaits `c`. -/
  | taskInline (c : Prog Sch D)

section Prog

variable {Sch R D : Type} [DecidableEq D]

/-- The sender an expression denotes, where `get_domain` of an environment
that says nothing is ill-formed. `hide`: `write_env` uses the *`join-env`*
that hides the receiver's domain (`StartEnv.joinHiding`), not the draft's. -/
def Prog.beh (p : Places Sch R D) (ct : D → D → Option D) (hide : Bool) :
    Prog Sch D → Beh Sch R D
  | .just t => Beh.just p none t
  | .readEnv thr => Beh.readEnv p none thr
  | .schedule s => Beh.schedule p s
  | .then_ thr c => Beh.then_ ct thr (c.beh p ct hide)
  | .continuesOn c s => Beh.continuesOn p (c.beh p ct hide) s
  | .let_ t₀ thr c n => Beh.let_ ct t₀ thr (c.beh p ct hide) (n.beh p ct hide)
  | .startsOn thr s c => Beh.startsOn p ct none thr s (c.beh p ct hide)
  | .on1 thr s c => Beh.on1 p ct none thr s (c.beh p ct hide)
  | .whenAll thr c₁ c₂ =>
    Beh.whenAll ct feeds thr [c₁.beh p ct hide, c₂.beh p ct hide]
  | .unstoppable c => (c.beh p ct hide).unstoppable
  | .writeEnv w c =>
    if hide then Beh.writeEnvHiding w (c.beh p ct hide)
    else Beh.writeEnv w (c.beh p ct hide)
  | .upon t₀ thr c => Beh.upon ct t₀ thr (c.beh p ct hide)
  | .affine c => Beh.affine ct (c.beh p ct hide) (Beh.schedule p)
  | .task c =>
    Beh.task p none none [Beh.affine ct (c.beh p ct hide) (Beh.schedule p)]
  | .parBulk c s => Beh.parBulk p (Beh.continuesOn p (c.beh p ct hide) s) s
  | .on2 c s k => Beh.on2 p (c.beh p ct hide) s (closureBeh p ct k)
  | .taskInline c => Beh.taskInline [c.beh p ct hide]

/-- No `write_env` in the expression writes a start scheduler or a
domain. -/
def Prog.Clean : Prog Sch D → Prop
  | .just _ => True
  | .readEnv _ => True
  | .schedule _ => True
  | .then_ _ c => c.Clean
  | .continuesOn c _ => c.Clean
  | .let_ _ _ c n => c.Clean ∧ n.Clean
  | .startsOn _ _ c => c.Clean
  | .on1 _ _ c => c.Clean
  | .whenAll _ c₁ c₂ => c₁.Clean ∧ c₂.Clean
  | .unstoppable c => c.Clean
  | .writeEnv w c => w.Harmless ∧ c.Clean
  | .upon _ _ c => c.Clean
  | .affine c => c.Clean
  | .task c => c.Clean
  | .parBulk c _ => c.Clean
  | .on2 c _ _ => c.Clean
  | .taskInline c => c.Clean

/-- No `write_env` in the expression writes a domain. -/
def Prog.NoDomain : Prog Sch D → Prop
  | .just _ => True
  | .readEnv _ => True
  | .schedule _ => True
  | .then_ _ c => c.NoDomain
  | .continuesOn c _ => c.NoDomain
  | .let_ _ _ c n => c.NoDomain ∧ n.NoDomain
  | .startsOn _ _ c => c.NoDomain
  | .on1 _ _ c => c.NoDomain
  | .whenAll _ c₁ c₂ => c₁.NoDomain ∧ c₂.NoDomain
  | .unstoppable c => c.NoDomain
  | .writeEnv w c => w.dom = none ∧ c.NoDomain
  | .upon _ _ c => c.NoDomain
  | .affine c => c.NoDomain
  | .task c => c.NoDomain
  | .parBulk c _ => c.NoDomain
  | .on2 c _ _ => c.NoDomain
  | .taskInline c => c.NoDomain

/-- The expression contains a `task`. -/
def Prog.hasTask : Prog Sch D → Bool
  | .just _ => false
  | .readEnv _ => false
  | .schedule _ => false
  | .then_ _ c => c.hasTask
  | .continuesOn c _ => c.hasTask
  | .let_ _ _ c n => c.hasTask || n.hasTask
  | .startsOn _ _ c => c.hasTask
  | .on1 _ _ c => c.hasTask
  | .whenAll _ c₁ c₂ => c₁.hasTask || c₂.hasTask
  | .unstoppable c => c.hasTask
  | .writeEnv _ c => c.hasTask
  | .upon _ _ c => c.hasTask
  | .affine c => c.hasTask
  | .task _ => true
  | .parBulk c _ => c.hasTask
  | .on2 c _ _ => c.hasTask
  | .taskInline c => c.hasTask

/-- What a program with a `task` in it needs of the schedulers: each one's
schedule-sender, made unstoppable, completes only with a value. -/
def Places.TasksOK (p : Places Sch R D) (P : Prog Sch D) : Prop :=
  P.hasTask = true → ∀ s, Infallible p (Beh.schedule p s).unstoppable s

/-- **Every clean program is lawful**, if the schedulers are infallible
when it contains a task. -/
theorem Prog.lawful (p : Places Sch R D) (ct : D → D → Option D)
    (hide : Bool) :
    ∀ P : Prog Sch D, P.Clean → p.TasksOK P →
      (P.beh p ct hide).Lawful p ct none
  | .just t, _, _ => Beh.just_lawful p ct none t
  | .readEnv thr, _, _ => Beh.readEnv_lawful p ct none thr
  | .schedule s, _, _ => Beh.schedule_lawful p ct none s
  | .then_ thr c, h, ht => Beh.then_lawful thr (Prog.lawful p ct hide c h ht)
  | .continuesOn c s, _, _ =>
    Beh.continuesOn_lawful p ct none (c.beh p ct hide) s
  | .let_ t₀ thr c n, h, ht =>
    Beh.let_lawful t₀ thr
      (Prog.lawful p ct hide c h.1
        (fun hh => ht (by simp [Prog.hasTask, hh])))
      (Prog.lawful p ct hide n h.2
        (fun hh => ht (by simp [Prog.hasTask, hh])))
  | .startsOn thr s c, h, ht =>
    Beh.startsOn_lawful thr s (Prog.lawful p ct hide c h ht)
  | .on1 thr s c, _, _ => Beh.on1_lawful thr s (c.beh p ct hide)
  | .whenAll thr c₁ c₂, h, ht =>
    Beh.whenAll_lawful thr fun c hm => by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
      rcases hm with rfl | rfl
      · exact Prog.lawful p ct hide c₁ h.1
          (fun hh => ht (by simp [Prog.hasTask, hh]))
      · exact Prog.lawful p ct hide c₂ h.2
          (fun hh => ht (by simp [Prog.hasTask, hh]))
  | .unstoppable c, h, ht =>
    Beh.unstoppable_lawful (Prog.lawful p ct hide c h ht)
  | .writeEnv w c, h, ht => by
    have hl := Beh.writeEnv_lawful h.1 (Prog.lawful p ct hide c h.2 ht)
    cases hide
    · exact hl
    · simp only [Prog.beh, ite_true]
      rw [Beh.writeEnvHiding_of_harmless h.1]
      exact hl
  | .upon t₀ thr c, h, ht =>
    Beh.upon_lawful t₀ thr (Prog.lawful p ct hide c h ht)
  | .affine c, h, ht =>
    Beh.affine_lawful (Prog.lawful p ct hide c h ht).sound.1
  | .task c, _, ht => Beh.taskOf_lawful (c.beh p ct hide) (ht rfl)
  | .parBulk c s, _, _ => Beh.parBulkOn_lawful (c.beh p ct hide) s
  | .on2 c s k, _, _ => Beh.on2_lawful (c.beh p ct hide) s _
  | .taskInline c, _, _ => Beh.taskInline_lawful _

/-- **For a clean program, everything it advertises under `sync_wait` is
true.** -/
theorem Prog.syncWait_okAt (p : Places Sch R D) (ct : D → D → Option D)
    (hide : Bool) {P : Prog Sch D} (h : P.Clean) (ht : p.TasksOK P)
    (loop : Sch) :
    (P.beh p ct hide).OKAt p ct (syncWaitEnv loop)
      (.on (p.resource loop)) :=
  Beh.syncWait_okAt (Prog.lawful p ct hide P h ht).sound loop

/-- The induction behind the two coherence theorems: a program is coherent
if each `write_env` in it keeps coherent environments coherent. -/
theorem Prog.coherent_of (p : Places Sch R D) (ct : D → D → Option D)
    (hide : Bool) (Ok : Write Sch D → Prop)
    (hw : ∀ w, Ok w → ∀ c : Beh Sch R D, c.Coherent p →
      (if hide then Beh.writeEnvHiding w c else Beh.writeEnv w c).Coherent p)
    (All : Prog Sch D → Prop)
    (hAll : ∀ P, All P → match P with
      | .then_ _ c => All c
      | .continuesOn c _ => All c
      | .let_ _ _ c n => All c ∧ All n
      | .startsOn _ _ c => All c
      | .on1 _ _ c => All c
      | .whenAll _ c₁ c₂ => All c₁ ∧ All c₂
      | .unstoppable c => All c
      | .writeEnv w c => Ok w ∧ All c
      | .upon _ _ c => All c
      | .affine c => All c
      | .task c => All c
      | .parBulk c _ => All c
      | .on2 c _ _ => All c
      | .taskInline c => All c
      | _ => True) :
    ∀ P : Prog Sch D, All P → (P.beh p ct hide).Coherent p
  | .just t, _ => Beh.just_coherent p none t
  | .readEnv thr, _ => fun _ he => Beh.readEnv_coherentAt p none thr he
  | .schedule s, _ => fun e _ => Beh.schedule_coherentAt p s e
  | .then_ thr c, h => fun e he =>
    Beh.then_coherentAt p ct thr
      (Prog.coherent_of p ct hide Ok hw All hAll c (hAll _ h) e he)
  | .continuesOn c s, _ => fun e _ => Beh.continuesOn_coherentAt p _ s e
  | .let_ t₀ thr c n, h => fun e he =>
    Beh.let_coherentAt p ct t₀ thr
      (Prog.coherent_of p ct hide Ok hw All hAll c (hAll _ h).1 e he)
      (Prog.coherent_of p ct hide Ok hw All hAll n (hAll _ h).2)
  | .startsOn thr s c, h =>
    Beh.startsOn_coherent p ct none thr s
      (Prog.coherent_of p ct hide Ok hw All hAll c (hAll _ h))
  | .on1 thr s c, _ => Beh.on1_coherent p ct none thr s _
  | .whenAll thr c₁ c₂, h => fun e he =>
    Beh.whenAll_coherentAt p ct feeds thr fun c hm => by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
      rcases hm with rfl | rfl
      · exact Prog.coherent_of p ct hide Ok hw All hAll c₁ (hAll _ h).1 e he
      · exact Prog.coherent_of p ct hide Ok hw All hAll c₂ (hAll _ h).2 e he
  | .unstoppable c, h =>
    Beh.unstoppable_coherent
      (Prog.coherent_of p ct hide Ok hw All hAll c (hAll _ h))
  | .writeEnv w c, h =>
    hw w (hAll _ h).1 _
      (Prog.coherent_of p ct hide Ok hw All hAll c (hAll _ h).2)
  | .upon t₀ thr c, h => fun e he =>
    Beh.upon_coherentAt p ct t₀ thr
      (Prog.coherent_of p ct hide Ok hw All hAll c (hAll _ h) e he)
  | .affine c, _ => fun _ _ =>
    Beh.affine_coherentAt p ct fun s e' _ => Beh.schedule_coherentAt p s e'
  | .task c, _ => fun _ he => Beh.task_coherentAt p none none _ he
  | .parBulk c s, _ => fun e _ =>
    Beh.parBulk_coherentAt p s (Beh.continuesOn_coherentAt p _ s e)
  | .on2 c s k, _ => Beh.on2_coherent p _ s _
  | .taskInline c, _ => fun e _ => Beh.taskInline_coherentAt p _ e

/-- **Every clean program is coherent**: in a coherent environment, its
completion domain for a tag is the domain of its completion scheduler for
that tag. -/
theorem Prog.coherent (p : Places Sch R D) (ct : D → D → Option D)
    (hide : Bool) {P : Prog Sch D} (h : P.Clean) :
    (P.beh p ct hide).Coherent p :=
  Prog.coherent_of p ct hide Write.Harmless
    (fun w hw c hc => by
      cases hide
      · exact Beh.writeEnv_coherent hw hc
      · exact Beh.writeEnvHiding_coherent hw.2 hc)
    Prog.Clean (fun P hP => by cases P <;> exact hP) P h

/-- **With the hiding *`join-env`*, every program that writes no domain is
coherent**, whatever start schedulers it writes. -/
theorem Prog.coherent_hiding (p : Places Sch R D) (ct : D → D → Option D)
    {P : Prog Sch D} (h : P.NoDomain) : (P.beh p ct true).Coherent p :=
  Prog.coherent_of p ct true (fun w => w.dom = none)
    (fun _ hw _ hc => Beh.writeEnvHiding_coherent hw hc)
    Prog.NoDomain (fun P hP => by cases P <;> exact hP) P h

/-- **Under `sync_wait`, a clean program passes the second *Mandates*
proposed in cplusplus/sender-receiver#387.** -/
theorem Prog.syncWait_attrsMandate (p : Places Sch R D)
    (ct : D → D → Option D) (dflt : D) (hide : Bool) {P : Prog Sch D}
    (h : P.Clean) (loop : Sch) :
    (lookup p dflt).AttrsMandate (.attrs (.full (P.beh p ct hide)))
      (some (syncWaitEnv loop : StartEnv Sch D).toEnv) :=
  attrsMandate_of_coherent p dflt (Prog.coherent p ct hide h)
    (syncWaitEnv_coherent p loop)

/-- `stopped_as_error(c, err)`: `let_stopped(c, [err] { return
just_error(err); })` (`[exec.stopped.err]`). -/
def Prog.stoppedAsError (c : Prog Sch D) : Prog Sch D :=
  .let_ .stopped false c (.just .error)

/-- `stopped_as_optional(c)`: `let_stopped(then(c, to-optional), [] { return
just(optional()); })` (`[exec.stopped.opt]`); `thr`: constructing the
optional can throw. -/
def Prog.stoppedAsOptional (thr : Bool) (c : Prog Sch D) : Prog Sch D :=
  .let_ .stopped false (.then_ thr c) (.just .value)

omit [DecidableEq D] in
/-- They are programs like any other: clean when their child is. -/
theorem Prog.stoppedAsError_clean {c : Prog Sch D} (h : c.Clean) :
    c.stoppedAsError.Clean := ⟨h, trivial⟩

omit [DecidableEq D] in
theorem Prog.stoppedAsOptional_clean (thr : Bool) {c : Prog Sch D}
    (h : c.Clean) : (c.stoppedAsOptional thr).Clean := ⟨h, trivial⟩

omit [DecidableEq D] in
theorem Prog.stoppedAsError_hasTask (c : Prog Sch D) :
    c.stoppedAsError.hasTask = c.hasTask := by
  simp [Prog.stoppedAsError, Prog.hasTask]

omit [DecidableEq D] in
theorem Prog.stoppedAsOptional_hasTask (thr : Bool) (c : Prog Sch D) :
    (c.stoppedAsOptional thr).hasTask = c.hasTask := by
  simp [Prog.stoppedAsOptional, Prog.hasTask]

end Prog

/-! ### Examples -/

section Examples

variable (dfl : Option Bool)

/-- `prop(get_start_scheduler, true)`. -/
def exWriteStart : Write Bool Bool := ⟨some true, none, none⟩

/-- `prop(get_domain, d)` for the domain of the scheduler `true`. -/
def exWriteDom : Write Bool Bool := ⟨none, some (.tag true), none⟩

/-- An environment that names the scheduler `false` as its start scheduler
and answers `get_domain` with that scheduler's domain. -/
def exBoth : StartEnv Bool Bool := ⟨some false, some (.tag false), true⟩

/-- **A written start scheduler is believed.**
`write_env(just(), prop(get_start_scheduler, true))`, started on the
scheduler `false`, reports `true` as its completion scheduler and completes
on `false`. -/
theorem exWrite_start_false :
    ¬ (Beh.writeEnv exWriteStart (Beh.just domPlaces dfl .value)).OKAt
        domPlaces discreteCt (.ofSched false) (.on false) := by
  intro h
  have := (h.1 .value true rfl).2 (.on false) ⟨rfl, rfl⟩
  simp [domPlaces] at this

/-- **Writing a start scheduler alone, over an environment that answers
`get_domain`, gives an incoherent environment.** -/
theorem exWrite_start_incoherent :
    exBoth.Coherent domPlaces ∧
      ¬ (exBoth.join exWriteStart).Coherent domPlaces := by
  refine ⟨fun s h => ?_, fun h => ?_⟩
  · cases h
    exact Or.inr rfl
  · rcases h true rfl with h | h
    · cases h
    · simp [exBoth, exWriteStart, StartEnv.join, orOpt, Places.dom,
        domPlaces] at h

/-- **Writing a domain alone, over an environment that names a start
scheduler, does too.** -/
theorem exWrite_dom_incoherent :
    ¬ ((StartEnv.ofSched false : StartEnv Bool Bool).join
        exWriteDom).Coherent domPlaces := by
  intro h
  rcases h false rfl with h | h
  · cases h
  · simp [exWriteDom, StartEnv.ofSched, StartEnv.join, orOpt, Places.dom,
      domPlaces] at h

/-- **A program that writes a start scheduler alone is not coherent with
the draft's *`join-env`***, and is with the hiding one. -/
theorem exProg_start :
    ¬ ((Prog.writeEnv exWriteStart (.just .value)).beh domPlaces discreteCt
        false).CoherentAt domPlaces exBoth ∧
      ((Prog.writeEnv exWriteStart (.just .value)).beh domPlaces discreteCt
        true).Coherent domPlaces := by
  refine ⟨fun h => ?_, Prog.coherent_hiding domPlaces discreteCt ⟨rfl, trivial⟩⟩
  have := h .value true rfl
  simp [Prog.beh, Beh.writeEnv, Beh.just, exBoth, exWriteStart,
    StartEnv.join, orOpt, StartEnv.getDomain, Places.dom, domPlaces] at this

/-- Writing the scheduler the operation really is started on is true. -/
theorem exWrite_start_true :
    (Beh.writeEnv exWriteStart (Beh.just domPlaces dfl .value)).OKAt
      domPlaces discreteCt (.ofSched false) (.on true) :=
  Beh.writeEnv_okAt (Beh.just_sound domPlaces discreteCt dfl .value)
    exWriteStart (StartEnv.trueAt_ofSched domPlaces discreteCt dfl true)

/-- The schedulers of `domPlaces` are infallible. -/
theorem domPlaces_tasksOK (P : Prog Bool Bool) : domPlaces.TasksOK P :=
  fun _ _ => infallible_schedule rfl rfl

/-- A task that awaits `upon_error(continues_on(just(), true), f)`. -/
def exTaskProg : Prog Bool Bool :=
  .task (.upon .error true (.continuesOn (.just .value) true))

/-- **Everything it advertises under `sync_wait` is true.** -/
theorem exTaskProg_ok :
    (exTaskProg.beh domPlaces discreteCt false).OKAt domPlaces discreteCt
      (syncWaitEnv false) (.on false) :=
  Prog.syncWait_okAt domPlaces discreteCt false (P := exTaskProg) trivial
    (domPlaces_tasksOK _) false

/-- **A task with `inline_scheduler` is not affine**: one that awaits
`continues_on(just(), true)`, started on `false`, completes on `true`. -/
theorem exTaskInline_away (e : StartEnv Bool Bool) :
    (Beh.taskInline
      [Beh.continuesOn domPlaces (Beh.just domPlaces none .value) true]).sites
        e (.on false) .value (.on true) :=
  .step (t := .value) .start (List.mem_singleton.2 rfl) (Or.inl ⟨rfl, rfl⟩)

/-- `sync_wait(on(just(), true, then(f) | stopped_as_optional))`, with the
last step written as a program around the `on`. -/
def exOn2Prog : Prog Bool Bool :=
  (Prog.on2 (.just .value) true [.then_ true, .unstoppable]).stoppedAsOptional
    false

theorem exOn2Prog_ok :
    (exOn2Prog.beh domPlaces discreteCt false).OKAt domPlaces discreteCt
      (syncWaitEnv false) (.on false) :=
  Prog.syncWait_okAt domPlaces discreteCt false (P := exOn2Prog)
    (Prog.stoppedAsOptional_clean false trivial) (domPlaces_tasksOK _) false

/-- **`sync_wait` is dispatched on where its result is delivered, not on
where it waits.** For `sync_wait(schedule(true))` with the `run_loop`
scheduler `false`, the dispatch domain is the domain of `true`, and it does
not cover the domain of the thread that blocks. -/
theorem exSyncWait_key_elsewhere :
    syncWaitDomain (Beh.schedule domPlaces true) false = some (.tag true) ∧
      ¬ (Dom.tag true).Covers discreteCt
          (domPlaces.domainOf (domPlaces.resource false)) := by
  refine ⟨rfl, fun ⟨y, hy, ha⟩ => ?_⟩
  simp only [Dom.tags, List.mem_singleton] at hy
  subst hy
  exact absurd (Absorbs.of_discrete discrete_discreteCt ha) (by decide)

end Examples

end StdExec
