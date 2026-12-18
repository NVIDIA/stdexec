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
  `schedule`, `then`, `continues_on`, the `let` algorithms, `starts_on`,
  `on(sch, sndr)`, `when_all` of two senders, `unstoppable` and `write_env`.
* `Prog.Clean`: no `write_env` in the expression writes a start scheduler
  or a domain.
* `Prog.lawful`: **every clean program is lawful**: what it advertises is
  true whenever it is started with a true environment, and it advertises
  nothing for a tag it has no signature for.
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
* `exWrite_start_true`: writing the scheduler the operation really is
  started on is true.
* `exSyncWait_key_elsewhere`: for `sync_wait(schedule(b))` the dispatch
  domain is `b`'s, while the thread that blocks is in the `run_loop`'s
  domain. `sync_wait` is dispatched on where its result is delivered, not
  on where it waits.

## Not modeled

`on(sndr, sch, closure)`, `task`, `affine`, `bulk` and the `upon` and
`stopped_as` adaptors are not constructors of `Prog`: the first takes a
function on senders, and the others have no closed soundness theorem. The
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

end Program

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

section Prog

variable {Sch R D : Type} [DecidableEq D]

/-- The sender an expression denotes, where `get_domain` of an environment
that says nothing is ill-formed. -/
def Prog.beh (p : Places Sch R D) (ct : D → D → Option D) :
    Prog Sch D → Beh Sch R D
  | .just t => Beh.just p none t
  | .readEnv thr => Beh.readEnv p none thr
  | .schedule s => Beh.schedule p s
  | .then_ thr c => Beh.then_ ct thr (c.beh p ct)
  | .continuesOn c s => Beh.continuesOn p (c.beh p ct) s
  | .let_ t₀ thr c n => Beh.let_ ct t₀ thr (c.beh p ct) (n.beh p ct)
  | .startsOn thr s c => Beh.startsOn p ct none thr s (c.beh p ct)
  | .on1 thr s c => Beh.on1 p ct none thr s (c.beh p ct)
  | .whenAll thr c₁ c₂ => Beh.whenAll ct feeds thr [c₁.beh p ct, c₂.beh p ct]
  | .unstoppable c => (c.beh p ct).unstoppable
  | .writeEnv w c => Beh.writeEnv w (c.beh p ct)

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

/-- **Every clean program is lawful.** -/
theorem Prog.lawful (p : Places Sch R D) (ct : D → D → Option D) :
    ∀ P : Prog Sch D, P.Clean → (P.beh p ct).Lawful p ct none
  | .just t, _ => Beh.just_lawful p ct none t
  | .readEnv thr, _ => Beh.readEnv_lawful p ct none thr
  | .schedule s, _ => Beh.schedule_lawful p ct none s
  | .then_ thr c, h => Beh.then_lawful thr (Prog.lawful p ct c h)
  | .continuesOn c s, _ => Beh.continuesOn_lawful p ct none (c.beh p ct) s
  | .let_ t₀ thr c n, h =>
    Beh.let_lawful t₀ thr (Prog.lawful p ct c h.1) (Prog.lawful p ct n h.2)
  | .startsOn thr s c, h => Beh.startsOn_lawful thr s (Prog.lawful p ct c h)
  | .on1 thr s c, _ => Beh.on1_lawful thr s (c.beh p ct)
  | .whenAll thr c₁ c₂, h =>
    Beh.whenAll_lawful thr fun c hm => by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
      rcases hm with rfl | rfl
      · exact Prog.lawful p ct c₁ h.1
      · exact Prog.lawful p ct c₂ h.2
  | .unstoppable c, h => Beh.unstoppable_lawful (Prog.lawful p ct c h)
  | .writeEnv w c, h => Beh.writeEnv_lawful h.1 (Prog.lawful p ct c h.2)

/-- **For a clean program, everything it advertises under `sync_wait` is
true.** -/
theorem Prog.syncWait_okAt (p : Places Sch R D) (ct : D → D → Option D)
    {P : Prog Sch D} (h : P.Clean) (loop : Sch) :
    (P.beh p ct).OKAt p ct (syncWaitEnv loop) (.on (p.resource loop)) :=
  Beh.syncWait_okAt (Prog.lawful p ct P h).sound loop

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

/-- Writing the scheduler the operation really is started on is true. -/
theorem exWrite_start_true :
    (Beh.writeEnv exWriteStart (Beh.just domPlaces dfl .value)).OKAt
      domPlaces discreteCt (.ofSched false) (.on true) :=
  Beh.writeEnv_okAt (Beh.just_sound domPlaces discreteCt dfl .value)
    exWriteStart (StartEnv.trueAt_ofSched domPlaces discreteCt dfl true)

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
