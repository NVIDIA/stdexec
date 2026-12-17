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

/-!
# `on`

`[exec.on]` has two forms. Both are specified twice: by what
`on.transform_sender(set_value, out_sndr, env)` returns (paragraph 6), and by
what starting the operation shall do (paragraphs 7 and 8). This module takes
the first as the definition and checks the second against it.

* `on(sch, sndr)` is `continues_on(starts_on(sch, sndr), orig)`, where `orig`
  is `get_start_scheduler(env)`.
* `on(sndr, sch, closure)` is
  `continues_on(closure(continues_on(sndr, sch)), orig)`, where `orig` is
  `get_completion_scheduler<set_value_t>(get_env(sndr), env)`.

In both, the sender is ill-formed if `orig` is: *`call-with-default`* then
gives *`not-a-scheduler`*. `Beh.withSched` models that as a sender with no
completions.

## What is proved

* `Beh.on1_sound`, `Beh.on2_sound`: what `on` advertises is true, whatever its
  child, its closure and its environment. Its completion schedulers and
  domains are those of the last `continues_on`.
* `Beh.on1_returns`: **`on(sch, sndr)` comes back to where it was started, if
  its environment is true.** Every completion is on the site the operation was
  started on, or, if scheduling onto `orig` can fail, on an unspecified agent.
* `exOnIn_site`, `exOnIn_started`: with an environment that is not true it
  comes back somewhere else. Inside `let_error` as drafted
  (cplusplus/sender-receiver#378, case 2), `on` is started where the
  predecessor completed and returns to the start scheduler of the outer
  receiver. `exOnIn_hide`: with the outer start scheduler hidden, `on` there is
  ill-formed: there is no scheduler to return to.
* `Beh.on2_returns`: `on(sndr, sch, closure)` comes back to where `sndr`
  completes **with a value**. `exOn2_error`: when `sndr` completes with an
  error somewhere else, the error is delivered where `sndr` would have
  completed with a value, and not, as `[exec.on]`/1 says, on the resource on
  which `sndr` completed.
* `ex_on1_key_wrong`, `ex_on2_key_wrong`: as drafted, the set-value pass
  looks for a customization of either form in the domain where `on` completes,
  which is `orig`'s. The work is done on `sch`. `Algo.on1_keyOK_own`,
  `Algo.on2_keyOK_own`: with the sender answering
  `get_completion_domain<void>` with `sch`'s domain, the key is right.
  cplusplus/sender-receiver#355 proposes that for the first form.
  `exOn1_child_dom`: reading the draft as giving the `on` sender its child's
  completion domain does not change the conclusion.

## Not modeled

The closure of the second form is any function from senders to senders;
nothing is assumed about it. Scheduling failures are on an unspecified agent,
as in `Where.lean`.
-/

namespace StdExec

section WithSched

variable {Sch R D : Type}

/-- A sender with no completions that advertises nothing. -/
def Beh.nothing : Beh Sch R D where
  has _ _ := false
  sites _ _ _ _ := False
  sched _ _ := none
  dom _ _ := none

/-- The sender `f s`, where `s` is a scheduler read from the environment, or
the sender with no completions if there is none. -/
def Beh.pick (o : StartEnv Sch D → Option Sch) (f : Sch → Beh Sch R D)
    (e : StartEnv Sch D) : Beh Sch R D :=
  match o e with
  | some s => f s
  | none => .nothing

/-- A sender whose definition uses a scheduler that it reads from the
environment of the receiver it is connected to. It is ill-formed, which is
modeled as having no completions, if there is no such scheduler. -/
def Beh.withSched (o : StartEnv Sch D → Option Sch) (f : Sch → Beh Sch R D) :
    Beh Sch R D where
  has e := (Beh.pick o f e).has e
  sites e := (Beh.pick o f e).sites e
  sched e := (Beh.pick o f e).sched e
  dom e := (Beh.pick o f e).dom e

theorem Beh.withSched_hasIff {o : StartEnv Sch D → Option Sch}
    {f : Sch → Beh Sch R D} (h : ∀ s, (f s).HasIff) :
    (Beh.withSched o f).HasIff := by
  intro e x₀ t
  show (Beh.pick o f e).has e t = true ↔ ∃ x, (Beh.pick o f e).sites e x₀ t x
  rcases ho : o e with _ | s
  · simp [Beh.pick, ho, Beh.nothing]
  · simp only [Beh.pick, ho]
    exact h s e x₀ t

theorem Beh.withSched_okAt {p : Places Sch R D} {ct : D → D → Option D}
    {o : StartEnv Sch D → Option Sch} {f : Sch → Beh Sch R D}
    {e : StartEnv Sch D} {x₀ : Site R}
    (h : ∀ s, o e = some s → (f s).OKAt p ct e x₀) :
    (Beh.withSched o f).OKAt p ct e x₀ := by
  show (Beh.pick o f e).OKAt p ct e x₀
  rcases ho : o e with _ | s
  · simp only [Beh.pick, ho]
    exact ⟨fun _ _ hk => by simp [Beh.nothing] at hk,
      fun _ _ hk => by simp [Beh.nothing] at hk⟩
  · simp only [Beh.pick, ho]
    exact h s ho

theorem Beh.withSched_sites_of {o : StartEnv Sch D → Option Sch}
    {f : Sch → Beh Sch R D} {e : StartEnv Sch D} {s : Sch} (ho : o e = some s)
    {x₀ x : Site R} {t : Tag} (h : (f s).sites e x₀ t x) :
    (Beh.withSched o f).sites e x₀ t x := by
  show (Beh.pick o f e).sites e x₀ t x
  simp only [Beh.pick, ho]
  exact h

/-- **Where a sender that ends in `continues_on(…, orig)` completes**: on
`orig`'s resource, or, if scheduling onto `orig` can fail, on an unspecified
agent. -/
theorem Beh.withSched_continuesOn_sites {p : Places Sch R D}
    {o : StartEnv Sch D → Option Sch} {g : Sch → Beh Sch R D}
    {e : StartEnv Sch D} {x₀ x : Site R} {t : Tag}
    (h : (Beh.withSched o fun s => Beh.continuesOn p (g s) s).sites e x₀ t x) :
    ∃ s, o e = some s ∧
      (x = .on (p.resource s) ∨
        (x = .unspecified ∧ (p.fails s = true ∨ p.stops s = true))) := by
  change (Beh.pick o _ e).sites e x₀ t x at h
  rcases ho : o e with _ | s
  · simp [Beh.pick, ho, Beh.nothing] at h
  · simp only [Beh.pick, ho, Beh.continuesOn, atCO] at h
    refine ⟨s, rfl, ?_⟩
    rcases h with ⟨_, hx⟩ | ⟨_, hf, _, hx⟩ | ⟨_, hst, _, hx⟩
    · exact .inl hx
    · exact .inr ⟨hx, .inl hf⟩
    · exact .inr ⟨hx, .inr hst⟩

end WithSched

/-! ### `on(sch, sndr)` -/

section On1

variable {Sch R D : Type} [DecidableEq D]

/-- `on(sch, c)`: `continues_on(starts_on(sch, c), orig)`, where `orig` is
`get_start_scheduler(env)`. -/
def Beh.on1 (p : Places Sch R D) (ct : D → D → Option D) (dfl : Option D)
    (le : LetEnv Sch D) (thr : Bool) (s : Sch) (c : Beh Sch R D) :
    Beh Sch R D :=
  Beh.withSched (·.start) fun o =>
    Beh.continuesOn p (Beh.startsOn p ct dfl le thr s c) o

variable {p : Places Sch R D} {ct : D → D → Option D} {dfl : Option D}
  {le : LetEnv Sch D} {thr : Bool} {s : Sch} {c : Beh Sch R D}

/-- **What `on(sch, c)` advertises is true**, whatever `c` and the
environment are. -/
theorem Beh.on1_sound : (Beh.on1 p ct dfl le thr s c).Sound p ct dfl :=
  ⟨Beh.withSched_hasIff fun o => (Beh.continuesOn_sound p ct dfl _ o).1,
    fun e x₀ _ =>
      Beh.withSched_okAt fun o _ => Beh.continuesOn_okAt p ct _ o e x₀⟩

/-- **`on(sch, c)` comes back to where it was started, if its environment is
true.** Every completion is on the site the operation was started on, or, if
scheduling onto the start scheduler can fail, on an unspecified agent. -/
theorem Beh.on1_returns {e : StartEnv Sch D} {x₀ x : Site R} {t : Tag}
    (he : e.TrueAt p ct dfl x₀)
    (h : (Beh.on1 p ct dfl le thr s c).sites e x₀ t x) :
    ∃ o, e.start = some o ∧
      (x = x₀ ∨ (x = .unspecified ∧ (p.fails o = true ∨ p.stops o = true)))
      := by
  obtain ⟨o, ho, hx⟩ := Beh.withSched_continuesOn_sites h
  refine ⟨o, ho, ?_⟩
  rw [he.1 o ho]
  exact hx

end On1

/-! ### `on(sndr, sch, closure)` -/

section On2

variable {Sch R D : Type}

/-- `on(c, sch, k)`: `continues_on(k(continues_on(c, sch)), orig)`, where
`orig` is `get_completion_scheduler<set_value_t>(get_env(c), env)`. -/
def Beh.on2 (p : Places Sch R D) (c : Beh Sch R D) (s : Sch)
    (k : Beh Sch R D → Beh Sch R D) : Beh Sch R D :=
  Beh.withSched (fun e => c.sched e .value) fun o =>
    Beh.continuesOn p (k (Beh.continuesOn p c s)) o

variable {p : Places Sch R D} {ct : D → D → Option D} {c : Beh Sch R D}
  {s : Sch} {k : Beh Sch R D → Beh Sch R D}

/-- **What `on(c, sch, k)` advertises is true**, whatever `c`, `k` and the
environment are. -/
theorem Beh.on2_sound (dfl : Option D) : (Beh.on2 p c s k).Sound p ct dfl :=
  ⟨Beh.withSched_hasIff fun o => (Beh.continuesOn_sound p ct dfl _ o).1,
    fun e x₀ _ =>
      Beh.withSched_okAt fun o _ => Beh.continuesOn_okAt p ct _ o e x₀⟩

/-- **`on(c, sch, k)` comes back to where `c` completes with a value**, if
what `c` advertises is true. Every completion, with any tag, is on that site,
or, if scheduling onto `orig` can fail, on an unspecified agent. -/
theorem Beh.on2_returns {e : StartEnv Sch D} {x₀ x y : Site R} {t : Tag}
    (okc : c.OKAt p ct e x₀) (hy : c.sites e x₀ .value y)
    (h : (Beh.on2 p c s k).sites e x₀ t x) :
    ∃ o, c.sched e .value = some o ∧
      (x = y ∨ (x = .unspecified ∧ (p.fails o = true ∨ p.stops o = true)))
      := by
  obtain ⟨o, ho, hx⟩ := Beh.withSched_continuesOn_sites h
  refine ⟨o, ho, ?_⟩
  rw [(okc.1 .value o ho).2 y hy]
  exact hx

end On2

/-! ### Dispatch -/

section Algo

variable {Sch R D : Type} [DecidableEq D]

/-- `on(sch, c)` for `transform_sender`: `c` is started on `sch`'s resource.
`own` says the sender answers `get_completion_domain<void>` with `sch`'s
domain; the draft's does not. -/
def Algo.on1 (p : Places Sch R D) (ct : D → D → Option D) (dfl : Option D)
    (le : LetEnv Sch D) (thr : Bool) (own : Bool) (s : Sch)
    (c : Beh Sch R D) : Algo Sch R D where
  beh := Beh.on1 p ct dfl le thr s c
  work _ _ x := x = .on (p.resource s)
  key _ := if own then some (.tag (p.dom s)) else none

/-- If `on(sch, c)` answers with `sch`'s domain, the key is right. -/
theorem Algo.on1_keyOK_own (p : Places Sch R D) (ct : D → D → Option D)
    (dfl : Option D) (le : LetEnv Sch D) (thr : Bool) (s : Sch)
    (c : Beh Sch R D) (e : StartEnv Sch D) (x₀ : Site R) :
    (Algo.on1 p ct dfl le thr true s c).KeyOK p ct e x₀ := by
  intro d hd x hx
  simp only [Algo.completionDomain, Algo.on1, ite_true] at hd
  cases hd
  exact ⟨_, hx, Dom.Covers.tag_self ct _⟩

/-- That is also the domain in which `starts_on(sch, c)`, the inner sender
of what `on(sch, c)` is replaced with, is looked up when it answers with its
scheduler's domain. -/
theorem Algo.on1_key_eq_startsOn (p : Places Sch R D)
    (ct : D → D → Option D) (dfl : Option D) (le : LetEnv Sch D)
    (thr : Bool) (s : Sch) (c : Beh Sch R D) (e : StartEnv Sch D) :
    (Algo.on1 p ct dfl le thr true s c).key e
      = (Algo.startsOn p ct dfl thr true s c).key e :=
  rfl

/-- `on(c, sch, k)` for `transform_sender`: the results of `c` are
transferred to `sch`'s resource, and `k`'s sender is started there. `own`
says the sender answers `get_completion_domain<void>` with `sch`'s domain;
the draft's does not. -/
def Algo.on2 (p : Places Sch R D) (own : Bool) (c : Beh Sch R D) (s : Sch)
    (k : Beh Sch R D → Beh Sch R D) : Algo Sch R D where
  beh := Beh.on2 p c s k
  work _ _ x := x = .on (p.resource s)
  key _ := if own then some (.tag (p.dom s)) else none

omit [DecidableEq D] in
/-- If `on(c, sch, k)` answers with `sch`'s domain, the key is right. -/
theorem Algo.on2_keyOK_own (p : Places Sch R D) (ct : D → D → Option D)
    (c : Beh Sch R D) (s : Sch) (k : Beh Sch R D → Beh Sch R D)
    (e : StartEnv Sch D) (x₀ : Site R) :
    (Algo.on2 p true c s k).KeyOK p ct e x₀ := by
  intro d hd x hx
  simp only [Algo.completionDomain, Algo.on2, ite_true] at hd
  cases hd
  exact ⟨_, hx, Dom.Covers.tag_self ct _⟩

end Algo

/-! ### Example: `on` with an environment that is not true

`let_error(pred, [](auto) { return on(o, just()); })` over the places of
`Let.lean`'s second example: two schedulers `o` (`false`) and `a` (`true`).
The predecessor completes with an error on `a` and has no error completion
scheduler, so as drafted the outer receiver's start scheduler, `o`, is
visible to the sender the function returns. -/

section ExIn

variable (ct : Unit → Unit → Option Unit) (dfl : Option Unit)

/-- `on(o, just())`. -/
def exOnNested : Beh Bool Bool Unit :=
  Beh.on1 twoPlaces ct dfl letEnvDraft false false
    (Beh.just twoPlaces dfl .value)

/-- `let_error(pred, [](auto) { return on(o, just()); })`. -/
def exOnIn (le : LetEnv Bool Unit) : Beh Bool Bool Unit :=
  Beh.let_ ct le .error false (ex2Pred ct) (exOnNested ct dfl)

/-- The nested `on` is started on `a`, where the predecessor completes. -/
theorem exOnIn_started :
    (ex2Pred ct).sites ex2Env (.on false) .error (.on true) :=
  ex2_pred_site ct

/-- **As drafted, it completes on `o`**: it returns to the start scheduler of
the outer receiver, and not to `a`, where it was started. -/
theorem exOnIn_site :
    (exOnIn ct dfl letEnvDraft).sites ex2Env (.on false) .value (.on false)
    := by
  refine ⟨_, .tail _ (.head _), .on true, ex2_pred_site ct, ?_⟩
  exact Beh.withSched_sites_of (s := false) rfl (.inl ⟨rfl, rfl⟩)

/-- **With the outer start scheduler hidden, the nested `on` is ill-formed**:
it has no scheduler to return to. -/
theorem exOnIn_hide (t : Tag) :
    (exOnNested ct dfl).has
      (letEnvHide ((ex2Pred ct).sched ex2Env .error)
        ((ex2Pred ct).dom ex2Env .error) ex2Env) t = false :=
  rfl

end ExIn

/-! ### Examples over two domains

The places of `Dispatch.lean`: schedulers `b` (`false`) and `a` (`true`), on
two resources in two unrelated domains. The receiver's start scheduler is
`b`. -/

section ExDom

variable (dfl : Option Bool)

/-- `on(a, c)` as drafted, where `c` is `continues_on(just(), b)`. -/
def exOn1 : Algo Bool Bool Bool :=
  Algo.on1 domPlaces discreteCt dfl letEnvDraft false false true (onB dfl)

/-- The set-value pass dispatches on `b`'s domain, where `on` completes. -/
theorem exOn1_key :
    (exOn1 dfl).completionDomain domEnv = some (.tag false) :=
  rfl

/-- The completion domain of the child, started on `a`, is also `b`'s. -/
theorem exOn1_child_dom :
    (onB dfl).dom (.ofSched true) .value = some (.tag false) :=
  rfl

/-- **For `on(sch, c)` as drafted, the key is wrong.** The child is started
on `a`, and the set-value pass dispatches on `b`'s domain. -/
theorem ex_on1_key_wrong :
    ¬ (exOn1 dfl).KeyOK domPlaces discreteCt domEnv (.on false) := by
  intro h
  obtain ⟨r, hr, hc⟩ := h _ (exOn1_key dfl) (.on true) rfl
  cases hr
  exact not_covers_tag (by decide) hc

/-- `on(schedule(b), a, k)` as drafted, where `k` does nothing. -/
def exOn2 : Algo Bool Bool Bool :=
  Algo.on2 domPlaces false (Beh.schedule domPlaces false) true id

/-- The set-value pass dispatches on `b`'s domain, where `on` completes. -/
theorem exOn2_key : exOn2.completionDomain domEnv = some (.tag false) :=
  rfl

/-- **For `on(c, sch, k)` as drafted, the key is wrong.** `k`'s sender is
started on `a`, and the set-value pass dispatches on `b`'s domain. -/
theorem ex_on2_key_wrong :
    ¬ exOn2.KeyOK domPlaces discreteCt domEnv (.on false) := by
  intro h
  obtain ⟨r, hr, hc⟩ := h _ exOn2_key (.on true) rfl
  cases hr
  exact not_covers_tag (by decide) hc

/-- `on(c, a, k)`, where `c` completes with a value on `b` and with an error
on `a`, and `k` does nothing. -/
def exOn2Err : Beh Bool Bool Bool :=
  Beh.on2 domPlaces perChannel true id

/-- `c` completes with an error on `a`. -/
theorem exOn2_child_error :
    perChannel.sites domEnv (.on false) .error (.on true) :=
  rfl

/-- **The error is delivered on `b`**, where `c` would have completed with a
value, and not on `a`, where `c` completed. -/
theorem exOn2_error :
    exOn2Err.sites domEnv (.on false) .error (.on false) := by
  simp [exOn2Err, Beh.on2, Beh.withSched, Beh.pick, perChannel,
    Beh.continuesOn, atCO, hasCO, Has.any, domPlaces]

end ExDom

end StdExec
